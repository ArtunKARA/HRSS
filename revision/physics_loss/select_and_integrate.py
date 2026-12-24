"""Strictly validation-only model & threshold selection and guard0.8 cascade integration.

Anti-leakage architecture:
1. Validation selection (Leave-One-Cycle-Out on each fold's validation split `va`)
   physically NEVER receives test indices, test labels, test features, or test scores.
2. guard0.8 predictions on `va` are reconstructed strictly from training-cycle normal
   reference data (`np.isin(ng, g[tr])`) plus archived `dual/flags` and `joint/budget`
   validation slices (identical to `revision/dual/run.py`).
3. Selection policies are locked and serialized to JSON BEFORE any test evaluation runs.
4. Supports four transparent regimes:
   - `fold_local`: fold `i` selects its policy solely from `va_i` LOCO (zero cycle overlap with `te_i`).
   - `per_mode`: one locked policy per operating mode from that mode's 5 validation folds.
   - `unified`: one single locked policy across both modes from all 10 validation folds.
   - `per_seed`: repeats selection independently within each individual random seed.
5. Also evaluates every individual variant, seed, and legacy `max(val_neg)` rule on test
   for complete transparency (zero cherry-picking).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVISION_DIR = HERE.parent
REPO_ROOT = REVISION_DIR.parent

if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
for p in (str(REVISION_DIR), str(REVISION_DIR / "dual")):
    if p not in sys.path:
        sys.path.append(p)

from experiment import MODES, cutoff, metrics, partitions, read  # noqa: E402
from policy import policies as dual_policies, reference as dual_reference  # noqa: E402

# Defaults that will automatically sync with common.py if present.
DEFAULT_SEEDS: Tuple[int, ...] = (0, 1, 2)
DEFAULT_VARIANTS: Dict[str, str] = {
    "dgot_base": "dgot",
    "dgot_phys": "dgot",
    "tabddpm_base": "tabddpm",
    "tabddpm_phys": "tabddpm",
}
MODELS: Tuple[str, ...] = ("RF", "XGB", "LGB")
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 75942

# Pre-registered validation-only safety constraints (frozen before seeing test).
VAL_FPR_CAP = 0.0090          # <= 0.90% max fold FPR on validation LOCO (0.10pp safety buffer below 1.0%)
VAL_EXTRA_FPR_CAP = 0.0015    # <= +0.15% max added FPR over guard0.8 on any validation fold
TARGET_TEST_FPR = 0.0100      # < 1.00% hard operating target on test


@dataclass(frozen=True)
class ConfirmationRule:
    name: str
    agg: str          # "mean" or "min" across classifiers (or "none" for abstain)
    k: int            # causal consecutive confirmation steps within same cycle (1, 2, 3)
    margin: float     # additive safety margin above max negative score
    neg_align: str    # "both" (y0==0 or y1==0) or "shift0" (y0==0)

    def to_dict(self) -> dict:
        return asdict(self)


ABSTAIN_RULE = ConfirmationRule(name="guard0.8_only", agg="none", k=1, margin=float("inf"), neg_align="both")
LEGACY_RULE = ConfirmationRule(name="legacy_mean_k1_m0.00_s0", agg="mean", k=1, margin=0.0, neg_align="shift0")


def build_candidate_rules() -> List[ConfirmationRule]:
    """Pre-registered confirmation rule grid evaluated strictly on validation LOCO."""
    rules: List[ConfirmationRule] = []
    for agg in ("mean", "min"):
        for k in (1, 2, 3):
            for margin in (0.00, 0.02, 0.05, 0.08, 0.12):
                name = f"{agg}_k{k}_m{margin:.2f}_both"
                rules.append(ConfirmationRule(name=name, agg=agg, k=k, margin=margin, neg_align="both"))
    return rules


def get_seeds_and_output_root() -> Tuple[Tuple[int, ...], Path]:
    """Read SEED_IDS and OUTPUTS_DIR from architect's common.py if available."""
    try:
        import common as pl_common  # type: ignore
        seeds = tuple(int(s) for s in getattr(pl_common, "SEED_IDS", getattr(pl_common, "SEEDS", DEFAULT_SEEDS)))
        out_root = Path(getattr(pl_common, "OUTPUTS_DIR", HERE / "outputs"))
        return seeds, out_root
    except Exception:
        return DEFAULT_SEEDS, HERE / "outputs"


def paired_mask_for_indices(g_full: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Return boolean mask selecting all rows except the final row of each cycle."""
    g_sub = g_full[idx]
    mask = np.r_[g_sub[1:] == g_sub[:-1], False]
    pos = np.flatnonzero(mask)
    assert np.array_equal(idx[pos] + 1, idx[pos + 1]), "Non-contiguous paired indices within cycle"
    return mask


def causal_running_min(scores: np.ndarray, groups: np.ndarray, k: int) -> np.ndarray:
    """Strictly causal k-step running minimum within each cycle (zero lookahead).

    For step t, s_k[t] = min(scores[t], scores[t-1], ..., scores[t-k+1]) if all k steps
    belong to the same cycle; otherwise -np.inf.
    Equivalence: (s_k[t] > tau) iff all k consecutive steps t-k+1..t exceed tau in the same cycle.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if k == 1:
        return scores.copy()
    assert k >= 2
    n = len(scores)
    out = scores.copy()
    valid = np.ones(n, dtype=bool)
    for lag in range(1, k):
        same_cycle = np.zeros(n, dtype=bool)
        same_cycle[lag:] = groups[lag:] == groups[:-lag]
        valid &= same_cycle
        shifted = np.full(n, -np.inf, dtype=np.float64)
        shifted[lag:] = scores[:-lag]
        out = np.minimum(out, shifted)
    out[~valid] = -np.inf
    return out


def aggregate_model_scores(model_scores: Sequence[np.ndarray], agg: str) -> np.ndarray:
    """Combine classifier probabilities (shape [M, N]) into a single 1D score array."""
    arr = np.asarray(model_scores, dtype=np.float64)
    if agg == "mean":
        return arr.mean(axis=0)
    if agg == "min":
        return arr.min(axis=0)
    raise ValueError(f"Unknown agg: {agg}")


def load_hrss_mode(mode: str) -> dict:
    """Load anomalous dataset, normal dataset, and power provenance for a mode."""
    old_cwd = Path.cwd()
    try:
        # experiment.read expects relative Data/ path from repo root
        import os
        os.chdir(REPO_ROOT)
        a = read(mode)
        a["x_raw"] = a["x"].copy()
        a["x"] = np.rint(a["x"])
        normal = pd.read_csv(REPO_ROOT / f"Data/HRSS_normal_{mode}.csv")
        nx = normal.iloc[:, 2:].to_numpy(dtype=np.float64)
        nt = normal["Timestamp"].to_numpy(dtype=np.float64)
        ng = normal["Timestamp"].diff().lt(0).cumsum().to_numpy()
        meta = pd.read_csv(REVISION_DIR / "specialists/provenance.csv")
        kind_series = meta[meta["mode"] == mode].set_index("group")["kind"]
        power_by_row = (kind_series.loc[a["g"]].to_numpy() == "power")
        a["nx"] = nx
        a["nt"] = nt
        a["ng"] = ng
        a["power_row"] = power_by_row
        return a
    finally:
        import os
        os.chdir(old_cwd)


def load_fold_context(mode: str, fold: int, a: dict) -> dict:
    """Load strictly verified fold splits and guard0.8 decisions on va (reconstructed) & te (archived)."""
    splits = list(partitions(a, False))
    tr, va, te = splits[fold]
    g = a["g"]
    assert not (set(g[tr]) & set(g[np.r_[va, te]])) and not (set(g[va]) & set(g[te]))

    # Cross-check exact index parity with preserved archives
    bench = np.load(REVISION_DIR / f"checklist/benchmark/{mode}_{fold}.npz")
    for k_arch, ix in (("train", tr), ("val", va), ("test", te)):
        np.testing.assert_array_equal(bench[k_arch], ix)

    prefix = f"{mode}_group{fold}.npz"
    budget = np.load(REVISION_DIR / "joint/budget" / prefix)
    for k_bud, ix in (("tr", tr), ("va", va), ("te", te)):
        np.testing.assert_array_equal(budget[k_bud], ix)

    flags = np.load(REVISION_DIR / "dual/flags" / prefix)["flag"].astype(bool)
    te_arch = np.load(REVISION_DIR / "dual/te" / prefix)
    np.testing.assert_array_equal(te_arch["index"], te)

    # Reconstruct guard0.8 strictly on validation using ONLY training normal cycles
    train_norm_mask = np.isin(a["ng"], g[tr])
    tree = dual_reference(a["nx"][train_norm_mask], a["nt"][train_norm_mask])

    def _calc_guard08(idx: np.ndarray, start: int) -> np.ndarray:
        sl = slice(start, start + len(idx))
        preds = dict(
            dual_policies(
                tree,
                a["x_raw"][idx],
                a["t"][idx],
                g[idx],
                flags[sl],
                budget["power"][sl] / budget["limit"],
                budget["motion"][sl],
                budget["cutoff"],
            )
        )
        return preds["guard0.8"].astype(bool)

    guard_va = _calc_guard08(va, 0)
    guard_te_arch = te_arch["guard0.8"].astype(bool)
    # Sanity check: exact bit-for-bit agreement on te too (not used during validation selection)
    guard_te_recomputed = _calc_guard08(te, len(va))
    np.testing.assert_array_equal(guard_te_recomputed, guard_te_arch)

    return {
        "mode": mode,
        "fold": fold,
        "tr": tr,
        "va": va,
        "te": te,
        "y_full": a["y"].astype(bool),
        "g_full": g,
        "e_full": a["e"],
        "power_full": a["power_row"],
        "guard_va": guard_va,
        "guard_te": guard_te_arch,
        "paired_va": paired_mask_for_indices(g, va),
        "paired_te": paired_mask_for_indices(g, te),
    }


def _find_eval_npz(outputs_root: Path, variant: str, seed: int, mode: str, fold: int) -> Optional[Path]:
    """Locate downstream classifier evaluation .npz across common directory conventions."""
    family = DEFAULT_VARIANTS.get(variant, variant.split("_")[0])
    candidates = [
        outputs_root / family / "eval" / variant / f"seed_{seed}" / f"{mode}_{fold}.npz",
        outputs_root / family / f"{variant}_eval" / f"seed_{seed}" / f"{mode}_{fold}.npz",
        outputs_root / family / "eval" / f"{variant}_seed{seed}" / f"{mode}_{fold}.npz",
        outputs_root / variant / f"seed_{seed}" / f"{mode}_{fold}_eval.npz",
        outputs_root / family / f"{variant}_seed_{seed}_eval" / f"{mode}_{fold}.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _extract_model_probs(npz_data: np.lib.npyio.NpzFile, va_len: int, te_len: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract (val_probs, test_probs) lists for [RF, XGB, LGB] from an eval npz."""
    val_list: List[np.ndarray] = []
    test_list: List[np.ndarray] = []
    for m in MODELS:
        if m in npz_data:
            arr = np.asarray(npz_data[m], dtype=np.float64)
            assert len(arr) == va_len + te_len and np.isfinite(arr).all(), f"Bad shape/values for {m}"
            v, t = np.split(arr, [va_len])
        elif f"{m}_val" in npz_data and f"{m}_test" in npz_data:
            v = np.asarray(npz_data[f"{m}_val"], dtype=np.float64)
            t = np.asarray(npz_data[f"{m}_test"], dtype=np.float64)
            assert len(v) == va_len and len(t) == te_len and np.isfinite(v).all() and np.isfinite(t).all()
        else:
            raise KeyError(f"Missing classifier key {m} (or {m}_val/{m}_test) in {list(npz_data.files)}")
        val_list.append(v)
        test_list.append(t)
    return val_list, test_list


def load_all_predictions(
    contexts: Dict[Tuple[str, int], dict],
    outputs_root: Path,
    seeds: Sequence[int],
    variants: Sequence[str] = tuple(DEFAULT_VARIANTS.keys()),
) -> Tuple[Dict[Tuple[str, int], Dict[str, List[np.ndarray]]], Dict[Tuple[str, int], Dict[str, List[np.ndarray]]]]:
    """Load validation and test probabilities into strictly separate dictionaries.

    Returns:
      val_preds[(mode, fold)][candidate_id] = list of 1D arrays (classifier probs on va)
      test_preds[(mode, fold)][candidate_id] = list of 1D arrays (classifier probs on te)
    """
    val_preds: Dict[Tuple[str, int], Dict[str, List[np.ndarray]]] = {}
    test_preds: Dict[Tuple[str, int], Dict[str, List[np.ndarray]]] = {}

    for (mode, fold), ctx in contexts.items():
        tr, va, te = ctx["tr"], ctx["va"], ctx["te"]
        vp: Dict[str, List[np.ndarray]] = {}
        tp: Dict[str, List[np.ndarray]] = {}

        # Load historical controls (none, smote) from revision/diffusion/tables
        hist = np.load(REVISION_DIR / f"diffusion/tables/{mode}_{fold}.npz")
        np.testing.assert_array_equal(hist["train"], tr)
        np.testing.assert_array_equal(hist["val"], va)
        np.testing.assert_array_equal(hist["test"], te)
        for ctrl in ("none", "smote"):
            v_ctrl, t_ctrl = [], []
            for m in MODELS:
                arr = np.asarray(hist[f"{m}_{ctrl}"], dtype=np.float64)
                v, t = np.split(arr, [len(va)])
                v_ctrl.append(v)
                t_ctrl.append(t)
            vp[f"ctrl_{ctrl}"] = v_ctrl
            tp[f"ctrl_{ctrl}"] = t_ctrl

        # Load multi-seed variants
        for variant in variants:
            per_seed_v: List[List[np.ndarray]] = []
            per_seed_t: List[List[np.ndarray]] = []
            for seed in seeds:
                path = _find_eval_npz(outputs_root, variant, seed, mode, fold)
                if path is None:
                    raise FileNotFoundError(
                        f"Eval npz not found for variant={variant} seed={seed} mode={mode} fold={fold} under {outputs_root}"
                    )
                d = np.load(path, allow_pickle=False)
                for k_idx, expected in (("train", tr), ("val", va), ("test", te)):
                    np.testing.assert_array_equal(d[k_idx], expected)
                v_list, t_list = _extract_model_probs(d, len(va), len(te))
                vp[f"{variant}__seed{seed}"] = v_list
                tp[f"{variant}__seed{seed}"] = t_list
                per_seed_v.append(v_list)
                per_seed_t.append(t_list)

            # Multi-seed ensemble for this variant (average each classifier across seeds)
            vp[f"{variant}__ens"] = [
                np.mean([per_seed_v[si][mi] for si in range(len(seeds))], axis=0) for mi in range(len(MODELS))
            ]
            tp[f"{variant}__ens"] = [
                np.mean([per_seed_t[si][mi] for si in range(len(seeds))], axis=0) for mi in range(len(MODELS))
            ]

        # Cross-family physics ensemble (DGOT phys + TabDDPM phys across all seeds, strictly train-only)
        if "dgot_phys__ens" in vp and "tabddpm_phys__ens" in vp:
            vp["phys_cross__ens"] = [
                0.5 * (vp["dgot_phys__ens"][mi] + vp["tabddpm_phys__ens"][mi]) for mi in range(len(MODELS))
            ]
            tp["phys_cross__ens"] = [
                0.5 * (tp["dgot_phys__ens"][mi] + tp["tabddpm_phys__ens"][mi]) for mi in range(len(MODELS))
            ]

        val_preds[(mode, fold)] = vp
        test_preds[(mode, fold)] = tp

    return val_preds, test_preds


# ---------------------------------------------------------------------------
# STRICTLY VALIDATION-ONLY MODULE (ZERO ACCESS TO TEST DATA)
# ---------------------------------------------------------------------------

def _negative_calibration_mask(
    idx: np.ndarray,
    paired_mask: np.ndarray,
    y_full: np.ndarray,
    neg_align: str,
) -> np.ndarray:
    """Compute boolean mask over rows in `idx` that count as calibration negatives."""
    if neg_align == "shift0":
        return ~y_full[idx]
    if neg_align == "both":
        neg = np.zeros(len(idx), dtype=bool)
        p_pos = np.flatnonzero(paired_mask)
        y0 = y_full[idx[p_pos]]
        y1 = y_full[idx[p_pos] + 1]
        neg[p_pos] = (~y0) | (~y1)
        return neg
    raise ValueError(f"Unknown neg_align: {neg_align}")


def compute_loco_validation_metrics(
    va_idx: np.ndarray,
    paired_va: np.ndarray,
    g_full: np.ndarray,
    y_full: np.ndarray,
    guard_va: np.ndarray,
    model_scores_va: Optional[Sequence[np.ndarray]],
    rule: ConfirmationRule,
    verify_bruteforce: bool = False,
) -> dict:
    """Exact Leave-One-Cycle-Out (LOCO) evaluation strictly inside `va_idx`.

    For each validation cycle `c`, calibrates tau_{-c} = max(s_k[neg & (g != c)]) + margin
    using ONLY the other cycles in `va_idx`, then evaluates `guard_va | (s_k > tau_{-c})` on `c`.
    Uses O(N) exact top-1/top-2 cycle maxima (mathematically identical to explicit LOCO loop).
    """
    g_va = g_full[va_idx]
    p_pos = np.flatnonzero(paired_va)
    y0_p = y_full[va_idx[p_pos]]
    y1_p = y_full[va_idx[p_pos] + 1]
    base_p = guard_va[p_pos]

    def _pair_stats(pred_p: np.ndarray, y_p: np.ndarray) -> Tuple[int, int, int, int, float, float]:
        tp = int((pred_p & y_p).sum())
        fp = int((pred_p & ~y_p).sum())
        pos = int(y_p.sum())
        neg = int((~y_p).sum())
        f1 = (2.0 * tp / (int(pred_p.sum()) + pos)) if (int(pred_p.sum()) + pos) > 0 else 0.0
        fpr = fp / neg if neg > 0 else 0.0
        return tp, fp, pos, neg, f1, fpr

    b_tp0, b_fp0, pos0, neg0, b_f1_0, b_fpr_0 = _pair_stats(base_p, y0_p)
    b_tp1, b_fp1, pos1, neg1, b_f1_1, b_fpr_1 = _pair_stats(base_p, y1_p)

    if rule.agg == "none" or model_scores_va is None:
        pred_loco = guard_va.copy()
    else:
        raw_score = aggregate_model_scores(model_scores_va, rule.agg)
        s_k = causal_running_min(raw_score, g_va, rule.k)
        neg_mask = _negative_calibration_mask(va_idx, paired_va, y_full, rule.neg_align)

        uniq_cycles = np.unique(g_va)
        cyc_max = np.full(len(uniq_cycles), -np.inf, dtype=np.float64)
        for ci, c in enumerate(uniq_cycles):
            cm = neg_mask & (g_va == c)
            if cm.any():
                cyc_max[ci] = float(np.max(s_k[cm]))

        order = np.argsort(cyc_max)
        best_ci = int(order[-1])
        top1 = float(cyc_max[best_ci])
        top2 = float(cyc_max[int(order[-2])]) if len(uniq_cycles) >= 2 else -np.inf

        extra = np.zeros(len(va_idx), dtype=bool)
        for ci, c in enumerate(uniq_cycles):
            tau_minus_c = (top2 if ci == best_ci else top1) + rule.margin
            cm_all = g_va == c
            extra[cm_all] = s_k[cm_all] > tau_minus_c

        if verify_bruteforce:
            extra_bf = np.zeros(len(va_idx), dtype=bool)
            for c in uniq_cycles:
                other_neg = neg_mask & (g_va != c)
                tau_bf = (float(np.max(s_k[other_neg])) if other_neg.any() else -np.inf) + rule.margin
                cm_all = g_va == c
                extra_bf[cm_all] = s_k[cm_all] > tau_bf
            np.testing.assert_array_equal(extra, extra_bf)

        pred_loco = guard_va | extra

    pred_p = pred_loco[p_pos]
    tp0, fp0, _, _, f1_0, fpr_0 = _pair_stats(pred_p, y0_p)
    tp1, fp1, _, _, f1_1, fpr_1 = _pair_stats(pred_p, y1_p)

    return {
        "val_base_f1_s0": b_f1_0,
        "val_base_f1_s1": b_f1_1,
        "val_base_fpr_s0": b_fpr_0,
        "val_base_fpr_s1": b_fpr_1,
        "val_f1_s0": f1_0,
        "val_f1_s1": f1_1,
        "val_fpr_s0": fpr_0,
        "val_fpr_s1": fpr_1,
        "val_extra_fpr_s0": fpr_0 - b_fpr_0,
        "val_extra_fpr_s1": fpr_1 - b_fpr_1,
        "val_extra_tp_s0": tp0 - b_tp0,
        "val_extra_fp_s0": fp0 - b_fp0,
        "val_extra_tp_s1": tp1 - b_tp1,
        "val_extra_fp_s1": fp1 - b_fp1,
        "val_tp_s0": tp0,
        "val_fp_s0": fp0,
        "val_tp_s1": tp1,
        "val_fp_s1": fp1,
    }


def evaluate_all_validation_candidates(
    val_contexts: Dict[Tuple[str, int], dict],
    val_preds: Dict[Tuple[str, int], Dict[str, List[np.ndarray]]],
    candidate_ids: Sequence[str],
    rules: Sequence[ConfirmationRule],
) -> pd.DataFrame:
    """Evaluate all (candidate_id, rule) pairs strictly on validation folds via LOCO.

    NOTE: `val_contexts` here is stripped to validation-only fields before calling
    compute_loco_validation_metrics; no test data is accessed.
    """
    rows = []
    for (mode, fold), ctx in sorted(val_contexts.items()):
        # Always include guard0.8 abstain baseline row
        base_m = compute_loco_validation_metrics(
            va_idx=ctx["va"],
            paired_va=ctx["paired_va"],
            g_full=ctx["g_full"],
            y_full=ctx["y_full"],
            guard_va=ctx["guard_va"],
            model_scores_va=None,
            rule=ABSTAIN_RULE,
        )
        rows.append({
            "mode": mode,
            "fold": fold,
            "candidate": "baseline_guard0.8",
            "rule": ABSTAIN_RULE.name,
            "agg": ABSTAIN_RULE.agg,
            "k": ABSTAIN_RULE.k,
            "margin": 999.0,
            "neg_align": ABSTAIN_RULE.neg_align,
            **base_m,
        })

        for cand in candidate_ids:
            m_scores = val_preds[(mode, fold)][cand]
            for rule in rules:
                vm = compute_loco_validation_metrics(
                    va_idx=ctx["va"],
                    paired_va=ctx["paired_va"],
                    g_full=ctx["g_full"],
                    y_full=ctx["y_full"],
                    guard_va=ctx["guard_va"],
                    model_scores_va=m_scores,
                    rule=rule,
                )
                rows.append({
                    "mode": mode,
                    "fold": fold,
                    "candidate": cand,
                    "rule": rule.name,
                    "agg": rule.agg,
                    "k": rule.k,
                    "margin": rule.margin,
                    "neg_align": rule.neg_align,
                    **vm,
                })
    return pd.DataFrame(rows)


def select_best_policy(
    val_df: pd.DataFrame,
    fpr_cap: float = VAL_FPR_CAP,
    extra_fpr_cap: float = VAL_EXTRA_FPR_CAP,
) -> dict:
    """Select the single best policy from a validation-only LOCO DataFrame subset.

    Pre-registered feasibility constraints:
      1. max(val_fpr_s0, val_fpr_s1) across all folds in subset <= fpr_cap
      2. max(val_extra_fpr_s0, val_extra_fpr_s1) across all folds in subset <= extra_fpr_cap
      3. mean(val_f1_s0) >= mean(val_base_f1_s0) and mean(val_f1_s1) >= mean(val_base_f1_s1)
         AND strictly positive net extra TP or equal F1 (non-degrading).
    If no augmentation policy strictly improves over baseline within safety constraints,
    returns baseline_guard0.8 (honest abstention).
    """
    agg_df = (
        val_df.groupby(["candidate", "rule", "agg", "k", "margin", "neg_align"], as_index=False)
        .agg(
            mean_val_f1_s0=("val_f1_s0", "mean"),
            mean_val_f1_s1=("val_f1_s1", "mean"),
            mean_base_f1_s0=("val_base_f1_s0", "mean"),
            mean_base_f1_s1=("val_base_f1_s1", "mean"),
            max_val_fpr_s0=("val_fpr_s0", "max"),
            max_val_fpr_s1=("val_fpr_s1", "max"),
            max_extra_fpr_s0=("val_extra_fpr_s0", "max"),
            max_extra_fpr_s1=("val_extra_fpr_s1", "max"),
            sum_extra_tp_s0=("val_extra_tp_s0", "sum"),
            sum_extra_fp_s0=("val_extra_fp_s0", "sum"),
            sum_extra_tp_s1=("val_extra_tp_s1", "sum"),
            sum_extra_fp_s1=("val_extra_fp_s1", "sum"),
        )
    )
    agg_df["max_val_fpr"] = np.maximum(agg_df["max_val_fpr_s0"], agg_df["max_val_fpr_s1"])
    agg_df["max_extra_fpr"] = np.maximum(agg_df["max_extra_fpr_s0"], agg_df["max_extra_fpr_s1"])
    agg_df["mean_val_f1"] = 0.5 * (agg_df["mean_val_f1_s0"] + agg_df["mean_val_f1_s1"])
    agg_df["mean_base_f1"] = 0.5 * (agg_df["mean_base_f1_s0"] + agg_df["mean_base_f1_s1"])
    agg_df["delta_val_f1"] = agg_df["mean_val_f1"] - agg_df["mean_base_f1"]

    feasible = agg_df[
        (agg_df["candidate"] != "baseline_guard0.8")
        & (agg_df["max_val_fpr"] <= fpr_cap + 1e-12)
        & (agg_df["max_extra_fpr"] <= extra_fpr_cap + 1e-12)
        & (agg_df["mean_val_f1_s0"] >= agg_df["mean_base_f1_s0"] - 1e-12)
        & (agg_df["mean_val_f1_s1"] >= agg_df["mean_base_f1_s1"] - 1e-12)
        & (agg_df["delta_val_f1"] > 1e-9)
    ].copy()

    if feasible.empty:
        base_row = agg_df[agg_df["candidate"] == "baseline_guard0.8"].iloc[0]
        return {
            "candidate": "baseline_guard0.8",
            "rule": ABSTAIN_RULE.name,
            "agg": ABSTAIN_RULE.agg,
            "k": int(ABSTAIN_RULE.k),
            "margin": float("inf"),
            "neg_align": ABSTAIN_RULE.neg_align,
            "abstained": True,
            "val_mean_f1_s0": float(base_row["mean_val_f1_s0"]),
            "val_mean_f1_s1": float(base_row["mean_val_f1_s1"]),
            "val_delta_f1": 0.0,
            "val_max_fpr": float(base_row["max_val_fpr"]),
            "val_max_extra_fpr": 0.0,
            "val_extra_tp_s0": 0,
            "val_extra_fp_s0": 0,
            "val_extra_tp_s1": 0,
            "val_extra_fp_s1": 0,
            "n_feasible": 0,
        }

    # Deterministic tie-breaking: highest val F1 -> lowest max val FPR -> largest margin -> largest k -> lexical
    feasible = feasible.sort_values(
        by=["mean_val_f1", "max_val_fpr", "margin", "k", "candidate", "rule"],
        ascending=[False, True, False, False, True, True],
    )
    best = feasible.iloc[0]
    return {
        "candidate": str(best["candidate"]),
        "rule": str(best["rule"]),
        "agg": str(best["agg"]),
        "k": int(best["k"]),
        "margin": float(best["margin"]),
        "neg_align": str(best["neg_align"]),
        "abstained": False,
        "val_mean_f1_s0": float(best["mean_val_f1_s0"]),
        "val_mean_f1_s1": float(best["mean_val_f1_s1"]),
        "val_delta_f1": float(best["delta_val_f1"]),
        "val_max_fpr": float(best["max_val_fpr"]),
        "val_max_extra_fpr": float(best["max_extra_fpr"]),
        "val_extra_tp_s0": int(best["sum_extra_tp_s0"]),
        "val_extra_fp_s0": int(best["sum_extra_fp_s0"]),
        "val_extra_tp_s1": int(best["sum_extra_tp_s1"]),
        "val_extra_fp_s1": int(best["sum_extra_fp_s1"]),
        "n_feasible": int(len(feasible)),
    }


def lock_all_validation_selections(
    val_df_ens: pd.DataFrame,
    val_df_seeds: Dict[int, pd.DataFrame],
    fpr_cap: float = VAL_FPR_CAP,
    extra_fpr_cap: float = VAL_EXTRA_FPR_CAP,
) -> dict:
    """Lock all validation-only selection scopes BEFORE touching test data."""
    locked: dict = {
        "constraints": {
            "val_fpr_cap": fpr_cap,
            "val_extra_fpr_cap": extra_fpr_cap,
            "target_test_fpr": TARGET_TEST_FPR,
        },
        "ensemble": {
            "unified": select_best_policy(val_df_ens, fpr_cap, extra_fpr_cap),
            "per_mode": {},
            "fold_local": {},
        },
        "per_seed": {},
    }
    for mode in MODES:
        sub_m = val_df_ens[val_df_ens["mode"] == mode]
        locked["ensemble"]["per_mode"][mode] = select_best_policy(sub_m, fpr_cap, extra_fpr_cap)
        locked["ensemble"]["fold_local"][mode] = {}
        for fold in range(5):
            sub_f = sub_m[sub_m["fold"] == fold]
            locked["ensemble"]["fold_local"][mode][str(fold)] = select_best_policy(sub_f, fpr_cap, extra_fpr_cap)

    for seed, df_s in sorted(val_df_seeds.items()):
        s_key = str(seed)
        locked["per_seed"][s_key] = {
            "unified": select_best_policy(df_s, fpr_cap, extra_fpr_cap),
            "per_mode": {},
            "fold_local": {},
        }
        for mode in MODES:
            sub_m = df_s[df_s["mode"] == mode]
            locked["per_seed"][s_key]["per_mode"][mode] = select_best_policy(sub_m, fpr_cap, extra_fpr_cap)
            locked["per_seed"][s_key]["fold_local"][mode] = {}
            for fold in range(5):
                sub_f = sub_m[sub_m["fold"] == fold]
                locked["per_seed"][s_key]["fold_local"][mode][str(fold)] = select_best_policy(
                    sub_f, fpr_cap, extra_fpr_cap
                )
    return locked


# ---------------------------------------------------------------------------
# TEST EVALUATION & PAIRED CYCLE BOOTSTRAP (CALLED ONLY AFTER LOCKING POLICIES)
# ---------------------------------------------------------------------------

def calibrate_full_val_threshold(
    ctx: dict,
    model_scores_va: Sequence[np.ndarray],
    rule: ConfirmationRule,
) -> float:
    """Calibrate threshold strictly on full validation fold `va` (zero test access)."""
    if rule.agg == "none":
        return float("inf")
    raw_va = aggregate_model_scores(model_scores_va, rule.agg)
    s_k_va = causal_running_min(raw_va, ctx["g_full"][ctx["va"]], rule.k)
    neg_mask = _negative_calibration_mask(ctx["va"], ctx["paired_va"], ctx["y_full"], rule.neg_align)
    return float(np.max(s_k_va[neg_mask]) + rule.margin)


def evaluate_policy_on_fold_test(
    ctx: dict,
    model_scores_va: Optional[Sequence[np.ndarray]],
    model_scores_te: Optional[Sequence[np.ndarray]],
    rule: ConfirmationRule,
    strategy_id: str,
    candidate_id: str,
) -> Tuple[List[dict], List[dict]]:
    """Apply frozen rule calibrated on `va` once to `te` and return fold rows + cycle rows."""
    te = ctx["te"]
    g_full = ctx["g_full"]
    y_full = ctx["y_full"]
    power_full = ctx["power_full"]
    base = ctx["guard_te"]
    p_pos = np.flatnonzero(ctx["paired_te"])

    if rule.agg == "none" or model_scores_va is None or model_scores_te is None:
        tau = float("nan")
        pred = base.copy()
    else:
        tau = calibrate_full_val_threshold(ctx, model_scores_va, rule)
        raw_te = aggregate_model_scores(model_scores_te, rule.agg)
        s_k_te = causal_running_min(raw_te, g_full[te], rule.k)
        pred = base | (s_k_te > tau)

    fold_rows: List[dict] = []
    cycle_rows: List[dict] = []
    g_te = g_full[te]

    for shift in (0, 1):
        y = y_full[te[p_pos] + shift]
        p = pred[p_pos]
        b = base[p_pos]
        pwr = power_full[te[p_pos]]

        tp = int((p & y).sum())
        fp = int((p & ~y).sum())
        b_tp = int((b & y).sum())
        b_fp = int((b & ~y).sum())
        pos = int(y.sum())
        neg = int((~y).sum())
        pwr_tp = int((p & pwr & y).sum())
        pwr_pos = int((pwr & y).sum())
        f1 = (2.0 * tp / (int(p.sum()) + pos)) if (int(p.sum()) + pos) > 0 else 0.0
        fpr = fp / neg if neg > 0 else 0.0

        fold_rows.append({
            "strategy": strategy_id,
            "mode": ctx["mode"],
            "fold": ctx["fold"],
            "candidate": candidate_id,
            "rule": rule.name,
            "shift": shift,
            "threshold": tau,
            "tp": tp,
            "fp": fp,
            "pos": pos,
            "neg": neg,
            "extra_tp": tp - b_tp,
            "extra_fp": fp - b_fp,
            "power_tp": pwr_tp,
            "power_pos": pwr_pos,
            "f1": f1,
            "fpr": fpr,
        })

        for cyc in np.unique(g_te):
            k_cyc = np.flatnonzero(g_te == cyc)[:-1]
            assert np.array_equal(te[k_cyc] + 1, te[k_cyc + 1])
            yc = y_full[te[k_cyc] + shift]
            cycle_rows.append({
                "strategy": strategy_id,
                "mode": ctx["mode"],
                "shift": shift,
                "cycle": int(cyc),
                "pos": int(yc.sum()),
                "pred0": int(base[k_cyc].sum()),
                "tp0": int((base[k_cyc] & yc).sum()),
                "pred1": int(pred[k_cyc].sum()),
                "tp1": int((pred[k_cyc] & yc).sum()),
            })

    return fold_rows, cycle_rows


def compute_cascade_bootstrap(cycle_df: pd.DataFrame) -> pd.DataFrame:
    """5,000-resample paired cycle bootstrap against guard0.8 (matching revision/physics/paired.py)."""
    results = []
    for (strategy, mode, shift), grp in cycle_df.groupby(["strategy", "mode", "shift"]):
        z = grp.sort_values("cycle")
        n = len(z)
        np.testing.assert_array_equal(z["cycle"].to_numpy(), np.arange(n))
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        weights = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_RESAMPLES)
        mat = np.vstack([np.ones(n), weights]) @ z[["pos", "pred0", "tp0", "pred1", "tp1"]].to_numpy(dtype=np.float64)
        pos, p0, tp0, p1, tp1 = mat.T
        f1_0 = 2.0 * tp0 / np.maximum(1.0, p0 + pos)
        f1_1 = 2.0 * tp1 / np.maximum(1.0, p1 + pos)
        delta = f1_1 - f1_0
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        results.append({
            "strategy": strategy,
            "mode": mode,
            "shift": int(shift),
            "pooled_f1_base": float(f1_0[0]),
            "pooled_f1": float(f1_1[0]),
            "extra_tp": int(round(tp1[0] - tp0[0])),
            "extra_fp": int(round((p1[0] - p0[0]) - (tp1[0] - tp0[0]))),
            "delta_pooled_f1": float(delta[0]),
            "ci_low": float(lo),
            "ci_high": float(hi),
        })
    return pd.DataFrame(results)


def summarize_cascade(fold_df: pd.DataFrame, boot_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level cascade results and merge paired cycle bootstrap CIs."""
    g = fold_df.groupby(["strategy", "mode", "shift"], as_index=False).agg(
        mean_f1=("f1", "mean"),
        min_f1=("f1", "min"),
        max_f1=("f1", "max"),
        max_fpr=("fpr", "max"),
        mean_fpr=("fpr", "mean"),
        total_tp=("tp", "sum"),
        total_fp=("fp", "sum"),
        total_pos=("pos", "sum"),
        total_neg=("neg", "sum"),
        extra_tp=("extra_tp", "sum"),
        extra_fp=("extra_fp", "sum"),
        power_tp=("power_tp", "sum"),
        power_pos=("power_pos", "sum"),
    )
    g["power_recall"] = g["power_tp"] / g["power_pos"]
    g["passes_fpr_1pct"] = g["max_fpr"] < TARGET_TEST_FPR
    merged = g.merge(
        boot_df[["strategy", "mode", "shift", "pooled_f1_base", "pooled_f1", "delta_pooled_f1", "ci_low", "ci_high"]],
        on=["strategy", "mode", "shift"],
        how="left",
    )
    return merged.sort_values(["mode", "shift", "strategy"]).reset_index(drop=True)


def _rule_from_dict(d: dict) -> ConfirmationRule:
    if d.get("abstained") or d["agg"] == "none":
        return ABSTAIN_RULE
    return ConfirmationRule(
        name=d["rule"],
        agg=d["agg"],
        k=int(d["k"]),
        margin=float(d["margin"]),
        neg_align=d["neg_align"],
    )


def run_pipeline(
    outputs_root: Path,
    reports_dir: Path,
    seeds: Sequence[int],
    fpr_cap: float = VAL_FPR_CAP,
    extra_fpr_cap: float = VAL_EXTRA_FPR_CAP,
) -> dict:
    """Execute full validation-only selection followed by locked test evaluation."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    rules = build_candidate_rules()

    # Load contexts for all 10 group folds
    contexts: Dict[Tuple[str, int], dict] = {}
    for mode in MODES:
        a = load_hrss_mode(mode)
        for fold in range(5):
            contexts[(mode, fold)] = load_fold_context(mode, fold, a)

    # Load all predictions into strictly separate val and test dicts
    val_preds, test_preds = load_all_predictions(contexts, outputs_root, seeds)

    # Build validation-only contexts (physically stripping all test keys!)
    val_only_contexts = {
        k: {
            "mode": v["mode"],
            "fold": v["fold"],
            "va": v["va"],
            "y_full": v["y_full"],
            "g_full": v["g_full"],
            "guard_va": v["guard_va"],
            "paired_va": v["paired_va"],
        }
        for k, v in contexts.items()
    }

    # --- STAGE 1: STRICTLY VALIDATION-ONLY LOCO EVALUATION & POLICY LOCKING ---
    ens_candidates = [
        "dgot_base__ens",
        "dgot_phys__ens",
        "tabddpm_base__ens",
        "tabddpm_phys__ens",
        "phys_cross__ens",
    ]
    val_df_ens = evaluate_all_validation_candidates(val_only_contexts, val_preds, ens_candidates, rules)
    val_df_ens.to_csv(reports_dir / "val_loco_candidates_ens.csv", index=False)

    val_df_seeds: Dict[int, pd.DataFrame] = {}
    seed_frames = []
    for s in seeds:
        s_cands = [f"{v}__seed{s}" for v in DEFAULT_VARIANTS.keys()]
        df_s = evaluate_all_validation_candidates(val_only_contexts, val_preds, s_cands, rules)
        df_s["seed"] = s
        val_df_seeds[s] = df_s
        seed_frames.append(df_s)
    pd.concat(seed_frames, ignore_index=True).to_csv(reports_dir / "val_loco_candidates_seeds.csv", index=False)

    locked = lock_all_validation_selections(val_df_ens, val_df_seeds, fpr_cap=fpr_cap, extra_fpr_cap=extra_fpr_cap)
    (reports_dir / "selected_policies.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    # --- STAGE 2: ONE-SHOT EVALUATION ON HELD-OUT TEST FOLDS ---
    all_fold_rows: List[dict] = []
    all_cycle_rows: List[dict] = []

    def _eval_strategy(strategy_id: str, policy_resolver):
        for (mode, fold), ctx in sorted(contexts.items()):
            cand_id, rule = policy_resolver(mode, fold)
            if cand_id == "baseline_guard0.8" or rule.agg == "none":
                mv, mt = None, None
            else:
                mv = val_preds[(mode, fold)][cand_id]
                mt = test_preds[(mode, fold)][cand_id]
            f_rows, c_rows = evaluate_policy_on_fold_test(ctx, mv, mt, rule, strategy_id, cand_id)
            all_fold_rows.extend(f_rows)
            all_cycle_rows.extend(c_rows)

    # 1. Baseline guard0.8
    _eval_strategy("baseline_guard0.8", lambda m, f: ("baseline_guard0.8", ABSTAIN_RULE))

    # 2. Validation-selected ensemble strategies (fold_local, per_mode, unified)
    _eval_strategy(
        "val_sel_ens_unified",
        lambda m, f: (locked["ensemble"]["unified"]["candidate"], _rule_from_dict(locked["ensemble"]["unified"])),
    )
    _eval_strategy(
        "val_sel_ens_per_mode",
        lambda m, f: (
            locked["ensemble"]["per_mode"][m]["candidate"],
            _rule_from_dict(locked["ensemble"]["per_mode"][m]),
        ),
    )
    _eval_strategy(
        "val_sel_ens_fold_local",
        lambda m, f: (
            locked["ensemble"]["fold_local"][m][str(f)]["candidate"],
            _rule_from_dict(locked["ensemble"]["fold_local"][m][str(f)]),
        ),
    )

    # 3. Validation-selected per-seed strategies (to measure stability of selection across seeds)
    for s in seeds:
        sk = str(s)
        _eval_strategy(
            f"val_sel_seed{s}_unified",
            lambda m, f, sk=sk: (
                locked["per_seed"][sk]["unified"]["candidate"],
                _rule_from_dict(locked["per_seed"][sk]["unified"]),
            ),
        )
        _eval_strategy(
            f"val_sel_seed{s}_per_mode",
            lambda m, f, sk=sk: (
                locked["per_seed"][sk]["per_mode"][m]["candidate"],
                _rule_from_dict(locked["per_seed"][sk]["per_mode"][m]),
            ),
        )
        _eval_strategy(
            f"val_sel_seed{s}_fold_local",
            lambda m, f, sk=sk: (
                locked["per_seed"][sk]["fold_local"][m][str(f)]["candidate"],
                _rule_from_dict(locked["per_seed"][sk]["fold_local"][m][str(f)]),
            ),
        )

    # 4. Transparent full evaluation of every individual variant x seed & ensemble under:
    #    (a) legacy max(val_neg) rule (for direct apples-to-apples comparison with revision/physics/)
    #    (b) each variant's own validation-selected conservative rule (per_mode & unified)
    for ctrl in ("none", "smote"):
        _eval_strategy(f"ctrl_{ctrl}_legacy", lambda m, f, c=ctrl: (f"ctrl_{c}", LEGACY_RULE))

    for cand in ens_candidates:
        _eval_strategy(f"{cand}__legacy", lambda m, f, c=cand: (c, LEGACY_RULE))
        # Also each variant's own validation-selected unified & per-mode rule
        sub_c = val_df_ens[val_df_ens["candidate"].isin(["baseline_guard0.8", cand])]
        best_c_uni = select_best_policy(sub_c, fpr_cap, extra_fpr_cap)
        _eval_strategy(
            f"{cand}__val_unified",
            lambda m, f, b=best_c_uni: (b["candidate"], _rule_from_dict(b)),
        )
        best_c_mode = {
            mm: select_best_policy(sub_c[sub_c["mode"] == mm], fpr_cap, extra_fpr_cap) for mm in MODES
        }
        _eval_strategy(
            f"{cand}__val_per_mode",
            lambda m, f, bm=best_c_mode: (bm[m]["candidate"], _rule_from_dict(bm[m])),
        )

    for variant in DEFAULT_VARIANTS.keys():
        for s in seeds:
            cand = f"{variant}__seed{s}"
            _eval_strategy(f"{cand}__legacy", lambda m, f, c=cand: (c, LEGACY_RULE))
            sub_cs = val_df_seeds[s][val_df_seeds[s]["candidate"].isin(["baseline_guard0.8", cand])]
            best_cs_uni = select_best_policy(sub_cs, fpr_cap, extra_fpr_cap)
            _eval_strategy(
                f"{cand}__val_unified",
                lambda m, f, b=best_cs_uni: (b["candidate"], _rule_from_dict(b)),
            )

    fold_df = pd.DataFrame(all_fold_rows)
    cycle_df = pd.DataFrame(all_cycle_rows)
    boot_df = compute_cascade_bootstrap(cycle_df)
    summary_df = summarize_cascade(fold_df, boot_df)

    fold_df.to_csv(reports_dir / "cascade_folds.csv", index=False)
    cycle_df.to_csv(reports_dir / "cascade_cycles.csv", index=False)
    boot_df.to_csv(reports_dir / "cascade_bootstrap.csv", index=False)
    summary_df.to_csv(reports_dir / "cascade_summary.csv", index=False)

    return {
        "locked": locked,
        "summary": summary_df,
        "bootstrap": boot_df,
    }


def self_test() -> None:
    """Fast unit test verifying causal_running_min, O(N) vs brute-force LOCO, and guard0.8 parity."""
    # 1. Test causal_running_min
    scores = np.array([0.9, 0.8, 0.2, 0.95, 0.92, 0.91, 0.7])
    groups = np.array([0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(causal_running_min(scores, groups, 1), scores)
    s2 = causal_running_min(scores, groups, 2)
    assert s2[0] == -np.inf and math.isclose(s2[1], 0.8) and math.isclose(s2[2], 0.2)
    assert s2[3] == -np.inf and math.isclose(s2[4], 0.92) and math.isclose(s2[5], 0.91) and math.isclose(s2[6], 0.7)
    s3 = causal_running_min(scores, groups, 3)
    assert s3[0] == -np.inf and s3[1] == -np.inf and math.isclose(s3[2], 0.2)
    assert s3[3] == -np.inf and s3[4] == -np.inf and math.isclose(s3[5], 0.91) and math.isclose(s3[6], 0.7)

    # 2. Verify guard0.8 va reconstruction + te parity + O(N) LOCO == brute-force LOCO on fold 0
    for mode in MODES:
        a = load_hrss_mode(mode)
        ctx = load_fold_context(mode, 0, a)
        hist = np.load(REVISION_DIR / f"diffusion/tables/{mode}_0.npz")
        v_scores = [np.split(np.asarray(hist[f"{m}_smote"], dtype=np.float64), [len(ctx["va"])])[0] for m in MODELS]
        for rule in (
            ConfirmationRule("test_k1", "mean", 1, 0.0, "both"),
            ConfirmationRule("test_k2", "mean", 2, 0.02, "both"),
            ConfirmationRule("test_k3", "min", 3, 0.05, "both"),
            LEGACY_RULE,
        ):
            res = compute_loco_validation_metrics(
                va_idx=ctx["va"],
                paired_va=ctx["paired_va"],
                g_full=ctx["g_full"],
                y_full=ctx["y_full"],
                guard_va=ctx["guard_va"],
                model_scores_va=v_scores,
                rule=rule,
                verify_bruteforce=True,
            )
            assert 0.0 <= res["val_fpr_s0"] <= 1.0 and 0.0 <= res["val_fpr_s1"] <= 1.0
    print("select_and_integrate.py self-test PASSED (causal running min, guard0.8 parity, exact LOCO equivalence).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly validation-only selection and guard0.8 cascade integration.")
    parser.add_argument("--self-test", action="store_true", help="Run unit tests without requiring trained outputs.")
    parser.add_argument("--outputs-dir", type=Path, default=None, help="Root outputs directory.")
    parser.add_argument("--reports-dir", type=Path, default=HERE / "reports", help="Output reports directory.")
    parser.add_argument("--fpr-cap", type=float, default=VAL_FPR_CAP, help="Validation LOCO max fold FPR cap.")
    parser.add_argument("--extra-fpr-cap", type=float, default=VAL_EXTRA_FPR_CAP, help="Validation LOCO extra FPR cap.")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    seeds, default_out = get_seeds_and_output_root()
    outputs_root = args.outputs_dir or default_out
    result = run_pipeline(
        outputs_root=outputs_root,
        reports_dir=args.reports_dir,
        seeds=seeds,
        fpr_cap=args.fpr_cap,
        extra_fpr_cap=args.extra_fpr_cap,
    )
    print("=== LOCKED VALIDATION-ONLY SELECTIONS (ENSEMBLE) ===")
    print(json.dumps(result["locked"]["ensemble"], indent=2))
    print("\n=== TEST CASCADE SUMMARY (SELECTED & BASELINE) ===")
    s = result["summary"]
    keep = s["strategy"].isin([
        "baseline_guard0.8",
        "val_sel_ens_unified",
        "val_sel_ens_per_mode",
        "val_sel_ens_fold_local",
    ])
    print(
        s[keep][
            ["mode", "shift", "strategy", "mean_f1", "delta_pooled_f1", "ci_low", "ci_high", "max_fpr", "passes_fpr_1pct", "extra_tp", "extra_fp", "power_recall"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
