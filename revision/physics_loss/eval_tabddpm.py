"""Downstream CPU classifier evaluator for multi-seed TabDDPM (`tabddpm_base` & `tabddpm_phys`).

Protocol (exact parity with `revision/physics/evaluate.py`):
  - Integer-rounded 18 sensor inputs only (zero decimal/timestamp/future leakage).
  - Equalized training classes: `[x_train; samples]` with `2 * sum(Y) == len(Y)`.
  - 100-tree `RandomForestClassifier`, `XGBClassifier`, and `LGBMClassifier` (`random_state=42`) on CPU.
  - Validation-F1 thresholding (`cutoff(y_val, val_scores)`) strictly on validation fold.
  - Saves both validation and test probabilities (`[val, test]`) in standardized `.npz` files
    matching `@architect` / `@selector` schema (`outputs/tabddpm/eval/{variant}/seed_{seed_id}/{mode}_{fold}.npz`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from common import (
    CLASSIFIER_NAMES,
    CLASSIFIER_SEED,
    FOLDS,
    MODES,
    OUTPUTS_DIR,
    SEED_IDS,
    FoldCase,
    classification_metrics,
    cutoff,
    ensure_dirs,
    eval_path,
    gen_path,
    iter_cases,
    save_eval_npz,
)
from quality import evaluate_quality


def fit_and_score_classifiers(
    x_train: np.ndarray,
    y_train: np.ndarray,
    samples: np.ndarray,
    x_eval: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Train RF, XGB, and LGB on equalized integer-rounded `[x_train; samples]` and score `x_eval`."""
    assert np.all(x_train == np.rint(x_train)), "x_train must be integer-rounded."
    assert np.all(samples == np.rint(samples)), "samples must be integer-rounded."
    assert np.all(x_eval == np.rint(x_eval)), "x_eval must be integer-rounded."

    X = np.vstack([x_train, samples])
    Y = np.r_[y_train, np.ones(len(samples), dtype=int)]
    assert 2 * int(Y.sum()) == len(Y), f"Expected equalized classes, got pos={Y.sum()} total={len(Y)}"

    learners = [
        ("RF", RandomForestClassifier(n_estimators=100, random_state=CLASSIFIER_SEED, n_jobs=2)),
        ("XGB", XGBClassifier(n_estimators=100, random_state=CLASSIFIER_SEED, n_jobs=2)),
        ("LGB", LGBMClassifier(n_estimators=100, random_state=CLASSIFIER_SEED, n_jobs=2, verbosity=-1)),
    ]

    scores: Dict[str, np.ndarray] = {}
    for name, alg in learners:
        if name == "LGB":
            X_fit = pd.DataFrame(X)
            X_tgt = pd.DataFrame(x_eval)
        else:
            X_fit = np.asarray(X)
            X_tgt = np.asarray(x_eval)
        prob = alg.fit(X_fit, Y).predict_proba(X_tgt)[:, 1]
        scores[name] = np.asarray(prob, dtype=np.float64)
    return scores


def evaluate_one(
    case: FoldCase,
    *,
    variant: str,
    seed_id: int,
    overwrite: bool = False,
) -> List[Dict[str, object]]:
    """Evaluate one `(variant, seed_id, mode, fold)` generator output."""
    g_path = gen_path("tabddpm", variant, seed_id, case.mode, case.fold)
    if not g_path.exists():
        raise FileNotFoundError(f"Missing generator output: {g_path}")

    e_path = eval_path("tabddpm", variant, seed_id, case.mode, case.fold)

    with np.load(g_path) as d:
        np.testing.assert_array_equal(d["train"], case.tr)
        np.testing.assert_array_equal(d["val"], case.va)
        np.testing.assert_array_equal(d["test"], case.te)
        assert str(d["sha"]) == str(case.data["sha"])
        seed = int(d["seed"])
        samples = d["samples"].astype(np.float64)
        assert samples.shape == (case.n_gen, 18)
        quality_dict = (
            json.loads(str(d["quality_json"]))
            if "quality_json" in d.files
            else evaluate_quality(case.x_train, case.y_train, samples)
        )

    n_val = len(case.va)
    if e_path.exists() and not overwrite:
        with np.load(e_path) as ed:
            np.testing.assert_array_equal(ed["train"], case.tr)
            np.testing.assert_array_equal(ed["val"], case.va)
            np.testing.assert_array_equal(ed["test"], case.te)
            scores_by_clf = {clf: ed[clf].astype(np.float64) for clf in CLASSIFIER_NAMES}
            thresholds_by_clf = {clf: float(ed[f"{clf}_thr"]) for clf in CLASSIFIER_NAMES}
            eval_sec = float(ed["eval_seconds"])
        status = "cached"
    else:
        t0 = time.monotonic()
        x_eval = np.vstack([case.x_val, case.x_test])
        scores_by_clf = fit_and_score_classifiers(case.x_train, case.y_train, samples, x_eval)
        thresholds_by_clf = {
            clf: cutoff(case.y_val, scores_by_clf[clf][:n_val])
            for clf in CLASSIFIER_NAMES
        }
        eval_sec = time.monotonic() - t0
        save_eval_npz(
            e_path,
            case=case,
            variant=variant,
            seed_id=seed_id,
            seed=seed,
            scores_by_clf=scores_by_clf,
            thresholds_by_clf=thresholds_by_clf,
            quality_dict=quality_dict,
            eval_seconds=eval_sec,
        )
        status = "ran"

    rows: List[Dict[str, object]] = []
    te_events = case.data["e"][case.te]
    va_events = case.data["e"][case.va]
    for clf in CLASSIFIER_NAMES:
        val_s = scores_by_clf[clf][:n_val]
        test_s = scores_by_clf[clf][n_val:]
        thr = thresholds_by_clf[clf]
        val_m = classification_metrics(case.y_val, val_s, thr, va_events)
        test_m = classification_metrics(case.y_test, test_s, thr, te_events)
        rows.append(
            dict(
                variant=variant,
                seed_id=seed_id,
                seed=seed,
                mode=case.mode,
                fold=case.fold,
                classifier=clf,
                val_f1=val_m["f1"],
                val_ap=val_m["ap"],
                val_fpr=val_m["fpr"],
                eval_seconds=eval_sec,
                **test_m,
                **{f"q_{k}": v for k, v in quality_dict.items()},
            )
        )
    mean_f1 = float(np.mean([r["f1"] for r in rows]))
    mean_vf1 = float(np.mean([r["val_f1"] for r in rows]))
    print(
        f"  [{status:6s}] {variant:12s} s{seed_id} {case.mode[:3]}_{case.fold} "
        f"t={eval_sec:4.1f}s val_f1={mean_vf1:.4f} test_f1={mean_f1:.4f} "
        f"(RF={rows[0]['f1']:.4f} XGB={rows[1]['f1']:.4f} LGB={rows[2]['f1']:.4f})",
        flush=True,
    )
    return rows


def summarize(df: pd.DataFrame) -> Dict[str, object]:
    """Compute multi-seed mean ± std summaries per (variant, mode)."""
    summary: Dict[str, object] = {}
    for (variant, mode), grp in df.groupby(["variant", "mode"]):
        # Per-seed mean across 5 folds x 3 classifiers (15 evaluations, matching revision/physics)
        per_seed = grp.groupby("seed_id").agg(
            f1=("f1", "mean"),
            val_f1=("val_f1", "mean"),
            ap=("ap", "mean"),
            auc=("auc", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            fpr=("fpr", "mean"),
        )
        # Quality metrics: deduplicate across the 3 classifiers per fold
        q_grp = grp.drop_duplicates(subset=["seed_id", "fold"])
        q_cols = [c for c in q_grp.columns if c.startswith("q_")]
        q_per_seed = q_grp.groupby("seed_id")[q_cols].mean()

        entry: Dict[str, object] = {
            "n_seeds": int(len(per_seed)),
            "n_eval_rows": int(len(grp)),
            "per_seed_f1": {str(int(s)): float(v) for s, v in per_seed["f1"].items()},
            "per_seed_val_f1": {str(int(s)): float(v) for s, v in per_seed["val_f1"].items()},
        }
        for col in ("f1", "val_f1", "ap", "auc", "precision", "recall", "fpr"):
            vals = per_seed[col].values
            entry[f"{col}_mean"] = float(np.mean(vals))
            entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for col in q_cols:
            vals = q_per_seed[col].values
            k = col[2:]
            entry[f"{k}_mean"] = float(np.mean(vals))
            entry[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[f"{variant}__{mode}"] = entry
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate multi-seed TabDDPM downstream classifiers on CPU.")
    p.add_argument(
        "--variants",
        nargs="+",
        default=["tabddpm_base", "tabddpm_phys"],
        choices=["tabddpm_base", "tabddpm_phys"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEED_IDS))
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    cases = list(iter_cases(modes=args.modes, folds=args.folds, verify_preserved=True))

    print(
        f"[eval_tabddpm] variants={args.variants} seeds={args.seeds} "
        f"modes={args.modes} folds={args.folds}",
        flush=True,
    )
    t_all = time.monotonic()
    all_rows: List[Dict[str, object]] = []
    for variant in args.variants:
        for seed_id in args.seeds:
            for case in cases:
                all_rows.extend(
                    evaluate_one(case, variant=variant, seed_id=seed_id, overwrite=args.overwrite)
                )

    df = pd.DataFrame(all_rows)
    out_dir = OUTPUTS_DIR / "tabddpm"
    csv_path = out_dir / "tabddpm_eval_metrics.csv"
    df.to_csv(csv_path, index=False)

    summary = summarize(df)
    summary_path = out_dir / "tabddpm_eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    elapsed = time.monotonic() - t_all
    print(f"\n[eval_tabddpm] Done in {elapsed:.1f}s ({elapsed/60.0:.2f}m). Summary:", flush=True)
    for key, s in sorted(summary.items()):
        print(
            f"  {key:26s} | F1={s['f1_mean']*100:5.2f}±{s['f1_std']*100:4.2f}% "
            f"| AP={s['ap_mean']*100:5.2f}±{s['ap_std']*100:4.2f}% "
            f"| unseen_pv={s['unseen_pair_pos_mean']*100:5.2f}% "
            f"| corr={s['corr_mae_mean']:.4f} "
            f"| rail_c={s['hr_hl_corr_mae_mean']:.4f} "
            f"| pv_res={s['pv_residual_mae_mean']:.4f} "
            f"| uniq={s['unique_ratio_mean']*100:5.2f}% "
            f"| copy={s['copy_positive_mean']*100:4.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
