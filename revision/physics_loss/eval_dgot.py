"""Downstream CPU classifier evaluation (RF, XGBoost, LightGBM) for multi-seed
DGOT synthetic datasets (`dgot_base`, `dgot_phys`).

Follows the exact protocol of `revision/physics/evaluate.py`:
  - 18 integer-rounded sensor channels only (zero decimal leakage)
  - Equalized training classes: [x_train; samples] with 2 * sum(Y) == len(Y)
  - 100-tree RF, XGBoost, LightGBM (`random_state=42`) on CPU
  - Strictly validation-F1 optimal threshold (`cutoff(y_val, scores_val)`)
  - Saves standardized `.npz` with `[val, test]` probabilities for @selector.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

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
    fold_seed,
    gen_path,
    iter_cases,
    save_eval_npz,
)
from quality import evaluate_quality

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def fit_and_predict_classifiers(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_syn: np.ndarray,
    x_eval: np.ndarray,
    n_jobs: int = 2,
) -> Dict[str, np.ndarray]:
    """Train 100-tree RF, XGB, LGB on equalized integer-rounded data and return `[val, test]` probs."""
    assert np.all(x_train == np.rint(x_train)), "x_train must be integer-rounded."
    assert np.all(z_syn == np.rint(z_syn)), "z_syn must be integer-rounded."
    assert np.all(x_eval == np.rint(x_eval)), "x_eval must be integer-rounded."

    X_aug = np.vstack([x_train, z_syn])
    Y_aug = np.r_[y_train, np.ones(len(z_syn), dtype=int)]
    assert 2 * int(Y_aug.sum()) == len(Y_aug), "Augmented training classes must be equalized."

    learners = [
        ("RF", RandomForestClassifier(n_estimators=100, random_state=CLASSIFIER_SEED, n_jobs=n_jobs)),
        ("XGB", XGBClassifier(n_estimators=100, random_state=CLASSIFIER_SEED, n_jobs=n_jobs)),
        ("LGB", LGBMClassifier(n_estimators=100, random_state=CLASSIFIER_SEED, n_jobs=n_jobs, verbosity=-1)),
    ]

    scores: Dict[str, np.ndarray] = {}
    for name, clf in learners:
        if name == "LGB":
            clf.fit(pd.DataFrame(X_aug), Y_aug)
            probs = clf.predict_proba(pd.DataFrame(x_eval))[:, 1]
        else:
            clf.fit(np.asarray(X_aug), Y_aug)
            probs = clf.predict_proba(np.asarray(x_eval))[:, 1]
        probs = np.asarray(probs, dtype=np.float64)
        assert np.isfinite(probs).all(), f"Non-finite probabilities from {name}"
        scores[name] = probs
    return scores


def evaluate_case(
    case: FoldCase,
    *,
    variant: str,
    seed_id: int,
    n_jobs: int = 2,
    overwrite: bool = False,
) -> List[Dict[str, object]]:
    g_path = gen_path("dgot", variant, seed_id, case.mode, case.fold)
    e_path = eval_path("dgot", variant, seed_id, case.mode, case.fold)
    seed = fold_seed(case.mode, case.fold, seed_id)

    assert g_path.exists(), f"Missing generator output: {g_path}"
    with np.load(g_path) as gen_d:
        np.testing.assert_array_equal(gen_d["train"], case.tr)
        np.testing.assert_array_equal(gen_d["val"], case.va)
        np.testing.assert_array_equal(gen_d["test"], case.te)
        assert int(gen_d["seed"]) == seed
        assert str(gen_d["sha"]) == str(case.data["sha"])
        samples = gen_d["samples"].astype(np.float64)
        quality_dict = json.loads(str(gen_d["quality_json"]))

    assert samples.shape == (case.n_gen, 18) and np.all(samples == np.rint(samples))

    if e_path.exists() and not overwrite:
        with np.load(e_path) as ed:
            np.testing.assert_array_equal(ed["train"], case.tr)
            np.testing.assert_array_equal(ed["val"], case.va)
            np.testing.assert_array_equal(ed["test"], case.te)
            assert int(ed["seed"]) == seed
            scores_by_clf = {clf: ed[clf].astype(np.float64) for clf in CLASSIFIER_NAMES}
            thresholds_by_clf = {clf: float(ed[f"{clf}_thr"]) for clf in CLASSIFIER_NAMES}
            eval_seconds = float(ed["eval_seconds"])
            skipped = True
    else:
        t0 = time.monotonic()
        x_eval = case.data["x"][np.r_[case.va, case.te]]
        scores_by_clf = fit_and_predict_classifiers(
            case.x_train, case.y_train, samples, x_eval, n_jobs=n_jobs
        )
        n_val = len(case.va)
        thresholds_by_clf = {
            clf: cutoff(case.y_val, scores_by_clf[clf][:n_val])
            for clf in CLASSIFIER_NAMES
        }
        # Re-verify quality metrics if not already complete
        if not quality_dict:
            quality_dict = evaluate_quality(case.x_train, case.y_train, samples)
        eval_seconds = time.monotonic() - t0

        save_eval_npz(
            e_path,
            case=case,
            variant=variant,
            seed_id=seed_id,
            seed=seed,
            scores_by_clf=scores_by_clf,
            thresholds_by_clf=thresholds_by_clf,
            quality_dict=quality_dict,
            eval_seconds=eval_seconds,
        )
        skipped = False

    n_val = len(case.va)
    rows: List[Dict[str, object]] = []
    for clf in CLASSIFIER_NAMES:
        val_s = scores_by_clf[clf][:n_val]
        test_s = scores_by_clf[clf][n_val:]
        thr = thresholds_by_clf[clf]
        val_m = classification_metrics(case.y_val, val_s, thr, case.data["e"][case.va])
        test_m = classification_metrics(case.y_test, test_s, thr, case.data["e"][case.te])
        rows.append(
            dict(
                variant=variant,
                seed_id=seed_id,
                seed=seed,
                mode=case.mode,
                fold=case.fold,
                model=clf,
                val_f1=val_m["f1"],
                val_ap=val_m["ap"],
                val_fpr=val_m["fpr"],
                eval_seconds=eval_seconds,
                skipped=skipped,
                **test_m,
            )
        )
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate multi-seed DGOT outputs with RF, XGB, LGB.")
    p.add_argument("--variants", nargs="+", default=["dgot_base", "dgot_phys"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEED_IDS))
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    p.add_argument("--n-jobs", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_dirs()
    t0 = time.monotonic()

    cases = list(iter_cases(modes=args.modes, folds=args.folds, verify_preserved=True))
    all_rows: List[Dict[str, object]] = []
    quality_rows: List[Dict[str, object]] = []

    for variant in args.variants:
        for seed_id in args.seeds:
            for case in cases:
                rows = evaluate_case(
                    case,
                    variant=variant,
                    seed_id=seed_id,
                    n_jobs=args.n_jobs,
                    overwrite=args.overwrite,
                )
                all_rows.extend(rows)

                g_path = gen_path("dgot", variant, seed_id, case.mode, case.fold)
                with np.load(g_path) as gd:
                    q = json.loads(str(gd["quality_json"]))
                    q["variant"] = variant
                    q["seed_id"] = seed_id
                    q["seed"] = int(gd["seed"])
                    q["mode"] = case.mode
                    q["fold"] = case.fold
                    q["seconds"] = float(gd["seconds"])
                    q["overflow"] = float(gd["overflow"])
                    q["phys_weight"] = float(gd["phys_weight"])
                    quality_rows.append(q)

                f1s = {r["model"]: r["f1"] for r in rows}
                tag = "SKIP" if rows[0]["skipped"] else f"{rows[0]['eval_seconds']:.1f}s"
                print(
                    f"  eval {variant} s{seed_id} {case.mode[:3]}_{case.fold} [{tag}] | "
                    f"RF={f1s['RF']:.4f} XGB={f1s['XGB']:.4f} LGB={f1s['LGB']:.4f} "
                    f"mean={np.mean(list(f1s.values())):.4f}",
                    flush=True,
                )

    df = pd.DataFrame(all_rows)
    qdf = pd.DataFrame(quality_rows)

    out_dir = OUTPUTS_DIR / "dgot"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "dgot_eval_folds.csv", index=False)
    qdf.to_csv(out_dir / "dgot_quality_folds.csv", index=False)

    # Per-seed summary and across-seed mean +/- std
    seed_means = df.groupby(["variant", "mode", "seed_id"])[["val_f1", "f1", "ap", "precision", "recall", "fpr", "auc"]].mean()
    summary = seed_means.groupby(["variant", "mode"]).agg(["mean", "std"])
    summary.to_csv(out_dir / "dgot_summary.csv")

    q_cols = [
        "unseen_pair_pos",
        "unseen_pair_all",
        "corr_mae",
        "hr_hl_corr_mae",
        "pv_residual_mae",
        "pv_manifold_dist",
        "zero_activity_mismatch",
        "rail_gap_gt10",
        "unique_ratio",
        "copy_positive",
        "wasserstein_pos",
        "overflow",
        "seconds",
    ]
    q_seed = qdf.groupby(["variant", "mode", "seed_id"])[q_cols].mean()
    q_summary = q_seed.groupby(["variant", "mode"]).agg(["mean", "std"])
    q_summary.to_csv(out_dir / "dgot_quality_summary.csv")

    print(f"\n[eval_dgot] Finished {len(df)} classifier evaluations in {time.monotonic() - t0:.1f}s.", flush=True)
    print("\n=== Standalone Test F1 / AP / FPR (mean +/- std across seeds) ===")
    for (variant, mode), grp in seed_means.groupby(["variant", "mode"]):
        print(
            f"  {variant:12s} {mode:9s} | "
            f"val_F1={grp['val_f1'].mean():.4f}±{grp['val_f1'].std(ddof=1):.4f} "
            f"test_F1={grp['f1'].mean():.4f}±{grp['f1'].std(ddof=1):.4f} "
            f"AP={grp['ap'].mean():.4f}±{grp['ap'].std(ddof=1):.4f} "
            f"FPR={grp['fpr'].mean():.4f}±{grp['fpr'].std(ddof=1):.4f}"
        )
    print("\n=== Synthetic Quality (mean across seeds & folds) ===")
    print(qdf.groupby(["variant", "mode"])[
        ["unseen_pair_pos", "corr_mae", "hr_hl_corr_mae", "pv_residual_mae", "pv_manifold_dist", "unique_ratio", "copy_positive"]
    ].mean().round(4))


if __name__ == "__main__":
    main()
