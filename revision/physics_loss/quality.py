"""Comprehensive synthetic sample quality evaluator for HRSS 18-channel data.

All reference statistics, empirical pair tables, and physical PV predictors are
computed STRICTLY from the fold's training split `(x_train, y_train)` (NEVER val/test).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from common import DRIVE_TRIPLETS, SENSOR_BLOCKS
from physics_loss import PhysicsSensorLoss


def _corr_matrix(x: np.ndarray) -> np.ndarray:
    """Exact parity with revision/physics/evaluate.py correlation helper."""
    centered = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
    return (centered.T @ centered) / len(x)


def _unseen_rate(ref: np.ndarray, query: np.ndarray) -> float:
    valid = set(map(tuple, ref))
    return float(np.mean([tuple(row) not in valid for row in query]))


def evaluate_quality(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_syn: np.ndarray,
    *,
    physics_module: PhysicsSensorLoss | None = None,
) -> Dict[str, float]:
    """Compute physical fidelity, correlation, support, and diversity metrics.

    Args:
        x_train: Integer-rounded `(N_tr, 18)` training fold sensors.
        y_train: Binary `(N_tr,)` training fold labels.
        z_syn: Integer-rounded `(N_gen, 18)` synthetic positive samples.
        physics_module: Optional train-fold-fitted `PhysicsSensorLoss` to avoid
            re-fitting the Ridge PV predictors.

    Returns:
        Dictionary of scalar float metrics (JSON-serializable).
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=int)
    z = np.asarray(z_syn, dtype=np.float64)
    assert x_tr.ndim == 2 and x_tr.shape[1] == 18
    assert z.ndim == 2 and z.shape[1] == 18
    assert np.isfinite(z).all() and np.all(z == np.rint(z)), "z_syn must be finite and integer-rounded."
    assert np.all(x_tr == np.rint(x_tr)), "x_train must be integer-rounded."

    pos = x_tr[y_tr == 1]
    std_tr = np.maximum(x_tr.std(axis=0), 1.0)
    std_pos = np.maximum(pos.std(axis=0), 1.0)
    scales_tr = np.maximum(np.ptp(x_tr, axis=0), 1.0)

    # 1. Power-Voltage pair support (against positive train AND full train)
    unseen_pv_pos = float(np.mean([
        _unseen_rate(pos[:, [pw, v]], z[:, [pw, v]])
        for _, pw, v in DRIVE_TRIPLETS
    ]))
    unseen_pv_all = float(np.mean([
        _unseen_rate(x_tr[:, [pw, v]], z[:, [pw, v]])
        for _, pw, v in DRIVE_TRIPLETS
    ]))
    unseen_rail_pairs_pos = float(np.mean([
        _unseen_rate(pos[:, [pw, v]], z[:, [pw, v]])
        for _, pw, v in DRIVE_TRIPLETS[4:]
    ]))

    # 2. Sensor block & HR-HL 6-channel rail support (exact parity with revision/physics/evaluate.py)
    worst_block_pos = float(max(
        _unseen_rate(pos[:, b], z[:, b]) for b in SENSOR_BLOCKS
    ))
    unseen_rails_pos = _unseen_rate(pos[:, 12:18], z[:, 12:18])

    # 3. Correlation structure (full 18x18 and HR-HL 6x6)
    c_pos = _corr_matrix(pos)
    c_syn = _corr_matrix(z)
    corr_mae = float(np.abs(c_pos - c_syn).mean())
    hr_hl_corr_mae = float(np.abs(c_pos[12:18, 12:18] - c_syn[12:18, 12:18]).mean())

    # 4. Physical Power-Voltage residuals (train-positive-fitted polynomial Ridge)
    if physics_module is None:
        physics_module = PhysicsSensorLoss.from_train_fold(x_tr, y_tr, device="cpu")
    pv_residual_mae, _ = physics_module.predict_pv_residuals_np(z)
    pv_residual_mae_real, _ = physics_module.predict_pv_residuals_np(pos)

    # 5. Continuous Power-Voltage manifold distance (standardized nearest unique pos pair)
    pv_dists = []
    zero_mismatches = []
    for _, pw, v in DRIVE_TRIPLETS:
        uniq_pos = np.unique(pos[:, [pw, v]], axis=0)
        s_pv = std_pos[[pw, v]]
        tree = cKDTree(uniq_pos / s_pv)
        d_nn, _ = tree.query(z[:, [pw, v]] / s_pv, k=1)
        pv_dists.append(float(np.mean(d_nn)))
        zero_mismatches.append(float(np.mean((z[:, pw] == 0) != (z[:, v] == 0))))
    pv_manifold_dist = float(np.mean(pv_dists))
    zero_activity_mismatch = float(np.mean(zero_mismatches))

    # 6. HR-HL rail position gap diagnostic (matching revision/diffusion/quality.py)
    rail_gap_gt10 = float(np.mean(np.abs(z[:, 12] - z[:, 15]) > 10.0))
    rail_gap_gt10_real = float(np.mean(np.abs(pos[:, 12] - pos[:, 15]) > 10.0))

    # 7. Diversity, memorization, and marginal fidelity
    keys = list(map(tuple, z))
    pos_rows = set(map(tuple, pos))
    tr_rows = set(map(tuple, x_tr))
    unique_ratio = float(len(set(keys)) / len(keys))
    copy_positive = float(np.mean([row in pos_rows for row in keys]))
    copy_train = float(np.mean([row in tr_rows for row in keys]))

    pos_tree = cKDTree(pos / std_tr)
    median_nearest_pos = float(np.median(pos_tree.query(z / std_tr, k=1)[0]))

    wasserstein_pos = float(np.mean([
        wasserstein_distance(u, v) / s
        for u, v, s in zip(pos.T, z.T, scales_tr)
    ]))

    return dict(
        n_samples=int(len(z)),
        unseen_pair_pos=unseen_pv_pos,
        unseen_pair_all=unseen_pv_all,
        unseen_rail_pairs_pos=unseen_rail_pairs_pos,
        worst_block_pos=worst_block_pos,
        unseen_rails_pos=unseen_rails_pos,
        corr_mae=corr_mae,
        hr_hl_corr_mae=hr_hl_corr_mae,
        pv_residual_mae=float(pv_residual_mae),
        pv_residual_mae_real=float(pv_residual_mae_real),
        pv_manifold_dist=pv_manifold_dist,
        zero_activity_mismatch=zero_activity_mismatch,
        rail_gap_gt10=rail_gap_gt10,
        rail_gap_gt10_real=rail_gap_gt10_real,
        unique_ratio=unique_ratio,
        copy_positive=copy_positive,
        copy_train=copy_train,
        median_nearest_pos=median_nearest_pos,
        wasserstein_pos=wasserstein_pos,
    )
