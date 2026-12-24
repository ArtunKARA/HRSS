"""Shared configuration, data loading, split verification, scaling, and I/O schema
for the HRSS differentiable physics-loss diffusion study.

Strict preservation rule: never writes outside `revision/physics_loss/`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Sequence, Tuple

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
import pandas as pd
from sklearn import metrics as sk_metrics
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
REVISION_DIR = ROOT.parent
REPO_ROOT = REVISION_DIR.parent
DATA_DIR = REPO_ROOT / "Data"
DIFFUSION_DIR = REVISION_DIR / "diffusion"
UPSTREAM_DIR = DIFFUSION_DIR / "upstream"
PHYSICS_DIR = REVISION_DIR / "physics"
OUTPUTS_DIR = ROOT / "outputs"
TABLES_DIR = ROOT / "tables"
REPORTS_DIR = ROOT / "reports"
VERIFICATION_DIR = ROOT / "verification"

# Ensure upstream helper packages (einops, tqdm) are importable when needed.
for _p in (UPSTREAM_DIR / "einops-src", UPSTREAM_DIR / "tqdm-src", REVISION_DIR):
    _s = str(_p)
    if _p.exists() and _s not in sys.path:
        sys.path.insert(0, _s)

# Dataset & sensor channel layout (18 integer sensor channels)
MODES: Tuple[str, str] = ("standard", "optimized")
FOLDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
SPLIT_SEED: int = 42
CLASSIFIER_SEED: int = 42
CLASSIFIER_NAMES: Tuple[str, str, str] = ("RF", "XGB", "LGB")

# Multi-seed generator schedule: seed_id=0 matches revision/physics/train.py exactly
SEED_IDS: Tuple[int, int, int] = (0, 1, 2)
SEED_BASE: int = 1200
SEED_MODE_STRIDE: int = 100
SEED_ID_STRIDE: int = 1000

# Matched training budgets
DGOT_STEPS: int = 1280
TABDDPM_STEPS: int = 4096
BATCH_SIZE: int = 64

# 18 sensor channels: 6 drives x (Position [Weg], Power, Voltage)
CHANNEL_NAMES: Tuple[str, ...] = (
    "I_w_BLO_Weg", "O_w_BLO_power", "O_w_BLO_voltage",
    "I_w_BHL_Weg", "O_w_BHL_power", "O_w_BHL_voltage",
    "I_w_BHR_Weg", "O_w_BHR_power", "O_w_BHR_voltage",
    "I_w_BRU_Weg", "O_w_BRU_power", "O_w_BRU_voltage",
    "I_w_HR_Weg", "O_w_HR_power", "O_w_HR_voltage",
    "I_w_HL_Weg", "O_w_HL_power", "O_w_HL_voltage",
)
DRIVES: Tuple[str, ...] = ("BLO", "BHL", "BHR", "BRU", "HR", "HL")
DRIVE_TRIPLETS: Tuple[Tuple[int, int, int], ...] = tuple((3 * d, 3 * d + 1, 3 * d + 2) for d in range(6))
POS_COLS: Tuple[int, ...] = (0, 3, 6, 9, 12, 15)
POWER_COLS: Tuple[int, ...] = (1, 4, 7, 10, 13, 16)
VOLTAGE_COLS: Tuple[int, ...] = (2, 5, 8, 11, 14, 17)
HR_COLS: Tuple[int, int, int] = (12, 13, 14)
HL_COLS: Tuple[int, int, int] = (15, 16, 17)
RAIL_COLS: Tuple[int, ...] = (12, 13, 14, 15, 16, 17)
SENSOR_BLOCKS: Tuple[slice, ...] = (
    slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 18),
)

PHYSICS_LOSS_NAMES: Tuple[str, ...] = ("total", "corr", "pv", "rail", "pair", "bound")


@dataclass(frozen=True)
class FoldCase:
    mode: str
    fold: int
    data: Dict[str, object]
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray

    @property
    def x_train(self) -> np.ndarray:
        return self.data["x"][self.tr]

    @property
    def y_train(self) -> np.ndarray:
        return self.data["y"][self.tr]

    @property
    def x_val(self) -> np.ndarray:
        return self.data["x"][self.va]

    @property
    def y_val(self) -> np.ndarray:
        return self.data["y"][self.va]

    @property
    def x_test(self) -> np.ndarray:
        return self.data["x"][self.te]

    @property
    def y_test(self) -> np.ndarray:
        return self.data["y"][self.te]

    @property
    def n_gen(self) -> int:
        y = self.y_train
        return int(len(y) - 2 * int(y.sum()))


def fold_seed(mode: str, fold: int, seed_id: int) -> int:
    """Deterministic generator seed matching revision/physics/train.py at seed_id=0."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if fold not in FOLDS:
        raise ValueError(f"Unknown fold: {fold}")
    return int(SEED_BASE + fold + SEED_MODE_STRIDE * MODES.index(mode) + SEED_ID_STRIDE * int(seed_id))


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch (CPU + CUDA) random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(prefer_cuda: bool = True):
    """Return (torch.device, human_label) safely."""
    import torch
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    return torch.device("cpu"), "CPU"


def ensure_dirs() -> None:
    """Create standard output subdirectories strictly inside revision/physics_loss/."""
    for sub in (
        OUTPUTS_DIR / "dgot",
        OUTPUTS_DIR / "tabddpm",
        TABLES_DIR,
        REPORTS_DIR,
        VERIFICATION_DIR,
    ):
        sub.mkdir(parents=True, exist_ok=True)


def read_mode(mode: str, round_int: bool = True) -> Dict[str, object]:
    """Read raw HRSS CSV from repo Data/ directory regardless of CWD.

    Matches `revision/experiment.py:read` exactly and applies `np.rint` to the
    18 sensor channels by default (eliminating decimal/fractional leakage).
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    path = DATA_DIR / f"HRSS_anomalous_{mode}.csv"
    df = pd.read_csv(path)
    assert df.shape[1] == 20 and list(df.columns[:2]) == ["Timestamp", "Labels"]
    assert tuple(df.columns[2:]) == CHANNEL_NAMES, f"Unexpected columns: {list(df.columns[2:])}"
    assert np.isfinite(df.values).all() and set(df.Labels) == {0, 1}
    g = df.Timestamp.diff().lt(0).cumsum()
    assert df.Timestamp[g.ne(g.shift())].eq(0).all()
    e = (g.ne(g.shift()) | df.Labels.ne(df.Labels.shift())).cumsum()
    x = df.iloc[:, 2:].values.astype(np.float64)
    if round_int:
        x = np.rint(x)
    raw_bytes = path.read_bytes()
    return dict(
        x=x,
        y=df.Labels.values.astype(int),
        t=df.Timestamp.values,
        g=g.values.astype(int),
        e=e.values.astype(int),
        sha=hashlib.sha256(raw_bytes).hexdigest(),
        lf=hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest(),
    )


def group_partitions(data: Dict[str, object]) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact 5-fold GroupKFold(5, shuffle=True, random_state=42) train/val/test rotation."""
    splitter = GroupKFold(5, shuffle=True, random_state=SPLIT_SEED)
    folds = [test for _, test in splitter.split(data["x"], data["y"], data["g"])]
    n_rows = len(data["y"])
    for i, test in enumerate(folds):
        val = folds[(i + 1) % 5]
        train = np.setdiff1d(np.arange(n_rows), np.r_[test, val])
        yield train, val, test


def iter_cases(
    modes: Sequence[str] = MODES,
    folds: Sequence[int] = FOLDS,
    verify_preserved: bool = True,
) -> Iterator[FoldCase]:
    """Yield verified FoldCase objects with integer-rounded 18-channel inputs.

    Asserts:
      - Strictly disjoint cycle groups across train, val, and test.
      - Exact index equality with preserved `revision/checklist/benchmark/{m}_{i}.npz`
        and `revision/joint/budget/{m}_group{i}.npz`.
    """
    fold_set = set(folds)
    for mode in modes:
        data = read_mode(mode, round_int=True)
        g = data["g"]
        for fold, (tr, va, te) in enumerate(group_partitions(data)):
            if fold not in fold_set:
                continue
            g_tr, g_va, g_te = set(g[tr].tolist()), set(g[va].tolist()), set(g[te].tolist())
            assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), (
                f"Cycle leakage detected in {mode} fold {fold}"
            )
            if verify_preserved:
                bench_path = REVISION_DIR / "checklist" / "benchmark" / f"{mode}_{fold}.npz"
                if bench_path.exists():
                    with np.load(bench_path) as ref:
                        np.testing.assert_array_equal(tr, ref["train"])
                        np.testing.assert_array_equal(va, ref["val"])
                        np.testing.assert_array_equal(te, ref["test"])
                joint_path = REVISION_DIR / "joint" / "budget" / f"{mode}_group{fold}.npz"
                if joint_path.exists():
                    with np.load(joint_path) as ref:
                        np.testing.assert_array_equal(tr, ref["tr"])
                        np.testing.assert_array_equal(va, ref["va"])
                        np.testing.assert_array_equal(te, ref["te"])
            yield FoldCase(mode=mode, fold=fold, data=data, tr=tr, va=va, te=te)


# --- Scaling helpers (strictly train-fold fitted, matching revision/physics/train.py) ---

def fit_minmax(x_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (lo, hi, scale) on training fold only."""
    lo = x_train.min(axis=0).astype(np.float64)
    hi = x_train.max(axis=0).astype(np.float64)
    scale = np.maximum(hi - lo, 1.0)
    return lo, hi, scale


def to_unit(x: np.ndarray, lo: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Map physical sensor values to [-1, 1] using train-fold (lo, scale)."""
    return (2.0 * (x - lo) / scale - 1.0).astype(np.float32)


def from_unit(u: np.ndarray, lo: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Map [-1, 1] values back to physical sensor space."""
    return lo + 0.5 * (np.asarray(u, dtype=np.float64) + 1.0) * scale


def clip_and_round(raw_phys: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, float]:
    """Clip raw physical samples to [lo, hi], round to integers, and return overflow fraction."""
    raw = np.asarray(raw_phys, dtype=np.float64)
    assert np.isfinite(raw).all(), "Non-finite generated values encountered before clipping."
    overflow = float(np.mean((raw < lo) | (raw > hi)))
    samples = np.rint(np.clip(raw, lo, hi))
    return samples, overflow


# --- Threshold & Classification Metrics (exact parity with revision/experiment.py) ---

def cutoff(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    """Validation-F1 optimal threshold matching revision/experiment.py:cutoff exactly."""
    p, r, t = sk_metrics.precision_recall_curve(y_val, val_scores)
    f1 = (2.0 * p * r / np.maximum(p + r, 1e-15))[:-1]
    return float(t[int(np.argmax(f1))])


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    events: np.ndarray,
) -> Dict[str, float]:
    """Exact parity with revision/experiment.py:metrics."""
    pred = scores >= threshold
    tn, fp, fn, tp = sk_metrics.confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(
        ap=float(sk_metrics.average_precision_score(y_true, scores)),
        auc=float(sk_metrics.roc_auc_score(y_true, scores)),
        precision=float(sk_metrics.precision_score(y_true, pred, zero_division=0)),
        recall=float(sk_metrics.recall_score(y_true, pred)),
        f1=float(sk_metrics.f1_score(y_true, pred)),
        accuracy=float((tp + tn) / len(y_true)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        fpr=float(fp / (fp + tn)),
        threshold=float(threshold),
        segments=int(len(np.unique(events[y_true == 1]))),
        hits=int(len(np.unique(events[(y_true == 1) & pred]))),
    )


# --- Standardized Output Paths & Schema Helpers ---

def gen_path(family: str, variant: str, seed_id: int, mode: str, fold: int) -> Path:
    """Canonical path for saved synthetic generator output `.npz`."""
    return OUTPUTS_DIR / family / variant / f"seed_{int(seed_id)}" / f"{mode}_{int(fold)}.npz"


def eval_path(family: str, variant: str, seed_id: int, mode: str, fold: int) -> Path:
    """Canonical path for saved downstream classifier evaluation `.npz`."""
    return OUTPUTS_DIR / family / "eval" / variant / f"seed_{int(seed_id)}" / f"{mode}_{int(fold)}.npz"


def save_gen_npz(
    path: Path,
    *,
    case: FoldCase,
    variant: str,
    seed_id: int,
    seed: int,
    steps: int,
    samples: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    loss: np.ndarray,
    loss_names: Sequence[str],
    physics_loss: np.ndarray,
    phys_weight: float,
    seconds: float,
    device: str,
    overflow: float,
    quality_dict: Dict[str, float],
    extra: Dict[str, object] | None = None,
) -> Path:
    """Save generator output `.npz` with schema validation."""
    assert samples.shape == (case.n_gen, 18), f"Expected {(case.n_gen, 18)}, got {samples.shape}"
    assert np.isfinite(samples).all() and np.all(samples == np.rint(samples))
    assert np.isfinite(loss).all() and np.isfinite(physics_loss).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        train=case.tr,
        val=case.va,
        test=case.te,
        seed=np.int64(seed),
        seed_id=np.int64(seed_id),
        mode=str(case.mode),
        fold=np.int64(case.fold),
        variant=str(variant),
        steps=np.int64(steps),
        samples=samples.astype(np.float64),
        lo=lo.astype(np.float64),
        hi=hi.astype(np.float64),
        loss=np.asarray(loss, dtype=np.float32),
        loss_names=np.asarray(list(loss_names), dtype=str),
        physics_loss=np.asarray(physics_loss, dtype=np.float32),
        physics_loss_names=np.asarray(list(PHYSICS_LOSS_NAMES), dtype=str),
        phys_weight=np.float64(phys_weight),
        seconds=np.float64(seconds),
        device=str(device),
        sha=str(case.data["sha"]),
        overflow=np.float64(overflow),
        quality_json=json.dumps(quality_dict, sort_keys=True),
    )
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)
    return path


def save_eval_npz(
    path: Path,
    *,
    case: FoldCase,
    variant: str,
    seed_id: int,
    seed: int,
    scores_by_clf: Dict[str, np.ndarray],
    thresholds_by_clf: Dict[str, float],
    quality_dict: Dict[str, float],
    eval_seconds: float,
) -> Path:
    """Save downstream classifier evaluation `.npz` matching @selector schema.

    Each classifier entry (`RF`, `XGB`, `LGB`) is a 1D float64 array of length
    `len(val) + len(test)`, ordered `[val, test]`.
    """
    expected_len = len(case.va) + len(case.te)
    for clf in CLASSIFIER_NAMES:
        arr = np.asarray(scores_by_clf[clf], dtype=np.float64)
        assert arr.shape == (expected_len,) and np.isfinite(arr).all(), f"Invalid {clf} scores"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        train=case.tr,
        val=case.va,
        test=case.te,
        seed=np.int64(seed),
        seed_id=np.int64(seed_id),
        mode=str(case.mode),
        fold=np.int64(case.fold),
        variant=str(variant),
        sha=str(case.data["sha"]),
        quality_json=json.dumps(quality_dict, sort_keys=True),
        eval_seconds=np.float64(eval_seconds),
    )
    for clf in CLASSIFIER_NAMES:
        payload[clf] = np.asarray(scores_by_clf[clf], dtype=np.float64)
        payload[f"{clf}_thr"] = np.float64(thresholds_by_clf[clf])
    np.savez_compressed(path, **payload)
    return path
