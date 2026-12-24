"""Differentiable Physics-Informed Sensor Loss and Quantile Inverse Transform.

Every statistic, predictor, quantile lookup table, and empirical support table
is fitted STRICTLY on each fold's integer-rounded training split (NEVER val/test).

Supports:
  1. DGOT: unit-scaled [-1, 1] predicted x0_hat (`input_space='unit'`)
  2. TabDDPM: quantile-normal predicted x0_hat mapped to physical sensor space
     via `DifferentiableQuantileInverse` (`input_space='physical'`)
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer

from common import (
    DRIVE_TRIPLETS,
    HL_COLS,
    HR_COLS,
    POWER_COLS,
    RAIL_COLS,
    VOLTAGE_COLS,
)


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Tuple[np.ndarray, float]:
    """Closed-form Ridge regression with unpenalized intercept (col 0).

    Returns (weights, train_r2_clipped_0_1).
    """
    n, d = X.shape
    reg = np.eye(d, dtype=np.float64) * float(alpha)
    reg[0, 0] = 0.0  # do not penalize intercept
    A = X.T @ X + reg
    b = X.T @ y
    w = np.linalg.solve(A, b)
    pred = X @ w
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
    if y.ndim == 1:
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        return w, float(np.clip(r2, 0.0, 1.0))
    ss_res_c = np.sum((y - pred) ** 2, axis=0)
    ss_tot_c = np.maximum(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-12)
    r2_c = np.clip(1.0 - ss_res_c / ss_tot_c, 0.0, 1.0)
    return w, r2_c


def _poly2_features_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Degree-2 polynomial design matrix: [1, a, b, a^2, a*b, b^2]."""
    ones = np.ones_like(a)
    return np.column_stack([ones, a, b, a * a, a * b, b * b])


def _poly2_features_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Differentiable degree-2 polynomial features: [1, a, b, a^2, a*b, b^2]."""
    ones = torch.ones_like(a)
    return torch.stack([ones, a, b, a * a, a * b, b * b], dim=-1)


class DifferentiableQuantileInverse(nn.Module):
    """Differentiable piecewise-linear PyTorch inverse of sklearn QuantileTransformer.

    Forward values match `sklearn.preprocessing.QuantileTransformer.inverse_transform`
    (output_distribution='normal') to ~1e-5 in float32, while adding an optional
    zero-forward-perturbation straight-through monotone gradient floor (`grad_floor`)
    so gradients flow smoothly across flat zero plateaus and extreme Gaussian tails.
    """

    Z_CLIP: float = 5.199337582605575  # scipy.stats.norm.ppf(1 - 1e-7)

    def __init__(
        self,
        quantiles_unit: np.ndarray,
        lo_train: np.ndarray,
        hi_train: np.ndarray,
        grad_floor: float = 1e-2,
    ) -> None:
        super().__init__()
        q_u = np.asarray(quantiles_unit, dtype=np.float64)
        lo = np.asarray(lo_train, dtype=np.float64)
        hi = np.asarray(hi_train, dtype=np.float64)
        scale = np.maximum(hi - lo, 1.0)
        assert q_u.ndim == 2 and q_u.shape[1] == 18
        assert lo.shape == (18,) and hi.shape == (18,)

        q_phys = lo[None, :] + 0.5 * (q_u + 1.0) * scale[None, :]
        self.n_q = int(q_u.shape[0])
        self.grad_floor = float(grad_floor)

        self.register_buffer("quantiles_unit", torch.tensor(q_u, dtype=torch.float32))
        self.register_buffer("quantiles_phys", torch.tensor(q_phys, dtype=torch.float32))
        self.register_buffer("col_span", torch.tensor(scale, dtype=torch.float32))

    @classmethod
    def from_sklearn(
        cls,
        qt: QuantileTransformer,
        lo_train: np.ndarray,
        hi_train: np.ndarray,
        grad_floor: float = 1e-2,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "DifferentiableQuantileInverse":
        """Build from a QuantileTransformer ALREADY fitted on unit-scaled train data."""
        assert hasattr(qt, "quantiles_"), "QuantileTransformer must be fitted on training fold first."
        assert qt.output_distribution == "normal", "Expected output_distribution='normal'."
        refs = np.asarray(qt.references_, dtype=np.float64)
        expected_refs = np.linspace(0.0, 1.0, len(refs), endpoint=True)
        assert np.max(np.abs(refs - expected_refs)) < 1e-6, "Expected uniform quantile references."
        mod = cls(qt.quantiles_, lo_train, hi_train, grad_floor=grad_floor)
        if device is not None:
            mod = mod.to(device)
        return mod

    def forward(self, z_q: torch.Tensor, return_unit: bool = False) -> torch.Tensor:
        """Map quantile-normal tensor `(B, 18)` -> physical (or unit) tensor `(B, 18)`."""
        z_clamped = z_q.clamp(-self.Z_CLIP, self.Z_CLIP)
        p = torch.special.ndtr(z_clamped).clamp(1e-7, 1.0 - 1e-7)
        pos = p * float(self.n_q - 1)
        lo_idx = torch.floor(pos).long().clamp(0, self.n_q - 2)
        hi_idx = lo_idx + 1
        frac = pos - lo_idx.to(pos.dtype)

        table = self.quantiles_unit if return_unit else self.quantiles_phys
        q_lo = torch.gather(table, 0, lo_idx)
        q_hi = torch.gather(table, 0, hi_idx)
        x_exact = q_lo + frac * (q_hi - q_lo)

        if self.grad_floor > 0.0 and torch.is_grad_enabled():
            span = 2.0 if return_unit else self.col_span.unsqueeze(0)
            # Zero forward perturbation; guarantees strictly monotone gradient on flat plateaus & tails
            x_out = x_exact + (self.grad_floor * span) * (p - p.detach())
            x_out = x_out + (1e-4 * span) * (z_q - z_q.detach())
            return x_out
        return x_exact


class PhysicsSensorLoss(nn.Module):
    """Differentiable physics-informed sensor relationship loss for HRSS 18-channel data.

    Fitted STRICTLY on each fold's training split `(x_train, y_train)`.
    Components:
      - `corr`:  18x18 positive correlation matrix matching + mild moment regularizer
      - `pv`:    per-drive bidirectional degree-2 polynomial Power-Voltage consistency
      - `rail`:  HR-HL 6-channel coupled rail correlation, cross-rail Ridge, & position gap
      - `pair`:  differentiable soft nearest-pair distance to unique train-pos (power, voltage) pairs
      - `bound`: soft quadratic support penalty outside [lo_train, hi_train]
    """

    def __init__(
        self,
        *,
        lo_train: np.ndarray,
        hi_train: np.ndarray,
        mu_pos: np.ndarray,
        std_pos: np.ndarray,
        corr_pos: np.ndarray,
        w_pw: np.ndarray,
        w_v: np.ndarray,
        conf_pw: np.ndarray,
        conf_v: np.ndarray,
        w_hl_to_hr: np.ndarray,
        w_hr_to_hl: np.ndarray,
        conf_hr: np.ndarray,
        conf_hl: np.ndarray,
        rail_gap_q95: float,
        rail_diff_mu: float,
        rail_diff_std: float,
        pv_support: np.ndarray,
        pv_mask: np.ndarray,
        w_corr: float = 1.0,
        w_pv: float = 0.5,
        w_rail: float = 0.5,
        w_pair: float = 1.0,
        w_bound: float = 0.25,
        pair_tau: float = 0.025,
    ) -> None:
        super().__init__()
        self.w_corr = float(w_corr)
        self.w_pv = float(w_pv)
        self.w_rail = float(w_rail)
        self.w_pair = float(w_pair)
        self.w_bound = float(w_bound)
        self.pair_tau = float(pair_tau)

        scale_train = np.maximum(hi_train - lo_train, 1.0)

        self.register_buffer("lo_train", torch.tensor(lo_train, dtype=torch.float32))
        self.register_buffer("hi_train", torch.tensor(hi_train, dtype=torch.float32))
        self.register_buffer("scale_train", torch.tensor(scale_train, dtype=torch.float32))
        self.register_buffer("mu_pos", torch.tensor(mu_pos, dtype=torch.float32))
        self.register_buffer("std_pos", torch.tensor(std_pos, dtype=torch.float32))
        self.register_buffer("corr_pos", torch.tensor(corr_pos, dtype=torch.float32))

        # Per-drive polynomial PV predictors: shapes (6, 6) and confidence weights (6,)
        self.register_buffer("w_pw", torch.tensor(w_pw, dtype=torch.float32))
        self.register_buffer("w_v", torch.tensor(w_v, dtype=torch.float32))
        self.register_buffer("conf_pw", torch.tensor(conf_pw, dtype=torch.float32))
        self.register_buffer("conf_v", torch.tensor(conf_v, dtype=torch.float32))

        # HR-HL cross-rail Ridge predictors: shapes (4, 3) and confidence weights (3,)
        self.register_buffer("w_hl_to_hr", torch.tensor(w_hl_to_hr, dtype=torch.float32))
        self.register_buffer("w_hr_to_hl", torch.tensor(w_hr_to_hl, dtype=torch.float32))
        self.register_buffer("conf_hr", torch.tensor(conf_hr, dtype=torch.float32))
        self.register_buffer("conf_hl", torch.tensor(conf_hl, dtype=torch.float32))
        self.register_buffer("rail_gap_q95", torch.tensor(rail_gap_q95, dtype=torch.float32))
        self.register_buffer("rail_diff_mu", torch.tensor(rail_diff_mu, dtype=torch.float32))
        self.register_buffer("rail_diff_std", torch.tensor(rail_diff_std, dtype=torch.float32))

        # Empirical unique positive (power, voltage) support in std_pos-standardized coordinates
        # pv_support: (6, max_M, 2), pv_mask: (6, max_M) bool
        self.register_buffer("pv_support", torch.tensor(pv_support, dtype=torch.float32))
        self.register_buffer("pv_mask", torch.tensor(pv_mask, dtype=torch.bool))

        # Channel index buffers for vectorized drive ops
        self.register_buffer("pos_idx", torch.tensor([t[0] for t in DRIVE_TRIPLETS], dtype=torch.long))
        self.register_buffer("pw_idx", torch.tensor([t[1] for t in DRIVE_TRIPLETS], dtype=torch.long))
        self.register_buffer("v_idx", torch.tensor([t[2] for t in DRIVE_TRIPLETS], dtype=torch.long))

    @classmethod
    def from_train_fold(
        cls,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        w_corr: float = 1.0,
        w_pv: float = 0.5,
        w_rail: float = 0.5,
        w_pair: float = 1.0,
        w_bound: float = 0.25,
        pair_tau: float = 0.025,
        ridge_alpha: float = 1.0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "PhysicsSensorLoss":
        """Fit all physics loss parameters STRICTLY on the fold's training split."""
        x_tr = np.asarray(x_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=int)
        assert x_tr.ndim == 2 and x_tr.shape[1] == 18, f"Expected (N, 18), got {x_tr.shape}"
        assert len(x_tr) == len(y_tr), "x_train and y_train length mismatch."
        assert np.all(x_tr == np.rint(x_tr)), "x_train must be integer-rounded (zero decimal leakage)."

        x_pos = x_tr[y_tr == 1]
        assert len(x_pos) >= 32, f"Too few positive training samples: {len(x_pos)}"

        lo_train = x_tr.min(axis=0)
        hi_train = x_tr.max(axis=0)
        mu_pos = x_pos.mean(axis=0)
        std_pos = np.maximum(x_pos.std(axis=0), 1.0)

        # Positive correlation matrix (exact parity with quality.py)
        s_pos = (x_pos - mu_pos) / std_pos
        u_corr = (x_pos - mu_pos) / np.maximum(x_pos.std(axis=0), 1e-8)
        corr_pos = (u_corr.T @ u_corr) / len(x_pos)

        # Per-drive bidirectional degree-2 polynomial Ridge in standardized coordinates
        w_pw_list, w_v_list, conf_pw_list, conf_v_list = [], [], [], []
        for p_c, pw_c, v_c in DRIVE_TRIPLETS:
            sp, spw, sv = s_pos[:, p_c], s_pos[:, pw_c], s_pos[:, v_c]
            wpw, r2_pw = _fit_ridge(_poly2_features_np(sv, sp), spw, alpha=ridge_alpha)
            wv, r2_v = _fit_ridge(_poly2_features_np(spw, sp), sv, alpha=ridge_alpha)
            w_pw_list.append(wpw)
            w_v_list.append(wv)
            conf_pw_list.append(max(r2_pw, 0.1))
            conf_v_list.append(max(r2_v, 0.1))

        # HR-HL cross-rail Ridge predictors
        ones = np.ones((len(s_pos), 1), dtype=np.float64)
        hr_s = s_pos[:, list(HR_COLS)]
        hl_s = s_pos[:, list(HL_COLS)]
        w_hl_to_hr, r2_hr = _fit_ridge(np.hstack([ones, hl_s]), hr_s, alpha=ridge_alpha)
        w_hr_to_hl, r2_hl = _fit_ridge(np.hstack([ones, hr_s]), hl_s, alpha=ridge_alpha)
        conf_hr = np.maximum(r2_hr, 0.1)
        conf_hl = np.maximum(r2_hl, 0.1)

        rail_diff = x_pos[:, 12] - x_pos[:, 15]
        rail_gap_q95 = float(np.quantile(np.abs(rail_diff), 0.95))
        rail_diff_mu = float(np.mean(rail_diff))
        rail_diff_std = float(max(np.std(rail_diff), 1.0))

        # Unique positive (power, voltage) pairs per drive in standardized coordinates
        uniq_per_drive = []
        for _, pw_c, v_c in DRIVE_TRIPLETS:
            pv_raw = np.unique(x_pos[:, [pw_c, v_c]], axis=0)
            pv_std = (pv_raw - mu_pos[[pw_c, v_c]]) / std_pos[[pw_c, v_c]]
            uniq_per_drive.append(pv_std)
        max_m = max(len(u) for u in uniq_per_drive)
        pv_support = np.zeros((6, max_m, 2), dtype=np.float64)
        pv_mask = np.zeros((6, max_m), dtype=bool)
        for d_idx, u in enumerate(uniq_per_drive):
            pv_support[d_idx, : len(u), :] = u
            pv_mask[d_idx, : len(u)] = True

        mod = cls(
            lo_train=lo_train,
            hi_train=hi_train,
            mu_pos=mu_pos,
            std_pos=std_pos,
            corr_pos=corr_pos,
            w_pw=np.stack(w_pw_list, axis=0),
            w_v=np.stack(w_v_list, axis=0),
            conf_pw=np.array(conf_pw_list, dtype=np.float64),
            conf_v=np.array(conf_v_list, dtype=np.float64),
            w_hl_to_hr=w_hl_to_hr,
            w_hr_to_hl=w_hr_to_hl,
            conf_hr=conf_hr,
            conf_hl=conf_hl,
            rail_gap_q95=rail_gap_q95,
            rail_diff_mu=rail_diff_mu,
            rail_diff_std=rail_diff_std,
            pv_support=pv_support,
            pv_mask=pv_mask,
            w_corr=w_corr,
            w_pv=w_pv,
            w_rail=w_rail,
            w_pair=w_pair,
            w_bound=w_bound,
            pair_tau=pair_tau,
        )
        if device is not None:
            mod = mod.to(device)
        return mod

    def unit_to_physical(self, x_unit: torch.Tensor) -> torch.Tensor:
        """Differentiably map [-1, 1] unit-scaled tensor to physical sensor space."""
        return self.lo_train + 0.5 * (x_unit + 1.0) * self.scale_train

    def predict_pv_residuals_np(self, x_phys: np.ndarray) -> Tuple[float, np.ndarray]:
        """Non-differentiable NumPy evaluation helper for `quality.py` (mean standardized MAE)."""
        with torch.no_grad():
            x_t = torch.tensor(x_phys, dtype=torch.float32, device=self.mu_pos.device)
            s = (x_t - self.mu_pos) / self.std_pos
            sp = s[:, self.pos_idx]
            spw = s[:, self.pw_idx]
            sv = s[:, self.v_idx]
            pred_pw = (_poly2_features_torch(sv, sp) * self.w_pw.unsqueeze(0)).sum(dim=-1)
            pred_v = (_poly2_features_torch(spw, sp) * self.w_v.unsqueeze(0)).sum(dim=-1)
            err_pw = (spw - pred_pw).abs().mean(dim=0)  # (6,)
            err_v = (sv - pred_v).abs().mean(dim=0)    # (6,)
            per_drive = 0.5 * (err_pw + err_v)
            return float(per_drive.mean().cpu().item()), per_drive.cpu().numpy()

    def forward(
        self,
        x: torch.Tensor,
        input_space: str = "physical",
        sample_weights: Optional[torch.Tensor] = None,
        return_components: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Compute differentiable physics loss on a batch of generated positive samples.

        Args:
            x: Tensor of shape `(B, 18)` in physical space (`input_space='physical'`)
               or unit `[-1, 1]` space (`input_space='unit'`).
            input_space: `'physical'` or `'unit'`.
            sample_weights: Optional non-negative `(B,)` weights (e.g., `alpha_bar_t`
               for TabDDPM or positive mask). Defaults to uniform `1/B`.
            return_components: If True, return `(total_loss, components_dict)`.
        """
        if input_space == "unit":
            x_phys = self.unit_to_physical(x)
        elif input_space == "physical":
            x_phys = x
        else:
            raise ValueError(f"Unknown input_space={input_space!r}; expected 'physical' or 'unit'.")

        B = x_phys.shape[0]
        if sample_weights is None:
            sw = torch.full((B,), 1.0 / float(B), device=x_phys.device, dtype=x_phys.dtype)
            active = x_phys.new_tensor(1.0)
        else:
            w_pos = sample_weights.to(device=x_phys.device, dtype=x_phys.dtype).clamp(min=0.0)
            w_sum = w_pos.sum()
            active = (w_sum > 1e-6).to(x_phys.dtype)
            sw = w_pos / (w_sum + 1e-8)

        # Positive-standardized coordinates: shape (B, 18)
        s = (x_phys - self.mu_pos) / self.std_pos
        # Clamp extreme standardized excursions softly for stable polynomial squaring
        s_poly = s.clamp(-8.0, 8.0) + 0.05 * (s - s.clamp(-8.0, 8.0))

        # --- (a) 18x18 Correlation & Moment Structure Loss ---
        mu_b = (sw.unsqueeze(1) * s).sum(dim=0)
        centered = s - mu_b.unsqueeze(0)
        var_b = (sw.unsqueeze(1) * centered.square()).sum(dim=0)
        std_b = torch.sqrt(var_b + 1e-4)
        z_b = centered / std_b.unsqueeze(0)
        corr_b = (z_b.transpose(0, 1) * sw.unsqueeze(0)) @ z_b  # (18, 18)
        loss_corr_mat = F.smooth_l1_loss(corr_b, self.corr_pos, beta=0.05)
        loss_moments = mu_b.square().mean() + (std_b - 1.0).square().mean()
        loss_corr = (loss_corr_mat + 0.15 * loss_moments) * active

        # --- (b) Per-Drive Power-Voltage Consistency Loss ---
        sp = s_poly[:, self.pos_idx]   # (B, 6)
        spw = s_poly[:, self.pw_idx]   # (B, 6)
        sv = s_poly[:, self.v_idx]     # (B, 6)

        pred_pw = (_poly2_features_torch(sv, sp) * self.w_pw.unsqueeze(0)).sum(dim=-1)   # (B, 6)
        pred_v = (_poly2_features_torch(spw, sp) * self.w_v.unsqueeze(0)).sum(dim=-1)    # (B, 6)

        res_pw = F.smooth_l1_loss(spw, pred_pw, reduction="none", beta=0.25) * self.conf_pw.unsqueeze(0)
        res_v = F.smooth_l1_loss(sv, pred_v, reduction="none", beta=0.25) * self.conf_v.unsqueeze(0)
        pv_per_sample = 0.5 * (res_pw.mean(dim=1) + res_v.mean(dim=1))
        loss_pv = (sw * pv_per_sample).sum() * active

        # --- (c) HR-HL 6-Channel Coupled Rail Loss ---
        corr_rail_loss = F.smooth_l1_loss(corr_b[12:18, 12:18], self.corr_pos[12:18, 12:18], beta=0.05)
        ones_b = torch.ones((B, 1), device=x_phys.device, dtype=x_phys.dtype)
        hr_s = s_poly[:, 12:15]
        hl_s = s_poly[:, 15:18]
        pred_hr = torch.cat([ones_b, hl_s], dim=1) @ self.w_hl_to_hr  # (B, 3)
        pred_hl = torch.cat([ones_b, hr_s], dim=1) @ self.w_hr_to_hl  # (B, 3)
        rail_res_hr = (F.smooth_l1_loss(hr_s, pred_hr, reduction="none", beta=0.25) * self.conf_hr.unsqueeze(0)).mean(dim=1)
        rail_res_hl = (F.smooth_l1_loss(hl_s, pred_hl, reduction="none", beta=0.25) * self.conf_hl.unsqueeze(0)).mean(dim=1)
        rail_cond_loss = (sw * 0.5 * (rail_res_hr + rail_res_hl)).sum()

        # HR-HL Weg (position) coupling: excess gap beyond train-pos q95 + diff moments
        rail_diff = x_phys[:, 12] - x_phys[:, 15]
        excess_gap = F.relu(rail_diff.abs() - self.rail_gap_q95) / self.rail_diff_std
        rail_gap_hinge = (sw * excess_gap.square()).sum()
        diff_norm = (rail_diff - self.rail_diff_mu) / self.rail_diff_std
        diff_mu = (sw * diff_norm).sum()
        diff_std = torch.sqrt((sw * (diff_norm - diff_mu).square()).sum() + 1e-4)
        rail_diff_moment = diff_mu.square() + (diff_std - 1.0).square()
        loss_rail = (corr_rail_loss + rail_cond_loss + 0.25 * rail_gap_hinge + 0.1 * rail_diff_moment) * active

        # --- (d) Differentiable Soft Nearest-Pair Power-Voltage Support Loss ---
        # q_pv: (B, 6, 2) in std_pos-standardized coordinates
        q_pv = torch.stack([s[:, self.pw_idx], s[:, self.v_idx]], dim=-1)  # (B, 6, 2)
        # diff: (B, 6, max_M, 2)
        diff_pv = q_pv.unsqueeze(2) - self.pv_support.unsqueeze(0)
        d_mat = torch.sqrt(diff_pv.square().sum(dim=-1) + 1e-6)  # (B, 6, max_M)
        # Mask invalid padded entries with large distance before softmin
        d_masked = d_mat.masked_fill(~self.pv_mask.unsqueeze(0), 1e6)
        # Exact Gibbs gradient of -tau * logsumexp(-d / tau), with strictly non-negative forward value
        gibbs_w = F.softmax(-d_masked / self.pair_tau, dim=-1).detach()
        soft_min_d = (gibbs_w * d_mat).sum(dim=-1)  # (B, 6)
        pair_per_sample = soft_min_d.mean(dim=1)    # (B,)
        loss_pair = (sw * pair_per_sample).sum() * active

        # --- (e) Soft Training Support Range Penalty ---
        over_hi = F.relu(x_phys - self.hi_train) / self.std_pos
        under_lo = F.relu(self.lo_train - x_phys) / self.std_pos
        bound_per_sample = (over_hi.square() + under_lo.square()).mean(dim=1)
        loss_bound = (sw * bound_per_sample).sum() * active

        total = (
            self.w_corr * loss_corr
            + self.w_pv * loss_pv
            + self.w_rail * loss_rail
            + self.w_pair * loss_pair
            + self.w_bound * loss_bound
        )

        if not return_components:
            return total
        components = {
            "total": total,
            "corr": loss_corr,
            "pv": loss_pv,
            "rail": loss_rail,
            "pair": loss_pair,
            "bound": loss_bound,
        }
        return total, components
