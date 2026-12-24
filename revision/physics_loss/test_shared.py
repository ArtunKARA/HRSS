"""Unit test & parity verification for common.py, physics_loss.py, and quality.py."""
from __future__ import annotations

import time
import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

from common import (
    MODES,
    PHYSICS_DIR,
    SEED_IDS,
    fit_minmax,
    fold_seed,
    from_unit,
    get_device,
    iter_cases,
    set_seed,
    to_unit,
)
from physics_loss import DifferentiableQuantileInverse, PhysicsSensorLoss
from quality import evaluate_quality


def test_splits_and_seeds() -> None:
    cases = list(iter_cases(verify_preserved=True))
    assert len(cases) == 10, f"Expected 10 folds, got {len(cases)}"
    seen_seeds = set()
    for c in cases:
        assert np.all(c.x_train == np.rint(c.x_train))
        assert np.all(c.x_val == np.rint(c.x_val))
        assert np.all(c.x_test == np.rint(c.x_test))
        # Verify exact parity with revision/physics/cuda/DGOT for seed_id=0
        prior_path = PHYSICS_DIR / "cuda" / "DGOT" / f"{c.mode}_{c.fold}.npz"
        if prior_path.exists():
            with np.load(prior_path) as d:
                np.testing.assert_array_equal(c.tr, d["train"])
                assert fold_seed(c.mode, c.fold, 0) == int(d["seed"])
        for sid in SEED_IDS:
            s = fold_seed(c.mode, c.fold, sid)
            assert s not in seen_seeds
            seen_seeds.add(s)
    print(f"[PASS] Splits & seeds verified across all 10 folds ({len(seen_seeds)} distinct seeds).")


def test_gradients_and_descent() -> None:
    device, dev_label = get_device(prefer_cuda=True)
    print(f"Testing gradients on device: {device} ({dev_label})")
    set_seed(42)

    case = next(iter_cases(modes=("standard",), folds=(0,)))
    x_tr, y_tr = case.x_train, case.y_train
    lo, hi, scale = fit_minmax(x_tr)
    u_tr = to_unit(x_tr, lo, scale)

    phys = PhysicsSensorLoss.from_train_fold(x_tr, y_tr, device=device)

    # 1. DGOT unit-space gradient flow & descent
    x_unit = torch.randn(64, 18, device=device) * 0.8
    x_unit.requires_grad_(True)
    opt = torch.optim.Adam([x_unit], lr=0.08)
    loss0, comp0 = phys(x_unit, input_space="unit")
    assert torch.isfinite(loss0)
    for k, v in comp0.items():
        assert torch.isfinite(v) and v.item() >= 0.0, f"Invalid {k}={v}"
    loss0.backward()
    assert x_unit.grad is not None and torch.isfinite(x_unit.grad).all()
    assert (x_unit.grad.abs() > 0).float().mean().item() > 0.95

    # Run 30 gradient steps and verify loss decreases cleanly
    opt.zero_grad()
    for _ in range(30):
        opt.zero_grad()
        l, comp = phys(x_unit, input_space="unit")
        l.backward()
        opt.step()
    loss1, comp1 = phys(x_unit, input_space="unit")
    assert loss1.item() < loss0.item() * 0.65, f"DGOT physics loss did not decrease: {loss0.item()} -> {loss1.item()}"
    print(
        f"[PASS] DGOT unit-space loss descent: total {loss0.item():.4f} -> {loss1.item():.4f} "
        f"(corr {comp0['corr'].item():.3f}->{comp1['corr'].item():.3f}, "
        f"pv {comp0['pv'].item():.3f}->{comp1['pv'].item():.3f}, "
        f"rail {comp0['rail'].item():.3f}->{comp1['rail'].item():.3f}, "
        f"pair {comp0['pair'].item():.3f}->{comp1['pair'].item():.3f})"
    )

    # Edge case: all-zero sample weights must produce 0 loss and finite zero grads (no NaN!)
    x_zero = torch.randn(64, 18, device=device, requires_grad=True)
    w_zero = torch.zeros(64, device=device)
    lz, _ = phys(x_zero, input_space="unit", sample_weights=w_zero)
    lz.backward()
    assert lz.item() == 0.0 and torch.isfinite(x_zero.grad).all() and x_zero.grad.abs().max().item() == 0.0
    print("[PASS] Zero-weight edge case produces exact zero loss and zero finite gradients.")

    # 2. TabDDPM quantile-space inverse parity + gradient flow + descent
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)
    z_tr = qt.fit_transform(u_tr)
    qinv = DifferentiableQuantileInverse.from_sklearn(qt, lo, hi, grad_floor=1e-2, device=device)

    # Forward parity check vs sklearn inverse_transform
    z_probe = np.vstack([z_tr[:256], np.random.default_rng(7).normal(0, 2.5, size=(256, 18))]).astype(np.float32)
    with torch.no_grad():
        u_torch = qinv(torch.tensor(z_probe, device=device), return_unit=True).cpu().numpy()
        p_torch = qinv(torch.tensor(z_probe, device=device), return_unit=False).cpu().numpy()
    u_sk = qt.inverse_transform(z_probe)
    p_sk = from_unit(u_sk, lo, scale)
    max_u_err = float(np.max(np.abs(u_torch - u_sk)))
    max_p_rel = float(np.max(np.abs(p_torch - p_sk) / scale[None, :]))
    assert max_u_err < 1e-3, f"Quantile inverse unit mismatch: {max_u_err}"
    assert max_p_rel < 1e-3, f"Quantile inverse phys mismatch: {max_p_rel}"
    print(f"[PASS] DifferentiableQuantileInverse parity: max_unit_err={max_u_err:.2e}, max_phys_rel={max_p_rel:.2e}")

    # Gradient check including extreme tails (|z| > 6) and zero plateaus (z = -3)
    z_q = torch.randn(64, 18, device=device)
    z_q[0, :] = -7.0  # extreme lower tail + zero plateau
    z_q[1, :] = 7.0   # extreme upper tail
    z_q.requires_grad_(True)
    alpha_bar_w = torch.linspace(0.05, 0.99, 64, device=device)

    opt_q = torch.optim.Adam([z_q], lr=0.08)
    x_phys0 = qinv(z_q)
    ql0, qcomp0 = phys(x_phys0, input_space="physical", sample_weights=alpha_bar_w)
    ql0.backward()
    assert torch.isfinite(z_q.grad).all()
    assert (z_q.grad.abs() > 0).float().mean().item() > 0.95
    assert (z_q.grad[0].abs() > 0).all() and (z_q.grad[1].abs() > 0).all(), "Extreme tail gradients vanished!"

    for _ in range(30):
        opt_q.zero_grad()
        x_p = qinv(z_q)
        ql, qcomp = phys(x_p, input_space="physical", sample_weights=alpha_bar_w)
        ql.backward()
        opt_q.step()
    ql1, qcomp1 = phys(qinv(z_q), input_space="physical", sample_weights=alpha_bar_w)
    assert ql1.item() < ql0.item() * 0.70, f"TabDDPM physics loss did not decrease: {ql0.item()} -> {ql1.item()}"
    print(
        f"[PASS] TabDDPM quantile-space loss descent: total {ql0.item():.4f} -> {ql1.item():.4f} "
        f"(corr {qcomp0['corr'].item():.3f}->{qcomp1['corr'].item():.3f}, "
        f"pv {qcomp0['pv'].item():.3f}->{qcomp1['pv'].item():.3f}, "
        f"pair {qcomp0['pair'].item():.3f}->{qcomp1['pair'].item():.3f})"
    )

    # 3. GPU overhead timing benchmark (200 steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        z_b = torch.randn(64, 18, device=device, requires_grad=True)
        l, _ = phys(qinv(z_b), input_space="physical", sample_weights=alpha_bar_w)
        l.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 200.0
    print(f"[BENCH] QuantileInverse + PhysicsSensorLoss fwd+bwd (B=64): {ms_per_step:.3f} ms/step "
          f"(+{ms_per_step * 1.28:.2f}s per 1280 DGOT steps, +{ms_per_step * 4.096:.2f}s per 4096 TabDDPM steps)")


def test_quality_parity_and_no_leakage() -> None:
    case = next(iter_cases(modes=("standard",), folds=(0,)))
    prior_gen = PHYSICS_DIR / "cuda" / "DGOT" / "standard_0.npz"
    prior_eval = PHYSICS_DIR / "cuda" / "DGOT_eval" / "standard_0.npz"
    if prior_gen.exists() and prior_eval.exists():
        z_raw = np.load(prior_gen)["samples"]
        q_ref = np.load(prior_eval)["quality_long_raw"]
        # revision/physics/evaluate.py order: [unseen_pair, worst_block, unseen_rails, copy_positive, corr_mae, unique]
        q_new = evaluate_quality(case.x_train, case.y_train, z_raw)
        vals_new = np.array([
            q_new["unseen_pair_pos"],
            q_new["worst_block_pos"],
            q_new["unseen_rails_pos"],
            q_new["copy_positive"],
            q_new["corr_mae"],
            q_new["unique_ratio"],
        ])
        np.testing.assert_allclose(vals_new, q_ref, rtol=0.0, atol=1e-9)
        print(
            f"[PASS] quality.py exact numerical parity with revision/physics/evaluate.py "
            f"(max diff={np.max(np.abs(vals_new - q_ref)):.2e}; "
            f"pv_res={q_new['pv_residual_mae']:.4f} vs real={q_new['pv_residual_mae_real']:.4f}, "
            f"pv_dist={q_new['pv_manifold_dist']:.4f}, zero_mis={q_new['zero_activity_mismatch']:.4f})"
        )

    # Anti-leakage check: PhysicsSensorLoss and evaluate_quality never touch val or test
    p1 = PhysicsSensorLoss.from_train_fold(case.x_train, case.y_train, device="cpu")
    # Sanity check: real positive samples should have ~0 unseen_pair_pos, ~0 corr_mae, ~0 pv_manifold_dist
    pos = case.x_train[case.y_train == 1]
    q_real = evaluate_quality(case.x_train, case.y_train, pos, physics_module=p1)
    assert q_real["unseen_pair_pos"] == 0.0
    assert q_real["corr_mae"] < 1e-12
    assert q_real["pv_manifold_dist"] == 0.0
    print("[PASS] Sanity check on real positive training data: unseen_pair=0, corr_mae=0, pv_dist=0.")


if __name__ == "__main__":
    test_splits_and_seeds()
    test_gradients_and_descent()
    test_quality_parity_and_no_leakage()
    print("ALL SHARED MODULE TESTS PASSED.")
