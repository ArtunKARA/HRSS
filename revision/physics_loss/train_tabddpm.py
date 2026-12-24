"""Multi-seed Quantile TabDDPM trainer with Differentiable Physics Sensor Loss.

Supports two matched variants on RTX 5070 GPU (4,096 update steps, batch size 64):
  - `tabddpm_base`: Quantile-normal TabDDPM baseline (no physics loss, phys_weight=0).
  - `tabddpm_phys`: Quantile-normal TabDDPM with `PhysicsSensorLoss` applied directly
    during diffusion training to positive-conditioned x0_hat reconstructions mapped
    from quantile space to physical sensor space via `DifferentiableQuantileInverse`,
    weighted by `alpha_bar_t` over low-to-moderate noise timesteps.

Strict preservation rule: writes ONLY under `revision/physics_loss/outputs/tabddpm/`.
Anti-leakage rule: quantile transform, min-max scaling, and `PhysicsSensorLoss` are
fitted EXCLUSIVELY on each fold's integer-rounded training split.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer

from common import (
    BATCH_SIZE,
    FOLDS,
    MODES,
    OUTPUTS_DIR,
    PHYSICS_LOSS_NAMES,
    SEED_IDS,
    TABDDPM_STEPS,
    UPSTREAM_DIR,
    FoldCase,
    clip_and_round,
    ensure_dirs,
    fit_minmax,
    fold_seed,
    from_unit,
    gen_path,
    get_device,
    iter_cases,
    save_gen_npz,
    set_seed,
    to_unit,
)
from physics_loss import DifferentiableQuantileInverse, PhysicsSensorLoss
from quality import evaluate_quality

# Import upstream TabDDPM without modifying upstream files
_TABDDPM_SRC = str(UPSTREAM_DIR / "tab-ddpm")
if _TABDDPM_SRC not in sys.path:
    sys.path.insert(0, _TABDDPM_SRC)
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn: fn
from tab_ddpm import GaussianMultinomialDiffusion, MLPDiffusion  # noqa: E402


# Default hyperparameters for tabddpm_phys (calibrated on fold-0 train physics metrics only)
DEFAULT_PHYS_WEIGHT: float = 0.04
DEFAULT_QBOUND_WEIGHT: float = 0.50   # quantile-domain [-5.2, 5.2] bound regularizer
DEFAULT_PHYS_T_MAX: int = 24          # low-noise timesteps [0, 24) out of 64 (alpha_bar >= 0.68)
DEFAULT_PHYS_WARMUP: int = 512        # linear warmup steps for physics loss weight
DEFAULT_PHYS_BATCH: int = 128         # dedicated positive-class batch for low-variance correlation
DEFAULT_PHYS_EVERY: int = 4           # apply physics loss every N steps
DEFAULT_PHYS_MODE: str = "x0"         # single-step SNR-weighted x0_hat physics loss
DEFAULT_ROLLOUT_STEPS: int = 4        # (optional) differentiable DDIM rollout steps
DEFAULT_GRAD_CLIP: float = 1.0        # gradient norm clipping for stability


def differentiable_ddim_rollout(
    model: GaussianMultinomialDiffusion,
    batch_size: int,
    y_cond: torch.Tensor,
    n_steps: int = 4,
) -> torch.Tensor:
    """Run an n-step differentiable DDIM (eta=0) rollout from pure noise z ~ N(0, I).

    Produces generated quantile-normal samples `z_0` whose gradients flow directly
    through `model._denoise_fn` across coarse-to-fine timesteps, aligning the actual
    reverse-sampled distribution with `PhysicsSensorLoss`.
    """
    device = y_cond.device
    z = torch.randn((batch_size, model.num_numerical_features), device=device)
    # Evenly spaced reverse schedule from T-1 down to 0
    ts = torch.linspace(model.num_timesteps - 1, 0, steps=n_steps, device=device).round().long()
    for idx in range(n_steps):
        t_cur = int(ts[idx].item())
        t_vec = torch.full((batch_size,), t_cur, device=device, dtype=torch.long)
        eps_hat = model._denoise_fn(z, t_vec, y=y_cond)

        ab_cur = model.alphas_cumprod[t_cur]
        sqrt_ab = torch.sqrt(ab_cur)
        sqrt_1m_ab = torch.sqrt((1.0 - ab_cur).clamp(min=1e-8))
        x0_raw = (z - sqrt_1m_ab * eps_hat) / sqrt_ab.clamp(min=1e-4)
        x0_c = x0_raw.clamp(-5.5, 5.5)
        x0_hat = x0_c + 0.01 * (x0_raw - x0_c)

        if idx == n_steps - 1:
            z = x0_hat
        else:
            t_next = int(ts[idx + 1].item())
            ab_next = model.alphas_cumprod[t_next]
            z = torch.sqrt(ab_next) * x0_hat + torch.sqrt((1.0 - ab_next).clamp(min=1e-8)) * eps_hat
    return z


def build_tabddpm(device: torch.device) -> GaussianMultinomialDiffusion:
    """Construct exact TabDDPM architecture matching revision/physics/long_tab.py."""
    net = MLPDiffusion(
        18,
        2,
        True,
        dict(d_layers=[256, 256, 256], dropout=0.0),
        dim_t=128,
    )
    model = GaussianMultinomialDiffusion(
        np.array([0]),
        18,
        net,
        num_timesteps=64,
        device=device,
    ).to(device)
    return model


def train_and_sample_fold(
    case: FoldCase,
    *,
    variant: str,
    seed_id: int,
    steps: int,
    device: torch.device,
    phys_weight: float = DEFAULT_PHYS_WEIGHT,
    qbound_weight: float = DEFAULT_QBOUND_WEIGHT,
    phys_t_max: int = DEFAULT_PHYS_T_MAX,
    phys_warmup: int = DEFAULT_PHYS_WARMUP,
    phys_batch: int = DEFAULT_PHYS_BATCH,
    phys_every: int = DEFAULT_PHYS_EVERY,
    phys_mode: str = DEFAULT_PHYS_MODE,
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
    grad_clip: float = DEFAULT_GRAD_CLIP,
) -> Dict[str, object]:
    """Train one (variant, seed_id, mode, fold) TabDDPM model and sample `case.n_gen` positives."""
    assert variant in ("tabddpm_base", "tabddpm_phys"), f"Unknown variant: {variant}"
    use_phys = variant == "tabddpm_phys" and phys_weight > 0.0

    seed = fold_seed(case.mode, case.fold, seed_id)
    set_seed(seed)

    t0 = time.monotonic()

    # Strictly train-fold preprocessing (zero val/test access)
    x_tr = case.x_train
    y_tr = case.y_train
    assert np.all(x_tr == np.rint(x_tr)), "x_train must be integer-rounded."

    lo, hi, scale = fit_minmax(x_tr)
    u_tr = to_unit(x_tr, lo, scale)

    qt = QuantileTransformer(
        n_quantiles=1000,
        output_distribution="normal",
        random_state=42,
    )
    q_tr = qt.fit_transform(u_tr).astype(np.float32)

    q_tensor = torch.tensor(q_tr, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_tr, dtype=torch.long, device=device)
    q_pos_tensor = q_tensor[y_tensor == 1]
    n_train = int(q_tensor.shape[0])
    n_pos = int(q_pos_tensor.shape[0])
    assert n_pos >= 32, f"Too few positive training rows: {n_pos}"

    # Fit PhysicsSensorLoss & DifferentiableQuantileInverse strictly on training fold
    phys_mod = PhysicsSensorLoss.from_train_fold(x_tr, y_tr, device=device)
    qinv = DifferentiableQuantileInverse.from_sklearn(
        qt, lo, hi, grad_floor=1e-2, device=device
    )

    model = build_tabddpm(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)

    # Pre-allocated GPU history buffers to avoid per-step CPU sync
    loss_hist = torch.zeros((steps, 2), dtype=torch.float32, device=device)
    phys_hist = torch.zeros((steps, len(PHYSICS_LOSS_NAMES)), dtype=torch.float32, device=device)
    ones_pos = torch.ones((phys_batch,), dtype=torch.long, device=device)
    # Isolated RNG for diagnostic-only physics logging on tabddpm_base (zero effect on training RNG)
    diag_gen = torch.Generator(device=device)
    diag_gen.manual_seed(seed + 99991)
    diag_every = 16

    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        # 1. Standard diffusion denoising objective over full training fold
        ix = torch.randint(n_train, (BATCH_SIZE,), device=device)
        x_b = q_tensor[ix]
        y_b = y_tensor[ix]
        t_b = torch.randint(0, model.num_timesteps, (BATCH_SIZE,), device=device)
        noise = torch.randn_like(x_b)
        x_t = model.gaussian_q_sample(x_b, t_b, noise=noise)
        eps_hat = model._denoise_fn(x_t, t_b, y=y_b)
        loss_diff = (noise - eps_hat).square().mean()

        total_loss = loss_diff

        # 2. Differentiable physics sensor loss on positive-conditioned reconstructions
        if use_phys and (step % phys_every == 0):
            ramp = min(1.0, float(step + 1) / float(max(phys_warmup, 1)))
            eff_w = phys_weight * ramp

            loss_phys_total = x_b.new_tensor(0.0)
            comp_accum = {k: x_b.new_tensor(0.0) for k in PHYSICS_LOSS_NAMES}
            n_parts = 0

            if phys_mode in ("x0", "both"):
                ix_p = torch.randint(n_pos, (phys_batch,), device=device)
                x_p = q_pos_tensor[ix_p]
                t_p = torch.randint(0, phys_t_max, (phys_batch,), device=device)
                noise_p = torch.randn_like(x_p)
                x_p_t = model.gaussian_q_sample(x_p, t_p, noise=noise_p)
                eps_p_hat = model._denoise_fn(x_p_t, t_p, y=ones_pos)

                # Reconstruct clean x0_hat in quantile space and keep inside valid [-5.2, 5.2]
                x0_raw = model._predict_xstart_from_eps(x_p_t, t_p, eps_p_hat)
                sw_p = model.alphas_cumprod[t_p]
                if qbound_weight > 0.0:
                    q_bound = (F.relu(x0_raw.abs() - 5.2).square().mean(dim=1) * sw_p).mean()
                    total_loss = total_loss + (qbound_weight * ramp) * q_bound
                x0_hat_q = x0_raw.clamp(-5.2, 5.2)
                x0_hat_phys = qinv(x0_hat_q, return_unit=False)
                lp_x0, c_x0 = phys_mod(
                    x0_hat_phys,
                    input_space="physical",
                    sample_weights=sw_p,
                    return_components=True,
                )
                loss_phys_total = loss_phys_total + lp_x0
                for k in PHYSICS_LOSS_NAMES:
                    comp_accum[k] = comp_accum[k] + c_x0[k].detach()
                n_parts += 1

            if phys_mode in ("rollout", "both"):
                z0_roll_q = differentiable_ddim_rollout(
                    model, phys_batch, ones_pos, n_steps=rollout_steps
                )
                z0_roll_phys = qinv(z0_roll_q, return_unit=False)
                lp_roll, c_roll = phys_mod(
                    z0_roll_phys,
                    input_space="physical",
                    sample_weights=None,
                    return_components=True,
                )
                loss_phys_total = loss_phys_total + lp_roll
                for k in PHYSICS_LOSS_NAMES:
                    comp_accum[k] = comp_accum[k] + c_roll[k].detach()
                n_parts += 1

            loss_phys_total = loss_phys_total / float(max(n_parts, 1))
            total_loss = total_loss + eff_w * loss_phys_total
            for idx_k, k in enumerate(PHYSICS_LOSS_NAMES):
                phys_hist[step, idx_k] = comp_accum[k] / float(max(n_parts, 1))
        elif (not use_phys) and (step % diag_every == 0):
            # Diagnostic-only physics loss evaluation for tabddpm_base (no gradients, isolated RNG)
            with torch.no_grad():
                ix_p = torch.randint(n_pos, (phys_batch,), generator=diag_gen, device=device)
                x_p = q_pos_tensor[ix_p]
                t_p = torch.randint(0, phys_t_max, (phys_batch,), generator=diag_gen, device=device)
                noise_p = torch.randn(x_p.shape, generator=diag_gen, device=device, dtype=x_p.dtype)
                x_p_t = model.gaussian_q_sample(x_p, t_p, noise=noise_p)
                eps_p_hat = model._denoise_fn(x_p_t, t_p, y=ones_pos)
                x0_hat_q = model._predict_xstart_from_eps(x_p_t, t_p, eps_p_hat).clamp(-5.5, 5.5)
                x0_hat_phys = qinv(x0_hat_q, return_unit=False)
                sw_p = model.alphas_cumprod[t_p]
                _, c_diag = phys_mod(
                    x0_hat_phys,
                    input_space="physical",
                    sample_weights=sw_p,
                    return_components=True,
                )
                for idx_k, k in enumerate(PHYSICS_LOSS_NAMES):
                    phys_hist[step, idx_k] = c_diag[k].detach()

        total_loss.backward()
        if use_phys and grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt.step()

        loss_hist[step, 0] = total_loss.detach()
        loss_hist[step, 1] = loss_diff.detach()

    # Sample synthetic positives (exact match to revision/physics/long_tab.py)
    model.eval()
    n_gen = case.n_gen
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        z_q, condition = model.sample(n_gen, torch.tensor([0.0, 1.0]))
    assert (condition["y"] == 1).all(), "All generated TabDDPM samples must be positive class."

    z_q_np = z_q.detach().cpu().numpy()
    assert np.isfinite(z_q_np).all() and z_q_np.shape == (n_gen, 18)
    latent_tail = float(np.mean(np.abs(z_q_np) > 5.2))

    # Map quantile-normal -> unit -> physical -> clip & round to integers
    u_gen = qt.inverse_transform(z_q_np)
    raw_phys = from_unit(u_gen, lo, scale)
    samples, overflow = clip_and_round(raw_phys, lo, hi)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - t0

    loss_np = loss_hist.detach().cpu().numpy()
    phys_np = phys_hist.detach().cpu().numpy()
    assert np.isfinite(loss_np).all() and np.isfinite(phys_np).all()

    quality_dict = evaluate_quality(x_tr, y_tr, samples, physics_module=phys_mod)
    quality_dict["latent_tail"] = latent_tail

    return dict(
        seed=seed,
        samples=samples,
        lo=lo,
        hi=hi,
        loss=loss_np,
        loss_names=("total", "diff"),
        physics_loss=phys_np,
        phys_weight=phys_weight if use_phys else 0.0,
        seconds=elapsed,
        overflow=overflow,
        quality_dict=quality_dict,
        extra=dict(
            latent_tail=np.float64(latent_tail),
            phys_mode=str(phys_mode if use_phys else "none"),
            qbound_weight=np.float64(qbound_weight if use_phys else 0.0),
            phys_t_max=np.int64(phys_t_max if use_phys else 0),
            phys_warmup=np.int64(phys_warmup if use_phys else 0),
            phys_batch=np.int64(phys_batch if use_phys else 0),
            phys_every=np.int64(phys_every if use_phys else 0),
            rollout_steps=np.int64(rollout_steps if use_phys else 0),
        ),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train multi-seed Quantile TabDDPM (base & physics-loss).")
    p.add_argument(
        "--variants",
        nargs="+",
        default=["tabddpm_base", "tabddpm_phys"],
        choices=["tabddpm_base", "tabddpm_phys"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEED_IDS))
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    p.add_argument("--steps", type=int, default=TABDDPM_STEPS)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--phys-weight", type=float, default=DEFAULT_PHYS_WEIGHT)
    p.add_argument("--qbound-weight", type=float, default=DEFAULT_QBOUND_WEIGHT)
    p.add_argument("--phys-t-max", type=int, default=DEFAULT_PHYS_T_MAX)
    p.add_argument("--phys-warmup", type=int, default=DEFAULT_PHYS_WARMUP)
    p.add_argument("--phys-batch", type=int, default=DEFAULT_PHYS_BATCH)
    p.add_argument("--phys-every", type=int, default=DEFAULT_PHYS_EVERY)
    p.add_argument("--phys-mode", default=DEFAULT_PHYS_MODE, choices=["x0", "rollout", "both"])
    p.add_argument("--rollout-steps", type=int, default=DEFAULT_ROLLOUT_STEPS)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Dry-run / calibration mode: prints metrics without writing canonical output .npz files.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    device, dev_label = get_device(prefer_cuda=(args.device == "cuda"))
    if args.device == "cuda":
        assert device.type == "cuda", "CUDA requested but torch.cuda.is_available() is False!"
    print(
        f"[train_tabddpm] device={dev_label} torch={torch.__version__} "
        f"variants={args.variants} seeds={args.seeds} modes={args.modes} folds={args.folds} "
        f"steps={args.steps} phys_w={args.phys_weight} t_max={args.phys_t_max} "
        f"warmup={args.phys_warmup} every={args.phys_every} pilot={args.pilot}",
        flush=True,
    )

    cases = list(iter_cases(modes=args.modes, folds=args.folds, verify_preserved=True))
    run_log: List[Dict[str, object]] = []
    t_all = time.monotonic()

    for variant in args.variants:
        for seed_id in args.seeds:
            for case in cases:
                out_path = gen_path("tabddpm", variant, seed_id, case.mode, case.fold)
                if not args.pilot and out_path.exists() and not args.overwrite:
                    with np.load(out_path) as d:
                        np.testing.assert_array_equal(d["train"], case.tr)
                        assert int(d["steps"]) == args.steps
                        assert str(d["sha"]) == str(case.data["sha"])
                    print(
                        f"  [skip] {variant} seed={seed_id} {case.mode}_{case.fold} (exists)",
                        flush=True,
                    )
                    continue

                res = train_and_sample_fold(
                    case,
                    variant=variant,
                    seed_id=seed_id,
                    steps=args.steps,
                    device=device,
                    phys_weight=args.phys_weight,
                    qbound_weight=args.qbound_weight,
                    phys_t_max=args.phys_t_max,
                    phys_warmup=args.phys_warmup,
                    phys_batch=args.phys_batch,
                    phys_every=args.phys_every,
                    phys_mode=args.phys_mode,
                    rollout_steps=args.rollout_steps,
                    grad_clip=args.grad_clip,
                )

                if not args.pilot:
                    save_gen_npz(
                        out_path,
                        case=case,
                        variant=variant,
                        seed_id=seed_id,
                        seed=res["seed"],
                        steps=args.steps,
                        samples=res["samples"],
                        lo=res["lo"],
                        hi=res["hi"],
                        loss=res["loss"],
                        loss_names=res["loss_names"],
                        physics_loss=res["physics_loss"],
                        phys_weight=res["phys_weight"],
                        seconds=res["seconds"],
                        device=dev_label,
                        overflow=res["overflow"],
                        quality_dict=res["quality_dict"],
                        extra=res["extra"],
                    )

                q = res["quality_dict"]
                phys_arr = res["physics_loss"]
                nz = phys_arr[:, 0] > 0
                p_start = float(phys_arr[nz][: min(64, int(nz.sum())), 0].mean()) if nz.any() else 0.0
                p_end = float(phys_arr[nz][-min(64, int(nz.sum())) :, 0].mean()) if nz.any() else 0.0
                d_end = float(res["loss"][-min(64, args.steps) :, 1].mean())
                print(
                    f"  [done] {variant:12s} s{seed_id} {case.mode[:3]}_{case.fold} "
                    f"t={res['seconds']:5.1f}s diff={d_end:.4f} phys={p_start:.3f}->{p_end:.3f} "
                    f"unseen_pv={q['unseen_pair_pos']:.4f} corr={q['corr_mae']:.4f} "
                    f"rail_c={q['hr_hl_corr_mae']:.4f} pv_res={q['pv_residual_mae']:.4f} "
                    f"pv_dist={q['pv_manifold_dist']:.4f} uniq={q['unique_ratio']:.4f} "
                    f"copy={q['copy_positive']:.4f} ovf={res['overflow']:.4f}",
                    flush=True,
                )
                run_log.append(
                    dict(
                        variant=variant,
                        seed_id=seed_id,
                        seed=int(res["seed"]),
                        mode=case.mode,
                        fold=case.fold,
                        steps=args.steps,
                        seconds=float(res["seconds"]),
                        device=dev_label,
                        phys_weight=float(res["phys_weight"]),
                        diff_loss_end=d_end,
                        phys_loss_start=p_start,
                        phys_loss_end=p_end,
                        overflow=float(res["overflow"]),
                        **q,
                    )
                )

    total_sec = time.monotonic() - t_all
    print(f"[train_tabddpm] Completed {len(run_log)} runs in {total_sec:.1f}s ({total_sec/60.0:.2f}m).", flush=True)

    if not args.pilot and run_log:
        log_path = OUTPUTS_DIR / "tabddpm" / "train_log.json"
        existing: List[Dict[str, object]] = []
        if log_path.exists():
            try:
                existing = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        # Deduplicate by (variant, seed_id, mode, fold) keeping latest
        by_key = {(r["variant"], r["seed_id"], r["mode"], r["fold"]): r for r in existing}
        for r in run_log:
            by_key[(r["variant"], r["seed_id"], r["mode"], r["fold"])] = r
        merged = [by_key[k] for k in sorted(by_key.keys())]
        log_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
