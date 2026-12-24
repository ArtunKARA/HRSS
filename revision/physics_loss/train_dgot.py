"""Multi-seed GPU training for Baseline DGOT (`dgot_base`) and Differentiable
Physics-Loss DGOT (`dgot_phys`) on HRSS 18-channel integer sensor data.

Strict preservation rule: writes exclusively inside `revision/physics_loss/outputs/dgot/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common import (
    BATCH_SIZE,
    DGOT_STEPS,
    FOLDS,
    MODES,
    OUTPUTS_DIR,
    PHYSICS_LOSS_NAMES,
    SEED_IDS,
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
from physics_loss import PhysicsSensorLoss
from quality import evaluate_quality

import numpy as np
import torch
import torch.nn.functional as F

DGOT_UPSTREAM = str(UPSTREAM_DIR / "DGOT")
if DGOT_UPSTREAM not in sys.path:
    sys.path.insert(0, DGOT_UPSTREAM)

from models.DC_Discriminator import discriminator
from models.GaussionDiffusion import (
    Diffusion_Coefficients,
    Posterior_Coefficients,
    q_sample_pairs,
    sample_posterior,
)
from models.Generator import Unet


def train_and_generate_dgot(
    x_unit: torch.Tensor,
    y_train: torch.Tensor,
    n_gen: int,
    phys_module: PhysicsSensorLoss,
    *,
    steps: int = DGOT_STEPS,
    batch_size: int = BATCH_SIZE,
    phys_weight: float = 0.0,
    phys_mode: str = "both",
    phys_batch: int = 64,
    grad_clip: float = 0.0,
    use_cuda_graph: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Train DGOT (base or physics-informed) and sample `n_gen` synthetic positives.

    Args:
        x_unit: Float32 tensor `(N_tr, 18)` scaled to `[-1, 1]` on target device.
        y_train: Long tensor `(N_tr,)` binary labels on target device.
        n_gen: Number of synthetic positive rows to sample.
        phys_module: Train-fold-fitted `PhysicsSensorLoss` on target device.
        steps: Number of generator/discriminator update steps (default 1280).
        batch_size: Minibatch size (default 64).
        phys_weight: Multiplier lambda for `PhysicsSensorLoss` (`0.0` => `dgot_base`).
        phys_mode: How `dgot_phys` computes physics loss:
            - `'pos_batch'`: single-step `x0_hat` on diffused positive minibatch.
            - `'rollout'`: 4-step reverse-sampled positives from N(0, I).
            - `'both'`: 0.5 * pos_batch + 0.5 * rollout (teaches both denoising x0_hat
              and exact 4-step inference distribution).
        phys_batch: Batch size for dedicated positive physics loss pass.
        grad_clip: Optional max grad norm for G (0.0 disables clipping).
        use_cuda_graph: Use CUDA Graph replay when running on CUDA.

    Returns:
        (z_unit_np, losses_np, phys_losses_np, extra_info)
    """
    device = x_unit.device
    can_graph = bool(use_cuda_graph and device.type == "cuda")

    args = SimpleNamespace(num_timesteps=4, beta_min=0.1, beta_max=20.0, use_geometric=False)
    G = Unet(
        in_ch=1,
        out_ch=1,
        init_dim=18,
        nz=52,
        init_ch=16,
        ch_mult=[1, 2, 2],
        resnet_block_groups=4,
    ).to(device)
    D = discriminator(
        nc=2,
        ndf=32,
        init_ch=16,
        time_dime=32,
        act=torch.nn.LeakyReLU(0.2),
        out_class=2,
    ).to(device)

    go = torch.optim.RMSprop(G.parameters(), lr=0.005, alpha=0.9, capturable=can_graph)
    do = torch.optim.RMSprop(D.parameters(), lr=0.002, alpha=0.8, capturable=can_graph)

    c = Diffusion_Coefficients(args, device)
    c.a_s_cum = torch.cumprod(c.a_s, 0)
    c.sigmas_cum = torch.sqrt(1.0 - c.a_s_cum ** 2)
    post = Posterior_Coefficients(args, device)
    weights = 1.0 / (1.0 + torch.log1p(post.alphas_cumprod / (1.0 - post.alphas_cumprod)))

    x_pos_unit = x_unit[y_train == 1]
    n_all = int(len(y_train))
    n_pos = int(len(x_pos_unit))
    ones_phys_lbl = torch.ones((phys_batch,), device=device, dtype=torch.long)
    ones_phys_oh = F.one_hot(ones_phys_lbl, 2).float()
    uniform_phys_w = torch.ones((phys_batch,), device=device, dtype=torch.float32)
    step_t_vecs = [
        torch.full((phys_batch,), s_idx, device=device, dtype=torch.long)
        for s_idx in range(4)
    ]

    def sample_step(noisy: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cond = torch.cat([torch.randn(len(label), 50, device=device), F.one_hot(label, 2).float()], dim=1)
        x0_hat = G(noisy, t, cond)
        return sample_posterior(post, x0_hat, noisy, t), x0_hat

    def sample_pos_rollout() -> torch.Tensor:
        z = torch.randn(phys_batch, 1, 18, device=device)
        for s_idx in (3, 2, 1, 0):
            cond = torch.cat([torch.randn(phys_batch, 50, device=device), ones_phys_oh], dim=1)
            x0_hat = G(z, step_t_vecs[s_idx], cond)
            z = sample_posterior(post, x0_hat, z, step_t_vecs[s_idx])
        return z[:, 0, :]

    def pack_components(comp: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([comp[k].detach() for k in PHYSICS_LOSS_NAMES])

    def train_step() -> Tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(n_all, (batch_size,), device=device)
        label = y_train[ix]

        def objective(current: torch.Tensor, target: float, t_vec: torch.Tensor, noisy_in: torch.Tensor):
            logits, real_score = D(current, t_vec, noisy_in)
            ce = -F.one_hot(label, 2) * torch.log(F.softmax(logits, dim=1) + 1e-10)
            loss_val = (weights[t_vec, None] * ce + F.softplus(target * real_score)).mean()
            return loss_val, real_score

        # --- Discriminator update ---
        D.requires_grad_(True)
        do.zero_grad()
        t_d = torch.randint(4, (batch_size,), device=device)
        clean, noisy_d = q_sample_pairs(c, x_unit[ix, None, :], t_d)
        clean.requires_grad_()
        real_loss, real_score = objective(clean, -1.0, t_d, noisy_d)
        grad = torch.autograd.grad(real_score.sum(), clean, create_graph=True)[0]
        fake_d, _ = sample_step(noisy_d, t_d, label)
        fake_loss, _ = objective(fake_d.detach(), 1.0, t_d, noisy_d)
        dl = real_loss + fake_loss + 0.025 * grad.square().flatten(1).sum(1).mean()
        dl.backward()
        do.step()

        # --- Generator update ---
        D.requires_grad_(False)
        go.zero_grad()
        t_g = torch.randint(4, (batch_size,), device=device)
        _, noisy_g = q_sample_pairs(c, x_unit[ix, None, :], t_g)
        fake_g, x0_hat_g = sample_step(noisy_g, t_g, label)
        gl_adv, _ = objective(fake_g, -1.0, t_g, noisy_g)

        if phys_weight > 0.0:
            if phys_mode == "pos_batch":
                pos_ix = torch.randint(n_pos, (phys_batch,), device=device)
                t_p = torch.randint(4, (phys_batch,), device=device)
                _, noisy_p = q_sample_pairs(c, x_pos_unit[pos_ix, None, :], t_p)
                cond_p = torch.cat([torch.randn(phys_batch, 50, device=device), ones_phys_oh], dim=1)
                x0_hat_p = G(noisy_p, t_p, cond_p)[:, 0, :]
                l_phys, comp = phys_module(
                    x0_hat_p, input_space="unit", sample_weights=uniform_phys_w, return_components=True
                )
            elif phys_mode == "rollout":
                z_pos = sample_pos_rollout()
                l_phys, comp = phys_module(
                    z_pos, input_space="unit", sample_weights=uniform_phys_w, return_components=True
                )
            elif phys_mode == "both":
                pos_ix = torch.randint(n_pos, (phys_batch,), device=device)
                t_p = torch.randint(4, (phys_batch,), device=device)
                _, noisy_p = q_sample_pairs(c, x_pos_unit[pos_ix, None, :], t_p)
                cond_p = torch.cat([torch.randn(phys_batch, 50, device=device), ones_phys_oh], dim=1)
                x0_hat_p = G(noisy_p, t_p, cond_p)[:, 0, :]
                l_phys_1, comp_1 = phys_module(
                    x0_hat_p, input_space="unit", sample_weights=uniform_phys_w, return_components=True
                )
                z_pos = sample_pos_rollout()
                l_phys_2, comp_2 = phys_module(
                    z_pos, input_space="unit", sample_weights=uniform_phys_w, return_components=True
                )
                l_phys = 0.5 * (l_phys_1 + l_phys_2)
                comp = {k: 0.5 * (comp_1[k] + comp_2[k]) for k in PHYSICS_LOSS_NAMES}
            else:
                raise ValueError(f"Unknown phys_mode={phys_mode!r}")

            gl_total = gl_adv + float(phys_weight) * l_phys
            gl_total.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(G.parameters(), grad_clip)
            go.step()
            phys_vec = pack_components(comp)
        else:
            gl_total = gl_adv
            gl_total.backward()
            go.step()
            with torch.no_grad():
                # Deterministic diagnostic on positive rows in current batch (zero RNG perturbation)
                _, comp = phys_module(
                    x0_hat_g[:, 0, :].detach(),
                    input_space="unit",
                    sample_weights=(label == 1).float(),
                    return_components=True,
                )
                phys_vec = pack_components(comp)

        loss_vec = torch.stack([gl_adv.detach(), dl.detach(), gl_total.detach()])
        return loss_vec, phys_vec

    loss_rows: List[torch.Tensor] = []
    phys_rows: List[torch.Tensor] = []

    if can_graph:
        warmup = min(8, steps)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                lv, pv = train_step()
                loss_rows.append(lv)
                phys_rows.append(pv)
            if steps > warmup:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    g_lv, g_pv = train_step()
                for _ in range(steps - warmup):
                    graph.replay()
                    loss_rows.append(g_lv.clone())
                    phys_rows.append(g_pv.clone())
        torch.cuda.current_stream().wait_stream(stream)
    else:
        for _ in range(steps):
            lv, pv = train_step()
            loss_rows.append(lv)
            phys_rows.append(pv)

    # Sample synthetic positive instances via 4-step reverse diffusion
    G.eval()
    with torch.no_grad():
        batches: List[torch.Tensor] = []
        for z in torch.randn(n_gen, 1, 18, device=device).split(512):
            lbl = torch.ones(len(z), device=device, dtype=torch.long)
            for s_idx in reversed(range(4)):
                t_s = torch.full((len(z),), s_idx, device=device, dtype=torch.long)
                z, _ = sample_step(z, t_s, lbl)
            batches.append(z[:, 0, :])
        z_unit = torch.cat(batches, dim=0).detach().cpu().numpy()

    losses_np = torch.stack(loss_rows).detach().cpu().numpy()
    phys_np = torch.stack(phys_rows).detach().cpu().numpy()
    extra = dict(
        phys_mode=str(phys_mode if phys_weight > 0.0 else "none"),
        phys_batch=np.int64(phys_batch),
        use_cuda_graph=np.bool_(can_graph),
        grad_clip=np.float64(grad_clip),
    )
    return z_unit, losses_np, phys_np, extra


def run_case(
    case: FoldCase,
    *,
    variant: str,
    seed_id: int,
    steps: int,
    phys_weight: float,
    phys_mode: str,
    phys_batch: int,
    grad_clip: float,
    use_cuda_graph: bool,
    device: torch.device,
    device_label: str,
    overwrite: bool = False,
) -> Dict[str, object]:
    out_path = gen_path("dgot", variant, seed_id, case.mode, case.fold)
    seed = fold_seed(case.mode, case.fold, seed_id)

    if out_path.exists() and not overwrite:
        with np.load(out_path) as d:
            np.testing.assert_array_equal(d["train"], case.tr)
            assert int(d["seed"]) == seed
            assert int(d["steps"]) == steps
            q = json.loads(str(d["quality_json"]))
        return dict(
            variant=variant,
            seed_id=seed_id,
            seed=seed,
            mode=case.mode,
            fold=case.fold,
            skipped=True,
            seconds=float(d["seconds"]),
            quality=q,
        )

    set_seed(seed)
    t0 = time.monotonic()

    x_tr = case.x_train
    y_tr = case.y_train
    lo, hi, scale = fit_minmax(x_tr)
    u_tr = to_unit(x_tr, lo, scale)

    # Fit PhysicsSensorLoss strictly on this fold's integer-rounded training split
    phys_module = PhysicsSensorLoss.from_train_fold(x_tr, y_tr, device=device)

    x_tensor = torch.tensor(u_tr, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_tr, dtype=torch.long, device=device)

    z_unit, losses_np, phys_np, extra = train_and_generate_dgot(
        x_tensor,
        y_tensor,
        case.n_gen,
        phys_module,
        steps=steps,
        batch_size=BATCH_SIZE,
        phys_weight=phys_weight,
        phys_mode=phys_mode,
        phys_batch=phys_batch,
        grad_clip=grad_clip,
        use_cuda_graph=use_cuda_graph,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.monotonic() - t0

    raw_phys = from_unit(z_unit, lo, scale)
    samples, overflow = clip_and_round(raw_phys, lo, hi)
    quality_dict = evaluate_quality(x_tr, y_tr, samples, physics_module=phys_module)

    save_gen_npz(
        out_path,
        case=case,
        variant=variant,
        seed_id=seed_id,
        seed=seed,
        steps=steps,
        samples=samples,
        lo=lo,
        hi=hi,
        loss=losses_np,
        loss_names=("g_adv", "d_loss", "g_total"),
        physics_loss=phys_np,
        phys_weight=phys_weight,
        seconds=seconds,
        device=device_label,
        overflow=overflow,
        quality_dict=quality_dict,
        extra=extra,
    )
    return dict(
        variant=variant,
        seed_id=seed_id,
        seed=seed,
        mode=case.mode,
        fold=case.fold,
        skipped=False,
        seconds=seconds,
        overflow=overflow,
        phys_start=float(np.mean(phys_np[:32, 0])),
        phys_end=float(np.mean(phys_np[-32:, 0])),
        quality=quality_dict,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train multi-seed DGOT (base and physics-loss) on GPU.")
    p.add_argument(
        "--variants",
        nargs="+",
        default=["dgot_base", "dgot_phys"],
        help="Variants to run (e.g. dgot_base dgot_phys).",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEED_IDS), help="Seed IDs (default: 0 1 2).")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    p.add_argument("--steps", type=int, default=DGOT_STEPS)
    p.add_argument("--phys-weight", type=float, default=0.5, help="Physics loss lambda for dgot_phys.")
    p.add_argument("--phys-mode", type=str, default="both", choices=["pos_batch", "rollout", "both"])
    p.add_argument("--phys-batch", type=int, default=64)
    p.add_argument("--grad-clip", type=float, default=10.0, help="Gradient norm clip for G in dgot_phys (0 disables).")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture.")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution (for dry runs).")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output .npz files.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_dirs()
    device, device_label = get_device(prefer_cuda=not args.cpu)
    if not args.cpu:
        assert device.type == "cuda", "CUDA GPU expected but not available! Check PYTHONPATH for hrss-cu128."

    print(
        f"[train_dgot] device={device_label} torch={torch.__version__} "
        f"variants={args.variants} seeds={args.seeds} modes={args.modes} folds={args.folds} "
        f"steps={args.steps} phys_weight={args.phys_weight} phys_mode={args.phys_mode} "
        f"cuda_graph={not args.no_cuda_graph}",
        flush=True,
    )

    t_all = time.monotonic()
    cases = list(iter_cases(modes=args.modes, folds=args.folds, verify_preserved=True))
    records = []

    for variant in args.variants:
        is_base = variant == "dgot_base"
        lam = 0.0 if is_base else float(args.phys_weight)
        gclip = 0.0 if is_base else float(args.grad_clip)
        for seed_id in args.seeds:
            for case in cases:
                info = run_case(
                    case,
                    variant=variant,
                    seed_id=seed_id,
                    steps=args.steps,
                    phys_weight=lam,
                    phys_mode=args.phys_mode,
                    phys_batch=args.phys_batch,
                    grad_clip=gclip,
                    use_cuda_graph=not args.no_cuda_graph,
                    device=device,
                    device_label=device_label,
                    overwrite=args.overwrite,
                )
                records.append(info)
                q = info["quality"]
                tag = "SKIP" if info["skipped"] else f"{info['seconds']:.2f}s"
                phys_str = (
                    ""
                    if info["skipped"]
                    else f" phys:{info['phys_start']:.3f}->{info['phys_end']:.3f}"
                )
                print(
                    f"  {variant} s{seed_id} {case.mode[:3]}_{case.fold} [{tag}]{phys_str} | "
                    f"corr={q['corr_mae']:.4f} rail={q['hr_hl_corr_mae']:.4f} "
                    f"pv_res={q['pv_residual_mae']:.4f} pv_dist={q['pv_manifold_dist']:.4f} "
                    f"unseen={q['unseen_pair_pos']:.4f} uniq={q['unique_ratio']:.4f} "
                    f"copy={q['copy_positive']:.4f}",
                    flush=True,
                )

    total_sec = time.monotonic() - t_all
    log_path = OUTPUTS_DIR / "dgot" / "train_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            dict(
                device=device_label,
                torch_version=torch.__version__,
                total_seconds=total_sec,
                args=vars(args),
                n_runs=len(records),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[train_dgot] Finished {len(records)} runs in {total_sec:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
