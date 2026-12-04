"""CPU checks before running the Euler-trained MAGI-1 on 2D_SRBA_OOOO without any training ("zero shot").

The Euler model only knows Euler's variables and units: density, momentum, pressure, dimensionless, conditioned
on gamma. SRBA is in SI units with velocities. The Euler equations are unchanged by rescaling density, length
and time, so SRBA can be written in Euler's variables exactly:

    density' = rho / rho_ref,  momentum' = rho u / (rho_ref u_ref),  pressure' = p / (rho_ref u_ref^2)

rho_ref is free (air at rest -> 1). u_ref sets the pace: a velocity of 1 moves k pixels per frame in Euler's
data, and u_ref is chosen so SRBA moves at the same pixels per frame (u_ref = k_euler / k_srba). k is measured
from the data, as the least-squares coefficient of the mass equation (d rho / dt = -div m, per frame and pixel),
and for SRBA checked against the known dt / dx (0.7 us / 150 um).

1. pace:     k of Euler (test sims) and of SRBA, so u_ref, and where the mapped SRBA values fall in Euler's range.
2. baseline: "copy frame s" (s = 0, 10, 20) on the 60 SRBA test sims, scored like evaluate.benchmark in the F3
             VAE's normalization on frames s + 10, s + 20, ... <= 100: the score a model gets for predicting
             that nothing moves. For reference the same on Euler test sims from frame 0.

python -m magi_finetuning.eval.srba_transfer_check --out <dir> [--euler-sims 60]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from magi_finetuning.data import Normalization
from magi_finetuning.datasets import DATASETS, srba_bubbles, srba_mach
from magi_finetuning.settings import SCRATCH

F3 = SCRATCH / "magi1_vae_F3_vrmse_loss_io_lr20_wide16_refine64_40epochs" / "vae_best.safetensors"
SRBA_DT, SRBA_DX = 0.7e-6, 1.5e-4  # s per frame, m per pixel (metadata)
FIT_FRAMES = (20, 40, 60, 80)


def mass_fit(f):
    """f: (4, T, X, Y) density, momentum_x (along X), momentum_y (along Y), pressure. Least squares of
    rho[t+1] - rho[t-1] on the central differences of the momenta: k = -coefficient / 2 per axis, and R^2."""
    f = f.double()
    rows, targets = [], []
    for t in FIT_FRAMES:
        targets.append((f[0, t + 1] - f[0, t - 1])[1:-1, 1:-1].flatten())
        rows.append(torch.stack([((f[1, t, 2:, 1:-1] - f[1, t, :-2, 1:-1]) / 2).flatten(),
                                 ((f[2, t, 1:-1, 2:] - f[2, t, 1:-1, :-2]) / 2).flatten()], dim=1))
    a, y = torch.cat(rows), torch.cat(targets)
    coef = torch.linalg.solve(a.T @ a, a.T @ y)
    r2 = 1 - (y - a @ coef).pow(2).sum() / (y - y.mean()).pow(2).sum()
    return (-coef / 2).tolist(), r2.item()


def box_fit(f, size=32, stride=16):
    """The same k from the integral form of the mass equation over boxes: the mass in a box changes by the
    momentum flux through its sides (face value = mean of the two pixels it separates). No derivative is taken
    across a shock, so this is not biased low by under-resolved jumps the way the pointwise fit is."""
    f = f.double()
    rho, mx, my = f[0], f[1], f[2]
    X, Y = rho.shape[-2:]
    lhs, rhs = [], []
    for t in range(2, rho.shape[0] - 1, 3):
        dm = rho[t + 1] - rho[t - 1]
        fx = (mx[t, 1:] + mx[t, :-1]) / 2  # flux through the face between x-1 and x, (X-1, Y)
        fy = (my[t, :, 1:] + my[t, :, :-1]) / 2
        for i in range(1, X - size, stride):
            for j in range(1, Y - size, stride):
                lhs.append(dm[i:i + size, j:j + size].sum())
                out = (fx[i + size - 1, j:j + size].sum() - fx[i - 1, j:j + size].sum()
                       + fy[i:i + size, j + size - 1].sum() - fy[i:i + size, j - 1].sum())
                rhs.append(-2 * out)
    a, y = torch.stack(rhs), torch.stack(lhs)
    k = (a @ y) / (a @ a)
    r2 = 1 - (y - k * a).pow(2).sum() / (y - y.mean()).pow(2).sum()
    return k.item(), r2.item()


def srba_as_euler(sample, rho_ref: float, u_ref: float) -> torch.Tensor:
    """(4, T, X, Y) in Euler's variables; the SRBA reader already returns Euler's (x, y) layout."""
    rho, ux, uy, p = (sample[c].double() for c in ("density", "velocityX", "velocityY", "pressure"))
    fields = torch.stack([rho / rho_ref, rho * ux / (rho_ref * u_ref), rho * uy / (rho_ref * u_ref),
                          p / (rho_ref * u_ref ** 2)])
    return fields.float()


def srba_raw(sample) -> torch.Tensor:
    """(4, T, X, Y) SI: density, momentum (rho u), pressure (for the pace fit; the reader gives (x, y))."""
    rho = sample["density"].double()
    return torch.stack([rho, rho * sample["velocityX"].double(), rho * sample["velocityY"].double(),
                        sample["pressure"].double()])


def copy_frame_scores(fields, normalization, start, ssim_fn):
    """Benchmark metrics of predicting frame `start` for every later frame (frames start + 10, ... <= 100)."""
    from magi_finetuning.eval.report import benchmark_metrics

    x = normalization.apply(fields[None])  # (1, 4, T, X, Y)
    frames = torch.tensor([start + k for k in range(10, 91, 10) if start + k <= 100])
    target = x.index_select(2, frames).clamp(-1, 1)
    prediction = x[:, :, start:start + 1].expand_as(target).clamp(-1, 1)
    return benchmark_metrics(prediction.contiguous(), target, ssim_fn)


def saturated(normalization, f) -> list[float]:
    """Percent of values per channel at the clamp (apply already clamps to [-1, 1])."""
    x = normalization.apply(f[None])[0]
    return [100 * float((x[i].abs() >= 1 - 1e-6).float().mean()) for i in range(x.shape[0])]


def summarize(rows):
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--euler-sims", type=int, default=60)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    from torch.utils.data import DataLoader, Subset
    from windinet.losses import SSIMLoss

    euler, srba = DATASETS["euler"], DATASETS["srba"]
    normalization = Normalization.of_vae_checkpoint(str(F3))
    print("F3 normalization:", normalization.describe(), flush=True)
    ssim_fn = SSIMLoss(channels=4)
    loader = lambda ds, idx: DataLoader(Subset(ds, idx), batch_size=None, num_workers=args.workers)
    result = {}

    # --- Euler: pace and the copy-frame-0 baseline, on sims spread evenly over the test set (all gammas)
    e_data = euler.reader(euler.test_h5, 101)
    e_idx = np.linspace(0, len(e_data) - 1, args.euler_sims).round().astype(int).tolist()
    e_k, e_r2, e_box, e_box_r2, e_scores, e_clip = [], [], [], [], [], []
    for sample in loader(e_data, e_idx):
        f = torch.stack([sample[c] for c in euler.channels])
        k, r2 = mass_fit(f)
        e_k.append(k), e_r2.append(r2)
        k, r2 = box_fit(f)
        e_box.append(k), e_box_r2.append(r2)
        e_scores.append(copy_frame_scores(f, normalization, 0, ssim_fn))
        e_clip.append(saturated(normalization, f))
    k_euler = float(np.median(e_box))
    result["euler"] = {"sims": len(e_idx), "k_box_median": k_euler,
                       "k_box_spread_10_90": [float(np.percentile(e_box, 10)), float(np.percentile(e_box, 90))],
                       "r2_box_median": float(np.median(e_box_r2)),
                       "k_pointwise_median": float(np.median(e_k)), "r2_pointwise_median": float(np.median(e_r2)),
                       "saturated_percent_mean": dict(zip(euler.channels, np.mean(e_clip, 0).tolist())),
                       "copy_frame0": summarize(e_scores)}
    print(json.dumps(result["euler"], indent=1), flush=True)

    # --- SRBA: pace on train sims (raw SI), then the mapping and the baselines on the 60 test sims
    s_train = srba.reader(srba.train_h5, 101)
    s_idx = list(range(0, len(s_train), 16))  # one sim of each (Mach, bubble count) group
    s_k, s_r2, s_box, s_box_r2, ambient = [], [], [], [], []
    for sample in loader(s_train, s_idx):
        k, r2 = mass_fit(srba_raw(sample))
        s_k.append(k), s_r2.append(r2)
        k, r2 = box_fit(srba_raw(sample))
        s_box.append(k), s_box_r2.append(r2)
        ambient.append(float(sample["density"][0].median()))
    k_srba_fit = float(np.median(s_box))
    k_srba = SRBA_DT / SRBA_DX  # exact, pixels per frame per m/s
    rho_ref = float(np.median(ambient))
    u_ref = k_euler / k_srba_fit  # both from the box fit, so its small bias (~2% low on SRBA) cancels
    result["srba_pace"] = {"sims": len(s_idx), "k_box_median_per_m_s": k_srba_fit, "k_exact_per_m_s": k_srba,
                           "box_over_exact": k_srba_fit / k_srba, "r2_box_median": float(np.median(s_box_r2)),
                           "pointwise_over_exact": float(np.median(s_k)) / k_srba,
                           "r2_pointwise_median": float(np.median(s_r2)),
                           "rho_ref": rho_ref, "u_ref_m_s": u_ref, "p_ref_Pa": rho_ref * u_ref ** 2,
                           "u_ref_with_exact_srba": k_euler / k_srba}
    print(json.dumps(result["srba_pace"], indent=1), flush=True)

    s_test = srba.reader(srba.test_h5, 101)
    ranges = {c: [np.inf, -np.inf] for c in euler.channels}
    clipped = {c: [] for c in euler.channels}
    by_start = {0: [], 10: [], 20: []}
    by_group = {}
    for sample in loader(s_test, list(range(len(s_test)))):
        f = srba_as_euler(sample, rho_ref, u_ref)
        for i, (c, v) in enumerate(zip(euler.channels, saturated(normalization, f))):
            ranges[c] = [min(ranges[c][0], float(f[i].min())), max(ranges[c][1], float(f[i].max()))]
            clipped[c].append(v)
        for start in by_start:
            score = copy_frame_scores(f, normalization, start, ssim_fn)
            by_start[start].append(score)
            by_group.setdefault((start, srba_mach(sample["id"])), []).append(score["vrmse"])
    result["srba_mapped"] = {
        "ranges": ranges, "euler_ranges": {c: [s["min"], s["max"]] for c, s in
                                           ((c, normalization_stats(normalization)[c]) for c in euler.channels)},
        "saturated_percent_mean": {c: float(np.mean(v)) for c, v in clipped.items()},
        "saturated_percent_max": {c: float(np.max(v)) for c, v in clipped.items()},
    }
    result["srba_copy_frame"] = {f"from_frame_{s}": summarize(v) for s, v in by_start.items()}
    result["srba_copy_frame_vrmse_by_mach"] = {f"from_frame_{s}_mach_{m}": float(np.mean(v))
                                               for (s, m), v in sorted(by_group.items())}
    print(json.dumps({k: result[k] for k in ("srba_mapped", "srba_copy_frame", "srba_copy_frame_vrmse_by_mach")},
                     indent=1), flush=True)
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    print("saved", out / "summary.json")


def normalization_stats(normalization):
    import yaml

    return yaml.safe_load(open(normalization.stats_file))["data_normalization_stats"]


if __name__ == "__main__":
    main()
