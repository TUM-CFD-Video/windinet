import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import typer
import yaml
from conftest import load_script
from torch.utils.data import DataLoader

from wanflow.corrector.config import CorrectorStageConfig
from wanflow.data.augment import SYMMETRIES, symmetry
from wanflow.data.dataset import FrameDataset
from wanflow.data.reader import load_field_stats
from wanflow.data.specs import EULERMQ, SRBA_OOOO
from wanflow.data.splits import val_split
from wanflow.dit.config import DitStageConfig
from wanflow.experiment.config import load_config
from wanflow.experiment.log import log_metrics
from wanflow.experiment.runs import load_state, run_dataset, save_state, write_config, write_index
from wanflow.field_adapter import FieldAdapter, GroupedAdapter, load_adapter
from wanflow.field_adapter.bijections import PreNorm
from wanflow.field_adapter.grouping import shared_vector_stats
from wanflow.metrics import PHYSICS_METRICS, Aggregate, balance, extremes, front, vrmse
from wanflow.vae.config import LossConfig, VaeStageConfig
from wanflow.vae.evaluate import evaluate, render
from wanflow.vae.loss import loss_terms
from wanflow.vae.roundtrip import round_trip
from wanflow.vae.weights import load_weights

FIELDS = ["density", "momentum_x", "momentum_y", "pressure", "log_density", "log_pressure"]
STATS = {k: {"mean": 0.0, "std": 1.0, "min": -3.0, "max": 3.0} for k in FIELDS}
SRBA_STATS = {k: {"mean": 0.1, "std": 2.0, "min": -9.0, "max": 9.0} for k in SRBA_OOOO.fields}
SRBA_STATS["log_pressure"] = {"mean": 0.1, "std": 2.0, "min": -5.0, "max": 5.0}  # own bounds: log_fields matter
NAMED = ["name=t", "description=t"]


def _adapter(n):
    return FieldAdapter(mean=[0.0] * n, std=[1.0] * n, log_channels=([True, False, False, True])[:n])


def test_two_and_three_field_round_trips_are_exact():
    for n in (2, 3):
        a = _adapter(n)
        x = torch.rand(2, n, 8, 8) + 0.1  # positive, so the log channels are fine
        a.init_from_data(x)
        with torch.no_grad():
            a.mix.weight.add_(torch.randn_like(a.mix.weight) * 0.3)
        assert torch.allclose(a.inverse(a(x)), x, atol=1e-4, rtol=1e-4)
        assert a(x).abs().max() < 1.0


def test_four_to_three_round_trip_is_pseudo_inverse():
    a = _adapter(4)
    x = torch.rand(2, 4, 8, 8) + 0.1
    z = a.mix(a.prenorm(x))
    assert torch.allclose(a.mix(a.mix.inverse(z)), z, atol=1e-5)  # W W^+ W = W: exact on the row space
    assert a.inverse(a(x)).shape == x.shape


def test_grouped_adapter_drops_fields_in_no_group():
    a = GroupedAdapter([["density", "momentum_x", "momentum_y"]], STATS, EULERMQ)
    x = a.select(torch.rand(2, 4, 8, 8) + 0.1)
    a.init_from_data(x)
    assert a.fields == ["density", "momentum_x", "momentum_y"] and x.shape[1] == 3
    assert torch.allclose(a.inverse(a(x)), x, atol=1e-4)


def test_widened_vae_starts_as_the_pretrained_one():
    from diffusers import AutoencoderKLWan

    from wanflow.vae.model import widen_io

    vae = AutoencoderKLWan(base_dim=8, num_res_blocks=1, dim_mult=[1, 1, 1, 1], z_dim=4).eval()
    x = torch.randn(1, 4, 5, 32, 32)
    with torch.no_grad():
        z3 = vae.encode(x[:, :3]).latent_dist.mode()
        widen_io(vae, 4)
        z = vae.encode(x).latent_dist.mode()
        y = vae.decode(z).sample
    assert torch.allclose(z, z3) and y.shape[1] == 4 and y[:, 3].abs().max() == 0
    a = GroupedAdapter([FIELDS[:4]], STATS, EULERMQ)
    assert a.channels == 4 and a(torch.rand(2, 4, 8, 8) + 0.1)[0].shape[1] == 4


def test_copy_start_of_a_fourth_channel():
    from diffusers import AutoencoderKLWan

    from wanflow.vae.model import widen_io

    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=8, num_res_blocks=1, dim_mult=[1, 1, 1, 1], z_dim=4).eval()
    w_in, w_out, b_out = (t.detach().clone() for t in (vae.encoder.conv_in.weight, *vae.decoder.conv_out.parameters()))
    widen_io(vae, 4, copy=True)
    torch.testing.assert_close(vae.encoder.conv_in.weight[:, :3], w_in * 3 / 4)
    torch.testing.assert_close(vae.encoder.conv_in.weight[:, 3:], w_in.mean(1, keepdim=True) * 3 / 4)
    torch.testing.assert_close(vae.decoder.conv_out.weight, torch.cat([w_out, w_out.mean(0, keepdim=True)]))
    torch.testing.assert_close(vae.decoder.conv_out.bias, torch.cat([b_out, b_out.mean(0, keepdim=True)]))
    with torch.no_grad():
        y = vae.decode(vae.encode(torch.randn(1, 4, 5, 16, 16)).latent_dist.mode()).sample
    assert y.shape[1] == 4 and y.isfinite().all()


def test_zero_start_is_the_default_and_keeps_the_pretrained_slots(tmp_path):
    from wanflow.vae.model import WanVAE

    _tiny_vae(tmp_path)
    kws = ({}, {"channels": 4}, {"channels": 4, "channel_init": "zero"})
    three, default, zero = (WanVAE("cpu", repo=str(tmp_path), **kw).vae for kw in kws)
    for a, b in zip(default.state_dict().values(), zero.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    w_in, (w_out, b_out) = zero.encoder.conv_in.weight, zero.decoder.conv_out.parameters()
    assert torch.equal(w_in[:, :3], three.encoder.conv_in.weight) and w_in[:, 3].abs().max() == 0
    assert torch.equal(w_out[:3], three.decoder.conv_out.weight) and w_out[3].abs().max() == 0
    assert torch.equal(b_out[:3], three.decoder.conv_out.bias) and b_out[3] == 0


def _tiny_vae(tmp_path, train="none", latent_channels=16):
    """A randomly initialised Wan VAE of few channels on the CPU, with latents_mean 0.1 and latents_std 2."""
    from diffusers import AutoencoderKLWan

    from wanflow.vae.model import WanVAE

    torch.manual_seed(0)
    tiny = AutoencoderKLWan(base_dim=8, num_res_blocks=1, dim_mult=[1, 1, 1, 1], z_dim=16)  # Wan's 16 latent channels
    tiny.register_to_config(latents_mean=[0.1] * 16, latents_std=[2.0] * 16)
    tiny.save_pretrained(tmp_path / "vae")
    return WanVAE("cpu", repo=str(tmp_path), train=train, latent_channels=latent_channels)


def test_wider_latents_start_as_the_pretrained_vae(tmp_path):
    vae, wide = _tiny_vae(tmp_path), _tiny_vae(tmp_path, "all", 32)
    rgb = torch.rand(1, 3, 5, 16, 16) * 2 - 1
    with torch.no_grad():
        (z, kl), (zw, klw) = vae.posterior(rgb), wide.posterior(rgb)
        torch.testing.assert_close(zw, torch.cat([z, z], 1))  # the new channels copy the old ones
        torch.testing.assert_close(klw, kl)
        torch.testing.assert_close(wide.decode(zw), vae.decode(z))  # decode(encode(x)) unchanged
    zw = wide.encode(rgb)
    wide.decode(zw).square().mean().backward()
    assert wide.vae.decoder.conv_in.weight.grad[:, 16:].abs().sum() > 0  # the decoder learns to read them
    v = wide.vae
    widened = [v.encoder.conv_out, v.quant_conv, v.post_quant_conv, v.decoder.conv_in]
    io = {id(p) for p in wide.io_params}
    assert all(id(p) in io for m in widened for p in m.parameters())  # trained at io_lr
    assert len(_tiny_vae(tmp_path, "all").io_params) == 4  # 16 channels: conv_in and conv_out alone


def test_latent_channels_and_orientations_validated():
    data = {"h5_path": "x", "stats_json": "x"}
    with pytest.raises(ValueError, match="multiple of 16"):
        VaeStageConfig(name="x", description="x", data=data, latent_channels=24, train={"vae_parts": "all"})
    with pytest.raises(ValueError, match="vae_parts all"):
        VaeStageConfig(name="x", description="x", data=data, latent_channels=32, train={"vae_parts": "decoder"})
    VaeStageConfig(name="x", description="x", data=data, latent_channels=32, train={"vae_parts": "all"})
    with pytest.raises(ValueError, match="flow direction"):
        VaeStageConfig(name="x", description="x", data=data | {"orientations": "flow"})


def test_kl_off_keeps_the_mean_latents_and_on_trains_the_encoder(tmp_path):
    vae = _tiny_vae(tmp_path, "all")
    a = GroupedAdapter([["density", "momentum_x", "momentum_y"]], STATS, EULERMQ)
    x = a.select(torch.rand(2, 4, 16, 16) + 0.1)
    a.init_from_data(x)
    rgb = a(x)[0][:, :, None]  # two one-frame clips
    torch.testing.assert_close(vae.encode(rgb), (vae.vae.encode(rgb).latent_dist.mode() - 0.1) / 2.0, rtol=0, atol=0)
    off = loss_terms(a, x, [vae], 1, LossConfig())
    assert off["loss"] == off["rmse"] + off["h1"]
    on = loss_terms(a, x, [vae], 1, LossConfig(kl=1e-3))
    assert torch.isfinite(on["kl"]) and on["kl"] > 0 and on["kl"] == off["kl"]
    assert on["loss"] == on["rmse"] + on["h1"] + 1e-3 * on["kl"]
    assert torch.autograd.grad(on["kl"], vae.vae.encoder.conv_in.weight)[0].abs().sum() > 0
    with pytest.raises(ValueError, match="loss.kl"):
        VaeStageConfig(name="x", description="x", data={"h5_path": "x", "stats_json": "x"}, loss={"kl": 1e-3})


def test_physics_metrics_known_answers():
    # a density ramp carried by a uniform flow: every interior face is exact, only the window edges miss half a cell
    n, w, u, p0, dt = 5, 256, 30.0, 1e5, 4 * SRBA_OOOO.display.frame_dt
    moved = torch.arange(n, dtype=torch.float64)[:, None] * u * dt / SRBA_OOOO.physics.dx  # px moved by each frame
    cols = torch.arange(w, dtype=torch.float64) - moved
    x = torch.empty(n, 4, w, w, dtype=torch.float64)
    x[:, 0], x[:, 1], x[:, 2], x[:, 3] = p0, u, 20.0, (10 + 0.01 * cols).log()[:, None]
    fields = list(SRBA_OOOO.fields)
    window, block = (balance(x, x, fields, SRBA_OOOO, dt, b) for b in (256, 64))
    assert window.tolist() == pytest.approx([1 / 256] * 4) and block.tolist() == pytest.approx([1 / 128 / 2**0.5] * 4)
    aggregate = Aggregate(fields, "cpu", stride=4, spec=SRBA_OOOO)
    aggregate.add(x.float(), x.float())
    assert set(PHYSICS_METRICS) <= aggregate.metrics().keys()
    # a step front 10 px per frame; the prediction's 11 px, then the truth with 1e-3 p0 on top
    p = torch.full((20, 4, w), p0, dtype=torch.float64)
    fast = p.clone()
    for k in range(20):
        p[k, :, : 10 + 10 * k], fast[k, :, : 10 + 11 * k] = 2 * p0, 2 * p0
    assert front(fast, p, torch.tensor(p0), torch.tensor(2 * p0))[0].item() == pytest.approx(1.1)
    assert front(p + 1e-3 * p0, p, torch.tensor(p0), torch.tensor(2 * p0)).tolist() == pytest.approx([1.0, 1e-3])
    assert front(fast[:1], p[:1], torch.tensor(p0), torch.tensor(2 * p0))[0].item() == 1  # one frame: no slope


def _uniform_start(tmp_path):
    """An srba-like sim of 9 frames, exactly uniform up to frame 4, written as the dataset stores it; its
    FrameDataset (whole trajectories) and a prediction with 1e-3 noise."""
    gen = torch.Generator().manual_seed(0)
    x = torch.ones(9, 4, 16, 16, dtype=torch.float64)
    x[4:] += torch.randn(5, 4, 16, 16, generator=gen, dtype=torch.float64)
    sid = "000_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN"
    with h5py.File(tmp_path / "s.h5", "w") as f:
        for i, n in enumerate(SRBA_OOOO.fields):
            v = x[:, i : i + 1].numpy()
            f.create_dataset(f"{sid}/{n.removeprefix('log_')}", data=np.exp(v) if n.startswith("log_") else v)
    sims = FrameDataset(tmp_path / "s.h5", [sid], None, 0, spec=SRBA_OOOO)
    x = sims[0][0]
    return sims, x, x + 1e-3 * torch.randn(x.shape, generator=gen)


def test_uniform_start_scored_over_the_trajectory_variance(tmp_path):
    sims, x, x_hat = _uniform_start(tmp_path)
    var = sims.variance(0).float()
    assert vrmse(x_hat[:2], x[:2]).min() > 1  # the sample's own variance is 0: the error explodes
    assert vrmse(x_hat[:2], x[:2], var).max() < 1e-2
    torch.testing.assert_close(vrmse(x_hat, x, var), vrmse(x_hat, x), rtol=1e-6, atol=0)  # whole trajectory: equal
    curves = [Aggregate(SRBA_OOOO.fields, "cpu") for _ in range(2)]
    curves[0].add(x_hat, x)
    curves[1].add(x_hat, x, var)
    assert max(curves[0].metrics()["vrmse_per_frame"]) > 1 and max(curves[1].metrics()["vrmse_per_frame"]) < 1e-2
    adapter = _srba_adapter()
    val, *_ = evaluate(adapter, DataLoader(sims, 1), [], 1, spec=SRBA_OOOO, variances={sims.ids[0]: var})
    assert val and all(k.startswith("vrmse") for k in val) and val["vrmse_mean"] < 1e-2


def test_single_frame_evaluation_passes_each_frame_alone(tmp_path):
    sims, x, _ = _uniform_start(tmp_path)
    adapter, vae, loader = _srba_adapter(), _tiny_vae(tmp_path), DataLoader(sims, 1)
    adapter.init_from_data(x)
    (_, _, single), (_, _, clip) = (
        next(iter(evaluate(adapter, loader, [vae], None, spec=SRBA_OOOO, single=s)[2].values())) for s in (True, False)
    )
    with torch.no_grad():
        alone = torch.cat([round_trip(adapter, f[None], [vae])[0] for f in x])
    torch.testing.assert_close(single, alone)
    assert not torch.allclose(clip, alone, atol=1e-3)  # the whole trajectory as one clip: time compression


def test_best_and_worst_test_sims_reconstructed_as_scored(tmp_path):
    sims, x, _ = _uniform_start(tmp_path)
    adapter, vae, loader = _srba_adapter(), _tiny_vae(tmp_path), DataLoader(sims, 1)
    adapter.init_from_data(x)
    final, _, examples = evaluate(adapter, loader, [vae], None, spec=SRBA_OOOO, single=True)
    sid = sims.ids[0]
    assert extremes(final["per_sim"]) == {"worst": sid, "best": sid}
    scored, again = next(iter(examples.values())), render(adapter, loader, [vae], False, True)[sid]
    assert all(torch.equal(a, b) for a, b in zip(scored[1:], again[1:], strict=True))
    assert extremes({"a": {"vrmse": 2}, "b": {"vrmse": 1}}) == {"worst": "a", "best": "b"}


def test_lola_span_scored_over_its_own_variance(tmp_path):
    sims, x, _ = _uniform_start(tmp_path)  # 9 frames, the shock from frame 4
    adapter, loader = _srba_adapter(), DataLoader(sims, 1)
    adapter.init_from_data(x)
    assert "lola_vrmse_mean" not in evaluate(adapter, loader, [], None, spec=SRBA_OOOO)[0]  # 9 frames end before 12
    spec = dataclasses.replace(SRBA_OOOO, lola_from=4)
    metrics = evaluate(adapter, loader, [], None, spec=spec)[0]
    with torch.no_grad():
        x_hat = round_trip(adapter, x, [])[0]
    late = vrmse(x_hat[4:], x[4:], x[4:].var((0, 2, 3), unbiased=False))
    assert metrics["lola_from"] == 4 and metrics["lola_vrmse_mean"] == pytest.approx(late.mean().item())
    assert metrics["lola_vrmse_mean"] != pytest.approx(metrics["vrmse_mean"])


def test_eulermq_scores_unchanged(make_h5, tmp_path):
    """No trajectory variance on eulermq: the numbers of HEAD 6707466's definitions, bit for bit."""
    stats = load_field_stats("results/field_adapter/00_stats/eulermq_256_train_stats.json")
    adapter = GroupedAdapter([list(g) for g in EULERMQ.groups], stats, EULERMQ)
    ids = [f"{i:04d}_gamma{g}" for i, g in enumerate((1.13, 1.4, 1.76, 1.4))]
    sims = FrameDataset(make_h5(tmp_path / "e.h5", EULERMQ, ids, size=16), ids, None, 0, spec=EULERMQ)
    metrics, *_ = evaluate(adapter, DataLoader(sims, 1), [], None, spec=EULERMQ)
    x = adapter.select(sims[0][0])
    x_hat = x + 0.1 * torch.randn(x.shape, generator=torch.Generator().manual_seed(0))
    one = Aggregate(adapter.fields, "cpu")
    one.add(x_hat, x)
    m, err = one.metrics(), (x_hat - x).square()
    head = (err.mean((0, 2, 3)) / (x.var((0, 2, 3), unbiased=False) + 1e-8)).sqrt()
    assert [m[f"vrmse_{f}"] for f in adapter.fields] == head.tolist()
    head_curve = (err.mean((2, 3)) / (x.var((2, 3), unbiased=False) + 1e-8)).sqrt().mean(1)
    assert m["vrmse_per_frame"] == head_curve.tolist()
    assert {f"vrmse_mean_gamma{g}" for g in (1.13, 1.4, 1.76)} <= set(metrics) and "h1_mean" in metrics


def test_val_split_is_the_ltx_baselines_rule():
    ids = [f"{i:04d}_gamma1.3" for i in range(20)]
    train, val = val_split(ids, n_val=5, seed=42)
    perm = torch.randperm(20, generator=torch.Generator().manual_seed(42)).tolist()
    assert val == [ids[i] for i in perm[15:]] and len(train) == 15 and not set(train) & set(val)


def test_old_run_configs_load_unchanged():
    vae = VaeStageConfig(**load_config(Path("results/wan/eulermq/vae/res256/pairs/adapter/config.yaml"), []))
    assert vae.data.dataset == "eulermq" and vae.results_dir == "results/wan/eulermq/vae"
    assert vae.adapter.groups == [["density", "pressure"], ["momentum_x", "momentum_y"]]
    dit = DitStageConfig(**load_config(Path("results/wan/eulermq/dit/res256/pairs/unrolled/unrolled2/config.yaml"), []))
    assert dit.results_dir == "results/wan/eulermq/dit"
    corrector = CorrectorStageConfig(**load_config(Path("results/wan/eulermq/dit/corrector/ar/config.yaml"), []))
    assert corrector.results_dir == "results/wan/eulermq/dit/corrector"


def test_stage_defaults_follow_the_dataset():
    srba = VaeStageConfig(**load_config(Path("configs/srba_oooo/vae.yaml"), NAMED))
    assert (
        srba.adapter.groups == [list(g) for g in SRBA_OOOO.groups] and srba.results_dir == "results/wan/srba_oooo/vae"
    )
    assert VaeStageConfig(**load_config(Path("configs/vae.yaml"), NAMED)).results_dir == "results/wan/eulermq/vae"
    for schema, path, stage in ((DitStageConfig, "dit", "dit"), (CorrectorStageConfig, "corrector", "dit/corrector")):
        for dataset in ("eulermq", "srba_oooo"):
            cfg = schema(**load_config(Path(f"configs/{path}.yaml"), [*NAMED, f"data.dataset={dataset}"]))
            assert cfg.results_dir == f"results/wan/{dataset}/{stage}"


def test_crops_default_off_and_validated(tmp_path):
    def config(*sets):
        return VaeStageConfig(**load_config(Path("configs/srba_oooo/vae.yaml"), [*NAMED, *sets]))

    assert config().train.crops is None
    cropped = config("train.crops={128: 0.9, 256: 0.1}")
    assert cropped.train.crops == {128: 0.9, 256: 0.1}
    write_config(cropped.model_dump(), tmp_path / "config.yaml")  # the run's config.yaml re-runs it
    assert VaeStageConfig(**load_config(tmp_path / "config.yaml", [])).train.crops == {128: 0.9, 256: 0.1}
    for bad in ("{12: 1.0}", "{128: 0}", "{0: 1.0}"):
        with pytest.raises(ValueError, match="train.crops"):
            config(f"train.crops={bad}")
    with pytest.raises(ValueError, match="data.latents"):
        config("train.crops={128: 1}", "data.latents=x")
    with pytest.raises(ValueError, match="crops"):  # the DiT stage has no crops
        DitStageConfig(**load_config(Path("configs/dit.yaml"), [*NAMED, "data.crops={128: 1}"]))


def test_adapter_fields_must_be_in_the_dataset():
    srba = {"name": "x", "description": "x", "data": {"dataset": "srba_oooo"}}
    for adapter in ({"groups": [["density", "pressure"]]}, {"log_fields": ["log_density"]}):
        with pytest.raises(ValueError, match="srba_oooo"):
            VaeStageConfig(**srba, adapter=adapter)


def _srba_adapter(log_fields=None, clip_quantile=0.98):
    groups = [list(g) for g in SRBA_OOOO.groups]
    return GroupedAdapter(groups, SRBA_STATS, SRBA_OOOO, log_fields, clip_quantile)


def test_srba_adapter_round_trip_and_loss_space():
    x = torch.randn(2, 4, 8, 8) / 2
    x[:, 0] = x[:, 0].exp()  # pressure > 0 for its log arm, inside the stats' range
    for log_fields, logged in (([], [False, False]), (["pressure"], [False, True])):  # group A: (ln ρ, p)
        a = _srba_adapter(log_fields)
        xs = a.select(x)
        a.init_from_data(xs)
        assert a.fields == ["pressure", "velocityX", "velocityY", "log_density"]
        assert torch.allclose(a.inverse(a(xs)), xs, atol=1e-4)
        assert not a.base_norm.log_mask.any()
        assert [bool(v) for v in a.adapters[0].prenorm.log_mask] == logged
    assert _srba_adapter(clip_quantile=0.999).adapters[1].clip.q == 0.999


SKEWED = SRBA_STATS | {  # srba_oooo-like: u large and one-signed, v small and centred
    "velocityX": {"mean": 147.0, "std": 184.0, "min": -143.0, "max": 1029.0},
    "velocityY": {"mean": 0.0, "std": 23.5, "min": -625.0, "max": 577.0},
}


def _skewed(shared: bool) -> GroupedAdapter:
    spec = SRBA_OOOO if shared else dataclasses.replace(SRBA_OOOO, shared_vector_scale=False)
    return GroupedAdapter([list(g) for g in spec.groups], SKEWED, spec)


def test_shared_vector_scale_makes_the_normalisation_d4_equivariant():
    std = ((147.0**2 + 184.0**2 + 23.5**2) / 2) ** 0.5
    assert shared_vector_stats(SKEWED, SRBA_OOOO.vector)["velocityY"] == {
        "mean": 0.0, "std": std, "min": -1029.0, "max": 1029.0
    }  # fmt: skip
    on, off = _skewed(True), _skewed(False)
    uv = [on.fields.index(n) for n in SRBA_OOOO.vector]
    assert on.fields == list(SRBA_OOOO.fields)  # so symmetry acts on the grouped fields as on the dataset's
    for pre, idx in ((on.base_norm, uv), (on.adapters[1].prenorm, [0, 1])):
        for buf, want in (("mean", 0.0), ("std", std), ("lo", -1029.0), ("hi", 1029.0)):
            assert torch.allclose(getattr(pre, buf)[idx], torch.tensor(want))
    x = torch.randn(2, 4, 8, 8) * 50
    x[:, 0], x[:, 3] = torch.rand(2, 8, 8) * 8 + 0.5, torch.randn(2, 8, 8)  # inside the scalars' bounds (+-9)
    x[:, 1] += 147.0
    for k in range(SYMMETRIES):
        rotated = on.normalized(symmetry(x.clone(), k, SRBA_OOOO))
        assert torch.allclose(rotated, symmetry(on.normalized(x), k, SRBA_OOOO), atol=1e-6)
    # per-component statistics: a transposed sim puts u into the channel normalised for v
    assert not torch.allclose(
        off.normalized(symmetry(x.clone(), 1, SRBA_OOOO)), symmetry(off.normalized(x), 1, SRBA_OOOO)
    )
    xs = on.select(x)
    on.init_from_data(xs)
    assert torch.allclose(on.inverse(on(xs)), xs, atol=1e-3, rtol=1e-4)


def test_inverse_gradient_finite_for_large_linear_fields():
    pre = PreNorm([0.0, 0.0], [1.0, 1.0], [False, True])
    z = torch.tensor([[1e5, 1.0]], requires_grad=True)  # pressure in Pa: exp overflows
    pre.inverse(z).sum().backward()
    assert z.grad.isfinite().all()


def _run(folder: Path, data: dict, stats: dict, adapter: GroupedAdapter, adapter_cfg: dict) -> Path:
    folder.mkdir(parents=True)
    (folder / "stats.json").write_text(json.dumps({"data_normalization_stats": stats}))
    cfg = {"data": data | {"stats_json": str(folder / "stats.json")}, "adapter": adapter_cfg}
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg))
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(0.1)
    torch.save(adapter.state_dict(), folder / "adapter.pt")
    return folder


def test_load_adapter_reads_the_dataset(tmp_path):
    srba = _srba_adapter(["pressure"])
    groups = [list(g) for g in SRBA_OOOO.groups]
    run = _run(
        tmp_path / "srba", {"dataset": "srba_oooo"}, SRBA_STATS, srba, {"groups": groups, "log_fields": ["pressure"]}
    )
    loaded = load_adapter(run, "cpu")
    assert run_dataset(run) == "srba_oooo" and loaded.fields == srba.fields
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in srba.state_dict().items())
    for a, b in zip(srba.adapters, loaded.adapters, strict=True):  # non-persistent: rebuilt from log_fields
        assert torch.equal(a.prenorm.lo, b.prenorm.lo) and torch.equal(a.prenorm.hi, b.prenorm.hi)
    eulermq = GroupedAdapter([["density", "pressure"]], STATS, EULERMQ)
    run = _run(tmp_path / "old", {}, STATS, eulermq, {"groups": [["density", "pressure"]]})
    loaded = load_adapter(run, "cpu")
    assert run_dataset(run) == "eulermq" and loaded.adapters[0].prenorm.log_mask.all()
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in eulermq.state_dict().items())


def test_load_adapter_restores_the_shared_vector_scale(tmp_path):
    groups = [list(g) for g in SRBA_OOOO.groups]
    run = _run(
        tmp_path / "run",
        {"dataset": "srba_oooo"},
        SKEWED,
        _skewed(True),
        {"groups": groups},
    )
    loaded, fresh = load_adapter(run, "cpu"), _skewed(True)
    for a, b in zip(fresh.adapters, loaded.adapters, strict=True):
        assert torch.equal(a.prenorm.lo, b.prenorm.lo) and torch.equal(a.prenorm.hi, b.prenorm.hi)
    assert torch.equal(fresh.base_norm.std, loaded.base_norm.std)
    assert not torch.equal(_skewed(False).adapters[1].prenorm.hi, loaded.adapters[1].prenorm.hi)


def test_shared_vector_scale_refuses_log_components():
    with pytest.raises(ValueError, match="log fields"):
        GroupedAdapter([["velocityY", "velocityX"]], SKEWED, SRBA_OOOO, ["velocityX"])


def test_load_weights_without_adapter_takes_only_the_vae(tmp_path):
    vae = SimpleNamespace(vae=torch.nn.Linear(2, 2))
    state = {k: torch.full_like(v, 7.0) for k, v in vae.vae.state_dict().items()}
    torch.save(state, tmp_path / "vae.pt")  # no adapter.pt in the folder
    load_weights(tmp_path, None, [vae], torch.device("cpu"))
    assert (vae.vae.weight == 7).all()


def test_weights_round_trip_and_safetensors_win_over_pt(tmp_path):
    torch.save({"w": torch.zeros(1)}, tmp_path / "vae.pt")  # a run from before safetensors
    assert load_state(tmp_path / "vae", "cpu")["w"].shape == (1,)
    state = {"w": torch.randn(3, 4).t(), "b": torch.randn(2, dtype=torch.bfloat16), "mask": torch.tensor([True, False])}
    save_state(tmp_path, "vae.safetensors", state, str(tmp_path / "scratch"))
    assert (tmp_path / "vae.safetensors").is_symlink()
    loaded = load_state(tmp_path / "vae.pt", "cpu")  # whatever suffix is asked for
    assert loaded.keys() == state.keys()  # safetensors stores them sorted, not in insertion order
    assert all(loaded[k].dtype == v.dtype and torch.equal(loaded[k], v) for k, v in state.items())


WIDE = {k: {"mean": 10.0, "std": 10.0, "min": -40.0, "max": 40.0} for k in (*SRBA_OOOO.fields, "log_pressure")}
CHANGES = {k: {"mean": 0.3, "std": 0.5, "min": -2.0, "max": 2.0} for k in SRBA_OOOO.fields}
SRBA_GROUPS = [list(g) for g in SRBA_OOOO.groups]


def test_change_round_trip_is_exact_within_each_clip():
    # three clips of five frames, 10 apart: a change taken across a clip boundary would hit the change range's clamp
    x = torch.cat([10 * k + torch.randn(1, 4, 8, 8) + torch.randn(5, 4, 8, 8).cumsum(0) / 4 for k in range(3)])
    a = GroupedAdapter(SRBA_GROUPS, WIDE, SRBA_OOOO, [], 0.999, change_stats=CHANGES)
    x_hat, rgbs = round_trip(a, x, [], clip=5)
    assert torch.allclose(x_hat, x, atol=1e-4)
    assert torch.equal(rgbs[0][::5], a.adapters[0](x[::5][:, [3, 0]])) and rgbs[0].shape == (15, 3, 8, 8)
    still = x[:5].clone()
    still[:, :, :2] = still[:1, :, :2]  # two rows that do not change: exactly 0 in the change images, mean or not
    assert all((r[1:, :, :2] == 0).all() for r in round_trip(a, still, [], clip=5)[1])


def test_without_change_stats_the_round_trip_is_the_adapter():
    x = torch.randn(10, 4, 8, 8)
    a = GroupedAdapter(SRBA_GROUPS, WIDE, SRBA_OOOO)
    assert a.changes is None
    x_hat, rgbs = round_trip(a, x, [], clip=5)
    assert torch.equal(x_hat, a.inverse(a(x))) and all(torch.equal(r, s) for r, s in zip(rgbs, a(x), strict=True))


def test_change_adapter_is_saved_under_changes_and_kept_on_a_state_load():
    a = GroupedAdapter(SRBA_GROUPS, WIDE, SRBA_OOOO, ["pressure"], change_stats=CHANGES)
    assert any(k.startswith("changes.adapters.0.") for k in a.state_dict())
    assert not a.changes.adapters[0].prenorm.log_mask.any() and a.adapters[0].prenorm.log_mask.any()
    state = GroupedAdapter(SRBA_GROUPS, WIDE, SRBA_OOOO, ["pressure"])
    with torch.no_grad():
        state.adapters[0].mix.weight.add_(1)
    a.load_state_dict(state.state_dict())
    assert torch.equal(a.adapters[0].mix.weight, state.adapters[0].mix.weight)
    assert torch.equal(a.changes.adapters[0].mix.weight, torch.eye(3, 2))
    partial = {k: v for k, v in a.state_dict().items() if k != "changes.adapters.0.mix.weight"}
    with pytest.raises(RuntimeError, match="changes.adapters.0.mix.weight"):  # a change run's adapter.pt is complete
        a.load_state_dict(partial)


def _change_json(path: Path, stride: int) -> str:
    path.write_text(json.dumps({"stride": stride, "data_normalization_stats": CHANGES}))
    return str(path)


def test_change_stats_need_clips_at_their_stride(tmp_path):
    def config(*sets):
        return VaeStageConfig(**load_config(Path("configs/srba_oooo/vae.yaml"), [*NAMED, *sets]))

    stats = f"adapter.change_stats={_change_json(tmp_path / 'c.json', 2)}"
    assert config(stats, "data.frame_stride=2").adapter.change_stats
    for bad, match in (
        (["data.frame_stride=1"], "stride 2"),
        (["data.frame_stride=2", "data.clip=false"], "clips"),
        (["data.frame_stride=2", "data.eval_single_frames=true"], "clips"),
    ):
        with pytest.raises(ValueError, match=match):
            config(stats, *bad)


def test_build_starts_the_change_adapter_of_a_loaded_state_run_from_data(srba_files, tmp_path):
    train_vae = load_script("train_vae")
    run = _run(tmp_path / "state", {"dataset": "srba_oooo"}, SRBA_STATS, _srba_adapter(), {"groups": SRBA_GROUPS})
    data = {"dataset": "srba_oooo", "h5_path": str(srba_files[0]), "stats_json": str(run / "stats.json")}
    cfg = VaeStageConfig(
        name="t",
        description="t",
        vae="none",
        load=str(run),
        data=data | {"clip": True, "frame_stride": 2},
        adapter={"change_stats": _change_json(tmp_path / "c.json", 2)},
    )
    adapter, _ = train_vae.build(cfg, ["000_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN"], "cpu")
    saved = torch.load(run / "adapter.pt")
    assert all(torch.equal(v, adapter.state_dict()[k]) for k, v in saved.items())
    assert all((c.clip.log_scale != 0).all() for c in adapter.changes.adapters)
    change_run = {"data": {"dataset": "srba_oooo"}, "adapter": {"groups": SRBA_GROUPS, "change_stats": "other.json"}}
    with pytest.raises(typer.BadParameter, match="change_stats"):
        train_vae.check_load(change_run, cfg)


def test_index_and_log_show_the_dataset_symbols(tmp_path, capsys):
    run = tmp_path / "results/wan/srba_oooo/vae/r"
    run.mkdir(parents=True)
    final = {f"vrmse_{f}": 0.1 * (i + 1) for i, f in enumerate(SRBA_OOOO.fields)} | {"vrmse_mean": 0.25}
    (run / "metrics.json").write_text(json.dumps({"final": final}))
    (run / "config.yaml").write_text(yaml.safe_dump({"description": "d", "train": {"steps": 0}}))
    head, _, row = write_index(run.parent).read_text().splitlines()[-3:]
    assert "| p | u | v | ln ρ |" in head and "| 0.100 | 0.200 | 0.300 | 0.400 |" in row
    log_metrics("val", final)
    assert "per field  p 0.100  u 0.200  v 0.300  ln ρ 0.400" in capsys.readouterr().out


def test_zeroed_decoder_blocks_start_as_the_plain_decoder_and_reload(tmp_path):
    from wanflow.vae.model import WanVAE
    from wanflow.vae.weights import run_vaes, save_weights

    plain = _tiny_vae(tmp_path)
    z = torch.randn(1, 16, 3, 4, 4)  # three latent frames: the chunked decode through the causal frame cache
    with torch.no_grad():
        ref = plain.decode(z)
    adapter = GroupedAdapter([["density", "momentum_x", "momentum_y"]], STATS, EULERMQ)
    for field in ("decoder_attention", "decoder_resblocks"):
        vae = WanVAE("cpu", repo=str(tmp_path), train="decoder", checkpointing=True, **{field: [0, 1, 2, 3]})
        out = vae.decode(z)  # with gradients: through the checkpointed blocks
        assert torch.equal(out, ref)
        out.square().mean().backward()
        new = {n: p for n, p in vae.vae.named_parameters() if ".attention." in n or ".resblock." in n}
        assert new and all(any(p is q for q in vae.io_params) for p in new.values())  # trained, at io_lr if set
        zeroed = [p for n, p in new.items() if n.endswith(("attention.proj.weight", "resblock.conv2.weight"))]
        assert len(zeroed) == 4 and all(p.grad.abs().sum() > 0 for p in zeroed)
        with torch.no_grad():
            for p in new.values():
                p.add_(torch.randn_like(p) * 0.1)
            out = vae.decode(z)
        assert not torch.equal(out, ref)
        run = tmp_path / field
        run.mkdir()
        config = {field: [0, 1, 2, 3], "adapter": {"groups": [[]]}, "train": {}}
        (run / "config.yaml").write_text(yaml.safe_dump(config))
        save_weights(run, adapter, [vae], None)
        with torch.no_grad():
            assert torch.equal(run_vaes(run, "cpu", 3, repo=str(tmp_path))[0].decode(z), out)
        with pytest.raises(RuntimeError, match="lacks"):
            load_weights(run, None, [plain], torch.device("cpu"))


def test_decoder_blocks_need_a_trained_decoder():
    data = {"h5_path": "x", "stats_json": "x"}
    for field in ("decoder_attention", "decoder_resblocks"):
        with pytest.raises(ValueError, match="vae_parts decoder or all"):
            VaeStageConfig(name="x", description="x", data=data, train={"vae_parts": "io"}, **{field: [2]})
        VaeStageConfig(name="x", description="x", data=data, train={"steps": 0}, **{field: [2]})  # evaluation only
        with pytest.raises(ValueError, match="twice"):
            VaeStageConfig(name="x", description="x", data=data, train={"vae_parts": "decoder"}, **{field: [2, 2]})
        with pytest.raises(ValueError, match="vae wan"):
            VaeStageConfig(name="x", description="x", data=data, vae="none", train={"steps": 0}, **{field: [2]})


def test_stacked_vae_keeps_the_kept_frames_and_holds_the_ones_between(tmp_path):
    from wanflow.vae.model import WanVAE

    plain = _tiny_vae(tmp_path)
    stacked = WanVAE("cpu", repo=str(tmp_path), stack=4)
    rgb = torch.rand(1, 3, 17, 16, 16) * 2 - 1  # dense: frames 0..16, kept 0, 4, ..., 16
    with torch.no_grad():
        z, zs = plain.encode(rgb[:, :, ::4]), stacked.encode(rgb)
        out, outs = plain.decode(z), stacked.decode(zs)
    torch.testing.assert_close(zs, z, rtol=0, atol=1e-5)
    assert outs.shape == rgb.shape
    torch.testing.assert_close(outs[:, :, ::4], out, rtol=0, atol=1e-5)
    groups = outs[:, :, 1:].unflatten(2, (-1, 4))
    assert torch.equal(groups, groups[:, :, :, 3:].expand_as(groups))  # each frame between starts as its kept frame


def test_unstacked_state_loads_into_a_stacked_vae(tmp_path):
    from wanflow.vae.model import WanVAE
    from wanflow.vae.weights import run_vaes, vae_shape

    _tiny_vae(tmp_path)
    plain = WanVAE("cpu", repo=str(tmp_path), channels=4)
    with torch.no_grad():
        for p in plain.vae.parameters():
            p.add_(torch.randn_like(p) * 0.01)  # a trained state
    torch.save(plain.vae.state_dict(), tmp_path / "vae.pt")
    assert vae_shape({"data": {"stack_frames": True, "frame_stride": 4}}) == {"stack": 4}
    stacked = WanVAE("cpu", repo=str(tmp_path), channels=4, stack=4)
    load_weights(tmp_path, None, [stacked], torch.device("cpu"))
    rgb = torch.rand(1, 4, 9, 16, 16) * 2 - 1
    with torch.no_grad():
        out, outs = plain.decode(plain.encode(rgb[:, :, ::4])), stacked.decode(stacked.encode(rgb))
    torch.testing.assert_close(outs[:, :, ::4], out, rtol=0, atol=1e-5)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"data": {"stack_frames": True}}))
    with pytest.raises(ValueError, match="no DiT stage"):
        run_vaes(tmp_path, "cpu", 4, repo=str(tmp_path))


def test_without_the_between_term_the_extra_rows_get_no_gradient(tmp_path):
    from wanflow.vae.model import WanVAE

    _tiny_vae(tmp_path)
    vae = WanVAE("cpu", repo=str(tmp_path), train="io", stack=2)
    a = GroupedAdapter([["density", "momentum_x", "momentum_y"]], STATS, EULERMQ)
    x = a.select(torch.rand(18, 4, 16, 16) + 0.1)  # two dense clips of 9 frames, 5 kept
    a.init_from_data(x)
    for between in (0.0, 0.25):
        vae.vae.zero_grad()
        terms = loss_terms(a, x, [vae], 9, LossConfig(between=between))
        terms["loss"].backward()
        grad = vae.vae.decoder.conv_out.weight.grad
        assert (grad[:3].abs().sum() > 0) == (between > 0) and grad[3:].abs().sum() > 0
    assert terms["loss"] == terms["rmse"] + terms["h1"] + 0.25 * terms["between"]


def test_stacked_evaluation_scores_the_kept_frames_as_the_plain_one(make_h5, tmp_path):
    from wanflow.vae.model import WanVAE

    plain = _tiny_vae(tmp_path)
    stacked = WanVAE("cpu", repo=str(tmp_path), stack=2)
    a = GroupedAdapter([["density", "momentum_x", "momentum_y"]], STATS, EULERMQ)
    ids = ["0000_gamma1.4"]
    h5 = make_h5(tmp_path / "e.h5", EULERMQ, ids, size=16)
    sims = [FrameDataset(h5, ids, None, 0, stride=2, spec=EULERMQ, dense=d) for d in (False, True)]
    a.init_from_data(a.select(sims[0][0][0]))
    (m, *_), (ms, *_) = (
        evaluate(a, DataLoader(s), [v], None, 2, spec=EULERMQ) for s, v in zip(sims, (plain, stacked), strict=True)
    )
    assert ms["vrmse_mean"] == pytest.approx(m["vrmse_mean"], abs=1e-5) and "between_vrmse_mean" in ms


def test_stack_frames_refuses_what_it_cannot_combine(tmp_path):
    def config(*sets):
        return VaeStageConfig(**load_config(Path("configs/srba_oooo/vae.yaml"), [*NAMED, *sets]))

    stack = ["data.stack_frames=true", "data.frame_stride=4", "data.clip=true", "data.frames_per_sim=5"]
    assert config(*stack).data.clip_len == 17 and config(*stack[1:]).data.clip_len == 5
    for bad in (
        ["data.clip=false"],
        ["data.eval_single_frames=true"],
        ["data.latents=x"],
        [f"adapter.change_stats={_change_json(tmp_path / 'c.json', 4)}"],
        ["vae=none"],
    ):
        with pytest.raises(ValueError, match="data.stack_frames"):
            config(*stack, *bad)
