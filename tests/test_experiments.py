"""Tests for the additional experiments: map ablation, OS-Linear, liftings, and the
experiment plan / runner plumbing (no GPU, no W&B)."""

import argparse
import subprocess
import sys

import pytest
import torch
from torch_geometric.data import Data

import main
from dataset_loaders.liftings import (
    apply_lifting,
    directed_edges,
    lift_2hop,
    lift_2uniform,
)
from models.omnisheaf import (
    OmniCopreSheafLayer,
    OmniPhaseSheafLayer,
    OmniSheaf,
    OmniSheafLayer,
    _encode_charge,
)


def _count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------- map ablation


@pytest.mark.parametrize("sheaf_type", ["DiagSheafs", "OrthoSheafs", "GeneralSheafs"])
def test_identity_maps_are_identity(args_factory, tiny_data, sheaf_type):
    args = args_factory(3, hidden=4)
    args.omni_maps = "identity"
    layer = OmniSheafLayer(args, sheaf_type, attention=False)
    assert layer.builder is None
    x = torch.randn(6, 3, 4)
    f = layer._maps_for(x, x[tiny_data.edge_index[0]], tiny_data.edge_index, 6, 3)
    assert torch.equal(f, torch.eye(3).expand(8, 3, 3))


def test_random_maps_orthogonal_fixed_and_redrawn(args_factory, tiny_data):
    args = args_factory(4, hidden=4)
    args.omni_maps = "random"
    layer = OmniSheafLayer(args, "DiagSheafs", attention=False)
    x = torch.randn(6, 4, 4)
    xg = x[tiny_data.edge_index[0]]
    f1 = layer._maps_for(x, xg, tiny_data.edge_index, 6, 3)
    f2 = layer._maps_for(x, xg, tiny_data.edge_index, 6, 3)
    assert torch.equal(f1, f2), "random maps must stay fixed within a run"
    eye = torch.eye(4).expand_as(f1)
    assert torch.allclose(f1.transpose(1, 2) @ f1, eye, atol=1e-5)
    assert not torch.allclose(f1[0], f1[1]), "one independent map per incidence"
    layer.reset_parameters()
    f3 = layer._maps_for(x, xg, tiny_data.edge_index, 6, 3)
    assert not torch.allclose(f1, f3), "each run (reset) draws new maps"


def test_copresheaf_random_slots_are_independent(args_factory, tiny_data):
    args = args_factory(3, hidden=4)
    args.omni_maps = "random"
    layer = OmniCopreSheafLayer(args, "OrthoSheafs", attention=True)
    assert all(getattr(layer, f"rho_{s}") is None for s in ("t", "h", "bt", "bh"))
    x = torch.randn(6, 3, 4)
    maps = [layer._predict(s, x, None, tiny_data.edge_index, 6, 3)
            for s in ("t", "h", "bt", "bh")]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.allclose(maps[i], maps[j])


@pytest.mark.parametrize("variant,attention", [
    ("undirected", False), ("undirected", True), ("phase", False), ("phase", True),
    ("copresheaf", False), ("copresheaf", True)])
@pytest.mark.parametrize("maps", ["identity", "random"])
def test_ablated_models_train(args_factory, tiny_data, variant, attention, maps):
    args = args_factory(2, hidden=4)
    args.omni_maps = maps
    model = OmniSheaf(8, 3, args, attention=attention, sheaf_type="OrthoSheafs",
                        variant=variant)
    learned = OmniSheaf(8, 3, args_factory(2, hidden=4), attention=attention,
                          sheaf_type="OrthoSheafs", variant=variant)
    assert _count(model) < _count(learned)
    model.reset_parameters()
    out = model(tiny_data)
    assert out.shape == (6, 3) and torch.isfinite(out).all()
    out.sum().backward()


def test_learned_is_default_and_unchanged(args_factory):
    args = args_factory(2, hidden=4)
    assert not hasattr(args, "omni_maps")
    layer = OmniSheafLayer(args, "DiagSheafs", attention=False)
    assert layer.maps == "learned" and layer.builder is not None


def test_bad_map_mode_rejected(args_factory):
    args = args_factory(2, hidden=4)
    args.omni_maps = "bogus"
    with pytest.raises(ValueError, match="omni_maps"):
        OmniSheafLayer(args, "DiagSheafs", attention=False)


@pytest.mark.parametrize("method,heads", [
    ("OmniDeepSheafOrtho", 1), ("OmniCopreSheafTransformerOrtho", 4),
    ("OmniSheafTransformer", 8), ("OmniPhaseSheafTransformerOrtho", 4)])
def test_param_match_hits_target(args_factory, method, heads):
    args = main.build_parser().parse_args([])
    args.method, args.d, args.MLP_hidden, args.AllSet_num_heads = method, 3, 32, heads
    args.omni_maps = "random"
    width, target, matched = main.match_width_to_learned(args, 10, 4)
    attention = main._OMNI_METHODS[method][0]
    if attention:
        assert (args.d * width) % heads == 0
    # Within one valid width step of the learned model's parameter count.
    step = heads // __import__("math").gcd(args.d, heads) if attention else 1
    lo = main._omni_param_count(args, 10, 4, max(1, width - step))
    hi = main._omni_param_count(args, 10, 4, width + step)
    assert abs(matched - target) <= max(abs(lo - target), abs(hi - target))


# ------------------------------------------------------------ OS-Linear (exact)


def _sym_reference(a_mat, x, edge_index, n, e, add_identity):
    """Dense ``D^-1/2 B^+ D_E^-1 B D^-1/2 x`` with ``D = sum F^+F (+ I)``."""
    d = a_mat.shape[-1]
    b = torch.zeros(e * d, n * d, dtype=a_mat.dtype)
    delta = torch.zeros(e, dtype=torch.float64)
    deg = torch.zeros(n * d, dtype=torch.float64)
    for k, (u, h) in enumerate(edge_index.t().tolist()):
        b[h * d:(h + 1) * d, u * d:(u + 1) * d] += a_mat[k]
        delta[h] += 1
        deg[u * d:(u + 1) * d] += (a_mat[k].abs() ** 2).sum(0)
    if add_identity:
        deg = deg + 1
    de_inv = torch.diag(torch.repeat_interleave(1 / delta.clamp_min(1), d)).to(a_mat.dtype)
    dv = torch.diag(deg.clamp_min(1e-8) ** -0.5).to(a_mat.dtype)
    op = dv @ b.conj().T @ de_inv @ b @ dv
    return (op @ x.reshape(n * d, -1)).reshape(n, d, -1)


def _fixed_phase_layer(args_factory, d, f, q, norm, add_identity):
    args = args_factory(d, hidden=f)
    args.omni_exact, args.q = "dshn", q
    args.omni_exact_norm, args.omni_exact_add_identity = norm, add_identity
    layer = OmniPhaseSheafLayer(args, "DiagSheafs", attention=False).double()
    layer.residual = False
    return layer


@pytest.mark.parametrize("add_identity", [False, True])
@pytest.mark.parametrize("q", [0.0, 0.2])
def test_exact_sym_operator(args_factory, tiny_data, add_identity, q):
    d, f, n, e = 3, 4, 6, 3
    layer = _fixed_phase_layer(args_factory, d, f, q, "sym", add_identity)
    blocks = torch.randn(8, d, dtype=torch.float64)

    class Fixed(torch.nn.Module):
        def forward(self, *a):
            return blocks

        def reset_parameters(self):
            pass

    layer.builder = Fixed()
    x = torch.randn(n, d, f, dtype=torch.complex128)
    charge = _encode_charge(tiny_data.edge_weight, q).to(torch.complex128)
    got = layer(x, tiny_data.edge_index, charge, n, e)
    w1, w2 = layer.W1.detach().to(x.dtype), layer.W2.detach().to(x.dtype)
    xm = torch.einsum("ndf,fg->ndg", torch.einsum("ij,njf->nif", w1, x), w2)
    a_mat = charge.view(-1, 1, 1) * torch.diag_embed(blocks).to(x.dtype)
    want = _sym_reference(a_mat, xm, tiny_data.edge_index, n, e, add_identity)
    assert torch.allclose(got, want, atol=1e-9)


def test_exact_bias_zero_and_learnable(args_factory):
    args = args_factory(2, hidden=4)
    args.omni_exact = "dshn"
    layer = OmniSheafLayer(args, "DiagSheafs", attention=False)
    assert torch.count_nonzero(layer.exact_bias) == 0
    assert layer.exact_bias.requires_grad


def test_exact_model_has_relu_between_layers(args_factory, tiny_data):
    args = args_factory(2, hidden=4)
    args.omni_exact, args.All_num_layers = "dshn", 3
    model = OmniSheaf(8, 3, args, attention=False, sheaf_type="DiagSheafs",
                        variant="phase")
    assert [model._between_layers(i) for i in range(3)] == [True, True, False]
    plain = OmniSheaf(8, 3, args_factory(2, hidden=4), attention=False,
                        sheaf_type="DiagSheafs")
    assert not plain._between_layers(0)


@pytest.mark.parametrize("method", list(main._LINEAR_METHODS))
def test_linear_methods_build_through_main(tiny_data, method):
    args = main.build_parser().parse_args([])
    args.method, args.d, args.MLP_hidden, args.cuda = method, 2, 4, 0
    model, _ = main.build_model(args, tiny_data, torch.device("cpu"))
    assert args.omni_exact == "dshn"
    model.reset_parameters()
    assert model(tiny_data).shape == (6, 3)


def test_linear_general_is_not_a_method():
    assert "OmniPhaseSheafLinearGeneral" not in main._LINEAR_METHODS


def test_describe_method_linear_families():
    assert main.describe_method("OmniPhaseSheafLinearOrtho") == (
        "OmniPhaseSheafLinear", "Ortho", "phase", "linear")
    assert main.describe_method("OmniSheafLinear")[0] == "OmniSheafLinear"
    assert main.describe_method("OmniPhaseSheafTransformerDiag")[0] == "OmniPhaseSheafTransformer"


# ---------------------------------------------------------------------- liftings


def _lifted(edges, n):
    """The default lifting of a digraph, built the way the loaders build it."""
    src, dst = zip(*edges, strict=True)
    tails = {}
    for u, v in edges:
        tails.setdefault(u, set()).add(v)
    rows, cols, w = [], [], []
    for e, (u, heads) in enumerate(sorted(tails.items())):
        rows += [u] + sorted(heads)
        cols += [e] * (1 + len(heads))
        w += [-1.0] + [1.0] * len(heads)
    data = Data(x=torch.randn(n, 2), edge_index=torch.tensor([rows, cols]),
                edge_weight=torch.tensor(w), y=torch.zeros(n, dtype=torch.long))
    data.num_nodes, data.num_hyperedges = n, len(tails)
    return data


EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]


def test_directed_edges_roundtrip():
    data = _lifted(EDGES, 6)
    src, dst = directed_edges(data.edge_index, data.edge_weight)
    assert sorted(zip(src.tolist(), dst.tolist(), strict=True)) == EDGES


def test_lift_2uniform():
    data = apply_lifting(_lifted(EDGES, 6), "2uniform")
    assert data.num_hyperedges == len(EDGES)
    sizes = torch.bincount(data.edge_index[1])
    assert (sizes == 2).all()
    tails = data.edge_index[:, data.edge_weight < 0]
    heads = data.edge_index[:, data.edge_weight > 0]
    got = set()
    for e in range(len(EDGES)):
        got.add((int(tails[0][tails[1] == e]), int(heads[0][heads[1] == e])))
    assert got == set(EDGES)


def test_lift_2hop():
    src, dst = map(torch.tensor, zip(*EDGES, strict=True))
    edge_index, weight = lift_2hop(src.numpy(), dst.numpy(), 6)
    by_tail = {}
    for (v, e), w in zip(edge_index.t().tolist(), weight.tolist(), strict=True):
        by_tail.setdefault(e, {"t": set(), "h": set()})["t" if w < 0 else "h"].add(v)
    hyper = {min(h["t"]): h["h"] for h in by_tail.values()}
    assert hyper == {0: {1, 2, 3}, 1: {3, 4}, 2: {3, 4}, 3: {4}}
    # Incidences are sorted by (node, hyperedge), like the loaders produce them.
    key = edge_index[0] * 100 + edge_index[1]
    assert torch.equal(key, key.sort().values)


def test_lift_default_is_noop_and_bad_name_rejected():
    data = _lifted(EDGES, 6)
    before = data.edge_index.clone()
    assert torch.equal(apply_lifting(data, "default").edge_index, before)
    with pytest.raises(ValueError):
        apply_lifting(data, "clique")


def test_lift_2uniform_matches_function():
    src, dst = map(lambda t: torch.tensor(t).numpy(), zip(*EDGES, strict=True))
    ei, w = lift_2uniform(src, dst, 6)
    assert ei.shape[1] == 2 * len(EDGES) and (w < 0).sum() == len(EDGES)


# --------------------------------------------------------------- the plan


@pytest.fixture(scope="module")
def jobs():
    from experiments import plan as E

    return E.build_jobs()


def test_plan_ids_unique_and_complete(jobs):
    ids = [j.id for j in jobs]
    assert len(ids) == len(set(ids))
    exps = {j.exp for j in jobs}
    assert exps == {"e1", "e2", "e3"}


def test_plan_only_uses_main_flags(jobs):
    from sweep_utils import argparse_flags

    flags = argparse_flags(main.__file__)
    for job in jobs:
        if job.kind == "sweep":
            keys = set(job.spec["sweep"]["parameters"])
        else:
            keys = set(job.spec["args"])
        assert keys <= flags, f"{job.id}: unknown flags {keys - flags}"


def test_plan_methods_buildable(jobs):
    known = set(main._OMNI_METHODS) | {"SheafGeDiDiag", "GeDi"}
    for job in jobs:
        if job.kind == "sweep":
            methods = job.spec["sweep"]["parameters"]["method"]["values"]
        else:
            methods = [job.spec["args"]["method"]]
        assert set(methods) <= known, (job.id, methods)


def test_plan_sweeps_are_valid_wandb_configs(jobs):
    for job in (j for j in jobs if j.kind == "sweep"):
        cfg = job.spec["sweep"]
        assert cfg["name"] == f"rb_{job.id}"
        assert cfg["metric"] == {"name": "avg_best_val_acc", "goal": "maximize"}
        p = cfg["parameters"]
        assert p["runs"] == {"value": job.spec["search_runs"]}
        assert "job:" + job.id in p["wandb_tags"]["value"]
        for spec in p.values():
            assert "value" in spec or "values" in spec or "min" in spec, (job.id, spec)
        if any("Ortho" in m for m in p["method"]["values"]):
            assert p["d"]["min"] >= 2, job.id


def test_plan_e1_budget_matches_ods(jobs):
    e1 = {j.id: j for j in jobs if j.exp == "e1"}
    assert len(e1) == 14
    assert e1["e1-roman-oslinear-diag"].spec["trials"] == 150
    assert e1["e1-EU-oslinear-ortho"].spec["trials"] == 150
    p = e1["e1-roman-oslinear-diag"].spec["sweep"]["parameters"]
    assert p["MLP_hidden"]["values"] == [32, 64, 128]  # heavy caps, like ODS on roman
    assert p["method"]["values"] == ["OmniPhaseSheafLinearDiag"]
    und = e1["e1-senate-committees-oslinear-ortho"].spec["sweep"]["parameters"]
    assert und["method"]["values"] == ["OmniSheafLinearOrtho"]


def test_plan_e2_uses_frozen_configs(jobs):
    from experiments import plan as E

    reported = E.reported_configs()
    job = next(j for j in jobs if j.id == "e2-roman-ocs-t-random")
    ref = reported["roman"]["OmniCopreSheafTransformer"]["config"]
    args = job.spec["args"]
    assert args["omni_maps"] == "random" and args["omni_param_match"] is True
    for key in ("method", "d", "MLP_hidden", "All_num_layers", "lr", "dropout"):
        assert args[key] == ref[key]
    learned = next(j for j in jobs if j.id == "e2-roman-ocs-t-learned")
    assert learned.spec["args"]["omni_param_match"] is False


def test_assign_is_a_deterministic_partition(jobs):
    from experiments import plan as E

    for n in (1, 3, 8):
        shards = E.assign(jobs, n)
        ids = [j.id for s in shards for j in s]
        phase_a = sorted(j.id for j in jobs if j.phase == "A")
        assert sorted(ids) == phase_a
        assert [[j.id for j in s] for s in E.assign(jobs, n)] == \
            [[j.id for j in s] for s in shards]


def test_smoke_mode_shrinks_everything():
    code = ("import os; os.environ['OMNISHEAF_SMOKE']='1';"
            "from experiments import plan as E; js=E.build_jobs();"
            "assert all(j.hours <= 0.01 for j in js);"
            "s=[j for j in js if j.kind=='sweep'];"
            "assert all(j.spec['trials']==2 and j.spec['confirm_runs']==2 for j in s);"
            "t=[j for j in js if j.kind=='train'];"
            "assert all(j.spec['args']['epochs']==2 for j in t);print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(pytest.importorskip("pathlib").Path(main.__file__).parent))
    assert out.stdout.strip() == "ok", out.stderr


# ------------------------------------------------------------------ runner bits


def test_parse_shard():
    from experiments.runner import parse_shard

    assert parse_shard("2/8") == (2, 8)
    for bad in ("8/8", "x", "1-2", ""):
        with pytest.raises(SystemExit):
            parse_shard(bad)


def test_run_logged_captures_and_times_out(tmp_path):
    from experiments.runner import run_logged

    rc, out = run_logged([sys.executable, "-c", "print('hello')"], tmp_path / "a.log")
    assert rc == 0 and "hello" in out
    rc, out = run_logged([sys.executable, "-c", "import time; time.sleep(30)"],
                         tmp_path / "a.log", timeout=1)
    assert rc is None
    rc, out = run_logged([sys.executable, "-c", "print('second')"], tmp_path / "a.log")
    assert "second" in out and "hello" not in out  # only this call's output


def test_oom_detection():
    from experiments.runner import is_oom

    assert is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert not is_oom("ValueError: bad shape")


def test_collect_helpers():
    from experiments.collect import fmt, mean_std

    assert mean_std([1.0, 3.0]) == (2.0, 1.0)
    assert fmt(None) == "--" and fmt(1.234, 0.5) == "1.23 ± 0.50"


def test_main_parser_has_experiment_flags():
    args = main.build_parser().parse_args(
        ["--omni_maps", "random", "--omni_param_match", "true", "--lifting", "2hop",
         "--omni_exact_norm", "sym", "--exp_name", "e2", "--wandb_tags", "a,b"])
    assert (args.omni_maps, args.omni_param_match, args.lifting) == ("random", True, "2hop")
    defaults = main.build_parser().parse_args([])
    assert (defaults.omni_maps, defaults.lifting, defaults.omni_exact_norm) == (
        "learned", "default", "left")
    assert isinstance(defaults, argparse.Namespace)


def test_wb_runs_tolerates_missing_project():
    from experiments.runner import WB

    class Api:
        def runs(self, *a, **k):
            raise ValueError("Could not find project OmniSheaf-experiments")

    wb = WB.__new__(WB)
    wb.api, wb.entity = Api(), "me"
    assert wb.runs("OmniSheaf-experiments") == []
    assert wb.done_index() == {}

    class Broken:
        def runs(self, *a, **k):
            raise ValueError("something else")

    wb.api = Broken()
    with pytest.raises(ValueError, match="something else"):
        wb.runs("x")


def test_wb_reads_bypass_wandb_api_cache():
    from experiments.runner import WB

    class Api:
        def __init__(self):
            self._sweeps, self._runs, self.calls = {}, {}, 0

        def sweep(self, path):
            if path not in self._sweeps:  # wandb.Api memoizes exactly like this
                self.calls += 1
                self._sweeps[path] = object()
            return self._sweeps[path]

    wb = WB.__new__(WB)
    wb.api, wb.entity = Api(), "me"
    first, second = wb.sweep("abc"), wb.sweep("abc")
    assert first is not second and wb.api.calls == 2
