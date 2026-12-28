"""Numerical checks for the exact-reduction instances behind ``--omni_exact``.

These back the reduction propositions of the paper. Rather than weight-matching
against the vendored baselines (whose parameterizations differ in ways the propositions
do not claim to reproduce), each test compares a layer against a dense reference
operator built here from the *published* equations:

* ``dshn``   -- ``Q = D_V^{-1} B^{(q)dagger} D_E^{-1} B^{(q)}`` of Mule et al. (their
  Eq. 2/3), assembled explicitly as an ``[Nd, Nd]`` matrix.
* ``dirgnn`` -- the self / out-neighbour / in-neighbour decomposition that a copresheaf
  layer collapses to on a 2-uniform directed hypergraph.
"""

import pytest
import torch
import torch.nn as nn

from models.omnisheaf import (
    OmniCopreSheafLayer,
    OmniPhaseSheafLayer,
    OmniSheaf,
    OmniSheafLayer,
    _encode_charge,
)


class _FixedBlocks(nn.Module):
    """Stand-in restriction-map predictor emitting a constant block tensor."""

    def __init__(self, blocks):
        super().__init__()
        self.register_buffer("blocks", blocks)

    def forward(self, x, e, edge_index):  # noqa: D102 - mirrors the builder signature
        return self.blocks

    def reset_parameters(self):
        pass


def _random_orthogonal(k, d):
    """``[k, d, d]`` of orthogonal matrices, via QR of random Gaussians.

    Built in float64: a float32 QR is only orthogonal to ~1e-7, which leaves ``F^T F``
    with off-diagonal residue and makes the exact-arithmetic comparison below fail for
    reasons that have nothing to do with the layer.
    """
    q, _ = torch.linalg.qr(torch.randn(k, d, d, dtype=torch.float64))
    return q


def _blocks_for(sheaf_type, k, d):
    """Fixed builder output in the layout ``_blocks_to_matrix`` expects."""
    if sheaf_type == "DiagSheafs":
        return torch.randn(k, d, dtype=torch.float64)
    return _random_orthogonal(k, d)


def _dense_maps(blocks, sheaf_type, d):
    """The same blocks as explicit ``[K, d, d]`` matrices."""
    if sheaf_type == "DiagSheafs":
        return torch.diag_embed(blocks)
    return blocks


def _dshn_reference(a_mat, x, edge_index, num_nodes, num_edges):
    """``D_V^{-1} B^dagger D_E^{-1} B`` applied to ``x``, built densely.

    Args:
        a_mat: Directed restriction maps ``[K, d, d]`` (charge already folded in).
        x: Stalks ``[N, d, f]``, already channel-mixed.
        edge_index: ``[2, K]`` incidence list.
        num_nodes: ``N``.
        num_edges: ``E``.

    Returns:
        ``[N, d, f]``.
    """
    d = a_mat.shape[-1]
    dtype = a_mat.dtype
    v_idx, e_idx = edge_index[0].tolist(), edge_index[1].tolist()

    b = torch.zeros(num_edges * d, num_nodes * d, dtype=dtype)
    delta = torch.zeros(num_edges, dtype=torch.float64)
    for k, (u, e) in enumerate(zip(v_idx, e_idx, strict=True)):
        b[e * d : (e + 1) * d, u * d : (u + 1) * d] += a_mat[k]
        delta[e] += 1.0

    de_inv = torch.zeros(num_edges * d, num_edges * d, dtype=dtype)
    for e in range(num_edges):
        scale = 1.0 / max(delta[e].item(), 1.0)
        de_inv[e * d : (e + 1) * d, e * d : (e + 1) * d] = scale * torch.eye(
            d, dtype=dtype
        )

    q = b.conj().T @ de_inv @ b  # [Nd, Nd]

    # D_V = blockdiag(sum_{e ni u} A^dagger A); inverted per node (dense inverse here,
    # deliberately: it checks the elementwise shortcut the implementation takes).
    dv_inv = torch.zeros(num_nodes * d, num_nodes * d, dtype=dtype)
    for u in range(num_nodes):
        block = torch.zeros(d, d, dtype=dtype)
        for k, node in enumerate(v_idx):
            if node == u:
                block += a_mat[k].conj().T @ a_mat[k]
        dv_inv[u * d : (u + 1) * d, u * d : (u + 1) * d] = torch.linalg.inv(block)

    out = dv_inv @ q @ x.reshape(num_nodes * d, -1)
    return out.reshape(num_nodes, d, -1)


@pytest.mark.parametrize("sheaf_type", ["DiagSheafs", "OrthoSheafs"])
@pytest.mark.parametrize("q", [0.0, 0.25])
def test_phase_exact_matches_dshn_operator(args_factory, tiny_data, sheaf_type, q):
    """OmniPhaseSheaf in ``dshn`` mode equals the directed sheaf hypergraph diffusion."""
    d, f = 3, 4
    args = args_factory(d, hidden=f)
    args.omni_exact = "dshn"
    args.q = q

    edge_index = tiny_data.edge_index
    num_nodes = int(edge_index[0].max()) + 1
    num_edges = int(edge_index[1].max()) + 1
    k = edge_index.shape[1]

    layer = OmniPhaseSheafLayer(args, sheaf_type, attention=False).double()
    blocks = _blocks_for(sheaf_type, k, d).double()
    layer.builder = _FixedBlocks(blocks)
    layer.residual = False

    x = torch.complex(torch.randn(num_nodes, d, f), torch.randn(num_nodes, d, f))
    x = x.to(torch.complex128)
    charge = _encode_charge(tiny_data.edge_weight, q).to(torch.complex128)

    got = layer(x, edge_index, charge, num_nodes, num_edges)

    # Reference: apply the DSHN channel mixes, then the dense operator.
    w1 = layer.W1.detach().to(x.dtype)
    w2 = layer.W2.detach().to(x.dtype)
    xm = torch.einsum("ij,njf->nif", w1, x)
    xm = torch.einsum("ndf,fg->ndg", xm, w2)
    a_mat = charge.view(-1, 1, 1) * _dense_maps(blocks, sheaf_type, d).to(x.dtype)
    want = _dshn_reference(a_mat, xm, edge_index, num_nodes, num_edges)

    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7)


def test_phase_exact_matches_vendored_dshn_laplacian(args_factory, tiny_data):
    """``dshn`` mode equals the Laplacian the vendored DSHN code actually assembles.

    The other DSHN tests here compare against a reference we wrote from the published
    equations, so a misreading of those equations would go undetected. This one closes
    that loop by pulling ``Q`` straight out of ``DirectedHyperDiffusionDiagSheafConv``
    and feeding it the same restriction blocks and charges.

    Two documented convention gaps show up here and are asserted rather than papered
    over:

    1. **Charge conjugation.** The vendored conv puts the *unconjugated* blocks in the
       left factor (``Q = D^-1 H B^-1 H^t`` with ``H[u, e] = s F`` and
       ``H^t[e, v] = conj(s F)``), so its ``(u, v)`` block is
       ``s_u conj(s_v) F_u F_v`` where DSHN's Eq. (2) ``B^dagger D_E^-1 B`` gives
       ``conj(s_u) s_v F_u F_v``. The vendored operator is therefore ours at
       ``q -> -q``. Both assertions below are made: equality under conjugation, and
       inequality without it.
    2. **Normalizer.** The comparison runs at ``norm_type='block_norm'`` with
       ``add_identity=False``, the setting that implements ``D_V = sum_e F^dagger F``
       of DSHN's Eq. (2). The shipped default is different -- ``main.py`` defaults
       ``--sheaf_normtype=sym_block_norm`` and ``--add_identity=true``, i.e.
       ``D_V^-1/2 B^dagger D_E^-1 B D_V^-1/2`` with ``D_u = sum_e F^dagger F + I``.
       The reduction reproduces the published operator, not the shipped default.
    """
    from models.sheaf_utils.directed_sheaf_layers import (
        DirectedHyperDiffusionDiagSheafConv,
    )

    d, f, q = 3, 4, 0.25
    args = args_factory(d, hidden=f)
    args.omni_exact = "dshn"
    args.q = q

    edge_index = tiny_data.edge_index
    num_nodes = int(edge_index[0].max()) + 1
    num_edges = int(edge_index[1].max()) + 1
    k = edge_index.shape[1]

    layer = OmniPhaseSheafLayer(args, "DiagSheafs", attention=False).double()
    blocks = torch.randn(k, d, dtype=torch.float64)
    layer.builder = _FixedBlocks(blocks)
    layer.residual = False

    x = torch.complex(torch.randn(num_nodes, d, f), torch.randn(num_nodes, d, f))
    x = x.to(torch.complex128)
    charge = _encode_charge(tiny_data.edge_weight, q).to(torch.complex128)
    got = layer(x, edge_index, charge, num_nodes, num_edges)
    got_conj = layer(x, edge_index, charge.conj(), num_nodes, num_edges)

    # The vendored builder emits a [2, K*d] index and a [K*d] value vector, both
    # incidence-major / stalk-minor, and the conv multiplies the values by
    # ``edge_weights.repeat_interleave(d)``. Reproduce that layout exactly.
    d_range = torch.arange(d).view(1, -1, 1).repeat(2, 1, 1)
    expanded = (d * edge_index.unsqueeze(1) + d_range).permute(0, 2, 1).reshape(2, -1)
    alpha = blocks.reshape(-1).to(torch.complex128)

    conv = DirectedHyperDiffusionDiagSheafConv(
        in_channels=f,
        out_channels=f,
        d=d,
        device=torch.device("cpu"),
        norm_type="block_norm",
        left_proj=False,
        edge_weights=charge,
        norm=False,
        residual=False,
        bias=False,
        elementwise_affine=False,
        build_laplacian=True,
        light=False,
        add_identity=False,
    ).double()
    lap, _ = conv(
        x=torch.zeros(num_nodes * d, f, dtype=torch.complex128),
        hyperedge_index=expanded,
        alpha=alpha,
        num_nodes=num_nodes,
        num_edges=num_edges,
        prebuilt_laplacian=None,
    )

    # Our layer applies (I (x) W1) X W2 before the operator; do the same by hand.
    xm = torch.einsum("ij,njf->nif", layer.W1.detach().to(x.dtype), x)
    xm = torch.einsum("ndf,fg->ndg", xm, layer.W2.detach().to(x.dtype))
    want = (lap.to_dense() @ xm.reshape(num_nodes * d, f)).reshape(num_nodes, d, f)

    assert torch.allclose(got_conj, want, atol=1e-9, rtol=1e-7)
    # And the gap is real, not a tolerance artifact: at q = 1/4 the charges are +/- i,
    # so conjugating them is not the identity.
    assert not torch.allclose(got, want, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("sheaf_type", ["DiagSheafs", "OrthoSheafs"])
def test_undirected_exact_matches_q0_operator(args_factory, tiny_data, sheaf_type):
    """The undirected layer in ``dshn`` mode is the real ``q = 0`` specialization."""
    d, f = 2, 5
    args = args_factory(d, hidden=f)
    args.omni_exact = "dshn"

    edge_index = tiny_data.edge_index
    num_nodes = int(edge_index[0].max()) + 1
    num_edges = int(edge_index[1].max()) + 1
    k = edge_index.shape[1]

    layer = OmniSheafLayer(args, sheaf_type, attention=False).double()
    blocks = _blocks_for(sheaf_type, k, d).double()
    layer.builder = _FixedBlocks(blocks)
    layer.residual = False

    x = torch.randn(num_nodes, d, f, dtype=torch.float64)
    got = layer(x, edge_index, num_nodes, num_edges)

    xm = torch.einsum("ij,njf->nif", layer.W1.detach(), x)
    xm = torch.einsum("ndf,fg->ndg", xm, layer.W2.detach())
    a_mat = _dense_maps(blocks, sheaf_type, d)
    want = _dshn_reference(a_mat, xm, edge_index, num_nodes, num_edges)

    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7)


# 2-uniform directed hypergraph used by both copresheaf tests: e_j = (tail u_j -> head
# v_j). Out-degrees are all 1; in-degrees are 1, 1, 2, 0 -- node 3 has no incoming edge,
# which exercises the empty-role branch of the role-split pooling.
_DIR_TAILS = [0, 1, 2, 3]
_DIR_HEADS = [1, 2, 0, 0]


def _dir_graph():
    """Return ``(edge_index, tail_mask, num_nodes, num_edges, slot)``.

    ``slot[(e, is_tail)]`` is the incidence column carrying that role of ``e``.
    """
    v_idx, e_idx, is_tail = [], [], []
    for e, (u, v) in enumerate(zip(_DIR_TAILS, _DIR_HEADS, strict=True)):
        v_idx += [u, v]
        e_idx += [e, e]
        is_tail += [True, False]
    edge_index = torch.tensor([v_idx, e_idx], dtype=torch.long)
    tail_mask = torch.tensor(is_tail)
    slot = {(int(e_idx[i]), bool(is_tail[i])): i for i in range(len(v_idx))}
    return edge_index, tail_mask, 4, len(_DIR_TAILS), slot


def _copr_layer(args_factory, d, f, blocks_for):
    """Build a double-precision exact OmniCopreSheaf layer with fixed restriction maps.

    Args:
        args_factory: The ``args_factory`` fixture.
        d: Stalk dimension.
        f: Channel width.
        blocks_for: ``name -> [K, d]`` diagonal block tensor.

    Returns:
        ``(layer, dense)`` where ``dense[name]`` is ``[K, d, d]``.
    """
    args = args_factory(d, hidden=f)
    args.omni_exact = "dirgnn"
    layer = OmniCopreSheafLayer(args, "DiagSheafs", attention=False).double()
    layer.residual = False
    dense = {}
    for name in ("rho_t", "rho_h", "rho_bt", "rho_bh"):
        blocks = blocks_for(name)
        dense[name] = torch.diag_embed(blocks)
        setattr(layer, name, _FixedBlocks(blocks))
    return layer, dense


def test_copr_exact_matches_dirgnn(args_factory):
    """OmniCopreSheaf in ``dirgnn`` mode collapses to constant W_self / W_out / W_in.

    This is the claim of Theorem 10, and it is checked *as a decomposition*: the
    reference below never replays the layer's own composition, it applies four fixed
    operators built once from the parameters. A degree-dependent self term -- which is
    what an unmasked stage-2 sum produces -- fails here, because node 0 has in-degree 2
    while every other node has in-degree 0 or 1.
    """
    d, f = 2, 4
    edge_index, tail_mask, num_nodes, num_edges, _ = _dir_graph()
    k = edge_index.shape[1]

    # The proposition's premise: the maps are constant across incidences.
    const = {n: torch.randn(d, dtype=torch.float64) for n in
             ("rho_t", "rho_h", "rho_bt", "rho_bh")}
    layer, dense = _copr_layer(
        args_factory, d, f, lambda n: const[n].expand(k, d).clone()
    )
    rho_t, rho_h = torch.diag(const["rho_t"]), torch.diag(const["rho_h"])
    b_t, b_h = torch.diag(const["rho_bt"]), torch.diag(const["rho_bh"])
    del dense

    x = torch.randn(num_nodes, d, f, dtype=torch.float64)
    got = layer(x, edge_index, tail_mask, num_nodes, num_edges)

    # gamma acts on the channel axis: h_e = h_t G_t^T + h_h G_h^T + b.
    gw = layer.gamma.weight.detach()
    g_t, g_h = gw[:, :f], gw[:, f:]
    bias = layer.gamma.bias.detach().expand(d, f)

    # The four constant operators of Theorem 10, each acting as A X B^T on a [d, f]
    # stalk (A on the stalk axis, B on the channel axis).
    def w_self(stalk_u, has_out, has_in):
        out = torch.zeros_like(stalk_u)
        if has_out:
            out = out + b_t @ rho_t @ stalk_u @ g_t.T
        if has_in:
            out = out + b_h @ rho_h @ stalk_u @ g_h.T
        return out

    def w_out(stalk_v):
        return b_t @ rho_h @ stalk_v @ g_h.T

    def w_in(stalk_v):
        return b_h @ rho_t @ stalk_v @ g_t.T

    neigh_out = {u: [] for u in range(num_nodes)}
    neigh_in = {u: [] for u in range(num_nodes)}
    for u, v in zip(_DIR_TAILS, _DIR_HEADS, strict=True):
        neigh_out[u].append(v)
        neigh_in[v].append(u)

    want = torch.zeros(num_nodes, d, f, dtype=torch.float64)
    for u in range(num_nodes):
        d_out, d_in = len(neigh_out[u]), len(neigh_in[u])
        want[u] = w_self(x[u], d_out > 0, d_in > 0)
        if d_out:
            want[u] += sum(w_out(x[v]) for v in neigh_out[u]) / d_out
            want[u] += b_t @ bias  # constant offset, once per non-empty role
        if d_in:
            want[u] += sum(w_in(x[v]) for v in neigh_in[u]) / d_in
            want[u] += b_h @ bias

    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7)


def test_copr_exact_composition_with_free_maps(args_factory):
    """With per-incidence maps the exact layer is still the role-split composition.

    Theorem 10 needs the maps constant; this checks the mechanics the collapse rests
    on -- linear ``gamma``, no post-``gamma`` nonlinearity, per-role stage-2 means --
    hold for arbitrary maps, where no three-matrix form exists.
    """
    d, f = 2, 4
    edge_index, tail_mask, num_nodes, num_edges, slot = _dir_graph()
    k = edge_index.shape[1]
    layer, fixed = _copr_layer(
        args_factory, d, f, lambda _: torch.randn(k, d, dtype=torch.float64)
    )

    x = torch.randn(num_nodes, d, f, dtype=torch.float64)
    got = layer(x, edge_index, tail_mask, num_nodes, num_edges)

    gw = layer.gamma.weight.detach()
    g_t, g_h = gw[:, :f], gw[:, f:]
    bias = layer.gamma.bias.detach()

    tail_acc = torch.zeros(num_nodes, d, f, dtype=torch.float64)
    head_acc = torch.zeros(num_nodes, d, f, dtype=torch.float64)
    tail_deg = torch.zeros(num_nodes, dtype=torch.float64)
    head_deg = torch.zeros(num_nodes, dtype=torch.float64)
    for e in range(num_edges):
        kt, kh = slot[(e, True)], slot[(e, False)]
        u, v = _DIR_TAILS[e], _DIR_HEADS[e]
        h_t = fixed["rho_t"][kt] @ x[u]
        h_h = fixed["rho_h"][kh] @ x[v]
        h_e = h_t @ g_t.T + h_h @ g_h.T + bias
        tail_acc[u] += fixed["rho_bt"][kt] @ h_e
        tail_deg[u] += 1.0
        head_acc[v] += fixed["rho_bh"][kh] @ h_e
        head_deg[v] += 1.0

    want = tail_acc / tail_deg.clamp_min(1.0).view(-1, 1, 1)
    want = want + head_acc / head_deg.clamp_min(1.0).view(-1, 1, 1)

    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize(
    ("layer_cls", "mode", "sheaf_type", "attention", "needle"),
    [
        (OmniSheafLayer, "dshn", "GeneralSheafs", False, "GeneralSheafs"),
        (OmniPhaseSheafLayer, "dshn", "GeneralSheafs", False, "GeneralSheafs"),
        (OmniSheafLayer, "dshn", "DiagSheafs", True, "DeepSets"),
        (OmniPhaseSheafLayer, "dirgnn", "DiagSheafs", False, "not defined"),
        (OmniCopreSheafLayer, "dshn", "DiagSheafs", False, "not defined"),
        (OmniCopreSheafLayer, "dirgnn", "DiagSheafs", True, "DeepSets"),
    ],
)
def test_exact_mode_guards(
    args_factory, layer_cls, mode, sheaf_type, attention, needle
):
    """Unsupported exact-mode combinations fail loudly at construction."""
    args = args_factory(2, hidden=4)
    args.omni_exact = mode
    with pytest.raises(ValueError, match=needle):
        layer_cls(args, sheaf_type, attention=attention)


@pytest.mark.parametrize(
    ("variant", "mode"),
    [("undirected", "dshn"), ("phase", "dshn"), ("copresheaf", "dirgnn")],
)
def test_exact_model_end_to_end(args_factory, tiny_data, variant, mode):
    """The whole model builds, runs and backprops in each exact mode."""
    args = args_factory(2, hidden=4)
    args.omni_exact = mode
    model = OmniSheaf(
        tiny_data.x.shape[1],
        tiny_data.num_classes,
        args,
        attention=False,
        sheaf_type="DiagSheafs",
        variant=variant,
    )
    model.reset_parameters()
    out = model(tiny_data)
    assert out.shape == (tiny_data.x.shape[0], tiny_data.num_classes)
    out.sum().backward()
    assert any(p.grad is not None for p in model.parameters())


def test_exact_none_is_the_default(args_factory):
    """Omitting ``--omni_exact`` leaves the reported architecture untouched."""
    args = args_factory(2, hidden=4)
    assert not hasattr(args, "omni_exact")
    layer = OmniSheafLayer(args, "DiagSheafs", attention=False)
    assert layer.exact == "none"
    assert hasattr(layer, "v2e_enc") and not hasattr(layer, "W1")
