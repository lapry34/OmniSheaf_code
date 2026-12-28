"""OmniSheaf: sheaf message passing over sets.

Implements the undirected [CORE] framework of the OmniSheaf paper. A cellular
sheaf is attached to the two-stage node->hyperedge->node aggregation of AllSet: each
incidence ``u in e`` carries a learnable linear restriction map ``F_{u<e}`` that
transports a node stalk into the hyperedge stalk (stage 1) and, transposed, back
(stage 2). No sheaf Laplacian is ever formed -- the model is pure message passing and
therefore spectrum-free.

Two instances share this class, selected by the ``attention`` flag:
    * OmniDeepSheaf       -- both multiset functions are DeepSets (MLP + sum + MLP);
    * OmniSheafTransformer -- both are Set-Transformer (PMA) blocks.

The restriction maps are predicted by the existing HGCN sheaf builders
(``models.sheaf_utils.real_sheaf_builders``), reused only for the blocks they emit --
diagonal, orthogonal, or general d x d -- with all Laplacian assembly avoided.

``--omni_exact`` selects the *exact reduction instances* of the framework (off by
default, never used for the reported models): ``dshn`` replaces the learned multiset
functions by the two linear, degree-normalized stages that make the layer coincide with
the directed sheaf hypergraph diffusion of Mule et al., and ``dirgnn`` makes the
copresheaf layer collapse to a Dir-GNN-style direction-split operator. They exist so
that the reduction propositions can be checked numerically -- see ``_ExactReduction``
and ``tests/test_reductions.py``. The ``dshn`` instance is also trained as a model in
its own right ("OS-Linear", ``--method OmniSheafLinear*`` / ``OmniPhaseSheafLinear*``):
the DSHN operator evaluated through incidences, with the same restriction-map
predictor as the non-linear models, so the two differ only in the multiset functions.

``--omni_maps`` replaces the learned restriction maps for the ablation study:
``identity`` uses ``F = I`` on every incidence and ``random`` draws one Haar-random
orthogonal ``d x d`` map per incidence, kept fixed for the whole run and redrawn at
every ``reset_parameters``. Both remove the restriction-map predictor, so they have
fewer parameters than ``learned``; ``main.py --omni_param_match`` widens them back.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.inits import glorot
from torch_scatter import scatter, scatter_mean, scatter_softmax

from models.complex_utils.complex_linear import ComplexLayerNorm, RealLinear
from models.complex_utils.complex_operators import complex_dropout
from models.mlp import MLP
from models.sheaf_utils.real_sheaf_builders import (
    HGCNSheafBuilderDiag,
    HGCNSheafBuilderGeneral,
    HGCNSheafBuilderOrtho,
)

_BUILDERS = {
    "DiagSheafs": HGCNSheafBuilderDiag,
    "OrthoSheafs": HGCNSheafBuilderOrtho,
    "GeneralSheafs": HGCNSheafBuilderGeneral,
}


def _reduce_op(aggregate):
    """Map the AllSet ``aggregate`` arg onto a torch_scatter reduce string."""
    return "sum" if aggregate in ("sum", "add") else "mean"


def _scatter_stalks(m, index, dim_size, reduce="sum"):
    """Scatter ``[K, d, f]`` stalks onto ``dim_size`` targets; complex-safe."""
    if torch.is_complex(m):
        return _complex_scatter(m, index, dim_size, reduce)
    return scatter(m, index, dim=0, dim_size=dim_size, reduce=reduce)


_MAP_MODES = ("learned", "identity", "random")
_EXACT_NORMS = ("left", "sym")


def _haar_orthogonal(k, d, device, dtype=torch.float32):
    """``[k, d, d]`` Haar-distributed orthogonal matrices (QR with sign correction).

    The QR runs in float64 so the result is orthogonal to working precision; without
    the sign fix on ``diag(R)`` QR is not Haar-distributed.
    """
    g = torch.randn(k, d, d, device=device, dtype=torch.float64)
    q, r = torch.linalg.qr(g)
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    return q.to(dtype)


class _MapSource:
    """Where a layer's restriction maps come from: predicted, identity, or random.

    ``learned`` is the reported architecture. The two ablations drop the predictor
    entirely, so the parameter count falls (see ``main.py --omni_param_match``).
    ``random`` maps are drawn lazily on the first forward of a run, because the number
    of incidences is only known then, and dropped by ``reset_parameters`` so every run
    of a multi-run job sees an independent draw.
    """

    def _init_maps(self, args):
        """Record the map mode; return True when a learned predictor is needed."""
        mode = getattr(args, "omni_maps", "learned")
        if mode not in _MAP_MODES:
            raise ValueError(f"--omni_maps must be one of {_MAP_MODES}, got {mode!r}")
        self.maps = mode
        self._fixed = {}
        return mode == "learned"

    def _reset_fixed_maps(self):
        self._fixed = {}

    def _fixed_maps(self, slot, num_incid, device):
        """Non-learned ``[K, d, d]`` maps for ``slot`` (one slot per map role)."""
        if self.maps == "identity":
            return torch.eye(self.d, device=device).expand(num_incid, self.d, self.d)
        cached = self._fixed.get(slot)
        if cached is None or cached.shape[0] != num_incid or cached.device != device:
            cached = _haar_orthogonal(num_incid, self.d, device)
            self._fixed[slot] = cached
        return cached


def _exact_normalizers(f_mat, edge_index, num_nodes, num_edges, add_identity=False):
    """Degree normalizers of the sheaf hypergraph diffusion operator, blockwise.

    Args:
        f_mat: Restriction maps ``[K, d, d]`` (real, or complex with unit-modulus
            charge already folded in -- the charge cancels in ``F^dagger F``).
        edge_index: ``[2, K]`` incidence list (row 0 = node, row 1 = hyperedge).
        num_nodes: Number of nodes ``N``.
        num_edges: Number of hyperedges ``E``.
        add_identity: Use ``D_u + I`` instead of ``D_u``, the vendored DSHN default
            (``--add_identity``). It also keeps isolated nodes finite.

    Returns:
        ``(inv_delta, inv_deg)`` with ``inv_delta[e] = 1 / |e|`` and
        ``inv_deg[u, i] = 1 / (D_u)_{ii}`` for
        ``D_u = sum_{e ni u} F_{u<e}^dagger F_{u<e}``.

    Both inverses are elementwise: no matrix inverse and no eigendecomposition. This
    only holds because ``F^dagger F`` is diagonal for the two supported families
    (``DiagSheafs``, and ``OrthoSheafs`` where it is the identity), which is what keeps
    the reduction instance spectrum-free.
    """
    v_idx, e_idx = edge_index[0], edge_index[1]
    col_sq = (f_mat.abs() ** 2).sum(dim=1)  # [K, d] = diag(F^dagger F)
    ones = torch.ones_like(e_idx, dtype=col_sq.dtype)
    delta = scatter(ones, e_idx, dim=0, dim_size=num_edges, reduce="sum")
    deg = scatter(col_sq, v_idx, dim=0, dim_size=num_nodes, reduce="sum")
    if add_identity:
        deg = deg + 1.0
    return delta.clamp_min(1.0).reciprocal(), deg.clamp_min(1e-8).reciprocal()


class _ExactReduction:
    """Exact-reduction stages selected by ``--omni_exact`` (off by default).

    Definition 1 of the paper leaves the two multiset functions free. Two specific
    choices make a OmniSheaf layer coincide with a published model, and this mixin
    implements them so that the corresponding propositions are checkable numerically
    rather than only on paper:

    * ``dshn`` -- linear stages with the hyperedge and node degree normalizers, giving
      ``X' = D_V^{-1} B^dagger D_E^{-1} B (I (x) W1) X W2`` for the complex incidence
      ``B_{e,u} = s_{u<e} F_{u<e}``; this is the operator of Mule et al.
    * ``dirgnn`` -- linear pooling, a linear role-combine, and a *role-split* stage-2
      normalizer in the copresheaf layer, giving
      ``X'_u = W_self X_u + (1/d_out) sum_{N_out} W_out X_v
              + (1/d_in) sum_{N_in} W_in X_v + c``, the degree-normalized DirGNN update.
      The role split is what makes ``W_self`` a single matrix: pooling stage 2 with one
      unmasked sum instead lets the self contribution fire once per incident edge,
      so the self term is ``d_out(u) W_a + d_in(u) W_b`` and the layer is DirGNN only
      on a degree-regular digraph. See ``OmniCopreSheafLayer.forward``.

    ``GeneralSheafs`` is rejected: ``F^dagger F`` is then not diagonal, so ``D_V^{-1}``
    would need a per-node ``d x d`` inverse -- precisely the spectral machinery the
    framework exists to avoid. ``DiagSheafs`` and ``OrthoSheafs`` stay elementwise.

    Two options of the ``dshn`` instance cover the normalizer the vendored DSHN code
    ships with, so OS-Linear can be tuned over the same operator family as DSHN:
    ``--omni_exact_norm=sym`` gives ``D_V^{-1/2} B^dagger D_E^{-1} B D_V^{-1/2}`` (the
    default ``left`` is DSHN's Eq. 2, ``D_V^{-1} B^dagger D_E^{-1} B``), and
    ``--omni_exact_add_identity`` uses ``D_V + I``. Every exact layer also carries
    DSHN's additive bias (zero-initialized, so the reduction holds at init).
    """

    def _init_exact(self, args, sheaf_type, attention, expected):
        """Validate and record the exact mode; return True when one is active."""
        mode = getattr(args, "omni_exact", "none")
        self.exact = mode
        self.exact_norm = getattr(args, "omni_exact_norm", "left")
        self.exact_add_identity = bool(getattr(args, "omni_exact_add_identity", False))
        if self.exact_norm not in _EXACT_NORMS:
            raise ValueError(
                f"--omni_exact_norm must be one of {_EXACT_NORMS}, got "
                f"{self.exact_norm!r}"
            )
        if mode == "none":
            return False
        if mode != expected:
            raise ValueError(
                f"--omni_exact={mode} is not defined for this layer; it supports "
                f"'none' or '{expected}'."
            )
        if attention:
            raise ValueError(
                "--omni_exact requires DeepSets pooling; the PMA path has no linear "
                "reduction instance. Drop the 'Transformer' suffix from --method."
            )
        if sheaf_type == "GeneralSheafs":
            raise ValueError(
                "--omni_exact is unavailable for GeneralSheafs: the node normalizer "
                "D_V would require a per-node d x d inverse. Use DiagSheafs or "
                "OrthoSheafs."
            )
        return True

    def _init_exact_mixes(self):
        """Allocate DSHN's ``(I (x) W1) X W2`` channel mixes (their Eq. 9) and bias."""
        self.W1 = nn.Parameter(torch.empty(self.d, self.d))
        self.W2 = nn.Parameter(torch.empty(self.f, self.f))
        self.exact_bias = nn.Parameter(torch.zeros(self.f))
        self._reset_exact_mixes()

    def _reset_exact_mixes(self):
        glorot(self.W1)
        glorot(self.W2)
        nn.init.zeros_(self.exact_bias)

    def _exact_output(self, x_new, x):
        """Residual and bias of a DSHN layer (``out + X + b``; complex ``b + ib``)."""
        if self.residual:
            x_new = x_new + x
        bias = self.exact_bias
        if torch.is_complex(x_new):
            bias = torch.complex(bias, bias)
        return x_new + bias

    def _exact_dshn(self, x, f_mat, edge_index, num_nodes, num_edges, charge=None):
        """One step of ``D_V^{-1} B^dagger D_E^{-1} B (I (x) W1) X W2``.

        Args:
            x: Stalks ``[N, d, f]``, real or complex.
            f_mat: Restriction maps ``[K, d, d]``, matching ``x``'s dtype.
            edge_index: ``[2, K]`` incidence list.
            num_nodes: Number of nodes.
            num_edges: Number of hyperedges.
            charge: Optional per-incidence complex charge ``[K]``; ``None`` gives the
                undirected ``q = 0`` case.

        Returns:
            Updated stalks ``[N, d, f]``.
        """
        v_idx, e_idx = edge_index[0], edge_index[1]
        x = torch.einsum("ij,njf->nif", self.W1.to(x.dtype), x)
        x = torch.einsum("ndf,fg->ndg", x, self.W2.to(x.dtype))

        a_mat = f_mat if charge is None else charge.view(-1, 1, 1) * f_mat
        inv_delta, inv_deg = _exact_normalizers(
            f_mat, edge_index, num_nodes, num_edges,
            add_identity=self.exact_add_identity,
        )
        if self.exact_norm == "sym":
            # Split D_V^{-1} symmetrically: half before stage 1, half after stage 2.
            node_scale = inv_deg.sqrt().unsqueeze(-1)  # [N, d, 1]
            x = x * node_scale.to(x.dtype)
        else:
            node_scale = inv_deg.unsqueeze(-1)

        # Stage 1 (V -> E): h_e = (1 / delta_e) sum_{v in e} A_{v<e} X_v.
        xt = torch.einsum("kij,kjf->kif", a_mat, x.index_select(0, v_idx))
        h_e = _scatter_stalks(xt, e_idx, num_edges)
        h_e = h_e * inv_delta.view(-1, 1, 1).to(h_e.dtype)

        # Stage 2 (E -> V): X'_u = D_u^{-1} sum_{e ni u} A_{u<e}^dagger h_e.
        ht = torch.einsum("kji,kjf->kif", a_mat.conj(), h_e.index_select(0, e_idx))
        x_new = _scatter_stalks(ht, v_idx, num_nodes)
        return x_new * node_scale.to(x_new.dtype)


def _encode_charge(edge_weight, q):
    """Per-incidence charge: head (weight >= 0) -> 1, tail (< 0) -> e^{2*pi*i*q}.

    Same convention as the paper (Eq. 32). DSHN writes the tail phase as
    ``e^{-2*pi*i*q}``; the two coincide under q -> -q.
    """
    angle = 2 * math.pi * q
    phase = complex(math.cos(angle), math.sin(angle))
    ew = edge_weight.float()
    ones = torch.ones_like(ew, dtype=torch.complex64)
    phs = torch.full_like(ew, phase, dtype=torch.complex64)
    return torch.where(ew >= 0, ones, phs)


def _complex_relu(x):
    """Complex ReLU: keep entries where Re >= 0, zero both parts otherwise.

    Local reimplementation -- the repo's functional ``complex_relu`` casts its mask to
    the complex dtype and then calls ``torch.complex`` on complex inputs, which errors.
    """
    m = x.real >= 0
    return torch.complex(x.real * m, x.imag * m)


class SheafPMA(nn.Module):
    """Set-Transformer pooling (PMA) over incidences already grouped by a target index.

    A stripped-down variant of ``models.allset.PMA`` that consumes per-incidence
    features that have *already* been transported by the restriction maps (so it cannot
    re-gather per node the way the stock PMA does). Pools with a single learnable seed,
    then applies the row-wise feed-forward + LayerNorm block of the GMT/Set-Transformer.
    """

    def __init__(
        self, in_channels, out_channels, num_layers, heads=1, negative_slope=0.2
    ):
        super().__init__()
        assert out_channels % heads == 0, (
            f"AllSet_num_heads ({heads}) must divide d*MLP_hidden ({out_channels})."
        )
        self.heads = heads
        self.hidden = out_channels // heads
        self.negative_slope = negative_slope

        self.lin_K = nn.Linear(in_channels, heads * self.hidden)
        self.lin_V = nn.Linear(in_channels, heads * self.hidden)
        self.att_r = nn.Parameter(torch.Tensor(1, heads, self.hidden))
        self.rFF = MLP(
            in_channels=heads * self.hidden,
            hidden_channels=heads * self.hidden,
            out_channels=heads * self.hidden,
            num_layers=num_layers,
            dropout=0.0,
            Normalization="None",
        )
        self.ln0 = nn.LayerNorm(heads * self.hidden)
        self.ln1 = nn.LayerNorm(heads * self.hidden)
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.lin_K.weight)
        glorot(self.lin_V.weight)
        nn.init.zeros_(self.lin_K.bias)
        nn.init.zeros_(self.lin_V.bias)
        nn.init.xavier_uniform_(self.att_r)
        self.rFF.reset_parameters()
        self.ln0.reset_parameters()
        self.ln1.reset_parameters()

    def forward(self, x, index, dim_size):
        """Pool per-incidence x [K, in] by target index -> [dim_size, out]."""
        H, C = self.heads, self.hidden
        x_K = self.lin_K(x).view(-1, H, C)
        x_V = self.lin_V(x).view(-1, H, C)

        alpha = (x_K * self.att_r).sum(dim=-1)  # [K, H]
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = scatter_softmax(alpha, index, dim=0, dim_size=dim_size)

        out = scatter(
            x_V * alpha.unsqueeze(-1), index, dim=0, dim_size=dim_size, reduce="sum"
        )  # [dim_size, H, C]
        out = out + self.att_r  # seed + multihead
        out = self.ln0(out.view(-1, H * C))
        out = self.ln1(out + F.relu(self.rFF(out)))
        return out


class ComplexSheafPMA(nn.Module):
    """Complex Set-Transformer pooling (PMA) over sheaf-transported incidences.

    Complex analog of ``SheafPMA``: keys/values are complex linears of the transported
    (complex) stalks; the single learnable seed ``att_r`` doubles as the attention query
    and as the PMA seed. The attention score is made real -- softmax needs probabilities
    -- by taking the real part of the Hermitian inner product ``Re(<att_r, x_K>)``,
    which keeps the phase consistent with the DSHN/OmniPhaseSheaf convention (rather than
    using ``|.|``). Values stay complex; the real ``alpha`` weights them by broadcast.
    """

    def __init__(
        self, in_channels, out_channels, num_layers, heads=1, negative_slope=0.2
    ):
        super().__init__()
        assert out_channels % heads == 0, (
            f"AllSet_num_heads ({heads}) must divide d*MLP_hidden ({out_channels})."
        )
        self.heads = heads
        self.hidden = out_channels // heads
        self.negative_slope = negative_slope

        self.lin_K = RealLinear(in_channels, heads * self.hidden, bias=True)
        self.lin_V = RealLinear(in_channels, heads * self.hidden, bias=True)
        # Complex seed/query, stored as real + imaginary parameters.
        self.att_r_re = nn.Parameter(torch.Tensor(1, heads, self.hidden))
        self.att_r_im = nn.Parameter(torch.Tensor(1, heads, self.hidden))
        self.rFF = ComplexMLP(
            heads * self.hidden, heads * self.hidden, heads * self.hidden, num_layers
        )
        self.ln0 = ComplexLayerNorm(heads * self.hidden)
        self.ln1 = ComplexLayerNorm(heads * self.hidden)
        self.reset_parameters()

    def reset_parameters(self):
        self.lin_K.reset_parameters()
        self.lin_V.reset_parameters()
        nn.init.xavier_uniform_(self.att_r_re)
        nn.init.zeros_(self.att_r_im)
        self.rFF.reset_parameters()
        self.ln0.reset_parameters()
        self.ln1.reset_parameters()

    def forward(self, x, index, dim_size):
        """Pool per-incidence complex x [K, in] by target index -> [dim_size, out]."""
        H, C = self.heads, self.hidden
        att_r = torch.complex(self.att_r_re, self.att_r_im)  # [1, H, C] complex
        x_K = self.lin_K(x).view(-1, H, C)  # complex
        x_V = self.lin_V(x).view(-1, H, C)  # complex

        # Real attention score = Re(<att_r, x_K>) (Hermitian inner product over C).
        alpha = (x_K * att_r.conj()).sum(dim=-1).real  # [K, H]
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = scatter_softmax(alpha, index, dim=0, dim_size=dim_size)  # real [K, H]

        weighted = x_V * alpha.unsqueeze(-1)  # complex * real -> complex [K, H, C]
        out = _complex_scatter(weighted, index, dim_size, "sum")  # [dim_size, H, C]
        out = out + att_r  # complex seed + multihead
        out = self.ln0(out.reshape(-1, H * C))
        out = self.ln1(out + _complex_relu(self.rFF(out)))
        return out


class OmniSheafLayer(_MapSource, _ExactReduction, nn.Module):
    """One two-stage sheaf message-passing step: node -> hyperedge -> node.

    Node/hyperedge stalks are carried as ``[num, d, f]`` tensors (``f = MLP_hidden``).
    Restriction maps are predicted per incidence and applied to the ``d`` axis; the
    permutation-invariant multiset function is either DeepSets (``attention=False``) or
    a PMA block (``attention=True``).
    """

    def __init__(self, args, sheaf_type, attention):
        super().__init__()
        self.d = args.d
        self.f = args.MLP_hidden
        self.w = self.d * self.f  # vectorized-stalk width
        self.sheaf_type = sheaf_type
        self.attention = attention
        self.dropout = args.dropout
        self.reduce = _reduce_op(args.aggregate)
        self.residual = getattr(args, "residual", False)

        # Restriction-map predictor (reused; emits raw blocks, no Laplacian). Absent in
        # the identity / random ablations, whose maps are not learned.
        learned = self._init_maps(args)
        self.builder = (
            _BUILDERS[sheaf_type](args, hidden_dim=self.f) if learned else None
        )

        if self._init_exact(args, sheaf_type, attention, expected="dshn"):
            self._init_exact_mixes()
            return

        norm = args.normalization
        input_norm = args.AllSet_input_norm
        n_layers = max(args.MLP_num_layers, 1)

        if attention:
            heads = args.AllSet_num_heads
            self.v2e = SheafPMA(self.w, self.w, n_layers, heads=heads)
            self.e2v = SheafPMA(self.w, self.w, n_layers, heads=heads)
        else:
            # DeepSets: h = dec(sum_u enc(F X_u)). enc/dec act on a single stalk row
            # (width f) and are shared across the d stalk coordinates -- F already does
            # the cross-stalk mixing, so this keeps params ~d^2x smaller than a full
            # w=d*f MLP with no loss of the sheaf's expressivity.
            self.v2e_enc = MLP(
                self.f, self.f, self.f, n_layers, self.dropout, norm, input_norm
            )
            self.v2e_dec = MLP(
                self.f, self.f, self.f, n_layers, self.dropout, norm, input_norm
            )
            self.e2v_enc = MLP(
                self.f, self.f, self.f, n_layers, self.dropout, norm, input_norm
            )
            self.e2v_dec = MLP(
                self.f, self.f, self.f, n_layers, self.dropout, norm, input_norm
            )

    def reset_parameters(self):
        if self.builder is not None:
            self.builder.reset_parameters()
        self._reset_fixed_maps()
        if self.exact != "none":
            self._reset_exact_mixes()
            return
        for name in ("v2e", "e2v", "v2e_enc", "v2e_dec", "e2v_enc", "e2v_dec"):
            module = getattr(self, name, None)
            if module is not None:
                module.reset_parameters()

    def _maps_for(self, x, x_gathered, edge_index, num_nodes, num_edges):
        """Restriction maps ``[K, d, d]`` for this forward: predicted or fixed."""
        num_incid = edge_index.shape[1]
        if self.builder is None:
            return self._fixed_maps("f", num_incid, x.device)
        # Hyperedge feature for the builder's Phi(X_u || h_e); MLP_var3 ignores it.
        he_feat = scatter_mean(
            x_gathered, edge_index[1], dim=0, dim_size=num_edges
        )  # [E, d, f]
        blocks = self.builder(
            x.reshape(num_nodes * self.d, self.f),
            he_feat.reshape(num_edges * self.d, self.f),
            edge_index,
        )
        return self._blocks_to_matrix(blocks, num_incid)

    def _blocks_to_matrix(self, blocks, num_incid):
        """Normalize a builder's output to full d x d restriction maps ``[K, d, d]``."""
        d = self.d
        if self.sheaf_type == "DiagSheafs":
            return torch.diag_embed(blocks.view(num_incid, d))
        if self.sheaf_type == "GeneralSheafs":
            return blocks.view(num_incid, d, d)
        # OrthoSheafs: already [K, d, d]
        return blocks.view(num_incid, d, d)

    def _aggregate(self, module_prefix, transported, index, dim_size):
        """Pool transported per-incidence stalks -> [dim_size, d, f]."""
        if self.attention:
            m = transported.reshape(transported.shape[0], self.w)
            out = getattr(self, module_prefix)(m, index, dim_size)
            return out.view(dim_size, self.d, self.f)

        enc = getattr(self, f"{module_prefix}_enc")
        dec = getattr(self, f"{module_prefix}_dec")
        k = transported.shape[0]
        # enc/dec applied per stalk row (shared across the d coordinates)
        m = F.relu(enc(transported.reshape(k * self.d, self.f)))
        m = F.dropout(m, p=self.dropout, training=self.training)
        m = m.reshape(k, self.d, self.f)
        agg = scatter(m, index, dim=0, dim_size=dim_size, reduce=self.reduce)
        out = F.relu(dec(agg.reshape(dim_size * self.d, self.f)))
        return out.reshape(dim_size, self.d, self.f)

    def forward(self, x, edge_index, num_nodes, num_edges):
        """x: [N, d, f] stalks; edge_index [2, K] = (vertex, hyperedge)."""
        v_idx, e_idx = edge_index[0], edge_index[1]
        x_gathered = x.index_select(0, v_idx)  # [K, d, f]
        f_mat = self._maps_for(x, x_gathered, edge_index, num_nodes, num_edges)

        if self.exact != "none":
            # q = 0 case of the diffusion instance; see _ExactReduction.
            x_new = self._exact_dshn(x, f_mat, edge_index, num_nodes, num_edges)
            return self._exact_output(x_new, x)

        # Stage 1 (V -> E): transport node stalk into hyperedge stalk, F X_u.
        xt = torch.einsum("kij,kjf->kif", f_mat, x_gathered)  # [K, d, f]
        h_e = self._aggregate("v2e", xt, e_idx, num_edges)  # [E, d, f]

        # Stage 2 (E -> V): co-project back with F^T.
        h_gathered = h_e.index_select(0, e_idx)  # [K, d, f]
        ht = torch.einsum("kji,kjf->kif", f_mat, h_gathered)  # F^T h_e
        x_new = self._aggregate("e2v", ht, v_idx, num_nodes)  # [N, d, f]

        if self.residual:
            x_new = x_new + x
        return x_new


class ComplexMLP(nn.Module):
    """Small complex MLP: shared-weight complex linears + complex ReLU."""

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
        super().__init__()
        self.lins = nn.ModuleList()
        if num_layers <= 1:
            self.lins.append(RealLinear(in_channels, out_channels, bias=True))
        else:
            self.lins.append(RealLinear(in_channels, hidden_channels, bias=True))
            for _ in range(num_layers - 2):
                self.lins.append(
                    RealLinear(hidden_channels, hidden_channels, bias=True)
                )
            self.lins.append(RealLinear(hidden_channels, out_channels, bias=True))

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, x):
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.lins) - 1:
                x = _complex_relu(x)
        return x


def _complex_scatter(m, index, dim_size, reduce):
    """Scatter a complex tensor along dim 0 (torch_scatter is real-only)."""
    re = scatter(m.real, index, dim=0, dim_size=dim_size, reduce=reduce)
    im = scatter(m.imag, index, dim=0, dim_size=dim_size, reduce=reduce)
    return torch.complex(re, im)


class OmniPhaseSheafLayer(_MapSource, _ExactReduction, nn.Module):
    """Directed OmniPhaseSheaf layer (complex, recovers DSHN): charged two-stage MP.

    Per incidence the real restriction map ``F`` is scaled by a complex charge ``s``
    (1 for heads, ``e^{2*pi*i*q}`` for tails): ``F_dir = s F``. Stage 2 uses the
    conjugate ``F_dir^dagger = conj(s) F^T``. Features are complex; the model unwinds
    to R after the last layer. Pooling is complex DeepSets (``attention=False``) or a
    complex PMA block (``attention=True``).
    """

    def __init__(self, args, sheaf_type, attention):
        super().__init__()
        self.d = args.d
        self.f = args.MLP_hidden
        self.w = self.d * self.f  # vectorized-stalk width (attention path)
        self.sheaf_type = sheaf_type
        self.attention = attention
        self.dropout = args.dropout
        self.reduce = _reduce_op(args.aggregate)
        self.residual = getattr(args, "residual", False)

        learned = self._init_maps(args)
        self.builder = (
            _BUILDERS[sheaf_type](args, hidden_dim=self.f) if learned else None
        )

        if self._init_exact(args, sheaf_type, attention, expected="dshn"):
            self._init_exact_mixes()
            return

        n_layers = max(args.MLP_num_layers, 1)
        if attention:
            heads = args.AllSet_num_heads
            self.v2e = ComplexSheafPMA(self.w, self.w, n_layers, heads=heads)
            self.e2v = ComplexSheafPMA(self.w, self.w, n_layers, heads=heads)
        else:
            self.v2e_enc = ComplexMLP(self.f, self.f, self.f, n_layers)
            self.v2e_dec = ComplexMLP(self.f, self.f, self.f, n_layers)
            self.e2v_enc = ComplexMLP(self.f, self.f, self.f, n_layers)
            self.e2v_dec = ComplexMLP(self.f, self.f, self.f, n_layers)

    def reset_parameters(self):
        if self.builder is not None:
            self.builder.reset_parameters()
        self._reset_fixed_maps()
        if self.exact != "none":
            self._reset_exact_mixes()
            return
        for name in ("v2e", "e2v", "v2e_enc", "v2e_dec", "e2v_enc", "e2v_dec"):
            module = getattr(self, name, None)
            if module is not None:
                module.reset_parameters()

    def _blocks_to_matrix(self, blocks, num_incid):
        d = self.d
        if self.sheaf_type == "DiagSheafs":
            return torch.diag_embed(blocks.view(num_incid, d))
        return blocks.view(num_incid, d, d)

    def _aggregate(self, prefix, transported, index, dim_size):
        if self.attention:
            m = transported.reshape(transported.shape[0], self.w)  # [K, w] complex
            out = getattr(self, prefix)(m, index, dim_size)  # [dim_size, w] complex
            return out.reshape(dim_size, self.d, self.f)
        enc = getattr(self, f"{prefix}_enc")
        dec = getattr(self, f"{prefix}_dec")
        k = transported.shape[0]
        m = _complex_relu(enc(transported.reshape(k * self.d, self.f)))
        m = complex_dropout(m, p=self.dropout, training=self.training)
        m = m.reshape(k, self.d, self.f)
        agg = _complex_scatter(m, index, dim_size, self.reduce)
        out = _complex_relu(dec(agg.reshape(dim_size * self.d, self.f)))
        return out.reshape(dim_size, self.d, self.f)

    def forward(self, x, edge_index, charge, num_nodes, num_edges):
        """x: complex [N, d, f]; charge: complex [K] per incidence."""
        v_idx, e_idx = edge_index[0], edge_index[1]
        x_gathered = x.index_select(0, v_idx)  # [K, d, f] complex

        if self.builder is None:
            f_mat = self._fixed_maps("f", v_idx.shape[0], x.device)
        else:
            # Restriction map F (real) predicted from the real part of the stalks.
            he_feat = scatter_mean(x_gathered.real, e_idx, dim=0, dim_size=num_edges)
            blocks = self.builder(
                x.real.reshape(num_nodes * self.d, self.f),
                he_feat.reshape(num_edges * self.d, self.f),
                edge_index,
            )
            f_mat = self._blocks_to_matrix(blocks, v_idx.shape[0])
        f_mat = f_mat.to(x.dtype)  # [K,d,d] complex

        if self.exact != "none":
            x_new = self._exact_dshn(
                x, f_mat, edge_index, num_nodes, num_edges, charge=charge
            )
            return self._exact_output(x_new, x)

        s = charge.view(-1, 1, 1)
        # Stage 1 (V -> E): F_dir X_u = s (F X_u).
        xt = s * torch.einsum("kij,kjf->kif", f_mat, x_gathered)
        h_e = self._aggregate("v2e", xt, e_idx, num_edges)
        # Stage 2 (E -> V): F_dir^dagger h_e = conj(s) (F^T h_e).
        h_gathered = h_e.index_select(0, e_idx)
        ht = s.conj() * torch.einsum("kji,kjf->kif", f_mat, h_gathered)
        x_new = self._aggregate("e2v", ht, v_idx, num_nodes)

        if self.residual:
            x_new = x_new + x
        return x_new


class OmniCopreSheafLayer(_MapSource, _ExactReduction, nn.Module):
    """Directed OmniCopreSheaf layer (real, recovers DirGNN): untied tail/head maps.

    Stage 1 transports tails with ``rho^t`` and heads with ``rho^h``, aggregates the
    two roles separately, then combines them with a learned concat-MLP ``gamma``.
    Stage 2 uses independent backward maps ``rho^<-`` selected by the node's role in
    the edge (not a transpose). Pooling is DeepSets or PMA (``attention``).
    """

    def __init__(self, args, sheaf_type, attention):
        super().__init__()
        self.d = args.d
        self.f = args.MLP_hidden
        self.w = self.d * self.f
        self.sheaf_type = sheaf_type
        self.attention = attention
        self.dropout = args.dropout
        self.reduce = _reduce_op(args.aggregate)
        self.residual = getattr(args, "residual", False)

        learned = self._init_maps(args)
        mk = lambda: (  # noqa: E731
            _BUILDERS[sheaf_type](args, hidden_dim=self.f) if learned else None
        )
        self.rho_t, self.rho_h = mk(), mk()  # stage-1 tail / head maps
        self.rho_bt, self.rho_bh = mk(), mk()  # stage-2 back maps by role

        if self._init_exact(args, sheaf_type, attention, expected="dirgnn"):
            # Linear role-combine; pooling becomes a plain sum in ``_pool``.
            self.gamma = nn.Linear(2 * self.f, self.f)
            return

        norm = args.normalization
        input_norm = args.AllSet_input_norm
        n_layers = max(args.MLP_num_layers, 1)

        def mlp(i, o):
            return MLP(i, o, o, n_layers, self.dropout, norm, input_norm)

        if attention:
            heads = args.AllSet_num_heads
            self.v2e_t = SheafPMA(self.w, self.w, n_layers, heads=heads)
            self.v2e_h = SheafPMA(self.w, self.w, n_layers, heads=heads)
            self.e2v = SheafPMA(self.w, self.w, n_layers, heads=heads)
        else:
            self.v2e_t_enc, self.v2e_t_dec = mlp(self.f, self.f), mlp(self.f, self.f)
            self.v2e_h_enc, self.v2e_h_dec = mlp(self.f, self.f), mlp(self.f, self.f)
            self.e2v_enc, self.e2v_dec = mlp(self.f, self.f), mlp(self.f, self.f)
        # gamma: per-row concat-MLP combining the tail/head hyperedge stalks (2f -> f).
        self.gamma = mlp(2 * self.f, self.f)

    def reset_parameters(self):
        names = [
            "rho_t",
            "rho_h",
            "rho_bt",
            "rho_bh",
            "gamma",
            "v2e_t",
            "v2e_h",
            "e2v",
            "v2e_t_enc",
            "v2e_t_dec",
            "v2e_h_enc",
            "v2e_h_dec",
            "e2v_enc",
            "e2v_dec",
        ]
        for n in names:
            m = getattr(self, n, None)
            if m is not None:
                m.reset_parameters()
        self._reset_fixed_maps()

    def _blocks_to_matrix(self, blocks, num_incid):
        d = self.d
        if self.sheaf_type == "DiagSheafs":
            return torch.diag_embed(blocks.view(num_incid, d))
        return blocks.view(num_incid, d, d)

    def _predict(self, slot, x, e_feat, edge_index, num_nodes, num_edges):
        """Maps of role ``slot`` (``t``/``h``/``bt``/``bh``): predicted or fixed."""
        builder = getattr(self, f"rho_{slot}")
        if builder is None:
            return self._fixed_maps(slot, edge_index.shape[1], x.device)
        blocks = builder(
            x.reshape(num_nodes * self.d, self.f),
            e_feat.reshape(num_edges * self.d, self.f),
            edge_index,
        )
        return self._blocks_to_matrix(blocks, edge_index.shape[1])

    def _pool_modules(self, prefix):
        """Pooling modules for ``prefix``; ``None`` when exact mode pools linearly."""
        if self.exact != "none":
            return None
        if self.attention:
            return getattr(self, prefix)
        return getattr(self, f"{prefix}_enc"), getattr(self, f"{prefix}_dec")

    def _pool(self, modules, transported, index, dim_size, mask=None, reduce=None):
        if mask is not None:
            transported = transported[mask]
            index = index[mask]
        if self.exact != "none":
            return scatter(
                transported, index, dim=0, dim_size=dim_size, reduce=reduce or "sum"
            )
        if self.attention:
            m = transported.reshape(transported.shape[0], self.w)
            return modules(m, index, dim_size).view(dim_size, self.d, self.f)
        enc, dec = modules
        k = transported.shape[0]
        m = F.relu(enc(transported.reshape(k * self.d, self.f)))
        m = F.dropout(m, p=self.dropout, training=self.training)
        m = m.reshape(k, self.d, self.f)
        agg = scatter(m, index, dim=0, dim_size=dim_size, reduce=self.reduce)
        out = F.relu(dec(agg.reshape(dim_size * self.d, self.f)))
        return out.reshape(dim_size, self.d, self.f)

    def forward(self, x, edge_index, tail_mask, num_nodes, num_edges):
        """x: real [N, d, f]; tail_mask: bool [K] (True = u is a tail of e)."""
        v_idx, e_idx = edge_index[0], edge_index[1]
        head_mask = ~tail_mask
        x_gathered = x.index_select(0, v_idx)  # [K, d, f]
        he_feat = (
            scatter_mean(x_gathered, e_idx, dim=0, dim_size=num_edges)
            if self.maps == "learned"
            else None  # only the map predictor reads it
        )

        # Stage 1: separate tail / head maps and aggregations, then combine with gamma.
        f_t = self._predict("t", x, he_feat, edge_index, num_nodes, num_edges)
        f_h = self._predict("h", x, he_feat, edge_index, num_nodes, num_edges)
        xt_t = torch.einsum("kij,kjf->kif", f_t, x_gathered)
        xt_h = torch.einsum("kij,kjf->kif", f_h, x_gathered)
        h_t = self._pool(
            self._pool_modules("v2e_t"), xt_t, e_idx, num_edges, mask=tail_mask
        )
        h_h = self._pool(
            self._pool_modules("v2e_h"), xt_h, e_idx, num_edges, mask=head_mask
        )
        combined = torch.cat([h_t, h_h], dim=-1)  # [E, d, 2f]
        h_e = self.gamma(combined.reshape(num_edges * self.d, 2 * self.f))
        if self.exact == "none":
            h_e = F.relu(h_e)
        h_e = h_e.reshape(num_edges, self.d, self.f)

        # Stage 2: role-conditioned backward maps (not a transpose).
        f_bt = self._predict("bt", x, h_e, edge_index, num_nodes, num_edges)
        f_bh = self._predict("bh", x, h_e, edge_index, num_nodes, num_edges)
        h_gathered = h_e.index_select(0, e_idx)
        back_t = torch.einsum("kij,kjf->kif", f_bt, h_gathered)
        back_h = torch.einsum("kij,kjf->kif", f_bh, h_gathered)
        if self.exact == "none":
            back = torch.where(tail_mask.view(-1, 1, 1), back_t, back_h)
            x_new = self._pool(self._pool_modules("e2v"), back, v_idx, num_nodes)
        else:
            # Role-split means. Each h_e carries a self contribution from u's own slot,
            # so a single unmasked pool would apply it once per incident edge and the
            # collapsed self term would be d_out(u) W_a + d_in(u) W_b. Averaging within
            # each role instead fires it exactly once, and the layer collapses to
            # constant W_self / W_out / W_in plus a constant offset -- the degree-
            # normalized DirGNN update (Theorem 10).
            x_new = self._pool(
                None, back_t, v_idx, num_nodes, mask=tail_mask, reduce="mean"
            ) + self._pool(
                None, back_h, v_idx, num_nodes, mask=head_mask, reduce="mean"
            )

        if self.residual:
            x_new = x_new + x
        return x_new


class OmniSheaf(nn.Module):
    """OmniSheaf model (DeepSets if ``attention=False`` else Transformer).

    Follows the ``main.py`` contract: ``forward(data, reduce_matrix=None)`` returns
    node logits ``[N, num_classes]`` (or hyperedge logits when ``reduce_matrix`` is a
    sparse ``[N, num_hyperedges]`` incidence); ``reset_parameters`` re-inits all
    submodules per run.
    """

    def __init__(
        self,
        num_features,
        num_classes,
        args,
        attention,
        sheaf_type="DiagSheafs",
        variant="undirected",
    ):
        super().__init__()
        assert sheaf_type in _BUILDERS, f"Unknown sheaf_type: {sheaf_type}"
        assert variant in ("undirected", "phase", "copresheaf")
        if sheaf_type == "OrthoSheafs" and args.d < 2:
            raise ValueError("OrthoSheafs (householder) requires stalk dim d >= 2.")

        self.d = args.d
        self.f = args.MLP_hidden
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_layers = max(args.All_num_layers, 1)
        self.dropout = args.dropout
        self.variant = variant
        self.q = getattr(args, "q", 0.25)
        # The exact layers are linear, so a stack of them would collapse to a single
        # polynomial filter. DSHN puts a (complex) ReLU between its convolutions, and
        # the exact instance does the same; the non-exact layers already end in one.
        self.exact = getattr(args, "omni_exact", "none")

        # Project features into stalks: f -> d*MLP_hidden, viewed as [N, d, f].
        # Phase uses a complex projection; the classifier then sees [real||imag].
        if variant == "phase":
            self.lin_in = RealLinear(
                num_features, self.d * self.f, bias=True, norm=False
            )
            classifier_in = 2 * self.d * self.f
        else:
            self.lin_in = MLP(
                in_channels=num_features,
                hidden_channels=args.MLP_hidden,
                out_channels=self.d * self.f,
                num_layers=1,
                dropout=0.0,
                Normalization="ln",
                InputNorm=False,
            )
            classifier_in = self.d * self.f

        if variant == "phase":
            layer_cls = lambda: OmniPhaseSheafLayer(args, sheaf_type, attention)  # noqa: E731
        elif variant == "copresheaf":
            layer_cls = lambda: OmniCopreSheafLayer(args, sheaf_type, attention)  # noqa: E731
        else:
            layer_cls = lambda: OmniSheafLayer(args, sheaf_type, attention)  # noqa: E731
        self.layers = nn.ModuleList(layer_cls() for _ in range(self.num_layers))

        self.classifier = MLP(
            in_channels=classifier_in,
            hidden_channels=args.Classifier_hidden,
            out_channels=num_classes,
            num_layers=args.Classifier_num_layers,
            dropout=self.dropout,
            Normalization=args.normalization,
            InputNorm=args.AllSet_input_norm,
        )

    def reset_parameters(self):
        self.lin_in.reset_parameters()
        for layer in self.layers:
            layer.reset_parameters()
        self.classifier.reset_parameters()

    def _between_layers(self, i):
        """True when an exact (linear) layer ``i`` needs DSHN's inter-layer ReLU."""
        return self.exact != "none" and i < self.num_layers - 1

    def forward(self, data, reduce_matrix=None):
        x = data.x
        edge_index = data.edge_index
        num_nodes = x.shape[0]
        num_edges = int(edge_index[1].max().item()) + 1

        if self.variant == "phase":
            charge = _encode_charge(data.edge_weight, self.q).to(x.device)
            xc = torch.complex(x, x)
            xc = self.lin_in(xc).view(num_nodes, self.d, self.f)
            for i, layer in enumerate(self.layers):
                xc = layer(xc, edge_index, charge, num_nodes, num_edges)
                if self._between_layers(i):
                    xc = _complex_relu(xc)
                xc = complex_dropout(xc, p=self.dropout, training=self.training)
            xc = xc.reshape(num_nodes, self.d * self.f)
            x = torch.cat([xc.real, xc.imag], dim=-1)  # unwind to R
        elif self.variant == "copresheaf":
            tail_mask = data.edge_weight < 0
            x = self.lin_in(x).view(num_nodes, self.d, self.f)
            for i, layer in enumerate(self.layers):
                x = layer(x, edge_index, tail_mask, num_nodes, num_edges)
                if self._between_layers(i):
                    x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = x.reshape(num_nodes, self.d * self.f)
        else:
            x = self.lin_in(x).view(num_nodes, self.d, self.f)
            for i, layer in enumerate(self.layers):
                x = layer(x, edge_index, num_nodes, num_edges)
                if self._between_layers(i):
                    x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = x.reshape(num_nodes, self.d * self.f)

        if reduce_matrix is not None:
            x = torch.sparse.mm(reduce_matrix.t(), x)  # [num_hyperedges, ...]
        return self.classifier(x)
