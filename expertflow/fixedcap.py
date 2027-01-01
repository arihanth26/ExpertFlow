"""Opt-in fixed-capacity expert-parallel MoE execution ("fixedcap"): no count exchange, no host sync.

The existing EP layer (``EPMoE`` default path) sends one row per (token, expert) assignment, so the
all-to-all split sizes depend on the routing. Every rank must first exchange counts and read them on
the host before it can size the dispatch collective: one count all-to-all plus one host sync per layer.
On the measured decode profile this wait is the largest single phase of a layer.

fixedcap removes both:

* Token-level dispatch. A token is sent at most once to each destination rank, together with the local
  slot ids and gate weights of every expert it uses on that rank. The destination computes all of them
  and returns ONE gate-weighted partial sum per (token, destination). The source adds the partial sums.
* Fixed capacity. A source with T tokens sends at most T rows to any destination, so a buffer of C >= T
  rows per (source, destination) pair can never overflow. With C identical on every rank, dispatch and
  combine are equal-split ``all_to_all_single`` calls whose sizes are known without communication.
* In-band metadata. Each row is a fixed-width int32 record: the hidden state (raw bits of the model
  dtype), k gate weights (fp32 bits) and k slot ids stored as slot + 1 (0 = unused). Padding rows and
  unused columns are zero, so they select no expert. Metadata therefore travels inside the dispatch
  collective itself: one collective out, one back, nothing else.
* Count-free replica choice. Only policies whose decision needs no exchanged counts are accepted:
  ``primary``, ``hash``, ``round_robin``, ``local`` (the existing device dispatcher), ``lookup``
  (``replica_lookup.DeviceLookup``, a [phase, expert] table gather) and ``whole_uniform``
  (``whole_expert.WholeDevice``, one fixed copy per expert). Tables are rebuilt on every placement
  change. Because the destination learns its work from the metadata, source ranks do not even need
  identical tables for correctness.

Capacity. C must be identical on every rank for the collectives to match, and at least the largest
token count of any rank in the step. The serving loops already run one small control all-reduce per
step; with fixedcap enabled they add the per-rank row count to it and set ``EPContext.fc_rows`` to the
global maximum before the forward pass, so no MoE layer needs its own agreement. When ``fc_rows`` is
not set (for example a caller that drives the layers directly) each layer agrees on C with one
all-reduce and one host read, which is counted in ``ctx.sync_count``. When the agreed row count exceeds
``max_tokens`` (prefill) every rank takes the existing path with the same replica chooser; the decision
depends only on the agreed value, so ranks never disagree.

Numerics. Expert outputs are computed in the model dtype as before and weighted in fp32. The source
sums fp32 partials over destinations in rank order, so only the grouping of the fp32 sum differs from
the existing path (per destination, then over destinations, instead of in top-k order). With
``combine_dtype="model"`` the partials travel in the model dtype (half the return bytes, one extra
rounding per partial).

Capture safety. With ``ctx.fc_rows`` set, the path has static shapes, no host synchronization and no
data-dependent Python control flow, so a decode MoE layer can be captured in a CUDA graph. The step
counter used by ``lookup`` and ``round_robin`` is a Python int in eager mode; for graph replay pass a
device tensor in ``ctx.fc_step`` (the runner updates it in place between replays).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .dispatch import TorchDispatcher
from .placement import Placement
from .replica_lookup import DeviceLookup
from .whole_expert import WholeDevice

EXECS = ("ep", "fixedcap")
COUNT_FREE = ("primary", "hash", "round_robin", "local", "lookup", "whole_uniform")
EXTRA_POLICIES = ("lookup", "whole_uniform")  # count-free choosers not implemented by TorchDispatcher
COMPUTES = ("dense", "fold", "grouped")
ROUNDING = ("exact", "pow2")


@dataclass
class FixedCapConfig:
    """Opt-in settings (arm field ``fixedcap``; public ``MoEConfig.fixedcap_*``).

    max_tokens     largest agreed per-rank row count served by fixedcap; above it (prefill) every rank
                   uses the existing path with the same replica chooser.
    round          capacity rounding: "exact" (C = agreed rows) or "pow2" (fewer distinct shapes, for
                   CUDA graphs and allocator reuse; at most 2x padding).
    compute        "dense": one GEMM over all local slots for every received row, then a batched down
                   projection and an fp32 gate-weighted reduction (static shapes, computes every slot
                   for every row: cheap while decode is weight-bandwidth bound). "grouped": rows sorted
                   by slot and ``torch._grouped_mm`` with device offsets (compute proportional to real
                   assignments; CUDA bf16 only, falls back to dense when unavailable). "fold": like dense,
                   but the gate-weighted activations of all slots go through one GEMM against the
                   concatenated down projections (cached copy, +1/3 slot memory), so the sum over slots
                   happens inside the GEMM and no [slots, rows, hidden] intermediate exists.
    combine_dtype  dtype of returned partial sums: "float32" (default) or "model".
    stats          record per-call load statistics (device side, copied to host without a sync).
    phases         phase count of the ``lookup`` table.
    graph          CUDA only: capture each layer call once per capacity C in a CUDA graph and replay it (one launch
                   instead of about fifty). Statistics stay on. Not used while profiling, recording routes or
                   accumulating counts (identical on all ranks, since capture runs collectives). Pair with
                   round="pow2" to bound the number of graphs per layer.
    """
    max_tokens: int = 64
    round: str = "exact"
    compute: str = "dense"
    combine_dtype: str = "float32"
    stats: bool = True
    phases: int = 8
    graph: bool = False

    def __post_init__(self):
        if not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("fixedcap max_tokens must be an integer >= 1")
        if self.round not in ROUNDING:
            raise ValueError(f"fixedcap round must be one of {ROUNDING}")
        if self.compute not in COMPUTES:
            raise ValueError(f"fixedcap compute must be one of {COMPUTES}")
        if self.combine_dtype not in ("float32", "model"):
            raise ValueError("fixedcap combine_dtype must be 'float32' or 'model'")
        if self.phases < 1:
            raise ValueError("fixedcap phases must be >= 1")

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        if isinstance(d, cls):
            return d
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown fixedcap option(s): {sorted(unknown)}")
        return cls(**d)

    def to_dict(self):
        return asdict(self)


def _count(idx, n: int, weights=None):
    """bincount with a fixed output size and no host synchronization (CUDA-graph capturable).

    torch.bincount on CUDA reads the maximum index to size its result, which synchronizes with the host.
    Indices must lie in [0, n). Integer counts unless weights are given (then float32).
    """
    idx = idx.reshape(-1).long()
    if weights is None:
        return torch.zeros(n, dtype=torch.long, device=idx.device).index_add_(0, idx, torch.ones_like(idx))
    return torch.zeros(n, dtype=torch.float32, device=idx.device).index_add_(0, idx, weights.reshape(-1).to(torch.float32))


def check_policy(execution: str, policy: str):
    if execution not in EXECS:
        raise ValueError(f"exec must be one of {EXECS}, got {execution!r}")
    if execution == "fixedcap" and policy not in COUNT_FREE:
        raise ValueError(f"fixedcap needs a count-free replica policy ({', '.join(COUNT_FREE)}), got {policy!r}")


def make_dispatcher(p: Placement, device, rank: int, policy: str = "primary", info: str = "global", rounds: int = 8,
                    sparse_threshold: int = 0, phases: int = 8):
    """Replica chooser for a placement. V1 policy names return the unchanged ``TorchDispatcher``."""
    if policy == "lookup":
        return DeviceLookup(p, rank, device, phases)
    if policy == "whole_uniform":
        return WholeDevice(p, device)
    return TorchDispatcher(p, device, policy=policy, info=info, rounds=rounds, sparse_threshold=sparse_threshold)


# ------------------------------------------------------------------------------------------------
# statistics copied to host without a sync
# ------------------------------------------------------------------------------------------------

class _HostStats:
    """Device stats vector copied into a (pinned) host buffer with a recorded event. Reading waits for
    that event only, which by the time stats are drained has normally completed."""
    __slots__ = ("buf", "ev")

    def __init__(self, vec):
        if vec.is_cuda:
            self.buf = torch.empty(vec.shape, dtype=vec.dtype, pin_memory=True)
            self.buf.copy_(vec, non_blocking=True)
            self.ev = torch.cuda.Event()
            self.ev.record()
        else:
            self.buf, self.ev = vec, None

    def get(self):
        if self.ev is not None:
            self.ev.synchronize()
            self.ev = None
        return self.buf


class LazyStat:
    """A stats value that materializes on first use (``int()``, or ``ef_value()`` in ``read_stats``).

    The host vector is [tokens, sent_remote, rows received from this rank, bincount of slot + 1]; received
    totals are derived on the host so the device computes as little as possible."""
    __slots__ = ("h", "name")

    def __init__(self, h: _HostStats, name: str):
        self.h, self.name = h, name

    def ef_value(self):
        b = self.h.get().tolist()
        sc = b[4:]
        if self.name == "slot_counts":
            return sc
        if self.name == "recv":
            return sum(sc)
        if self.name == "recv_remote":
            return sum(sc) - b[2]
        return b[{"tokens": 0, "sent_remote": 1}[self.name]]

    def __int__(self):
        return int(self.ef_value())

    __index__ = __int__

    def __float__(self):
        return float(self.ef_value())

    def __repr__(self):
        return f"LazyStat({self.ef_value()!r})"


# ------------------------------------------------------------------------------------------------
# layer forward
# ------------------------------------------------------------------------------------------------

def agree_rows(m, n_rows: int) -> int:
    """Global per-rank row bound for this step: ``ctx.fc_rows`` when the serving loop set it, else one
    all-reduce (MAX) plus a host read, counted as a sync."""
    ctx = m.ctx
    g = ctx.fc_rows
    if g is not None:
        if n_rows > g:
            raise RuntimeError(f"fixedcap: rank {ctx.rank} has {n_rows} rows but ctx.fc_rows={g}; the serving loop "
                               "must set fc_rows to the maximum over ranks")
        return int(g)
    if ctx.world == 1:
        return n_rows
    dev = ctx.device if dist.get_backend(ctx.group) == "nccl" else torch.device("cpu")
    t = torch.tensor([n_rows], dtype=torch.long, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=ctx.group)
    if ctx.profile_detail:
        ctx.sync_count += 1
    m._fc_agreed_syncs = getattr(m, "_fc_agreed_syncs", 0) + 1
    return int(t.item())


def capacity(cfg: FixedCapConfig, rows: int) -> int:
    if cfg.round == "pow2" and rows > 1:
        return 1 << math.ceil(math.log2(rows))
    return rows


def row_layout(H: int, elem: int, k: int):
    """int32 words per row: hidden (HW words of raw model-dtype bits), k fp32 weights, k slot+1 ids."""
    HW = (H * elem + 3) // 4
    return HW, HW + 2 * k


def pack(x, valid, dst, slot, topw, C: int, R: int, base=None):
    """Fixed-size dispatch buffer [R, C, RW] int32 for this rank's T <= C tokens.

    Row (d, t) carries token t's hidden state for every destination d (the buffer is sent whole
    anyway) and, in columns j, the slot + 1 and fp32 gate weight of top-k choice j when it went to d.
    Unused columns and padding rows stay zero, which selects no expert."""
    T, H = x.shape
    k = topw.shape[1]
    HW, RW = row_layout(H, x.element_size(), k)
    buf = torch.zeros(R, C, RW, dtype=torch.int32, device=x.device)
    if T:
        xs = x if valid is None else torch.where(valid[:, None], x, torch.zeros((), dtype=x.dtype, device=x.device))
        xs = xs.contiguous()
        if (H * x.element_size()) % 4:
            xs = F.pad(xs.view(torch.uint8), (0, 4 - (H * x.element_size()) % 4))
        buf[:, :T, :HW] = xs.view(torch.int32)
        if base is None:
            base = row_base(T, k, RW, HW, x.device)
        lin = dst.long() * (C * RW) + base  # flat word index of column j in row (dst, t)
        s1 = slot.to(torch.int32) + 1
        w = topw.reshape(-1).float()
        if valid is not None:
            vr = valid.repeat_interleave(k)
            s1 = torch.where(vr, s1, torch.zeros_like(s1))
            w = torch.where(vr, w, torch.zeros_like(w))
        flat = buf.view(-1)
        flat.scatter_(0, lin, w.view(torch.int32))  # indices are unique: one cell per (token, choice)
        flat.scatter_(0, lin + k, s1)
    return buf


def row_base(T: int, k: int, RW: int, HW: int, device):
    """Flat word offset of (token t, choice j) inside destination block 0: t * RW + HW + j."""
    tok = torch.arange(T, device=device).repeat_interleave(k)
    return tok * RW + HW + torch.arange(k, device=device).repeat(T)


def _indices(m, N: int, k: int, x):
    """(token index per assignment, pack row base) for N rows, cached per shape on the layer. Not cached while a
    CUDA graph is being captured (graph-private memory must not outlive its graph in a cache)."""
    HW, RW = row_layout(x.shape[1], x.element_size(), k)
    key = (N, k, RW, x.device)
    cache = m.__dict__.setdefault("_fc_idx", {})
    if key in cache:
        return cache[key]
    v = (torch.arange(N, device=x.device).repeat_interleave(k), row_base(N, k, RW, HW, x.device))
    if not (x.is_cuda and torch.cuda.is_current_stream_capturing()):
        cache[key] = v
    return v


def _elem(dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def unpack(rows, H: int, dtype, k: int):
    """rows [P, RW] int32 -> (x [P, H] model dtype, w [P, k] fp32, s1 [P, k] int32 slot + 1)."""
    HW = (H * _elem(dtype) + 3) // 4
    xr = rows[:, :HW]
    try:  # strided views, no copies (GEMMs accept a row stride larger than the width)
        x = xr.view(dtype)[:, :H]
    except RuntimeError:
        x = xr.contiguous().view(dtype)[:, :H]
    w = rows[:, HW:HW + k].view(torch.float32)
    s1 = rows[:, HW + k:HW + 2 * k]
    return x, w, s1


def expert_dense(m, x, w, s1):
    """Partial sums [P, H] fp32: sum over j of w[p, j] * expert_{slot(p, j)}(x[p]), every slot computed
    for every row (static shapes). Unselected (row, slot) pairs are masked with ``where`` so a non-finite
    output of an unselected expert cannot reach any row."""
    P, H = x.shape
    S, I = m.S, m.I
    Wt = torch.zeros(P, S + 1, dtype=torch.float32, device=x.device).scatter_(1, s1.long(), w)[:, 1:]
    sel = torch.zeros(P, S + 1, dtype=torch.bool, device=x.device).scatter_(1, s1.long(), True)[:, 1:]
    gu = F.linear(x, m.w13.reshape(S * 2 * I, H)).view(P, S, 2 * I)
    act = F.silu(gu[..., :I]) * gu[..., I:]
    y = torch.bmm(act.transpose(0, 1), m.w2.transpose(1, 2))  # [S, P, H]
    yw = torch.where(sel.t()[..., None], y.float(), torch.zeros((), dtype=torch.float32, device=x.device))
    return (yw * Wt.t()[..., None]).sum(0)


def w2_concat(m):
    """Down-projection weights of all local slots side by side, [H, S * I] (a copy, +1/3 of the slot memory),
    cached until the next placement install (``set_placement``, which every migration commit calls after copying
    weights) or until the weight tensor is replaced."""
    key = (m.w2.data_ptr(), m._fc_version)
    c = m.__dict__.get("_fc_w2cat")
    if c is None or c[0] != key:
        S, H, I = m.w2.shape
        c = (key, m.w2.permute(1, 0, 2).reshape(H, S * I).contiguous())
        m.__dict__["_fc_w2cat"] = c
    return c[1]


def expert_fold(m, x, w, s1):
    """Two dense GEMMs: up projection over all slots, then the gate-weighted activations of all slots against the
    concatenated down projections, so the sum over a row's slots happens inside the GEMM (fp32 accumulation)
    and no [S, P, H] intermediate exists. Numerics differ from the default path by bf16 rounding: the
    weighted activation and the per-destination sum are each rounded once to the model dtype."""
    P, H = x.shape
    S, I = m.S, m.I
    Wt = torch.zeros(P, S + 1, dtype=torch.float32, device=x.device).scatter_(1, s1.long(), w)[:, 1:]
    gu = F.linear(x, m.w13.reshape(S * 2 * I, H)).view(P, S, 2 * I)
    act = F.silu(gu[..., :I]) * gu[..., I:]
    a = torch.where((Wt != 0)[..., None], act.float() * Wt[..., None], torch.zeros((), dtype=torch.float32, device=x.device))
    return F.linear(a.to(x.dtype).reshape(P, S * I), w2_concat(m)).float()


def expert_grouped(m, x, w, s1):
    """Compact variant: (row, choice) pairs sorted by slot, grouped GEMMs with device-side offsets."""
    P, H = x.shape
    S, I = m.S, m.I
    k = s1.shape[1]
    key = torch.where(s1 > 0, s1 - 1, torch.full_like(s1, S)).reshape(-1).long()
    order = torch.argsort(key, stable=True)
    offs = _count(key, S + 1)[:S].cumsum(0).to(torch.int32)
    xs = x[order // k].contiguous()
    gm = torch._grouped_mm
    gu = gm(xs, m.w13.transpose(1, 2), offs=offs)
    ys = gm(F.silu(gu[:, :I]) * gu[:, I:], m.w2.transpose(1, 2), offs=offs)
    ok = (key[order] < S)[:, None]
    contrib = torch.where(ok, ys.float() * w.reshape(-1)[order][:, None], torch.zeros((), dtype=torch.float32, device=x.device))
    back = torch.empty_like(contrib)
    back[order] = contrib
    return back.view(P, k, H).sum(1)


def _grouped_ok(m, x):
    if getattr(m, "_fc_grouped_ok", None) is False:
        return False
    return x.is_cuda and x.dtype == torch.bfloat16 and hasattr(torch, "_grouped_mm")


def _body(m, x, valid, C: int, step, tm):
    """The fixedcap layer on rows x [N, H] (N <= C) with an optional [N] validity mask. Static shapes, no host
    sync, no data-dependent Python control flow. Returns (out [N, H], stats vector or None, topi, dst, how)."""
    ctx, cfg = m.ctx, m.fc
    N, H = x.shape
    R, S, k = ctx.world, m.S, m.top_k
    tm.mark("start")
    topw, topi = m.route(x)
    tm.mark("router")
    ids = topi.reshape(-1)
    if m.count_acc is not None:
        if valid is None:
            m.count_acc += _count(ids, m.E)
        else:
            m.count_acc += _count(ids, m.E, valid.repeat_interleave(k)).long()
    tm.mark("info")
    tok, base = _indices(m, N, k, x)
    dst, slot, _ = m.disp.choose(ids, ctx.rank, step, None, token_index=tok)
    tm.mark("decide")
    send = pack(x, valid, dst, slot, topw, C, R, base)
    tm.mark("pack")
    tm.mark("a2a_counts")  # no count exchange: zero-length, kept so phase tables stay comparable
    if R > 1:
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ctx.group)
    else:
        recv = send
    tm.mark("a2a_dispatch")
    P = R * C
    xr, wr, s1 = unpack(recv.view(P, -1), H, x.dtype, k)
    tm.sub("recv_perm", "compute")
    how = "dense"
    if cfg.compute == "grouped" and _grouped_ok(m, xr):
        try:
            part = expert_grouped(m, xr, wr, s1)
            how = "grouped"
        except (RuntimeError, TypeError, NotImplementedError):
            m._fc_grouped_ok = False
            part = expert_dense(m, xr, wr, s1)
    elif cfg.compute == "fold":
        part, how = expert_fold(m, xr, wr, s1), "fold"
    else:
        part = expert_dense(m, xr, wr, s1)
    cd = torch.float32 if cfg.combine_dtype == "float32" else x.dtype
    ret = part.to(cd).view(R, C, H)
    tm.mark("compute")
    if R > 1:
        back = torch.empty_like(ret)
        dist.all_to_all_single(back, ret, group=ctx.group)
    else:
        back = ret
    tm.mark("a2a_combine")
    out = back[:, :N].float().sum(0).to(x.dtype)
    tm.mark("combine")
    vec = None
    if cfg.stats:
        # device vector [tokens, sent_remote, own-rank rows received, slot counts (index 0 = unused)]; totals on host
        sc = _count(s1, S + 1)
        own = (s1[ctx.rank * C:(ctx.rank + 1) * C] > 0).sum()
        remote = dst != ctx.rank
        sent_remote = (remote if valid is None else remote & valid.repeat_interleave(k)).sum()
        ntok = valid.sum() if valid is not None else torch.full((), N, dtype=torch.long, device=x.device)
        vec = torch.cat([torch.stack([ntok, sent_remote, own]), sc])
    return out, vec, topi, dst, how


def _graph_ok(m, x) -> bool:
    """Per-layer CUDA graph replay (opt-in ``graph=True``). Every condition is identical on all ranks (config,
    profiling switches, route recording, count accumulation), because capture runs collectives: ranks must
    capture, or not, together. The validity mask is an input of the graph, so it does not enter here."""
    ctx = m.ctx
    return bool(m.fc.graph and x.is_cuda and not (ctx.profile or ctx.profile_detail or ctx.record_routes or ctx.nvtx
                                                  or ctx.profile_kernels) and m.count_acc is None
                and ctx.fc_step is None and not torch.cuda.is_current_stream_capturing())


class _Graph:
    """One captured fixedcap layer call for capacity C, with its static inputs and outputs."""

    def __init__(self, m, C: int, H: int, dtype, dev):
        from .ep import Timer
        ctx = m.ctx
        self.disp, self.fc = m.disp, m.fc  # kept alive: the graph reads their tables
        self.x = torch.zeros(C, H, dtype=dtype, device=dev)
        self.valid = torch.zeros(C, dtype=torch.bool, device=dev)
        self.step = torch.zeros((), dtype=torch.long, device=dev)

        def run():
            return _body(m, self.x, self.valid, C, self.step, Timer(ctx, m.layer))
        s = torch.cuda.Stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):  # warm-up outside capture: index caches, allocator, communicator (collective)
            run()
        torch.cuda.current_stream(dev).wait_stream(s)
        pool = ctx.__dict__.get("_fc_pool")
        if pool is None:
            pool = ctx.__dict__["_fc_pool"] = torch.cuda.graph_pool_handle()  # shared by all layers and capacities
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, pool=pool, capture_error_mode="thread_local"):
            self.out, self.vec, _, _, self.how = run()
        self.w2cat = m.__dict__.get("_fc_w2cat")  # fold weights read by the graph

    def __call__(self, x, valid, step: int):
        N = x.shape[0]
        self.x[:N].copy_(x)
        if valid is None:
            self.valid[:N].fill_(True)
        else:
            self.valid[:N].copy_(valid)
        self.valid[N:].fill_(False)
        self.step.fill_(step)
        self.g.replay()
        return self.out[:N].clone(), self.vec


def _graph_call(m, x, valid, C: int):
    gs = m.__dict__.setdefault("_fc_graphs", {})
    g = gs.get(C)
    if g is None or g.disp is not m.disp or g.fc is not m.fc:
        if g is not None:
            torch.cuda.synchronize()  # release the stale graph only after its last replay finished
            del gs[C], g
        g = gs[C] = _Graph(m, C, x.shape[1], x.dtype, x.device)
    out, vec = g(x, valid, m.ctx.step)
    return out, vec, g.how


def forward(m, hidden):
    """fixedcap forward of EPMoE ``m``. Returns None when every rank must take the existing path."""
    from .ep import Timer
    ctx, cfg = m.ctx, m.fc
    shape = hidden.shape
    H = shape[-1]
    x = hidden.reshape(-1, H)
    N = x.shape[0]
    rows = agree_rows(m, N)
    if rows > cfg.max_tokens:
        m.fc_fallbacks += 1
        return None
    if m.disp.p is not m.placement or m._fc_version != m.placement.version:
        m.set_placement(m.placement)  # tables are stale: rebuild before use
    S, k = m.S, m.top_k
    valid = ctx.valid
    tm = Timer(ctx, m.layer)
    if rows == 0:  # every rank is empty this step: no collectives anywhere
        m.stats.append(dict(layer=m.layer, step=ctx.step, tokens=0, recv=0, sent_remote=0, recv_remote=0,
                            slot_counts=[0] * S, timer=tm, exec="fixedcap", cap=0))
        return torch.zeros_like(hidden)
    C = capacity(cfg, rows)
    topi = dst = None
    if _graph_ok(m, x):
        out, vec, how = _graph_call(m, x, valid, C)
    else:
        step = ctx.fc_step if ctx.fc_step is not None else ctx.step
        out, vec, topi, dst, how = _body(m, x, valid, C, step, tm)
    st = dict(layer=m.layer, step=ctx.step, timer=tm, exec="fixedcap", cap=C, fc_compute=how)
    if vec is not None:
        h = _HostStats(vec)
        st.update(tokens=LazyStat(h, "tokens"), recv=LazyStat(h, "recv"), sent_remote=LazyStat(h, "sent_remote"),
                  recv_remote=LazyStat(h, "recv_remote"), slot_counts=LazyStat(h, "slot_counts"))
    else:
        st.update(tokens=N, recv=0, sent_remote=0, recv_remote=0, slot_counts=[0] * S)
    if ctx.record_routes and topi is not None:  # same content as the existing path: real tokens only (this indexing syncs)
        ti, td = topi.detach(), dst.detach().view(N, k)
        if valid is not None:
            ti, td = ti[valid], td[valid]
        st["topk"] = ti.to("cpu", non_blocking=True)
        st["dst"] = td.to("cpu", non_blocking=True)
    m.stats.append(st)
    return out.view(shape)
