"""Expert placement: which logical experts occupy which slots on which ranks.

A placement for one MoE layer is an integer array ``slots[R, S]`` holding a logical expert ID
per slot, or -1 for an empty slot. Every logical expert has at least one replica and no rank
holds two copies of the same expert. Placements never change router choices: they only decide
where identical copies of an expert's weights live.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Placement:
    slots: np.ndarray  # [R, S] int64, -1 = empty
    num_experts: int
    version: int = 0
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        self.slots = np.asarray(self.slots, dtype=np.int64)
        self.validate()

    @property
    def R(self) -> int:
        return self.slots.shape[0]

    @property
    def S(self) -> int:
        return self.slots.shape[1]

    def validate(self):
        E = self.num_experts
        s = self.slots
        if s.ndim != 2:
            raise ValueError("slots must be [R, S]")
        if ((s < -1) | (s >= E)).any():
            raise ValueError("expert id out of range")
        present = np.zeros(E, bool)
        present[s[s >= 0]] = True
        if not present.all():
            raise ValueError(f"experts without replica: {np.flatnonzero(~present)[:8]}")
        for r in range(self.R):
            row = s[r][s[r] >= 0]
            if len(np.unique(row)) != len(row):
                raise ValueError(f"rank {r} holds a duplicate expert")

    # Derived tables -------------------------------------------------------------------------
    def replica_table(self):
        """Return (rep_rank[E, M], rep_slot[E, M], n_rep[E]) padded with -1.

        Replicas are listed in rank order. Replica 0 is the lowest-rank copy (the primary).
        """
        if "rep" not in self._cache:
            E = self.num_experts
            n = np.zeros(E, np.int64)
            pairs = [[] for _ in range(E)]
            for r in range(self.R):
                for j in range(self.S):
                    e = self.slots[r, j]
                    if e >= 0:
                        pairs[e].append((r, j))
                        n[e] += 1
            M = int(n.max())
            rr = -np.ones((E, M), np.int64)
            rs = -np.ones((E, M), np.int64)
            for e in range(E):
                for i, (r, j) in enumerate(sorted(pairs[e])):
                    rr[e, i], rs[e, i] = r, j
            self._cache["rep"] = (rr, rs, n)
        return self._cache["rep"]

    def holds(self) -> np.ndarray:
        """Boolean [E, R]: rank r holds a copy of expert e."""
        if "holds" not in self._cache:
            h = np.zeros((self.num_experts, self.R), bool)
            for r in range(self.R):
                row = self.slots[r]
                h[row[row >= 0], r] = True
            self._cache["holds"] = h
        return self._cache["holds"]

    def copies(self) -> set:
        return {(int(e), r) for r in range(self.R) for e in self.slots[r] if e >= 0}

    def key(self) -> bytes:
        return self.slots.tobytes()

    def with_version(self, v: int) -> "Placement":
        return Placement(self.slots.copy(), self.num_experts, v)


def new_copies(old: Placement, new: Placement) -> list:
    """Expert copies (expert, rank) that ``new`` needs and ``old`` lacks. Each needs a weight transfer."""
    return sorted(new.copies() - old.copies())


def slot_moves(old: Placement, new: Placement) -> list:
    """Per-slot transfers (rank, slot, expert, source_rank) to turn ``old`` into ``new``.

    Slots whose expert is unchanged need nothing. A slot that receives an expert already present
    on the same rank in another slot is a local copy (source_rank == rank).
    """
    holds = old.holds()
    moves = []
    for r in range(new.R):
        for j in range(new.S):
            e = int(new.slots[r, j])
            if e < 0 or e == old.slots[r, j]:
                continue
            src_ranks = np.flatnonzero(holds[e])
            if r in src_ranks:
                src = r
            else:
                # deterministic: nearest rank holding a copy, by ring distance then id
                src = int(min(src_ranks, key=lambda s: ((s - r) % new.R, s)))
            moves.append((r, j, e, src))
    return moves


def align_slots(old: Placement, new: Placement) -> Placement:
    """Permute slots within each rank of ``new`` so that unchanged experts keep their slot.

    Avoids needless intra-rank copies. Same idea as vLLM's preserve_intragpu_slots.
    """
    out = new.slots.copy()
    for r in range(new.R):
        want = [int(e) for e in new.slots[r]]
        row = [-2] * new.S
        rest = []
        for e in want:
            if e >= 0 and e in old.slots[r] and row[int(np.flatnonzero(old.slots[r] == e)[0])] == -2:
                row[int(np.flatnonzero(old.slots[r] == e)[0])] = e
            else:
                rest.append(e)
        free = [j for j in range(new.S) if row[j] == -2]
        for j, e in zip(free, rest):
            row[j] = e
        out[r] = row
    return Placement(out, new.num_experts, new.version)


# Constructors ------------------------------------------------------------------------------------

def slots_per_rank(E: int, R: int, extra: int) -> int:
    """Equal slots per rank for E experts plus ``extra`` replica slots in total. extra must fit equally."""
    total = E + extra
    if total % R:
        raise ValueError(f"E+extra={total} not divisible by R={R}")
    return total // R


def feasible_extra(E: int, R: int, target_fraction: float) -> int:
    """Largest extra-slot count <= target that keeps equal slots per rank. Never inflates."""
    want = int(round(E * target_fraction))
    extra = want - ((E + want) % R)
    return max(0, extra)


def uniform(E: int, R: int, extra: int = 0) -> Placement:
    """Contiguous blocks of experts per rank. Each rank fills its extra slots with copies of the
    preceding rank's experts in ID order (load-oblivious static reference)."""
    S = slots_per_rank(E, R, extra)
    slots = -np.ones((R, S), np.int64)
    owner = np.array([min(e * R // E, R - 1) for e in range(E)]) if E >= R else np.arange(E) % R
    for r in range(R):
        mine = np.flatnonzero(owner == r)
        slots[r, :len(mine)] = mine
    for r in range(R):
        free = np.flatnonzero(slots[r] < 0)
        cands = sorted((e for e in range(E) if e not in slots[r]), key=lambda e: ((r - owner[e]) % R, e))
        if len(cands) < len(free):
            raise ValueError("cannot place extra replica")
        slots[r, free] = cands[:len(free)]
    return Placement(slots, E)


def replica_counts(load: np.ndarray, total_slots: int, max_count: int | None = None) -> np.ndarray:
    """Greedy replica counts: start at one, give each extra slot to the expert with highest load per copy,
    never exceeding ``max_count`` copies (the rank count). Ties break toward the lower expert ID."""
    E = len(load)
    cnt = np.ones(E, np.int64)
    load = np.asarray(load, float)
    cap = max_count or total_slots
    if E * cap < total_slots:
        raise ValueError("not enough distinct (expert, rank) pairs for the slots")
    for _ in range(total_slots - E):
        score = np.where(cnt < cap, load / cnt - 1e-12 * np.arange(E), -np.inf)
        cnt[int(np.argmax(score))] += 1
    return cnt


def pack(load: np.ndarray, cnt: np.ndarray, R: int, S: int) -> Placement:
    """Longest-processing-time packing of replica units (load/count each) onto ranks with
    capacity S and no duplicate expert per rank."""
    E = len(load)
    if cnt.max() > R:
        raise ValueError("more replicas than ranks")
    units = sorted(((load[e] / cnt[e], e) for e in range(E) for _ in range(cnt[e])), key=lambda u: (-u[0], u[1]))
    rl = np.zeros(R)
    fill = np.zeros(R, np.int64)
    slots = -np.ones((R, S), np.int64)
    for w, e in units:
        ok = [r for r in range(R) if fill[r] < S and e not in slots[r, :fill[r]]]
        if not ok:
            raise ValueError("packing failed")
        r = min(ok, key=lambda r: (rl[r], fill[r], r))
        slots[r, fill[r]] = e
        fill[r] += 1
        rl[r] += w
    return Placement(slots, E)


def greedy_replicate(load, R: int, extra: int = 0) -> Placement:
    """Load-balanced replication: replica counts by load, then LPT packing. EPLB-like, own implementation."""
    load = np.asarray(load, float) + 1e-9
    E = len(load)
    S = slots_per_rank(E, R, extra)
    return pack(load, replica_counts(load, R * S, R), R, S)


def peak_only(load_steps: np.ndarray, R: int, extra: int = 0) -> Placement:
    """Placement fitted to the single busiest step (peak-load-only baseline). load_steps is [T, E]."""
    load_steps = np.asarray(load_steps, float)
    t = int(np.argmax(load_steps.max(1)))
    return greedy_replicate(load_steps[t], R, extra)


def eplb(load, R: int, extra: int = 0) -> tuple[Placement, str]:
    """DeepSeek EPLB via vLLM's vendored DefaultEplbPolicy when importable, else own reimplementation.

    Returns (placement, label). The label states which implementation ran.
    """
    load = np.asarray(load, float)
    E = len(load)
    S = slots_per_rank(E, R, extra)
    try:
        from vllm.distributed.eplb.policy.default import DefaultEplbPolicy  # type: ignore
        pol = DefaultEplbPolicy()
        fn = pol.rebalance_experts_hierarchical
        out = fn(load[None, :].astype(np.float32), R * S, 1, 1, R)
        if isinstance(out, tuple):
            out = out[0]
        phy2log = np.asarray(out.cpu() if hasattr(out, "cpu") else out)[0]
        label = "vllm.DefaultEplbPolicy"
    except Exception:
        phy2log = _eplb_equivalent(load, R * S, R)
        label = "eplb-equivalent (own)"
    slots = np.asarray(phy2log, np.int64).reshape(R, S)
    slots, repaired = _repair_duplicates(slots, load)
    if repaired:
        label += f" (+{repaired} same-rank duplicate swaps)"
    return Placement(slots, E), label


def _repair_duplicates(slots, load):
    """Swap away same-rank duplicate copies, choosing the partner slot with the closest load."""
    slots = slots.copy()
    R, S = slots.shape
    fixed = 0
    for r in range(R):
        for j in range(S):
            e = slots[r, j]
            if e < 0 or np.sum(slots[r] == e) < 2:
                continue
            best = None
            for r2 in range(R):
                if r2 == r or e in slots[r2]:
                    continue
                for j2 in range(S):
                    v = slots[r2, j2]
                    if v in slots[r]:
                        continue
                    d = abs(load[v] - load[e]) if v >= 0 else load[e]
                    if best is None or d < best[0]:
                        best = (d, r2, j2)
            if best is None:
                raise ValueError("cannot repair duplicate placement")
            _, r2, j2 = best
            slots[r, j], slots[r2, j2] = slots[r2, j2], slots[r, j]
            fixed += 1
    return slots, fixed


def _eplb_equivalent(load, num_phy, R):
    """Non-hierarchical DeepSeek EPLB: replicate by max load/count, then balanced packing of
    replicas into R packs of equal size (EPLB permits duplicate experts on a rank; we forbid it
    and repair by swapping, which keeps loads close)."""
    E = len(load)
    S = num_phy // R
    cnt = replica_counts(load, num_phy, R)
    return pack(load, cnt, R, S).slots.ravel()


# Candidate generation for the slow path ----------------------------------------------------------

def rank_loads(p: Placement, counts) -> np.ndarray:
    """Predicted per-rank assignment loads if each expert's demand splits by water-filling over its
    replicas, processing experts from busiest to quietest. Integer-free estimate used for planning."""
    counts = np.asarray(counts, float)
    rr, _, n = p.replica_table()
    L = np.zeros(p.R)
    single = n == 1
    np.add.at(L, rr[single, 0], counts[single])
    for e in np.argsort(-counts, kind="stable"):
        if n[e] == 1 or counts[e] == 0:
            continue
        ranks = rr[e, :n[e]]
        L[ranks] += _waterfill_float(L[ranks], counts[e])
    return L


def _waterfill_float(l, c):
    order = np.argsort(l, kind="stable")
    ls = l[order]
    k = len(ls)
    best = 0
    for j in range(k):
        level = (c + ls[:j + 1].sum()) / (j + 1)
        if level >= ls[j]:
            best = j
    level = (c + ls[:best + 1].sum()) / (best + 1)
    a = np.zeros(k)
    a[:best + 1] = np.maximum(0, level - ls[:best + 1])
    out = np.zeros(k)
    out[order] = a
    return out


def candidates(cur: Placement, load, max_moves: int = 4, extra_slots: int | None = None) -> list:
    """Bounded candidate set: incumbent, full greedy repack, single replica moves and sparse
    replica replacements from busiest to least busy ranks, and pairwise swaps. All keep slot counts."""
    load = np.asarray(load, float)
    E, R, S = cur.num_experts, cur.R, cur.S
    out = {cur.key(): cur}

    def add(p):
        if p is not None and p.key() not in out:
            out[p.key()] = p

    try:
        add(align_slots(cur, greedy_replicate(load, R, R * S - E)))
    except ValueError:
        pass
    L = rank_loads(cur, load)
    _, _, n = cur.replica_table()
    hot = list(np.argsort(-load / n, kind="stable"))
    busy = list(np.argsort(-L, kind="stable"))
    quiet = list(np.argsort(L, kind="stable"))
    # sparse replacement: overwrite a slot holding the least useful duplicate with a hot expert
    s = cur.slots.copy()
    moves = 0
    for e in hot:
        if moves >= max_moves:
            break
        for r in quiet:
            if e in s[r]:
                continue
            # victim: duplicated expert on r with lowest load per copy
            nn = np.bincount(s[s >= 0], minlength=E)
            vict = [(load[v] / nn[v], j) for j, v in enumerate(s[r]) if v >= 0 and nn[v] > 1 and v != e]
            if not vict:
                continue
            _, j = min(vict)
            s2 = s.copy()
            s2[r, j] = e
            try:
                p = Placement(s2, E)
            except ValueError:
                continue
            add(p)
            s = s2
            moves += 1
            break
    # single replica move from busiest to quietest rank
    for rb in busy[:2]:
        for rq in quiet[:2]:
            if rb == rq:
                continue
            for j in range(S):
                e = cur.slots[rb, j]
                if e < 0 or e in cur.slots[rq]:
                    continue
                if n[e] > 1:
                    for jq in range(S):
                        v = cur.slots[rq, jq]
                        nn = np.bincount(cur.slots[cur.slots >= 0], minlength=E)
                        if v >= 0 and nn[v] > 1 and v not in cur.slots[rb]:
                            s2 = cur.slots.copy()
                            s2[rq, jq] = e
                            s2[rb, j] = v
                            try:
                                add(Placement(s2, E))
                            except ValueError:
                                pass
                            break
                    break
    # pairwise swap of the hottest expert on the busiest rank with the coldest on the quietest
    rb, rq = busy[0], quiet[0]
    if rb != rq:
        hb = [j for j in np.argsort(-load[np.maximum(cur.slots[rb], 0)]) if cur.slots[rb, j] >= 0]
        cq = [j for j in np.argsort(load[np.maximum(cur.slots[rq], 0)]) if cur.slots[rq, j] >= 0]
        for jb in hb[:2]:
            for jq in cq[:2]:
                a, b = cur.slots[rb, jb], cur.slots[rq, jq]
                if a in cur.slots[rq] or b in cur.slots[rb]:
                    continue
                s2 = cur.slots.copy()
                s2[rb, jb], s2[rq, jq] = b, a
                try:
                    add(Placement(s2, E))
                except ValueError:
                    pass
    return list(out.values())


# Exact optimum for tiny instances ---------------------------------------------------------------

def min_max_load(p: Placement, counts) -> float:
    """Exact minimum over fractional dispatch of the maximum rank load (bisection on a flow check)."""
    counts = np.asarray(counts, float)
    holds = p.holds()
    lo, hi = counts.sum() / p.R, counts.sum()
    for _ in range(60):
        mid = (lo + hi) / 2
        if _feasible(holds, counts, mid):
            hi = mid
        else:
            lo = mid
    return hi


def _feasible(holds, counts, cap):
    # max-flow: source->expert (counts), expert->rank (inf if held), rank->sink (cap). Tiny: Edmonds-Karp.
    E, R = holds.shape
    n = E + R + 2
    s, t = n - 2, n - 1
    C = np.zeros((n, n))
    C[s, :E] = counts
    C[:E, E:E + R] = np.where(holds, 1e18, 0)
    C[E:E + R, t] = cap
    flow = 0.0
    while True:
        par = -np.ones(n, int)
        par[s] = s
        q = [s]
        while q and par[t] < 0:
            u = q.pop(0)
            for v in np.flatnonzero((C[u] > 1e-12) & (par < 0)):
                par[v] = u
                q.append(v)
        if par[t] < 0:
            break
        v, f = t, np.inf
        while v != s:
            f = min(f, C[par[v], v])
            v = par[v]
        v = t
        while v != s:
            C[par[v], v] -= f
            C[v, par[v]] += f
            v = par[v]
        flow += f
    return flow >= counts.sum() - 1e-6


def exhaustive_best(counts, R: int, S: int) -> tuple[float, Placement]:
    """Enumerate every placement (up to rank symmetry) for tiny E, R, S. Objective: exact min-max
    rank load under optimal fractional dispatch for the given expert counts."""
    counts = np.asarray(counts, float)
    E = len(counts)
    best = (np.inf, None)
    ranks_sets = list(itertools.combinations(range(E), S))
    seen = set()
    for combo in itertools.combinations_with_replacement(range(len(ranks_sets)), R):
        rows = [ranks_sets[i] for i in combo]
        cover = set().union(*map(set, rows))
        if len(cover) < E:
            continue
        key = tuple(sorted(combo))
        if key in seen:
            continue
        seen.add(key)
        p = Placement(np.array(rows), E)
        v = min_max_load(p, counts)
        if v < best[0] - 1e-9:
            best = (v, p)
    return best
