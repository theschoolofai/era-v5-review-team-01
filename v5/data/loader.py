"""V5 training data loader: a pure function of the batch number.  [v5prod/v5/data/loader.py]

SPEC: loader_spec_DRAFT.md (27 Nov, the lead/Team 6 contract) + the lead section F items 2 and 10 (consecutive chunks per row for the Memory Stream, fixed 8% Indic share in EVERY batch,
exact resume). V4 `bin_idx_dataloader.py` is reference only (it picks a random window; this loader has no hidden state).
FORMAT here: a Shard is {id, group, tokens (np.uint32 array or memmap, the packed payload), doc_starts (np.int64, offsets of document starts in the payload, first = 0), split}.
Real corpus-v1 manifests (JSON + .idx.npy, hashes) are read by `shards_from_manifest` (the field names of the spec); the tests use in-memory shards.

DESIGN (all integer arithmetic, no RNG state):
 1. SHARE. weights {group: share} are fixed-point integers over W = 10_000. Per batch of B rows, group g gets base_g = floor(B w_g / W) rows plus an "extra" row from a repeating schedule
    (period <= W) built by largest-deficit rounding, so every group is within 1 row of B w_g / W in EVERY batch (not on average) and the totals are exact.
 2. STREAMS. Group g reads its rows through S_g = ceil(B w_g / W) independent streams; stream s starts at a fixed offset (s * rows_g // S_g) in the group's row sequence and advances one row
    each time it is used. A stream's consecutive uses are consecutive chunks of the same text (stride = T tokens, row length T + extra for the MTP targets, overlapping by `extra`).
    The loader returns `prev_slot` [B]: the slot the same stream had in the previous batch (-1 = new, memory must be reset). The trainer gathers memory_state[prev_slot].
 3. ORDER. For each group and epoch, shards are permuted with numpy default_rng((seed, group_hash, epoch)); the group's row sequence is the concatenation of that epoch's shards, each cut into
    floor((len - extra) / T) rows. Row t of group g = (epoch, shard, row-in-shard) by cumulative counts; rows never cross a shard (a document may continue into the next row, as Team 5's plan).
 4. DOCUMENTS. doc_ids [B, T+extra]: 0.. within the row, new id at every document start (the model resets delta state and masks attention across ids). Documents in `skip` ((shard_id, doc_no)) are
    masked out (attention_mask False, token 0), never shown.
 5. RESUME. get_batch(n) depends only on (seed, weights, manifest, n, B, T). state_dict() = {"batch", "manifest" (sha256 of shard list + weights + skip), "seed", "skip"}; load_state_dict raises
    ValueError when the manifest differs. Rank r of R gets rows r*B/R ... (r+1)*B/R of the SAME global batch, so world size is free.
 6. REPEAT CAP. check_repeats(total_batches) computes planned rows per group / available rows; raises before step 0 when any group would repeat more than `max_epochs`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import queue
import threading
from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

W = 10_000


@dataclass
class Shard:
    id: str
    group: str
    tokens: np.ndarray
    doc_starts: np.ndarray
    split: str = "train"

    def __post_init__(self):
        d = np.asarray(self.doc_starts)
        if len(d) and (d[0] != 0 or (len(d) > 1 and not bool(np.all(d[1:] > d[:-1])))):
            raise ValueError(f"shard {self.id}: doc_starts must start at 0 and be strictly increasing (CRITIQUE2 K1: the loader binary-searches them)")


def is_doc_start(doc_starts: np.ndarray, x: int) -> bool:
    """CRITIQUE2 K1: x in doc_starts by binary search, O(log n) (np.isin(scalar, array) scanned the whole array once per slot: 61 ms at 1M documents)."""
    i = int(np.searchsorted(doc_starts, x))
    return i < len(doc_starts) and int(doc_starts[i]) == x


def shards_from_manifest(path: str) -> List[Shard]:
    """Spec manifest: a JSON list of {shard_id, group, split, payload (npy path of uint32 tokens), index (npy path of doc starts)}."""
    out = []
    for m in json.load(open(path)):
        out.append(Shard(m["shard_id"], m["group"], np.load(m["payload"], mmap_mode="r"), np.load(m["index"]), m.get("split", "train")))
    return out


class _Row:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


@dataclass
class Batch:
    tokens: np.ndarray        # [rows, T + extra] int64
    doc_ids: np.ndarray       # [rows, T + extra] int32
    mask: np.ndarray          # [rows, T + extra] bool, False = skipped document or padding
    prev_slot: np.ndarray     # [rows] int32, GLOBAL slot of the same stream in the previous batch (-1 = new stream)
    group: List[str]          # [rows]
    hash: str

    # Team 7 loader contract helpers (ckpt/loader_contract.py hashes next() through .cpu().numpy().tobytes())
    def cpu(self):
        return self

    def dim(self):
        return 1

    def __iter__(self):                                  # rows, for the contract's reshard check (prev_slot is not part of a row)
        for k in range(len(self.tokens)):
            yield _Row(np.frombuffer(self.tokens[k].tobytes() + self.doc_ids[k].tobytes() + self.mask[k].tobytes(), dtype=np.uint8))

    def numpy(self):
        return np.frombuffer(self.tokens.tobytes() + self.doc_ids.tobytes() + self.mask.tobytes() + self.prev_slot.tobytes(), dtype=np.uint8)


class LoaderPrefetchError(RuntimeError):
    """CRITIQUE3-infra P0.5 (H6): the prefetch worker failed (its exception is the __cause__) or delivered no batch in V5_LOADER_TIMEOUT_S."""


class V5Loader:
    def __init__(self, shards: Sequence[Shard], weights: Dict[str, float], batch_rows: int, seq_len: int, extra: int = 1, seed: int = 0,
                 skip: Optional[Sequence[Tuple[str, int]]] = None, max_epochs: float = 4.0, rank: int = 0, world: int = 1, split: str = "train"):
        self.rank, self.world = int(rank), int(world)
        self.B, self.T, self.extra, self.seed, self.max_epochs = int(batch_rows), int(seq_len), int(extra), int(seed), float(max_epochs)
        if self.world > 1 and self.B % self.world:                               # CRITIQUE3-infra P0.5: fail at construction, not inside the prefetch thread
            raise ValueError(f"batch_rows {self.B} must be divisible by world size {self.world}")
        shards = [s for s in shards if s.split == split]                          # red-team M12: split="val" gives a held-out loader for evaluation
        self.skip = sorted({(a, int(b)) for a, b in (skip or [])})
        self._skipset = set(self.skip)
        self._skip_by_shard = {}
        for sid, dn in self.skip:
            self._skip_by_shard.setdefault(sid, []).append(dn)
        self._skip_by_shard = {k: np.array(sorted(v), dtype=np.int64) for k, v in self._skip_by_shard.items()}
        wi = {g: int(round(v * W)) for g, v in weights.items()}
        if sum(wi.values()) != W:
            raise ValueError(f"weights must sum to 1 with 1e-4 resolution, got {sum(wi.values()) / W}")
        self.groups = sorted(wi)
        self.w = wi
        self.shards: Dict[str, List[Shard]] = {g: sorted([s for s in shards if s.group == g], key=lambda s: s.id) for g in self.groups}
        for g in self.groups:
            if not self.shards[g]:
                raise ValueError(f"group {g} has no train shard")
        self.rows_in = {g: [max(0, (len(s.tokens) - self.extra) // self.T) for s in self.shards[g]] for g in self.groups}
        self.rows_g = {g: sum(self.rows_in[g]) for g in self.groups}
        for g in self.groups:
            if self.rows_g[g] == 0:
                raise ValueError(f"group {g}: shards shorter than one row")
        self.base = {g: (self.B * self.w[g]) // W for g in self.groups}
        self.nstreams = {g: -(-self.B * self.w[g] // W) for g in self.groups}
        self.manifest = hashlib.sha256(json.dumps([[s.id, s.group, int(len(s.tokens)), int(len(s.doc_starts))] for g in self.groups for s in self.shards[g]]
                                                  + [sorted(self.w.items()), self.skip, self.B, self.T, self.extra]).encode()).hexdigest()
        self._perm_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
        self.n = 0
        self._by_id = {x.id: x for g in self.groups for x in self.shards[g]}
        self._batch_skips: list = []
        self._lock = threading.RLock()
        self._pf = None                                    # prefetch worker (start_prefetch); None = synchronous, as before

    # ---- share schedule -------------------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _bucket(g: str) -> str:
        return g.split(":")[0]                                              # "indic:hi" and "indic:ta" share the bucket "indic": the bucket is apportioned first

    # The share table is a deterministic simulation (largest remainder with carry, two levels). It is NOT kept for all n: the loader holds a small window of recent batches and a snapshot
    # every SNAP batches, and the checkpoint stores the snapshot at the current batch, so resume is O(1) (R12 follow-up 2). Without a stored snapshot it re-simulates from 0.
    SNAP = 4096

    def _fresh_state(self) -> dict:
        bw = {}
        for g in self.groups:
            bw[self._bucket(g)] = bw.get(self._bucket(g), 0) + self.w[g]
        return {"i": 0, "bacc": dict.fromkeys(bw, 0), "gacc": dict.fromkeys(self.groups, 0), "cum": dict.fromkeys(self.groups, 0)}

    def _share_plan(self) -> list:
        """The part of the share schedule that does not depend on the carry state, built once: per bucket (in the order _step walks them) its fixed-point weight sum,
        base rows, remainder, and for its groups the base rows and the groups with a remainder. Team 1 review S6: _step rebuilt all of this on every step of the walk
        (about 150 _bucket() calls per step at 38 groups), and the walk is what a cold seek, state_dict() and the first batch after check_repeats pay per batch."""
        plan = getattr(self, "_plan", None)
        if plan is None:
            bw = {}
            for g in self.groups:
                bw[self._bucket(g)] = bw.get(self._bucket(g), 0) + self.w[g]
            plan = []
            for b, v in bw.items():
                kids = [g for g in self.groups if self._bucket(g) == b]
                kbase = {g: (self.B * self.w[g]) // W for g in kids}
                kids_rem = [(g, (self.B * self.w[g]) % W) for g in kids]
                plan.append((b, (self.B * v) // W, (self.B * v) % W, kbase, kids_rem, [g for g, r in kids_rem if r], sum(kbase.values())))
            self._plan = plan
        return plan

    def _step(self, st: dict) -> dict:
        """Advance the state by one batch; returns that batch's counts."""
        plan = self._share_plan()
        bacc, gacc = st["bacc"], st["gacc"]
        brow = {}
        cand = []
        for b, base_rows, r, *_ in plan:
            brow[b] = base_rows
            bacc[b] += r
            if r:
                cand.append(b)
        D = self.B - sum(brow.values())
        for b in sorted(cand, key=lambda x: (-bacc[x], x))[:D]:
            brow[b] += 1; bacc[b] -= W
        c = {}
        for b, _, _, kbase, kids_rem, kc, base_sum in plan:
            base = dict(kbase)
            for g, r in kids_rem:
                gacc[g] += r
            need = brow[b] - base_sum
            assert 0 <= need <= len(kc), (b, brow[b], need)
            for g in sorted(kc, key=lambda x: (-gacc[x], x))[:need]:
                base[g] += 1; gacc[g] -= W
            c.update(base)
        assert sum(c.values()) == self.B
        cum = st["cum"]
        for g in self.groups:
            cum[g] += c[g]
        st["i"] += 1
        return c

    def _goto(self, n: int) -> None:
        """Make the window hold counts for batches max(0, n-1) and n and the cumulative counts before them."""
        if not hasattr(self, "_win"):
            self._snaps = {0: self._fresh_state()}
            self._cur = self._fresh_state()
            self._win = {}                      # batch -> (counts, cum BEFORE that batch)
        if n in self._win and (n == 0 or (n - 1) in self._win):
            return
        if self._cur["i"] > n:                                          # went backwards past the window: restart from the nearest snapshot
            k = max(i for i in self._snaps if i <= max(0, n - 1))
            self._cur = {"i": self._snaps[k]["i"], "bacc": dict(self._snaps[k]["bacc"]), "gacc": dict(self._snaps[k]["gacc"]), "cum": dict(self._snaps[k]["cum"])}
            self._win = {}
        while self._cur["i"] <= n:
            i = self._cur["i"]
            before = dict(self._cur["cum"])
            c = self._step(self._cur)
            self._win[i] = (c, before)
            if self._cur["i"] % self.SNAP == 0 and self._cur["i"] not in self._snaps:
                self._snaps[self._cur["i"]] = {"i": self._cur["i"], "bacc": dict(self._cur["bacc"]), "gacc": dict(self._cur["gacc"]), "cum": dict(self._cur["cum"])}
            for old in [k for k in self._win if k < n - 2]:
                del self._win[old]

    def counts(self, n: int) -> Dict[str, int]:
        self._goto(n)
        return self._win[n][0]

    def issued(self, g: str, n: int) -> int:
        """Rows group g has received in batches 0..n-1."""
        self._goto(n)
        return self._win[n][1][g]

    def share_state(self, n: int) -> dict:
        """Snapshot of the carry state BEFORE batch n (what the checkpoint stores)."""
        self._goto(n)
        return {"n": n, "cum": dict(self._win[n][1]), "last": dict(self._win[n - 1][0]) if n > 0 else None, **self._carry_before(n)}

    def _carry_before(self, n: int) -> dict:
        k = max(i for i in self._snaps if i <= n)
        st = {"i": self._snaps[k]["i"], "bacc": dict(self._snaps[k]["bacc"]), "gacc": dict(self._snaps[k]["gacc"]), "cum": dict(self._snaps[k]["cum"])}
        while st["i"] < n:
            self._step(st)
        return {"bacc": st["bacc"], "gacc": st["gacc"]}

    def _install_share_state(self, sh: dict) -> None:
        n = sh["n"]
        self._snaps = {0: self._fresh_state()}
        self._cur = {"i": n, "bacc": dict(sh["bacc"]), "gacc": dict(sh["gacc"]), "cum": dict(sh["cum"])}
        self._snaps[n] = {"i": n, "bacc": dict(sh["bacc"]), "gacc": dict(sh["gacc"]), "cum": dict(sh["cum"])}
        self._win = {}
        if n > 0:      # counts of batch n-1 are needed for prev_slot: stored in the snapshot
            self._win[n - 1] = (dict(sh["last"]), {g: sh["cum"][g] - sh["last"][g] for g in self.groups})

    def _uses(self, g: str, s: int, n: int) -> int:
        """Times stream s of group g was used in batches 0..n-1 (streams are the first count_g rows of the group in each batch; stream s < base is used every batch)."""
        base = self.base[g]
        if s < base:
            return n
        return self.issued(g, n) - base * n          # the only extra stream (s == base) is used exactly when the group got its extra row

    # ---- row addressing -------------------------------------------------------------------------------------------------------------------------------
    def _epoch_layout(self, g: str, epoch: int):
        key = (g, epoch)
        if key not in self._perm_cache:
            gh = int.from_bytes(hashlib.sha256(g.encode()).digest()[:8], "little")
            perm = np.random.default_rng([self.seed, gh, epoch]).permutation(len(self.shards[g]))
            cum = np.concatenate([[0], np.cumsum([self.rows_in[g][i] for i in perm])])
            if len(self._perm_cache) > 64:
                self._perm_cache.clear()
            self._perm_cache[key] = (perm, cum)
        return self._perm_cache[key]

    def locate(self, g: str, t: int) -> Tuple[int, Shard, int]:
        epoch, r = divmod(t, self.rows_g[g])
        perm, cum = self._epoch_layout(g, epoch)
        j = bisect_right(cum, r) - 1
        return epoch, self.shards[g][perm[j]], int(r - cum[j])

    def _stream_row(self, g: str, s: int, u: int) -> int:
        """red-team L4: stream s owns region [s*L, (s+1)*L) of every epoch's row sequence (L = rows_g // S) and moves to the SAME region of the next epoch (new shard permutation)
        when it reaches the end; before, a stream ran on into the next stream's region and re-read rows another stream had already served in that epoch."""
        S = self.nstreams[g]; R = self.rows_g[g]; L = R // S
        if L < 1:
            raise ValueError(f"group {g}: {R} rows cannot feed {S} streams")
        return (u // L) * R + s * L + (u % L)

    def _build_row(self, shard: Shard, row: int):
        a = row * self.T
        tok = np.asarray(shard.tokens[a:a + self.T + self.extra], dtype=np.int64)
        pos = np.arange(a, a + len(tok))
        d = np.searchsorted(shard.doc_starts, pos, side="right") - 1          # document number of every position
        mask = np.ones(len(tok), dtype=bool)
        if self._skipset:
            sk = self._skip_by_shard.get(shard.id)
            if sk is not None:
                mask &= ~np.isin(d, sk)                                          # red-team M15: vectorised
            tok = np.where(mask, tok, 0)
        ids = (d - d[0]).astype(np.int32)
        return tok, ids, mask

    def get_batch(self, n: int, rank: int = 0, world: int = 1) -> Batch:
        with self._lock:                                   # the share window and the permutation cache are shared with the prefetch thread
            return self._get_batch(n, rank, world)

    def _get_batch(self, n: int, rank: int = 0, world: int = 1) -> Batch:
        cnt = self.counts(n)
        pcnt = self._win[n - 1][0] if n > 0 else None
        slots, prev_of = [], {}
        i = 0
        for g in self.groups:
            for s in range(cnt[g]):
                slots.append((g, s)); prev_of[(g, s)] = i; i += 1
        prev_slot_of = {}
        if pcnt is not None:
            i = 0
            for g in self.groups:
                for s in range(pcnt[g]):
                    prev_slot_of[(g, s)] = i; i += 1
        # descriptors of every global slot (cheap: no token I/O), so the batch hash is GLOBAL and the same on every rank (red-team L4: each rank reads only its own rows)
        desc, ps = [], []
        for (g, s) in slots:
            u = self._uses(g, s, n)
            t = self._stream_row(g, s, u)
            _, shard, row = self.locate(g, t)
            cont = False
            if (g, s) in prev_slot_of and u > 0 and row > 0 and not is_doc_start(shard.doc_starts, row * self.T):
                _, shp, rowp = self.locate(g, self._stream_row(g, s, u - 1))
                cont = (shp is shard) and rowp == row - 1                          # truly the next chunk of the same text (not a region or epoch jump)
            desc.append((g, s, shard.id, int(row))); ps.append(prev_slot_of[(g, s)] if cont else -1)
        prev_slot = np.array(ps, dtype=np.int32)
        h = hashlib.sha256(json.dumps([self.manifest, int(n), desc, ps]).encode()).hexdigest()
        if world > 1:
            if self.B % world:
                raise ValueError("batch_rows must be divisible by world size")
            k = self.B // world; lo, hi = rank * k, (rank + 1) * k
        else:
            k, lo, hi = self.B, 0, self.B
        toks, ids, masks, gl = [], [], [], []
        for i in range(lo, hi):
            g, s, sid, row = desc[i]
            shard = self._by_id[sid]
            a, b_, c = self._build_row(shard, row)
            toks.append(a); ids.append(b_); masks.append(c); gl.append(g)
        tokens, doc_ids, mask = np.stack(toks), np.stack(ids), np.stack(masks)
        if world > 1:
            ps_local = prev_slot[lo:hi] - lo                                          # red-team H2: rank-local; a stream whose previous slot sat on another rank resets
            ps_local = np.where((prev_slot[lo:hi] >= lo) & (prev_slot[lo:hi] < hi), ps_local, -1).astype(np.int32)
            return Batch(tokens, doc_ids, mask, ps_local, gl, h)
        return Batch(tokens, doc_ids, mask, prev_slot, gl, h)

    # ---- bookkeeping ----------------------------------------------------------------------------------------------------------------------------------
    def __iter__(self):
        while True:
            b = self.get_batch(self.n)
            self.n += 1
            yield b

    # Team 7 contract (ckpt/loader_contract.py): next(), next_batch_id() without consuming, add_skip(n)
    def next(self) -> Batch:
        if self._pf is not None:
            b = self._pf_take(self.n)
        else:
            b = self.get_batch(self.n, self.rank, self.world)
        self.n += 1
        return b

    # ---- prefetch (CRITIQUE2 K1): get_batch(n) is a pure function of n, so a worker can compute batches n, n+1, ... ahead without changing any of them.
    def start_prefetch(self, depth: int = 2) -> None:
        """Run get_batch for the next `depth` batches in a background thread (bounded queue). next() returns exactly what the synchronous path would."""
        self.stop_prefetch(); self._pf_depth = int(depth); self._pf_start(self.n)

    def stop_prefetch(self) -> None:
        pf, self._pf = self._pf, None
        if pf is not None:
            pf["stop"].set()
            try:
                while True: pf["q"].get_nowait()
            except queue.Empty:
                pass
            pf["t"].join(timeout=30)

    def _pf_start(self, m0: int) -> None:
        q, stop = queue.Queue(maxsize=self._pf_depth), threading.Event()
        def work():
            m = m0
            while not stop.is_set():
                try:
                    b = self.get_batch(m, self.rank, self.world)
                except BaseException as e:                     # CRITIQUE3-infra P0.5 (H6): hand the error to the main thread (it re-raises in _pf_take); was: thread died, main hung
                    item = ("error", e)
                else:
                    item = (m, b)
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1); break
                    except queue.Full:
                        continue
                if item[0] == "error":
                    return
                m += 1
        t = threading.Thread(target=work, name="v5-loader-prefetch", daemon=True); t.start()
        self._pf = {"q": q, "stop": stop, "t": t, "next": m0}

    def _pf_take(self, n: int) -> Batch:
        if self._pf["next"] != n:                          # skips or a restore moved the position: restart the worker there
            d = self._pf_depth; self.stop_prefetch(); self._pf_depth = d; self._pf_start(n)
        pf = self._pf; limit = float(os.environ.get("V5_LOADER_TIMEOUT_S", "600")); t0 = time.time()
        while True:                                          # CRITIQUE3-infra P0.5 (H6): never block forever on a dead or stuck worker
            try:
                m, b = pf["q"].get(timeout=1.0); break
            except queue.Empty:
                if not pf["t"].is_alive():
                    raise LoaderPrefetchError(f"loader prefetch worker exited without a batch for position {n}")
                if time.time() - t0 > limit:
                    raise LoaderPrefetchError(f"no batch for position {n} in {limit:.0f} s (V5_LOADER_TIMEOUT_S)")
        if m == "error":
            self._pf = None                                  # the worker has returned
            self._pf_start(n)                                # Team 1 review S8: a fresh worker at the same position, as the comment promised (it was left None: every later next() ran synchronously)
            raise LoaderPrefetchError(f"loader prefetch worker failed at position {n}: {type(b).__name__}: {b}") from b
        assert m == n, (m, n)
        self._pf["next"] = n + 1
        return b

    def next_batch_id(self) -> dict:
        return {"position": int(self.n), "sha256": self.get_batch(self.n).hash}

    def add_skip(self, k: int) -> None:
        self._batch_skips.append([int(self.n), int(k)])
        self.n += int(k)                                   # a running prefetch worker restarts at the new position on the next next()

    def state_dict(self) -> dict:
        return {"batch": self.n, "manifest": self.manifest, "seed": self.seed, "skip": [list(x) for x in self._batch_skips], "skip_docs": [list(x) for x in self.skip], "share": self.share_state(self.n)}

    def load_state_dict(self, st: dict) -> None:
        if st["manifest"] != self.manifest or st["seed"] != self.seed:
            raise ValueError("loader manifest or seed differs from the checkpoint: refusing to resume on different data")
        with self._lock:
            self.n = int(st["batch"])
            self._batch_skips = [list(x) for x in st.get("skip", [])]
            if st.get("share") is not None and st["share"]["n"] == self.n:
                self._install_share_state(st["share"])           # O(1) resume
        if self._pf is not None:
            self._pf["next"] = -1                              # force a restart of the prefetch worker at the restored position

    def epochs(self, n: int) -> Dict[str, float]:
        return {g: self.issued(g, n) / self.rows_g[g] for g in self.groups}

    def check_repeats(self, total_batches: int) -> Dict[str, float]:
        ep = self.epochs(total_batches)
        bad = {g: e for g, e in ep.items() if e > self.max_epochs}
        if bad:
            raise ValueError(f"planned run repeats data too often (epochs per group): {bad}; max {self.max_epochs}")
        return ep

    def composition(self, n: int, b: Batch) -> dict:
        return {"batch": n, "rows": {g: b.group.count(g) for g in self.groups}, "tokens": int(b.mask.sum()), "epoch": {g: round(e, 4) for g, e in self.epochs(n).items()}, "hash": b.hash}
