"""V5 training data loader: a pure function of the batch number.  [v5prod/v5/data/loader.py]

SPEC: loader_spec_DRAFT.md (27 Nov, the lead/Team 6 contract) + the lead section F items 2 and 10 (consecutive chunks per row for the Memory Stream, fixed 8% Indic share in EVERY batch,
exact resume). V4 `bin_idx_dataloader.py` is reference only (it picks a random window; this loader has no hidden state).
FORMAT here: a Shard is {id, group, tokens (np.uint32 array or memmap, the packed payload), doc_starts (np.int64, offsets of document starts in the payload, first = 0), split}.
Real corpus-v1 manifests (JSON + .idx.npy, hashes) are read by `shards_from_manifest` (the field names of the spec); the tests use in-memory shards.

DESIGN (all integer arithmetic, no RNG state):
 1. SHARE. weights {group: share} are fixed-point integers over W = 10_000. Per batch of B rows, group g gets base_g = floor(B w_g / W) rows plus an "extra" row from a repeating schedule
    (period <= W) built by largest-deficit rounding, so every group is within 1 row of B w_g / W in EVERY batch (not on average) and the totals are exact.
    Groups that share the prefix before ':' form one bucket (indic:hi, indic:ta and indic:bn form "indic"). Buckets are apportioned first, then each bucket's rows among its
    groups, both with the same rounding, so a bucket is also within 1 row of its share in every GLOBAL batch: 8% Indic of B=64 is 5 or 6 rows (per global batch, not per rank).
 2. STREAMS. Group g reads its rows through S_g = ceil(B w_g / W) independent streams; stream s owns the region starting at s * (rows_g // S_g) of every epoch's row sequence and
    advances one row each time it is used (the rows_g mod S_g tail rows of an epoch are not served). The base_g streams run every batch, the extra stream only when the group
    gets its extra row. A stream's consecutive uses are consecutive chunks of the same text (stride = T tokens, row length T + extra for the MTP targets, overlapping by `extra`).
    The loader returns `prev_slot` [rows]: the slot the same stream had in the previous batch (-1 = new, memory must be reset). The trainer gathers memory_state[prev_slot].
    At world 1 it is a GLOBAL slot; at world > 1 it is rank-local, and -1 when the previous slot sat on another rank.
 3. ORDER. For each group and epoch, shards are permuted with numpy default_rng((seed, group_hash, epoch)); the group's row sequence is the concatenation of that epoch's shards, each cut into
    floor((len - extra) / T) rows. Row t of group g = (epoch, shard, row-in-shard) by cumulative counts; rows never cross a shard (a document may continue into the next row, as Team 5's plan).
 4. DOCUMENTS. doc_ids [B, T+extra]: 0.. within the row, new id at every document start (the model resets delta state and masks attention across ids). Documents in `skip` ((shard_id, doc_no)) are
    masked out (attention_mask False, token 0), never shown.
 5. RESUME. state_dict() = {"batch" (the global batch position), "manifest" (a fingerprint of the shard contents and loader settings), "manifest_version" (3), "seed",
    "skip" (the add_skip ledger), "skip_docs", "share" (share-schedule snapshot for an O(1) resume)}. Shard inputs must stay immutable while a loader is in use.
    load_state_dict also accepts versions 1 (no "manifest_version": the shard list and settings, as main wrote it) and 2, and raises ValueError when the seed or manifest differs.
    Each supported world size divides the same global batch into contiguous rank slices. The first batch delivered after a skip resets stream memory.
    Batch IDs hash the shard metadata and global row descriptors, including the reset slots.
 6. REPEAT CAP. check_repeats(total_batches) computes, per group, the epochs reached by the group's FASTEST stream (stream_epochs; the mean, rows issued / rows, is epochs());
    raises before step 0 when any group would show a row more than `max_epochs` times.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import queue
import threading
import warnings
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
    payload_sha256: Optional[str] = None
    index_sha256: Optional[str] = None

    def __post_init__(self):
        for checksum in (self.payload_sha256, self.index_sha256):
            if checksum is not None and (
                not isinstance(checksum, str) or len(checksum) != 64
                or any(c not in "0123456789abcdefABCDEF" for c in checksum)
            ):
                raise ValueError(f"shard {self.id}: expected a hexadecimal SHA-256 digest")
        self.doc_starts = np.asarray(self.doc_starts)
        d = self.doc_starts
        if len(self.tokens) and not len(d):
            raise ValueError(f"shard {self.id}: a nonempty payload needs a document start at 0")
        if len(d) and (d[0] != 0 or (len(d) > 1 and not bool(np.all(d[1:] > d[:-1])))):
            raise ValueError(f"shard {self.id}: doc_starts must start at 0 and be strictly increasing (CRITIQUE2 K1: the loader binary-searches them)")


def is_doc_start(doc_starts: np.ndarray, x: int) -> bool:
    """CRITIQUE2 K1: x in doc_starts by binary search, O(log n) (np.isin(scalar, array) scanned the whole array once per slot: 61 ms at 1M documents)."""
    i = int(np.searchsorted(doc_starts, x))
    return i < len(doc_starts) and int(doc_starts[i]) == x


def _feed_array(digest, values):
    """Feed the C-order bytes of a 1-D array to `digest`, 1M elements at a time: the bytes payload_sha256 and index_sha256 cover."""
    for start in range(0, len(values), 1 << 20):
        chunk = values[start:start + (1 << 20)]
        digest.update(memoryview(chunk).cast("B") if chunk.flags.c_contiguous else chunk.tobytes())
    return digest


def shards_from_manifest(path: str, verify: bool = False) -> List[Shard]:
    """Load .npy shards with optional pack-time payload_sha256 and index_sha256.

    The optional digests cover the C-order array bytes without the .npy headers. They are trusted: the loader's fingerprint
    (state_dict "manifest") uses them as given, so a stale manifest hides a replaced shard. verify=True hashes every payload and
    index once (offline, at disk speed) and raises ValueError when a digest is missing or does not match the data.
    Without digests, the first state_dict() or load_state_dict() hashes every shard on every rank. Read loader.manifest before
    step 0 so that scan does not stall the first checkpoint. A warning says how many shards have no digests.
    """
    with open(path) as file:
        entries = json.load(file)
    shards = [
        Shard(
            m["shard_id"], m["group"], np.load(m["payload"], mmap_mode="r"),
            np.load(m["index"]), m.get("split", "train"),
            m.get("payload_sha256"), m.get("index_sha256"),
        )
        for m in entries
    ]
    name = os.path.basename(path)
    if verify:
        bad = []
        for s in shards:
            for field, values, want in (("payload_sha256", s.tokens, s.payload_sha256), ("index_sha256", s.doc_starts, s.index_sha256)):
                if want is None:
                    bad.append(f"{s.id}: no {field}")
                elif _feed_array(hashlib.sha256(), np.asarray(values)).hexdigest() != want.lower():
                    bad.append(f"{s.id}: {field} does not match the data")
        if bad:
            raise ValueError(f"{name}: {len(bad)} shard digest problem(s): " + "; ".join(bad[:5]) + (" ..." if len(bad) > 5 else ""))
    else:
        missing = sum(1 for s in shards if s.payload_sha256 is None or s.index_sha256 is None)
        if missing:
            warnings.warn(f"{missing} of {len(shards)} shards in {name} have no payload_sha256/index_sha256: the first state_dict() or "
                          "load_state_dict() hashes them all; read loader.manifest before step 0", stacklevel=2)
    return shards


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
    prev_slot: np.ndarray     # [rows] int32, slot of the same stream in the previous batch (-1 = new stream); GLOBAL at world 1, rank-local at world > 1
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
        if self.B < 1 or self.T < 1 or self.extra < 0:                           # Team 1 review C8: B=0 failed at the first batch, T=0 with ZeroDivisionError, extra<0 gave short rows
            raise ValueError(f"need batch_rows >= 1, seq_len >= 1, extra >= 0; got {self.B}, {self.T}, {self.extra}")
        if self.world < 1 or not 0 <= self.rank < self.world:                    # Team 1 review C8: rank -1 silently served rank world-1's rows
            raise ValueError(f"rank {self.rank} must be in [0, world {self.world})")
        if self.seed < 0:                                                         # Team 1 review C8: default_rng rejected it only at the first batch
            raise ValueError(f"seed must be >= 0, got {self.seed}")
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
        for g in self.groups:                                                     # Team 1 review C8: was raised by _stream_row at the first batch, inside the prefetch worker
            if self.rows_g[g] < self.nstreams[g]:
                raise ValueError(f"group {g}: {self.rows_g[g]} rows cannot feed {self.nstreams[g]} streams")
        selected_shards = [s for g in self.groups for s in self.shards[g]]
        self._by_id = {s.id: s for s in selected_shards}
        if len(self._by_id) != len(selected_shards):
            raise ValueError("shard IDs must be unique within the selected loader data")
        shard_metadata = [[s.id, s.group, len(s.tokens), len(s.doc_starts)] for s in selected_shards]
        settings = [sorted(self.w.items()), self.skip, self.B, self.T, self.extra]
        self._metadata_manifest = hashlib.sha256(json.dumps(shard_metadata + settings).encode()).hexdigest()
        self._content_manifest: Optional[str] = None
        self._perm_cache: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
        self.n = 0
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
    WINDOW = 64        # Team 1 review S1: batches kept in the window (was 3: with prefetch on, the worker runs ahead, and a next_batch_id or state_dict for the current batch rewound to a snapshot)

    def _fresh_state(self) -> dict:
        bw = {}
        for g in self.groups:
            bw[self._bucket(g)] = bw.get(self._bucket(g), 0) + self.w[g]
        return {"i": 0, "bacc": dict.fromkeys(bw, 0), "gacc": dict.fromkeys(self.groups, 0), "cum": dict.fromkeys(self.groups, 0)}

    def _step(self, st: dict) -> dict:
        """Advance the state by one batch; returns that batch's counts."""
        bw = {}
        for g in self.groups:
            bw[self._bucket(g)] = bw.get(self._bucket(g), 0) + self.w[g]
        Bw = lambda x: self.B * x
        brow = {b: Bw(v) // W for b, v in bw.items()}
        cand = []
        for b, v in bw.items():
            r = Bw(v) % W
            st["bacc"][b] += r
            if r:
                cand.append(b)
        D = self.B - sum(brow.values())
        for b in sorted(cand, key=lambda x: (-st["bacc"][x], x))[:D]:
            brow[b] += 1; st["bacc"][b] -= W
        c = {}
        for b, t in brow.items():
            kids = [g for g in self.groups if self._bucket(g) == b]
            base = {g: Bw(self.w[g]) // W for g in kids}
            kc = []
            for g in kids:
                r = Bw(self.w[g]) % W
                st["gacc"][g] += r
                if r:
                    kc.append(g)
            need = t - sum(base.values())
            assert 0 <= need <= len(kc), (b, t, need)
            for g in sorted(kc, key=lambda x: (-st["gacc"][x], x))[:need]:
                base[g] += 1; st["gacc"][g] -= W
            c.update(base)
        assert sum(c.values()) == self.B
        for g in self.groups:
            st["cum"][g] += c[g]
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
            self._win.pop(i - self.WINDOW, None)                        # the window holds the last WINDOW batches walked

    # Team 1 review C1: every reader of the share state takes self._lock. _goto changes _cur/_win/_snaps, and the prefetch worker runs _goto under the lock; state_dict()
    # at a checkpoint save without the lock gave wrong batches and wrong saved share states, or "dictionary changed size during iteration".
    def counts(self, n: int) -> Dict[str, int]:
        with self._lock:
            self._goto(n)
            return dict(self._win[n][0])

    def issued(self, g: str, n: int) -> int:
        """Rows group g has received in batches 0..n-1."""
        with self._lock:
            self._goto(n)
            return self._win[n][1][g]

    def share_state(self, n: int) -> dict:
        """Snapshot of the carry state BEFORE batch n (what the checkpoint stores)."""
        with self._lock:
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

    def _fill_row(self, shard: Shard, row: int, tok: np.ndarray, ids: np.ndarray, mask: np.ndarray) -> None:
        """Row `row` of `shard` into tok [T+extra] int64, ids int32, mask bool (rows of the batch arrays).
        Team 1 review S2: the document ids come from the few document starts inside the row (2 binary searches + one cumsum) instead of one binary search per position
        (np.searchsorted over all T+extra positions was 70% of get_batch at B=256, T=4096); isin runs only when a skipped document lies in the row. Same values as before."""
        a, ln = row * self.T, self.T + self.extra
        tok[:] = shard.tokens[a:a + ln]                                          # uint32 -> int64, lossless
        ds = shard.doc_starts
        d0 = int(np.searchsorted(ds, a, side="right")) - 1                       # document of the row's first token (-1 when the shard has no index)
        d1 = int(np.searchsorted(ds, a + ln, side="left"))                       # documents d0+1 .. d1-1 start inside the row, after its first token
        ids[:] = 0
        if d1 > d0 + 1:
            ids[ds[d0 + 1:d1] - a] = 1
            np.cumsum(ids, dtype=np.int32, out=ids)                              # 0 at the first token, +1 at every document start
        mask[:] = True
        if self._skipset:
            sk = self._skip_by_shard.get(shard.id)
            if sk is not None:                                                   # sk: sorted skipped document numbers of this shard
                lo = int(np.searchsorted(sk, d0, side="left")); hi = int(np.searchsorted(sk, d0 + int(ids[-1]), side="right"))
                if hi > lo:                                                      # red-team M15: skipped documents are masked and zeroed, never shown
                    mask[:] = ~np.isin(ids, sk[lo:hi] - d0)
                    tok[~mask] = 0

    def _build_row(self, shard: Shard, row: int):
        tok = np.empty(self.T + self.extra, dtype=np.int64); ids = np.empty(self.T + self.extra, dtype=np.int32); mask = np.empty(self.T + self.extra, dtype=bool)
        self._fill_row(shard, row, tok, ids, mask)
        return tok, ids, mask

    def get_batch(self, n: int, rank: int = 0, world: int = 1) -> Batch:
        if n < 0 or world < 1 or not 0 <= rank < world:                         # Team 1 review C8: n=-1 gave KeyError, rank outside [0, world) a wrong slice or IndexError
            raise ValueError(f"need n >= 0 and 0 <= rank < world; got n={n}, rank={rank}, world={world}")
        with self._lock:                                   # the share window and the permutation cache are shared with the prefetch thread
            return self._get_batch(n, rank, world)

    def batch_hash(self, n: int, *, reset_memory: bool = False) -> str:
        """Hash the global descriptors and memory slots using the shard metadata."""
        if n < 0:
            raise ValueError(f"need n >= 0; got {n}")
        with self._lock:
            return self._describe(n, reset_memory=reset_memory)[2]

    def _describe(self, n: int, *, reset_memory: bool = False):
        """Descriptors (group, stream, shard id, row) and prev_slot of every GLOBAL slot of batch n, and the batch hash. No token I/O."""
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
            if not reset_memory and (g, s) in prev_slot_of and u > 0 and row > 0 and not is_doc_start(shard.doc_starts, row * self.T):
                _, shp, rowp = self.locate(g, self._stream_row(g, s, u - 1))
                cont = (shp is shard) and rowp == row - 1                          # truly the next chunk of the same text (not a region or epoch jump)
            desc.append((g, s, shard.id, int(row))); ps.append(prev_slot_of[(g, s)] if cont else -1)
        prev_slot = np.array(ps, dtype=np.int32)
        h = hashlib.sha256(json.dumps([self._metadata_manifest, int(n), desc, ps]).encode()).hexdigest()
        return desc, prev_slot, h

    def _get_batch(self, n: int, rank: int, world: int) -> Batch:
        desc, prev_slot, h = self._describe(n)
        if world > 1:
            if self.B % world:
                raise ValueError("batch_rows must be divisible by world size")
            k = self.B // world; lo, hi = rank * k, (rank + 1) * k
        else:
            k, lo, hi = self.B, 0, self.B
        # Team 1 review S2: rows are written into preallocated arrays (was: one array per row, then np.stack). One Python iteration per row stays: each row reads its own shard memmap.
        tokens = np.empty((k, self.T + self.extra), dtype=np.int64)
        doc_ids = np.empty((k, self.T + self.extra), dtype=np.int32)
        mask = np.empty((k, self.T + self.extra), dtype=bool)
        gl = []
        for j in range(k):
            g, s, sid, row = desc[lo + j]
            self._fill_row(self._by_id[sid], row, tokens[j], doc_ids[j], mask[j])
            gl.append(g)
        if world > 1:
            ps_local = prev_slot[lo:hi] - lo                                          # red-team H2: rank-local; a stream whose previous slot sat on another rank resets
            ps_local = np.where((prev_slot[lo:hi] >= lo) & (prev_slot[lo:hi] < hi), ps_local, -1).astype(np.int32)
            return Batch(tokens, doc_ids, mask, ps_local, gl, h)
        return Batch(tokens, doc_ids, mask, prev_slot, gl, h)

    # ---- bookkeeping ----------------------------------------------------------------------------------------------------------------------------------
    def __iter__(self):
        """Yields next() forever: this rank's slice of each global batch, through the prefetch worker when it runs.
        Team 1 review C3: was get_batch(self.n) at world 1, so every rank of a `for b in loader` loop got the whole global batch."""
        while True:
            yield self.next()

    # Team 7 contract (ckpt/loader_contract.py): next(), next_batch_id() without consuming, add_skip(n)
    def next(self) -> Batch:
        position = self.n
        if self._pf is not None:
            batch = self._pf_take(position)
        else:
            batch = self.get_batch(position, self.rank, self.world)
        if self._after_skip(position):
            batch.prev_slot.fill(-1)
            batch.hash = self.batch_hash(position, reset_memory=True)
        self.n += 1
        return batch

    def _after_skip(self, position: int) -> bool:
        for start, count in reversed(self._batch_skips):
            if count:
                return start + count == position
        return False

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
            self._pf = None                                  # the worker has returned; a later next() starts a fresh one
            raise LoaderPrefetchError(f"loader prefetch worker failed at position {n}: {type(b).__name__}: {b}") from b
        assert m == n, (m, n)
        self._pf["next"] = n + 1
        return b

    def next_batch_id(self) -> dict:
        """The GLOBAL batch that next() delivers next, without consuming it: {"position": n, "sha256": hash of its descriptors and memory slots}.
        It reads no token and no rank slice, so it is the same on every rank and at every world size; after add_skip it names the reset batch."""
        position = int(self.n)
        return {
            "position": position,
            "sha256": self.batch_hash(position, reset_memory=self._after_skip(position)),
        }

    def add_skip(self, k: int) -> None:
        self._batch_skips.append([int(self.n), int(k)])
        self.n += int(k)                                   # a running prefetch worker restarts at the new position on the next next()

    @property
    def manifest(self) -> str:
        """Resolve a fingerprint once per loader. Without pack-time digests this hashes every shard: read it before step 0, so the first
        checkpoint does not stall."""
        if self._content_manifest is None:
            self._content_manifest = self._fingerprint()
        return self._content_manifest

    def _fingerprint(self, version: int = 3) -> str:
        digest = hashlib.sha256(bytes.fromhex(self._metadata_manifest))
        for shard in self._by_id.values():
            for values, checksum in (
                (shard.tokens, shard.payload_sha256), (shard.doc_starts, shard.index_sha256),
            ):
                if not hasattr(values, "dtype"):
                    values = np.asarray(values)
                digest.update(json.dumps([values.dtype.str, values.shape]).encode())
                if version == 3 and checksum is not None:
                    digest.update(bytes.fromhex(checksum))
                    continue
                target = _feed_array(digest if version == 2 else hashlib.sha256(), values)
                if version == 3:
                    digest.update(target.digest())
        return digest.hexdigest()

    def state_dict(self) -> dict:
        manifest = self.manifest
        with self._lock:
            return {
                "batch": self.n,
                "manifest": manifest,
                "manifest_version": 3,
                "seed": self.seed,
                "skip": [list(x) for x in self._batch_skips],
                "skip_docs": [list(x) for x in self.skip],
                "share": self.share_state(self.n),
            }

    def load_state_dict(self, st: dict) -> None:
        version = st.get("manifest_version", 1)
        if version == 1:
            expected_manifest = self._metadata_manifest
        elif version == 2:
            expected_manifest = self._fingerprint(version=2)
        elif version == 3:
            expected_manifest = self.manifest
        else:
            raise ValueError(f"unsupported loader manifest version {version}")
        if st["seed"] != self.seed or st["manifest"] != expected_manifest:
            raise ValueError("loader manifest or seed differs from the checkpoint: refusing to resume on different data")
        with self._lock:
            self.n = int(st["batch"])
            self._batch_skips = [list(x) for x in st.get("skip", [])]
            if st.get("share") is not None and st["share"]["n"] == self.n:
                self._install_share_state(st["share"])           # O(1) resume
        if self._pf is not None:
            self._pf["next"] = -1                              # force a restart of the prefetch worker at the restored position

    def epochs(self, n: int) -> Dict[str, float]:
        """Mean epochs per group after batches 0..n-1: rows issued / rows."""
        return {g: self.issued(g, n) / self.rows_g[g] for g in self.groups}

    def stream_epochs(self, n: int) -> Dict[str, float]:
        """Epochs reached by the FASTEST stream of each group after batches 0..n-1 (uses / region length). A row is shown at most ceil(this) times.
        Team 1 review C2: the base streams run every batch and the extra stream only when the group gets its extra row, and each stream wraps on its own (_stream_row),
        so this is up to S_g / (B w_g / W) times epochs(): 1.56x for 1.28 rows per batch."""
        out = {}
        for g in self.groups:
            if self.nstreams[g] == 0:
                out[g] = 0.0
                continue
            u = n if self.base[g] > 0 else self.issued(g, n)
            out[g] = u / (self.rows_g[g] // self.nstreams[g])
        return out

    def check_repeats(self, total_batches: int) -> Dict[str, float]:
        """Raises before step 0 when a planned run would show some row of a group more than max_epochs times; returns the mean epochs per group, as before.
        Team 1 review C2: checks the fastest stream (was the mean, which passed plans that showed Indic rows 5 and 6 times with max_epochs=4)."""
        ep, sep = self.epochs(total_batches), self.stream_epochs(total_batches)
        bad = {g: round(e, 4) for g, e in sep.items() if e > self.max_epochs}
        if bad:
            raise ValueError(f"planned run repeats data too often (epochs of the fastest stream per group): {bad}; mean {({g: round(ep[g], 4) for g in bad})}; max {self.max_epochs}")
        return ep

    def composition(self, n: int, b: Batch) -> dict:
        return {"batch": n, "rows": {g: b.group.count(g) for g in self.groups}, "tokens": int(b.mask.sum()), "epoch": {g: round(e, 4) for g, e in self.epochs(n).items()}, "hash": b.hash}
