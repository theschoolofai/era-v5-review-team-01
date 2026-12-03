"""Team 1 review gates for v5/data/loader.py (CPU, synthetic shards): the cases test_loader.py, test_loader_l4.py and test_p05_prefetch.py miss.
 C1  state_dict() while the prefetch worker runs (a checkpoint save): no wrong batch, no wrong saved share state, no error;
 C2  check_repeats stops a plan that shows some row more than max_epochs times (scarce Indic data), and no row is shown more than ceil(stream_epochs) times;
 C3  iter() of a rank-r loader yields that rank's slice, the same as next();
 C8  bad arguments raise ValueError at construction (n and rank at get_batch);
 T2  memory-stream continuity: rows with prev_slot >= 0 exist, and each overlaps its previous slot by all `extra` tokens;
 T3  share over time: |rows issued - n*B*w/W| <= 1 row per group and for the Indic bucket over 20000 batches; 5 or 6 Indic rows per batch (8% of 64);
 T6  empty input, length one, the largest token id through shards_from_manifest, a second process (other PYTHONHASHSEED);
 S1  next_batch_id names the GLOBAL batch without payload reads when pack-time hashes are present;
 V1  a checkpoint from before manifest_version (main, f187cf5) loads and continues with the same batches, with and without skipped documents; one of other data is refused;
 M1  shards_from_manifest(verify=True) passes matching digests and refuses a stale or missing one; without verify a stale digest loads (trusted); no digests warn once;
 S2  the row builder equals the per-position reference (one searchsorted per token), with and without skipped documents."""
import os, sys, json, math, hashlib, subprocess, tempfile, warnings, numpy as np
sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.data.loader import V5Loader, Shard, W, shards_from_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = ["web", "code", "math", "indic:hi", "indic:ta", "indic:bn"]
w = {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}
INDIC = ("indic:hi", "indic:ta", "indic:bn")
B, T, EX = 64, 32, 4


def mk_shards(sizes=None, per=3, seed=0):
    rng = np.random.default_rng(seed); out = []
    for g in G:
        lo, hi = (sizes or {}).get(g, (3000, 9000))
        for i in range(per):
            n = int(rng.integers(lo, hi))
            starts = np.concatenate([[0], np.cumsum(rng.integers(50, 700, max(2, n // 50)))]); starts = starts[starts < n].astype(np.int64)
            out.append(Shard(f"{g}{i}", g, (rng.integers(1, 1000, n) % 900 + 1).astype(np.uint32), starts))
    return out


SH = mk_shards()
def V(**kw):
    a = {"shards": SH, "weights": w, "batch_rows": B, "seq_len": T, "extra": EX, "seed": 7}; a.update(kw)
    return V5Loader(**a)


def hashes():
    l = V()
    return [l.get_batch(n).hash for n in range(0, 200, 7)] + [hashlib.sha256(l.get_batch(n, 1, 2).tokens.tobytes()).hexdigest() for n in (3, 99)]


if __name__ == "__main__" and sys.argv[1:] == ["--hashes"]:            # the second-process case (T6) runs this file this way
    print(json.dumps(hashes())); sys.exit(0)

res = {}
# C1: a checkpoint save (state_dict) while the prefetch worker runs ahead; N0 < SNAP so every share-state rewind walks ~3000 batches
N0, STEPS = 3000, 30
ref = V(); want_h = [ref.get_batch(N0 + i).hash for i in range(STEPS)]
ref2 = V(); want_s = [json.dumps(ref2.share_state(N0 + i), sort_keys=True) for i in range(STEPS)]
bad_b = bad_s = 0; errs = []
for trial in range(5):
    ld = V(); ld.n = N0; ld.start_prefetch(depth=2)
    try:
        for i in range(STEPS):
            bad_s += json.dumps(ld.state_dict()["share"], sort_keys=True) != want_s[i]
            bad_b += ld.next().hash != want_h[i]
    except Exception as e:
        errs.append(f"{type(e).__name__}: {e}"[:160])
    finally:
        ld.stop_prefetch()
res["c1_prefetch_state_dict"] = {"wrong_batches": bad_b, "wrong_saved_share": bad_s, "errors": errs}

# C2: Indic scarce, the rest plentiful; walk while every group's MEAN epochs stay <= 4 (the plan the old check passed)
lr = V(shards=mk_shards({"web": (150_000, 200_000), "code": (25_000, 35_000), "math": (55_000, 75_000),
                         "indic:hi": (3_000, 4_500), "indic:ta": (1_200, 1_800), "indic:bn": (600, 900)}), max_epochs=4.0)
serves = {g: {} for g in lr.groups}; issued = dict.fromkeys(lr.groups, 0); n = 0; shown = shown_ok = 0; n_ok = 0
while True:
    cnt = lr.counts(n)
    if any((issued[g] + cnt[g]) / lr.rows_g[g] > 4.0 for g in lr.groups):
        break
    for g in lr.groups:
        for s in range(cnt[g]):
            _, shd, row = lr.locate(g, lr._stream_row(g, s, lr._uses(g, s, n)))
            k = (shd.id, row); serves[g][k] = serves[g].get(k, 0) + 1; shown = max(shown, serves[g][k])
        issued[g] += cnt[g]
    n += 1
    if max(lr.stream_epochs(n).values()) <= 4.0:
        shown_ok, n_ok = shown, n
try:
    lr.check_repeats(n); c2_raises = False
except ValueError:
    c2_raises = True
sep = lr.stream_epochs(n)
res["c2_repeat_cap"] = {"plan_mean_epochs_le_4": n, "mean_epochs": {g: round(e, 3) for g, e in lr.epochs(n).items()},
                        "fastest_stream_epochs": {g: round(e, 3) for g, e in sep.items()},
                        "max_times_shown": {g: max(c.values()) for g, c in serves.items()}, "check_repeats_raises": c2_raises,
                        "largest_plan_check_passes": n_ok, "max_times_shown_in_it": shown_ok, "check_repeats_passes_it": bool(lr.check_repeats(n_ok)),
                        "shown_le_ceil_stream_epochs": all(max(serves[g].values()) <= math.ceil(sep[g]) for g in lr.groups)}

# C3: iter() = next() on a rank-1-of-2 loader
it, nx = next(iter(V(rank=1, world=2))), V(rank=1, world=2).next()
res["c3_iter_is_rank_slice"] = bool(it.tokens.shape[0] == B // 2 and (it.tokens == nx.tokens).all() and (it.prev_slot == nx.prev_slot).all() and it.hash == nx.hash)


# C8 + T6 empty input: bad arguments raise ValueError
def raises(fn):                                   # True only for a ValueError; no error, or another error type, is a failure
    try:
        fn(); return False
    except ValueError:
        return True
    except Exception:
        return False
one = lambda n, sid="z": Shard(sid, "web", (np.arange(n) % 7 + 1).astype(np.uint32), np.array([0], dtype=np.int64))
res["c8_bad_args_raise"] = {
    "empty_shard_list": raises(lambda: V(shards=[])),
    "zero_length_shard": raises(lambda: V5Loader([Shard("z", "web", np.zeros(0, np.uint32), np.zeros(0, np.int64))], {"web": 1.0}, 4, 8, 1)),
    "batch_rows_0": raises(lambda: V(batch_rows=0)), "seq_len_0": raises(lambda: V(seq_len=0)), "extra_minus_1": raises(lambda: V(extra=-1)),
    "rank_minus_1": raises(lambda: V(rank=-1, world=2)), "rank_eq_world": raises(lambda: V(rank=2, world=2)), "seed_minus_1": raises(lambda: V(seed=-1)),
    "rows_lt_streams": raises(lambda: V5Loader([one(9)], {"web": 1.0}, 2, 8, 1)),
    "get_batch_n_minus_1": raises(lambda: V().get_batch(-1)), "get_batch_rank_eq_world": raises(lambda: V().get_batch(0, 2, 2)),
}

# T2: continuity with prev_slot, strict (all `extra` overlap tokens, same group), and not vacuous
a = V(); tot = bad = 0
for n in range(1, 400):
    p, q = a.get_batch(n - 1), a.get_batch(n)
    for k in np.flatnonzero(q.prev_slot >= 0):
        pk = int(q.prev_slot[k]); tot += 1
        bad += int(q.group[k] != p.group[pk] or not (q.tokens[k, :EX] == p.tokens[pk, T:T + EX]).all())
res["t2_continuity"] = {"rows_with_prev_slot": tot, "bad": bad}

# T3: share over time (exact integers, in units of 1/W row)
ls = V(); cum = dict.fromkeys(ls.groups, 0); worst = dict.fromkeys(ls.groups, 0); worst_ind = 0; ind_rows = set(); wi = sum(ls.w[g] for g in INDIC)
for n in range(20000):
    c = ls.counts(n)
    for g in ls.groups:
        cum[g] += c[g]; worst[g] = max(worst[g], abs(cum[g] * W - (n + 1) * B * ls.w[g]))
    ind_rows.add(sum(c[g] for g in INDIC)); worst_ind = max(worst_ind, abs(sum(cum[g] for g in INDIC) * W - (n + 1) * B * wi))
res["t3_share_over_time"] = {"worst_drift_rows": {g: v / W for g, v in worst.items()}, "worst_indic_drift_rows": worst_ind / W, "indic_rows_per_batch": sorted(ind_rows)}

# T6: length one, the largest id, a second process
l1 = V(batch_rows=1); g20 = [l1.get_batch(n).group[0] for n in range(400)]
lone = V5Loader([one(9)], {"web": 1.0}, 1, 8, 1)
res["t6_length_one"] = {"batch_rows_1_rows_per_batch": {len(l1.get_batch(n).group) for n in range(5)} == {1},
                        "batch_rows_1_groups_seen": sorted(set(g20)), "one_row_shard_same_row": len({lone.get_batch(n).tokens.tobytes() for n in range(5)}) == 1,
                        "one_row_shard_check_repeats_5_raises": raises(lambda: lone.check_repeats(5))}
with tempfile.TemporaryDirectory() as d:
    big = np.full(200, 2**32 - 1, dtype=np.uint64); big[::3] = 1
    np.save(os.path.join(d, "p.npy"), big.astype(np.uint32)); np.save(os.path.join(d, "i.npy"), np.array([0, 40], np.int64))
    with open(os.path.join(d, "m.json"), "w") as f:
        json.dump([{"shard_id": "m0", "group": "web", "payload": os.path.join(d, "p.npy"), "index": os.path.join(d, "i.npy")}], f)
    with warnings.catch_warnings():                       # this manifest has no digests on purpose; M1 checks the warning
        warnings.simplefilter("ignore")
        bm = V5Loader(shards_from_manifest(os.path.join(d, "m.json")), {"web": 1.0}, 2, 16, 2).get_batch(0)
    res["t6_largest_token_id"] = {"max": int(bm.tokens.max()), "dtype": str(bm.tokens.dtype)}
here = hashes(); other = {}
for hs in ("1", "2"):
    env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    pr = subprocess.run([sys.executable, os.path.abspath(__file__), "--hashes"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    other[hs] = pr.returncode == 0 and json.loads(pr.stdout.strip().splitlines()[-1]) == here
res["t6_second_process_same_hashes"] = other


# The ID matches the delivered hash and can use pack-time fingerprints without token I/O.
class Unreadable:
    def __init__(self, array):
        self.shape = array.shape
        self.dtype = array.dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        raise AssertionError("packed payload was read")

packed_shards = [
    Shard(
        s.id, s.group, Unreadable(s.tokens), s.doc_starts,
        payload_sha256=hashlib.sha256(s.tokens).hexdigest(),
        index_sha256=hashlib.sha256(s.doc_starts).hexdigest(),
    )
    for s in SH
]
nb = {"position": 17, "sha256": V().get_batch(17).hash}
packed = V(shards=packed_shards)
packed.n = 17
no_token_read = packed.next_batch_id() == nb and packed.state_dict()["manifest"] == V().manifest
ids = []
for r in range(4):
    x = V(rank=r, world=4); x.n = 17; ids.append(x.next_batch_id())

def tiny(tokens, starts):
    return V5Loader([Shard("web", "web", tokens, starts)], {"web": 1.0}, 1, 4)

def rejects(make, message):
    try:
        make()
    except ValueError as error:
        return message in str(error)
    return False

tokens = np.arange(65, dtype=np.uint32)
starts = np.array([0, 12], dtype=np.int64)
source = tiny(tokens, starts)
saved = source.state_dict()
changed_tokens = tiny(tokens + 1, starts)
changed_starts = tiny(tokens, np.array([0, 13], dtype=np.int64))
source.next()
source.add_skip(1)
without_skip = source.get_batch(2)
resumed = tiny(tokens, starts)
resumed.load_state_dict(json.loads(json.dumps(source.state_dict())))
upcoming = source.next_batch_id()
after_skip = source.next()
res["s1_next_batch_id"] = {
    "same_on_4_ranks": all(i == nb for i in ids),
    "no_token_read": no_token_read,
    "skip_resets_memory": bool((without_skip.prev_slot >= 0).any() and (after_skip.prev_slot == -1).all()),
    "skip_id_matches_batch": upcoming["sha256"] == after_skip.hash and after_skip.hash != without_skip.hash,
    "restored_skip_id": resumed.next_batch_id() == upcoming,
    "changed_tokens_rejected": rejects(lambda: changed_tokens.load_state_dict(saved), "refusing to resume on different data"),
    "changed_starts_rejected": rejects(lambda: changed_starts.load_state_dict(saved), "refusing to resume on different data"),
    "missing_start_rejected": rejects(lambda: tiny(tokens, starts[:0]), "needs a document start at 0"),
    "duplicate_id_rejected": rejects(lambda: V5Loader([Shard("dup", "web", tokens, starts),
        Shard("dup", "indic:hi", tokens, starts)], {"web": .92, "indic:hi": .08}, 2, 4), "IDs must be unique"),
}


# V1: a checkpoint from before "manifest_version" (main, f187cf5), whose "manifest" is the sha256 of the shard list and settings, as main computed it
def v1_manifest(ld):
    return hashlib.sha256(json.dumps([[s.id, s.group, int(len(s.tokens)), int(len(s.doc_starts))] for g in ld.groups for s in ld.shards[g]]
                                     + [sorted(ld.w.items()), ld.skip, ld.B, ld.T, ld.extra]).encode()).hexdigest()

def v1_resumes(skip_docs):
    a = V(skip=skip_docs); [a.next() for _ in range(7)]
    st = {k: v for k, v in a.state_dict().items() if k != "manifest_version"}; st["manifest"] = v1_manifest(a); st = json.loads(json.dumps(st))
    b = V(skip=skip_docs)
    try:
        b.load_state_dict(st)
    except ValueError:
        return False, st
    return b.next_batch_id() == a.next_batch_id() and [b.next().hash for _ in range(5)] == [a.next().hash for _ in range(5)], st

v1_plain, v1_state = v1_resumes(None)
v1_skip, _ = v1_resumes([(s.id, 1) for s in SH])
res["v1_checkpoint"] = {
    "loads_and_continues": v1_plain,
    "loads_and_continues_with_skipped_docs": v1_skip,
    "other_data_rejected": rejects(lambda: V(shards=mk_shards(per=2)).load_state_dict(v1_state), "refusing to resume on different data"),
}


# M1: shards_from_manifest(verify=True) checks the pack-time digests against the data; without digests it warns once
with tempfile.TemporaryDirectory() as d:
    tok = (np.arange(500) % 97 + 1).astype(np.uint32); di = np.array([0, 100, 250], np.int64)
    np.save(os.path.join(d, "p.npy"), tok); np.save(os.path.join(d, "i.npy"), di)
    np.save(os.path.join(d, "p_new.npy"), tok[::-1].copy())             # a same-size replacement of the payload
    good = {"shard_id": "v0", "group": "web", "payload": os.path.join(d, "p.npy"), "index": os.path.join(d, "i.npy"),
            "payload_sha256": hashlib.sha256(tok).hexdigest(), "index_sha256": hashlib.sha256(di).hexdigest()}
    stale = dict(good, payload=os.path.join(d, "p_new.npy"))              # the manifest still carries the old payload's digest

    def load(entry, **kw):
        with open(os.path.join(d, "m.json"), "w") as f:
            json.dump([entry], f)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = shards_from_manifest(os.path.join(d, "m.json"), **kw)
        return out, [str(c.message) for c in caught]

    verified, warned_good = load(good, verify=True)
    plain, warned_plain = load({k: v for k, v in good.items() if not k.endswith("_sha256")})
    stale_default, _ = load(stale)
    res["m1_verify"] = {
        "matching_digests_pass": len(verified) == 1 and warned_good == [],
        "digests_give_the_computed_fingerprint": V5Loader(verified, {"web": 1.0}, 1, 8).manifest == V5Loader(plain, {"web": 1.0}, 1, 8).manifest,
        "stale_digest_refused": rejects(lambda: load(stale, verify=True), "payload_sha256 does not match the data"),
        "stale_digest_loads_without_verify": len(stale_default) == 1,
        "missing_digest_refused": rejects(lambda: load({k: v for k, v in good.items() if k != "index_sha256"}, verify=True), "no index_sha256"),
        "no_digests_warn_once": len(warned_plain) == 1 and "1 of 1 shards in m.json have no payload_sha256/index_sha256" in warned_plain[0],
    }
    del verified, plain, stale_default


# S2: row builder vs the per-position reference (the code before this review)
def ref_row(ld, shard, row):
    a = row * ld.T
    tok = np.asarray(shard.tokens[a:a + ld.T + ld.extra], dtype=np.int64)
    d = np.searchsorted(shard.doc_starts, np.arange(a, a + len(tok)), side="right") - 1
    mask = np.ones(len(tok), dtype=bool)
    if ld._skipset:
        sk = ld._skip_by_shard.get(shard.id)
        if sk is not None:
            mask &= ~np.isin(d, sk)
        tok = np.where(mask, tok, 0)
    return tok, (d - d[0]).astype(np.int32), mask
rng = np.random.default_rng(1)
skip = [(s.id, int(dn)) for s in SH for dn in rng.choice(len(s.doc_starts), max(1, len(s.doc_starts) // 10), replace=False)]
sp = Shard("sp", "web", (np.arange(100) % 9 + 1).astype(np.uint32), np.array([0, 7, 8, 15, 16, 17, 31, 32, 33, 40, 48, 56, 95], np.int64))
cases = [(V(), SH), (V(skip=skip), SH), (V5Loader([sp], {"web": 1.0}, 1, 8, 1, skip=[("sp", 1), ("sp", 4), ("sp", 12)]), [sp])]
rows = mism = 0
for ld, shards in cases:
    for s in shards:
        for row in range((len(s.tokens) - ld.extra) // ld.T):
            got, want = ld._build_row(s, row), ref_row(ld, s, row)
            rows += 1; mism += int(any(x.dtype != y.dtype or not np.array_equal(x, y) for x, y in zip(got, want)))
res["s2_row_builder_vs_reference"] = {"rows": rows, "mismatches": mism}

print(json.dumps(res, indent=1, default=str))
c2 = res["c2_repeat_cap"]
ok = (bad_b == 0 and bad_s == 0 and not errs
      and c2["check_repeats_raises"] and c2["max_times_shown_in_it"] <= 4 and c2["shown_le_ceil_stream_epochs"] and max(c2["max_times_shown"].values()) > 4
      and res["c3_iter_is_rank_slice"] and all(res["c8_bad_args_raise"].values())
      and tot > 0 and bad == 0
      and max(res["t3_share_over_time"]["worst_drift_rows"].values()) <= 1.0 and res["t3_share_over_time"]["worst_indic_drift_rows"] <= 1.0
      and res["t3_share_over_time"]["indic_rows_per_batch"] == [5, 6]
      and all(v is True for v in res["t6_length_one"].values() if isinstance(v, bool)) and res["t6_largest_token_id"] == {"max": 2**32 - 1, "dtype": "int64"}
      and all(other.values()) and all(res["s1_next_batch_id"].values()) and all(res["v1_checkpoint"].values()) and all(res["m1_verify"].values()) and rows > 0 and mism == 0)
print("LOADER_EDGES_GATES_PASS" if ok else "LOADER_EDGES_GATES_FAIL")
def test_gate():
    assert ok, "LOADER_EDGES_GATES_FAIL"
if __name__ == "__main__":
    sys.exit(0 if ok else 1)
