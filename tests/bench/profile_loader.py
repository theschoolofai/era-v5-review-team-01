"""One CPU profile of v5/data/loader.py (Team 1 review, item 3 "speed"): sequential loading, a cold seek and a checkpoint resume.

Workload (all synthetic, written to a temporary folder and removed at the end unless --keep):
  uint32 token payloads (.npy) and int64 document-start indexes (.idx.npy) per shard, read through shards_from_manifest (memmap payloads);
  document lengths uniform in [200, 3000) tokens; token ids uniform in [1, 200000); --skip_frac of the documents in the skip list.
  --groups 6: the 6 groups of tests/gates/test_loader.py (Indic 8% over three groups). --groups 38: 30 non-Indic + 8 Indic groups (92% / 8%),
  to show how the share schedule scales with the number of groups.

Stages:
  sequential  in one process: construction, first batch, then next() for --seq batches at world 1, at rank 0 of --world, and at rank 0 of --world
              with prefetch (depth 2); a cProfile of the world-1 run.
  seek        a FRESH process per position n in --seek: construct, then get_batch(n) with no checkpoint. Split into the share walk (counts(n)) and the row build.
  resume      process A walks to --resume_at and saves state_dict() as JSON. Fresh processes then: load it and read the next batch (with the share snapshot,
              without it, with check_repeats() called after the load, and with prefetch). Every resumed batch hash is compared with process A's.

"Cold" means a fresh Python process. The shard files were just written, so the OS page cache is warm: disk read time is NOT measured.

    PYTHONPATH=. python tests/bench/profile_loader.py                       # defaults: B=256, T=4096, extra=4, 6 groups x 4 shards x 2M tokens (~190 MB)
    PYTHONPATH=. python tests/bench/profile_loader.py --groups 38 --per 1 --stages seek,resume
"""
import argparse, cProfile, io, json, os, pstats, statistics, subprocess, sys, tempfile, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from v5.data.loader import V5Loader, shards_from_manifest  # noqa: E402

W = 10_000


def weights(n_groups: int) -> dict:
    if n_groups == 6:
        return {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}
    if n_groups != 38:
        raise ValueError("--groups is 6 or 38")
    units = {}
    for names, total in (([f"en:g{i:02d}" for i in range(30)], 9200), ([f"indic:l{i}" for i in range(8)], 800)):
        q, r = divmod(total, len(names))
        units.update({g: q + (k < r) for k, g in enumerate(names)})
    assert sum(units.values()) == W
    return {g: u / W for g, u in units.items()}


def write_shards(out: str, G: dict, per: int, shard_tokens: int, skip_frac: float, seed: int = 0):
    rng = np.random.default_rng(seed); man, skip = [], []
    for g in G:
        for i in range(per):
            sid = f"{g.replace(':', '-')}-{i}"
            starts = np.concatenate([[0], np.cumsum(rng.integers(200, 3000, shard_tokens // 200))]).astype(np.int64)
            starts = starts[starts < shard_tokens]
            pp, ip = os.path.join(out, sid + ".npy"), os.path.join(out, sid + ".idx.npy")
            np.save(pp, rng.integers(1, 200_000, shard_tokens, dtype=np.uint32)); np.save(ip, starts)
            man.append({"shard_id": sid, "group": g, "split": "train", "payload": pp, "index": ip})
            skip += [[sid, int(d)] for d in rng.choice(len(starts), int(len(starts) * skip_frac), replace=False)]
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f)
    with open(os.path.join(out, "skip.json"), "w") as f:
        json.dump(skip, f)


def make(a, out, **kw):
    t0 = time.perf_counter()
    shards = shards_from_manifest(os.path.join(out, "manifest.json"))
    t1 = time.perf_counter()
    ld = V5Loader(shards, weights(a.groups), a.B, a.T, a.extra, seed=1, skip=[tuple(x) for x in json.load(open(os.path.join(out, "skip.json")))], **kw)
    t2 = time.perf_counter()
    return ld, {"read_manifest_s": round(t1 - t0, 3), "construct_s": round(t2 - t1, 3)}


def ms(ts):
    return {"mean_ms": round(1e3 * statistics.mean(ts), 2), "median_ms": round(1e3 * statistics.median(ts), 2),
            "p95_ms": round(1e3 * sorted(ts)[int(0.95 * (len(ts) - 1))], 2), "max_ms": round(1e3 * max(ts), 2)}


def run_next(ld, k):
    ts = []
    for _ in range(k):
        t0 = time.perf_counter(); ld.next(); ts.append(time.perf_counter() - t0)
    return ts


# ---- stages, each run in its own process (child) ------------------------------------------------------------------------------------------------------
def child_sequential(a, out):
    r = {}
    ld, r["setup"] = make(a, out)
    t0 = time.perf_counter(); b = ld.next(); r["first_batch_s"] = round(time.perf_counter() - t0, 3)
    r["batch"] = {"tokens": [list(b.tokens.shape), str(b.tokens.dtype)], "doc_ids": [list(b.doc_ids.shape), str(b.doc_ids.dtype)],
                  "mask": [list(b.mask.shape), str(b.mask.dtype)], "prev_slot": [list(b.prev_slot.shape), str(b.prev_slot.dtype)]}
    r["index_bytes_in_ram"] = int(sum(s.doc_starts.nbytes for g in ld.groups for s in ld.shards[g]))
    r["documents"] = int(sum(len(s.doc_starts) for g in ld.groups for s in ld.shards[g]))
    toks = a.B * (a.T + a.extra)
    w1 = run_next(ld, a.seq); r["world1_sync"] = ms(w1); r["world1_sync"]["tokens_per_s"] = int(toks / statistics.median(w1))
    lr, _ = make(a, out, rank=0, world=a.world); lr.next()
    wr = run_next(lr, a.seq); r[f"rank0_of_{a.world}_sync"] = ms(wr); r[f"rank0_of_{a.world}_sync"]["tokens_per_s"] = int(toks / a.world / statistics.median(wr))
    lp, _ = make(a, out, rank=0, world=a.world); lp.start_prefetch(depth=2); lp.next()
    t0 = time.perf_counter(); wp = run_next(lp, a.seq); tot = time.perf_counter() - t0; lp.stop_prefetch()
    r[f"rank0_of_{a.world}_prefetch"] = ms(wp); r[f"rank0_of_{a.world}_prefetch"]["batches_per_s"] = round(a.seq / tot, 1)
    lc, _ = make(a, out); lc.next()
    pr = cProfile.Profile(); pr.enable(); run_next(lc, min(a.seq, 50)); pr.disable()
    st = pstats.Stats(pr); tot_t = st.total_tt
    rows = []
    for (fn, line, name), (cc, nc, tt, ct, _) in st.stats.items():
        rows.append({"function": f"{os.path.basename(fn)}:{line}({name})", "calls": nc, "own_s": round(tt, 3), "cum_s": round(ct, 3)})
    r["cprofile_world1_total_s"] = round(tot_t, 3)
    r["cprofile_top_own"] = sorted(rows, key=lambda x: -x["own_s"])[:10]
    keep = ("_get_batch", "_build_row", "counts", "_uses", "locate", "_stream_row", "is_doc_start", "_epoch_layout", "_goto", "_step", "searchsorted", "isin", "stack", "dumps", "where")
    r["cprofile_loader_cum"] = sorted([x for x in rows if any(x["function"].endswith(f"({k})") or f"'{k}'" in x["function"] or f".{k}" in x["function"] for k in keep)],
                                      key=lambda x: -x["cum_s"])[:14]
    return r


def child_seek(a, out, n):
    ld, setup = make(a, out)
    t0 = time.perf_counter(); ld.counts(n); t1 = time.perf_counter(); b = ld.get_batch(n); t2 = time.perf_counter()
    reps = []                                              # the same seek again on new loader objects (same process, shards already open)
    for _ in range(2):
        l2 = V5Loader([s for g in ld.groups for s in ld.shards[g]], weights(a.groups), a.B, a.T, a.extra, seed=1, skip=ld.skip)
        u0 = time.perf_counter(); l2.counts(n); reps.append(time.perf_counter() - u0)
    return {"n": n, "setup": setup, "share_walk_s": round(t1 - t0, 3), "share_walk_repeat_s": [round(x, 3) for x in reps],
            "row_build_s": round(t2 - t1, 3), "hash": b.hash}


def child_save(a, out, n, path):
    ld, setup = make(a, out)
    t0 = time.perf_counter(); h = ld.get_batch(n).hash; t1 = time.perf_counter()
    ld.n = n
    t2 = time.perf_counter(); st = ld.state_dict(); t3 = time.perf_counter()
    with open(path, "w") as f:
        json.dump(st, f)
    return {"n": n, "walk_and_batch_s": round(t1 - t0, 3), "state_dict_ms": round(1e3 * (t3 - t2), 1), "state_bytes": os.path.getsize(path), "hash": h}


def child_resume(a, out, path, mode):
    st = json.load(open(path))
    if mode == "no_share":
        st.pop("share", None)
    ld, setup = make(a, out)
    t0 = time.perf_counter(); ld.load_state_dict(st); t1 = time.perf_counter()
    r = {"mode": mode, "setup": setup, "load_state_dict_ms": round(1e3 * (t1 - t0), 2)}
    if mode == "check_repeats_after_load":
        u0 = time.perf_counter()
        try:
            ld.check_repeats(2 * int(st["batch"]))
        except ValueError:
            pass
        r["check_repeats_s"] = round(time.perf_counter() - u0, 3)
    if mode == "prefetch":
        ld.start_prefetch(depth=2)
    t2 = time.perf_counter(); b = ld.next(); t3 = time.perf_counter()
    if mode == "prefetch":
        ld.stop_prefetch()
    r["first_next_s"] = round(t3 - t2, 3); r["hash"] = b.hash
    return r


# ---- orchestration ------------------------------------------------------------------------------------------------------------------------------------
def spawn(a, out, *extra):
    cmd = [sys.executable, os.path.abspath(__file__), "--child", *map(str, extra), "--dir", out] + [f"--{k}={getattr(a, k)}" for k in ("B", "T", "extra", "groups", "world", "seq")]
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
    if p.returncode:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=256); ap.add_argument("--T", type=int, default=4096); ap.add_argument("--extra", type=int, default=4)
    ap.add_argument("--groups", type=int, default=6); ap.add_argument("--per", type=int, default=4, help="shards per group")
    ap.add_argument("--shard_tokens", type=int, default=2_000_000); ap.add_argument("--skip_frac", type=float, default=0.01)
    ap.add_argument("--seq", type=int, default=200, help="batches per sequential run"); ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--seek", default="0,1000,10000,100000"); ap.add_argument("--resume_at", type=int, default=20_000)
    ap.add_argument("--stages", default="sequential,seek,resume"); ap.add_argument("--keep", default="", help="write shards here and keep them")
    ap.add_argument("--child", nargs="*"); ap.add_argument("--dir")
    a = ap.parse_args()
    if a.child is not None:
        kind, *rest = a.child
        r = {"sequential": lambda: child_sequential(a, a.dir), "seek": lambda: child_seek(a, a.dir, int(rest[0])),
             "save": lambda: child_save(a, a.dir, int(rest[0]), rest[1]), "resume": lambda: child_resume(a, a.dir, rest[0], rest[1])}[kind]()
        print(json.dumps(r)); return 0
    T0 = time.perf_counter()
    res = {"workload": {"B": a.B, "T": a.T, "extra": a.extra, "groups": a.groups, "shards": a.groups * a.per, "tokens_per_shard": a.shard_tokens,
                        "skip_frac": a.skip_frac, "world_for_rank_runs": a.world, "seq_batches": a.seq},
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__}, "hardware": "one laptop CPU, 2 cores / 4 threads, no GPU"}
    tmp = None if a.keep else tempfile.TemporaryDirectory()
    out = a.keep or tmp.name
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter(); write_shards(out, weights(a.groups), a.per, a.shard_tokens, a.skip_frac); res["write_shards_s"] = round(time.perf_counter() - t0, 1)
    st = a.stages.split(",")
    if "sequential" in st:
        res["sequential"] = spawn(a, out, "sequential")
    if "seek" in st:
        res["seek"] = [spawn(a, out, "seek", n) for n in map(int, a.seek.split(","))]
    if "resume" in st:
        ck = os.path.join(out, "ckpt.json")
        res["resume_save"] = spawn(a, out, "save", a.resume_at, ck)
        res["resume"] = [spawn(a, out, "resume", ck, m) for m in ("share", "no_share", "check_repeats_after_load", "prefetch")]
        res["resume_all_hashes_equal_uninterrupted"] = all(x["hash"] == res["resume_save"]["hash"] for x in res["resume"])
        seek_same = [x for x in res.get("seek", []) if x["n"] == a.resume_at]
        if seek_same:
            res["resume_hash_equals_cold_seek"] = seek_same[0]["hash"] == res["resume_save"]["hash"]
    res["total_wall_s"] = round(time.perf_counter() - T0, 1)
    if tmp:
        tmp.cleanup()
    print(json.dumps(res, indent=1))
    print("PROFILE_LOADER_DONE")
    return 0 if res.get("resume_all_hashes_equal_uninterrupted", True) and res.get("resume_hash_equals_cold_seek", True) else 1


if __name__ == "__main__":
    sys.exit(main())
