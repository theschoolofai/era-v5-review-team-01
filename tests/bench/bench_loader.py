"""Speed profile of v5/data/loader.py at one-machine scale, CPU, cold start (Team 1 review).
Writes synthetic uint32 .npy shards + int64 doc-start indexes to a temporary folder (removed at the end), reads them through shards_from_manifest
(memmap) and times: construction, first batch, get_batch per batch (world 1 and one rank of --world), next_batch_id with and without prefetch,
state_dict, shards_from_manifest(verify=True) when the manifest has digests, the check_repeats walk; then prints the top functions of a
cProfile of get_batch.

    PYTHONPATH=. python tests/bench/bench_loader.py            # B=256, T=4096, extra=4, 24 shards x 2M tokens, 1% of documents skipped, ~190 MB on disk
"""
import argparse, cProfile, hashlib, io, json, os, pstats, statistics, sys, tempfile, time, warnings
import numpy as np

T_START = time.perf_counter()
ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--T", type=int, default=4096)
ap.add_argument("--extra", type=int, default=4)
ap.add_argument("--shard_tokens", type=int, default=2_000_000)
ap.add_argument("--per", type=int, default=4, help="shards per group")
ap.add_argument("--batches", type=int, default=50)
ap.add_argument("--world", type=int, default=8)
ap.add_argument("--skip_frac", type=float, default=0.01)
ap.add_argument("--without-shard-hashes", action="store_true", help="measure the fallback for older manifests")
a = ap.parse_args()
sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.data.loader import V5Loader, shards_from_manifest

G = {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}
res = {"shape": {"B": a.B, "T": a.T, "extra": a.extra, "groups": len(G), "shards": len(G) * a.per, "tokens_per_shard": a.shard_tokens,
                 "world_for_rank_timing": a.world, "skip_frac": a.skip_frac},
       "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
       "pack_time_hashes": not a.without_shard_hashes}


def timed(fn, ns):
    ts = []
    for n in ns:
        t0 = time.perf_counter(); fn(n); ts.append(time.perf_counter() - t0)
    return {"mean_ms": round(1e3 * statistics.mean(ts), 2), "median_ms": round(1e3 * statistics.median(ts), 2), "max_ms": round(1e3 * max(ts), 2)}


with tempfile.TemporaryDirectory() as out:
    t0 = time.perf_counter()
    rng = np.random.default_rng(0); man, skip = [], []
    for g in G:
        for i in range(a.per):
            sid = f"{g.replace(':', '-')}-{i}"
            starts = np.concatenate([[0], np.cumsum(rng.integers(200, 3000, a.shard_tokens // 200))]).astype(np.int64)
            starts = starts[starts < a.shard_tokens]
            pp, ip = os.path.join(out, sid + ".npy"), os.path.join(out, sid + ".idx.npy")
            tokens = rng.integers(1, 200_000, a.shard_tokens, dtype=np.uint32)
            np.save(pp, tokens); np.save(ip, starts)
            entry = {"shard_id": sid, "group": g, "split": "train", "payload": pp, "index": ip}
            if not a.without_shard_hashes:
                entry["payload_sha256"] = hashlib.sha256(tokens).hexdigest()
                entry["index_sha256"] = hashlib.sha256(starts).hexdigest()
            man.append(entry)
            skip += [(sid, int(d)) for d in rng.choice(len(starts), int(len(starts) * a.skip_frac), replace=False)]
    mp = os.path.join(out, "manifest.json")
    with open(mp, "w") as f:
        json.dump(man, f)
    res["setup_write_shards_s"] = round(time.perf_counter() - t0, 2)

    with warnings.catch_warnings(record=True) as caught:  # recorded in the result, so the log carries the message without file paths
        warnings.simplefilter("always")
        t0 = time.perf_counter(); ld = V5Loader(shards_from_manifest(mp), G, a.B, a.T, a.extra, seed=1, skip=skip); res["construct_s"] = round(time.perf_counter() - t0, 3)
    res["manifest_warnings"] = [str(c.message) for c in caught]
    t0 = time.perf_counter(); b = ld.get_batch(0); res["first_batch_s"] = round(time.perf_counter() - t0, 3)
    res["batch_dtypes"] = {"tokens": str(b.tokens.dtype), "doc_ids": str(b.doc_ids.dtype), "mask": str(b.mask.dtype), "prev_slot": str(b.prev_slot.dtype)}
    ns = range(1, 1 + a.batches)
    res["get_batch_world1"] = timed(lambda n: ld.get_batch(n), ns)
    res["get_batch_world1"]["tokens_per_s"] = int(a.B * (a.T + a.extra) / (res["get_batch_world1"]["mean_ms"] / 1e3))
    res[f"get_batch_rank0_of_{a.world}"] = timed(lambda n: ld.get_batch(n, 0, a.world), ns)

    pr = cProfile.Profile(); pr.enable()
    for n in range(1 + a.batches, 1 + 2 * a.batches):
        ld.get_batch(n)
    pr.disable()
    s = io.StringIO(); pstats.Stats(pr, stream=s).strip_dirs().sort_stats("tottime").print_stats(12)

    P = 3000                                               # a position far from the last share snapshot (SNAP = 4096)
    t0 = time.perf_counter(); ld.get_batch(P); res["walk_share_state_0_to_3000_s"] = round(time.perf_counter() - t0, 3)
    ld.n = P; ts = []
    for _ in range(10):
        t0 = time.perf_counter(); ld.next_batch_id(); ts.append(time.perf_counter() - t0); ld.next()
    res["next_batch_id_sync"] = {"mean_ms": round(1e3 * statistics.mean(ts), 2), "max_ms": round(1e3 * max(ts), 2)}
    t0 = time.perf_counter(); st = ld.state_dict(); res["state_dict_ms"] = round(1e3 * (time.perf_counter() - t0), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ld2 = V5Loader(shards_from_manifest(mp), G, a.B, a.T, a.extra, seed=1, skip=skip, rank=0, world=a.world)
    ld2.load_state_dict(json.loads(json.dumps(st))); ld2.start_prefetch(depth=2); ld2.next(); time.sleep(1.0); ts = []
    for _ in range(10):                                    # 0.2 s between batches stands in for a training step
        t0 = time.perf_counter(); ld2.next_batch_id(); ts.append(time.perf_counter() - t0); ld2.next(); time.sleep(0.2)
    ld2.stop_prefetch()
    res[f"next_batch_id_rank0_of_{a.world}_with_prefetch"] = {"mean_ms": round(1e3 * statistics.mean(ts), 2), "max_ms": round(1e3 * max(ts), 2)}
    if not a.without_shard_hashes:                         # the offline check: hash every payload and index once and compare with the manifest
        t0 = time.perf_counter(); shards_from_manifest(mp, verify=True); res["verify_shards_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    try:
        ld.check_repeats(100_000)                          # this small corpus cannot feed 100k batches, so it raises; the walk is what is timed
    except ValueError:
        pass
    res["check_repeats_walk_100k_s"] = round(time.perf_counter() - t0, 2)
res["total_wall_s"] = round(time.perf_counter() - T_START, 2)
print(json.dumps(res, indent=1))
print(f"---- cProfile of get_batch, world 1, {a.batches} batches, top 12 by own time")
print("\n".join(l for l in s.getvalue().splitlines() if l.strip()))
print("BENCH_LOADER_DONE")
