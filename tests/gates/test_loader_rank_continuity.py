"""Team 1 review gate for v5/data/loader.py (CPU, synthetic shards): memory-stream continuity at world > 1.
Batch.prev_slot is GLOBAL at world 1 and rank-local at world > 1, and -1 when the previous slot sat on another rank. test_loader.py and
test_loader_edges.py (T2) check continuity at world 1 only. For worlds 2 and 4, every rank, batches 1..N-1:
 R1  each rank-local prev_slot >= 0 points into the same rank's previous slice, to a row of the same group that overlaps by all `extra` tokens;
 R2  the rank-local value is the GLOBAL (world 1) prev_slot minus the rank's first row when that slot is on the same rank, else -1;
 R3  not vacuous: rows that continue on the same rank exist, and so do rows that reset because their previous slot sat on another rank;
 R4  the gate can fail: reading the GLOBAL prev_slot as an index into the rank's slice gives a wrong row on some rows."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.data.loader import V5Loader, Shard

G = ["web", "code", "math", "indic:hi", "indic:ta", "indic:bn"]
w = {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}
B, T, EX, N = 64, 32, 4, 400


def mk_shards(per=3, seed=0):
    rng = np.random.default_rng(seed); out = []
    for g in G:
        for i in range(per):
            n = int(rng.integers(3000, 9000))
            starts = np.concatenate([[0], np.cumsum(rng.integers(50, 700, max(2, n // 50)))]); starts = starts[starts < n].astype(np.int64)
            out.append(Shard(f"{g}{i}", g, (rng.integers(1, 1000, n) % 900 + 1).astype(np.uint32), starts))
    return out


def overlaps(p, q, j, pj):                                  # row j of q continues row pj of p: same group, first `extra` tokens = p's stride end
    return q.group[j] == p.group[pj] and bool((q.tokens[j, :EX] == p.tokens[pj, T:T + EX]).all())


ld = V5Loader(mk_shards(), w, B, T, EX, seed=7)
res = {}
for world in (2, 4):
    k = B // world
    cont = linked = cross = bad_overlap = bad_map = global_wrong = 0
    prev = [ld.get_batch(0, r, world) for r in range(world)]
    for n in range(1, N):
        g = ld.get_batch(n)                                  # world 1: GLOBAL prev_slot
        cur = [ld.get_batch(n, r, world) for r in range(world)]
        for r in range(world):
            lo, p, q = r * k, prev[r], cur[r]
            gps = g.prev_slot[lo:lo + k].astype(np.int64)
            want = np.where((gps >= lo) & (gps < lo + k), gps - lo, -1)
            bad_map += int((q.prev_slot != want).sum())                               # R2
            linked += int((gps >= 0).sum()); cross += int(((gps >= 0) & (want < 0)).sum())
            for j in np.flatnonzero(q.prev_slot >= 0):                                # R1
                cont += 1; bad_overlap += int(not overlaps(p, q, j, int(q.prev_slot[j])))
            for j in np.flatnonzero(gps >= 0):                                        # R4: the GLOBAL index used on this rank's slice
                pj = int(gps[j]); global_wrong += int(pj >= k or not overlaps(p, q, j, pj))
        prev = cur
    res[f"world{world}"] = {"rows_continued_on_rank": cont, "bad_overlap": bad_overlap, "bad_mapping": bad_map,
                            "cross_rank_resets": cross, "cross_rank_reset_fraction": round(cross / max(1, linked), 4),
                            "global_reading_wrong_rows": global_wrong}

print(json.dumps(res, indent=1))
ok = all(v["rows_continued_on_rank"] > 0 and v["bad_overlap"] == 0 and v["bad_mapping"] == 0
         and v["cross_rank_resets"] > 0 and v["global_reading_wrong_rows"] > 0 for v in res.values())
print("LOADER_RANK_CONTINUITY_GATES_PASS" if ok else "LOADER_RANK_CONTINUITY_GATES_FAIL")
def test_gate():
    assert ok, "LOADER_RANK_CONTINUITY_GATES_FAIL"
if __name__ == "__main__":
    sys.exit(0 if ok else 1)
