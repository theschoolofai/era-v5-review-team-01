"""red-team L4: within one epoch no (shard, row) is served twice by a group's streams; the second epoch serves every row again exactly once; rank slices equal the world-1 rows."""
import os, sys, json, numpy as np; sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.data.loader import V5Loader, Shard
r = np.random.default_rng(0); sh = []
for i in range(5):
    n = int(r.integers(2000, 6000)); sh.append(Shard(f"s{i}", "web", (np.arange(n) % 250 + 1).astype(np.uint32), np.array([0], dtype=np.int64)))
ld = V5Loader(sh, {"web": 1.0}, 8, 16, 3, seed=2)
R = ld.rows_g["web"]; S = ld.nstreams["web"]; L = R // S
def served(n0, n1):
    out = []
    for n in range(n0, n1):
        cnt = ld.counts(n)
        for s in range(cnt["web"]):
            e, shard, row = ld.locate("web", ld._stream_row("web", s, ld._uses("web", s, n))); out.append((e, shard.id, row))
    return out
ep0 = served(0, L); ep1 = served(L, 2 * L)
res = {"rows_per_epoch": R, "streams": S, "region": L, "epoch0_served": len(ep0), "epoch0_unique": len(set(ep0)), "epoch1_unique": len(set(ep1)),
       "epoch0_all_epoch_index_0": all(e == 0 for e, _, _ in ep0), "epoch1_all_epoch_index_1": all(e == 1 for e, _, _ in ep1),
       "epoch1_missing_rows": R - len({(a, b) for _, a, b in ep1})}   # the R % S leftover rows of an epoch are not served (they differ per epoch with the shard permutation)
a = ld.get_batch(L + 3); b0 = ld.get_batch(L + 3, 0, 2); b1 = ld.get_batch(L + 3, 1, 2)
res["rank_slices_equal_world1"] = bool((np.concatenate([b0.tokens, b1.tokens]) == a.tokens).all()) and a.hash == b0.hash == b1.hash
print(json.dumps(res, indent=1))
ok = res["epoch0_served"] == res["epoch0_unique"] == S * L and res["epoch1_unique"] == S * L and res["epoch0_all_epoch_index_0"] and res["epoch1_all_epoch_index_1"] and res["epoch1_missing_rows"] <= R % S and res["rank_slices_equal_world1"]
print("LOADER_L4_GATES_PASS" if ok else "LOADER_L4_GATES_FAIL")
def test_gate():                       # pytest: one test that fails with the gate (was: no test function, "no tests ran" on PASS and FAIL alike)
    assert ok, "LOADER_L4_GATES_FAIL"
if __name__ == "__main__":
    sys.exit(0 if ok else 1)           # script: exit 1 on FAIL (was: exit 0)
