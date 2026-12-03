"""Team 1 review gates for v5/ckpt/loader_contract.py (CPU, synthetic shards).
 K1  V5Loader passes check() at world 2 and 4, with and without prefetch; a loader whose next_batch_id names only its own rank's slice fails,
     and so does one whose next_batch_id never changes (both passed before this review);
 K3  a loader that cannot be built at the reshard world size (rows not divisible by it) is skipped, not a crash (it raised ValueError out of check)."""
import os, sys, json, hashlib, numpy as np
sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.data.loader import V5Loader, Shard
from v5.ckpt.loader_contract import check

G = ["web", "code", "math", "indic:hi", "indic:ta", "indic:bn"]
w = {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}
B, T, EX = 64, 32, 4
rng = np.random.default_rng(0); SH = []
for g in G:
    for i in range(3):
        n = int(rng.integers(3000, 9000))
        starts = np.concatenate([[0], np.cumsum(rng.integers(50, 700, 200))]); starts = starts[starts < n].astype(np.int64)
        SH.append(Shard(f"{g}{i}", g, (rng.integers(1, 1000, n) % 900 + 1).astype(np.uint32), starts))


class PerRankId(V5Loader):                        # names only this rank's slice
    def next_batch_id(self):
        return {"position": int(self.n), "sha256": hashlib.sha256(self.get_batch(self.n, self.rank, self.world).tokens.tobytes()).hexdigest()}


class ConstId(V5Loader):                          # never changes
    def next_batch_id(self):
        return {"position": 0, "sha256": "0" * 64}


def mk(cls=V5Loader, b=B, prefetch=False):
    def f(r, wd):
        ld = cls(SH, w, b, T, EX, seed=7, rank=r, world=wd)
        if prefetch:
            ld.start_prefetch()
        return ld
    return f


res = {"v5loader_world2": check(mk()), "v5loader_world4": check(mk(), world=4), "v5loader_world2_prefetch": check(mk(prefetch=True)),
       "per_rank_next_batch_id": check(mk(PerRankId)), "constant_next_batch_id": check(mk(ConstId))}
normal = mk()
def swapped(rank, world):
    return normal(world - 1 - rank, world)


res["swapped_ranks"] = check(swapped, ordered_rank_slices=True)
res["unordered_rank_layout"] = check(swapped)
try:
    res["rows_63_world1_reshard_to_2"] = check(mk(b=63), world=1)
except Exception as e:
    res["rows_63_world1_reshard_to_2"] = f"crash: {type(e).__name__}: {e}"
print(json.dumps(res, indent=1))
ok = (res["v5loader_world2"] == [] and res["v5loader_world4"] == [] and res["v5loader_world2_prefetch"] == []
      and any("GLOBAL" in p for p in res["per_rank_next_batch_id"]) and any("does not change" in p for p in res["constant_next_batch_id"])
      and res["rows_63_world1_reshard_to_2"] == []
      and any("next global batch differs" in p for p in res["swapped_ranks"])
      and res["unordered_rank_layout"] == [])
print("LOADER_CONTRACT_GATES_PASS" if ok else "LOADER_CONTRACT_GATES_FAIL")
def test_gate():
    assert ok, "LOADER_CONTRACT_GATES_FAIL"
if __name__ == "__main__":
    sys.exit(0 if ok else 1)
