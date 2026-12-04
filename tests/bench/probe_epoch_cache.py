"""Probe: does V5Loader._epoch_layout's cache (cleared when it holds more than 64 (group, epoch) keys) thrash with many groups?

A group's base streams are used every batch, but its extra stream only when the group gets its extra row, so after the first epoch wrap the two
sit in different epochs and the group needs two keys. With more than 32 such groups the cache passes 64 keys and is cleared again and again.
In-memory synthetic shards (no disk). Counts permutations computed per batch and times get_batch before and after the first wrap.

    PYTHONPATH=. python tests/bench/probe_epoch_cache.py               # 6 and 38 groups
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.data.loader import V5Loader, Shard  # noqa: E402
from profile_loader import weights  # noqa: E402

B, T, EX, PER, TOK = 256, 128, 4, 200, 4_000          # 200 shards per group, short rows, so epochs wrap within a few hundred batches


def run(n_groups):
    G = weights(n_groups); rng = np.random.default_rng(0); sh = []
    for g in G:
        for i in range(PER):
            sh.append(Shard(f"{g}-{i}", g, rng.integers(1, 1000, TOK, dtype=np.uint32), np.arange(0, TOK, 1000, dtype=np.int64)))
    ld = V5Loader(sh, G, B, T, EX, seed=1)
    wrap = min(ld.rows_g[g] // ld.nstreams[g] for g in ld.groups)      # first batch where some group's base streams start epoch 1
    misses = {"n": 0}; orig = np.random.default_rng
    def counting_rng(*a, **k):
        misses["n"] += 1; return orig(*a, **k)
    np.random.default_rng = counting_rng                                 # _epoch_layout builds each permutation with np.random.default_rng
    out = {"groups": n_groups, "shards": len(sh), "first_wrap_batch": wrap}
    for name, lo in (("before_wrap", max(1, wrap - 60)), ("after_wrap", wrap + 400)):
        ld.get_batch(lo - 1); misses["n"] = 0; t0 = time.perf_counter()
        for n in range(lo, lo + 50):
            ld.get_batch(n)
        out[name] = {"batches": [lo, lo + 50], "permutations_per_batch": round(misses["n"] / 50, 1), "ms_per_batch": round(1e3 * (time.perf_counter() - t0) / 50, 2),
                     "cache_keys_at_end": len(ld._perm_cache)}
    np.random.default_rng = orig
    return out


if __name__ == "__main__":
    print(json.dumps([run(6), run(38)], indent=1))
