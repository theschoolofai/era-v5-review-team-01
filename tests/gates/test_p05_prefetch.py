"""CRITIQUE3-infra P0.5 gate (H6), CPU: loader prefetch errors reach the main thread.
 (a) B not divisible by world: V5Loader raises ValueError at construction (before: the prefetch worker died and next() blocked forever);
 (b) a read error at batch 3 (a truncated shard / memmap IO error, injected into get_batch) with prefetch on: next() raises LoaderPrefetchError within seconds, the cause is the worker's exception;
 (c) a stuck worker (get_batch sleeps): next() raises after V5_LOADER_TIMEOUT_S (set to 2 s here);
 (d) a healthy loader with prefetch gives the same batches as without prefetch (no change to the data path)."""
import os, sys, time, threading, numpy as np
sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
os.environ["V5_LOADER_TIMEOUT_S"] = "2"
from v5.data.loader import V5Loader, Shard, LoaderPrefetchError
ok = True; res = {}
good = [Shard(f"w{i}", "web", (np.arange(5000) * 37 % 251 + 1).astype(np.uint32), np.array([0, 2000], dtype=np.int64)) for i in range(2)]
try: V5Loader(good, {"web": 1.0}, 6, 14, 3, seed=1, rank=0, world=4); res["a"] = "no error"
except ValueError as e: res["a"] = "ValueError"
ok &= res["a"] == "ValueError"
def run_with_timeout(fn, s):
    out = {}
    def w():
        try: out["v"] = fn()
        except BaseException as e: out["e"] = e
    t = threading.Thread(target=w, daemon=True); t.start(); t.join(s); return out, t.is_alive()
ld = V5Loader(good, {"web": 1.0}, 4, 14, 3, seed=1)
orig0 = ld.get_batch
def failing(m, *a, **k):
    if m >= 3: raise OSError(5, "simulated memmap read error (truncated shard)")
    return orig0(m, *a, **k)
ld.get_batch = failing; ld.start_prefetch()
t0 = time.time(); out, hung = run_with_timeout(lambda: [ld.next() for _ in range(10)], 20)
e = out.get("e")
res["b"] = {"hung": hung, "error": type(e).__name__ if e else None, "cause": type(e.__cause__).__name__ if e is not None and e.__cause__ else None, "s": round(time.time() - t0, 1)}
ok &= (not hung) and isinstance(e, LoaderPrefetchError) and isinstance(e.__cause__, OSError)
ld = V5Loader(good, {"web": 1.0}, 4, 14, 3, seed=1)
orig = ld.get_batch
ld.get_batch = lambda *a, **k: (time.sleep(30), orig(*a, **k))[1]
if hasattr(ld, "start_prefetch"): ld.start_prefetch()
t0 = time.time(); out, hung = run_with_timeout(lambda: ld.next(), 15)
res["c"] = {"hung": hung, "error": type(out.get("e")).__name__ if out.get("e") else None, "s": round(time.time() - t0, 1)}
ok &= (not hung) and isinstance(out.get("e"), LoaderPrefetchError)
a = V5Loader(good, {"web": 1.0}, 4, 14, 3, seed=1); b = V5Loader(good, {"web": 1.0}, 4, 14, 3, seed=1)
if hasattr(a, "start_prefetch"): a.start_prefetch()
if hasattr(b, "stop_prefetch"): b.stop_prefetch()
same = all(a.next().hash == b.next().hash for _ in range(10))
res["d_same_batches"] = same; ok &= same
print(res); print("P05_GATES_PASS" if ok else "P05_GATES_FAIL")
def test_gate():                       # pytest: one test that fails with the gate (was: no test function, "no tests ran" on PASS and FAIL alike)
    assert ok, "P05_GATES_FAIL"
if __name__ == "__main__":
    sys.exit(0 if ok else 1)           # script: exit 1 on FAIL (was: exit 0)
