"""Gate (Team 1 review, loader profile finding 1), CPU, in-memory shards: check_repeats() after load_state_dict() must not turn the O(1) resume into a walk from batch 0.
 (a) after load_state_dict(state at N) and check_repeats(2N), the next batch walks at most a few share steps (before the fix: N + 1 steps, a walk from 0);
 (b) the resumed batches N, N+1, N+2 are byte-identical (hash and tokens) to the uninterrupted run, and so is next_batch_id();
 (c) check_repeats() after the load returns the same epochs as on a loader that walked there, and still raises when a plan repeats data too often.
The walk is counted in share steps (_step calls), not timed, so the gate does not depend on the machine."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.data.loader import V5Loader, Shard  # noqa: E402

rng = np.random.default_rng(3)
G = {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}
SH = []
for g in G:
    for i in range(3):
        n = int(rng.integers(40_000, 60_000)); st = np.concatenate([[0], np.cumsum(rng.integers(50, 700, 200))]); st = st[st < n].astype(np.int64)
        SH.append(Shard(f"{g}{i}", g, rng.integers(1, 1000, n).astype(np.uint32), st))
B, T, EX, N = 64, 32, 4, 6000
L = lambda **kw: V5Loader(SH, G, B, T, EX, seed=7, max_epochs=1000, **kw)   # a small corpus: 2N batches pass at 1000 epochs


def steps_of(ld, fn):
    k = {"n": 0}; orig = ld._step
    def counted(st):
        k["n"] += 1; return orig(st)
    ld._step = counted
    try:
        return fn(), k["n"]
    finally:
        ld._step = orig


def run():
    res = {}
    ref = L(); want = [ref.get_batch(N + i) for i in range(3)]
    a = L(); a.n = N; state = json.loads(json.dumps(a.state_dict()))
    want_epochs = L().check_repeats(2 * N)
    b = L(); b.load_state_dict(state)
    res["check_repeats_after_load_equal"] = b.check_repeats(2 * N) == want_epochs
    (nb, peek), res["a_steps_first_batch_after_check_repeats"] = steps_of(b, lambda: (b.next_batch_id(), None))
    got = [b.next() for _ in range(3)]
    res["b_next_batch_id_equal"] = nb["sha256"] == want[0].hash and nb["position"] == N
    res["b_batches_equal"] = all(x.hash == y.hash and (x.tokens == y.tokens).all() and (x.prev_slot == y.prev_slot).all() for x, y in zip(got, want))
    b.max_epochs = 1.0                                                   # the same 2N plan at a cap it exceeds (web reaches ~95 epochs): must raise
    try:
        b.check_repeats(2 * N); res["c_repeat_cap_still_raises"] = False
    except ValueError:
        res["c_repeat_cap_still_raises"] = True
    c = L(); c.load_state_dict(state); _, res["resume_steps_without_check_repeats"] = steps_of(c, lambda: c.next())
    ok = (res["a_steps_first_batch_after_check_repeats"] <= 2 and res["b_next_batch_id_equal"] and res["b_batches_equal"]
          and res["check_repeats_after_load_equal"] and res["c_repeat_cap_still_raises"] and res["resume_steps_without_check_repeats"] <= 2)
    return res, ok


def test_gate():
    res, ok = run()
    assert ok, res


if __name__ == "__main__":
    res, ok = run()
    print(json.dumps(res, indent=1))
    print("LOADER_RESUME_REWALK_GATES_PASS" if ok else "LOADER_RESUME_REWALK_GATES_FAIL")
    sys.exit(0 if ok else 1)
