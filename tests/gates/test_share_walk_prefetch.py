"""Team 1 review: the share-schedule walk and prefetch recovery of v5/data/loader.py (CPU, numpy only).

  S6  _step() precomputes the tables that never change; its output must stay identical to the original algorithm (kept below as the reference).
  S8  after a prefetch worker error, the next next() starts a fresh worker (the code comment said so; it silently stayed synchronous).

Run:  PYTHONPATH=. python tests/gates/test_share_walk_prefetch.py      (or: PYTHONPATH=. python -m pytest -q tests/gates/test_share_walk_prefetch.py)
"""
import os, random, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from v5.data.loader import V5Loader, Shard, LoaderPrefetchError, W


def make_loader(weights, B=16, T=16, extra=1, seed=1, tokens=20000):
    rng = np.random.default_rng(0)
    sh = [Shard(f"{g}-0", g, rng.integers(1, 1000, tokens, dtype=np.uint32), np.arange(0, tokens, 500, dtype=np.int64)) for g in weights]
    return V5Loader(sh, weights, B, T, extra, seed=seed)


WEIGHTS = {"web": 0.6, "code": 0.1, "math": 0.22, "indic:hi": 0.05, "indic:ta": 0.02, "indic:bn": 0.01}


def reference_step(ld, st):
    """The share step exactly as it was before S6 (rebuilds every table on every call). Independent reference for the equivalence test."""
    bw = {}
    for g in ld.groups:
        bw[ld._bucket(g)] = bw.get(ld._bucket(g), 0) + ld.w[g]
    Bw = lambda x: ld.B * x
    brow = {b: Bw(v) // W for b, v in bw.items()}
    cand = []
    for b, v in bw.items():
        r = Bw(v) % W
        st["bacc"][b] += r
        if r:
            cand.append(b)
    D = ld.B - sum(brow.values())
    for b in sorted(cand, key=lambda x: (-st["bacc"][x], x))[:D]:
        brow[b] += 1; st["bacc"][b] -= W
    c = {}
    for b, t in brow.items():
        kids = [g for g in ld.groups if ld._bucket(g) == b]
        base = {g: Bw(ld.w[g]) // W for g in kids}
        kc = []
        for g in kids:
            r = Bw(ld.w[g]) % W
            st["gacc"][g] += r
            if r:
                kc.append(g)
        need = t - sum(base.values())
        assert 0 <= need <= len(kc), (b, t, need)
        for g in sorted(kc, key=lambda x: (-st["gacc"][x], x))[:need]:
            base[g] += 1; st["gacc"][g] -= W
        c.update(base)
    assert sum(c.values()) == ld.B
    for g in ld.groups:
        st["cum"][g] += c[g]
    st["i"] += 1
    return c


# ---- S6 -------------------------------------------------------------------------------------------------------------------------------------------
def test_step_equals_the_original_algorithm():
    rnd = random.Random(5); checked = 0
    for _ in range(80):
        ng = rnd.randint(1, 40)
        names = [rnd.choice(["a", "b", "indic", "en", "x"]) + (":" if rnd.random() < 0.7 else "") + f"{i:02d}" for i in range(ng)]
        cuts = sorted(rnd.sample(range(1, W), ng - 1)) if ng > 1 else []
        w = {n: (b - a) / W for n, a, b in zip(names, [0] + cuts, cuts + [W])}
        try:
            ld = make_loader(w, B=rnd.choice([1, 3, 8, 24, 64, 100, 256, 1000]), tokens=4000)
        except ValueError:                                     # e.g. more streams than rows: not a configuration under test
            continue
        a, b = ld._fresh_state(), ld._fresh_state()
        for _ in range(400):
            ca, cb = ld._step(a), reference_step(ld, b)
            assert ca == cb and list(ca) == list(cb) and a == b
        checked += 1
    assert checked >= 40, checked


def test_step_does_not_rebuild_the_tables():
    """_step used to call _bucket() about 4 times per group on every step of the walk (150 string splits per step at 38 groups)."""
    ld = make_loader(WEIGHTS)
    st = ld._fresh_state(); ld._step(st)                       # the first call may build the plan
    calls = []; orig = V5Loader._bucket
    V5Loader._bucket = staticmethod(lambda g: (calls.append(g), orig(g))[1])
    try:
        for _ in range(50):
            ld._step(st)
    finally:
        V5Loader._bucket = staticmethod(orig)
    assert not calls, len(calls)


# ---- S8 -------------------------------------------------------------------------------------------------------------------------------------------
def _flaky(ld, fail_at, once=True):
    orig, state = ld.get_batch, {"failed": False}
    def get_batch(n, *a, **k):
        if n >= fail_at and not (once and state["failed"]):
            state["failed"] = True
            raise OSError("disk hiccup")
        return orig(n, *a, **k)
    ld.get_batch = get_batch


def test_prefetch_starts_a_fresh_worker_after_an_error():
    ref, ld = make_loader(WEIGHTS), make_loader(WEIGHTS)
    _flaky(ld, 3)
    ld.start_prefetch(2); errors, got = 0, []
    try:
        for _ in range(8):
            try:
                got.append(ld.next().hash)
            except LoaderPrefetchError as e:
                errors += 1; assert isinstance(e.__cause__, OSError)
        assert errors == 1
        assert got == [ref.get_batch(n).hash for n in range(7)], "after the error, batch 3 must come next, then 4, 5, 6 (no batch lost or repeated)"
        assert ld._pf is not None, "prefetch must be running again"
    finally:
        ld.stop_prefetch()


def test_explicit_stop_prefetch_stays_stopped_and_persistent_errors_do_not_hang():
    ld = make_loader(WEIGHTS)
    ld.start_prefetch(2); ld.next(); ld.stop_prefetch(); ld.next()
    assert ld._pf is None                                      # stop_prefetch() means synchronous from now on
    bad = make_loader(WEIGHTS); _flaky(bad, 2, once=False); bad.start_prefetch(2)
    try:
        raised = 0
        for _ in range(6):
            try:
                bad.next()
            except LoaderPrefetchError:
                raised += 1
        assert raised >= 3, raised                              # every call after batch 1 fails loudly; none returns a wrong batch
    finally:
        bad.stop_prefetch()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except BaseException as e:
                fails += 1; print("FAIL", name, "->", type(e).__name__, str(e)[:200])
    print("SHARE_WALK_PREFETCH_PASS" if not fails else f"SHARE_WALK_PREFETCH_FAIL ({fails})")
    sys.exit(1 if fails else 0)
