"""Check ordered checkpoint resume across processes and world sizes on CPU."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from v5.data.loader import Shard, V5Loader


BATCH_ROWS = 16
SOURCE_WORLD = 2
RESTORED_WORLD = 4
STEPS = 3
WEIGHTS = {"web": 0.82, "code": 0.10, "indic:hi": 0.08}


def make_loader(rank=0, world=1):
    doc_starts = np.arange(0, 4096, 97, dtype=np.int64)
    shards = [
        Shard(group, group, np.arange(4096, dtype=np.uint32) + i * 4096 + 1, doc_starts)
        for i, group in enumerate(WEIGHTS)
    ]
    return V5Loader(
        shards, WEIGHTS, BATCH_ROWS, 8, extra=2, seed=7,
        skip=[("web", 1)], rank=rank, world=world,
    )


def serialized_rows(batch):
    return [row.numpy().tobytes().hex() for row in batch]


def resume_in_child(checkpoint):
    state = json.loads(checkpoint.read_text())
    loaders = [make_loader(rank, RESTORED_WORLD) for rank in range(RESTORED_WORLD)]
    for loader in loaders:
        loader.load_state_dict(state)

    steps = []
    for _ in range(STEPS):
        slices = []
        for loader in loaders:
            batch_id = loader.next_batch_id()
            batch = loader.next()
            slices.append({
                "batch_id": batch_id,
                "rows": serialized_rows(batch),
                "prev_slot": batch.prev_slot.tolist(),
            })
        steps.append(slices)
    print(json.dumps(steps))


def test_resume_in_new_process_at_new_world_size():
    source = make_loader(rank=0, world=SOURCE_WORLD)
    consumed = 13
    skipped = 2
    for _ in range(consumed):
        source.next()
    source.add_skip(skipped)
    state = source.state_dict()

    script = Path(__file__).resolve()
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "checkpoint.json"
        checkpoint.write_text(json.dumps(state))
        child = subprocess.run(
            [sys.executable, str(script), "--resume", str(checkpoint)],
            cwd=script.parents[2],
            env=dict(os.environ, PYTHONHASHSEED="42"),
            capture_output=True,
            text=True,
            timeout=30,
        )
    assert child.returncode == 0, child.stderr
    actual_steps = json.loads(child.stdout)
    assert len(actual_steps) == STEPS

    reference = make_loader()
    slice_size = BATCH_ROWS // RESTORED_WORLD
    for step, slices in enumerate(actual_steps):
        position = consumed + skipped + step
        expected = reference.get_batch(position)
        expected_rows = serialized_rows(expected)
        expected_id = {
            "position": position,
            "sha256": hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
        }
        assert len(slices) == RESTORED_WORLD
        for rank, rank_slice in enumerate(slices):
            lo = rank * slice_size
            hi = lo + slice_size
            assert rank_slice["rows"] == expected_rows[lo:hi], (position, rank)
            expected_slots = [
                int(slot) - lo if lo <= slot < hi else -1
                for slot in expected.prev_slot[lo:hi]
            ]
            assert rank_slice["prev_slot"] == expected_slots, (position, rank)
            assert rank_slice["batch_id"] == expected_id, (position, rank)
        if step == 0:
            assert source.next_batch_id() == expected_id


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--resume":
        resume_in_child(Path(sys.argv[2]))
    else:
        test_resume_in_new_process_at_new_world_size()
        print("LOADER_RESUME_PROCESS_GATES_PASS")
