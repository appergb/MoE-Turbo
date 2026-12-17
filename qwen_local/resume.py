"""Checkpoints for long single-sequence text prefill on Windows."""

import contextlib
import ctypes
import hashlib
import json
import os

from setup_tools.fetch import REV, ROOT


@contextlib.contextmanager
def awake():
    # Thread-scoped request, released on exit, without changing the power plan.
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    previous = set_state(0x80000001)
    if not previous:
        raise ctypes.WinError()
    try:
        yield
    finally:
        set_state(previous)


class Snapshot:
    def __init__(self, ids, budget, chunk):
        import numpy as np

        key = hashlib.sha256(f"{REV}:{budget}:{chunk}".encode() + np.asarray(ids, "<i4").tobytes())
        self.folder = ROOT.parent / "cache" / ("prefill-" + key.hexdigest())
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index = self.folder / "progress.json"
        self.count = len(ids)
        self.budget = budget

    def save(self, engine, completed, memory, spill):
        import torch

        from reference_backend.weights import bf_array

        states = {}
        for i in range(completed):
            if i in engine.history:
                states[i] = engine.history[i].pool[: self.count // 4].clone()
            else:
                buffers = [engine.state.get_conv_state(i, j).cpu() for j in range(3 if i == 1 else 1)]
                states[i] = (engine.state.get_recurrent_state(i).cpu(), buffers)
        old = json.loads(self.index.read_text()) if self.index.exists() else 0
        torch.save(states, self.folder / f"states-{completed}.pt")
        with (self.folder / f"hidden-{completed}.bin").open("wb", buffering=0) as f:
            for bank in (memory, spill):
                if bank is not None:
                    for block in bank.split(4096):
                        data = bf_array(block)
                        if f.write(data) != data.nbytes:
                            raise OSError("short checkpoint write")
            os.fsync(f.fileno())
        pending = self.index.with_suffix(".part")
        pending.write_text(str(completed))
        pending.replace(self.index)
        if old and old != completed:
            self.remove(old)

    def restore(self, engine, memory, spill):
        import numpy as np

        if not self.index.exists():
            return 0
        import torch

        from reference_backend.attention import History
        from reference_backend.weights import bf_array

        completed = json.loads(self.index.read_text())
        if completed not in (20, 36):
            raise ValueError("invalid checkpoint boundary")
        with (self.folder / f"hidden-{completed}.bin").open("rb", buffering=0) as f:
            for bank in (memory, spill):
                if bank is not None:
                    for block in bank.split(4096):
                        data = bf_array(block)
                        if f.readinto(data) != data.nbytes:
                            raise OSError("incomplete checkpoint")
        states = torch.load(self.folder / f"states-{completed}.pt", map_location="cpu", weights_only=True)
        for i, state in states.items():
            if torch.is_tensor(state):
                h = History(engine.capacity, min(self.budget, 4096))
                h.pool = torch.empty_like(h.pool, device="cpu")
                h.pool[: len(state)] = state
                h.path = self.folder / f"kv-{i:02d}.bin"
                h.disk = np.memmap(h.path, mode="r", dtype=np.uint16, shape=(len(state), 2, 4, 2, 256))
                h.size = h.base = self.count
                engine.history[i] = h
            else:
                recurrent, buffers = state
                for j, tensor in enumerate(buffers):
                    engine.state.update_conv_state(
                        tensor.cuda(), i, state_idx=j, conv_kernel_size=tensor.size(-1)
                    )
                engine.state.update_recurrent_state(recurrent.cuda(), i)
        return completed

    def remove(self, rank):
        (self.folder / f"states-{rank}.pt").unlink(missing_ok=True)
        (self.folder / f"hidden-{rank}.bin").unlink(missing_ok=True)

    def done(self):
        self.index.unlink(missing_ok=True)
        self.remove(20)
        self.remove(36)
        self.folder.rmdir()
