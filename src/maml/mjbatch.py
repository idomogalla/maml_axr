"""Batched MuJoCo simulation in persistent worker processes.

Each of the W workers owns a contiguous block of robot slots (one MjData each) and runs, for its slots,
exactly what the reference environment does (maml.locomotion_env.Physics): reset_state, physics_step,
observe_base and body_comvel. Actions, observations and velocities live in shared-memory arrays; the
main process only sends each worker the indices of the slots to touch (a small message through a pipe).

The episode of a slot depends only on its generator key (numpy default_rng(key)) and its actions, never on
W or on which worker runs it: test F3 checks bit-for-bit equality with LocomotionEnv for W = 1, 3 and 7.
Physics always runs on the CPU; with W = 0 everything runs in the main process (tests, smoke).
"""

import multiprocessing as mp
import os
import pickle
from multiprocessing import shared_memory

import mujoco
import numpy as np

from maml.locomotion_env import Physics, load_model


def default_workers():
    """Cores - 1, at least 1."""
    return max(1, (os.cpu_count() or 2) - 1)


class _Arrays:
    """Shared arrays: ctrl (n, nu) in, obs (n, d) and velocity (n,) out, reset keys (n, k) in."""

    FIELDS = ("ctrl", "obs", "vel", "keys")

    def __init__(self, n, nu, d, key_len, names=None):
        shapes = {"ctrl": ((n, nu), np.float64), "obs": ((n, d), np.float64), "vel": ((n,), np.float64),
                  "keys": ((n, key_len), np.int64)}
        self.shm, self.names = {}, {}
        for field in self.FIELDS:
            shape, dtype = shapes[field]
            size = max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize)
            if names is None:
                shm = shared_memory.SharedMemory(create=True, size=size)
            else:
                shm = shared_memory.SharedMemory(name=names[field])
            self.shm[field], self.names[field] = shm, shm.name
            setattr(self, field, np.ndarray(shape, dtype=dtype, buffer=shm.buf))

    def close(self, unlink):
        for field in self.FIELDS:
            setattr(self, field, None)
        for shm in self.shm.values():
            shm.close()
            if unlink:
                shm.unlink()


class _Block:
    """The slots [start, stop) of one worker and their MjData."""

    def __init__(self, model, start, stop, arrays, comvel):
        self.physics = Physics(model, comvel)
        self.start, self.arrays = start, arrays
        self.data = [mujoco.MjData(model) for _ in range(stop - start)]

    def reset(self, slots):
        a = self.arrays
        for s in slots:
            data = self.data[s - self.start]
            self.physics.reset_state(data, np.random.default_rng(a.keys[s].tolist()))
            a.obs[s] = self.physics.observe_base(data)
            a.vel[s] = 0.0

    def step(self, slots):
        a = self.arrays
        for s in slots:
            data = self.data[s - self.start]
            self.physics.physics_step(data, a.ctrl[s])
            a.obs[s] = self.physics.observe_base(data)
            a.vel[s] = self.physics.body_comvel(data)[0]


def _worker(model_bytes, start, stop, shapes, names, comvel, conn):
    arrays = _Arrays(*shapes, names=names)
    block = _Block(pickle.loads(model_bytes), start, stop, arrays, comvel)
    try:
        while True:
            command, slots = conn.recv()
            if command == "close":
                break
            getattr(block, command)(slots)
            conn.send(True)
    finally:
        del block
        arrays.close(unlink=False)
        conn.close()


class MjBatch:
    """n robots of one task, simulated by `workers` processes (0 = in the main process)."""

    KEY_LEN = 8

    def __init__(self, task, n, workers=None, model=None, comvel="literal"):
        model = model if model is not None else load_model(task)
        self.task, self.n = task, n
        physics = Physics(model, comvel)
        self.physics = physics
        probe = mujoco.MjData(model)
        physics.forward(probe)
        self.obs_dim = physics.observe_base(probe).shape[0]
        self.nu = model.nu
        self.workers = default_workers() if workers is None else workers
        self.workers = min(self.workers, n)
        shapes = (n, self.nu, self.obs_dim, self.KEY_LEN)
        self.arrays = _Arrays(*shapes)
        self._pending = []
        if self.workers == 0:
            self._local = _Block(model, 0, n, self.arrays, comvel)
            self.owner = np.zeros(n, dtype=np.int64)
            self._procs, self._conns = [], []
            return
        self._local = None
        bounds = np.linspace(0, n, self.workers + 1).round().astype(int)
        self.owner = np.repeat(np.arange(self.workers), np.diff(bounds))
        context = mp.get_context("spawn")
        model_bytes = pickle.dumps(model)
        self._procs, self._conns = [], []
        for w in range(self.workers):
            parent, child = context.Pipe()
            proc = context.Process(target=_worker, daemon=True,
                                   args=(model_bytes, int(bounds[w]), int(bounds[w + 1]), shapes,
                                         self.arrays.names, comvel, child))
            proc.start()
            child.close()
            self._procs.append(proc)
            self._conns.append(parent)

    # arrays seen by the caller
    @property
    def ctrl(self):
        return self.arrays.ctrl

    @property
    def obs(self):
        return self.arrays.obs

    @property
    def vel(self):
        return self.arrays.vel

    def _split(self, slots):
        slots = np.asarray(slots, dtype=np.int64)
        owners = self.owner[slots]
        return [(w, slots[owners == w]) for w in range(self.workers) if np.any(owners == w)]

    def submit(self, command, slots):
        """Start `command` ('reset' or 'step') on `slots`; collect with wait()."""
        if self._pending:
            raise RuntimeError("wait() antes de enviar otro comando")
        if self._local is not None:
            getattr(self._local, command)(np.asarray(slots, dtype=np.int64))
            return
        for w, part in self._split(slots):
            self._conns[w].send((command, part))
            self._pending.append(w)

    def wait(self):
        for w in self._pending:
            self._conns[w].recv()
        self._pending = []

    def reset(self, slots, keys):
        """Reset `slots` with generator keys (len(slots), <= KEY_LEN ints); returns nothing (see .obs)."""
        keys = np.asarray(keys, dtype=np.int64).reshape(len(slots), -1)
        if keys.shape[1] > self.KEY_LEN:
            raise ValueError(f"Clave de más de {self.KEY_LEN} enteros")
        # default_rng([...]) depends on the list length: pad with a fixed sentinel to a fixed length.
        padded = np.full((len(slots), self.KEY_LEN), 7919, dtype=np.int64)
        padded[:, :keys.shape[1]] = keys
        self.arrays.keys[np.asarray(slots, dtype=np.int64)] = padded
        self.submit("reset", slots)
        self.wait()

    def step(self, slots, scaled_actions):
        self.arrays.ctrl[np.asarray(slots, dtype=np.int64)] = scaled_actions
        self.submit("step", slots)
        self.wait()

    def close(self):
        if getattr(self, "arrays", None) is None:
            return
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        for conn in self._conns:
            conn.close()
        self._local = None
        self.arrays.close(unlink=True)
        self.arrays = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def padded_key(key, length=MjBatch.KEY_LEN):
    """The generator key a slot uses (for the reference environment in tests)."""
    out = [7919] * length
    out[:len(key)] = list(key)
    return out
