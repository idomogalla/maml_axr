"""Configuration, reproducibility and experiment artifacts."""

import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def load_config(spec):
    return yaml.safe_load((Path("configs") / f"{spec}.yaml").read_text(encoding="utf-8"))


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(device):
    """Everything needed to say which code and which machine produced a run.

    git_dirty / git_changes: if the run used uncommitted changes, the hash alone does not identify the
    code. uv_lock_sha256 identifies the exact dependency set.
    """
    import scipy

    status = _git("status", "--porcelain")
    lock = Path("uv.lock")
    return {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": str(device), "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "git_changes": None if status is None else status.splitlines()[:50],
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "argv": sys.argv, "date": datetime.now(timezone.utc).isoformat(),
    }


def _finite(value):
    """JSON has no inf/NaN: store them as null. Counts of non-finite values are kept separately."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def save_json(path, data):
    # Evaluations can update an existing metrics file. Publish only complete JSON.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        text = json.dumps(_finite(data), allow_nan=False, ensure_ascii=False, indent=2)
        temp_path.write_text(text, encoding="utf-8")
        for attempt in range(5):
            try:
                temp_path.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        temp_path.unlink(missing_ok=True)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextmanager
def log_to_file(path, append=False):
    """Copy everything printed (stdout and stderr, including a crash traceback) to path.

    append=True keeps earlier sessions in the same file (each one starts with its command and date).
    """
    with open(path, "a" if append else "w", encoding="utf-8") as log:
        if append and log.tell():
            log.write("\n" + "=" * 100 + "\n")
        log.write(f"$ {' '.join(sys.argv)}\n# {datetime.now(timezone.utc).isoformat()}\n")
        old = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old[0], log), _Tee(old[1], log)
        try:
            yield
        except BaseException:
            log.write(traceback.format_exc())  # Python itself prints it to the console.
            raise
        finally:
            sys.stdout, sys.stderr = old


def peak_memory(device):
    """CUDA allocated bytes, or the OS high-water mark for the CPU process."""
    if device.type == "cuda":
        return {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
        )
        if not ok:
            raise ctypes.WinError()
        peak = counters.PeakWorkingSetSize
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return {"process_peak_rss_bytes": peak}
