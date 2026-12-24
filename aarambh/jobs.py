"""One background engine run per distinct input, shared by every session."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np


class AnalysisJob:
    """One engine run. Outlives the browser script run that started it."""

    def __init__(self) -> None:
        self.progress: tuple[float, str] = (0.0, "Queued")
        self.future: Future | None = None

    def report(self, fraction: float, text: str) -> None:
        self.progress = (max(self.progress[0], min(float(fraction), 1.0)), text)


class JobRegistry:
    """Runs each distinct analysis once per server process.

    Streamlit abandons and restarts the script on every interaction, so an engine
    run living inside the script restarts from zero whenever the user touches a
    control, refreshes, or reconnects. Here the run lives in a worker thread keyed
    by its inputs: every script run asking for the same analysis attaches to the
    same job, whether it is queued, half-way or finished.
    """

    def __init__(self, max_jobs: int = 8, workers: int = 2) -> None:
        self._jobs: OrderedDict[str, AnalysisJob] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aarambh")
        self._max_jobs = max_jobs

    def submit(self, key: str, run) -> AnalysisJob:
        """Return the job for `key`, starting ``run(report)`` if there is none."""
        with self._lock:
            job = self._jobs.get(key)
            failed = job is not None and job.future.done() and job.future.exception()
            if job is None or failed:
                job = AnalysisJob()
                job.future = self._pool.submit(run, job.report)
                self._jobs[key] = job
            self._jobs.move_to_end(key)
            finished = [k for k, j in self._jobs.items() if j.future.done() and k != key]
            for old in finished[: max(len(self._jobs) - self._max_jobs, 0)]:
                del self._jobs[old]
            return job


def analysis_key(features: list[str], *arrays: np.ndarray | None) -> str:
    """Fingerprint of everything the engine sees, including its own source."""
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.read_bytes())
    digest.update("\x1f".join(features).encode())
    for array in arrays:
        digest.update(b"-" if array is None else np.ascontiguousarray(array, dtype=float).tobytes())
        digest.update(b"|")
    return digest.hexdigest()
