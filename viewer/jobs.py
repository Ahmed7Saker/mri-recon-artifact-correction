"""Batch runs started from the viewer: one step or the whole study, in the background."""
import subprocess
import sys
import threading
import time
from collections import deque

import torch

from mrisim.config import ROOT
from viewer.results import SOURCES, STEPS


class BatchJob:
    """Runs the steps one after the other, each in its own process, and keeps the latest output lines."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lines = deque(maxlen=250)
        self._process = None
        self._stop = False
        self._state = {"running": False, "target": None, "quick": False, "returncode": None}
        self._started = self._finished = None

    def start(self, target, quick=False):
        """target: a step name, or "all"."""
        if target not in (*STEPS, "all"):
            raise ValueError(f"unknown step {target!r}")
        options = ["--quick"] * bool(quick) + ["--cpu"] * (not torch.cuda.is_available())
        steps = STEPS if target == "all" else (target,)
        with self._lock:
            if self._state["running"]:
                raise RuntimeError(f"{self._state['target']} is still running")
            self._state = {"running": True, "target": target, "quick": bool(quick), "returncode": None}
            self._started, self._finished, self._stop = time.time(), None, False
            self._lines.clear()
        threading.Thread(target=self._run, args=(steps, options), daemon=True).start()

    def stop(self):
        with self._lock:
            self._stop = True
            if self._process is not None:
                self._process.terminate()

    def snapshot(self):
        with self._lock:
            seconds = None if self._started is None else round((self._finished or time.time()) - self._started, 1)
            return {**self._state, "duration_s": seconds, "lines": list(self._lines)}

    def _run(self, steps, options):
        code = -1
        try:
            for step in steps:
                code = self._run_step(step, options)
                if code or self._stop:
                    break
            else:
                code = self._run_step("summary", [])
        except OSError as error:
            self._lines.append(f"ERROR: {error}")
        finally:
            with self._lock:
                self._state.update(running=False, returncode=code)
                self._finished = time.time()

    def _run_step(self, step, options):
        command = [sys.executable, "-u", "-W", "ignore", "-m", f"steps.{step}", *options]
        with self._lock:
            if self._stop:
                return -1
            self._process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, encoding="utf-8", errors="replace")
        output = []
        for line in self._process.stdout:
            output.append(line)
            with self._lock:
                self._lines.append(line.rstrip())
        code = self._process.wait()
        with self._lock:
            self._process = None
        if code == 0:                                   # a stopped or failed run keeps the log of the last good one
            log_file = SOURCES["outputs"] / "logs" / f"{step}.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text("".join(output), encoding="utf-8")
        return code
