#!/usr/bin/env python3
"""Wait for the GPU to free up, then run Tasks 4 and 5 unattended.

Start it now, while something else is still training. It waits, then works.

    # wait for whatever is on the GPU to finish, then run everything
    python scripts/gpu_queue.py --csv data/IMDB-Dataset.csv

    # if you know the PID of the job holding the GPU, wait on that instead
    python scripts/gpu_queue.py --csv data/IMDB-Dataset.csv --wait-pid 12345

    # start immediately, no waiting
    python scripts/gpu_queue.py --csv data/IMDB-Dataset.csv --no-wait

Two ways to wait
----------------
``--wait-pid`` is the reliable one: it blocks until that specific process
exits. Use it when you know which process holds the GPU.

Without it, the queue polls free GPU memory and starts once enough has been
free for a sustained period. The hold-down matters: memory dips briefly between
epochs and at checkpoint boundaries, and a naive single-sample check would fire
straight into a job that is still running.

Everything is resumable. Each ablation run writes its own JSON, and ``--resume``
skips ones already done, so an interrupted queue picks up where it stopped
rather than starting over.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


class Tee:
    """Write to stdout and to the log file at once, line-buffered."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", buffering=1, encoding="utf-8")

    def write(self, text: str) -> None:
        sys.__stdout__.write(text)
        sys.__stdout__.flush()
        self.fh.write(text)

    def flush(self) -> None:
        sys.__stdout__.flush()
        self.fh.flush()


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


# ---------------------------------------------------------------------------
# GPU state
# ---------------------------------------------------------------------------


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def gpu_memory_mib(index: int = 0) -> Optional[tuple]:
    """Return ``(used_mib, total_mib)`` for one GPU, or None if unreadable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).decode()
        used, total = (int(x.strip()) for x in out.strip().split(","))
        return used, total
    except Exception:
        return None


def gpu_processes(index: int = 0) -> List[tuple]:
    """Processes currently holding GPU memory, as (pid, name, used_mib)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).decode().strip()
    except Exception:
        return []

    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1], int(parts[2])))
    return rows


def report_gpu_occupants(index: int = 0) -> None:
    """Show what is on the GPU, so the user can confirm what we are waiting for."""
    procs = gpu_processes(index)
    if not procs:
        log("no compute processes currently on the GPU")
        return
    log(f"currently on GPU {index}:")
    for pid, name, mib in procs:
        log(f"    PID {pid:<8} {mib:>7} MiB  {name}")
    log("  (if one of these is the job to wait for, --wait-pid <PID> is more")
    log("   reliable than watching memory)")


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)          # signal 0 tests existence without touching it
    except ProcessLookupError:
        return False
    except PermissionError:
        return True              # exists, owned by someone else
    return True


def wait_for_pid(pid: int, poll_seconds: int = 60) -> None:
    log(f"waiting for PID {pid} to exit (polling every {poll_seconds}s)")
    waited = 0
    while pid_alive(pid):
        time.sleep(poll_seconds)
        waited += poll_seconds
        if waited % 1800 == 0:
            log(f"  still waiting on PID {pid} ({waited // 60} min so far)")
    log(f"PID {pid} has exited")


def wait_for_free_gpu(
    index: int = 0,
    free_fraction: float = 0.80,
    hold_down_seconds: int = 180,
    poll_seconds: int = 60,
    timeout_hours: float = 48.0,
) -> bool:
    """Block until the GPU has been mostly free for ``hold_down_seconds``.

    The hold-down is the point. GPU memory dips between epochs and around
    checkpointing, so a single sample can easily catch a running job mid-breath
    and start a second job on top of it. Requiring the memory to *stay* free
    avoids colliding with the ASR run.
    """
    if not nvidia_smi_available():
        log("nvidia-smi not found; cannot detect GPU state, starting immediately")
        return True

    reading = gpu_memory_mib(index)
    if reading is None:
        log("could not read GPU memory; starting immediately")
        return True

    used, total = reading
    threshold = total * (1.0 - free_fraction)
    log(f"GPU {index}: {used}/{total} MiB used")
    report_gpu_occupants(index)
    log(f"waiting until under {threshold:.0f} MiB for {hold_down_seconds}s straight")

    deadline = time.time() + timeout_hours * 3600
    free_since: Optional[float] = None
    last_report = 0.0

    while time.time() < deadline:
        reading = gpu_memory_mib(index)
        if reading is None:
            log("lost contact with nvidia-smi; starting anyway")
            return True
        used, total = reading

        if used < threshold:
            if free_since is None:
                free_since = time.time()
                log(f"  GPU looks free ({used} MiB) -- confirming for "
                    f"{hold_down_seconds}s")
            elif time.time() - free_since >= hold_down_seconds:
                log(f"GPU free and stable at {used} MiB; starting")
                return True
        else:
            if free_since is not None:
                log(f"  GPU busy again ({used} MiB); hold-down reset")
            free_since = None

        now = time.time()
        if now - last_report > 1800:
            log(f"  still waiting: {used}/{total} MiB used")
            last_report = now

        time.sleep(poll_seconds)

    log(f"timed out after {timeout_hours}h waiting for the GPU")
    return False


# ---------------------------------------------------------------------------
# Running a stage
# ---------------------------------------------------------------------------


def run_stage(name: str, command: List[str], log_path: Path) -> bool:
    """Run one stage, streaming its output into the queue log. True on success."""
    log(f"START {name}")
    log(f"  {' '.join(command)}")
    started = time.time()

    with open(log_path, "a", buffering=1, encoding="utf-8") as fh:
        fh.write(f"\n{'=' * 70}\n{name} -- {datetime.now().isoformat()}\n{'=' * 70}\n")
        proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.__stdout__.write(line)
            sys.__stdout__.flush()
            fh.write(line)
        proc.wait()

    elapsed = timedelta(seconds=int(time.time() - started))
    if proc.returncode == 0:
        log(f"DONE  {name}  ({elapsed})")
        return True
    log(f"FAILED {name}  exit {proc.returncode}  ({elapsed})")
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=None,
                   help="local IMDb CSV; omit to use Hugging Face")
    p.add_argument("--wait-pid", type=int, default=None,
                   help="wait for this PID to exit before starting")
    p.add_argument("--no-wait", action="store_true",
                   help="start immediately")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--free-fraction", type=float, default=0.80,
                   help="fraction of GPU memory that must be free (default 0.80)")
    p.add_argument("--hold-down", type=int, default=180,
                   help="seconds the GPU must stay free before starting")
    p.add_argument("--timeout-hours", type=float, default=48.0)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--arms", nargs="+",
                   default=["padding", "heads", "pe"],
                   help="ablation arms to run")
    p.add_argument("--seq-lens", nargs="+", type=int,
                   default=[128, 256, 512, 1024])
    p.add_argument("--bench-iters", type=int, default=50)
    p.add_argument("--skip-ablations", action="store_true")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--no-resume", action="store_true",
                   help="rerun ablation cells even if their results exist")
    args = p.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = ROOT / "results" / f"queue_{stamp}.log"
    sys.stdout = Tee(log_path)

    log("=" * 60)
    log("Attention Mechanics -- queued GPU run (Tasks 4 and 5)")
    log(f"log: {log_path}")
    log("=" * 60)

    # --- wait ---
    if args.no_wait:
        log("starting immediately (--no-wait)")
    elif args.wait_pid is not None:
        report_gpu_occupants(args.gpu)
        if not pid_alive(args.wait_pid):
            log(f"PID {args.wait_pid} is not running -- nothing to wait for")
        wait_for_pid(args.wait_pid)
        log("giving the GPU 60s to release memory")
        time.sleep(60)
    else:
        if not wait_for_free_gpu(
            index=args.gpu,
            free_fraction=args.free_fraction,
            hold_down_seconds=args.hold_down,
            timeout_hours=args.timeout_hours,
        ):
            log("giving up without running anything")
            return 1

    # --- report what we are running on ---
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(args.gpu)
            major, minor = torch.cuda.get_device_capability(args.gpu)
            log(f"device: {name} (sm{major}{minor}), torch {torch.__version__}")
            if major < 8:
                log("  note: FlashAttention needs sm80+; the fused path here will")
                log("  be the memory-efficient kernel. Expected, not a problem.")
        else:
            log("WARNING: torch reports no CUDA device. Task 5 needs one for VRAM.")
    except ImportError:
        log("WARNING: torch not importable in this environment")

    csv_args = ["--csv", args.csv] if args.csv else []
    results: dict = {}

    # --- Task 4 ---
    if not args.skip_ablations:
        cmd = [
            sys.executable, "scripts/run_ablations.py",
            "--arms", *args.arms,
            "--seeds", str(args.seeds),
            "--epochs", str(args.epochs),
            *csv_args,
        ]
        if not args.no_resume:
            cmd.append("--resume")
        results["ablations"] = run_stage("Task 4: ablations", cmd, log_path)
    else:
        log("skipping Task 4")

    # --- Task 5 ---
    if not args.skip_benchmark:
        cmd = [
            sys.executable, "scripts/benchmark.py",
            "--seq-lens", *[str(x) for x in args.seq_lens],
            "--iters", str(args.bench_iters),
        ]
        results["benchmark"] = run_stage("Task 5: benchmark", cmd, log_path)
    else:
        log("skipping Task 5")

    # --- summary ---
    log("=" * 60)
    log("QUEUE FINISHED")
    for stage, ok in results.items():
        log(f"  {stage:12s} {'OK' if ok else 'FAILED'}")

    produced = sorted((ROOT / "results").glob("*.json"))
    log(f"  {len(produced)} result files in {ROOT / 'results'}")

    summary = ROOT / "results" / f"queue_{stamp}_summary.json"
    with open(summary, "w") as fh:
        json.dump(
            {
                "finished": datetime.now().isoformat(),
                "stages": results,
                "args": vars(args),
                "result_files": [p.name for p in produced],
                "log": log_path.name,
            },
            fh,
            indent=2,
        )
    log(f"  summary: {summary}")

    if all(results.values()):
        log("\nNext: the numbers are in results/. Fill in docs/benchmark_report.md")
        log("and the ablation tables, then build the Review 3 deck from them.")
    else:
        log("\nSomething failed -- check the log above. Rerunning with --resume")
        log("will skip the ablation cells that already completed.")

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    # Ctrl-C should stop the queue cleanly rather than dumping a traceback.
    signal.signal(signal.SIGINT, lambda *_: (log("interrupted"), sys.exit(130)))
    raise SystemExit(main())
