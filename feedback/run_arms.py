"""Run <runs_per_arm> attempts per arm at a task on one GPU, started in
alternating arm order (correctness-1, timing-1, ..., correctness-2, ...) so
no arm runs all of its attempts first.

    python3 -m feedback.run_arms <task_id> <gpu_index> <runs_per_arm>
        [out_root] [options] [-- run_arm.py options]
    e.g. ~/mswea/bin/python -m feedback.run_arms c3f7334d4 0 3 ~/runs
        -- -c model.model_kwargs.reasoning_effort=medium

Runs land in <out_root>/<task_id>/<arm>-<k> (log: <arm>-<k>.log beside it);
a run that already has meta.json is skipped, so the script can be restarted.
Agents share the GPU through their dispatchers' per-GPU lock. Each builds
with the task's max_jobs compile jobs (task.toml), and cores / max_jobs
agents run at a time. Evaluate the runs with cs527_project's
benchmark.evaluation.runs, which groups them by arm.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.core import Task
from feedback.arms import ARMS, FEEDBACK


def main():
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("task_id")
    ap.add_argument("gpu")
    ap.add_argument("runs", type=int)
    ap.add_argument("out_root", nargs="?", type=Path,
                    default=Path.home() / "runs")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS),
                    default=list(ARMS),
                    help="arms to run, in this order within each round")
    ap.add_argument("--stagger", type=float, default=10,
                    help="seconds between starts")
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter with mini-swe-agent installed")
    a = ap.parse_args(argv)
    out_dir = a.out_root.resolve() / a.task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    max_jobs = Task(a.task_id).config.max_jobs
    parallel = max(1, os.cpu_count() // max_jobs)
    print(f"== {os.cpu_count()} cores / {max_jobs} jobs -> {parallel} "
          "agents at a time", flush=True)

    todo = []
    for k in range(1, a.runs + 1):
        for arm in a.arms:
            name = f"{arm}-{k}"
            out = out_dir / name
            meta = out / "meta.json"
            error = (json.loads(meta.read_text()).get("error")
                     if meta.exists() else None)
            if error:
                print(f"== {name}: failed earlier ({error}); delete {out} "
                      "to rerun it", file=sys.stderr)
            elif meta.exists():
                print(f"== {name}: done earlier, skipping", flush=True)
            elif out.exists():
                print(f"== {name}: {out} exists without meta.json "
                      "(crashed?), skipping", file=sys.stderr)
            else:
                todo.append((name, arm, out))

    started = threading.Lock()  # one start at a time, --stagger apart
    failed = []  # runs that exited non-zero

    def run(name, arm, out):
        with started:
            print(f"== {name}: start -> {out}", flush=True)
            with open(out_dir / f"{name}.log", "w") as log:
                p = subprocess.Popen(
                    [a.python, "-m", "feedback.run_arm", a.task_id, arm, out,
                     "--gpu", a.gpu, *passthrough],
                    cwd=FEEDBACK.parent, stdout=log,
                    stderr=subprocess.STDOUT)
            time.sleep(a.stagger)
        returncode = p.wait()
        print(f"== {name}: done (exit {returncode})", flush=True)
        if returncode:
            failed.append(name)

    # At most parallel runs at once; result() re-raises a thread's error.
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for future in [pool.submit(run, *job) for job in todo]:
            future.result()
    if failed:
        sys.exit(f"failed: {', '.join(sorted(failed))} (see their logs)")


if __name__ == "__main__":
    main()
