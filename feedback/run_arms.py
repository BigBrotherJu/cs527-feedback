"""Run <runs_per_arm> attempts per arm at a task on one GPU, --parallel at a
time, started in alternating arm order (correctness-1, timing-1, ...,
correctness-2, ...) so no arm runs all of its attempts first.

    python3 -m feedback.run_arms <task_id> <gpu_index> <runs_per_arm>
        [out_root] [options] [-- run_arm.py options]
    e.g. ~/mswea/bin/python -m feedback.run_arms c3f7334d4 0 3 ~/runs
        --parallel 3 -- -c model.model_kwargs.reasoning_effort=medium

Runs land in <out_root>/<task_id>/<arm>-<k> (log: <arm>-<k>.log beside it);
a run that already has meta.json is skipped, so the script can be restarted.
Agents share the GPU through their dispatchers' per-GPU lock; each builds
with MAX_JOBS = cores / --parallel. Evaluate the runs with cs527_project's
benchmark.evaluation.runs, which groups them by arm.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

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
    ap.add_argument("--parallel", type=int, default=1, help="agents at a time")
    ap.add_argument("--stagger", type=float, default=10,
                    help="seconds between starts")
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter with mini-swe-agent installed")
    a = ap.parse_args(argv)
    out_dir = a.out_root.resolve() / a.task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    max_jobs = max(2, os.cpu_count() // a.parallel)

    running = {}  # name -> process

    def reap(until_below):
        while True:
            for name, p in list(running.items()):
                if p.poll() is not None:
                    print(f"== {name}: done (exit {p.returncode})", flush=True)
                    del running[name]
            if len(running) < until_below:
                return
            time.sleep(2)

    for k in range(1, a.runs + 1):
        for arm in a.arms:
            name = f"{arm}-{k}"
            out = out_dir / name
            if (out / "meta.json").exists():
                print(f"== {name}: done earlier, skipping", flush=True)
                continue
            if out.exists():
                print(f"== {name}: {out} exists without meta.json "
                      "(crashed?), skipping", file=sys.stderr)
                continue
            reap(a.parallel)
            print(f"== {name}: start -> {out}", flush=True)
            with open(out_dir / f"{name}.log", "w") as log:
                running[name] = subprocess.Popen(
                    [a.python, "-m", "feedback.run_arm", a.task_id, arm, out,
                     "--gpu", a.gpu, "--max-jobs", str(max_jobs),
                     *passthrough],
                    cwd=FEEDBACK.parent, stdout=log,
                    stderr=subprocess.STDOUT)
            time.sleep(a.stagger)
    reap(1)


if __name__ == "__main__":
    main()
