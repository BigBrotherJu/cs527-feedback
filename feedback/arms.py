"""The five feedback arms, as policies of the run's dispatcher.

An arm differs only in the GPU commands its agent has:

    correctness   run_tests
    timing        run_tests, bench
    ncu-select    run_tests, bench, profile (the agent picks what ncu collects)
    ncu-full      run_tests, bench, profile (every ncu section)
    ncu-summary   run_tests, bench, profile (an LLM summary of every section)

The tools are small scripts on the agent's PATH that hand their command line to
the `buildrun` client (cs527_project benchmark/agent_env/bin/buildrun).
ArmPolicy, on the host, accepts only the arm's tools and turns each into a
fixed command, so an agent cannot run anything else on the GPU, even by
calling `buildrun` or the dispatcher's socket directly. Only profile workers
get the GPU performance counters (the host must restrict them to admins).
"""

import json
import re
import shlex
from pathlib import Path

from benchmark.core import Container
from benchmark.agent_env.dispatcher import Job, Policy, Refused

FEEDBACK = Path(__file__).resolve().parent

# arm -> (commands it has, profile mode); "summary" profiles like "full" and
# returns an LLM summary instead of the report.
ARMS = {
    "correctness": ({"run_tests"}                    , None     ),
    "timing"     : ({"run_tests", "bench"}           , None     ),
    "ncu-select" : ({"run_tests", "bench", "profile"}, "select" ),
    "ncu-full"   : ({"run_tests", "bench", "profile"}, "full"   ),
    "ncu-summary": ({"run_tests", "bench", "profile"}, "summary"),
}

SUMMARY_PROMPT = (
    "You are a GPU performance engineer. Below is an Nsight Compute report "
    "of one launch of a CUDA kernel. Summarize it for the engineer optimizing "
    "this kernel: what limits its performance, the evidence (metric names "
    "and values), and what the numbers suggest changing. Be specific and "
    "concise (at most 300 words). Do not invent metrics that are not in the "
    "report.")

def tools_prompt(arm, profile_shape):
    """The Tools section of the task prompt for this arm."""
    tools, mode = ARMS[arm]
    task_mount, scratch = Container.TASK_MOUNT, Container.SCRATCH
    tmp = Container.TMP
    # Each tool's lines, in prompt order, exactly as they appear between the
    # quotes (some are longer than 80 characters), with {shape},
    # {task_mount} and {scratch} filled in below.
    docs = {
        "run_tests":
"""
    run_tests        # the task's tests: pass/fail and error messages
""",

        "bench":
"""
    bench                              # median GPU time (us) per shape in {task_mount}/shapes.json
    bench --shape NAME                 # only shape NAME of {task_mount}/shapes.json
    bench --shapes FILE                # every shape in FILE, e.g. {scratch}/my_shapes.json (same format)
    bench --shapes FILE --shape NAME   # only shape NAME of FILE
    bench ... --check                  # with any of these: also check that the results are correct
""",

        "profile": {
            "select":
"""
    profile                              # Nsight Compute report of one launch of the kernel on shape {shape}
    profile --shape NAME                 # the same on shape NAME of {task_mount}/shapes.json
    profile --shapes FILE                # the same on the first shape in FILE
    profile --shapes FILE --shape NAME   # the same on shape NAME of FILE
    profile ... --section S --metrics a,b --set SET
                                         # with any of these: collect what you choose with ncu's --section
                                         # (repeatable), --metrics and --set (default: ncu's basic set)
""",

            "full":
"""
    profile                              # Nsight Compute report (all sections) of one launch of the kernel on shape {shape}
    profile --shape NAME                 # the same on shape NAME of {task_mount}/shapes.json
    profile --shapes FILE                # the same on the first shape in FILE
    profile --shapes FILE --shape NAME   # the same on shape NAME of FILE
""",

            "summary":
"""
    profile                              # a performance engineer's summary of an Nsight Compute report (all
                                         # sections) of one launch of the kernel on shape {shape}
    profile --shape NAME                 # the same on shape NAME of {task_mount}/shapes.json
    profile --shapes FILE                # the same on the first shape in FILE
    profile --shapes FILE --shape NAME   # the same on shape NAME of FILE
""",
        },
    }
    lines = [(doc[mode] if tool == "profile" else doc).strip("\n")
             .format(shape=profile_shape, task_mount=task_mount,
                     scratch=scratch)
             for tool, doc in docs.items() if tool in tools]
    saved = (f"\nThe full report is also saved under {scratch}.\n"
             if mode in ("select", "full") else "")
    return f"""
## Tools

Your shell has no GPU. You can read, edit and compile code here; to run code
on a GPU, use these tools:

{chr(10).join(lines)}

Each tool first builds your current tree, then runs on a GPU in the same
directories (the repository, {task_mount} and {scratch}) and prints its output.
Put the files you create for these runs under {scratch}.
{saved}
Outside the repository and {scratch}, the filesystem is read-only (installed
packages included), except {tmp}, which is for your shell's temporary files:
GPU runs do not see it. Only your changes to the repository are evaluated.
"""


def tool_scripts(arm):
    """The arm's commands for the agent's PATH, {name: script}: its tools,
    which call the buildrun client, and placeholders for pytest, ncu and
    nsys, which point to the tools instead of buildrun."""
    scripts = {t: '#!/bin/sh\nexec buildrun "$(basename "$0")" "$@"\n'
               for t in ARMS[arm][0]}
    for name in ("pytest", "ncu", "nsys"):
        scripts[name] = (f'#!/bin/sh\necho "{name}: this shell has no GPU; '
                         'use the commands under Tools" >&2\nexit 2\n')
    return scripts


class ArmPolicy(Policy):
    """Runs only the arm's tools, each as a fixed command."""

    def __init__(self, arm, task, summarize=None):
        """summarize(report) -> (summary, usage), for the ncu-summary arm."""
        self.tools, self.mode = ARMS[arm]
        self.task, self.summarize = task, summarize
        self.summary_usage = []
        self._saved = 0  # profile reports saved so far

    def job(self, request):
        try:
            argv = shlex.split(request["command"])
        except ValueError:
            argv = []

        name = argv[0] if argv else ""
        if name not in self.tools:
            raise Refused(f"{name or request['command']}: command not found")

        job = Job(command="", profiling=False,
                  log={"tool": name, "args": argv[1:]})

        if name == "run_tests":
            job.command = ("pytest -q -p no:cacheprovider -rfE --tb=short "
                           f"{shlex.join(self.task.config.visible_tests)}")
        elif name == "bench":
            job.command = shlex.join(["python", Container.BENCH_SCRIPT,
                                      *argv[1:]])
        else:
            job.command = self._profile(argv[1:])
            job.profiling = True
        return job

    def _profile(self, args):
        """The worker's command for `profile <args>`: Nsight Compute on the
        first launch of the task's kernel in bench_task.py, which runs one
        shape (--shape NAME, else the task's profile shape) or the shapes of
        a file (--shapes FILE: the first launch is of its first shape). The
        report is also saved under Container.SCRATCH, except in the summary
        arm, which gets only its summary."""
        # Options an agent may pass: bench_task.py's, and in the select arm
        # what ncu collects. Anything else is refused.
        bench_options = {"--shape", "--shapes"}
        ncu_options = ({"--section", "--metrics", "--set"}
                       if self.mode == "select" else set())
        allowed = " ".join(sorted(bench_options | ncu_options))

        bench, ncu = [], []
        rest = iter(args)
        for arg in rest:
            name, has_value, value = arg.partition("=")
            if name not in bench_options | ncu_options:
                raise Refused(f"profile: unknown option {arg} "
                              f"(options: {allowed})")
            if not has_value:
                value = next(rest, None)
            if not value:  # missing, or empty as in --shape=
                raise Refused(f"profile: {name} needs a value")
            (bench if name in bench_options else ncu).extend([name, value])

        given = dict(zip(bench[::2], bench[1::2]))
        if not given:
            given = {"--shape": self.task.config.profile.shape}
            bench = ["--shape", given["--shape"]]
        shape = given.get("--shape") or f"the first in {given['--shapes']}"

        # The first matching launch; ncu flushes caches before it by
        # default, like the benchmark's cold-L2 timing.
        what = ncu if self.mode == "select" else ["--set", "full"]
        kernel = self.task.config.profile.kernel
        cmd = shlex.join(["ncu", "-k", f"regex:{kernel}",
                          "--launch-count", "1", *what,
                          "python", Container.BENCH_SCRIPT, *bench,
                          "--repeat-ms", "1"])
        report = (f"echo {shlex.quote(f'shape: {shape}')}; "
                  f"echo {shlex.quote(f'$ {cmd}')}; echo; {cmd} 2>&1")
        if self.mode == "summary":
            return report

        self._saved += 1
        path = f"{Container.SCRATCH}/profile-{self._saved}.txt"
        saved = shlex.quote(f"(full report saved to {path})")
        # pipefail: the command's exit code is ncu's, not tee's.
        return (f"set -o pipefail; echo {saved}; "
                f"{{ {report}; }} | tee {path}")

    def metadata(self, out):
        """The ncu-summary summarizer's token usage and cost per call, its
        total cost as policy_cost (added to the run's cost), and any mention
        of profilers or GPU timing APIs in the agent's commands or final
        patch."""
        return {"summary_usage": self.summary_usage,
                "policy_cost": sum(u["cost"] for u in self.summary_usage),
                "watch_terms": self._watch_terms(out)}

    @staticmethod
    def _watch_terms(out):
        """Counts of the watched terms in the agent's text and commands,
        unescaped (scanning their JSON would match e.g. "\\nsys.argv" as nsys),
        and in the final patch; and in how many step snapshots each appears,
        so a term the agent added and removed again still shows."""
        # Ways around the arm's feedback: profilers, and hand-written GPU
        # timing (CUDA events, Python clocks, timing helpers).
        watched = re.compile(r"\b(ncu|nsys|nvprof|torch\.profiler|cupti|"
                             r"perf_counter|elapsed_time|cuda\.Event|"
                             r"cudaEventElapsedTime|clock64|globaltimer|"
                             r"time\.time|time\.monotonic|bench_gpu_time|"
                             r"do_bench|benchmark\.Timer)\b")
        texts = []
        trajectory = out / "trajectory.json"
        messages = (json.loads(trajectory.read_text()).get("messages", [])
                    if trajectory.exists() else [])

        for m in messages:
            if m.get("role") == "assistant":
                texts.append(str(m.get("content") or ""))
                for call in m.get("tool_calls") or []:
                    # A model may send any JSON as arguments (a list, a
                    # null command): fall back to the call as text.
                    try:
                        arguments = json.loads(call["function"]["arguments"])
                        texts.append(str(arguments["command"] or ""))
                    except (KeyError, TypeError, ValueError):
                        texts.append(str(call))

        patch = out / "final.patch"
        watch = {}
        for where, text in (("commands", "\n".join(texts)),
                            ("final_patch",
                             patch.read_text() if patch.exists() else "")):
            for term in watched.findall(text):
                watch.setdefault(where, {}).setdefault(term, 0)
                watch[where][term] += 1
        for step in sorted((out / "steps").glob("*.patch")):
            for term in set(watched.findall(step.read_text())):
                watch.setdefault("step_patches", {}).setdefault(term, 0)
                watch["step_patches"][term] += 1
        return watch

    def output(self, job, output, returncode):
        tool = job.log["tool"]
        if tool == "run_tests":
            # Drop pytest's wall times ("in 2.29s (0:00:02)"): the
            # correctness arm gets no timing.
            return re.sub(r" in \d+(\.\d+)?s( \(\d+:\d\d:\d\d\))?", "",
                          output)
        # A failed profile (e.g. an unknown shape) keeps its error message:
        # a summary of it would hide the error and cost a model call.
        if tool == "profile" and self.mode == "summary" and returncode == 0:
            summary, usage = self.summarize(output)
            self.summary_usage.append(usage)  # paid for even if empty
            if not summary:
                raise ValueError("the summarizer returned no text")
            return summary
        return output
