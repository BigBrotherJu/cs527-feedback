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
PROFILE_BIN = "/feedback/bin"  # feedback/container inside profile workers

# arm -> (commands it has, profile mode); "summary" profiles like "full" and
# returns an LLM summary instead of the report.
ARMS = {
    "correctness": ({"run_tests"}, None),
    "timing": ({"run_tests", "bench"}, None),
    "ncu-select": ({"run_tests", "bench", "profile"}, "select"),
    "ncu-full": ({"run_tests", "bench", "profile"}, "full"),
    "ncu-summary": ({"run_tests", "bench", "profile"}, "summary"),
}
TOOLS = ("run_tests", "bench", "profile")

# Options of profile_task.py an agent may pass, per profile mode. Anything
# else (e.g. --save, which would let the summary arm read the full report) is
# refused.
PROFILE_OPTIONS = {
    "select": {"--shape", "--shapes", "--section", "--metrics", "--set"},
    "full": {"--shape", "--shapes"},
    "summary": {"--shape", "--shapes"},
}

# pytest wall times ("in 2.29s (0:00:02)"): the correctness arm gets no
# timing.
PYTEST_TIME_RE = re.compile(r" in \d+(\.\d+)?s( \(\d+:\d\d:\d\d\))?")

SUMMARY_PROMPT = (
    "You are a GPU performance engineer. Below is an Nsight Compute report "
    "of one launch of a CUDA kernel. Summarize it for the engineer optimizing "
    "this kernel: what limits its performance, the evidence (metric names "
    "and values), and what the numbers suggest changing. Be specific and "
    "concise (at most 300 words). Do not invent metrics that are not in the "
    "report.")

# Each tool's lines in the prompt. Some prompt lines are longer than 80
# characters, so they are split over adjacent string literals.
_PAD = " " * 21  # aligns the "#" comments of the profile entries
TOOLS_DOC = {
    "run_tests": ("    run_tests        # the task's tests: pass/fail and "
                  "error messages"),
    "bench": ("    bench            # median GPU time (us) per shape in "
              f"{Container.TASK_MOUNT}/shapes.json\n"
              "    bench --check    # plus a check against a torch reference\n"
              f"    bench --shapes {Container.SCRATCH}/my_shapes.json   "
              "# your own shapes, same format"),
    "profile": {
        "select": ("    profile [--shape NAME | --shapes FILE] "
                   "[--section S ...] [--metrics a,b] [--set SET]\n"
                   f"{_PAD}# Nsight Compute report of one launch of the "
                   "kernel on one shape\n"
                   f"{_PAD}# (default {{shape}}); you choose what to "
                   "collect\n"
                   f"{_PAD}# (ncu's --section/--metrics/--set; "
                   "default: basic)"),
        "full": ("    profile [--shape NAME | --shapes FILE]\n"
                 f"{_PAD}# Nsight Compute report (all sections) of one "
                 "launch of the kernel\n"
                 f"{_PAD}# on one shape (default {{shape}})"),
        "summary": ("    profile [--shape NAME | --shapes FILE]\n"
                    f"{_PAD}# summary of an Nsight Compute report "
                    "(all sections) of one launch\n"
                    f"{_PAD}# of the kernel on one shape "
                    "(default {shape}), written by a\n"
                    f"{_PAD}# performance engineer"),
    },
}


def tools_prompt(arm, profile_shape):
    """The Tools section of the task prompt for this arm."""
    tools, mode = ARMS[arm]
    lines = [TOOLS_DOC[t][mode].format(shape=profile_shape)
             if t == "profile" else TOOLS_DOC[t]
             for t in TOOLS if t in tools]
    saved = (f"\nThe full report is also saved under {Container.SCRATCH}.\n"
             if mode in ("select", "full") else "")
    scratch, tmp = Container.SCRATCH, Container.TMP
    return f"""
## Tools

Your shell has no GPU. You can edit and compile here, but code runs on a GPU
only through the commands below. Each builds your current tree, runs on a GPU
and prints the result. Put any files they read under {Container.SCRATCH}.

{chr(10).join(lines)}
{saved}
Outside the repository and {scratch}, the filesystem is read-only (installed
packages included), except {tmp}, which is for your shell's temporary files:
the tools do not see it. Only your changes to the repository are evaluated.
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


# Ways around the arm's feedback: profilers, and hand-written GPU timing.
WATCH_RE = re.compile(r"\b(ncu|nsys|nvprof|torch\.profiler|cupti|"
                      r"perf_counter|elapsed_time|cuda\.Event|"
                      r"cudaEventElapsedTime|clock64|globaltimer)\b")


def watch_terms(out):
    """Counts of WATCH_RE terms in the agent's text and commands, unescaped
    (scanning their JSON would match e.g. "\\nsys.argv" as nsys), and in the
    final patch."""
    texts = []
    trajectory = out / "trajectory.json"
    messages = (json.loads(trajectory.read_text()).get("messages", [])
                if trajectory.exists() else [])
    for m in messages:
        if m.get("role") == "assistant":
            texts.append(str(m.get("content") or ""))
            for call in m.get("tool_calls") or []:
                try:
                    arguments = json.loads(call["function"]["arguments"])
                    texts.append(arguments.get("command", ""))
                except (KeyError, TypeError, ValueError):
                    texts.append(str(call))
    patch = out / "final.patch"
    watch = {}
    for where, text in (("commands", "\n".join(texts)),
                        ("final_patch",
                         patch.read_text() if patch.exists() else "")):
        for term in WATCH_RE.findall(text):
            watch.setdefault(where, {}).setdefault(term, 0)
            watch[where][term] += 1
    return watch


class ArmPolicy(Policy):
    """Runs only the arm's tools, each as a fixed command."""

    def __init__(self, arm, task, summarize=None):
        """summarize(report) -> (summary, usage), for the ncu-summary arm."""
        self.tools, self.mode = ARMS[arm]
        self.task, self.summarize = task, summarize
        self.summary_usage = []
        if "profile" in self.tools:
            self.worker_mounts = {PROFILE_BIN: (FEEDBACK / "container", True)}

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
            job.env = {"PROFILE_BENCH": Container.BENCH_SCRIPT,
                       "PROFILE_SHAPES": f"{Container.TASK_MOUNT}/shapes.json",
                       "PROFILE_SAVE_DIR": Container.SCRATCH}
        return job

    def _profile(self, args):
        options = {x.split("=")[0] for x in args if x.startswith("-")}
        refused = sorted(options - PROFILE_OPTIONS[self.mode])
        if refused:
            allowed = " ".join(sorted(PROFILE_OPTIONS[self.mode]))
            raise Refused(f"profile: unknown option {refused[0]} "
                          f"(options: {allowed})")
        extra = ["--save"] if self.mode != "summary" else []
        if not {"--shape", "--shapes"} & options:
            extra += ["--shape", self.task.config.profile.shape]
        mode = "full" if self.mode == "summary" else self.mode
        return shlex.join(["python", f"{PROFILE_BIN}/profile_task.py", mode,
                           self.task.config.profile.kernel, *args, *extra])

    def metadata(self, out):
        """The ncu-summary summarizer's token usage, and any mention of
        profilers or GPU timing APIs in the agent's commands or final
        patch."""
        return {"summary_usage": self.summary_usage,
                "watch_terms": watch_terms(out)}

    def output(self, job, output, returncode):
        tool = job.log["tool"]
        if tool == "run_tests":
            return PYTEST_TIME_RE.sub("", output)
        if tool == "profile" and self.mode == "summary":
            summary, usage = self.summarize(output)
            self.summary_usage.append(usage)
            return summary
        return output
