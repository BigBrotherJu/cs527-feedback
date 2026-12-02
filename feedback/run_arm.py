"""Run one agent attempt at a task in one feedback arm.

    python3 -m feedback.run_arm <task_id> <arm> <out_dir> [-c SPEC ...]
        [--gpu N] [--gpu-host USER@HOST SSH_KEY] [options]

The run is cs527_project's reference agent run (agents.mini_swe_agent.run)
with the arm's dispatcher policy (arms.py), the arm's tools on the agent's
PATH, this experiment's templates (config.yaml) and the arm's Tools section.
meta.json gets the arm as its label, plus the arm, the profiling check and
this repository's commit, and from ArmPolicy.metadata the ncu-summary
summarizer's token usage and cost, and any mention of profilers or GPU timing
APIs in the agent's commands or final patch.
"""

import argparse
import json
from pathlib import Path

import litellm

from agents.mini_swe_agent.run import load_config, run_agent
from benchmark.core import Gpu, Task
from benchmark.agent_env.workspace import git_commit
from feedback.arms import (ARMS, FEEDBACK, SUMMARY_PROMPT, ArmPolicy,
                           tool_scripts, tools_prompt)


def require_profiling_admin_only(host):
    """Exit unless <host>'s driver restricts GPU performance counters to
    admins (RmProfilingAdminOnly: 1). Only then does leaving out --cap-add
    SYS_ADMIN keep ncu from an arm without profile; with 0, ncu works in
    every container.

    How to set:
        echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=1' \\
            | sudo tee /etc/modprobe.d/nvidia-profiling.conf
        sudo update-initramfs -u
        sudo reboot
    """
    params = "/proc/driver/nvidia/params"  # the NVIDIA driver's parameters
    value = None
    for line in host.read(params).splitlines():
        if line.startswith("RmProfilingAdminOnly:"):
            value = line.split(":", 1)[1].strip()
    if value != "1":
        raise SystemExit(f"RmProfilingAdminOnly on {host} is {value!r}, "
                         "not 1: ncu would work without SYS_ADMIN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("arm", choices=list(ARMS))
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("-c", "--config", action="append", default=[],
                    metavar="SPEC",
                    help="mini-swe-agent config on top of cs527_project's "
                         "config.yaml and this experiment's, as mini's -c: "
                         "a yaml file or key=value; repeatable. The "
                         "ncu-summary summarizer uses the same model")
    ap.add_argument("--profiling-check",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="refuse to run unless the host restricts "
                         "performance counters to admins "
                         "(--no-profiling-check skips it, for pilots only)")
    ap.add_argument("--keep-work", action="store_true")
    Gpu.add_args(ap)
    a = ap.parse_args()

    gpu = Gpu.from_args(a)
    task = Task(a.task_id)
    if a.profiling_check:
        # GPU workers for run_tests and bench run the agent's code without
        # SYS_ADMIN; a host that restricts performance counters to admins
        # keeps that code from profiling itself.
        require_profiling_admin_only(gpu.host)
    config = load_config(FEEDBACK / "config.yaml", *a.config)
    model = config["model"]

    def summarize(report):
        resp = litellm.completion(
            model=model["model_name"], **model.get("model_kwargs", {}),
            messages=[
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": report}])
        usage = {k: getattr(resp.usage, k, None)
                 for k in ("prompt_tokens", "completion_tokens",
                           "total_tokens")}
        # In dollars, as mini-swe-agent computes the agent's cost.
        usage["cost"] = litellm.cost_calculator.completion_cost(
            resp, model=model["model_name"])
        return resp.choices[0].message.content, usage

    out = a.out_dir.resolve()
    tools = out / "tools"
    tools.mkdir(parents=True)
    for name, script in tool_scripts(a.arm).items():
        (tools / name).write_text(script)
        (tools / name).chmod(0o755)

    policy = ArmPolicy(a.arm, task, summarize)
    task_text = task.prompt + tools_prompt(a.arm, task.config.profile.shape)
    meta = run_agent(
        task, gpu, out, config, label=a.arm, policy=policy,
        task_text=task_text, bins=[tools], keep_work=a.keep_work,
        meta_extra={"arm": a.arm, "profiling_check": a.profiling_check,
                    "feedback_version": git_commit(FEEDBACK.parent)})
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
