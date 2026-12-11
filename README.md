# CS527 feedback experiment

How much does each kind of feedback (correctness, timing, profiler) help a coding agent optimize a GPU kernel, and at what cost? In a *delegated* setting, where the agent is told the hotspot and the bottleneck, the same agent runs in five arms that differ only in the feedback tools it has, from test results alone to full Nsight Compute reports.

This experiment is built on [cs527-project](https://github.com/BigBrotherJu/cs527-project), the benchmark and its reference agent: it uses that project's tasks, agent environment (`benchmark.agent_env`), reference agent run (`agents.mini_swe_agent.run.run_agent()`) and evaluation, and only changes what the agent can run on the GPU, its prompt, and what is recorded.

## Arms

| arm | tools |
|---|---|
| `correctness` | `run_tests`: the visible tests, pass/fail and errors, timings removed |
| `timing` | + `bench`: median GPU time per shape, on the visible shapes or the agent's own; with `--check`, also a comparison with a PyTorch reference |
| `ncu-select` | + `profile`: Nsight Compute on one kernel launch; the agent picks sections or metrics |
| `ncu-full` | + `profile`, always with every section |
| `ncu-summary` | + `profile`, with every section, summarized by the same model before the agent sees it |

## Design

The agent works as in cs527-project's reference agent: in a CPU container without a GPU, with a dispatcher on the host that runs its GPU commands. Here:

- **The tools** (`run_tests`, `bench`, `profile`, only those of the arm) are small scripts first on the agent's PATH that hand their command line to the `buildrun` command. Placeholders for `pytest`, `ncu` and `nsys` point the agent to the tools.
- **The dispatcher's policy** (`ArmPolicy` in `feedback/arms.py`) accepts only the arm's tools and turns each into a fixed command: the task's visible tests, `bench_task.py`, or `bench_task.py` on one shape under ncu (Nsight Compute on the first launch of the task's kernel, its report also saved under `/scratch`, except in `ncu-summary`). Anything else is refused, even when the agent calls `buildrun` or the dispatcher's socket directly. `profile` accepts only the options of its arm's mode.
- **Performance counters** are given only to `profile` workers. The host must restrict them to admins, so the agent's code run by `run_tests` or `bench` cannot profile itself; `feedback.run_arm` checks this and refuses to start otherwise (`--no-profiling-check` skips the check, for pilots only).
- **The prompt** is this experiment's templates (`feedback/config.yaml`, merged on top of cs527-project's mini-swe-agent config) with the task's `TASK.md` and the arm's Tools section. The model, its arguments and the step limit come from that config, overridden with `-c` as in cs527-project; the ncu-summary summarizer uses the same model.

## Setup

On the machine that runs the agents (the GPU host, or a separate CPU machine, see `--gpu-host` below), with cs527-project cloned next to this repository:

```bash
python3 -m venv ~/mswea && ~/mswea/bin/pip install -e '../cs527-project[agent]'
export OPENAI_API_KEY=...       # e.g. in ~/.bashrc
```

On the GPU host, restrict GPU performance counters to admins (`RmProfilingAdminOnly: 1` in `/proc/driver/nvidia/params`):

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=1' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
```

Build the task images on the GPU host with cs527-project (`python3 -m benchmark.image.build <task_id> <gpu>`), and copy them to the CPU machine if there is one. Run the commands below from this directory.

## Run

```bash
~/mswea/bin/python -m feedback.run_arms <task_id> <gpu> <runs_per_arm> [out_root] [options] [-- run_arm options]
~/mswea/bin/python -m feedback.run_arms c3f7334d4 0 3 ~/runs -- -c model.model_kwargs.reasoning_effort=medium
```

Runs start in alternating arm order (`correctness-1`, `timing-1`, ..., `correctness-2`, ...) so that no arm runs all its attempts first. `--arms` selects arms; each agent compiles with the task's `max_jobs` jobs (its `task.toml`), and cores / `max_jobs` agents run at a time. Options after `--` go to `feedback.run_arm` (one run: `python -m feedback.run_arm <task_id> <arm> <out_dir>`), which takes `-c` specs for the mini-swe-agent config, cs527-project's run options (`--gpu`, `--keep-work`, and `--gpu-host user@host ssh_key` to compile on a separate CPU machine, in which case the profiling check reads the GPU machine's driver settings) and `--profiling-check`.

Each run directory `<out_root>/<task>/<arm>-<k>/` holds cs527-project's run outputs (`final.patch`, `steps/`, `trajectory.json`, `buildrun_calls.jsonl`, `meta.json`) and the arm's tool scripts (`tools/`). `meta.json` has the arm as its label, and also the arm, the profiling check, this repository's commit (`feedback_version`), and, from `ArmPolicy.metadata`, the ncu-summary summarizer's token usage and cost, and any mention of profilers or GPU timing APIs in the agent's commands, its final patch or its step snapshots (`watch_terms`): the agent's code still runs on the GPU inside the tests, so hand-written timing can be detected afterwards but not prevented.

## Evaluate

On the GPU host (after copying the runs there, if they ran on a CPU machine), with cs527-project's evaluation, which groups the runs by arm:

```bash
python3 -m benchmark.evaluation.runs c3f7334d4 ~/runs/c3f7334d4 ~/evals/c3f7334d4 0 5
```
