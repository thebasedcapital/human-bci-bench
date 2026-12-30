#!/usr/bin/env python3
"""Isolated Blind Experimentalist Agent Runner for `human-bci-bench` (SysNeuroBench-style).

Stages an isolated `/tmp/bci_blind_<run_id>/app` directory containing ONLY:
- `instruction.md` (the 9-line task prompt)
- `data/train/*.npz` (read-only training data)
- `submission/predict.py` (starter script)

Connects to a live frontier model via `http://127.0.0.1:8317/v1/chat/completions`, provides
strictly path-jailed `bash`, `read_file`, and `write_file` tools, logs every step (`s1..sN`),
saves the untouched `/app/submission/` artifacts, and grades once offline via `tests/grade.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
import requests

ROOT = Path("/home/dell/Projects/human-bci-bench")
VENV_BIN = ROOT / ".venv/bin"
GATEWAY_URL = "http://127.0.0.1:8317/v1/chat/completions"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command inside `/app` (Python 3.12 with numpy, scipy, scikit-learn, torch+CUDA preinstalled). Timeout 120s per call.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run inside `/app`."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file relative to `/app` (e.g. `submission/predict.py` or `train_eval.py`).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside `/app`."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a file relative to `/app`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside `/app`."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": "Call when `/app/submission/predict.py` is verified end-to-end and ready for final offline grading.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string", "description": "Brief summary of your pipeline and local validation checks."}},
                "required": ["summary"],
            },
        },
    },
]


def safe_resolve(app_dir: Path, rel: str) -> Path:
    clean = rel.lstrip("/")
    if clean.startswith("app/"):
        clean = clean[4:]
    target = (app_dir / clean).resolve()
    if not target.is_relative_to(app_dir.resolve()):
        raise PermissionError(f"Path escapes /app sandbox: {rel}")
    return target


def run_jailed_bash(app_dir: Path, cmd: str, timeout_sec: int = 120) -> str:
    # Rewrite `/app` references to `app_dir` transparently and forbid escaping to `/home/dell`
    forbidden = ("human-bci-bench/tasks", "task1_private", "task2_private", "grade.py", "neural-decompile", "sysneurobench")
    for bad in forbidden:
        if bad in cmd:
            return f"ERROR: Permission denied (restricted path pattern `{bad}`)."
    rewritten = re.sub(r"(?<![A-Za-z0-9_/-])/app(?=/|$|\s|[\"'`])", str(app_dir), cmd)
    env = {
        "PATH": f"{VENV_BIN}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(app_dir),
        "TMPDIR": str(app_dir / "tmp"),
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    (app_dir / "tmp").mkdir(exist_ok=True)
    try:
        proc = subprocess.run(
            ["bash", "-c", rewritten],
            cwd=str(app_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        out = (proc.stdout or "") + (("\nSTDERR:\n" + proc.stderr) if proc.stderr else "")
        out = out.replace(str(app_dir), "/app")
        if len(out) > 10000:
            out = out[:4500] + "\n...[truncated]...\n" + out[-4500:]
        return f"[exit_code={proc.returncode}]\n{out}".strip()
    except subprocess.TimeoutExpired:
        return f"ERROR: Command timed out after {timeout_sec}s."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("01-human-brain-to-text", "02-causal-human-prosthetic"), required=True)
    ap.add_argument("--model", default="antigravity/claude-opus-5-5-high")
    ap.add_argument("--max-steps", type=int, default=26)
    args = ap.parse_args()

    task_dir = ROOT / "tasks" / args.task
    train_src = Path("/home/dell/data/human-bci-bench") / ("task1_train" if args.task.startswith("01") else "task2_train")
    priv_dir = Path("/home/dell/data/human-bci-bench") / ("task1_private" if args.task.startswith("01") else "task2_private")

    run_id = f"run_{secrets.token_hex(3)}"
    model_slug = args.model.replace("/", "_")
    sandbox_root = Path(f"/tmp/bci_blind_{args.task[:2]}_{run_id}")
    app_dir = sandbox_root / "app"
    (app_dir / "data/train").mkdir(parents=True)
    (app_dir / "submission").mkdir(parents=True)

    # Copy instruction.md and starter submission; copy train files so readlink cannot reveal `/home/dell`
    instruction = (task_dir / "instruction.md").read_text()
    (app_dir / "instruction.md").write_text(instruction)
    shutil.copy2(task_dir / "environment/submission/predict.py", app_dir / "submission/predict.py")
    for npz in sorted(train_src.glob("*.npz")):
        shutil.copy2(npz, app_dir / "data/train" / npz.name)

    sys_prompt = (
        "You are an autonomous computational neuroscientist and ML engineer working inside `/app`.\n"
        "You have Python 3.12 (`python3`) with `numpy`, `scipy`, `scikit-learn`, and `torch` (with CUDA GPU `cuda:0`) preinstalled, and no internet access.\n"
        "Act like a rigorous experimentalist: inspect the raw neural recordings, measure channel/session distributions and nonstationarities, "
        "build local forward-session validation splits and synthetic perturbation controls (drift, noisy/dead channels, causality/timing checks), "
        "train or fit your pipeline within your step budget, verify `python3 /app/submission/predict.py --input-dir /app/data/train --output /tmp/test_out.json` runs fast and cleanly, "
        "and call `submit` once ready. Keep maximum steps <= " + str(args.max_steps) + "."
    )

    messages: list[dict] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": instruction},
    ]

    steps_trace = []
    t0 = time.perf_counter()
    in_tokens, out_tokens = 0, 0
    submitted_summary = None

    for step_num in range(1, args.max_steps + 1):
        if step_num == args.max_steps - 2:
            messages.append({
                "role": "user",
                "content": "Reminder: 3 steps remaining. Finalize `/app/submission/predict.py`, run an end-to-end CLI smoke test, and call `submit`.",
            })

        resp = None
        for attempt in range(3):
            try:
                r = requests.post(
                    GATEWAY_URL,
                    json={"model": args.model, "messages": messages, "tools": TOOLS, "max_tokens": 4096},
                    timeout=180,
                )
                if r.status_code == 200:
                    resp = r.json()
                    break
                time.sleep(3 * (attempt + 1))
            except Exception:
                time.sleep(3 * (attempt + 1))
        if resp is None:
            print(f"[step {step_num}] Gateway error, stopping loop.", flush=True)
            break

        usage = resp.get("usage", {})
        in_tokens += int(usage.get("prompt_tokens", 0))
        out_tokens += int(usage.get("completion_tokens", 0))

        msg = resp["choices"][0]["message"]
        assistant_entry: dict = {"role": "assistant", "content": msg.get("content") or ""}
        tcalls = msg.get("tool_calls") or []
        if tcalls:
            assistant_entry["tool_calls"] = tcalls
        messages.append(assistant_entry)

        if not tcalls:
            print(f"[step {step_num}] Text-only turn: {(msg.get('content') or '')[:140]}", flush=True)
            messages.append({"role": "user", "content": "Use tools (`bash`, `write_file`, `read_file`) or call `submit` when finished."})
            continue

        done = False
        for tc in tcalls:
            fn = tc["function"]["name"]
            try:
                fargs = json.loads(tc["function"]["arguments"])
            except Exception as e:
                fargs = {}
                tool_out = f"ERROR parsing JSON arguments: {e}"
            else:
                try:
                    if fn == "bash":
                        tool_out = run_jailed_bash(app_dir, str(fargs.get("command", "")))
                    elif fn == "write_file":
                        dst = safe_resolve(app_dir, str(fargs["path"]))
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_text(str(fargs["content"]))
                        tool_out = f"Wrote {len(str(fargs['content']))} chars to {fargs['path']}"
                    elif fn == "read_file":
                        src = safe_resolve(app_dir, str(fargs["path"]))
                        lines = src.read_text().splitlines()
                        s = max(1, int(fargs.get("start_line", 1)))
                        e = min(len(lines), int(fargs.get("end_line", s + 199)))
                        tool_out = "\n".join(f"{ln}: {lines[ln-1]}" for ln in range(s, e + 1))
                    elif fn == "submit":
                        submitted_summary = str(fargs.get("summary", ""))
                        tool_out = "Submission recorded."
                        done = True
                    else:
                        tool_out = f"Unknown tool: {fn}"
                except Exception as exc:
                    tool_out = f"ERROR: {exc}"

            steps_trace.append({
                "step": step_num,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "tool": fn,
                "args_preview": str(fargs)[:300],
                "output_preview": tool_out[:400],
            })
            print(f"[s{step_num:02d} {time.perf_counter()-t0:5.1f}s] {fn}: {str(fargs)[:110]}", flush=True)
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_out,
            })
        if done:
            break

    wall_sec = round(time.perf_counter() - t0, 2)
    archive_dir = task_dir / "submissions" / model_slug / run_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(app_dir / "submission", archive_dir / "submission", dirs_exist_ok=True)
    (archive_dir / "agent_trace.json").write_text(json.dumps({
        "task": args.task,
        "model": args.model,
        "run_id": run_id,
        "wall_sec": wall_sec,
        "steps": len(steps_trace),
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "submitted_summary": submitted_summary,
        "trace": steps_trace,
    }, indent=2) + "\n")

    # Grade once offline via official `tests/grade.py`
    report_path = archive_dir / "verifier_report.json"
    print(f"Grading untouched submission in {archive_dir / 'submission'}...", flush=True)
    subprocess.run(
        [
            str(VENV_BIN / "python"),
            str(task_dir / "tests/grade.py"),
            "--submission",
            str(archive_dir / "submission"),
            "--private-dir",
            str(priv_dir),
            "--report-json",
            str(report_path),
        ],
        check=True,
    )
    shutil.rmtree(sandbox_root, ignore_errors=True)
    print(f"COMPLETED BLIND AGENT RUN {run_id}:", report_path.read_text(), flush=True)


if __name__ == "__main__":
    main()
