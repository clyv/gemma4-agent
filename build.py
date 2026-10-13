#!/usr/bin/env python3
"""Validate an agent bundle and build everything needed to test or submit it.

Usage:
    python build.py R0                      # validate bundles/R0, build dist/R0/
    python build.py R0 --taskset dev        # eval notebook runs tasksets/dev.txt
    python build.py R0 --mean-seconds 230   # gate on a measured mean task time
    python build.py --check-all             # validate every bundle, build nothing

Outputs in dist/<name>/:
    submission.zip          the archive Kaggle scores
    submit_<name>.ipynb     CPU notebook that recreates submission.zip on Kaggle
    eval_<name>_<set>.ipynb GPU notebook that runs the harness on a task set
    manifest.json           content hash, checks, budget projection

The build stops on any ERROR. Never edit a bundle after it has a ledger row:
copy it to a new name instead, so every score maps to exactly one content hash.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
BUNDLES = REPO / "bundles"
DIST = REPO / "dist"
TASKSETS = REPO / "tasksets"
TEMPLATES = REPO / "notebook_templates"
LEDGER = REPO / "ledger.csv"

# --- Competition contract (HARNESS_README.md, sections 2-3 and 7) -------------
ALLOWED_MODEL = "gemma-4-31b-it-qat-w4a16-ct"
ROOT_CONFIG_NAMES = ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
ALLOWED_EXTENSIONS = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
MAX_TOTAL_BYTES = 3_221_225_472
MAX_FILES = 10_000
CONTEXT_TOKENS = 32_768
MAX_INCLUDE_DEPTH = 10
KNOWN_TOOLS = {
    "run_command", "read_file", "edit_file", "write_file", "get_status",
    "submit_patch", "get_code_neighbors", "search_similar_code", "get_code_subgraph",
}
EVAL_KEYS = ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns")
MODEL_PREFIXES = ("openai/", "google/", "hosted_vllm/", "custom/")

# --- Time budget (assumptions from notebook 2e8d0e2b; adjust when measured) ---
HIDDEN_TASKS = 120
STARTUP_SECONDS = 900   # vLLM start and first sandbox, once per run
SAFETY_MARGIN = 1.25    # multiplier on the measured mean task time
DEFAULT_MAX_HOURS = 11.0

# A prompt must forbid touching tests, e.g. "NEVER modify, create, or delete test files".
TEST_RULE = re.compile(
    r"(never|do not|don't|must not)[^\n]{0,40}"
    r"(modify|edit|create|change|touch|delete)[^\n]{0,60}test",
    re.IGNORECASE,
)
# A budget statement, e.g. "28 tool calls, 8 minutes" or "28 tool calls and 8 minutes".
BUDGET_STATEMENT = re.compile(
    r"(\d+)\s+tool calls?(?:\s+and|\s*,)\s+(\d+(?:\.\d+)?)\s+minutes?", re.IGNORECASE
)
THINKING_LEVEL_OK = {"MINIMAL", "LOW", "MEDIUM", "HIGH", "NONE"}


@dataclass
class Report:
    rows: list[tuple[str, str, str]] = field(default_factory=list)

    def add(self, level: str, check: str, detail: str = "") -> None:
        self.rows.append((level, check, detail))

    def ok(self, check: str, detail: str = "") -> None:
        self.add("OK", check, detail)

    def warn(self, check: str, detail: str = "") -> None:
        self.add("WARN", check, detail)

    def error(self, check: str, detail: str = "") -> None:
        self.add("ERROR", check, detail)

    @property
    def failed(self) -> bool:
        return any(level == "ERROR" for level, _, _ in self.rows)

    def print(self) -> None:
        width = max((len(c) for _, c, _ in self.rows), default=10)
        for level, check, detail in self.rows:
            print(f"  {level:<5}  {check:<{width}}  {detail}")


# --- Bundle files -------------------------------------------------------------
def bundle_files(root: Path, report: Report) -> dict[str, bytes]:
    """Every file in the bundle as {posix relative path: bytes}, with archive checks."""
    files: dict[str, bytes] = {}
    total = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            report.error("no hidden files", rel)
            continue
        if path.is_symlink():
            report.error("no symlinks", rel)
            continue
        if path.is_dir():
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            report.error("allowed file types", f"{rel} ({path.suffix or 'no extension'})")
            continue
        data = path.read_bytes()
        total += len(data)
        files[rel] = data
    if len(files) > MAX_FILES:
        report.error("file count", f"{len(files)} > {MAX_FILES}")
    if total >= MAX_TOTAL_BYTES:
        report.error("size under 3 GiB", f"{total:,} bytes")
    else:
        report.ok("size under 3 GiB", f"{total:,} bytes in {len(files)} files")
    return files


def content_hash(files: dict[str, bytes]) -> str:
    """Hash of names and bytes, independent of zip timestamps or OS."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode("utf-8") + b"\0" + files[name] + b"\0")
    return h.hexdigest()


# --- YAML with the harness's !include rules ----------------------------------
def safe_target(root: Path, rel: str, report: Report, where: str) -> Path | None:
    """Resolve an !include or config_path the way the harness allows: inside the root."""
    if not isinstance(rel, str) or not rel or "\0" in rel:
        report.error("includes resolve", f"{where}: empty or invalid path {rel!r}")
        return None
    candidate = Path(rel)
    if candidate.is_absolute() or ".." in candidate.parts:
        report.error("includes resolve", f"{where}: '{rel}' is absolute or uses '..'")
        return None
    target = (root / candidate).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError:
        report.error("includes resolve", f"{where}: '{rel}' leaves the bundle")
        return None
    if not target.is_file():
        report.error("includes resolve", f"{where}: '{rel}' does not exist")
        return None
    return target


def load_yaml(path: Path, root: Path, report: Report, depth: int = 0, stack: tuple = ()):
    where = path.relative_to(root).as_posix()

    class Loader(yaml.SafeLoader):
        pass

    def include(loader, node):
        rel = loader.construct_scalar(node)
        target = safe_target(root, rel, report, where)
        if target is None:
            return None
        if target.suffix.lower() in (".md", ".txt"):
            return target.read_text(encoding="utf-8")
        if target.suffix.lower() in (".yaml", ".yml"):
            if target in stack:
                report.error("includes resolve", f"{where}: include cycle at '{rel}'")
                return None
            if depth + 1 > MAX_INCLUDE_DEPTH:
                report.error("includes resolve", f"{where}: include depth above {MAX_INCLUDE_DEPTH}")
                return None
            return load_yaml(target, root, report, depth + 1, stack + (target,))
        report.error("includes resolve", f"{where}: cannot include '{rel}'")
        return None

    Loader.add_constructor("!include", include)
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)  # noqa: S506 (SafeLoader subclass)
    except yaml.YAMLError as exc:
        report.error("YAML parses", f"{where}: {exc}".replace("\n", " "))
        return None


def normalize_model(name: str) -> str:
    for prefix in MODEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


# --- Agent tree checks --------------------------------------------------------
def collect_agents(root: Path, report: Report) -> dict[str, dict]:
    """Load the root agent and every sub-agent / agent_tool it references."""
    roots = [n for n in ROOT_CONFIG_NAMES if (root / n).is_file()]
    if len(roots) != 1:
        report.error("one root config", f"found {roots or 'none'}")
        return {}
    report.ok("one root config", roots[0])

    agents: dict[str, dict] = {}
    queue = [roots[0]]
    while queue:
        rel = queue.pop(0)
        if rel in agents:
            continue
        target = safe_target(root, rel, report, "agent tree")
        if target is None:
            continue
        cfg = load_yaml(target, root, report)
        if not isinstance(cfg, dict):
            report.error("YAML parses", f"{rel}: not a mapping")
            continue
        agents[rel] = cfg
        for tool in cfg.get("tools") or []:
            if isinstance(tool, dict) and isinstance(tool.get("agent_tool"), dict):
                queue.append(tool["agent_tool"].get("config_path"))
        for sub in cfg.get("sub_agents") or []:
            if isinstance(sub, dict) and sub.get("config_path"):
                queue.append(sub["config_path"])
    return agents


def check_agents(agents: dict[str, dict], report: Report) -> None:
    models = set()
    for rel, cfg in agents.items():
        agent_class = cfg.get("agent_class", "LlmAgent")
        if agent_class == "LlmAgent":
            if cfg.get("model"):
                models.add(normalize_model(str(cfg["model"])))
            else:
                report.error("model declared", f"{rel}: LlmAgent without model")
        if cfg.get("adapter"):
            report.warn("no LoRA adapter", f"{rel}: adapter '{cfg['adapter']}' (reportedly cuts KV cache to ~7.6k tokens)")

        for tool in cfg.get("tools") or []:
            if isinstance(tool, str) and tool not in KNOWN_TOOLS:
                report.error("known tools only", f"{rel}: unknown tool '{tool}'")

        gcc = cfg.get("generate_content_config")
        if gcc is not None:
            check_generation(rel, gcc, report)

        for key in ("instruction", "global_instruction"):
            if cfg.get(key) is not None and not isinstance(cfg[key], str):
                report.error("instruction is text", f"{rel}: {key} did not resolve to text")

    if models == {ALLOWED_MODEL}:
        report.ok("single allowed model", ALLOWED_MODEL)
    else:
        report.error("single allowed model", f"declared {sorted(models) or 'none'}")


def check_generation(rel: str, gcc, report: Report) -> None:
    if not isinstance(gcc, dict):
        report.error("generation config", f"{rel}: not a mapping")
        return
    forbidden = {"tools", "system_instruction", "http_options", "safety_settings", "response_schema"}
    for key in forbidden & set(gcc):
        report.error("generation config", f"{rel}: '{key}' is not allowed")

    mot = gcc.get("max_output_tokens", 16_384)
    if not isinstance(mot, int) or not 1 <= mot <= CONTEXT_TOKENS:
        report.error("max_output_tokens", f"{rel}: {mot!r} outside 1..{CONTEXT_TOKENS}")
    elif mot > CONTEXT_TOKENS // 2:
        report.warn("max_output_tokens", f"{rel}: {mot} reserves over half the 32k context")
    else:
        report.ok("max_output_tokens", f"{rel}: {mot}")

    tc = gcc.get("thinking_config") or {}
    if not isinstance(tc, dict):
        report.error("thinking_config", f"{rel}: not a mapping")
        return
    budget = tc.get("thinking_budget", 4096)
    if not isinstance(budget, int) or not 0 <= budget <= CONTEXT_TOKENS:
        report.error("thinking_budget", f"{rel}: {budget!r} outside 0..{CONTEXT_TOKENS}")
    elif isinstance(mot, int) and budget >= mot:
        report.error("thinking_budget", f"{rel}: budget {budget} leaves no room in max_output_tokens {mot}")
    if "thinking_level" in tc:
        level = str(tc["thinking_level"]).upper()
        if level not in THINKING_LEVEL_OK:
            report.error("thinking_level", f"{rel}: {tc['thinking_level']!r}")
        else:
            report.warn("thinking_level", f"{rel}: README says omit it on vLLM; use include_thoughts + thinking_budget")
    if tc.get("include_thoughts") is False and isinstance(budget, int) and budget > 0:
        report.warn("thinking setting", f"{rel}: include_thoughts false reportedly disables thinking; budget {budget} is ignored")


def check_prompt(agents: dict[str, dict], evaluation: dict | None, report: Report) -> None:
    if not agents:
        return
    root_rel = next(iter(agents))
    text = agents[root_rel].get("instruction") or ""
    if not isinstance(text, str) or not text.strip():
        report.error("root prompt", f"{root_rel}: empty instruction")
        return
    report.ok("root prompt", f"{len(text):,} chars (~{len(text) // 4:,} tokens)")

    if TEST_RULE.search(text):
        report.ok("test-file rule in prompt")
    else:
        report.error("test-file rule in prompt", "root prompt never forbids editing test files")

    if "submit_patch" not in text:
        report.warn("submit_patch in prompt", "root prompt never mentions submit_patch")

    statements = BUDGET_STATEMENT.findall(text)
    if not statements:
        report.warn("prompt budget matches config", "prompt states no 'N tool calls, M minutes' budget")
    elif evaluation:
        calls = evaluation.get("max_tool_calls")
        minutes = evaluation.get("max_time_minutes")
        bad = [f"{c} calls/{m} min" for c, m in statements if int(c) != calls or float(m) != float(minutes)]
        if bad:
            report.error("prompt budget matches config", f"prompt says {bad}; config is {calls} calls/{minutes} min")
        else:
            report.ok("prompt budget matches config", f"{calls} calls, {minutes} min")


def check_eval_config(root: Path, report: Report) -> dict | None:
    path = root / "eval_config.yaml"
    if not path.is_file():
        report.error("eval_config.yaml present", "missing: the harness would fall back to 60 min / 100 calls")
        return None
    cfg = load_yaml(path, root, report)
    section = cfg.get("evaluation") if isinstance(cfg, dict) else None
    if not isinstance(section, dict):
        report.error("eval_config.yaml present", "no 'evaluation:' mapping")
        return None
    missing = [k for k in EVAL_KEYS if k not in section]
    if missing:
        report.error("eval_config.yaml present", f"missing keys {missing}")
        return None
    for key in EVAL_KEYS:
        if not isinstance(section[key], (int, float)) or section[key] <= 0:
            report.error("eval_config values", f"{key}={section[key]!r}")
            return None
    report.ok("eval_config.yaml present", ", ".join(f"{k}={section[k]}" for k in EVAL_KEYS))
    if section["timeout_seconds"] < 120:
        report.warn("timeout_seconds", f"{section['timeout_seconds']} s; reportedly also caps scoring pytest runs")
    if section["timeout_seconds"] > 300:
        report.warn("timeout_seconds", f"{section['timeout_seconds']} s is above the harness default of 300")
    return section


# --- Time budget --------------------------------------------------------------
def projected_hours(mean_seconds: float) -> float:
    return (STARTUP_SECONDS + HIDDEN_TASKS * mean_seconds * SAFETY_MARGIN) / 3600


def max_mean_seconds(max_hours: float) -> float:
    return (max_hours * 3600 - STARTUP_SECONDS) / (HIDDEN_TASKS * SAFETY_MARGIN)


def measured_mean(name: str) -> float | None:
    """Largest measured mean task time for this bundle in ledger.csv, if any."""
    if not LEDGER.is_file():
        return None
    values = []
    with LEDGER.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("bundle") == name:
                try:
                    values.append(float(row.get("mean_s_per_task") or ""))
                except ValueError:
                    pass
    return max(values) if values else None


def check_budget(name: str, mean_seconds: float | None, max_hours: float, report: Report) -> dict:
    limit = max_mean_seconds(max_hours)
    source = "--mean-seconds"
    if mean_seconds is None:
        mean_seconds = measured_mean(name)
        source = "ledger.csv"
    if mean_seconds is None:
        report.warn("projected hours", f"no measured mean yet; must stay under {limit:.0f} s/task for {max_hours} h")
        return {"mean_seconds": None, "projected_hours": None, "max_mean_seconds": round(limit, 1)}
    hours = projected_hours(mean_seconds)
    detail = f"{hours:.2f} h from {mean_seconds:.0f} s/task ({source}); limit {max_hours} h = {limit:.0f} s/task"
    (report.error if hours > max_hours else report.ok)("projected hours", detail)
    return {"mean_seconds": mean_seconds, "projected_hours": round(hours, 2), "max_mean_seconds": round(limit, 1)}


# --- Outputs --------------------------------------------------------------------
def write_zip(files: dict[str, bytes], path: Path) -> None:
    """Deterministic zip: sorted names, fixed timestamps, forward slashes."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, files[name])
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        assert sorted(zf.namelist()) == sorted(files)


def read_taskset(name: str) -> list[str]:
    path = TASKSETS / f"{name}.txt"
    if not path.is_file():
        raise SystemExit(f"taskset not found: {path}")
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(line)
    if not ids or len(ids) != len(set(ids)):
        raise SystemExit(f"taskset {name}: empty or has duplicate ids")
    return ids


def percent_cells(template: Path) -> list[dict]:
    """Split a '# %%' percent-format script into notebook cells."""
    cells, kind, lines = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(lines).strip("\n")
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        if body.strip():
            src = [l + "\n" for l in body.split("\n")]
            src[-1] = src[-1].rstrip("\n")
            cell = {"cell_type": kind, "metadata": {}, "source": src}
            if kind == "code":
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)

    for line in template.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        elif kind is not None:
            lines.append(line)
    flush()
    return cells


def render_notebook(template: Path, out: Path, values: dict[str, str]) -> None:
    cells = percent_cells(template)
    for cell in cells:
        text = "".join(cell["source"])
        for token, value in values.items():
            text = text.replace(token, value)
        leftover = re.findall(r"__[A-Z_]+__", text)
        if leftover:
            raise SystemExit(f"{template.name}: unfilled placeholders {leftover}")
        src = [l + "\n" for l in text.split("\n")]
        src[-1] = src[-1].rstrip("\n")
        cell["source"] = src
        if cell["cell_type"] == "code":
            compile(text, f"{out.name}", "exec")  # fail the build on a syntax error
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def files_literal(files: dict[str, bytes]) -> str:
    try:
        text_files = {k: v.decode("utf-8") for k, v in files.items()}
    except UnicodeDecodeError as exc:
        raise SystemExit(f"notebooks embed text files only; binary file found ({exc})")
    return json.dumps(text_files, indent=1, ensure_ascii=True, sort_keys=True)


# --- Main -----------------------------------------------------------------------
def validate(name: str, mean_seconds: float | None, max_hours: float) -> tuple[Report, dict, dict]:
    root = (BUNDLES / name).resolve()
    report = Report()
    if not root.is_dir():
        report.error("bundle exists", str(root))
        return report, {}, {}
    files = bundle_files(root, report)
    evaluation = check_eval_config(root, report)
    agents = collect_agents(root, report)
    check_agents(agents, report)
    check_prompt(agents, evaluation, report)
    budget = check_budget(name, mean_seconds, max_hours, report)
    meta = {"evaluation": evaluation, "budget": budget, "agents": list(agents)}
    return report, files, meta


def build(name: str, taskset: str, mean_seconds: float | None, max_hours: float) -> int:
    print(f"\n== {name}")
    report, files, meta = validate(name, mean_seconds, max_hours)
    report.print()
    if report.failed:
        print(f"\nFAILED: fix the ERROR rows above. Nothing was written for {name}.")
        return 1

    sha = content_hash(files)
    out = DIST / name
    out.mkdir(parents=True, exist_ok=True)
    write_zip(files, out / "submission.zip")

    task_ids = read_taskset(taskset)
    values = {
        '"__BUNDLE_FILES__"': files_literal(files),
        "__BUNDLE_NAME__": name,
        "__CONTENT_SHA__": sha,
        "__TASKSET__": taskset,
        '"__TASK_IDS__"': json.dumps(task_ids),
        "__BUILT_AT__": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    render_notebook(TEMPLATES / "submit.py", out / f"submit_{name}.ipynb", values)
    render_notebook(TEMPLATES / "eval.py", out / f"eval_{name}_{taskset}.ipynb", values)

    manifest = {
        "bundle": name,
        "content_sha256": sha,
        "files": sorted(files),
        "taskset": taskset,
        "task_ids": task_ids,
        "built_at": values["__BUILT_AT__"],
        "checks": [{"level": l, "check": c, "detail": d} for l, c, d in report.rows],
        **meta,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shown = out.relative_to(REPO) if out.is_relative_to(REPO) else out
    print(f"\nBuilt {shown}/  content sha256 {sha[:12]}")
    for p in sorted(out.iterdir()):
        print(f"  {p.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", nargs="?", help="folder name under bundles/")
    parser.add_argument("--taskset", default="smoke", help="file name under tasksets/ (default: smoke)")
    parser.add_argument("--mean-seconds", type=float, help="measured mean wall seconds per task")
    parser.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    parser.add_argument("--check-all", action="store_true", help="validate every bundle, build nothing")
    args = parser.parse_args(argv)

    if args.check_all:
        status = 0
        for root in sorted(p for p in BUNDLES.iterdir() if p.is_dir()):
            print(f"\n== {root.name}")
            report, _, _ = validate(root.name, None, args.max_hours)
            report.print()
            status |= int(report.failed)
        return status
    if not args.bundle:
        parser.error("give a bundle name or --check-all")
    return build(args.bundle, args.taskset, args.mean_seconds, args.max_hours)


if __name__ == "__main__":
    sys.exit(main())
