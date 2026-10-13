"""Checks that build.py accepts R0 and rejects the mistakes it is meant to catch."""

import json
import shutil
import zipfile
from pathlib import Path

import pytest

import build

R0 = build.BUNDLES / "R0"


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """A writable copy of R0 under a temporary bundles/ folder."""
    root = tmp_path / "bundles"
    shutil.copytree(R0, root / "T")
    monkeypatch.setattr(build, "BUNDLES", root)
    monkeypatch.setattr(build, "DIST", tmp_path / "dist")
    monkeypatch.setattr(build, "LEDGER", tmp_path / "ledger.csv")
    return root / "T"


def errors(name="T"):
    report, _, _ = build.validate(name, None, build.DEFAULT_MAX_HOURS)
    return [(c, d) for level, c, d in report.rows if level == "ERROR"]


def test_r0_is_valid(bundle):
    assert errors() == []


def test_missing_eval_config(bundle):
    (bundle / "eval_config.yaml").unlink()
    assert any(c == "eval_config.yaml present" for c, _ in errors())


def test_prompt_budget_must_match_config(bundle):
    cfg = bundle / "eval_config.yaml"
    cfg.write_text(cfg.read_text().replace("max_tool_calls: 28", "max_tool_calls: 30"))
    assert any(c == "prompt budget matches config" for c, _ in errors())


def test_include_cannot_leave_bundle(bundle):
    agent = bundle / "agent.yaml"
    agent.write_text(agent.read_text().replace("!include prompts/system.md", "!include ../outside.md"))
    assert any(c == "includes resolve" for c, _ in errors())


def test_single_model(bundle):
    (bundle / "sub.yaml").write_text("name: helper\nmodel: gemma-4-e4b-it\ninstruction: hi\n")
    agent = bundle / "agent.yaml"
    agent.write_text(agent.read_text() + "sub_agents:\n  - config_path: sub.yaml\n")
    assert any(c == "single allowed model" for c, _ in errors())


def test_unknown_tool(bundle):
    agent = bundle / "agent.yaml"
    agent.write_text(agent.read_text().replace("  - get_status\n", "  - get_status\n  - web_search\n"))
    assert any(c == "known tools only" for c, _ in errors())


def test_prompt_must_forbid_test_edits(bundle):
    prompt = bundle / "prompts" / "system.md"
    lines = [l for l in prompt.read_text().splitlines() if "test" not in l.lower()]
    prompt.write_text("\n".join(lines))
    assert any(c == "test-file rule in prompt" for c, _ in errors())


def test_disallowed_extension(bundle):
    (bundle / "notes.csv").write_text("a,b\n")
    assert any(c == "allowed file types" for c, _ in errors())


def test_budget_gate(bundle):
    assert build.max_mean_seconds(11.0) == pytest.approx(258.0)
    report, _, _ = build.validate("T", 300.0, 11.0)
    assert any(l == "ERROR" and c == "projected hours" for l, c, _ in report.rows)


def test_build_outputs(bundle):
    assert build.build("T", "smoke", None, build.DEFAULT_MAX_HOURS) == 0
    out = build.DIST / "T"
    with zipfile.ZipFile(out / "submission.zip") as zf:
        assert sorted(zf.namelist()) == sorted(build.bundle_files(bundle, build.Report()))
    manifest = json.loads((out / "manifest.json").read_text())
    for nb_name in ("submit_T.ipynb", "eval_T_smoke.ipynb"):
        nb = json.loads((out / nb_name).read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for src in code:
            compile(src, nb_name, "exec")
            assert "__BUNDLE_FILES__" not in src and "__TASK_IDS__" not in src
        assert manifest["content_sha256"] in "".join(code)


def test_zip_is_deterministic(bundle):
    build.build("T", "smoke", None, build.DEFAULT_MAX_HOURS)
    first = (build.DIST / "T" / "submission.zip").read_bytes()
    build.build("T", "smoke", None, build.DEFAULT_MAX_HOURS)
    assert (build.DIST / "T" / "submission.zip").read_bytes() == first


def test_submit_notebook_recreates_same_zip(bundle, tmp_path, monkeypatch):
    build.build("T", "smoke", None, build.DEFAULT_MAX_HOURS)
    nb = json.loads((build.DIST / "T" / "submit_T.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    exec(compile(code, "submit_T", "exec"), {})
    assert (run_dir / "submission.zip").read_bytes() == (build.DIST / "T" / "submission.zip").read_bytes()
