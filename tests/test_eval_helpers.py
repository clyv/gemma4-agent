"""Runs the eval notebook's helper cell on fake results, without a GPU."""

import json
from types import SimpleNamespace

import pytest

import build

GOLD_PATCH = "--- a/fastapi/sse.py\n+++ b/fastapi/sse.py\n@@ -1 +1 @@\n-a\n+b\n"


@pytest.fixture
def helpers(tmp_path):
    cells = build.percent_cells(build.TEMPLATES / "eval.py")
    src = next("".join(c["source"]) for c in cells if "def make_row" in "".join(c["source"]))
    ns = dict(RESULTS_DIR=tmp_path, GOLD={"fastapi_1": GOLD_PATCH}, RUN_TAG="t",
              BUNDLE_NAME="R0", EXPECTED_SHA="0" * 64, TASKSET="smoke", json=json)
    exec(compile(src, "helpers", "exec"), ns)
    (tmp_path / "traces").mkdir()
    return ns


def write_trace(tmp_path, calls):
    steps = [{"tool_calls": [{"function_name": n, "arguments": a}]} for n, a in calls]
    (tmp_path / "traces" / "trace_fastapi_1.json").write_text(json.dumps({"steps": steps}))


def agent_patch(path, new=False):
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if new else "")
    return head + f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"


TASK = SimpleNamespace(instance_id="fastapi_1", repo="fastapi/fastapi")


def result(**kw):
    base = dict(resolved=False, agent_patch="", test_exit_code=1, end_status="SUCCESS",
                error_message=None, tool_calls=10, duration_seconds=100.0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_resolved(helpers, tmp_path):
    write_trace(tmp_path, [("run_command", {"command": "git grep x"}), ("edit_file", {"filepath": "fastapi/sse.py"})])
    row = helpers["make_row"](TASK, result(resolved=True, agent_patch=agent_patch("fastapi/sse.py")), 120, None)
    assert row["cause"] == "resolved" and row["first_edit_call"] == 2 and row["touched_gold_file"]


def test_wrong_file_and_stray(helpers, tmp_path):
    patch = agent_patch("fastapi/routing.py") + agent_patch("repro.py", new=True) + agent_patch("tests/test_sse.py")
    write_trace(tmp_path, [("get_status", {}), ("write_file", {"filepath": "tests/test_sse.py"}),
                           ("edit_file", {"filepath": "fastapi/routing.py"})])
    row = helpers["make_row"](TASK, result(agent_patch=patch), 120, None)
    assert row["cause"] == "wrong_file"
    assert row["new_files_not_in_gold"] == "repro.py"
    assert row["test_or_config_edits"] == "tests/test_sse.py"
    assert row["first_edit_call"] == 2  # the test-file write is ignored; get_status is free


def test_no_patch_on_budget(helpers, tmp_path):
    write_trace(tmp_path, [("run_command", {"command": "ls"})] * 6)
    row = helpers["make_row"](TASK, result(error_message="Agent exceeded session timeout (8.0 min)"), 480, None)
    assert row["cause"] == "no_patch" and row["hit_budget"] and row["max_repeat"] == 6
    assert row["first_edit_call"] is None


def test_crash_and_missing_trace(helpers):
    row = helpers["make_row"](TASK, None, 5, "BadRequestError: maximum context length exceeded")
    assert row["cause"] == "crash" and row["trace_error"]


def test_right_file_wrong_fix(helpers, tmp_path):
    write_trace(tmp_path, [("edit_file", {"filepath": "fastapi/sse.py"})])
    row = helpers["make_row"](TASK, result(agent_patch=agent_patch("fastapi/sse.py")), 100, None)
    assert row["cause"] == "right_file_wrong_fix"
