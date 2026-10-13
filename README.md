# gemma4-agent

My entry for the Google Gemma 4 Developer Agent Competition on Kaggle. The repo holds agent bundles, a builder that validates them, and generated Kaggle notebooks to evaluate or submit each one.

Deadlines: entry Nov 25, 2026; final submission Dec 2, 2026 (23:59 UTC).

## Layout

```text
bundles/<name>/          one agent bundle per folder (what Kaggle scores)
  agent.yaml
  eval_config.yaml       always present; the builder refuses a bundle without it
  configs/sampling.yaml
  prompts/system.md
notebook_templates/      percent-format sources for the two generated notebooks
tasksets/<name>.txt      frozen task ID lists (smoke now; dev and confirm in Phase 1)
build.py                 validate a bundle and build dist/<name>/
ledger.csv               one row per run or submission; never overwrite a row
tests/                   pytest checks for build.py and the eval notebook helpers
dist/                    build output (git-ignored)
```

`R0` is the Budget-Fit single agent, byte-identical to the bundle that notebook `2e8d0e2b` reports reproducing at 0.18 on the public leaderboard: 8 minutes, 28 tool calls, 240 s command timeout, 80 turns, thinking on with a 4,096-token budget.

## Setup

Python 3.9 or newer.

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Build a bundle

```bash
python build.py R0                      # validate and build dist/R0/
python build.py R0 --taskset dev        # eval notebook for tasksets/dev.txt
python build.py R0 --mean-seconds 230   # also gate on a measured mean task time
python build.py --check-all             # validate every bundle
```

The build stops on any `ERROR`. It checks:

- one root config, allowed file types, no hidden files or symlinks, under 3 GiB
- `eval_config.yaml` present with all four budget keys
- every `!include` and `config_path` stays inside the bundle (no `..`)
- one model for all agents, and it is `gemma-4-31b-it-qat-w4a16-ct`
- only the nine harness tools; generation limits fit the 32,768-token context
- the root prompt forbids editing test files
- any "N tool calls, M minutes" in the prompt matches `eval_config.yaml`
- projected hours for 120 hidden tasks stay under 11, once a mean task time is known

Projected hours = (900 + 120 × mean seconds per task × 1.25) / 3600. This is the formula from notebook `2e8d0e2b` and is an assumption, not a measured fact. Under it, 11 hours allows a mean of 258 seconds per task. The mean comes from `--mean-seconds` or from the largest `mean_s_per_task` recorded for that bundle in `ledger.csv`.

Each build writes to `dist/<name>/`:

| File | Use |
| --- | --- |
| `submission.zip` | The archive itself, built deterministically |
| `submit_<name>.ipynb` | CPU notebook that recreates the same zip on Kaggle |
| `eval_<name>_<taskset>.ipynb` | GPU notebook that runs the harness on the task set |
| `manifest.json` | Content hash, check results, budget projection |

Both notebooks embed the bundle and refuse to run if its content hash differs from the build.

## Submit a bundle

1. On Kaggle, create a notebook in the competition and import `submit_<name>.ipynb`.
2. Settings: Accelerator **None**, Internet **off**.
3. Save Version → Save & Run All, then submit the version's `submission.zip`.
4. Add the leaderboard score to `ledger.csv`.

## Evaluate a bundle on public tasks

1. Import `eval_<name>_<taskset>.ipynb` as a new Kaggle notebook.
2. Settings: Accelerator **GPU L4 x4**, Internet **off**.
3. Inputs: the competition data, the model `google/gemma-4` → `gemma-4-31b-it-qat-w4a16-ct`, and the dataset `metric/gemma-4-developer-agent-wheelhouse`.
4. Run All. vLLM takes several minutes to start.
5. Download `<run tag>.zip` from the output. It holds `tasks.csv`, `summary.json`, and the harness's traces, logs and patches.
6. Paste the printed ledger row into `ledger.csv` and fill in the run number, change and status.

Never submit the eval notebook; it exits if Kaggle reruns it for scoring.

`tasks.csv` has one row per task. The key columns:

| Column | Meaning |
| --- | --- |
| `cause` | First-pass label: `resolved`, `no_patch`, `wrong_file`, `right_file_wrong_fix`, `bad_diff`, `crash` |
| `first_edit_call` | Counted tool call at which the agent first edited a non-test file |
| `touched_gold_file` | Whether the patch touches any file the gold patch touches |
| `test_or_config_edits`, `new_files_not_in_gold` | Diff hygiene problems |
| `hit_budget` | The run ended on a time, call or turn limit |
| `wall_seconds` | Whole task including setup and verification; the projection uses this |

The cause labels are a first pass. Read a sample of `logs/` before relying on them.

## Rules for this repo

- A bundle that has a ledger row is frozen. To change it, copy it to a new name (`E1`, `E2`, ...).
- Each experiment bundle changes one thing from its parent. Record the parent and the change in `ledger.csv`.
- Timings from a GPU other than 4x L4 do not count toward the time budget.
