# Release verification

`tutorials/tapas_table_qa_colab.ipynb` (`E2E`, **standalone** carrier) is a **release candidate** until the exact
notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests, JSON validation, code-cell
compilation, the generator parity checks and `tools/validate_release_assets.py` are necessary checks but are
**not** runtime evidence under DIMER Notebook Specification 2.0 (REL8). This file is the durable release-gate
record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version
  and the standalone carrier; `metadata.dimer` declares that profile, spec `2.0`, a §3.3 pedagogical mode,
  `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`pipeline.py`, `metrics.py`, `samples.py`), each equal to its source after the
  generator's documented rewrites; the inline `MANIFEST` equal to the committed 6-entry snapshot manifest and the
  inline `PINS` equal to the `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to
  `tools/build_notebook.py` output for its recorded revision; the pinned-install cell with its
  restart-on-stale-import guard; `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions (the pinned TAT-QA dataset revision and FinQA commit,
  and the previous default's WikiSQL parquet revision, are the other 40-hex strings allowed);
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `TAPASTableQAPipeline.from_pretrained(weights_dir=...)`, `fetch_corpus` per pinned file from the cache path, `sample_candidates`,
  `build_sample_dataset(candidates, seed=SPLIT_SEED)` / `load_byod_dataset` + `split_dataset`,
  `validate_dataset` per split, `check_split_disjoint`, `check_group_disjoint`, `pipe.token_report`, `write_dataset_jsonl`, the four dataset refusal probes, the
  ceiling print, `validate_inputs` with the numeric-cell refusal probe, `answer` with the sanity checks and the
  per-grid `evaluation_report` on the city table, `first_cell_baseline`, `keyword_lookup_baseline`, `pipe.evaluate`
  on the frozen model with the baseline assertion, `pipe.adapt` with its explicit hyperparameters, `pipe.evaluate` on
  the validation and test splits after adaptation with the aggregation-accuracy assertion, `answer` +
  `evaluation_report` on the city table after adaptation, the answers CSV, `pipe.save_artifact`,
  `TAPASTableQAPipeline.from_artifact` and the reload-parity assertion, and the result fields `decision_rule`,
  `numeric_answer_source`, `weight_file` / `weight_format` / `weight_sha256` and the `corpus` block), the six
  expected `outputs/` paths, the learner-facing statements (Apache-2.0 weights, the pipeline-computed numeric answer,
  no abstention, adaptation with labelled questions, the BSD-3-Clause corpus, the weak-supervision loss, the three
  measures, the two non-neural baselines, no dispersion estimate, the leakage and supervision guidance, the SQA
  exclusion, the snapshot note) and the gated-off BYOD default; forbidden patterns (credential-in-URL, any
  `git clone` / `github.com/kurtvalcorza` / repository import on the primary path, a mutable `revision='main'`,
  direct `from transformers import` / `TapasTokenizer` / `TapasForQuestionAnswering` / `convert_logits_to_predictions`
  / `DataFrame(` / `sigmoid(` / `from huggingface_hub import` / `urllib.request` / `pyarrow` / `safetensors` imports /
  `torch.optim` / `.backward(` / `requires_grad` / `pipe._model` / `extractall(` use **outside the carried module
  cells**, `trust_remote_code=True`, `pickle.load`, `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also installs `pytest`, `ruff` and `numpy`, the package with `--no-deps`, runs `ruff check src tests tools`,
`tools/build_notebook.py --check`, and the offline unit suite (`tests/`, including `test_adaptation.py`,
`test_role_helpers.py`, `test_import_boundary.py`, `test_notebook_parity.py`; injected runner and shard fetcher, no
weights, no `torch` — `tests/test_model_backed.py` is skipped without `torch` or the snapshot). These are
source/provenance and unit checks. They are **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh CPU or GPU container, Python 3.12 image; the committed notebook executed verbatim in a fresh interpreter with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; promotion evidence |
| Local harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, pre-staged pins | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/tapas-large-wtq/` or the data cache `weights/table-qa-corpora/` (the standalone path writes the
   manifest itself, stages the missing files from the Hub and fetches the pinned TAT-QA and FinQA files, so neither
   directory may be seeded);
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `SPLIT_SEED = 42`, `EPOCHS = 4`, `LEARNING_RATE = 5e-5`, `BATCH_SIZE = 8`,
   `TRAINABLE_LAYERS = 2`);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `transformers==5.20.2`, `tokenizers==0.23.3`, `safetensors==0.8.0`,
   `numpy==2.5.3`, `pandas==3.0.5`, `pyarrow==25.0.1`, `huggingface-hub==1.32.0` (an interpreter restart after the
   install is expected where the runtime's preinstalled torch, numpy or pandas differ from the pins);
5. verify every default-path stage completes:
   - pinned runtime installed from the inline `PINS` with no GitHub access;
   - the three carried module cells execute (defining `TAPASTableQAPipeline`, `verify_snapshot`,
     `stage_missing_files`, `validate_inputs`, `evaluation_report`, `denotation_accuracy`, `denotation_metrics`,
     `first_cell_baseline`, `keyword_lookup_baseline`, `fetch_corpus`, `sample_candidates`,
     `tatqa_candidates`, `finqa_candidates`, `build_sample_dataset`, `validate_dataset`, `check_split_disjoint`, `split_dataset`,
     `load_byod_dataset`, `write_dataset_jsonl` and the ceilings) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(WEIGHTS_DIR,
     allow_download=True)` reporting all 6 manifest entries fetched from `google/tapas-large-finetuned-wtq` at the
     immutable revision on a clean runtime, `verify_snapshot` returning its dict (6 files, the 1.35 GB
     `model.safetensors` re-hashed), and `from_pretrained(weights_dir=WEIGHTS_DIR)` loading from the verified
     directory with `source` `local-snapshot`;
   - Section 4: `fetch_corpus` fetching the 3,630,670-byte shard with the pinned SHA-256; 8,421 questions over
     2,630 tables decoded, 4,972 candidates, the seeded table-disjoint draw 240 / 90 / 150 (80 lookups + 32 per
     operator in training, 15 / 25 per operator elsewhere) with `check_split_disjoint` reporting no shared table,
     the category and operator counts and the three dataset digests printed; `outputs/…_train.jsonl` written; the
     four dataset refusal probes each raising `ValueError`;
   - Section 5: the ceilings (`MAX_ROWS` 64, `MAX_COLUMNS` 32, `MAX_TOKENS` 512, `MAX_QUERY_CHARS` 500,
     `MAX_CELL_CHARS` 200, `AGGREGATIONS`, `CELL_THRESHOLD` 0.5, `MIN_RECORDS` 8, `MAX_RECORDS` 20000) surfaced; the
     city table authored; `validate_inputs` writing `outputs/…_input_manifest.json` (verdict `accepted`, one
     recorded rejection finding from the numeric-cell probe); the three questions answered with every sanity check
     `True` (`Cebu` NONE, `COUNT` → 4.0, `SUM` → 3,623,462.0 in every recorded run) and the per-grid
     `evaluation_report` verdict `sample-sanity`;
   - Section 6: the first-cell floor (accuracy 0.073), the keyword lookup (0.367) and the frozen model's test score
     (denotation 0.82 / aggregation 0.567 / cell 0.82 in the RTX 5070 Ti build record; lookups 0.92, `count` 0.64)
     with the per-type breakdown, and the cell's assertion that the frozen model is above both baselines;
   - Section 7: `pipe.adapt` printing epoch 0 as the frozen model, 25,198,598 trainable of 336,734,214 parameters,
     and a four-epoch history with the validation score selecting the epoch (`best_epoch` 2 in the build record;
     validation aggregation accuracy 0.567 → 0.82 after the first epoch);
   - Section 8: `pipe.evaluate` on the validation and test splits with the four-way comparison on the three
     measures, the per-type breakdown and `outputs/…_evaluation_report.json` written (the cell asserts the adapted
     aggregation accuracy exceeds the frozen one — 0.807 versus 0.567 in the build record, with denotation accuracy
     0.82 → 0.84 and cell accuracy 0.82 → 0.847; `average`, `min` and `sum` +0.04 each, `count`, `max` and lookups
     unchanged);
   - Section 9: the city table re-answered by the adapted model with the `sample-sanity` report and
     `outputs/…_answers.csv` written; `pipe.save_artifact` writing
     `outputs/…_adapter/{adapter.safetensors,manifest.json}` (38 tensors, 100,798,688 bytes) and
     `TAPASTableQAPipeline.from_artifact` reloading it with 8/8 identical answers on eight test questions (the
     cell asserts it); `outputs/…_result.json` written with `NOTEBOOK_SOURCE`, the model identity and licence, the
     snapshot block (`weight_file`, `weight_format`, `weight_sha256`), the `corpus` block, the inference-contract
     reports, the comparison, the artifact digest, the reload parity, the runtime versions and device;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model
   identifier and immutable revision, whether the model cache, the weights directory and the shard cache were
   clean, outcome, produced outputs, the observed metrics (as observations, not a benchmark) and any warning or
   applicable `SHOULD` deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `tapas_table_qa_colab.ipynb` (`E2E`) | `1b74941` / `6ed641ea` | 2026-09-20 | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-tapas-table-qa` v3; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | **PASSED** — 11/11 code cells ok (1 restart after install cell); 15 files, 1351 MB staged from the Hub into a clean cache; comparison {accuracy: {first_cell: 0.073, keyword: 0.367, frozen: 0.82, adapted: 0.813}, aggregation_accuracy: {first_cell: 0.5, keyword: 0.733, frozen: 0.567, adapted: 0.807}, cell_accuracy: {first_cell: 0.013, keyword: 0.353, frozen: 0.82, adapted: 0.833}, delta_vs_frozen: {accuracy: -0.007, aggregation_accuracy: 0.24, cell_accuracy: 0.013}, by_category: {average: {n: 25, frozen: 0.88, adapted: 0.92, frozen_aggregation: 0.76, adapted_aggregation: 0.76}, count: {n: 25, frozen: 0.64, adapted: 0.64, frozen_aggregation: 0.72, adapted_aggregation: 0.64}, lookup: {n: 25, frozen: 0.92, adapted: 0.88, frozen_aggregation: 0.76, adapted_aggregation: 1}, max: {n: 25, frozen: 0.8, adapted: 0.76, frozen_aggregation: 0.12, adapted_aggregation: 0.92}, min: {n: 25, frozen: 0.84, adapted: 0.84, frozen_aggregation: 0.16, adapted_aggregation: 0.96}, sum: {n: 25, frozen: 0.84, adapted: 0.84, frozen_aggregation: 0.88, adapted_aggregation: 0.56}}}; reload parity {identical_answers: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-tapas-table-qa/v3/evidence/` in the workspace |
| `tapas_table_qa_colab.ipynb` (`TASK-INFERENCE`, superseded) | `8ef61d5` / `08f1778d5ce6` | 2026-09-14 | Kaggle CPU (`kurtvalcorza/dimer-nb2-tapas-table-qa` v1) | PASS — 8/8 code cells (1 restart after install cell), 258.7 s, 14 files, 1347 MB staged; evidence for the earlier inference-only notebook, not for the `E2E` blob |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/tapas_table_qa_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/tapas_table_qa_colab.ipynb`). Wall times, when recorded, are the sum of per-cell
times reported by the executor and include installs and the model download; they are measurements for the stated
runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-11 (12:03:39 UTC start) | `530a20ffa05f0b6e16eeea45311441e704fbf10c` (branch `deps/transformers-5.20.2`) / `tapas_table_qa_colab.ipynb` blob `5ea80d316f18437ca8d453dc7dc8812f9f23eb99` (the current blob) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-tapas-530a20f-71a2`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–13 in order); kernel Python 3.13.18, isolated CPython 3.12.12 (64 locked packages, 66 s), `torch 2.14.0+cu130`, `transformers 5.20.2`, `pandas 3.0.5`; input unchanged | Default path only, form fields at their defaults, no overrides | 261.2 s | **One pass, no restart, 0 errors**; 13/13 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. 6 of 6 snapshot files verified at `f58317ab`, `cuda:0`. Test (n = 60) value accuracy: first cell 0.017, keyword lookup 0.2, frozen 0.35, adapted 0.267; strict accuracy 0.017 / 0.183 / 0.217 / 0.25; aggregation accuracy 0.5 / 0.767 / 0.583 / 0.7; cell accuracy 0.017 / 0.217 / 0.367 / 0.333; verdict `adapted_vs_frozen_value_accuracy` `worse`, `operator_regressions` [`sum`] (mixed metrics, as in the earlier runs); `best_epoch` 1; scene after adaptation denotation accuracy 0.667; adapter 38 tensors, 100,798,688 bytes; reload parity 8 of 8 identical answers. Every printed result equals the 2026-11-03 run of `b0e2a3c7` (4.57.6) after masking; see "Hosted Colab T4 run of blob `5ea80d31`" below. Evidence `docs/execution-evidence/2026-12-11-530a20f/` (hashes below). Not exercised: the scripted DAT20 refusal under 5.20.2, an accepted BYOD input, optional switches off their defaults, the form widgets, and a browser `Run all` |
| 2026-10-29 | `a5a73d16a983fa9a013e0a01d82a842794227d58` (PR #10 head) / `tapas_table_qa_colab.ipynb` blob `b0246d2f0abe1f8be4808ec58fdcf5b54bb9ccb1` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-tapas-a5a73d1-71a2`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–13 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (51 locked packages, 56 s); the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path only, form fields at their defaults, no overrides | 228.6 s | **One pass, no restart, 0 errors**; 13/13 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. 6 of 6 snapshot files verified at `f58317ab`, `cuda:0`; four refusal probes rejected; drawn scene `sample-sanity` (denotation accuracy 1.0). Test (n = 60) value accuracy: first cell 0.017, keyword lookup 0.2, frozen 0.35, adapted 0.267; strict accuracy 0.017 / 0.183 / 0.217 / 0.25; aggregation accuracy 0.5 / 0.767 / 0.583 / 0.7; cell accuracy 0.017 / 0.217 / 0.367 / 0.333 (`delta_vs_frozen` value -0.083, strict 0.033, aggregation 0.117, cell -0.033); verdict `adapted_vs_frozen_value_accuracy` `worse`, `operator_regressions` [`sum`] (mixed metrics, as in the 2026-10-16 runs); `best_epoch` 1 (25,198,598 of 336,734,214 parameters trainable); scene after adaptation denotation accuracy 0.667; adapter 38 tensors, 100,798,688 bytes; reload parity 8 of 8 identical answers. Evidence `docs/execution-evidence/2026-10-29-a5a73d1/`: SHA-256 captured → committed: `tapas_table_qa_colab_a5a73d1_colab-cli-t4_default.ipynb` `69bbe95261445da971d719d45bce4a32845e14b9bbc4f697e6a217710c6211ef` → unchanged (no local path); `tapas_table_qa_colab_a5a73d1_colab-cli-t4_default_exec.log` `f1692af99ae80534076d50907cf5445c6fcafd496091208f536c5ba10b1a9cd6` → `40591525b6b5a63ccd26846fd5feeed7de953fb149452aa26c04574eb8ac88d7` (2 local-path replacements); `tapas_table_qa_colab_a5a73d1_colab-cli-t4_default_run_summary.json` `afdaccb3139749488f004ab7f9bced23bd67db41e1d2966977b08e27a11faa8f` → unchanged (no local path). Not exercised: an accepted BYOD input, optional switches off their defaults, and the form widgets |
| 2026-10-29 | same | same, fresh VM (session `suite-tapas-a5a73d1-71a2`) | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/etc/hostname'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `tapas_table_qa-19`, dropping 20 cells (6 code cells), which reproduces `Run all` stopping at the first error | 110.0 s | **Refused as designed** — 7/7 code cells of the cut copy. The 6 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: hostname: line 1: not valid JSON (Extra data at column 4); each line must be one record object. Fix the file and run this cell again.`. The suite recorded the halting error as `NotebookRefusal`. `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `ea37a58bd7f726eb72d56b035e7c16d126b8dbaa06685917296cd84923528f4d` (Git blob `99e77bdb`), equal to the summary's `run_copy_sha256`. This run says nothing about the 20 cut cells, which did not run in it. Evidence `docs/execution-evidence/2026-10-29-a5a73d1/`: SHA-256 captured → committed: `tapas_table_qa_colab_a5a73d1_colab-cli-t4_refusal.ipynb` `e1b99fa7689a7a1bf0e7ed2cb35c77eed22b66f5aa30386665fd1721221ecc77` → unchanged (no local path); `tapas_table_qa_colab_a5a73d1_colab-cli-t4_refusal_exec.log` `ac900ce03b96fec8101c8617720a76ba8cf183a0d9dc2580d66fea1d4f5100a7` → `ab715991664ab7072cdca5c80ef5be9883b1cc81cbd2a1b56b1113a6c6711a8f` (2 local-path replacements); `tapas_table_qa_colab_a5a73d1_colab-cli-t4_refusal_run_summary.json` `4c1004fd83ee46fca2632914aacee49a6722eeb0cf3b81c56579ca766bc03a95` → unchanged (no local path); `tapas_table_qa_colab_a5a73d1_colab-cli-t4_refusal_run_copy.ipynb` `ea37a58bd7f726eb72d56b035e7c16d126b8dbaa06685917296cd84923528f4d` → unchanged (no local path) |
| 2026-09-20 | `1b74941` / `6ed641ea` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-tapas-table-qa` v3; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout (blob SHA-1 verified against GitHub before execution) | 534.6 s | **PASSED only after a manual restart** (not promotion evidence under NOTEBOOK_SPEC 2.2 RUN10/REL2) — 11/11 code cells ok (1 restart after install cell); 15 files, 1351 MB staged from the Hub into a clean cache; comparison {accuracy: {first_cell: 0.073, keyword: 0.367, frozen: 0.82, adapted: 0.813}, aggregation_accuracy: {first_cell: 0.5, keyword: 0.733, frozen: 0.567, adapted: 0.807}, cell_accuracy: {first_cell: 0.013, keyword: 0.353, frozen: 0.82, adapted: 0.833}, delta_vs_frozen: {accuracy: -0.007, aggregation_accuracy: 0.24, cell_accuracy: 0.013}, by_category: {average: {n: 25, frozen: 0.88, adapted: 0.92, frozen_aggregation: 0.76, adapted_aggregation: 0.76}, count: {n: 25, frozen: 0.64, adapted: 0.64, frozen_aggregation: 0.72, adapted_aggregation: 0.64}, lookup: {n: 25, frozen: 0.92, adapted: 0.88, frozen_aggregation: 0.76, adapted_aggregation: 1}, max: {n: 25, frozen: 0.8, adapted: 0.76, frozen_aggregation: 0.12, adapted_aggregation: 0.92}, min: {n: 25, frozen: 0.84, adapted: 0.84, frozen_aggregation: 0.16, adapted_aggregation: 0.96}, sum: {n: 25, frozen: 0.84, adapted: 0.84, frozen_aggregation: 0.88, adapted_aggregation: 0.56}}}; reload parity {identical_answers: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-tapas-table-qa/v3/evidence/` in the workspace |
| 2026-09-20 | generated at `b0ebfe4` / blob `11134191028d` | Local Windows-venv harness (`run_nb_local.py`: nbclient, fresh `python3` kernel, `CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_OFFLINE=1`, `DIMER_NOTEBOOK_CI_PREINSTALLED=1`), Python 3.12.10, torch 2.14.0+cu130, transformers 4.57.6, pandas 3.0.5, snapshot and shard pre-staged; another job shared the CPU for part of the run | Default sample path, all 11 code cells: pinned install skipped (pre-installed), `stage_missing_files` reported nothing to fetch, `verify_snapshot` PASS (6 files), the shard re-hashed from the pre-staged cache, 4,972 candidates, split 240 / 90 / 150 by table, four refusal probes raised, the city table answered (`Cebu` / COUNT 4.0 / SUM 3,623,462.0), baselines 0.073 / 0.367, frozen test denotation 0.82 / aggregation 0.567 / cell 0.82 in 75.6 s, four epochs 1,401.3 s (validation score 0.707 → 0.785 → 0.793 → 0.800 → 0.796, epoch 3 kept), adapted test 0.82 / 0.827 / 0.833 (`average` 0.88 → 0.92, `count` 0.64 → 0.60, other types unchanged), city table unchanged after adaptation, adapter 100,798,688 B / 38 tensors, reload parity 8/8, 6 outputs written; the committed blob differs from the executed one in markdown prose only (timing figures filled in after this run) | 1864.7 s | PASS — pre-flight only; not promotion evidence |
| 2026-09-20 | generated at `b0ebfe4` / blob `11134191028d` | Local WSL harness (same `run_nb_local.py`, `CUDA_VISIBLE_DEVICES=0`), Python 3.12.3, torch 2.14.0+cu130, RTX 5070 Ti (`cuda:0`), snapshot and shard pre-staged | Default sample path, all 11 code cells; frozen 0.82 / 0.567 / 0.82 in 9.7 s, four epochs 76.7 s, epoch 2 kept, adapted 0.84 / 0.807 / 0.847 (`average`, `min`, `sum` +0.04; `count`, `max`, lookups unchanged), reload parity 8/8 | 147.7 s | PASS — pre-flight only; not promotion evidence |
| 2026-10-10 (10:13:55 UTC start) | `1f8ba588d8e79d3f5ba30dfa48139c146436d742` / `f8e0d36115e9a939928e968ef0f2d9d518f9eab6` (`NOTEBOOK_SOURCE.repository_revision` `144c64e598e4`, `module_sha256` `d160a7493d03…`, generator `build_notebook.py/2.2`, `notebook_spec` 2.2) | Colab CLI 0.7.4 sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-tapas-1f8ba58-71a2`), committed blob fetched at the commit and checked before the VM was allocated; kernel Python 3.13.15, isolated CPython 3.12.12 (51 locked packages, setup 98 s, not reused), `torch 2.14.0+cu130`, `transformers 4.57.6`, `cuda:0` | Default path, every form field at its default (`RUN_EXPERIMENT = False`, BYOD off) | 458.9 s | **PASSED** — one pass, no restart, 0 errors; 13/13 code cells in order (cells 3–5, the carried modules, print nothing); 6 snapshot files digest-verified at `f58317ab2577`; WikiSQL 240/90/150 split; city scene 3/3 frozen and adapted; keyword baseline 0.367 / 0.733 / 0.353; frozen 0.82 / 0.567 / 0.82; 4 epochs, best epoch 3, 204.4 s; adapted 0.813 / 0.807 / 0.833; operator accuracy `max` 0.12 → 0.92, `min` 0.16 → 0.96, lookup 0.76 → 1.0, `sum` 0.88 → 0.56, `count` 0.72 → 0.64; reload parity 8/8. Every figure equals the 2026-09-20 Kaggle T4 run. Evidence in `docs/execution-evidence/2026-10-10-1f8ba58/`: executed notebook SHA-256 `c0e564f785db91a88f50a167a7a09b47154b4023870351e84a0a16cc31609fa2`, `run_summary.json` `fa2b8df80a2cbc610ca58081471c7438d160e45c3993538e848ad0256696c7d5`, `exec.log` `3d4d536f1f2a32b09537ab9fbbe3d9754bbd866e4d2ef8883b9a2ba26cc6f645`. Not exercised: BYOD, the optional `RUN_EXPERIMENT` cell, a browser Run all |
| 2026-10-16 (11:30:00 UTC start) | `88c6b092b2686269cb1d0aae6dfab5e015b2fd6d` / `d2354b18803ba13c7c463f09af425636fddce328` (`NOTEBOOK_SOURCE.repository_revision` `94bc3c1422f8`, `module_sha256` `1f9c2e41c921…`, generator `build_notebook.py/2.2`, `notebook_spec` 2.5) | Colab CLI 0.7.4 sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-tapas-88c6b09-71a2`), committed blob fetched at the commit and checked before the VM was allocated; kernel Python 3.13.15, isolated CPython 3.12.12 (51 locked packages, setup 52 s, not reused), `torch 2.14.0+cu130`, `transformers 4.57.6`, `pandas 3.0.5`, `cuda:0` | Default path, every form field at its default (`RUN_EXPERIMENT = False`, BYOD off) | 220.7 s | **PASSED** (execution) — one pass, no restart, 0 errors; 13/13 code cells in order (cells 3–5, the carried modules, print nothing); 6 snapshot files fetched and digest-verified at `f58317ab2577`; TAT-QA + FinQA sample 130 / 36 / 60 (train 80 lookups + 50 sums; 18 / 18 and 30 / 30 per type), 226 questions token-checked (max 380 of 512, 0 truncated); four dataset refusal probes rejected; city scene frozen 3/3 (`Cebu` NONE, COUNT 4.0, SUM 3,623,462.0). Test split (n = 60), value-equality / strict-operator / aggregation / cell accuracy: first-cell 0.017 / 0.017 / 0.5 / 0.017; keyword 0.2 / 0.183 / 0.767 / 0.217; frozen 0.35 / 0.217 / 0.583 / 0.367; adapted 0.267 / 0.25 / 0.7 / 0.333 (delta vs frozen −0.083 / +0.033 / +0.117 / −0.033). Per type: lookup value 0.4 → 0.33, strict 0.13 → 0.3, aggregation 0.37 → 0.8; `sum` value 0.3 → 0.2, strict 0.3 → 0.2, aggregation 0.8 → 0.6; `operator_regressions` [`sum`]. Frozen vs baselines: above both on value, strict and cell accuracy; on aggregation accuracy a baseline (keyword 0.767) ties or beats the frozen model. Adaptation: 25,198,598 of 336,734,214 parameters trainable, 4 epochs 69.1 s, validation score 0.509 (frozen) → 0.519 → 0.472 → 0.417 → 0.481, best epoch 1. City scene after adaptation 2/3 (the SUM question answered NONE; denotation 0.667, `sample-sanity`). Adapter 38 tensors, 100,798,688 B; reload parity 8/8; 6 outputs written. Reading: a mixed result from one seeded split — adaptation raised strict-operator and aggregation accuracy and lowered value-equality and cell accuracy, with `sum` questions regressing; it is not an improvement and not a benchmark. Evidence in `docs/execution-evidence/2026-10-16-88c6b09/`: executed notebook SHA-256 `fe2729b34b4990ae7e93064674d43c9d5c5ee8b327026c8b41a7888a5660de6b`, `run_summary.json` `533ae348eef65c23a7050b2f2a07e910286a2ff801d0234d0a8fddee4d23952a`, `exec.log` `e560ab844e9745f7722cf45c1cb2791e299e1527a6360d1bf05487ae91c28ee2`. Not exercised: BYOD, the optional `RUN_EXPERIMENT` cell, a browser Run all |
| 2026-10-16 (12:00:42 UTC start) | `d40dbcd9dd090147359b737ae41bf51fb5cc8311` / `e86c8b265bacd298560f6e1a445107d13ca91b71` (`NOTEBOOK_SOURCE.repository_revision` `8c56f6b43a1b`, `module_sha256` `1f9c2e41c921…`, generator `build_notebook.py/2.2`, `notebook_spec` 2.5) | Colab CLI 0.7.4 sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-tapas-d40dbcd-71a2`), committed blob fetched at the commit and checked before the VM was allocated; kernel Python 3.13.15, isolated CPython 3.12.12 (51 locked packages, setup 50 s, not reused), `torch 2.14.0+cu130`, `transformers 4.57.6`, `pandas 3.0.5`, `cuda:0` | Default path, every form field at its default (`RUN_EXPERIMENT = False`, BYOD off) | 223.1 s | **PASSED** (execution) — one pass, no restart, 0 errors; 13/13 code cells in order (cells 3–5, the carried modules, print nothing); 6 snapshot files fetched and digest-verified at `f58317ab2577`; TAT-QA + FinQA sample 130 / 36 / 60 (train 80 lookups + 50 sums; 18 / 18 and 30 / 30 per type), 226 questions token-checked (max 380 of 512, 0 truncated); four dataset refusal probes rejected; city scene frozen 3/3 (`Cebu` NONE, COUNT 4.0, SUM 3,623,462.0). Test split (n = 60), value-equality / strict-operator / aggregation / cell accuracy: first-cell 0.017 / 0.017 / 0.5 / 0.017; keyword 0.2 / 0.183 / 0.767 / 0.217; frozen 0.35 / 0.217 / 0.583 / 0.367; adapted 0.267 / 0.25 / 0.7 / 0.333 (delta vs frozen −0.083 / +0.033 / +0.117 / −0.033). Per type: lookup value 0.4 → 0.33, strict 0.13 → 0.3, aggregation 0.37 → 0.8; `sum` value 0.3 → 0.2, strict 0.3 → 0.2, aggregation 0.8 → 0.6; `operator_regressions` [`sum`]. Frozen vs baselines: above both on value, strict and cell accuracy; on aggregation accuracy a baseline (keyword 0.767) ties or beats the frozen model. Adaptation: 25,198,598 of 336,734,214 parameters trainable, 4 epochs 69.4 s, validation score 0.509 (frozen) → 0.519 → 0.472 → 0.417 → 0.481, best epoch 1. City scene after adaptation 2/3 (the SUM question answered NONE; denotation 0.667, `sample-sanity`). Adapter 38 tensors, 100,798,688 B; reload parity 8/8; 6 outputs written. Reading: a mixed result from one seeded split — adaptation raised strict-operator and aggregation accuracy and lowered value-equality and cell accuracy, with `sum` questions regressing; it is not an improvement and not a benchmark. Every printed metric, per-type figure, validation score, city-scene answer and the reload parity equal the 2026-10-16 run of blob `d2354b18` above (that blob differs from this one in markdown prose only); the differences are timings, setup seconds, worker PID, the embedded repository revision, and the adapter SHA-256 prefix (`e072b70cf1278783` vs `a0aafb62b4233181`, same 38 tensors and byte count; attributed to non-bitwise-deterministic GPU training, not checked further). Evidence in `docs/execution-evidence/2026-10-16-d40dbcd/`: executed notebook SHA-256 `a9ef76d71b42730ede7d871f13a621620953459afdf9c08cea2256fb90c59a68`, `run_summary.json` `e6177c130a1f769456682ecb7c9efe6b261bc4f231200afcad704d783e75c600`, `exec.log` `9c44bc02a30c4774625d85a720717339ec5eced0aaf1791b95d775c70d61a931`. Not exercised: BYOD, the optional `RUN_EXPERIMENT` cell, a browser Run all |

### Hosted Colab T4 run of blob `5ea80d31` (2026-12-11, transformers 5.20.2)

This run executed `530a20ffa05f0b6e16eeea45311441e704fbf10c` (branch `deps/transformers-5.20.2`), notebook `tutorials/tapas_table_qa_colab.ipynb` blob `5ea80d316f18437ca8d453dc7dc8812f9f23eb99`, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`. All 40 cells have the same ids, order and source as the blob. This blob is the current blob; the runs of `b0e2a3c7` and earlier blobs are history (REL14). The blob between `b0e2a3c7` and this one, `2fd1fa98` (filelock 4.3.3, `a675d30`, 2026-12-07), has no recorded hosted run.

**One pass, no restart, 0 errors** (default path, 2026-12-11 12:03:39 UTC start). Default settings, no overrides; session `suite-tapas-530a20f-71a2`; wall 261.2 s (`wall_s`); `code_cells` 13, all logged in order by `exec.log` (`executed_cells` 10: the cells that printed output); 0 errors. Isolated environment: Python 3.12.12, torch 2.14.0+cu130, transformers 5.20.2, pandas 3.0.5, 64 locked packages. Retained evidence: [`execution-evidence/2026-12-11-530a20f/`](execution-evidence/2026-12-11-530a20f/).

Printed by the run (verbatim lines from the executed outputs):

```text
{'value_accuracy': {'first_cell': 0.017, 'keyword': 0.2, 'frozen': 0.35, 'adapted': 0.267}}
{'strict_accuracy': {'first_cell': 0.017, 'keyword': 0.183, 'frozen': 0.217, 'adapted': 0.25}}
{'aggregation_accuracy': {'first_cell': 0.5, 'keyword': 0.767, 'frozen': 0.583, 'adapted': 0.7}}
{'cell_accuracy': {'first_cell': 0.017, 'keyword': 0.217, 'frozen': 0.367, 'adapted': 0.333}}
{'delta_vs_frozen': {'value_accuracy': -0.083, 'strict_accuracy': 0.033, 'aggregation_accuracy': 0.117, 'cell_accuracy': -0.033}}
{'operator_regressions': ['sum']}
{'scene_after_adaptation': {'denotation_accuracy': 0.667}, 'verdict': 'sample-sanity'}
{'artifact': 'outputs/tapas_table_qa_adapter', 'format': 'org.valcorza.tapas-large-wtq.adapter.v1', 'tensors': 38, 'bytes': 100798688, 'sha256': '8b64330f1b96c336...'}
{'reload_parity': {'identical_answers': 8, 'of': 8}, 'reloaded_best_epoch': 1}
{'experiment': 'skipped (RUN_EXPERIMENT = False); the default path above is complete'}
```

**Comparison with transformers 4.57.6.** Against the 2026-11-03 default run of `b0e2a3c7` (`258b037`, the latest committed 4.57.6 run), every printed result is equal. "Equal" here means equal after the comparison script's masking: it masks hex digests of 12 or more characters, clock times, durations and `/content`, `/tmp`, `/root` and `/home` paths, and it skips install, progress and library-warning lines, the isolated-environment and worker lines and the Hub's unauthenticated-request notice. The differences are the transformers version and the "Truncation was not explicitly activated" notice, which 5.20.2 no longer prints. Among the masked or skipped lines, the printed prefix of the adapter's SHA-256 differs (`f03189879430c3e7` to `8b64330f1b96c336`, same 38 tensors and byte count), as it already did between the two 2026-10-16 runs, both under 4.57.6; the cause was not checked. The kernel's Python patch release (3.13.16 to 3.13.18), the number of locked packages (51 to 64), the `repository_revision` and `module_sha256` of the carried code, and timings differ too, and the Hub's unauthenticated-request notice is now printed. Between the two locks filelock also moved, from 4.2.5 to 4.3.3. This is one run per version; it does not show that the two versions train identically.

**Local-path redaction.** As for the earlier records, the local run directory in `exec.log` was replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-12-11-530a20f/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `tapas_table_qa_colab_530a20f_colab-cli-t4_default.ipynb` | `ebd781929f19dccfb8992da1bd0d229a3796abee1c10750d47812ec46baadda6` | `ebd781929f19dccfb8992da1bd0d229a3796abee1c10750d47812ec46baadda6` (unchanged, no local path) |
| `exec.log` | `67c43577d3a28b319c7b9671e729c917dd6156cdb53aae98f8a2a35a31655ef5` | `5ec25e8112b6940a617f45e2bc8231fa1c968c5b6d6dae352dee0e23087613c0` (2 local-path replacements) |
| `run_summary.json` | `9c058944e054722ca1e029661c383cb8fb8e0c2fab174d7d9c9f4642c9163cd3` | `9c058944e054722ca1e029661c383cb8fb8e0c2fab174d7d9c9f4642c9163cd3` (unchanged, no local path) |

Not exercised by this run: the scripted DAT20 refusal under transformers 5.20.2 (last recorded for `b0e2a3c7`, 2026-11-03), an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

### Hosted Colab T4 runs of blob `b0e2a3c7` (2026-11-03)

History (REL14): `b0e2a3c7` was the current blob on 2026-11-03; the filelock 4.3.3 lock upgrade of 2026-12-07 and then the transformers 5.20.2 change replaced it (record above). These records are kept as they were written.

These runs executed `main` at `258b037e61e21c266ea69a78ed1e18c50013ff2c`, notebook `tutorials/tapas_table_qa_colab.ipynb` blob `b0e2a3c7be7ef19ab80ff0795958c5e8860c8d26`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-03 12:22:31 UTC start). Default settings, no overrides; session `suite-tapas-258b037-71a2`; wall 280.3 s (`wall_s`); `code_cells` 13, all logged in order by `exec.log` (`executed_cells` 10: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-03-258b037/`](execution-evidence/2026-11-03-258b037/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verdicts': {'frozen_vs_baselines': {'value_accuracy': 'frozen above both baselines', 'strict_accuracy': 'frozen above both baselines', 'aggregation_accuracy': 'a baseline ties or beats the frozen model', 'cell_accuracy': 'frozen above both baselines'}, 'adapted_vs_frozen_value_accuracy': 'worse', 'adapted_vs_frozen_strict_accuracy': 'improved', 'adapted_vs_frozen_aggregation_accuracy': 'improved', 'adapted_vs_frozen_cell_accuracy': 'worse'}}
{'operator_regressions': ['sum']}
{'verdicts': {'frozen_vs_baselines': {'value_accuracy': 'frozen above both baselines', 'strict_accuracy': 'frozen above both baselines', 'aggregation_accuracy': 'a baseline ties or beats the frozen model', 'cell_accuracy': 'frozen above both baselines'}, 'adapted_vs_frozen_value_accuracy': 'worse', 'adapted_vs_frozen_strict_accuracy': 'improved', 'adapted_vs_frozen_aggregation_accuracy': 'improved', 'adapted_vs_frozen_cell_accuracy': 'worse'}, 'operator_regressions': ['sum']}
{'report': 'outputs/tapas_table_qa_evaluation_report.json'}
{'scene_after_adaptation': {'denotation_accuracy': 0.667}, 'verdict': 'sample-sanity'}
{'artifact': 'outputs/tapas_table_qa_adapter', 'format': 'org.valcorza.tapas-large-wtq.adapter.v1', 'tensors': 38, 'bytes': 100798688, 'sha256': 'f03189879430c3e7...'}
{'reload_parity': {'identical_answers': 8, 'of': 8}, 'reloaded_best_epoch': 1}
{'experiment': 'skipped (RUN_EXPERIMENT = False); the default path above is complete'}
```

**Refused as designed** (DAT20 refusal record, 2026-11-03 12:29:52 UTC start, blob `b0e2a3c7`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/etc/hostname'`. The suite cut the run copy right after the refusing cell `tapas_table_qa-19`, dropping 20 cells (6 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `1975921cd00425ac023f84fc37df9f35dc356d0f82e818504fc2930f498750b8` (Git blob `172bfa7b`), equal to the summary's `run_copy_sha256`. Its 7 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `NotebookRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: hostname: line 1: not valid JSON (Extra data at column 2); each line must be one record object. Fix the file and run this cell again.
```

This run says nothing about the 20 cut cells, which did not run in it. Session `suite-tapas-258b037-71a2`, wall 119.5 s. Retained evidence: [`execution-evidence/2026-11-03-258b037-refusal/`](execution-evidence/2026-11-03-258b037-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-03-258b037/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `tapas_table_qa_colab_258b037_colab-cli-t4_default.ipynb` | `c77fe8b24b002d25ababf9f7d5c2a6c6bfff9f86fc47969ec37973433efd33da` | `c77fe8b24b002d25ababf9f7d5c2a6c6bfff9f86fc47969ec37973433efd33da` (unchanged, no local path) |
| `exec.log` | `be1a10ec1a9f42b467744d9a7ef7d3c75eea3e2c257857b03b47d4759677c048` | `003437feb70035e4ae8ab6b86a8e414f4147a7fda6af58315d6560c55d3a09b9` (2 local-path replacements) |
| `run_summary.json` | `f45b7e7e1581ed35acf1fe38884034c4f7fee141c35424fb24a2d0e7461e59ff` | `f45b7e7e1581ed35acf1fe38884034c4f7fee141c35424fb24a2d0e7461e59ff` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-258b037-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `tapas_table_qa_colab_258b037_colab-cli-t4_refusal.ipynb` | `e631fd438bf2de72d213d9ff1dcefb4dc7f21d8206762713c477bbb0cf7f5077` | `e631fd438bf2de72d213d9ff1dcefb4dc7f21d8206762713c477bbb0cf7f5077` (unchanged, no local path) |
| `exec.log` | `3cc84b591c9673ca45f1bea8115891aae5ff252872f62683fd9bcbebfc3e3d19` | `91e90733a3a34dd9ae66da4354db9826e5db2061c1ea027125c1465fb100e3a8` (2 local-path replacements) |
| `run_summary.json` | `d0d965e53e04e792447d0c983b0994a131623e634e8e749df36ff6bd0178f6ab` | `d0d965e53e04e792447d0c983b0994a131623e634e8e749df36ff6bd0178f6ab` (unchanged, no local path) |
| `run_copy.ipynb` | `1975921cd00425ac023f84fc37df9f35dc356d0f82e818504fc2930f498750b8` | `1975921cd00425ac023f84fc37df9f35dc356d0f82e818504fc2930f498750b8` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

## Current status

**Candidate (2026-12-11, REL14).** The current blob `5ea80d31` (`530a20f`, branch `deps/transformers-5.20.2`: transformers 5.20.2, tokenizers 0.23.3 and huggingface-hub 1.32.0 in the recompiled lock) passed its default path on a hosted Colab Tesla T4 on 2026-12-11 (Colab CLI `colab exec -f`, not a browser `Run all`; 13/13 code cells, one pass, no restart, 0 errors, 261.2 s wall). Every printed result equals the 2026-11-03 run of `b0e2a3c7` under transformers 4.57.6 after the comparison's masking: on the 60 test questions value-equality / strict-operator accuracy frozen 0.35 / 0.217, adapted 0.267 / 0.25, `operator_regressions` [`sum`], reload parity 8/8 — still a mixed result, not an improvement; the 2026-12-11 record above lists the differences. Only the default path ran under 5.20.2: the scripted DAT20 refusal was not re-run for this blob (its last recorded run is of `b0e2a3c7`, 2026-11-03), and neither was a hosted BYOD input. The hosted runs of earlier blobs, including `b0e2a3c7` and `b0246d2f`, are history for it (REL14); the blob between `b0e2a3c7` and this one, `2fd1fa98` (filelock 4.3.3, 2026-12-07), has no recorded hosted run. REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, and the status stays Candidate until a reviewer/integrator accepts the record.

History (REL14): the blob `b0e2a3c7` (`main` at `258b037`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03 and is history since the filelock 4.3.3 lock upgrade of 2026-12-07) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `tapas_table_qa-19`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `b0246d2f`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, and the status stays Candidate until a reviewer/integrator accepts the record.

**History (REL14).** Verification then pending on the revision (TAT-QA lookups + FinQA sums) — its earlier blob `e86c8b26` at commit `d40dbcd` completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-16 (Colab CLI 0.7.4 sequential execution, 13/13 code cells, 223.1 s; on the 60 test questions value-equality / strict-operator accuracy frozen 0.35 / 0.217, adapted 0.267 / 0.25, `operator_regressions` [`sum`], reload parity 8/8 — a mixed result, not an improvement; every printed metric equals the earlier run of blob `d2354b18` at commit `88c6b09`, which differs from this blob in prose only); status then stayed Candidate until a reviewer/integrator accepted that record. Earlier records, for the previous WikiSQL revisions and not evidence for the current notebook: the 2026-09-20 Kaggle T4 run of blob `6ed641ea` PASSED only after a manual restart following the in-kernel install cell, so under NOTEBOOK_SPEC 2.2 (RUN10, REL2) it is not promotion evidence; the regenerated notebook (isolated uv environment, no restart) — blob `f8e0d361` at commit `1f8ba58` — completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-10 (Colab CLI 0.7.4 sequential execution, 13/13 code cells, 458.9 s; frozen accuracy / aggregation / cell 0.82 / 0.567 / 0.82, adapted 0.813 / 0.807 / 0.833, reload parity 8/8, the same figures as the Kaggle T4 run). History: the `E2E` notebook blob `6ed641ea` (committed at `1b74941`) executed top-to-bottom in a clean Kaggle Tesla T4 runtime on 2026-09-20 (11/11 ok (1 restart after install cell), 534.6 s, 15 files, 1351 MB fetched from the Hub and digest-verified inside the notebook) with no repository checkout; it was taken as the REL1/REL10 evidence before the 2026-10-05 review. The local pre-flight rows above are what preceded it and remain history. Any later change to the carried modules or to the notebook produces a new blob, and the registry returns to **Candidate** until a clean run of that blob is recorded here.

The blob `b0246d2f` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `d104189`) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line (previously a differently prefixed line), with no traceback, and stops Run all at that cell; genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20). On 2026-10-29 its default path (13/13 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `tapas_table_qa-19`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs, including `e86c8b26`, are history for it (REL14).

Facts a reviewer should still weigh (current TAT-QA + FinQA revision): the pinned WTQ head selects cells from one
column (`select_one_column: true`), so every gold in the sample lies in one column and FinQA's averages (one row
across year columns) were dropped — COUNT and AVERAGE are not exercised; question type and source are confounded
(every lookup is TAT-QA, every sum is FinQA), so per-type differences also reflect the two datasets; the split is
FinQA-report-disjoint and TAT-QA-table-disjoint, with cross-source report overlap not checked; the conversion is a
necessary condition for answerability, not proof (report text, units and scale are dropped; the 114 accepted FinQA
sums are listed in the fix cycle's audit file); the 36-question validation split moves each measure in steps of about
three points, and the epoch is selected on the mean of value-equality, aggregation and cell accuracy on validation
only; supervision for sums is the number only (no cell labels), as the checkpoint was trained; reload parity is a
serialisation check, not evidence of task performance; and the city table re-answered after adaptation is three
questions of evidence about behaviour outside the corpus, not a measurement. The previous WikiSQL revision's figures
stay in the dated rows above and do not describe the current notebook.
