# TAPAS Table Question Answering Pipeline

DIMER inference and bounded fine-tuning wrapper for **`google/tapas-large-finetuned-wtq`** — table question answering by cell selection plus one aggregation operator (NONE/SUM/AVERAGE/COUNT) — pinned to an immutable Hugging Face revision and loaded only from a digest-verified local snapshot.

## Upstream alignment

- Model: `google/tapas-large-finetuned-wtq` (TAPAS large, 24 layers, hidden 1024, BERT-style encoder with cell-selection and aggregation heads, fine-tuned on SQA → WikiSQL → WikiTableQuestions; `reset` position embeddings)
- Revision: `f58317ab2577d17647d9acafa790c744a0388b30`
- Upstream weight license: Apache-2.0
- Upstream task: table question answering (WTQ); the model selects cells and an operator, it never emits a number
- Repository adaptation: a bounded fine-tuning contract (`evaluate`, `adapt`, `save_artifact`, `from_artifact`) over the last encoder blocks and the three heads, with the checkpoint's own weak-supervision loss; the base weights are never modified on disk. The numeric value for SUM/AVERAGE/COUNT is computed by this package from the selected cells and labelled as such.

## Quick start

```python
from tapas_table_qa_pipeline import TAPASTableQAPipeline

table = {
    "City": ["Manila", "Cebu", "Davao", "Baguio"],
    "Population (2020)": ["1,846,513", "964,169", "1,776,949", "366,358"],
    "Region": ["NCR", "Region VII", "Region XI", "CAR"],
}
pipe = TAPASTableQAPipeline.from_pretrained()          # cuda:0 if available, else cpu
result = pipe.answer(table, "What is the total population of Manila and Davao?")
print(result["aggregation"], result["cells"], result["numeric_answer"])   # SUM ['1,846,513', '1,776,949'] 3623462.0
```

`answer(table, query)` takes one table as `{column: [cells]}` or `[{column: cell}, ...]` — every header and cell a `str` — and one question, and returns `cells`, `coordinates`, `aggregation`, the upstream-style `answer` string, `numeric_answer` (pipeline arithmetic over the selected cells; `None` when a cell does not parse, listed in `unparsed_cells`), the four `aggregation_logits`, `n_tokens`, `tokens_before_truncation`, `rows_kept` and `truncated`. Cells are selected at a fixed sigmoid threshold `CELL_THRESHOLD = 0.5` and the operator by argmax, exactly as the upstream `convert_logits_to_predictions`. Ceilings: `MAX_ROWS = 64`, `MAX_COLUMNS = 32` (rejected), `MAX_TOKENS = 512` (the tokenizer truncates: cell text trimmed, then trailing rows dropped — reported, never silent), `MAX_QUERY_CHARS = 500`, `MAX_CELL_CHARS = 200`. `denotation_accuracy(results, golds)` is the shipped metric helper.

## Adaptation contract

```python
from tapas_table_qa_pipeline import (
    TAPASTableQAPipeline, build_sample_dataset, CORPORA, fetch_corpus, load_byod_dataset,
    split_dataset, sample_candidates,
)

splits = build_sample_dataset(sample_candidates({k: fetch_corpus(k) for k in CORPORA}), seed=42)  # TAT-QA lookups + FinQA sums, 130 / 36 / 60
# or: splits = split_dataset(load_byod_dataset("my_questions.jsonl"), seed=42)          # {id, table, question, answer}

pipe = TAPASTableQAPipeline.from_pretrained()                       # cuda:0 if available, else cpu
frozen = pipe.evaluate(splits["test"])                              # accuracy, aggregation_accuracy, cell_accuracy, per_category
result = pipe.adapt(splits["train"], splits["validation"], epochs=4, lr=5e-5, trainable_layers=2)
adapted = pipe.evaluate(splits["test"])
pipe.save_artifact("outputs/adapter")                               # adapter.safetensors + manifest.json
again = TAPASTableQAPipeline.from_artifact("outputs/adapter")
```

- Records are `{id, table, question, answer, category?}`: `table` is `{column: [cells]}` with every header and cell a `str` (the `answer` ceilings), `answer` = `{aggregation: NONE|SUM|AVERAGE|COUNT, coordinates: [[row, col], ...], denotation: [cell, ...] | number}` — a `NONE` denotation is the selected cells, an operator denotation is the number the operator produces from them, and `validate_dataset` checks both (8..20,000 records, unique ids). `split_dataset` is a seeded split by normalised table content; `check_split_disjoint` asserts no table is shared.
- The default sample (`samples.py`) is TAT-QA lookups plus FinQA sums over company financial-report tables, from datasets not named in the checkpoint's documented SQA → WikiSQL → WTQ fine-tuning chain (content overlap was not audited): `tatqa_dataset_train.json` from the Hub dataset `next-tat/TAT-QA` at revision `c96247f5077eac447f63527fd3dcfdc58bb56d6a` (CC BY 4.0) and FinQA's `dataset/{train,dev,test}.json` from `github.com/czyssrs/FinQA` at commit `0f16e2867befa6840783e58be38c9efb9229d742` (MIT; its Hub card says CC BY 4.0, so it is attributed as CC BY 4.0 too), each fetched whole and refused on any byte-count or SHA-256 mismatch (`CORPORA`). Every gold lies in one column, because the pinned WTQ config has `select_one_column: true` (BYOD golds are held to the same rule); a TAT-QA span must occur once in the table, and every term of a FinQA addition chain must match one cell inside FinQA's evidence rows and agree with FinQA's displayed answer within its rounding. The seeded draw is FinQA-report-disjoint and TAT-QA-table-disjoint (cross-source report overlap not checked): 130 / 36 / 60 questions (train lookup 80, sum 50; validation 18 and test 30 per type), and every sampled question is tokenized to confirm nothing is truncated at 512 tokens. **COUNT and AVERAGE are not exercised by the default sample** (no single-column source for either). Nothing is redistributed by this repository.
- `evaluate(records)` answers every record through `answer` and returns `denotation_metrics` (`metrics.py`), computed on the pipeline's final answer (cells under `NONE`, else the operator's number): **value-equality accuracy** (`value_accuracy`: the value is right whatever operator produced it) and **strict-operator accuracy** (`strict_accuracy`: the operator is the gold one and the value is right), co-primary, plus aggregation accuracy and cell accuracy as diagnostics — overall, per category and per gold operator. `adapt` selects the epoch on the validation split by the mean of value-equality, aggregation and cell accuracy.
- `adapt(train, val=None, *, epochs=4, lr=5e-5, batch_size=8, trainable_layers=2, seed=0, progress=None)` trains only the last `trainable_layers` encoder blocks and the cell-selection, column and aggregation heads (25,198,598 of 336,734,214 parameters by default) with the model's own weak-supervision loss — a lookup's gold cells label its tokens, an operator question carries only its number as `float_answer` — AdamW, gradient clipping at 1.0, seeded shuffling, batches padded to their longest table; epoch 0 records the frozen model and the epoch with the highest validation score (the mean of the three measures) is kept. The update is transactional: an exception restores the frozen weights. A record whose gold cells lie past the `MAX_TOKENS` truncation point is refused.
- `save_artifact(dir)` writes the trained tensors as `adapter.safetensors` plus a `manifest.json` (format `org.valcorza.tapas-large-wtq.adapter.v1`: base id, revision and weight digest, tensor names, file size and SHA-256, training configuration, epoch history); `from_artifact(dir)` re-verifies the base snapshot, checks the manifest, the digest and the exact tensor set before deserialising, refuses any tensor outside the encoder blocks and heads, and overlays the tensors onto a freshly loaded base.

## Weights layout

```
weights/tapas-large-wtq/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + sha256 (verified on every load)
  config.json                # TapasForQuestionAnswering architecture, aggregation_labels, max_num_rows/columns
  tokenizer_config.json, special_tokens_map.json, vocab.txt
  model.safetensors          # 1346985282 bytes, git-ignored
  README.md                  # upstream card listed in the manifest; not used by the loader
```

`from_pretrained()` calls `stage_missing_files()` then `verify_snapshot()` and refuses to load if any manifest file is missing or its SHA-256 differs. On a fresh clone (manifest committed, weights git-ignored) `from_pretrained(allow_download=True)` fetches only the missing files at the pinned revision; the default is to refuse. Without any manifest, `allow_download=True` loads from the Hub with `revision=f58317ab2577d17647d9acafa790c744a0388b30`.

## Tests and smoke

```
pip install -e . --no-deps
pytest -q -o addopts= tests      # offline, no weights needed; test_model_backed.py runs only with torch and the staged snapshot
```

Smoke (loads the verified snapshot on CPU; measured numbers are in `MODEL_CARD.md` → Runtime):

```python
from tapas_table_qa_pipeline import TAPASTableQAPipeline

pipe = TAPASTableQAPipeline.from_pretrained(device="cpu")
print(pipe.answer({"City": ["Manila", "Cebu"], "Region": ["NCR", "Region VII"]}, "Which city is in Region VII?")["cells"])
```

Runtime note: the `TapasTokenizer` in `transformers` 4.57.6 failed under `pandas==3.0.5` (string columns rejected its `Cell` objects, and positional `row[col_index]` on a `Series` was removed). The pinned `transformers==5.20.2` no longer needs help there (checked with `pandas==3.0.5`: a plain `DataFrame` gives the same encoding), but the loader keeps its workaround: it builds the frame with `dtype=object` through a `DataFrame` subclass whose `iterrows()` yields position-indexed rows. No tokenizer code is modified.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/tapas-table-question-answering-pipeline/blob/main/tutorials/tapas_table_qa_colab.ipynb)

`tutorials/tapas_table_qa_colab.ipynb` is declared `E2E` under DIMER Notebook Specification 2.5 (kind `TUTORIAL`) and is **standalone** (§4): generated by `tools/build_notebook.py`, it carries the package's three modules (`pipeline.py`, `metrics.py`, `samples.py`), the model identity, the 6-file manifest digests and the runtime pins, so the exported notebook runs without this repository (parity enforced by `tests/test_notebook_parity.py` and `tools/validate_release_assets.py`; see `tutorials/README.md`). It stages and digest-verifies the snapshot, fetches the four digest-pinned TAT-QA / FinQA files (the Hub and `raw.githubusercontent.com`), converts their answers to single-column gold cells, draws a FinQA-report- and TAT-QA-table-disjoint sample (130 / 36 / 60 questions: lookups and sums; COUNT and AVERAGE are not exercised), tokenizes every sampled question to confirm nothing is truncated, answers the synthetic city table through the inference contract with an input manifest and a rejection probe, scores the frozen model's value-equality and strict-operator accuracy (co-primary) plus aggregation and cell accuracy per question type on the 60 held-out questions beside the first-cell and keyword-lookup baselines, runs a bounded fine-tuning of the last two encoder blocks and the three heads with the model's own weak-supervision loss and validation-only epoch selection, re-scores the held-out split and the city table, exports the adapter and reloads it with verified parity, and writes `tapas_table_qa_train.jsonl`, `tapas_table_qa_input_manifest.json`, `tapas_table_qa_evaluation_report.json`, `tapas_table_qa_answers.csv`, `tapas_table_qa_adapter/` and `tapas_table_qa_result.json` under `outputs/`.

The default path runs on CPU and uses CUDA automatically when present; the latest recorded fresh Colab T4 run (the current blob `5ea80d31`, commit `530a20f`, transformers 5.20.2, Colab CLI, 2026-12-11) took 261.2 s end to end (earlier runs under transformers 4.57.6: 280.3 s for blob `b0e2a3c7` on 2026-11-03 and 223.1 s for blob `e86c8b26`, commit `d40dbcd`, on 2026-10-16; a run of blob `d2354b18`, prose-only differences, took 220.7 s; the previous WikiSQL revision, blob `f8e0d361`, took 458.9 s). The metrics it prints are one seeded split of one 226-question sample: workflow execution, artifact parity and held-out performance are separate results, and none of them is an accuracy benchmark or production-fitness evidence.

## Release status

**Candidate** — the current blob `5ea80d31` (`530a20f`, branch `deps/transformers-5.20.2`: transformers 5.20.2, tokenizers 0.23.3 and huggingface-hub 1.32.0 in the recompiled lock) passed its default path on a hosted Colab Tesla T4 on 2026-12-11 (Colab CLI `colab exec -f`, not a browser `Run all`; 13/13 code cells, one pass, no restart, 0 errors, 261.2 s wall). Every printed result equals the 2026-11-03 run of `b0e2a3c7` under transformers 4.57.6 after the comparison's masking: on the 60 test questions value-equality / strict-operator accuracy frozen 0.35 / 0.217, adapted 0.267 / 0.25, `operator_regressions` [`sum`], reload parity 8/8 — still a mixed result, not an improvement; the record in `docs/release-verification.md` lists the differences. Only the default path ran under 5.20.2: the scripted DAT20 refusal was not re-run for this blob (its last recorded run is of `b0e2a3c7`, 2026-11-03), and neither was a hosted BYOD input. The hosted runs of earlier blobs, including `b0e2a3c7` and `b0246d2f`, are history for it (REL14); the blob between `b0e2a3c7` and this one, `2fd1fa98` (filelock 4.3.3, 2026-12-07), has no recorded hosted run. REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, and the status stays Candidate until a reviewer/integrator accepts the record.

History (REL14): the blob `b0e2a3c7` (`main` at `258b037`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03 and is history since the filelock 4.3.3 lock upgrade of 2026-12-07) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `tapas_table_qa-19`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `b0246d2f`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, and the status stays Candidate until a reviewer/integrator accepts the record.

History (REL14): verification then pending on the revision (TAT-QA lookups + FinQA sums, value-equality and strict-operator rules) — its earlier blob `e86c8b26` at commit `d40dbcd` completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-16 (Colab CLI 0.7.4 sequential execution, 13/13 code cells, 223.1 s; on the 60 test questions value-equality / strict-operator accuracy frozen 0.35 / 0.217, adapted 0.267 / 0.25, `operator_regressions` [`sum`], reload parity 8/8 — a mixed result, not an improvement; every printed metric equals the earlier run of blob `d2354b18` at commit `88c6b09`, which differs from this blob in prose only); status then stayed Candidate until a reviewer/integrator accepted that record. Earlier record, for the previous WikiSQL revision: blob `f8e0d361` at commit `1f8ba58` completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-10 (Colab CLI 0.7.4, 13/13 code cells, 458.9 s; frozen accuracy / aggregation / cell 0.82 / 0.567 / 0.82, adapted 0.813 / 0.807 / 0.833, reload parity 8/8) — not evidence for the current notebook. History: the `E2E` notebook blob `6ed641ea` (committed at `1b74941`) executed top-to-bottom in a clean Kaggle Tesla T4 runtime on 2026-09-20 (11/11 ok (1 restart after install cell), 534.6 s); the record is in `docs/release-verification.md` and `STATUS.md`. Static and unit checks — including the standalone generator parity checks — are necessary but were never the evidence; the hosted run is. A later change to the carried modules or the notebook returns the status to Candidate until re-verified.

The blob `b0246d2f` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `d104189`) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line (previously a differently prefixed line), with no traceback, and stops Run all at that cell; genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20). On 2026-10-29 its default path (13/13 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `tapas_table_qa-19`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs, including `e86c8b26`, are history for it (REL14).

## Documents

- [`MODEL_CARD.md`](MODEL_CARD.md) — MODEL_CARD_SPEC 1.1 card
- [`docs/WEIGHTS.md`](docs/WEIGHTS.md) — weight provenance and hosting
- [`STATUS.md`](STATUS.md) — release status

## Licensing

Repository code is Apache-2.0 (see `LICENSE`). The upstream weights are Apache-2.0; see `docs/WEIGHTS.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
