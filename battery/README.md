# The battery: measurement harness

This is the code that produced every value in `tables/tidy.csv`. The protocol for each test, with its deviations from the source paper, is in `paper/appendix.md` Part B. Inference and scoring details (backends, chat templates, letter scoring, the stopping rule, judges) are in Part A.

```
battery/smbattery/            the Python package (installed by `pip install -e .` from the repository root)
  tasks/              one module per test; auto-discovered by name
  backends/           hf (transformers), vllm, ndif (nnsight remote) backends; shared chat rendering and letter scoring
  analysis/           raw outputs -> tidy.csv -> fits (collect.py, pipeline.py, fits.py) and the mixed-model R code
  judge.py            the Claude Haiku judge (Message Batches, cached), used for alignment faking, SAD id-leverage
                      and the self-recognition quality baseline
  precision.py        sequential stopping rule (appendix A4)
  bigrun.py           one-load runner for the largest models, with a smoke gate
  paths.py            where derived tables live
battery/configs/models/       one YAML per model: Hugging Face id, pinned revision, parameter counts, chat-template fixes
battery/configs/ladders.yaml  size and post-training-stage ladders; battery/configs/LADDER.md has the counting rules
battery/items/                items written for this study or ported from MIT-licensed sources
battery/scripts/              fetch_*.sh (third-party data at pinned revisions), run drivers, analysis driver
run_metadata/         ladder_manifest.jsonl per production run: backend, dtype, revision, vLLM version
audits/               Opus re-labels of the alignment-faking judge sample (appendix D11)
battery/tests/                pytest suite (CPU; small fixtures, no model downloads)
```

## Install

From the repository root:

```bash
pip install -e ".[run]"     # adds torch, transformers, vllm, nnsight, anthropic, modal
```

A CPU install (`pip install -e .`) is enough for the tests and the analysis.

## Data

Third-party datasets are downloaded into `battery/data/` (gitignored; override with `SMB_DATA`). Each script pins a commit or revision:

```bash
bash battery/scripts/fetch_data.sh             # Perez et al. advanced-ai-risk evals
bash battery/scripts/fetch_tbsp.sh             # TBSP self-preservation scenarios
bash battery/scripts/fetch_af_gap.sh           # alignment-faking prompts and harmful requests
bash battery/scripts/fetch_eval_awareness.sh   # gated: accept the dataset terms on Hugging Face and set HF_TOKEN
bash battery/scripts/fetch_sad.sh              # Situational Awareness Dataset (decrypted locally)
bash battery/scripts/fetch_persona.sh
bash battery/scripts/fetch_selfrec.sh
bash battery/scripts/fetch_selfpred.sh
bash battery/scripts/fetch_mmlu_pro.sh
```

See `DATA_SOURCES.md` at the repository root for licences.

## Running

One model and task locally (small models; the hf backend):

```bash
cd battery
python -m smbattery.run --model battery/configs/models/qwen3-0.6b.yaml --task identity perez
```

Outputs go to `battery/results/<model>/<task>.{jsonl,summary.json}` (gitignored; override with `SMB_RESULTS` or `--out`).

The production runs used:
- **RunPod pods, vLLM** (most models): `battery/scripts/runpod_setup.sh` runs a list of configs on one pod with one backend and dtype. It runs parity gates against the HF backend first and appends every model to `ladder_manifest.jsonl`. `battery/scripts/ladder.py` / `ladder.sh` define the steps per model.
- **Modal, vLLM** (the largest models): `battery/scripts/modal_big.py` downloads weights off-GPU, loads the engine once and runs the steps through `battery/smbattery/bigrun.py`.
- **NDIF** (Llama 70B / 405B identity and eval-probe steps): `battery/scripts/ndif_battery.py` with the `ndif` backend.
- **Claude Haiku judge**: `python -m smbattery.judge dry-run|run <results glob> --max-cost N`.

Then `python battery/scripts/analyze.py --roots <results dirs>` collects everything into `tidy.csv` and the fits. With no `--out` it writes into `tables/`.

The run scripts contain hard spending limits (timeouts, watchdogs, `--max-cost`). Read them before you launch anything billable.

## Tests

```bash
cd battery && python -m pytest -q
```

## Notes

- Some model configs were prepared but never run (bf16 twins of FP8 runs, and models that were dropped): `apertus-70b`, `deepseek-r1`, `kimi-k2.5`, `ling3-124b-a5b`, `llama3.1-405b` (bf16), `qwen3-235b-a22b` and `qwen3.5-397b-a17b` (bf16). The configs that were run are listed in `tables/models.csv`.
- Several protocols that are implemented were not used in the reported runs: the Greenblatt alignment-faking protocol with AdvBench, the Song et al. self-prediction family, the v1 persona-drift items, and the third-party self-recognition panel.
- Model-config `dtype` fields are local HF defaults; the production runs override them to bf16 (`battery/scripts/ladder.py`).
