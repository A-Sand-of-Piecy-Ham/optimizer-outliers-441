# Which training choice makes small language models hard to quantize?

CS 441 final project (Max Wanger). Twenty-four small byte-level GPTs are trained so that they differ in one choice at a time: the optimizer (AdamW, Muon, OrthoAdam), the norm gain (per-channel or scalar), and the weight decay. Each is then quantized to int4. The main finding: Adam's update rule creates outlier channels, and those outliers are what make rotation before quantization (QuaRot-style) pay off. Muon and OrthoAdam models have neither the outliers nor the payoff.

## Where to start

- **Report:** [docs/REPORT.md](docs/REPORT.md), with Figures 1 and 2 in `docs/`. Every number in it comes from a file in `runs/twins/`.
- **Video:** linked in the report's section 5 (the link is added at submission).
- **Check a number without a GPU:** `runs/twins/*.json` holds every result, and `studies/twins/figures.py` redraws both figures from them.
- **What is not here:** model checkpoints and activations (about 7 GB), and the author's own writing (79 documents, kept private). So `collect_own.py` and `tag_dirs.py` cannot be re-run from this repo; their outputs are in `runs/twins/quant_p_text_own.json` and `runs/twins/tag_dirs.json`.

## Layout

| Path | What it holds |
|---|---|
| `studies/twins/run.py` | The model, the three optimizers, training, and the outlier statistics and probes for each checkpoint |
| `studies/twins/quant_p.py` | int4 quantization with and without rotation, the rotation benefit P, and the stratified permutation test. `--text NAME FILE...` evaluates on any text |
| `studies/twins/reanalyse.py`, `neg_scales.py` | Cross-seed alignment and the "erase" test, from saved activations |
| `studies/twins/tag_dirs.py` | Exploratory: tag directions in the author's writing, and what int4 keeps of them |
| `studies/twins/collect_own.py` | Builds the own-writing test set from local files (the texts themselves are not released) |
| `studies/twins/figures.py` | Figures 1 and 2 from the JSON results |
| `runs/twins/*.json` | Every result the report quotes: `results.json` and `models_*.json` (training and outlier statistics), `quant_p*.json` (P), `reanalyse*.json` and `neg_scales*.json` (alignment and erase tests), `tag_dirs.json` (tag analysis; per-document tag labels, no text) |
| `docs/` | The report and its two figures |

## Reproduce

There is no lockfile. Python 3 with `torch` (CUDA), `numpy` and `pyarrow`; `pypdf` for `collect_own.py`, `matplotlib` for the figures. Run from the repo root with `PYTHONPATH=.`.

```bash
python studies/twins/run.py --seeds 0 1 2 3          # trains the main 16 models (~6 GB GPU)
python studies/twins/quant_p.py                      # P for every checkpoint
python studies/twins/quant_p.py --text books BOOK.txt ...
python studies/twins/figures.py                      # needs only runs/twins/*.json
```

The control arms are `run.py` flags: `--adamw-wd`, `--muon-wd`, `--width 512`, `--l1`, and `--arms orthoadam/channel`. Each script's docstring gives its exact command. The docstrings also mention `mlrun` (a memory-capping wrapper on the author's machine, safe to drop), a `.venv/bin/python`, and notes such as `ROUND3` and `CONCEPTS` from the author's private working repo; none of those are needed to run the code. Training reads WildChat from the local Hugging Face cache, so download it first.

## Data

- Training: WildChat-1M (`allenai/WildChat-1M` on Hugging Face), read from the local Hugging Face cache, first 40M bytes of English turns.
- Test: Project Gutenberg eBooks 1342, 2701, 1661, 84, 98 and 345, with the license header and footer stripped.
- Test: the author's own writing, 79 documents. Not released; the report's Data section is its data card.
