# Which training choice makes small language models hard to quantize?

CS 441 final project (Max Wanger). Twenty-four small byte-level GPTs are trained so that they differ in one choice at a time: the optimizer (AdamW, Muon, OrthoAdam), the norm gain (per-channel or scalar), and the weight decay. Each is then quantized to int4. The main finding: Adam's update rule creates outlier channels, and those outliers are what make rotation before quantization (QuaRot-style) pay off. Muon and OrthoAdam models have neither the outliers nor the payoff.

The report is [docs/REPORT.md](docs/REPORT.md); Figures 1 and 2 are in `docs/`.

## Layout

| Path | What it holds |
|---|---|
| `studies/twins/run.py` | The model, the three optimizers, training, and the outlier statistics and probes for each checkpoint |
| `studies/twins/quant_p.py` | int4 quantization with and without rotation, the rotation benefit P, and the stratified permutation test. `--text NAME FILE...` evaluates on any text |
| `studies/twins/reanalyse.py`, `neg_scales.py` | Cross-seed alignment and the "erase" test, from saved activations |
| `studies/twins/tag_dirs.py` | Exploratory: tag directions in the author's writing, and what int4 keeps of them |
| `studies/twins/collect_own.py` | Builds the own-writing test set from local files (the texts themselves are not released) |
| `studies/twins/figures.py` | Figures 1 and 2 from the JSON results |
| `runs/twins/*.json` | Every result the report quotes. Checkpoints and activations (about 7 GB) are not included |

## Reproduce

Python 3.12 with `torch` (CUDA), `numpy` and `pyarrow`; `pypdf` for `collect_own.py`, `matplotlib` for the figures. Run from the repo root with `PYTHONPATH=.`.

```bash
python studies/twins/run.py --seeds 0 1 2 3          # trains the main 16 models (~6 GB GPU)
python studies/twins/quant_p.py                      # P for every checkpoint
python studies/twins/quant_p.py --text books BOOK.txt ...
python studies/twins/figures.py                      # needs only runs/twins/*.json
```

The control arms are `run.py` flags: `--adamw-wd`, `--muon-wd`, `--width 512`, `--l1`, and `--arms orthoadam/channel`. Each script's docstring gives its exact command; on the author's machine those run under a memory-capping wrapper (`mlrun`) that can be dropped.

## Data

- Training: WildChat-1M (`allenai/WildChat-1M` on Hugging Face), read from the local Hugging Face cache, first 40M bytes of English turns.
- Test: Project Gutenberg eBooks 1342, 2701, 1661, 84, 98 and 345, with the license header and footer stripped.
- Test: the author's own writing, 79 documents. Not released; the report's Data section is its data card.
