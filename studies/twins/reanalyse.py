"""Twins, read again from the saved states: is Muon's lower cross-seed R² a variance artefact?

ROUND3 §10.3 found the cross-seed key R² lower for Muon (block 3: 0.51 against AdamW's 0.84) and
guessed that R² rewards AdamW's few huge channels, which are easy to pair. Test it on the block 3
and 6 states that run.py saved, with no GPU:
- raw:    R² as run.py computed it;
- drop4:  each model's four highest-variance channels removed before fitting and scoring;
- std:    every channel z-scored (train-split mean and std) before fitting and scoring;
- null:   the key fitted on seed 1's rows shuffled, so pairing is broken (the floor).
If the guess is right, the Muon/AdamW gap shrinks or reverses under drop4 and std.

Also the `inside` probe again, scored by balanced accuracy: plain accuracy put it under the
majority baseline (0.918), which says nothing about whether depth is readable.

method-skip: fisher  key R² over the residual stream, scored against a broken-pairing floor; no reader is fixed
method-skip: two-scores  R² beside the null floor and the balanced probe accuracy; cosine is not a score here

Usage: PYTHONPATH=. .venv/bin/python studies/twins/reanalyse.py [--pairs | --extra]
--extra scores the OrthoAdam and decay-matched Muon arms (seeds 0-1) into reanalyse_extra.json.
Writes runs/twins/reanalyse.json (seeds 0 and 1), or with --pairs reanalyse_pairs.json
(every pair of the seeds saved, so a gap can be read against the spread across pairs).
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run import BATCH, CONFIGS, CTX, OUT, fit_probe, keys, labels, load_bytes  # noqa: E402


def windows() -> np.ndarray:
    """The 16 validation batches readout() drew (rng 123), without touching CUDA."""
    data = load_bytes()
    val = data[int(len(data) * 0.97):]
    gen = np.random.default_rng(123)
    xs = []
    for _ in range(16):
        ix = gen.integers(0, len(val) - CTX - 1, BATCH)
        xs.append(np.stack([val[i:i + CTX] for i in ix]).astype(np.int64))
    return np.concatenate(xs)


def r2(Xa, P):
    return float(1 - ((Xa - P) ** 2).sum() / ((Xa - Xa.mean(0)) ** 2).sum())


def key_r2(Xa_tr, Xb_tr, Xa_te, Xb_te):
    """Fit both keys on the train rows, score R² of b→a on the test rows."""
    ks = keys(Xa_tr, Xb_tr)
    return {k: r2(Xa_te, (Xb_te - mb) @ M + ma) for k, (M, mb, ma) in ks.items()}


def balanced(W, mu, X, y):
    pred = ((X - mu) @ W).argmax(1)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def main():
    """With --pairs, score every pair of the seeds saved (0-3, run.py --seeds 2 3), so the
    Muon/AdamW gap can be set against the spread across pairs; writes reanalyse_pairs.json."""
    pairs, configs, name = [(0, 1)], [(o, g, "") for o, g in CONFIGS], "reanalyse.json"
    if "--extra" in sys.argv:
        # The OrthoAdam and decay-matched Muon arms (seeds 0 and 1): does a more isotropic
        # stream lose less under the plain key, as H5 predicted?
        configs, name = [("orthoadam", "channel", ""), ("muon", "channel", "_wd0.005")], "reanalyse_extra.json"
    elif "--pairs" in sys.argv:
        seeds = sorted({int(m[1]) for p in OUT.glob("*_L3.npy")
                        if (m := re.search(r"_s(\d+)_L3$", p.stem))})
        pairs, name = list(itertools.combinations(seeds, 2)), "reanalyse_pairs.json"
    xs = windows()
    _, inside = labels(xs)
    y = inside.astype(int)
    n = len(y)
    cut = int(np.ceil(n * 0.7))  # same split as the masks np.arange(n) < n * 0.7
    perm = np.random.default_rng(0).permutation(cut)
    del xs, inside
    out = []
    for (sa, sb), (opt, gain, tag), L in itertools.product(pairs, configs, (3, 6)):
        # Train and test halves are held as separate fp32 arrays and each variant is freed
        # before the next: the first version kept five full copies and hit the 4G cap.
        Xa = np.load(OUT / f"{opt}_{gain}{tag}_s{sa}_L{L}.npy", mmap_mode="r")
        Xb = np.load(OUT / f"{opt}_{gain}{tag}_s{sb}_L{L}.npy", mmap_mode="r")
        assert len(Xa) == n, (len(Xa), n)
        a_tr, a_te = np.asarray(Xa[:cut], np.float32), np.asarray(Xa[cut:], np.float32)
        b_tr, b_te = np.asarray(Xb[:cut], np.float32), np.asarray(Xb[cut:], np.float32)
        row = dict(opt=opt + tag, gain=gain, block=L, seeds=[sa, sb])
        row["raw"] = key_r2(a_tr, b_tr, a_te, b_te)
        row["null"] = key_r2(a_tr, b_tr[perm], a_te, b_te)
        va, vb = a_tr.var(0), b_tr.var(0)
        row["top4_var_share"] = [float(np.sort(v)[-4:].sum() / v.sum()) for v in (va, vb)]
        ka, kb = np.argsort(va)[:-4], np.argsort(vb)[:-4]
        row["drop4"] = key_r2(a_tr[:, ka], b_tr[:, kb], a_te[:, ka], b_te[:, kb])
        W, mu = fit_probe(a_tr, y[:cut], 2)
        row["inside_balanced_own"] = balanced(W, mu, a_te, y[cut:])
        # z-score in place with train statistics; last, since it overwrites the arrays
        ma, da = a_tr.mean(0), a_tr.std(0) + 1e-6
        mb, db = b_tr.mean(0), b_tr.std(0) + 1e-6
        for M, m, s in ((a_tr, ma, da), (a_te, ma, da), (b_tr, mb, db), (b_te, mb, db)):
            M -= m
            M /= s
        row["std"] = key_r2(a_tr, b_tr, a_te, b_te)
        out.append(row)
        print(f"s{sa}-s{sb} {opt}/{gain} block {L}: top4 var {row['top4_var_share'][0]:.2f}/{row['top4_var_share'][1]:.2f} | "
              + " | ".join(f"{a} " + " ".join(f"{k}={v:.3f}" for k, v in row[a].items())
                           for a in ("raw", "drop4", "std", "null"))
              + f" | inside bal {row['inside_balanced_own']:.3f}", flush=True)
        del Xa, Xb, a_tr, a_te, b_tr, b_te
    (OUT / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
