"""ROUND3 §5 on the twins: do layers erase residual axes, and is it Adam fighting itself?

ROUND3 fit h_{L+1} ~ R diag(D) h_L on Qwen and found D negative on most axes. Caution: that
sign is not identifiable. diag(±1) is orthogonal, so a flip of D_j can move into R's column j
with the fit unchanged, and the ALS keeps whatever signs its start (the per-axis fit) gave.
The identifiable quantity is the per-axis self-regression a_j = <x_j, y_j> / <x_j, x_j>
(centered), from block output L to L+1: a_j < 0 means the block's update more than cancels
axis j. Both are reported; a_j is the one read.

Tests, each a prediction from ROUND3 §5:
  3 (flaw):     Muon twins erase less: neg share of a_j lower for Muon than AdamW.
  2 (precision): erasure concentrates on high-magnitude axes: neg share weighted by axis
                variance above the unweighted share.
  1 (memory):   erased axes are read less by later blocks: mean read weight (column norm of
                later qkv and fc1, times the norm gain) of axes with a_j < 0 over those > 0.
Floor: the same a_j with y's rows shuffled against x (pairing broken), neg share ~0.5.
Exploratory; the optimizer contrast is a permutation within gain strata, 16 main models.

method-skip: fisher  per-axis scale fits, no direction readout
method-skip: two-scores  one quantity per axis (a sign); its floor is the shuffled pairing

Run: PYTHONPATH=. mlrun --high 4G --max 5G --gpu .venv/bin/python studies/twins/neg_scales.py
Writes runs/twins/neg_scales.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from quant_p import CK, load, perm_test  # noqa: E402
from run import LAYERS, OUT, batch, load_bytes  # noqa: E402

N_BATCHES = 4


def _top5(h):
    """Per token, the share of |h|'s L1 mass in its top 5% of neurons."""
    a = h.abs().flatten(0, -2)
    k = max(1, a.shape[-1] // 20)
    return (a.topk(k, -1).values.sum(-1) / (a.sum(-1) + 1e-8)).cpu()


@torch.no_grad()
def measure(ck, gain, val):
    model = load(ck, gain)
    gen = np.random.default_rng(123)
    hs = [[] for _ in range(LAYERS)]
    # Arm E's other prediction: sparse MLP neurons. Per block, the share of each token's
    # post-GELU L1 mass in its top 5% of neurons (0.05 if spread evenly).
    top5 = [[] for _ in range(LAYERS)]
    hooks = [b.fc1.register_forward_hook(
        lambda _m, _i, o, i=i: top5[i].append(_top5(F.gelu(o[:, 8:]))))
        for i, b in enumerate(model.blocks)]
    for _ in range(N_BATCHES):
        x, _ = batch(val, gen)
        for i, h in enumerate(model(x, keep=True)[1]):
            hs[i].append(h[:, 8:].reshape(-1, h.shape[-1]))
    for h in hooks:
        h.remove()
    neuron_top5 = [float(torch.cat(t).mean()) for t in top5]
    H = [torch.cat(h).float() for h in hs]
    perm = torch.randperm(len(H[0]), generator=torch.Generator().manual_seed(0)).cuda()
    out = []
    for L in range(LAYERS - 1):
        X, Y = H[L] - H[L].mean(0), H[L + 1] - H[L + 1].mean(0)
        a = (X * Y).sum(0) / (X ** 2).sum(0)
        a_null = (X * Y[perm]).sum(0) / (X ** 2).sum(0)
        D = a.clone()
        for _ in range(8):
            U, _, Vh = torch.linalg.svd(Y.T @ (X * D))
            R = U @ Vh
            D = ((Y @ R) * X).sum(0) / (X ** 2).sum(0)
        var = (X ** 2).mean(0)
        neg = (a < 0).float()
        # read weight of each axis by later blocks: |gain_j| * column norm of qkv and fc1
        reads = []
        for b in model.blocks[L + 1:]:
            for n, lin in ((b.n1, b.qkv), (b.n2, b.fc1)):
                reads.append(lin.weight.norm(dim=0) * n.w.abs())
        read = torch.stack(reads).mean(0)
        r_neg = read[a < 0].mean() if neg.any() else torch.tensor(float("nan"))
        r_pos = read[a > 0].mean() if (a > 0).any() else torch.tensor(float("nan"))
        out.append(dict(layer=L + 1, neg_share=float(neg.mean()),
                        neg_share_var_weighted=float((neg * var).sum() / var.sum()),
                        neg_share_null=float((a_null < 0).float().mean()),
                        als_D_neg_share=float((D < 0).float().mean()),
                        a_median=float(a.median()), neuron_top5=neuron_top5[L + 1],
                        read_neg_over_pos=float(r_neg / r_pos)))
    del model, H
    torch.cuda.empty_cache()
    return out


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA missing")
    data = load_bytes()
    val = data[int(len(data) * 0.97):]
    rows = []
    only = sys.argv[1:]
    for ck in sorted(OUT.glob("*.pt")):
        m = CK.fullmatch(ck.stem)
        if not m or (only and ck.stem not in only):
            continue
        layers = measure(ck, m[2], val)
        mean = {k: float(np.nanmean([l[k] for l in layers])) for k in layers[0] if k != "layer"}
        rows.append(dict(model=ck.stem, opt=m[1], gain=m[2], tag=m[3] or "", seed=int(m[4]),
                         layers=layers, **mean))
        r = rows[-1]
        print(f"{ck.stem:28s} neg {r['neg_share']:.3f} (var-wt {r['neg_share_var_weighted']:.3f}, "
              f"null {r['neg_share_null']:.3f}, ALS D {r['als_D_neg_share']:.3f}) a_med {r['a_median']:+.3f} "
              f"read neg/pos {r['read_neg_over_pos']:.2f} neuron top5% {r['neuron_top5']:.3f}", flush=True)
    main16 = [r for r in rows if r["opt"] in ("adamw", "muon") and not r["tag"]]
    tests = {} if len(main16) < 16 else {k: perm_test(main16, k, "opt", "gain")
                                         for k in ("neg_share", "neg_share_var_weighted", "read_neg_over_pos")}
    for n, t in tests.items():
        print(f"{n} by opt: {t['a']} - {t['b']} = {t['diff']:+.4f}, p = {t['p_two_sided']:.4f}", flush=True)
    name = "neg_scales.json" if not only else "neg_scales_" + "_".join(only)[:80] + ".json"
    (OUT / name).write_text(json.dumps(dict(rows=rows, tests=tests), indent=1))


if __name__ == "__main__":
    main()
