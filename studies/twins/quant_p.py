"""P, the 441 plan's primary outcome, on the twins: does Adam's outlier structure make int4 costly?

P = log(KL_unrot / KL_rot) per model, as pre-registered in docs/441-PLAN-2026-12-13.md (§P):
symmetric int4 (levels ±7), scale absmax/7 per token per block of 32 contiguous channels,
applied to the post-norm inputs of qkv and fc1 in all 6 blocks, weights fp32. The rotated copy
computes (uQ)(WQ)^T, exact up to float error, with Q random orthogonal; P averages KL_rot
over 3 fixed draws. KL(p_fp32 || p_quant) per token over all positions of the 16 x 64
validation windows (rng 123); positions 8+ as a secondary. Sanity row: the rotation alone,
unquantized, as max |logit diff| and as mean KL.

Test (pre-registered): optimizer labels permuted within gain strata over the 16 main models,
4,900 relabelings; predicted P(AdamW) > P(Muon) ~ 0. Also val loss by optimizer and by gain.
The D and F arms (wd variants, OrthoAdam) are read against the seed spread, no test.

Also, exploratory: massive activations. The shape readout skips positions 0-7, so the
first-token spike was never measured on the twins. Per block output: max |h| at position 0,
and the median over positions 8+ of each token's max |h|; their ratio.

method-skip: fisher  P is a KL between output distributions, not a direction
method-skip: two-scores  P is one pre-registered score; its floor is the rotation-only KL

Run: PYTHONPATH=. mlrun --high 4G --max 5G --gpu .venv/bin/python studies/twins/quant_p.py [STEM ...]
Writes runs/twins/quant_p.json (every checkpoint), or quant_p_<stems>.json for named ones.
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import run  # noqa: E402
from run import GPT, OUT, batch, load_bytes  # noqa: E402

# Checkpoint names: opt_gain, then any tags (_wd0.005, _l10.01, _w512), then _sN.
CK = re.compile(r"(adamw|muon|orthoadam)_(channel|scalar)((?:_[a-z]+\d[\d.]*)*)_s(\d+)")


def load(ck, gain):
    """The model in ck, at the width its checkpoint was trained at (the scale bridge is 512)."""
    sd = torch.load(ck)
    run.D = sd["emb.weight"].shape[1]
    model = GPT(gain).cuda().eval()
    model.load_state_dict(sd)
    return model

N_BATCHES, BLOCK, N_ROT = 16, 32, 3


class QLinear(nn.Module):
    """Wraps a Linear: optionally rotate the input (and the weight, so the product is
    unchanged), optionally fake-quantize the input to int4 per token per block of 32."""

    def __init__(self, lin):
        super().__init__()
        self.lin, self.Q, self.quant = lin, None, False

    def forward(self, u):
        W = self.lin.weight
        if self.Q is not None:
            u, W = u @ self.Q, W @ self.Q
        if self.quant:
            s = u.unflatten(-1, (-1, BLOCK))
            scale = s.abs().amax(-1, keepdim=True) / 7
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            u = (torch.round(s / scale).clamp(-7, 7) * scale).flatten(-2)
        return F.linear(u, W)


def wrap(model):
    qs = []
    for b in model.blocks:
        b.qkv, b.fc1 = QLinear(b.qkv), QLinear(b.fc1)
        qs += [b.qkv, b.fc1]
    return qs


def set_mode(qs, Q, quant):
    for q in qs:
        q.Q, q.quant = Q, quant


@torch.no_grad()
def measure(ck, gain, val):
    model = load(ck, gain)
    qs = wrap(model)
    D = run.D
    rots = [torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(r)))[0].cuda()
            for r in range(N_ROT)]
    gen = np.random.default_rng(123)
    kl = {k: [] for k in ["plain", "rot_fp"] + [f"rot{r}" for r in range(N_ROT)]}
    max_dlogit, losses, pos0, rest = 0.0, [], [], []
    for _ in range(N_BATCHES):
        x, y = batch(val, gen)
        set_mode(qs, None, False)
        logits, hs = model(x, keep=True)
        losses.append(F.cross_entropy(logits.view(-1, 256), y.reshape(-1)).item())
        lp = F.log_softmax(logits, -1)
        hm = torch.stack([h.abs().amax(-1) for h in hs])        # layers x B x T
        pos0.append(hm[:, :, 0].cpu())
        rest.append(hm[:, :, 8:].flatten(1).cpu())

        def kl_of():
            lq = F.log_softmax(model(x)[0], -1)
            return (lp.exp() * (lp - lq)).sum(-1).cpu()          # B x T

        set_mode(qs, None, True)
        kl["plain"].append(kl_of())
        set_mode(qs, rots[0], False)
        max_dlogit = max(max_dlogit, float((model(x)[0] - logits).abs().max()))
        kl["rot_fp"].append(kl_of())
        for r, Q in enumerate(rots):
            set_mode(qs, Q, True)
            kl[f"rot{r}"].append(kl_of())
    k = {n: torch.cat(v) for n, v in kl.items()}
    rot = torch.stack([k[f"rot{r}"] for r in range(N_ROT)]).mean(0)

    def p_of(sl):
        return float(np.log(k["plain"][:, sl].mean() / rot[:, sl].mean()))

    p0, pr = torch.cat(pos0, 1), torch.cat(rest, 1)              # layers x tokens
    return dict(val=float(np.mean(losses)), P=p_of(slice(None)), P_pos8=p_of(slice(8, None)),
                kl_plain=float(k["plain"].mean()), kl_rot=float(rot.mean()),
                kl_rot_fp=float(k["rot_fp"].mean()), max_dlogit_rot_fp=max_dlogit,
                pos0_max=[float(v) for v in p0.median(1).values],
                rest_max=[float(v) for v in pr.median(1).values],
                spike_ratio=[float(a / b) for a, b in zip(p0.median(1).values, pr.median(1).values)])


def perm_test(rows, value, label, stratum):
    """Mean difference value(label=a) - value(label=b), against every relabeling within strata."""
    groups = {}
    for r in rows:
        groups.setdefault(r[stratum], []).append(r)
    labs = sorted({r[label] for r in rows})

    def stat(assign):
        a = [v for g in assign for v, l in g if l == labs[0]]
        b = [v for g in assign for v, l in g if l == labs[1]]
        return np.mean(a) - np.mean(b)

    vals = [[(r[value], r[label]) for r in g] for g in groups.values()]
    obs = stat(vals)
    per_stratum = []
    for g in vals:
        n_a = sum(l == labs[0] for _, l in g)
        opts = []
        for idx in itertools.combinations(range(len(g)), n_a):
            opts.append([(v, labs[0] if i in idx else labs[1]) for i, (v, _) in enumerate(g)])
        per_stratum.append(opts)
    null = [stat(list(c)) for c in itertools.product(*per_stratum)]
    p = float(np.mean([abs(n) >= abs(obs) - 1e-12 for n in null]))
    return dict(diff=float(obs), p_two_sided=p, n_relabelings=len(null), a=labs[0], b=labs[1])


def gutenberg_body(b: bytes) -> bytes:
    """The text between Project Gutenberg's START and END markers; other files unchanged."""
    s, e = b.find(b"*** START OF"), b.find(b"*** END OF")
    if s < 0 or e < 0:
        return b
    return b[b.index(b"\n", s) + 1:e]


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA missing")
    args, text = sys.argv[1:], None
    if args[:1] == ["--text"]:   # --text NAME FILE...: evaluate on our own text instead of WildChat
        text, files, args = args[1], [a for a in args[2:] if not a.endswith(".pt")], []
        val = np.frombuffer(b"\n\n".join(gutenberg_body(Path(f).read_bytes()) for f in files), dtype=np.uint8)
        print(f"eval text '{text}': {len(files)} files, {len(val):,} bytes", flush=True)
    else:
        data = load_bytes()
        val = data[int(len(data) * 0.97):]
    rows = []
    only = args                  # optional checkpoint stems; default every checkpoint
    for ck in sorted(OUT.glob("*.pt")):
        m = CK.fullmatch(ck.stem)
        if not m or (only and ck.stem not in only):
            continue
        opt, gain, tag, seed = m[1], m[2], m[3] or "", int(m[4])
        r = dict(model=ck.stem, opt=opt, gain=gain, tag=tag, seed=seed, **measure(ck, gain, val))
        rows.append(r)
        print(f"{ck.stem:28s} val {r['val']:.3f} P {r['P']:+.3f} (8+ {r['P_pos8']:+.3f}) "
              f"KL plain {r['kl_plain']:.4f} rot {r['kl_rot']:.4f} rot_fp {r['kl_rot_fp']:.2e} "
              f"dlogit {r['max_dlogit_rot_fp']:.1e} spike " + " ".join(f"{s:.1f}" for s in r["spike_ratio"]),
              flush=True)
    main16 = [r for r in rows if r["opt"] in ("adamw", "muon") and not r["tag"]]
    tests = {} if len(main16) < 16 else dict(P_by_opt=perm_test(main16, "P", "opt", "gain"),
                 val_by_opt=perm_test(main16, "val", "opt", "gain"),
                 val_by_gain=perm_test(main16, "val", "gain", "opt"))
    for n, t in tests.items():
        print(f"{n}: {t['a']} - {t['b']} = {t['diff']:+.4f}, p = {t['p_two_sided']:.4f} "
              f"({t['n_relabelings']} relabelings)", flush=True)
    name = "quant_p.json" if not only else "quant_p_" + "_".join(only)[:80] + ".json"
    if text:
        name = f"quant_p_text_{text}.json"
    (OUT / name).write_text(json.dumps(dict(rows=rows, tests=tests), indent=1))


if __name__ == "__main__":
    main()
