"""H5: do the optimiser and the norm gain make the privileged basis?

Round 2's reading: Adam's per-coordinate step breaks the residual stream's rotational gauge,
and that is where massive channels and the need to whiten before comparing models come from.
Test it from scratch: tiny byte-level GPTs, a 2x2 design
    optimiser  AdamW everywhere | Muon on the block matrices (AdamW on embeddings and gains)
    norm gain  per-channel RMSNorm gain | one scalar gain per norm
with 2 seeds each. Muon's update is an orthogonalised matrix, the same in every basis, so it
has no preferred coordinate; a scalar gain removes the other per-channel parameter.

Prediction if the reading is right: AdamW + per-channel shows heavy-tailed channels (high
kurtosis, a large top-4 share of the squared norm), Muon + scalar the least; and a probe
moved between seeds by a plain Procrustes key loses less against a whitened key the more
isotropic the stream is.

Read on held-out text, at each block output: excess kurtosis over channels, top-4 share of the
squared norm, top PC share; validation loss; cross-seed keys (raw scaled Procrustes vs
whitened) scored by moving two linear probes from seed 0 to seed 1: the byte 4 positions back
(needs attention) and bracket depth > 0 (needs counting).

method-skip: fisher  the readouts are channel statistics (kurtosis, top-4 share), not directions
method-skip: two-scores  probe transfer already reports R² beside the floor; cosine is not a score here

OrthoAdam arm (basis-dependence control for D1/D2): --arms orthoadam/channel --seeds 0

Usage: PYTHONPATH=. .venv/bin/python studies/twins/run.py [--steps N]
Writes runs/twins/results.json; checkpoints in runs/twins/*.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[2] / "runs/twins"
WILDCHAT = next((Path.home() / ".cache/huggingface/hub/datasets--allenai--WildChat-1M").rglob("*.parquet"))
N_BYTES = 40_000_000
D, LAYERS, HEADS, CTX, BATCH = 256, 6, 8, 256, 64
CONFIGS = [(o, g) for o in ("adamw", "muon") for g in ("channel", "scalar")]
SEEDS = [0, 1]
# Weight decay per optimizer. torch decays by lr*wd per step, so at the defaults Muon's
# matrices (lr 0.02) decay 20x faster than AdamW's (lr 1e-3): an EMA timescale of ~0.2
# epoch against ~4. --muon-wd 0.005 matches AdamW's (the decay-matched arm D1, 441 plan).
WD = {"adamw": 0.1, "muon": 0.1}
# Arm E (ROUND3 §4, §9): an L1 energy cost on the MLP activations (post-GELU), added to the
# loss with this coefficient. 0 in every other arm. Untuned: chosen so the term is a few
# percent of the loss early on, not searched.
L1 = {"coef": 0.0}


def load_bytes() -> np.ndarray:
    """English WildChat turns as one byte stream (local cache only)."""
    pf, out, n = pq.ParquetFile(WILDCHAT), [], 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["conversation", "language"]).to_pylist()
        for r in t:
            if r["language"] != "English":
                continue
            s = "\n".join(c["content"] for c in r["conversation"]).encode("utf-8", "ignore") + b"\n\n"
            out.append(s)
            n += len(s)
        if n >= N_BYTES:
            break
    return np.frombuffer(b"".join(out)[:N_BYTES], dtype=np.uint8)


class RMSNorm(nn.Module):
    def __init__(self, d, gain):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d if gain == "channel" else 1))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class Block(nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D, gain), RMSNorm(D, gain)
        self.qkv, self.proj = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.fc1, self.fc2 = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        h = F.gelu(self.fc1(self.n2(x)))
        self.l1 = h.abs().mean() if L1["coef"] else None   # read by train() in arm E
        return x + self.fc2(h)


class GPT(nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.emb, self.pos = nn.Embedding(256, D), nn.Embedding(CTX, D)
        self.blocks = nn.ModuleList(Block(gain) for _ in range(LAYERS))
        self.nf, self.head = RMSNorm(D, gain), nn.Linear(D, 256, bias=False)

    def forward(self, idx, keep=False):
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        hs = []
        for b in self.blocks:
            x = b(x)
            if keep:
                hs.append(x)
        return self.head(self.nf(x)), hs


class OrthoAdamW(torch.optim.Optimizer):
    """AdamW run in a fixed random rotated basis per matrix (OrthoAdam, Chen et al. ICLR 2025).

    For W (out x in), fixed orthogonal L (out x out) and R (in x in): the gradient is rotated
    to G' = L^T G R, Adam's moments and per-coordinate normalizer act on G', and the step is
    rotated back, L U R^T. Same per-coordinate rule as AdamW, but the coordinates are random
    directions, not the residual stream's channels. So it separates the two readings of D1/D2:
    if outliers vanish, Adam's basis dependence makes them; if they stay, Muon's other
    differences (spectral normalization, momentum form, lr scale) are what remove them.
    Decay is decoupled, p <- p (1 - lr wd), as in torch's AdamW, and the matrices keep AdamW's
    lr and wd so that only the basis differs.
    """

    def __init__(self, params, lr, betas, weight_decay, eps=1e-8, seed=0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps))
        self.gen = torch.Generator().manual_seed(1000 + seed)

    def _rot(self, n, device):
        return torch.linalg.qr(torch.randn(n, n, generator=self.gen))[0].to(device)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st.update(t=0, m=torch.zeros_like(p), v=torch.zeros_like(p),
                              L=self._rot(p.shape[0], p.device), R=self._rot(p.shape[1], p.device))
                st["t"] += 1
                gr = st["L"].T @ p.grad @ st["R"]
                st["m"].lerp_(gr, 1 - b1)
                st["v"].mul_(b2).addcmul_(gr, gr, value=1 - b2)
                u = (st["m"] / (1 - b1 ** st["t"])) / ((st["v"] / (1 - b2 ** st["t"])).sqrt() + g["eps"])
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.sub_(g["lr"] * (st["L"] @ u @ st["R"].T))


def optimisers(model, kind, steps, seed=0):
    mats = [p for n, p in model.named_parameters() if n.startswith("blocks") and p.ndim == 2]
    rest = [p for n, p in model.named_parameters() if not (n.startswith("blocks") and p.ndim == 2)]
    if kind == "adamw":
        opts = [torch.optim.AdamW(mats, lr=1e-3, betas=(0.9, 0.95), weight_decay=WD["adamw"]),
                torch.optim.AdamW(rest, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)]
    elif kind == "orthoadam":
        opts = [OrthoAdamW(mats, lr=1e-3, betas=(0.9, 0.95), weight_decay=WD["adamw"], seed=seed),
                torch.optim.AdamW(rest, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)]
    elif kind == "muon":
        opts = [torch.optim.Muon(mats, lr=0.02, weight_decay=WD["muon"], adjust_lr_fn="original"),
                torch.optim.AdamW(rest, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)]
    warm = steps // 50
    scheds = [torch.optim.lr_scheduler.LambdaLR(
        o, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        for o in opts]
    return opts, scheds


def batch(data, gen):
    ix = gen.integers(0, len(data) - CTX - 1, BATCH)
    x = np.stack([data[i:i + CTX + 1] for i in ix]).astype(np.int64)
    t = torch.from_numpy(x).cuda()
    return t[:, :-1], t[:, 1:]


def train(data, opt_kind, gain, seed, steps):
    torch.manual_seed(seed)
    model = GPT(gain).cuda()
    opts, scheds = optimisers(model, opt_kind, steps, seed)
    gen = np.random.default_rng(seed)
    t0 = time.time()
    for s in range(steps):
        x, y = batch(data, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x)[0].view(-1, 256), y.reshape(-1))
            obj = loss + L1["coef"] * sum(b.l1 for b in model.blocks) if L1["coef"] else loss
        for o in opts:
            o.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o, sc in zip(opts, scheds):
            o.step()
            sc.step()
        if s % 1000 == 0 or s == steps - 1:
            print(f"  {opt_kind}/{gain}/s{seed} step {s} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    return model


@torch.no_grad()
def readout(model, val):
    """States at every block output for fixed held-out windows, plus validation loss."""
    gen = np.random.default_rng(123)
    nb, rows = 16, BATCH * (CTX - 8)
    # fp16 on the host, preallocated so no concatenate copy: eight models' states in fp32
    # took WSL down by OOM (2026-12-11). One model's six layers are ~780 MB.
    H = [np.empty((nb * rows, D), np.float16) for _ in range(LAYERS)]
    xs, losses = [], []
    for b in range(nb):
        x, y = batch(val, gen)
        logits, hs = model(x, keep=True)
        losses.append(F.cross_entropy(logits.view(-1, 256), y.reshape(-1)).item())
        xs.append(x.cpu().numpy())
        for i, h in enumerate(hs):
            H[i][b * rows:(b + 1) * rows] = h[:, 8:].half().cpu().numpy().reshape(-1, D)   # skip the first positions
    return float(np.mean(losses)), np.concatenate(xs), H


def shape_stats(h):
    # A ~64k-row sample: each full-size float32 temporary is ~260 MB, and the
    # several made here pushed the run past mlrun's 5G cap (2026-12-11).
    h = h[:: max(1, len(h) // 65536)].astype(np.float32)
    z = (h - h.mean(1, keepdims=True)) / (h.std(1, keepdims=True) + 1e-8)
    kurt = float(np.mean((z ** 4).mean(1) - 3))
    sq = np.sort(h ** 2, 1)[:, ::-1]
    top4 = float(np.mean(sq[:, :4].sum(1) / sq.sum(1)))
    w = np.linalg.eigvalsh(np.cov((h - h.mean(0)).T))
    return dict(kurtosis=kurt, top4_share=top4, top_pc_share=float(w[-1] / w.sum()),
                max_over_median=float(np.median(np.abs(h).max(1) / (np.median(np.abs(h), 1) + 1e-8))))


def labels(xs):
    """Per kept position: the byte 4 back, and whether bracket depth is above zero."""
    back = xs[:, 4:-4].reshape(-1)               # position t (from 8) -> byte t-4
    depth = np.cumsum((xs == ord("(")).astype(int) + (xs == ord("[")) + (xs == ord("{"))
                      - (xs == ord(")")) - (xs == ord("]")) - (xs == ord("}")), 1)
    inside = (depth[:, 8:] > 0).reshape(-1)
    return back, inside


def fit_probe(X, y, n_cls):
    """Ridge one-vs-rest probe on centred states; returns (W, mu)."""
    mu = X.mean(0)
    Y = np.eye(n_cls, dtype=np.float32)[y]   # float64 one-hots were 364 MB at 256 classes
    Xc = X - mu
    W = np.linalg.solve(Xc.T @ Xc + 1e-2 * len(X) * np.eye(X.shape[1]) * Xc.var(), Xc.T @ Y)
    return W, mu


def acc(W, mu, X, y):
    return float(((X - mu) @ W).argmax(1).__eq__(y).mean())


def keys(Xa, Xb):
    """Maps from model b's states to model a's: scaled Procrustes and whitened Procrustes."""
    ma, mb = Xa.mean(0), Xb.mean(0)
    A, B = Xa - ma, Xb - mb
    U, S, Vt = np.linalg.svd(A.T @ B)
    raw = (S.sum() / (B ** 2).sum()) * U @ Vt

    def wh(X):
        w, V = np.linalg.eigh(np.cov(X.T))
        w = np.maximum(w, 1e-8)
        return V / np.sqrt(w), V * np.sqrt(w)
    Wa_in, Wa_out = wh(A)
    Wb_in, _ = wh(B)
    U2, _, Vt2 = np.linalg.svd((A @ Wa_in).T @ (B @ Wb_in))
    white = Wb_in @ (U2 @ Vt2).T @ Wa_out.T          # row map: x_b -> x_a
    return dict(raw=(raw.T, mb, ma), white=(white, mb, ma))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="seeds to train; anything but the default only trains and saves states, "
                         "and studies/twins/reanalyse.py --pairs scores them")
    ap.add_argument("--arms", nargs="+", help="opt/gain pairs to train, e.g. muon/channel")
    ap.add_argument("--muon-wd", type=float, default=0.1)
    ap.add_argument("--adamw-wd", type=float, default=0.1, help="on block matrices only")
    ap.add_argument("--l1", type=float, default=0.0, help="arm E: L1 cost on MLP activations")
    ap.add_argument("--width", type=int, default=D, help="residual width (scale bridge: 512)")
    args = ap.parse_args()
    WD.update(muon=args.muon_wd, adamw=args.adamw_wd)
    L1["coef"] = args.l1
    globals()["D"] = args.width      # read at call time by every module that builds the model
    configs = [tuple(a.split("/")) for a in args.arms] if args.arms else CONFIGS
    # Non-default settings get their own file names, so the original 16 models are never overwritten.
    tag = "".join(f"_wd{WD[o]:g}" for o in ("adamw", "muon") if WD[o] != 0.1)
    tag += (f"_l1{args.l1:g}" if args.l1 else "") + (f"_w{args.width}" if args.width != 256 else "")
    extra = args.seeds != SEEDS or bool(args.arms) or bool(tag)
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_bytes()
    cut = int(len(data) * 0.97)
    tr, val = data[:cut], data[cut:]
    print(f"{len(data) / 1e6:.0f} MB of bytes", flush=True)
    res, states = [], {}
    # seeds outer, so one more seed of every arm is done before the next seed starts
    for seed in args.seeds:
        for opt_kind, gain in configs:
            ck = OUT / f"{opt_kind}_{gain}{tag}_s{seed}.pt"
            model = GPT(gain).cuda()
            if ck.exists():
                model.load_state_dict(torch.load(ck))
            else:
                model = train(tr, opt_kind, gain, seed, args.steps)
                torch.save(model.state_dict(), ck)
            loss, xs, H = readout(model.eval(), val)
            row = dict(opt=opt_kind, gain=gain, seed=seed, val_loss=loss,
                       layers=[shape_stats(h) for h in H])
            res.append(row)
            print(f"{opt_kind}/{gain}/s{seed} val {loss:.3f} "
                  + " ".join(f"L{i + 1}:k{s['kurtosis']:.1f},t4 {s['top4_share']:.2f}"
                             for i, s in enumerate(row["layers"])), flush=True)
            # Blocks 3 and 6 go to disk and come back memory-mapped: held in RAM for all eight
            # models they were ~2 GB and pushed the run past mlrun's 5G cap (2026-12-11).
            paths = []
            for li in (2, 5):
                paths.append(OUT / f"{opt_kind}_{gain}{tag}_s{seed}_L{li + 1}.npy")
                np.save(paths[-1], H[li])
            states[opt_kind, gain, seed] = (xs, paths)
            del model, H
            torch.cuda.empty_cache()
    if extra:
        (OUT / f"models{tag}_s{'_'.join(map(str, args.seeds))}.json").write_text(json.dumps(res, indent=1))
        return
    # cross-seed probe transfer, within each config, at blocks 3 and 6
    xs = states[CONFIGS[0] + (0,)][0]                # windows are the same for every model
    back, inside = labels(xs)
    n = len(back)
    trn, te = np.arange(n) < n * 0.7, np.arange(n) >= n * 0.7
    transfer = []
    for opt_kind, gain in CONFIGS:
        for li, L in enumerate((3, 6)):
            Xa = np.load(states[opt_kind, gain, 0][1][li], mmap_mode="r").astype(np.float32)
            Xb = np.load(states[opt_kind, gain, 1][1][li], mmap_mode="r").astype(np.float32)
            ks = keys(Xa[trn], Xb[trn])
            for pname, y, nc in (("back4", back, 256), ("inside", inside.astype(int), 2)):
                Wa, mua = fit_probe(Xa[trn], y[trn], nc)
                Wb, mub = fit_probe(Xb[trn], y[trn], nc)
                row = dict(opt=opt_kind, gain=gain, block=L, probe=pname,
                           own_a=acc(Wa, mua, Xa[te], y[te]), own_b=acc(Wb, mub, Xb[te], y[te]),
                           chance=float(np.bincount(y[te]).max() / te.sum()))
                for kname, (M, mb, ma) in ks.items():
                    row[kname] = acc(Wa, mua, (Xb[te] - mb) @ M + ma, y[te])
                    P = (Xb[te] - mb) @ M + ma
                    row[kname + "_r2"] = float(1 - ((Xa[te] - P) ** 2).sum() / ((Xa[te] - Xa[te].mean(0)) ** 2).sum())
                transfer.append(row)
                print(f"transfer {opt_kind}/{gain} block {L} {pname}: " + " ".join(
                    f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)), flush=True)
    (OUT / "results.json").write_text(json.dumps(dict(models=res, transfer=transfer), indent=1))


if __name__ == "__main__":
    main()
