"""Exploratory: are the tags of the author's own writing (form, tone, genre, period) linear
directions in the twins, and does int4 activation quantization damage them more in AdamW?

Not pre-registered; P (quant_p.py) is the primary outcome. Data: data/eval/own (collect_own.py),
tags from two Sonnet taggers (tags_a/b.jsonl, a fixed vocabulary; one tag per text per field
may be several). Prompt documents are tagged by rule, not by the taggers: form chat_prompt,
period college. Documents marked author other/group or privacy exclude are left out.

Per model and block: each document is the mean, over 16 fixed windows of 256 bytes and over
positions 8+, of the block output; once at fp32 and once with every qkv/fc1 input fake-quantized
to int4 exactly as in quant_p (no rotation).

Directions, all tags at once: on the training documents, regress the centered document vectors
on the centered tag matrix, X ~ Y B (ridge 1.0). Row t of B is tag t's direction with the other
tags held fixed, so co-occurring tags (poetry and high_school) are separated. A held-out
document is read back into tag scores by generalized least squares,
    y_hat = (B S^-1 B^T)^-1 B S^-1 (x - mu),
with S the training residual covariance shrunk halfway to isotropy. The S^-1 is the whitening:
without it the outlier channels would dominate every dot product (CONCEPTS, cosine assumes
isotropy). Score: AUC of y_hat per tag over held-out documents, 5 folds by document.

Floors: the same pipeline with the tag matrix's rows shuffled across documents (200 shuffles),
so the null shares the activations, the tag frequencies and the tag co-occurrence. Ceiling:
not measured (no second tagger on the same texts), so a low AUC may be tag noise.
int4: B, S and mu from fp32 training documents, applied to the held-out documents' int4 vectors.
Outlier share: fraction of ||B_t||^2 on the model's top-4 channels by mean square (floor 4/D).

method-skip: fisher  the question is linear decodability of tags, read by GLS whitening, not the head's geometry
method-skip: two-scores  AUC is one threshold-free score; its floor is the shuffled-tag null

Run: PYTHONPATH=. mlrun --high 4G --max 5G --gpu .venv/bin/python studies/twins/tag_dirs.py
Writes runs/twins/tag_dirs.json and runs/twins/tag_dirs_acts.npz (document vectors).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import run  # noqa: E402
from quant_p import CK, load, perm_test, set_mode, wrap  # noqa: E402
from run import OUT  # noqa: E402

OWN = Path("data/eval/own")
N_WIN, CTX, SKIP = 16, 256, 8
# Second copies the tagger found (two drafts of one paper; one poem also inside the collection):
# kept, they would sit in different folds and leak the held-out text into training.
NEAR_DUPLICATES = {"prose-4e4e459b", "prose-8e4bc385"}
MIN_POS, FOLDS, N_NULL, RIDGE, SHRINK = 6, 5, 200, 1.0, 0.5


def documents():
    """(ids, tag names, Y) for the included documents."""
    man = {m["id"]: m for m in map(json.loads, (OWN / "manifest.jsonl").open())}
    rows = {}
    for f in OWN.glob("tags_*.jsonl"):
        for line in f.open():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    for id_, m in man.items():
        if m["source"] == "prompts":
            tags = ["programming"] + (["school"] if "course-projects" in m["path"] else [])
            rows[id_] = dict(id=id_, author="own", form="chat_prompt", tags=tags,
                             period="college", privacy="analyze_only")
    keep = [r for r in rows.values() if r["author"] == "own" and r["privacy"] != "exclude"
            and r["id"] not in NEAR_DUPLICATES]
    keep.sort(key=lambda r: r["id"])
    labels = [{f"form:{r['form']}", f"period:{r['period']}", *r["tags"]} for r in keep]
    names = sorted(set().union(*labels))
    Y = np.array([[t in L for t in names] for L in labels], dtype=float)
    ok = (Y.sum(0) >= MIN_POS) & ((1 - Y).sum(0) >= MIN_POS)
    return [r["id"] for r in keep], [n for n, o in zip(names, ok) if o], Y[:, ok]


def windows(ids):
    rng = np.random.default_rng(0)
    out = []
    for id_ in ids:
        b = np.frombuffer((OWN / "docs" / f"{id_}.txt").read_bytes(), dtype=np.uint8)
        starts = rng.integers(0, len(b) - CTX, N_WIN) if len(b) > CTX else np.zeros(N_WIN, int)
        w = [np.pad(b[s:s + CTX], (0, max(0, CTX - len(b[s:s + CTX]))), constant_values=32) for s in starts]
        out.append(np.stack(w))
    return torch.tensor(np.stack(out), dtype=torch.long)        # docs x N_WIN x CTX


@torch.no_grad()
def doc_vectors(ck, gain, W):
    model = load(ck, gain)
    qs = wrap(model)
    res = {}
    for name, quant in (("fp", False), ("q", True)):
        set_mode(qs, None, quant)
        vs = []
        for d in range(W.shape[0]):
            _, hs = model(W[d].cuda(), keep=True)
            vs.append(torch.stack([h[:, SKIP:].mean((0, 1)) for h in hs]).cpu())   # blocks x D
        res[name] = torch.stack(vs).numpy()                                         # docs x blocks x D
    return res


def auc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def cv_scores(X, Xq, Y, folds):
    """Held-out tag scores (fp and int4) by GLS unmixing of the jointly fitted directions."""
    Yh, Yhq = np.zeros_like(Y), np.zeros_like(Y)
    Bs = []
    for f in range(FOLDS):
        tr, te = folds != f, folds == f
        mu, my = X[tr].mean(0), Y[tr].mean(0)
        Xc, Yc = X[tr] - mu, Y[tr] - my
        B = np.linalg.solve(Yc.T @ Yc + RIDGE * np.eye(Y.shape[1]), Yc.T @ Xc)     # tags x D
        R = Xc - Yc @ B
        S = np.cov(R.T)
        S = (1 - SHRINK) * S + SHRINK * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
        Si_Bt = np.linalg.solve(S, B.T)                                              # D x tags
        # pinv: in a shuffle a training fold can hold no positive of a tag, leaving its row ~0
        M = Si_Bt @ np.linalg.pinv(B @ Si_Bt)                                        # D x tags
        Yh[te] = (X[te] - mu) @ M + my
        Yhq[te] = (Xq[te] - mu) @ M + my
        Bs.append(B)
    return Yh, Yhq, np.mean(Bs, 0)


def analyse(X, Xq, Y, folds, rng):
    Yh, Yhq, B = cv_scores(X, Xq, Y, folds)
    T = Y.shape[1]
    a = np.array([auc(Yh[:, t], Y[:, t]) for t in range(T)])
    aq = np.array([auc(Yhq[:, t], Y[:, t]) for t in range(T)])
    null = []
    for _ in range(N_NULL):
        Yp = Y[rng.permutation(len(Y))]
        Yhp = cv_scores(X, Xq, Yp, folds)[0]
        null.append([auc(Yhp[:, t], Yp[:, t]) for t in range(T)])
    null = np.array(null)
    top4 = np.argsort((X ** 2).mean(0))[-4:]
    share = (B[:, top4] ** 2).sum(1) / (B ** 2).sum(1)
    return dict(auc=a.tolist(), auc_q=aq.tolist(), mean_auc=float(a.mean()), mean_auc_q=float(aq.mean()),
                null_mean_auc_95=float(np.quantile(null.mean(1), 0.95)),
                p_mean_auc=float(((null.mean(1) >= a.mean()).sum() + 1) / (N_NULL + 1)),
                null_auc_95=np.quantile(null, 0.95, axis=0).tolist(),
                outlier_share=share.tolist(), outlier_floor=4 / X.shape[1]), Yh


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA missing")
    ids, names, Y = documents()
    print(f"{len(ids)} documents, {len(names)} tags: " +
          ", ".join(f"{n} {int(c)}" for n, c in zip(names, Y.sum(0))), flush=True)
    W = windows(ids)
    folds = np.random.default_rng(1).permutation(np.arange(len(ids)) % FOLDS)
    acts, rows = {}, []
    for ck in sorted(OUT.glob("*.pt")):
        m = CK.fullmatch(ck.stem)
        if not m:
            continue
        v = doc_vectors(ck, m[2], W)
        acts[ck.stem + "_fp"], acts[ck.stem + "_q"] = v["fp"], v["q"]
        r = dict(model=ck.stem, opt=m[1], gain=m[2], tag=m[3] or "", seed=int(m[4]), blocks=[])
        for blk in range(v["fp"].shape[1]):
            res, Yh = analyse(v["fp"][:, blk], v["q"][:, blk], Y, folds, np.random.default_rng(2))
            r["blocks"].append(res)
            if blk == 2 and ck.stem == "adamw_channel_s0":
                r["heldout_scores_block3"] = Yh.tolist()
        rows.append(r)
        b3 = r["blocks"][2]
        print(f"{ck.stem:28s} block3 meanAUC {b3['mean_auc']:.3f} (null95 {b3['null_mean_auc_95']:.3f}) "
              f"int4 {b3['mean_auc_q']:.3f}  last {r['blocks'][-1]['mean_auc']:.3f} "
              f"outlier share {np.mean(b3['outlier_share']):.3f} (floor {b3['outlier_floor']:.3f})", flush=True)
    for r in rows:
        b3 = r["blocks"][2]
        r["b3_mean_auc"], r["b3_drop_q"] = b3["mean_auc"], b3["mean_auc"] - b3["mean_auc_q"]
    main16 = [r for r in rows if r["opt"] in ("adamw", "muon") and not r["tag"]]
    tests = {} if len(main16) < 16 else dict(auc_by_opt=perm_test(main16, "b3_mean_auc", "opt", "gain"),
                                             drop_by_opt=perm_test(main16, "b3_drop_q", "opt", "gain"))
    for n, t in tests.items():
        print(f"{n}: {t['a']} - {t['b']} = {t['diff']:+.4f}, p = {t['p_two_sided']:.4f}", flush=True)
    np.savez_compressed(OUT / "tag_dirs_acts.npz", **acts)
    (OUT / "tag_dirs.json").write_text(json.dumps(dict(ids=ids, tags=names, Y=Y.tolist(), rows=rows,
                                                       tests=tests), indent=1))


if __name__ == "__main__":
    main()
