# CS 441 Final Project: Which training choice makes small language models hard to quantize?

*Report text in the template's order. Paste each section into its box in the template PDF. Every number comes from `runs/twins/*.json`. `[TBD]` marks what is filled in at submission.*

| Group member | NetID |
|---|---|
| Max Wanger | mwanger2 |

Solo project. **Change of topic:** the proposal was ambient audio classification. That project was replaced by this one, which studies a design decision in training language models.

---

## 1. Problem Description

**Motivation.** Running a language model on a phone or laptop usually means storing its activations in 4 bits (int4). Models trained with the standard optimizer, Adam, develop a few *outlier channels* whose values are about ten times larger than the rest,[^adam] and these make int4 rounding lossy.[^outliers] This project asks which training choice creates those channels, and how much quantization error is saved by training without them.

**Use case.** The user is an engineer pretraining a small language model that will be deployed quantized on-device. The decision is made once, at the start of training: which optimizer and settings to use. The benefit is a model that tolerates int4 activations without the rotation tricks applied after training (QuaRot),[^quarot] or a measure of how much those tricks will recover if the standard optimizer is kept.

**Formalize the ML problem.** Each model reads raw text as bytes and predicts the next byte (a 256-way classification at every position). The quantity studied is a property of each trained model: how far its next-byte distribution moves when the activations entering its linear layers are rounded to int4. That shift is measured as KL divergence on held-out text. The design decisions varied are the optimizer, the normalization gain and the weight-decay timescale.

---

## 2. ML Approach

**Approach design.** All arms train the same model: a 6-block GPT with width 256, 8 heads, a byte vocabulary, context 256, pre-norm RMSNorm and a GELU MLP (about 5M parameters). Each arm trains for 15,000 steps at batch 64 × 256 bytes. The same seed gives the same initialization in every arm, so arms differ only in what they vary. Embeddings, gains and the output head use AdamW in every arm; the arms change only the optimizer of the block matrices.

- **Baseline: AdamW** (lr 1e-3, weight decay 0.1). It is the standard optimizer for transformers and the one known to produce outlier channels,[^adam] so it sets the problem's size. Hyperparameters tested: the norm gain (one per channel, or a single scalar) and, in arm D2, the decay timescale. 4 seeds per gain setting.
- **Proposed: Muon** (lr 0.02, weight decay 0.1). It replaces each matrix update by its orthogonalized direction, which does not depend on the coordinate basis.[^muon] A recent large-scale study (Outlier-Safe Pre-training) trained with it to prevent outlier channels in the activations,[^osp] which makes it the natural candidate. Same gain settings, 4 seeds each.
- **Control D1: Muon with AdamW's decay timescale** (wd 0.005). In PyTorch, Muon at default settings decays weights 20 times faster than AdamW: the timescale τ = 1/(lr·wd)[^tau] is 500 steps against 10,000. D1 matches τ, so that decay cannot explain a difference. 2 seeds.
- **Control D2: AdamW with Muon's decay timescale** (wd 2.0). The reverse test. 1 seed.
- **Control F: OrthoAdam.**[^orthoadam] AdamW run in a fixed random rotated basis per matrix, at AdamW's learning rate, decay and momentum. It keeps everything about AdamW except the basis in which Adam's per-coordinate normalizer acts. 2 seeds.
- **Width 512:** AdamW and Muon at twice the width, to check that the result does not vanish with size. 1 seed each.
- **Arm E: Muon plus an L1 penalty on MLP activations** (coefficient 0.05, untuned), testing whether an energy cost adds sparsity. 1 seed.

**Training, shared by every arm.** Next-byte cross-entropy loss. Learning rate warms up linearly over the first 2% of steps (300), then follows a cosine decay to zero at step 15,000. Gradients are clipped to norm 1.0. AdamW uses betas (0.9, 0.95) and ε = 1e-8 everywhere; Muon uses PyTorch's defaults apart from lr and weight decay, with its original learning-rate scaling (`adjust_lr_fn="original"`). Batches are random 256-byte windows from the training stream, drawn from a generator seeded per run. Training runs in bfloat16 mixed precision on one 6 GB GPU.

Learning rates are the defaults, not tuned per arm, so the study makes no claim that one optimizer reaches a lower loss.

**Approach innovation.**

- **Separating the update rule from the decay.** Comparing Muon against AdamW alone cannot tell which of their differences matters. The decay-matched arms (D1, D2) and OrthoAdam each remove one candidate cause, so the comparisons together isolate the update rule's basis dependence.
- **A metric that isolates the outliers from overall quality: the rotation benefit P.** A random orthogonal rotation Q can be inserted before each quantized linear layer without changing the model's function (u → uQ, W → WQ).[^quarot] Rotation spreads an outlier's energy over all channels. So the ratio of int4 damage without and with rotation measures how much of the damage the outlier channels cause:

  P = log( KL(p_fp32 ‖ p_int4) / KL(p_fp32 ‖ p_int4 after rotation) ).

  P > 0 means rotation helps. A model that is simply worse overall does not get a higher P.
- **Pre-registration.** The P definition, the prediction P(AdamW) > P(Muon) ≈ 0 and the test were written down before P was computed (`docs/441-PLAN-2026-12-13.md`).

---

## 3. Data

**Data design.**

- **Training:** 40M bytes from WildChat-1M, a public collection of real user conversations with ChatGPT. Collection (`load_bytes` in `run.py`): conversations whose `language` field is English, read in order from the first parquet shard; every turn's text (user and assistant) joined by newlines, conversations separated by a blank line, cut at 40M bytes. The assistant turns are model-generated, so this set is used only for training, as the spec allows; no test set comes from it or from any other ML dataset.
- **Validation (model selection and the main analysis):** the last 3% of the training stream by position, never trained on. Each statistic uses 16 × 64 windows of 256 bytes at fixed positions (seed 123), the same windows for every model.
- **Test sets (collected by us):**
  - six public-domain novels from Project Gutenberg, chosen to span genres: *Pride and Prejudice* (1342), *Moby-Dick* (2701), *The Adventures of Sherlock Holmes* (1661), *Frankenstein* (84), *A Tale of Two Cities* (98) and *Dracula* (345). Downloaded as plain-text files from gutenberg.org; everything outside Gutenberg's `*** START OF` / `*** END OF` markers (license header and footer) is stripped (`gutenberg_body` in `quant_p.py`), and the six bodies are joined into one stream. 4.7M bytes.
  - the author's own writing: 79 documents, 0.7 MB. 59 are prose from high school and college (essays, application essays, stories, poems, scripts, notes, math write-ups). 20 are the author's own typed prompts from Claude Code sessions, one document per project, with tool output, pasted text and system text removed. Collected by `studies/twins/collect_own.py`. Two Claude Sonnet passes screened each prose text: 6 not written by the author alone (group worksheets and a group script, a template) and 1 naming third parties were left out, as were 2 near-duplicates. The same passes tagged each text from a fixed vocabulary, used in the exploratory analysis below. The texts are not released; this paragraph is their data card.

  Neither set was curated for machine learning. Both differ from the chat-style training text (long-form prose, hard line breaks), so they also test whether the result holds off the training distribution.
- **Probe tasks for representational alignment (constructed by us):** two labels computed from the bytes themselves: the byte four positions back, and whether the position is inside brackets.

**Organization.** Every evaluation uses fixed windows chosen by a fixed seed, so every model sees the same bytes. Raw data stays outside the repository (`data/` is git-ignored; WildChat is read from the local Hugging Face cache). Each script writes one JSON file per experiment to `runs/twins/` (the map is in the README), and the report and figures read only those files.

| Set | Source | Size | Used for |
|---|---|---|---|
| Train | WildChat-1M, English | 40M bytes (first 97%) | training |
| Validation | same stream, last 3% | 1.2M bytes | model statistics, P, the main test |
| Test: books | 6 Gutenberg novels | 4.7M bytes | P and loss off-distribution |
| Test: own writing | 79 documents by the author | 0.7 MB | P, loss, tag analysis |

**Data innovation/effort.**

- **Labels come from the data, so no annotation is needed.** The probe labels are computed from the byte stream itself.
- **The headline metric needs no ground-truth labels.** It compares the model with itself under int4, so any text can serve as a test set. That is what lets the evaluation move to text we chose.
- **The test text is out of distribution on purpose.** The books and personal writing are long-form prose, and the models were trained on chat. A result that held only on the training distribution would not hold there.

---

## 4. Experiments & Analysis

**Experiments.**

**Headline.** Against the AdamW baseline, Muon removes the outlier channels (Table 1) and with them most of the int4 damage that rotation would fix: rotation benefit P falls from 0.44–1.10 to about 0, p = 0.0004 (Table 2). The same holds on both test sets we collected (Tables 3, 3b). The controls trace the cause to the update rule's dependence on the coordinate basis, not to weight decay.

Metrics, per model:

- validation loss (nats per byte);
- the outlier statistics at each block output, over positions 8 and up: excess kurtosis across channels, and the top-4 channels' share of the squared norm (an isotropic stream at width 256 gives 0.116);
- int4 KL without and with rotation, and P.

The int4 quantizer is symmetric with levels ±7 and scale absmax/7, per token, per block of 32 channels. It is applied to the inputs of the attention (`qkv`) and MLP (`fc1`) projections in all blocks. As a sanity check, rotation alone (no quantization) changes the output by a KL of about 1e-10, so the rotation is exact.

*Table 1. Outlier channels follow the update rule (validation set; the number of seeds is in parentheses).*

| Arm | Val loss | Max kurtosis, blocks 1–5 | Max top-4 share |
|---|---|---|---|
| AdamW / channel gain (4) | 1.099–1.107 | 8.3–15.6 | 0.33–0.41 |
| AdamW / scalar gain (4) | 1.096–1.104 | 17.7–29.1 | 0.45–0.53 |
| Muon / channel gain (4) | 1.020–1.024 | 0.3–1.2 | 0.14–0.16 |
| Muon / scalar gain (4) | 1.014–1.018 | ≤ 0.0 | 0.21–0.25 (block 6) |
| D1: Muon, AdamW's decay (2) | 1.031, 1.034 | 0.1, 0.2 | 0.16, 0.20 |
| D2: AdamW, Muon's decay (1) | 1.169 | 12.1 | 0.33 |
| F: OrthoAdam (2) | 1.101, 1.107 | 0.5, 0.0 | 0.14, 0.13 |

![Figure 1: excess kurtosis and top-4 share at each block output, one line per seed](fig1_outliers.png)

*Figure 1. The AdamW arms (blue, orange) and D2 (green) carry outlier channels in blocks 2–3; every Muon arm, D1 and OrthoAdam stay near the isotropic floor until the last block.*

*Table 2. Rotation benefit P and int4 damage (validation set).*

| Arm | P | int4 KL, unrotated | int4 KL, rotated |
|---|---|---|---|
| AdamW / channel (4) | 0.44–0.77 | 0.17–0.24 | 0.10–0.11 |
| AdamW / scalar (4) | 0.65–1.10 | 0.28–0.54 | 0.15–0.18 |
| Muon / channel (4) | 0.11–0.26 | 0.039–0.049 | 0.034–0.037 |
| Muon / scalar (4) | −0.010–0.000 | 0.031–0.035 | 0.031–0.035 |
| D1 (2) | −0.04, −0.01 | 0.097, 0.107 | 0.102, 0.108 |
| D2 (1) | 0.68 | 0.160 | 0.081 |
| F: OrthoAdam (2) | 0.04, −0.005 | 0.050, 0.090 | 0.048, 0.091 |
| Width 512, AdamW (1) | 1.04 | 0.066 | 0.024 |
| Width 512, Muon (1) | 0.23 | 0.025 | 0.020 |

*Table 3. Test set: six Gutenberg novels (same windows, quantizer and test as Table 2; from `runs/twins/quant_p_text_books.json`).*
| Arm | Loss, books | P | int4 KL, unrotated | int4 KL, rotated |
|---|---|---|---|---|
| AdamW / channel (4) | 1.750–1.811 | 0.42–0.71 | 0.19–0.24 | 0.12–0.13 |
| AdamW / scalar (4) | 1.749–1.798 | 0.65–1.05 | 0.32–0.53 | 0.17–0.18 |
| Muon / channel (4) | 1.650–1.687 | 0.10–0.25 | 0.043–0.055 | 0.039–0.043 |
| Muon / scalar (4) | 1.652–1.695 | −0.003–0.005 | 0.037–0.041 | 0.037–0.041 |
| D1 (2) | 1.727, 1.706 | −0.05, −0.005 | 0.109, 0.119 | 0.115, 0.119 |
| D2 (1) | 1.745 | 0.65 | 0.169 | 0.088 |
| F: OrthoAdam (2) | 1.765, 1.759 | 0.04, −0.02 | 0.059, 0.099 | 0.057, 0.100 |
| Width 512, AdamW / Muon (1 each) | 1.791 / 1.630 | 1.02 / 0.23 | 0.083 / 0.032 | 0.030 / 0.025 |

On the books, the pre-registered test gives AdamW − Muon in P = **+0.60, p = 0.0004**, against +0.64 on the validation set. Loss on the books: AdamW − Muon = +0.104, p = 0.0004. The gain effect on loss does not carry over (channel − scalar = −0.006, p = 0.59). Every model's loss rises from about 1.0–1.1 to 1.65–1.81 on book prose, yet each arm's P stays within its validation range. The outlier penalty is a property of the trained model, not of the text it is run on.

*Table 3b. Test set: the author's own writing (79 documents, see Data; from `runs/twins/quant_p_text_own.json`).*

| Arm | Loss, own | P | int4 KL, unrotated | int4 KL, rotated |
|---|---|---|---|---|
| AdamW / channel (4) | 1.732–1.747 | 0.41–0.72 | 0.19–0.26 | 0.12–0.13 |
| AdamW / scalar (4) | 1.758–1.765 | 0.61–1.04 | 0.31–0.56 | 0.17–0.20 |
| Muon / channel (4) | 1.637–1.646 | 0.10–0.25 | 0.046–0.056 | 0.040–0.043 |
| Muon / scalar (4) | 1.648–1.657 | −0.009–0.002 | 0.037–0.041 | 0.037–0.041 |
| D1 (2) | 1.718, 1.716 | −0.04, −0.01 | 0.113, 0.121 | 0.118, 0.122 |
| D2 (1) | 1.728 | 0.65 | 0.172 | 0.090 |
| F: OrthoAdam (2) | 1.727, 1.725 | 0.05, −0.01 | 0.061, 0.105 | 0.058, 0.105 |
| Width 512, AdamW / Muon (1 each) | 1.772 / 1.663 | 1.00 / 0.23 | 0.089 / 0.033 | 0.033 / 0.026 |

![Figure 2: P per model on the validation set, the six novels and the author's writing](fig2_P.png)

*Figure 2. P on the three evaluation texts. Each model keeps its P across texts; the arms without outliers (Muon / scalar, D1, OrthoAdam) sit at 0.*

On the author's writing: AdamW − Muon in P = **+0.60, p = 0.0004**, the same as on the books. Loss on the author's writing: AdamW − Muon = +0.105, p = 0.0004; channel − scalar = −0.016, p = 0.0004 (on the books the gain difference was not significant, p = 0.59). On both test sets each arm's P stays within its validation range.

**Statistical test (pre-registered).** Over the 16 main models, the optimizer labels were permuted within each gain setting: 70 × 70 = 4,900 relabelings, two-sided.

- **P:** AdamW − Muon = **+0.64, p = 0.0004.** This is the smallest p the test can give: no relabeling separated the groups as well as the real labels.
- **Validation loss:** AdamW − Muon = +0.082, p = 0.0004. Channel − scalar gain = +0.004, p = 0.016.
- The control arms have 1 to 2 seeds each and are read against the spread of the main arms, not tested.

*Table 4. Cross-seed alignment: R² of a linear map from seed 0's block-3 representation to seed 1's (floor with the pairing broken: about 0).*

| AdamW / ch | AdamW / sc | Muon / ch | Muon / sc | D1 | OrthoAdam |
|---|---|---|---|---|---|
| 0.83 | 0.85 | 0.51 | 0.54 | 0.57 | 0.77 |

**Exploratory, not pre-registered: what the models encode about the author's writing, and whether int4 keeps it.** P says how much int4 damages the output; it does not say which information is lost. To ask that, each of the 79 documents was tagged from a fixed vocabulary of 23 tags (genre, form, tone, topic, period; a document carries several). For each model, 16 windows per document were run, block-3 activations averaged per document, and one direction per tag fitted jointly by ridge regression (X ≈ YB), so each tag's direction holds the co-occurring tags fixed. A held-out document is read back by generalized least squares against the residual covariance, giving a score for every tag at once. Scores come from 5 folds over documents; the floor is the 95th percentile of the same pipeline over 200 shuffles of the tag rows. The int4 score applies the full-precision readout to int4 activations. (`studies/twins/tag_dirs.py`, `runs/twins/tag_dirs.json`.)

*Table 5. Held-out AUC per tag at block 3 (mean over the 8 main models per optimizer; in parentheses, how many of the 8 beat their own shuffled-tag 95th percentile, which is 0.60–0.79 per tag and model, median 0.69, higher for rarer tags).*

| Tag (positives) | AdamW | Muon |
|---|---|---|
| period: college (32) / high school (47) | 0.95 (8) | 0.98 (8) |
| form: application essay (8) | 0.87 (8) | 0.90 (8) |
| form: chat prompt (20) | 0.81 (8) | 0.93 (8) |
| programming (29) | 0.79 (8) | 0.89 (8) |
| reflective (23) | 0.84 (8) | 0.90 (8) |
| math (13) | 0.84 (8) | 0.87 (8) |
| fantasy (7) / fiction (15) | 0.80 (7) / 0.77 (8) | 0.83 (8) / 0.84 (8) |
| dark (9) | 0.74 (6) | 0.79 (8) |
| self (19) | 0.80 (8) | 0.77 (8) |
| form: story (6) / essay (11) / poetry (7) | 0.67 (0) / 0.66 (2) / 0.68 (1) | 0.81 (6) / 0.74 (7) / 0.75 (4) |
| philosophy, religion, family, humorous, argumentative | 0.35–0.63 (0–1) | 0.45–0.59 (0) |

- **Most tags are decodable from every model.** Mean AUC over tags: 0.68–0.79 per model, against a shuffled floor of 0.54–0.56. The period tags are the easiest but are confounded: 20 of the 32 college documents are chat prompts.
- **Muon's representations decode the tags better:** AdamW − Muon in mean AUC = −0.052, p = 0.0004 (same stratified permutation test). The difference is largest for form (story, essay, chat prompt) and programming.
- **This follows the update rule, not the outliers.** OrthoAdam has no outliers but scores like AdamW (0.707, 0.710); D1, Muon with AdamW's decay, scores like Muon (0.790, 0.775). It is the pattern of Table 4. It also follows loss (OrthoAdam has AdamW's loss), so the two causes are not separated here.
- **int4 removes almost none of it.** The int4 drop in mean AUC is at most 0.014 for any model, and AdamW's drop is not larger than Muon's (+0.003, p = 0.19), even though AdamW's int4 KL is 4 to 10 times Muon's. The output damage that P measures is not a loss of the document-level information these tags read.
- **Tag directions are not outlier channels.** The top-4 channels hold 0.056 of an AdamW tag direction's norm and 0.023 of a Muon one's (isotropic floor 0.016), while they hold 0.33–0.53 of AdamW's activation norm.
- Caveats: one rating per document (two Claude Sonnet passes, each over half of the 59 prose texts, one reading only the first 1–2.5k characters; the 20 prompt documents tagged by rule), no second rating, so tag noise lowers every AUC by an unmeasured amount; tags with 6–8 positives are near the limit of what 5 folds can score, and AUCs below 0.5 there (humorous 0.35) are fold noise, not signal. The readback uses a pseudo-inverse, since the two period tags are complementary.

**Conclusions.**

1. **The update rule causes the outlier channels, not the weight decay** (Table 1). Muon given AdamW's decay (D1) stays outlier-free, and AdamW given Muon's decay (D2) keeps its outliers. OrthoAdam changes only the basis of Adam's normalizer, reaches AdamW's validation loss (1.101 vs 1.099), and has no outliers: its top-4 share is near the isotropic floor. So the cause is that Adam's per-coordinate step depends on the coordinate basis, as earlier work proposed.[^adam]
2. **Removing the outliers removes most of the int4 damage that rotation would otherwise fix** (Table 2). The pre-registered difference in P is large and significant. For AdamW, unrotated int4 damage is 4 to 10 times Muon's, and rotation recovers about half of it. P tracks the outliers, not the optimizer family: OrthoAdam, an Adam variant, has P ≈ 0, and D2, AdamW with fast decay, has P = 0.68.
3. **The gap holds at twice the width** (one seed per arm). AdamW's outliers grow (kurtosis 79), and so does its P (1.04).
4. **Alignment and P dissociate** (Table 4). OrthoAdam's seeds align like AdamW's (0.77 vs 0.83), not like Muon's (0.51), yet its P is like Muon's. Cross-seed alignment follows the Adam update rule, and the quantization penalty follows the outlier channels.
5. **Not everything is outliers.** D1 has no outliers and P ≈ 0, yet its unrotated int4 damage (0.10) is twice default Muon's. Something else sets its error, perhaps weight scale under slower decay. This was not measured.
6. **Side result: the scalar gain made AdamW's outliers worse** (kurtosis 17.7–29.1 against 8.3–15.6), the opposite of what the single-scale norm in Outlier-Safe Pre-training would suggest.[^osp]

**Experimental Thoroughness and Innovation.**

- **Factorial design with controls for each rival cause.** Decay is matched both ways, and OrthoAdam keeps everything about AdamW except its basis. Every arm shares initializations by seed.
- **Pre-registered primary outcome and test,** with an exact permutation test over every relabeling within strata, not a t-test on 4 seeds.
- **Every score has a floor:**
  - the isotropic top-4 share;
  - a rotation-only KL of about 1e-10 as P's sanity row;
  - shuffled-label and broken-pairing floors for the probes and the alignment map.
- **Nulls are reported and classed.** Arm E (L1 sparsity) was unchanged, a weak null: its coefficient was untuned. A sign-based test of whether layers "erase" directions found no negative self-regression in any of 21 models, but it had no positive control, so the evidence is too weak to tell either way.
- **The evaluation moves off the training distribution** to text we chose (Tables 3 and 3b), and asks what int4 keeps, not only how much it damages (Table 5).
- 24 trained models in all.

**Limitations.**

- The models are small (about 5M parameters), trained on one dataset.
- The width-512 and alignment results rest on one seed or one seed pair.
- Learning rates were not tuned per arm.
- P covers one quantizer: per-token, 32-channel blocks, activations only, two linear layers per block.

---

## 5. Video

`[TBD: link]`

---

## 6. Acknowledgments / Attribution

**Link to code.** https://github.com/A-Sand-of-Piecy-Ham/optimizer-outliers-441 (code, every result file, figures, and this report; checkpoints and the author's writing are not included). The repository is public.

**Link to data.**

- Training data: WildChat-1M (allenai/WildChat-1M on Hugging Face), used for training only.
- Test data, collected by us: Project Gutenberg eBooks 1342, 2701, 1661, 84, 98 and 345 (gutenberg.org), and the author's own writing (private; data card: section 3 of this report, https://github.com/A-Sand-of-Piecy-Ham/optimizer-outliers-441/blob/main/docs/REPORT.md#3-data).

**External citations or resources.**

- Ashkboos et al. 2024. QuaRot. arXiv 2404.00456.
- Bondarenko, Nagel & Blankevoort 2023. Quantizable Transformers. NeurIPS.
- Kaul et al. 2025. From Attention to Activation (OrthoAdam). ICLR.
- Dettmers et al. 2022. LLM.int8(). arXiv 2208.07339.
- Elhage, Lasenby & Olah 2023. Privileged Bases in the Transformer Residual Stream. transformer-circuits.pub.
- Jordan et al. 2024. Muon: an optimizer for hidden layers (blog post).
- Liu et al. 2025. Muon is Scalable for LLM Training. arXiv 2502.16982.
- Park et al. 2025. Outlier-Safe Pre-training. arXiv 2506.19697.
- Sun et al. 2024. Massive Activations in Large Language Models. arXiv 2402.17762.
- Wang & Aitchison 2024. arXiv 2405.13698.
- PyTorch's `torch.optim.Muon`.
- AI assistance: Claude Code was used for coding, running experiments and drafting text, as the course allows for the final project.

**Group member contributions.** Solo project: all work by Max Wanger.

**Did group members contribute roughly equally?** Not applicable: one member.

---

[^adam]: Adam's per-coordinate normalizer gives the residual stream a privileged basis, where outlier channels form: Elhage, Lasenby & Olah 2023, [Privileged Bases in the Transformer Residual Stream](https://transformer-circuits.pub/2023/privileged-basis/index.html); Kaul et al. 2025, [From Attention to Activation](https://arxiv.org/abs/2410.17174), which names Adam-style optimizers as the main source.
[^outliers]: Outlier features and their cost to low-bit quantization: Dettmers et al. 2022, [LLM.int8()](https://arxiv.org/abs/2208.07339); Bondarenko, Nagel & Blankevoort 2023, [Quantizable Transformers](https://arxiv.org/abs/2306.12929); Sun et al. 2024, [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762).
[^quarot]: Ashkboos et al. 2024, [QuaRot](https://arxiv.org/abs/2404.00456): orthogonal rotations that leave the network's function unchanged and remove outliers before quantization.
[^muon]: Jordan et al. 2024, [Muon: an optimizer for hidden layers](https://kellerjordan.github.io/posts/muon/); Liu et al. 2025, [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982).
[^osp]: Park et al. 2025, [Outlier-Safe Pre-training](https://arxiv.org/abs/2506.19697).
[^tau]: Wang & Aitchison 2024, [How to set AdamW's weight decay as you scale model and dataset size](https://arxiv.org/abs/2405.13698): AdamW's weights are an exponential average over a timescale of 1/(lr·wd) steps.
[^orthoadam]: Kaul et al. 2025, [From Attention to Activation](https://arxiv.org/abs/2410.17174) (ICLR 2025).
