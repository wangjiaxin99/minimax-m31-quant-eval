# Qwen3.6-35B-A3B MXFP4: prefill KL against accuracy

Status on 2026-12-02. All times are Beijing time. The KL method is described in [prefill-kl.md](prefill-kl.md). The main
KL metric is the token mean (the QDA paper's): the sum of the per-position KL over all answer positions, divided by
their number.

The same experiment on a dense model (Qwen3.5-9B, X1 only) is in [qwen35-9b-mxfp4-progress.md](qwen35-9b-mxfp4-progress.md).

Results are reported separately for the two quantization scopes, in [Part A](#part-a-routed-experts-only) and
[Part B](#part-b-x1). BF16 is the shared reference row. Only the [AA-LCR control experiments](#aa-lcr-control-experiments)
put the two scopes side by side, because comparing them is their purpose.

## Goal

The experiment asks whether the prefill KL can be trusted. It measures:
- its determinism and resolution;
- whether it orders quantized checkpoints the way their accuracy does.

## Quantization scopes and checkpoints

Format for all: MXFP4 W4A4 with E2M1 values and an E8M0 scale per 32, and dynamic activation quantization. Quark d355c5d
with PR 7002 (now merged into main, byte-identical files) and `QUARK_FUSED_MOE_ALGO=1`. Quark's layer-wise calibration
reuses the first row's rotary embeddings, so every calibration row must have one length.

**Part A: routed experts only.** 92.9% of the text parameters (Quark `qwen3_5_moe` template default). Attention and
Gated DeltaNet stay in BF16.

| Name | Algorithm | Calibration |
|---|---|---|
| MXFP4-RTN / LH / GPTQ / GPTAQ / Qronos | as named | Quark default: first 512 pileval documents, 512 tokens each (RTN: none) |

**Part B: X1.** The QDA paper's scope: "every decoder linear layer except the two small gate projections of each DeltaNet
layer; on Qwen3.6-35B-A3B also the router, the shared expert and its gate in BF16" (paper, appendix "Quantized
modules"). QDA's `ignore` default keeps the Gated DeltaNet gates (`in_proj_a`, `in_proj_b`) and the shared experts in
BF16 (`qda_quant/config.py`, the `ignore` field). X1 quantizes the routed experts, full attention q/k/v/o (10 layers)
and Gated DeltaNet `in_proj_qkv`, `in_proj_z`, `out_proj` (30 layers).

| Name | Algorithm | Calibration |
|---|---|---|
| X1-RTN | RTN | none |
| X1-GPTQ (pileval) | GPTQ | as above |
| X1-GPTQ (paper calibration) | GPTQ | The QDA W4A16 recipe's own `mix2_4096.jsonl` (qda-recipe-inputs): first 1,024 rows truncated to 4,096 tokens, as QDA reads them, re-packed to 902 x 4,096 (3.69M tokens); no pileval. About 96% of it is the model's own thinking answers to prompts chosen by QDA's agent, about 3% default text (Neural Magic's default calibration set, taken from Open-Platypus, and UltraChat) |
| X1-GPTQ (A-small) | GPTQ | pileval + 524,288 self-generated tokens ([data](../data/calibration/qwen36-selfgen-a-small/README.md)) |

Kept in BF16 in every checkpoint: router, shared expert and its gate, Gated DeltaNet `in_proj_a`/`in_proj_b` and
`conv1d`, `lm_head`, embeddings, vision tower, MTP.

## Evaluation setup

| Metric | Setting | Rounds |
|---|---|---|
| KL, Top-1 agreement | quick300: 300 prompts x 2 BF16 answers (<= 8,192 tokens, 1,709,308 positions), Top-2000 reference, one prefill on both sides | each checkpoint scored twice |
| Full32 | greedy first N tokens equal to BF16's, thinking on, in-process engine ([prefill-kl.md](prefill-kl.md#full32-greedy-prefix-match)) | 3 runs |
| GPQA-Diamond | 198 questions | x16 |
| AIME26 | 30 questions | x32 |
| IFBench | 300 prompts, prompt-level loose; stopped after the routed-expert models | x16 |
| AA-LCR v1.1 | 100 questions, documents of 88k-122k tokens; judge gpt-5.6-luna (reasoning medium) | x16 |
| MMMU-Pro | 1,730 questions, both formats: standard (10 options) and vision; full multimodal model loaded | x2 each |
| SciCode | 65 main problems / 291 sub-problems, with background, Docker sandbox | x8 |
| DeepSWE v1.1 | 113 tasks, Pier 0.3.1 + mini-swe-agent 2.4.5, concurrency 16, agent timeout 10,800 s | x1 |

- Harness for the accuracy metrics: evalscope with vLLM 0.34.0, AITER kernels, no patch, one single-GPU server per run.
- Sampling: model-card settings (temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5), generation limit 81,920
  tokens, no fixed seed. GPQA, AIME26 and IFBench ran at concurrency 64; AA-LCR and MMMU-Pro at 128; SciCode at 32.
  The client timeout was 24 h for the X1-RTN December runs and 48 h for the others (the runaway answers can take hours).
- Attention backend: the default (`ROCM_ATTN`) for every metric except DeepSWE, which uses `ROCM_AITER_UNIFIED_ATTN`
  (see [DeepSWE](#deepswe)). Within one metric all checkpoints use the same backend.
- Intervals: paired bootstrap over questions, 4,000 draws; bold = the 95% interval of the difference excludes 0. The
  question id is (review file, sample index // repeats) because evalscope numbers repeats consecutively and MMMU-Pro
  restarts the index in every subject file.
- Reference numbers for BF16: the model card gives MMMU-Pro 75.3; Artificial Analysis gives AA-LCR v1.1 71.7% and
  MMMU-Pro 75% for Qwen3.6 35B A3B (reasoning). Ours: AA-LCR 69.69, MMMU-Pro 76.42 (standard) and 74.88 (vision).

## Part A: routed experts only

### KL, Top-1 agreement and Full32 (8,192 positions, K = 2000, token mean)

Top-1 agreement = share of positions where the checkpoint's argmax equals the BF16 reference token (100% minus the top-1 flip rate).

| Model | KL | 95% interval | Top-1 agreement | Answer mean (old metric) | Full32 @32 (95% interval) |
|---|---|---|---|---|---|
| BF16 (self) | 0 | - | 100% | 0 | 100 |
| MXFP4-RTN | 0.02068 | [0.01977, 0.02158] | 96.04% | 0.02774 | 35.7 (30.7, 40.7) |
| MXFP4-LH | 0.02147 | [0.02056, 0.02240] | 95.98% | 0.02851 | 34.7 (29.7, 39.7) |
| MXFP4-GPTQ | 0.02200 | [0.02105, 0.02294] | 95.91% | 0.02931 | 33.7 (28.7, 39.0) |
| MXFP4-GPTAQ | 0.02250 | [0.02157, 0.02347] | 95.89% | 0.02934 | 30.0 (25.3, 35.0) |
| MXFP4-Qronos | 0.02390 | [0.02291, 0.02491] | 95.75% | 0.03134 | 28.7 (24.0, 33.7) |

- Every checkpoint was scored twice: all 600 answers and all 1,709,308 positions were bitwise identical. BF16 scored
  against itself gives KL 0.
- Within these five, the 95% detection threshold of the token mean is 0.6%.

### Accuracy

| Model | GPQA x16 | IFBench x16 | AA-LCR x16 |
|---|---|---|---|
| BF16 | 84.28 | 64.23 | 69.69 |
| MXFP4-RTN | 84.25 (-0.03) | 63.58 (-0.65) | 68.00 (-1.69) |
| MXFP4-LH | 83.62 (-0.66) | 62.40 (**-1.83**) | not run |
| MXFP4-GPTQ | 83.33 (-0.95) | 63.08 (-1.15) | not run |
| MXFP4-GPTAQ | 83.27 (-1.01) | 63.08 (-1.15) | not run |
| MXFP4-Qronos | 83.08 (-1.20) | 63.73 (-0.50) | not run |

- No GPQA difference to BF16 is separable. All five checkpoints are within 1.2 points of BF16, inside the benchmark
  noise (about 2 points), so these checkpoints cannot validate the KL, and none of the algorithms improves on RTN.
- The order of -KL equals the GPQA order (Kendall tau 1.0), but no accuracy pair is separable. The KL agrees with
  GPQA in 10/10 pairs and with IFBench in 3/9 pairs (the IFBench differences are within the noise).
- IFBench: routed-expert MXFP4 cut 3.8-4.8% of its answers at the limit, against 0.5% for BF16. The cut answers were
  almost all repetition loops.
- AA-LCR was run for RTN only: -1.69, not separable from BF16.
- Not run for this scope: AIME26, MMMU-Pro, SciCode, DeepSWE.

## Part B: X1

### KL, Top-1 agreement and Full32 (8,192 positions, K = 2000, token mean)

| Model | KL | 95% interval | vs X1-RTN | Top-1 agreement | Answer mean (old metric) | Full32 @32 (95% interval) |
|---|---|---|---|---|---|---|
| BF16 (self) | 0 | - | - | 100% | 0 | 100 |
| X1-GPTQ (paper calibration) | 0.06957 | [0.06696, 0.07231] | -22.4% | 92.71% | 0.08460 | 21.0 (16.7, 25.3) |
| X1-GPTQ (A-small) | 0.07164 | [0.06883, 0.07456] | -20.0% | 92.60% | 0.08433 | 24.7 (20.0, 29.3) |
| X1-GPTQ (pileval) | 0.08159 | [0.07852, 0.08479] | -8.9% | 92.08% | 0.09308 | 22.7 (18.3, 27.3) |
| X1-RTN | 0.08961 | [0.08621, 0.09308] | - | 91.67% | 0.10253 | 15.7 (12.0, 19.7) |

- Every checkpoint was scored twice, bitwise identical at all positions.
- All six pairs of the four X1 checkpoints are separated by the token mean, including the closest pair (paper
  calibration vs A-small, which differ by 3.0%). The answer mean puts A-small 0.3% below the paper calibration, which is
  not separable; the token mean puts the paper calibration 3.0% below A-small, which is separable.

### Accuracy

Score (difference to BF16); **bold** = the 95% interval excludes 0.

| Model | GPQA x16 | AIME26 x32 | AA-LCR x16 | MMMU-Pro standard x2 | MMMU-Pro vision x2 | SciCode sub-problems x8 | SciCode main problems x8 |
|---|---|---|---|---|---|---|---|
| BF16 | 84.28 | 91.98 | 69.69 | 76.42 | 74.88 | 39.22 | 9.04 |
| X1-GPTQ (paper calibration) | 82.35 (**-1.93**) | 89.38 (**-2.60**) | 59.88 (**-9.81**) | 73.06 (**-3.35**) | 72.43 (**-2.46**) | 36.47 (**-2.75**) | 9.62 (+0.58) |
| X1-GPTQ (A-small) | 81.25 (**-3.03**) | 87.81 (**-4.17**) | 59.06 (**-10.63**) | 73.50 (**-2.92**) | 71.82 (**-3.06**) | 35.14 (**-4.08**) | 8.27 (-0.77) |
| X1-GPTQ (pileval) | 79.39 (**-4.89**) | 86.77 (**-5.21**) | 57.69 (**-12.00**) | 73.32 (**-3.09**) | 71.76 (**-3.12**) | 35.65 (**-3.57**) | 10.19 (+1.15) |
| X1-RTN | 79.96 (**-4.32**) | 84.38 (**-7.60**) | 58.56 (**-11.13**) | 72.66 (**-3.76**) | 70.64 (**-4.25**) | 34.45 (**-4.77**) | 8.46 (-0.58) |

- AIME26 answers cut at 81,920 tokens: BF16 3.96%, paper calibration 2.81%, A-small 5.73%, pileval 4.79%, RTN 6.56%.
- In the December metrics, truncation is at most 0.2% for every checkpoint, and every answer was extracted (AA-LCR
  empty answers 0.1-0.6%; MMMU-Pro answers that are a letter A-J: at least 99.6%; all MMMU-Pro samples carried images;
  the AA-LCR inputs, at most 122,110 tokens, were not truncated; the judge never failed). The low scores are not a
  truncation or pipeline problem.
- **AA-LCR drops the most** (-10 to -12 points, against -2 to -5 for GPQA and MMMU-Pro). The drop is concentrated on
  questions BF16 answers reliably (accuracy 98.2% on the 48 questions with at least 90% correct): the X1 checkpoints
  get 83-89% of them, and 21-30 of the 100 questions get at least 25 points worse. The four X1 checkpoints lose on
  the same questions (correlation of the per-question changes 0.62-0.70). Wrong answers are wrong specifics, not
  "not in the document" refusals (about 3%, same as BF16). See the [control experiments](#aa-lcr-control-experiments).
- MMMU-Pro standard: the drop is spread over all six disciplines (2-5 points) and is similar for every checkpoint;
  the disciplines that the calibration data covers (science, engineering) do not drop less.
- SciCode main problems have only 65 questions (noise about +-3 points): no X1 or BF16 difference is separable. Use the
  sub-problems.

### Within X1 (paired, per question; A - B in points, **bold** = significant)

| A - B | GPQA | AIME26 | AA-LCR | MMMU standard | MMMU vision | SciCode sub | KL, A vs B |
|---|---|---|---|---|---|---|---|
| paper calibration - RTN | **+2.40** | **+5.00** | +1.31 | +0.40 | **+1.79** | **+2.02** | -22.4% |
| paper calibration - pileval | **+2.97** | **+2.60** | +2.19 | -0.26 | +0.66 | +0.82 | -14.7% |
| paper calibration - A-small | +1.10 | +1.56 | +0.81 | -0.43 | +0.61 | +1.33 | -2.9% |
| A-small - RTN | +1.29 | **+3.44** | +0.50 | +0.84 | +1.18 | +0.69 | -20.0% |
| pileval - RTN | -0.57 | +2.40 | -0.87 | +0.66 | +1.13 | +1.20 | -8.9% |

- Every separable difference points the way of the KL: the lower-KL checkpoint is more accurate. Most differences
  between the X1 variants are within the noise, especially on AA-LCR (100 questions, about +-3-4 points) and SciCode.
- The calibration set helps little on the December metrics: the paper calibration is only 1.3 points above RTN on
  AA-LCR (not separable) and about 2 points on MMMU-Pro vision and SciCode.

### Agreement between KL and accuracy

Pairwise agreement rate, the paper's rule (pairs whose scores differ by less than 0.05 points are dropped; the paper
reports 82% for KL). The QDA code does not compute it.

| Metric | 4 X1 checkpoints (6 pairs) | with BF16 (10 pairs) |
|---|---|---|
| GPQA x16 | 5/6 | 9/10 |
| AIME26 x32 | 6/6 | 10/10 |
| AA-LCR x16 | 5/6 | 9/10 |
| MMMU-Pro standard | 4/6 | 8/10 |
| MMMU-Pro vision | 6/6 | 10/10 |
| SciCode sub-problems | 5/6 | 9/10 |
| SciCode main problems | 3/6 | 5/10 |
| **Total** | **34/42 (81%)** | **60/70 (86%)** |

- The metrics with a lower agreement (MMMU standard, SciCode main problems) are the ones whose differences between
  the checkpoints are inside the noise.
- With answers cut to 1,024 tokens or fewer the agreement with AIME26 and GPQA falls to 5/6 and 4/6, because the paper
  calibration and A-small swap.
- **Full32** ([prefill-kl.md](prefill-kl.md#full32-greedy-prefix-match)): separates the two quantization levels
  but within X1 only RTN from the GPTQ builds; agreement with AIME26 4/6.

### DeepSWE

Only X1-RTN was run (one round, 113 tasks). The rerun is the valid result.

| Run | Setting | Finished | Passed | Agent timeouts | Empty patch | Mean f2p | Time |
|---|---|---|---|---|---|---|---|
| Rerun (valid) | `ROCM_AITER_UNIFIED_ATTN`, concurrency 16 | 113 | **0** | 7 (6.2%) | 55 | 13.8% | 7.7 h (12-01 22:00 - 12-02 05:43) |
| First (void) | `ROCM_ATTN`, concurrency 64 | 65 completed, then stopped (12 more cancelled) | 0 | 50 (77% of the 65) | 70 | 2.9% | 3.8 h (12-01 17:46 - 21:34) |

- The first run was stopped (81% of the 62 trials completed at that moment had timed out): at 16K-128K context the
  default `ROCM_ATTN` backend decodes 5-30 times slower than `ROCM_AITER_UNIFIED_ATTN`, so agents timed out. Single-request decode speed on one GPU (tokens/s) at 1K / 16K / 64K
  / 128K context: `ROCM_ATTN` 208 / 50 / 14.7 / 7.6; `ROCM_AITER_UNIFIED_ATTN` 273 / 266 / 251 / 236.
- Why the valid run scores 0: in 55 trials the model edited files but never ran `git commit`, so the patch was empty;
  the official grader takes only the committed diff. In the other 58 trials the model committed (each first hit
  "Author identity unknown", because the container has no git identity, then configured one and committed), 39 of
  them passed some tests, and none passed all.
- Public results are consistent with 0 (DeepSWE v1.1, pass@1; fetched 2026-12-02; mini-swe-agent unless noted):

  | Model | Score | Source |
  |---|---|---|
  | Qwen3.5 | 0% | Mercor, independent, 3 passes |
  | Qwen3.6 Plus | 2.6% +-1.2 | Datacurve board (Internet Archive capture), 4 passes; version not stated |
  | Qwen3.6-27B | 13.3% | Alibaba, self-reported, Claude Code harness |
  | gpt-oss-120b, Gemma 4 31B, Kimi K2, MiniMax M2.7 | 0% (M2.7: 0.2% on the board) | Mercor, 3 passes |
  | Qwen3.8 Max | 57.5% | Datacurve board, 4 passes |

  Sources: [deepswe.dev tracker](https://www.deepswe.dev/), [Datacurve leaderboard](https://deepswe.datacurve.ai/),
  [DeepSWE v1.1 notes](https://deepswe.datacurve.ai/blog/deepswe-v1-1) (commit-only grading),
  [BenchLM](https://benchlm.ai/benchmarks/deepswe). Qwen3.6-35B-A3B itself is not listed.
- DeepSWE does not separate this model's checkpoints (the expected BF16 score is also about 0). It was not run for the
  other checkpoints or for Part A.

## AA-LCR control experiments

These put the two scopes side by side on purpose. All with BF16 or RTN checkpoints and the same judge.

| Comparison | Setting | A | B | A - B [95% interval] |
|---|---|---|---|---|
| Routed-experts-only RTN vs BF16 | x16, presence penalty 1.5 | 68.00 | 69.69 | -1.69 [-4.25, +1.00], not separable |
| Routed-experts-only RTN vs X1-RTN | x16, presence penalty 1.5 | 68.00 | 58.56 | **+9.44** [+5.69, +13.25] |
| BF16, presence penalty 0 (x4) vs 1.5 (x16) | 400 vs 1,600 samples | 71.75 | 69.69 | +2.06 [-1.25, +5.25], not separable |
| X1-RTN, presence penalty 0 (x4) vs 1.5 (x16) | 400 vs 1,600 samples | 61.00 | 58.56 | +2.44 [-1.37, +6.12], not separable |

- Both RTN checkpoints use the same algorithm; X1 additionally quantizes attention and Gated DeltaNet. The 9.4-point
  difference therefore comes from quantizing attention and/or Gated DeltaNet, not from the experts. This agrees with
  the KL: 0.0207 for routed experts only against 0.0896 for X1-RTN.
- The sampling penalty does not change the picture: both checkpoints are about 2 points higher with penalty 0, inside
  the noise of the x4 runs (they can only show changes of about +-4 points or more).
- Open question: attention or Gated DeltaNet. Hypothesis, not tested: the Gated DeltaNet state is recurrent, so
  a quantization error written into it is carried through the whole 100k-token document, unlike the per-token error
  of a KV entry. A test needs two more RTN checkpoints (experts + full attention; experts + Gated DeltaNet), each run
  on AA-LCR x16.

## Cost (one MI355, after the engine has started)

| Step | Time |
|---|---|
| Quantize RTN | 1-2 min |
| Quantize GPTQ, routed experts or X1, pileval (262k positions) | 1.0 h |
| Quantize GPTQ, paper calibration (3.69M tokens, 902 rows of 4,096) | 3.5 h |
| Quantize GPTQ, A-small (786k positions, 1,536 rows of 512) | 3.0 h |
| Quantize GPTAQ / Qronos | 2.85 h each |
| KL reference (`gen` + `ref`) | 9.4 + 4.5 min, once |
| KL score per candidate | 3.7-4.1 min |
| Full32 greedy generation per candidate (300 prompts x 128 tokens) | 1.0-1.2 min |
| GPQA x16 (concurrency 64) | X1: 9.4-10.9 h; routed experts and BF16: GPQA + IFBench together 18.8-19.5 h (BF16 27.4 h) |
| AIME26 x32 (concurrency 64) | X1: 9.3-12.4 h |
| AA-LCR x16 (concurrency 128) | 1.8-5.4 h per checkpoint (a few runaway answers that write to the 81,920-token limit lengthen it) |
| MMMU-Pro standard x2 / vision x2 | 2.7-3.7 h / 3.5-4.2 h |
| SciCode x8 | 4.0-4.9 h (X1-RTN: 7.2 h, run as 1 + 7 rounds) |
| DeepSWE x1 | 7.7 h |

The December runs (AA-LCR, MMMU-Pro, SciCode, DeepSWE and the AA-LCR controls) took about 92 GPU-hours in total,
2026-12-01 15:24 to 2026-12-02 14:44 on up to eight GPUs. Calibration time grows with the number of rows more than
with the number of tokens.

## Not measured

- Routed-experts-only checkpoints: AIME26, MMMU-Pro, SciCode, DeepSWE; AA-LCR for LH, GPTQ, GPTAQ and Qronos.
- X1 checkpoints: IFBench (stopped for its cost); DeepSWE for all but RTN.
- Which part of X1 (attention or Gated DeltaNet) causes the AA-LCR drop.
