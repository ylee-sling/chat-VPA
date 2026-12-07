# chat-VPA

**Semi-autoregressive block discrete flow matching with autoregressive trajectory distillation.**

[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)
[![Weights: Hugging Face](https://img.shields.io/badge/Weights-Hugging%20Face-yellow.svg)](https://huggingface.co/ylee-sling/gemma-4-E2B-it-ko-qat-speculative)

Reference code of the preprint *Chat-VPA: Semi-Autoregressive Block Discrete Flow Matching with Autoregressive
Trajectory Distillation* (Yeonseok Lee, SLING AI Inc.; draft of 22 November 2026).

The paper asks whether one language model can commit a block of 16 or 32 tokens in 2 to 4 parallel passes: a
causal committed stream writes a key-value cache, a bidirectional active window reads it and is denoised with
the exact jump kernel of the mixture path, and the model is trained on the low-entropy rollouts of an
autoregressive teacher.

## Released weights (Hugging Face)

**[ylee-sling/gemma-4-E2B-it-ko-qat-speculative](https://huggingface.co/ylee-sling/gemma-4-E2B-it-ko-qat-speculative)**
holds the trained files of E2 Track 2, this repository's pre-registered experiment on branch `e2-qat`. They are two
speculative-decoding drafters for Gemma 4 E2B-it in Q4_0 with llama.cpp (`b13002`), trained quantisation-aware against
the 4-bit target they serve, and the Korean office-task fine-tune of that target for which the second drafter was
trained:

| File | What it is |
|---|---|
| `seq-T5.gguf` (70 MiB) | Drafter for Google's stock Q4_0 target (`gemma-4-E2B_q4_0-it.gguf`) |
| `seq2-T5.gguf` (70 MiB) | Drafter for `custom-Q4_0.gguf` |
| `custom-Q4_0.gguf` (3,194 MiB) | Gemma 4 E2B-it after a LoRA fine-tune on Korean office tasks, merged and quantised to Q4_0 |
| `e2_qat_bench.py`, `bench-prompts.jsonl`, `manifest.json` | The benchmark (Python's standard library only), its 128 prompts as token ids, the bundle's manifest |

Measured on one NVIDIA L4 with llama.cpp's CUDA build, greedy, 512 new tokens:

- `seq-T5.gguf` on Google's stock target at 2 drafted tokens per step decodes 1.478x [1.459, 1.499] the rate of the
  target alone on 336 sealed prompts. That matches Google's own QAT assistant without beating it (0.991 of its rate).
- `seq2-T5.gguf` on `custom-Q4_0.gguf` at 4 drafted tokens per step decodes 1.666x [1.560, 1.787] the rate of the
  target alone on 128 prompts, and 1.031 [1.001, 1.064] times Google's QAT assistant's rate at that assistant's best
  setting. The gain lies in the Korean office tasks (2.548x); on the IFEval prompts Google's assistant is faster.

**Not lossless:** in llama.cpp no drafted configuration, Google's own included, gave output token-identical to plain
decoding. The model card on Hugging Face has the caveats, the `llama-server` commands and how to run the benchmark
with Metal, CUDA or Vulkan builds. The pre-registration, every decision rule and every reading are in
[`docs/e2_qat.md`](https://github.com/ylee-sling/chat-VPA/blob/e2-qat/docs/e2_qat.md) on branch `e2-qat`
(Sections 4.8 to 6.15). The model files are under the Apache License 2.0 ([`MODEL_LICENSE`](MODEL_LICENSE)), like
the Gemma 4 models they derive from.

## Status

> [!IMPORTANT]
> **The first experiment, E0, is closed with a negative result** (branch `e0`, measured on one NVIDIA L4, 24 to
> 25 November 2026; [`docs/e0.md`](docs/e0.md), Section 10). Block-DFM on the frozen Gemma 4 E2B, with 16-token
> blocks in 4 passes and the exact kernel, reaches Pass@1 0.4% [0.0, 1.1] on MBPP validation against 23.8% for the
> autoregressive baseline (ratio 0.019 [0.000, 0.047]): the pre-registered hypothesis H1 clearly fails, and by
> the protocol's own rule the preprint's student model is not trained. The runs with 32-token blocks were not run
> (the author's decision of 25 November 2026). One seed, Python only, 450 samples per cell.
>
> **From E1 on the project asks another question** ([`docs/e1.md`](docs/e1.md), its pre-registration): can a
> drafter whose tokens the frozen `google/gemma-4-E2B-it` verifies exactly produce the model's own text faster
> than the model alone and than the drafter Google ships for it? Step 0, which trains nothing, is measured
> (26 November 2026; `docs/e1.md`, Section 10). Google's drafter decodes 1.43x faster than the model alone in
> PyTorch on one NVIDIA L4 in bfloat16, where its output is not token-identical to the model's own, and 1.42x in
> float32, where it is identical on all 50 prompts; 1.57x on the server's CPU (4 threads, float32, identical); and
> 1.05x in LiteRT-LM, Google's on-device runtime, on its CPU and GPU backends. Step 1 is registered and confirmed
> (27 November 2026; `docs/e1.md`, Section 11). Its first trained arm, A2 (Google's drafter distilled on the
> model's own greedy rollouts), is measured (28 November 2026; Section 11.11): exact in float32 wherever Google's is,
> it decodes 1.536x faster than the model alone in PyTorch on the L4 in float32 (Google's: 1.451x) and pays over
> Google's drafter clearly in every table, by 5.8% there and 8.9% in vLLM.
>
> **On IFEval**, the held-out workload of the protocol run (3 December 2026; `docs/e1.md`, Section 12.7), every
> drafter still keeps the model's text token for token in PyTorch in float32, and every one decodes faster than the
> model alone. But neither of ours beats Google's drafter there: A2, ahead on the development prompts, is slower
> than it on the L4 and in vLLM (0.942x and 0.989x its rate), and A3-0, a drafter that drafts a block in one call,
> ties it on the L4 in float32 (1.010x, undecided). All of these are measured on the server; none is a laptop's or a
> phone's number.

What exists today:

- **The predecessor's verified Stage 0 code,** imported from [text-VPA](https://github.com/ylee-sling/text-VPA)
  at commit `6f97346`: Gemma 4 E2B as a discrete flow-matching realizer on a frozen backbone (prompt prefill
  into a KV cache, canvas-only rank-64 adapters, a trainable mask embedding, zero-initialised (t, h)
  modulation, the AR shift), the whole-canvas sampler with the exact jump kernel, the autoregressive baseline
  (the released model's own `generate`), one truncation rule for both decoders, the Pass@k harness, the paired
  bootstrap report and the failure analysis. [`docs/provenance.md`](docs/provenance.md) lists what was kept,
  what was changed and what was dropped.
- **Its tests:** 103 imported tests and 2 guards of the import pass on CPU with Python 3.12 and 3.13; among
  them, the realizer reproduces transformers' `Gemma4ForCausalLM` under causal masks on a tiny random model.
- **On branch `e0`, the Block-DFM core, E0's pipeline and E1's Step 0** (not on `main` yet). The core: the staircase, fused and window masks; the fused
  commit; the block sampler with the exact kernel, the prefix-growing and the confidence orders and a pass
  audit; the staircase training pass and the block loss; batched autoregressive rollouts as training targets.
  Its tests check the masks against an explicit loop over the preprint's Eq. 5, the training pass against the
  sampling passes and against transformers' own Gemma 4 under that mask, the cache against the frozen
  backbone's, one block spanning the canvas against the whole-canvas sampler, and a causal window against
  `generate`. These tests verify the implementation, not the method.

The numbers that motivated the design are measurements of the predecessor (text-VPA's `docs/stage0.md` and
`docs/stage1.md`); E0's are this code's.

## Next

**E1, Step 1** ([`docs/e1.md`](docs/e1.md), Section 11, confirmed by the author on 27 November 2026). First a check of
LiteRT-LM's GPU backend, whose speculative decoding did not keep the model's text in Step 0 (`bash
scripts/ncp/e1_p2.sh`, run: undecided) and timing runs (`bash scripts/ncp/e1_step1.sh`, run); then, in one run (`bash
scripts/ncp/e1_step1.sh a2`, run), the model's own greedy rollouts on English prompts and the first trained arm by
Step 0's rules, A2: Google's drafter distilled on those rollouts, measured beside it. Now A3, a drafter that decides
one latent code per block and drafts the block in one call. Its control A3-0 is trained: it accepts fewer tokens per
cycle than Google's drafter and A2, and pays for one drafter call instead of several (Section 11.14). Beside it P3
read LiteRT-LM's model file (`bash scripts/ncp/e1_p3.sh`): its drafter is a relative of Google's Transformers drafter,
not that drafter quantised, and a drafter's weights can be written into a copy of the file in place (`route`). The
author's queue of 29 November (`bash scripts/ncp/e1_queue.sh`) then measured three things (Section 11.15). In
LiteRT-LM the copies are exact and are what the engine runs, but they draft nothing that verification accepts (1.01
and 1.00 tokens per round against 2.06 for Google's own drafter). A test of the route on Google's own drafter (`bash
scripts/ncp/e1_diagnose.sh`, Section 11.16) found the route sound in both directions, so the copies fail for what
float-trained weights meet in that file. Counted in PyTorch (Section 11.17), the copies' 4-bit weights cost A1 and
A2 about a third of their accepted drafts and 8-bit inputs quantised per vector about 1%: neither explains drafting
nothing. The file itself quantises the inputs and outputs of 22 of its 23 matrices with ranges fixed for Google's
drafter, and A1's input projection is 7 to 11 times larger than the file's. Counted with those ranges, A1 and A2
draft nothing; with ranges of their own they keep about two thirds of their accepted drafts, and their copies
written with them do draft in LiteRT-LM (`QUEUE="static b1" bash scripts/ncp/e1_queue.sh`, Section 11.18). Yet the
copies accept about a tenth of what Google's drafter accepts there, where the simulation predicts two thirds, while
Google's drafter accepts more in the engine than simulated. A difference between the two runtimes' loops is the lead
candidate: LiteRT-LM runs the drafter with its query one position before where Transformers runs it. The diagnosis
ran (`bash scripts/ncp/e1_gap.sh`) and rules that out. By the engine's own counters, Google's drafter accepts 1.074
drafts per round, and our copies 0.115 and 0.123 (measured). That is a quarter of what the fullest simulation
predicts for them, while Google's drafter does half as much again as predicted. On this evidence a drafter must be
trained against the deployed, quantised target; the attribution is by elimination, not by a test, and this part of
E1 is closed (Section 11.21). A3-0 at 6
drafts decodes 1.62x the model alone in PyTorch on the L4 in float32, token for token the model's text, ahead of
Google's drafter (1.45x) and A2 (1.54x) there, and it leads in bfloat16 on the L4 as well (1.61x, not token-identical);
on the server's CPU A2 is faster (1.70x against 1.61x). At the same draft length A3-0 accepts fewer tokens than
either, and it wins on the cost of a cycle (one drafter call), which is a property of that runtime. A3-oracle, the
same drafter given the true block's code, accepts fewer tokens than A3-0, so by its registered gate A3 is not
trained. B1, E0's Block-DFM as a drafter the model verifies, which Step 0's bridge admitted (E0's checkpoints,
unchanged, yield 2.6 tokens per backbone pass on MBPP code), is trained on the chat rollouts. Its count clears the
gate that the author set for timing it: 2.943 [2.860, 3.037] tokens per cycle at 16 tokens a block, against 2.3
(counted). That is below the 3.5 and 3.7 it would need to match A2 and A3-0 (predicted). In its decoding loop,
on the target's own weights, B1 is exact and decodes 1.069 times the model alone, but only 0.737 of the rate of
Google's drafter (measured; Section 11.21): its cycle costs a pass of the whole backbone. The protocol run on IFEval,
as a workload and a check of exactness (`docs/e1.md`, Section 12; `bash scripts/ncp/e1_protocol.sh`), ran on 2 and 3
December 2026 and is read (Section 12.7). In PyTorch in float32 every drafter gives the model's own text on all 541
prompts on the L4 (and the CPU's 55), and every drafter decodes faster than the model alone in every table. The
trained drafters' lead does not hold there: on the L4 in float32 A2 decodes 1.27x the model alone, behind Google's
drafter (1.35x), and A3-0 ties it (1.36x); Google's drafter in vLLM is the fastest arm, 1.78x (all measured). Nothing
registered is left for the server's GPU (`bash scripts/ncp/e1_backup.sh` packs what the runs leave there). Before any
product claim the LiteRT-LM measurement runs on a physical laptop. Step 0 itself (`bash scripts/ncp/e1_setup.sh`, then
`bash scripts/ncp/e1_step0.sh`) measured the model alone and with Google's drafter in PyTorch, LiteRT-LM and vLLM, the
ceiling that the cost of a pass sets for any drafter, and E0's checkpoints as verified block drafters.

E0's record: its pre-registration, the checks before the run, the decisions and the result are in
[`docs/e0.md`](docs/e0.md). What the preprint draft is known to get wrong is listed in
[`docs/preprint-corrections.md`](docs/preprint-corrections.md).

## Install and test

Python 3.12 or later. Install PyTorch for your backend first, then:

```bash
pip install -r requirements-dev.txt
python -m pytest          # about a minute on a CPU; nothing is downloaded
ruff check .
```

The tests build a tiny random Gemma 4 with every feature of E2B the code relies on (local and global blocks,
a sliding window, per-layer embeddings, shared keys and values in the upper blocks, the final logit soft cap).

## Layout

| Path | Contents |
|---|---|
| `chat_vpa/backbone.py` | `Stage0Realizer`: the frozen backbone's prefill and the adapted canvas pass |
| `chat_vpa/flow.py` | mixture path, exact jump kernel, (t, h) features |
| `chat_vpa/data.py` | prompt formats, corpus stream, canvases, whole-canvas training states |
| `chat_vpa/canvas_sampler.py` | K parallel steps over one whole canvas |
| `chat_vpa/autoregressive.py`, `postprocess.py` | the baseline decoder; one truncation rule for both decoders |
| `chat_vpa/train.py`, `evaluate.py`, `report.py`, `analyze.py`, `preflight.py` | command lines |
| `chat_vpa/evaluation/` | resource-limited execution, unbiased Pass@k, HumanEval and MBPP tasks |
| `scripts/ncp/` | scripts for the project's GPU server |
| `docs/` | provenance; decisions and pre-registrations are recorded here before a run |

Generated programs are executed by the Pass@k harness in resource-limited processes. That is isolation, not a
security sandbox: run evaluations on a machine you can discard.

## Citation

See [`CITATION.cff`](CITATION.cff). The predecessor: Yeonseok Lee, *Text-VPA: Adapting Vision-Predictor-Action
to Few-Step Non-Autoregressive Code Generation via Flow Matching*, preprint, SLING AI Inc., 2026 (version of
17 November 2026).

## License

The code is GPL-3.0-only ([`LICENSE`](LICENSE)). Copyright (C) 2026 SLING AI Inc.

The model files released on Hugging Face (`seq-T5.gguf`, `seq2-T5.gguf`, `custom-Q4_0.gguf`) are under the Apache
License 2.0 ([`MODEL_LICENSE`](MODEL_LICENSE)), as are the Gemma 4 models they derive from. The benchmark released
beside them, `e2_qat_bench.py`, is part of the code and GPL-3.0-only.
