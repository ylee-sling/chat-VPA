# chat-VPA: reference code of the Chat-VPA preprint

Implementation of *Chat-VPA: Semi-Autoregressive Block Discrete Flow Matching with Autoregressive Trajectory
Distillation* (Yeonseok Lee, SLING AI Inc.; draft of 22 November 2026, `preprint_261122_chat_vpa.pdf`, kept in
the author's project files and not in this repository). **The preprint is the ground truth** for every formula
and for the design of each experiment. If the code and the preprint disagree, the preprint wins, except where a
decision recorded in `docs/` or in the list at the end of this file says otherwise. Read the relevant section
before changing any math, and cite the equation in a comment. `docs/preprint-corrections.md` lists what the draft
is known to get wrong (the "two tokens per pass" reading of K = 128, the finished latent oracle, two points of
Table 5): do not repeat those statements, and do not edit the preprint unasked.

**Status: E0 is closed at B = 16 with a negative result. E1's Step 0 (confirmed by the author, C1 to C11 and R1 to
R5, 25 November 2026) ran on the server on 26 November 2026 and is read by its rules (`docs/e1.md`, Section 10):
Google's drafter pays clearly in PyTorch on the L4 (1.43x at G = 2 in bfloat16, where it is not token-identical;
1.42x at G = 4 in float32, exact on its sample) and on the CPU (1.57x at G = 2, exact), gains 5% in LiteRT-LM, and
vLLM's table is not read for R2 (its drift check excluded 1); R4 names A2 as Step 1's first trained arm and R5
admits B1. Step 1 is registered and confirmed by the author (27 November 2026; `docs/e1.md`, Section 11). P2 ran
(LiteRT-LM's GPU exactness: undecided, 4 near ties and 4 far of 77 partings) and so did the timing runs (Section
11.8); he confirmed the budgets and chose the accepted-prefix arms beside the registered ones (S9 amended, R9) and
the cluster term for A3-0. A2's run finished on 28 November 2026 (Section 11.11): A2 is exact wherever A1 is
(float32), accepts more at every G (R6), and pays over A1 clearly in all four tables (R7: 1.058x in PyTorch on the
L4 in float32, where it decodes 1.536x the model alone at G = 4; 1.089x in vLLM). A3-0 (A3 is the author's
block-latent drafter, Section 6.1, with the 2026 prior work in 6.2; slot input `add`, the author's choice, Section
11.12) finished on 29 November 2026 (Section 11.14): it accepts fewer tokens per cycle than A1 and A2 at every G
(1.984 at G = 8 against 2.290 and 2.524, counted), but stands above its float32 bars (tau* = 1.816 against A1,
1.922 against A2), because it pays for one drafter call per cycle; its speed is predicted, not measured. P3's
inspection and route (a) ran on Google's LiteRT-LM file: its drafter is a relative of A1 (cosines 0.69 to 0.93,
other sizes and norms), the builder's repack is not byte-identical, and A1's and A2's weights can be written into a
copy in place (Sections 11.7, 11.13, 11.14). Built (Sections 11.13, 11.14): A3-oracle, A3, A3's decoding loop and
readings (`a3-measure`, `a3-oracle`, `a3-predict`); route (a) with the layer scalars, the 4-bit rule and the
control; the engine test with its rules E1 to E4. The author decided on 29 November 2026: the oracle gate at G = B
= 8, A3's budget of 12,500 steps of 16, and the order engine test, `a3-measure`, `a3-oracle`
(`bash scripts/ncp/e1_p3.sh route`, then `bash scripts/ncp/e1_queue.sh`). The queue finished on 30 November 2026
and is read by those rules (Section 11.15). In LiteRT-LM on the CPU A1's and A2's copies are exact and are what the
engine runs (E1, E2), and they accept as little as the control (1.01 and 1.00 tokens per round against 2.06 for
Google's own drafter), so E3 is not resolved: the copies draft nothing, and why is not known. A3-0 at G = 6 decodes
1.622x the model alone in PyTorch on the L4 in float32, exact, and pays clearly over A1 and A2 at their best G
there: a result of that runtime, where a drafter call is dear. A3-oracle accepts fewer tokens per cycle than A3-0
(-0.061 [-0.083, -0.039] at G = 8: more in slots 2 to 8, fewer in slot 1), so by 6.1's gate A3 is not trained.
Built for the diagnosis (11.15, rules S1 to S3 written before it runs): Google's own LiteRT drafter read out by the
mapping and written back as the same function in other numbers (`sym`) and with noise (`noise`), and as a
Transformers directory counted on the float target (`bash scripts/ncp/e1_diagnose.sh`). It ran on 30 November 2026
(Section 11.16): S1 holds (0.943 [0.936, 0.952] of Google's file: the route keeps Google's drafter) and S3 holds
(the LiteRT drafter counts 1.656 tokens per cycle at G = 4 on the float target), and noise of 0.19 on its 4-bit
weights still leaves 1.90 tokens per round. The route is sound both ways; A1's and A2's copies fail for what they
meet in the file. On the CPU LiteRT's XNNPACK delegate runs a quantised matrix on a float input with that input in
8 bits, one range per vector (*reported* by its source). The author decided on 30 November 2026: B1 by option (b),
trained as registered and counted first, its decoding loop and wall-clock only if the count reaches 2.3 tokens per
cycle (S14 amended); A3-0 measured in the bfloat16 and CPU tables too; the protocol run's registration drafted next
with A1, A2 and A3-0 in PyTorch and A1 and A2 in vLLM. The copies read back and A3-0's two tables ran on 30
November 2026 (`QUEUE="held tables"`; Section 11.17). S4 and S5 hold: the copies' weights cost A1 and A2 a third of
their accepted drafts (0.682 [0.660, 0.703] and 0.643 [0.617, 0.667] kept), and 8-bit inputs quantised per vector
about 1%. This does not isolate Q3: 22 of the drafter's 23 quantised matrices take inputs quantised by the graph's
own QUANTIZE operators with static ranges set for Google's drafter, which S5 did not simulate, and A1's input
projection is 7 to 11 times the file's (Q4). A3-0 is the fastest drafted arm in bfloat16 on the L4 (1.613 [1.579,
1.651] at G = 6, not token-identical); on the CPU A2 at G = 2 is (1.697 [1.611, 1.792]), and A3-0 costs clearly
against it. The author confirmed B1's gate on the count's point value. Built (11.17): the file's activation ranges
(`e1_p3.sh ranges`), each drafter's own calibrated, every drafter counted with both (rules V1, V2), and calibrated
copies for the engine if V1 and V2 call for them (V3); B1's trainer on the chat rollouts and its count, with a time
guard at 35 hours (`QUEUE="static b1" bash scripts/ncp/e1_queue.sh` runs both; the author started it on 30
November 2026 with `B1_MAX_HOURS=45`). The protocol run's registration (`docs/e1.md`, Section 12) is confirmed by
the author (30 November 2026, 23:24 KST: 1,024 new tokens, every tenth prompt on the CPU, LiteRT-LM left out, the
accepted-prefix arms in the L4 float32 table) and frozen; its tools are built (`chat_vpa/e1_ifeval.py`,
`bash scripts/ncp/e1_protocol.sh`), and nothing of IFEval is read before it runs. The queue's static part ran and is
read (1 December 2026; Section 11.18): the control holds, the file's ranges erase A1 and A2 (V1), their own keep
0.648 and 0.652 of their accepted drafts (V2), and the calibrated copies draft in the engine, exactly (V3: 1.12
tokens per round), yet accept about a tenth of Google's drafter's drafts where the simulation predicts two thirds,
while Google's drafter accepts more in the engine than simulated. Its diagnosis is registered and built (rules W1 to
W4, `bash scripts/ncp/e1_gap.sh`): the lead candidate, Q5, is the drafter's query position, which LiteRT-LM 0.20.0
puts at q - 1 and Transformers at q (*reported* by their sources), with a fold of the query projections as the
repair. B1 finished (2 December 2026; Section 11.19): its count clears S14's gate (2.943 [2.860, 3.037] tokens per
cycle at B = 16, K = 1, counted), below the bars of A2 (3.5) and A3-0 (3.7); its held-out L_DFM was lowest at step
5,000 while its accuracy rose to the end, and the final checkpoint stands. Its decoding loop is built (B1 on a view
of the target's own weights, its cache from the target's after the prefill, one fused pass a cycle) and R8's table
is registered (`bash scripts/ncp/e1_step1.sh b1-measure`, about 3 hours, predicted; R8 predicted at about 0.90 by
11.15's model, which flatters B1). The diagnosis ran on 2 December 2026 and is read (Sections 11.20, 11.21).
Q5 is ruled out, and the cache's 8 bits cost every drafter 8 to 17% (counted). The registered accounting missed
LiteRT-LM's rollback of a last round's surplus tokens (`tasks.cc`, *reported*); the re-read by T = n + R + A - D
identified every engine and, by the author's decision, replaces "not read". W1 holds: the engine's own counters
confirm the speed reading, with Google's drafter at 1.074 accepted drafts per round and the copies at 0.115 and
0.123 (*measured*). W2c: the simulation reproduces Google's drafter within 1.5 (1.47) but not the copies (0.25 and
0.27). The author closed P3 (2 December 2026): the rest is attributed to the LiteRT target's states (Q3) by
elimination, and the fix is deferred to a deployed-target QAT arm in the mobile stage. R8 is measured (Section
11.21): every arm of B1's table is exact; B1 at G = 8 decodes 1.069 [1.038, 1.104] times the model alone but 0.737
[0.727, 0.747] of A1's rate (it costs clearly), its cycle 2.74 steps of the model alone against A1's 1.29. Section
12 stays frozen without B1. The protocol run (launched on 2 December 2026, 14:32 KST) finished and is read by X1
to X5 with no deviation (3 December 2026; Section 12.7). In float32 every arm is exact on IFEval (541 prompts on
the L4, 55 on the CPU), and every drafter pays over the model alone in every table (the fastest: A1 in vLLM, 1.778
[1.745, 1.813]). The development ranking does not carry over: A2 costs clearly against A1 on the L4 and in vLLM
(0.942, 0.931, 0.989) and is undecided on the CPU; A3-0 is undecided against A1 on the L4 in float32 (1.010 [0.999,
1.019]), pays in bfloat16 (1.026) and costs on the CPU (0.942). A cycle costs what it cost in development; the
trained drafters lost more of their accepted tokens (11 to 21% against A1's 5 to 13%, computed). Nothing
registered is left for the server's GPU, and `bash scripts/ncp/e1_backup.sh` packs the runs to copy off. Next: P1
(the laptop) and the mobile stage's registration.**
**E2 Track 2 (branch `e2-qat`, from `e0` at `c70a49d`; `docs/e2_qat.md` is its ground truth, and the project notes
`claude/e2-track1-closed-2026-12-05.md` and `claude/e2-track2-kickoff-2026-12-05.md` its context).** A one-pass parallel
drafter with QAT on an open quantised runtime. The author confirmed T1 to T9 on 5 December 2026 (10:34 KST): llama.cpp
`b13002` (`e339c7d`), Google's QAT Q4_0 file of Gemma 4 E2B with its matched and float assistants, the drafter's token
table in Q4_0 and the rest in F16 (T5), a 45/45/10 English, Korean and format-directive mix, IFEval and IFEval-Ko for
development, No Robots and KITE / KoMT-Bench sealed. Stage 0 (no training) ran on the server on 5 December 2026 with
llama.cpp compiled with CUDA 13.0 for the L4 (8 minutes) and is read (`docs/e2_qat.md`, 4.8): **go, not lossless.**
K0-1 holds; K0-2 holds on the L4 (Google's matched drafter at T5: 1.398x at G = 2, ratio 1.073, *measured*) and not on
the CPU (best ratio 1.728: 0.868x); **K0-3 does not hold** on either device (no drafted configuration is
token-identical to the plain run, whose reverse-order repeat matched 64 of 64), so every speed-up of the track is
labelled not lossless; K0-4 holds (the mirror over the engine 1.005 for both T5 drafters at G = 4, 0.996 to 1.039
over every G and input mode); **Q3 is big** (the float assistant keeps 0.760 of the matched one's accepted drafts per
cycle at G = 4; English 0.800, Korean 0.729). Stage 1 ran on the server (`0f0e825`) and is read (`docs/e2_qat.md`,
5.10; U1 to U5 confirmed as written by the author on 6 December 2026): Google's **float** assistant trained for 2.6 h
on the engine's own 9,273 bilingual rollouts against the bfloat16 mirror at T5's fake quantisation (start and export
exact) as a sequential arm raises its accepted drafts per step by 1.242x [1.186, 1.297] (U1) and recovers 0.766 of
Q3's gap (Korean 0.917; U2), but does not match Google's QAT assistant (0.944) and decodes 1.365x plain on the L4
against Google's 1.403x (both at G = 2, *measured*); its export matches the mirror (1.006). **Go for Stage 2; T4 is not
met** (the one-pass arm's prediction over the sequential arm's measurement 0.938 on the L4, 0.967 on the CPU), and the
author **closed the one-pass patch (T4, T9)**. Stage 2 is registered (Section 6, 6 December 2026) and ran on the
server once (6.11): Arm B stopped at B0 on `per_layer_model_proj`, which `llama-quantize` never converts and so kept
in BF16 where Google's file holds F16 (now cast in place: `retype_halves`, D26; every Q4_0 block and every shape
matched), and Arm A ran on the dry run's stand-ins of KITE and KoMT-Bench, which the first dry run had written into
the real `runs/assets` (void; fixed, D27; Arm A runs again on the real sets after Arm B, D28, a deviation). Stage 2
finished on the server (on `116f8a4`) and is read (6.12 to 6.14). **Arm A is final** (Stage 1's arm at G = 2 on 336
sealed prompts 1.478x [1.459, 1.499] over plain decoding, 0.991 of Google's QAT assistant's rate and 0.981 of its
accepted drafts, 1.175 of the float assistant's: SA1 and SA3 hold, SA2 matches without beating). **Arm B is go:** F
held by the author's amendment of F1 (D29, made after reading the first responses: a deviation; the office tasks'
content 0.672 against the stock file's 0.422), while the house format did not survive the quantisation (0.016; the Q4_0
file keeps 0.402 of the LoRA update, `survival`); `seq2` at G = 4 decodes 1.666x [1.560, 1.787] plain decoding of the
custom file (B1) and 1.031 [1.001, 1.064] of Google's QAT assistant's rate at its G = 3 (B2; 1.082 of its accepted
drafts per step at G = 4), and its export matches the mirror (B3: 1.004). The gain lies in the office tasks (2.548x
against Google's 2.038x); on the IFEval development prompts Google's assistant stays faster (*measured* on the L4; not
lossless). The bundle for P1 is complete. The trained files are public at
https://huggingface.co/ylee-sling/gemma-4-E2B-it-ko-qat-speculative (6.15), linked from `README.md`: their model card
`docs/e2_qat_hf_readme.md` is live there as `README.md` (Hugging Face commit
`ce52abddd4388820822c70278264ec6b78c32f2b`), and they are under the Apache License 2.0 (the author's decision of
7 December 2026; the text is `MODEL_LICENSE`; the code stays GPL-3.0-only). Next: P1 on the author's machines. The
design:
**Arm B**, a custom target (Google's QAT float checkpoint after a LoRA
SFT on generated Korean office tasks in house formats and replayed rollouts, 1 h, merged, Q4_0 at the stock file's
types; B0), its format gate F, its rollouts (1.5 h, stop below 3,000), Stage 1's sequential arm continued on them
(`seq2`, 2.5 h, step 0 Stage 1's export bit for bit) and exported, the L4's cells against plain decoding, Google's
QAT assistant and the float assistant (B1 to B4); **Arm A**, Stage 1's arm once on the sealed sets (No Robots, KITE,
KoMT-Bench; SA1 to SA4); the bundle for the author's MacBook (Metal) and GPU PCs (P1); no CPU cells; about 8.5 h
(*predicted*): `bash scripts/ncp/e2_qat_stage2.sh dry`, then the script alone (tmux `e2-qat2`), then `show`. `e0` and
`e2-dflash` (`fc8303a`) are not touched from this branch.**
E1 leaves the preprint's protocol by the author's decision of 25 November 2026: drafting that the frozen
`google/gemma-4-E2B-it` verifies exactly, measured against Google's own drafter for it; for E1, `docs/e1.md` holds
where it and the preprint disagree. The code on `main` is text-VPA's verified Stage 0 code (`docs/provenance.md`).
The first experiment is E0 (preprint Sec. 6.2), developed on branch `e0`: the Block-DFM core, its tests, the rollout
generator and the checks for the L4 exist, and the checks have run (the port is exact: `docs/e0.md`, Section 2.4).
The author has confirmed all of `docs/e0.md` (C1 to C12, 23 November 2026); it is frozen, and a later change is a
deviation recorded in its Section 9. The rollout writer, the E0 trainer, the evaluation script and the report exist
and are tested on the CPU with the tiny model. The writer has run on the L4 and E0's training data is written
(`docs/e0.md`, Section 4). T16 and R16 are trained and evaluated: H1 clearly fails (Pass@1 0.4% [0.0, 1.1] at (16,
4), 1.9% of the AR baseline), arm R is at the floor, and by Section 5.4 the preprint's student is not trained
(`docs/e0.md`, Section 10). By the author's decision of 25 November 2026 the B = 32 runs are not run (Section 9).

## Layout

| Path | Preprint | Contents |
|---|---|---|
| `chat_vpa/backbone.py` | Sec. 3.2 | `Stage0Realizer` on Gemma 4 E2B: `prefill` (the frozen backbone on the prompt, KV-storing blocks only, into a `PrefixCache`), `canvas_hidden` (canvas rows with canvas-only LoRA, the mask embedding, zero-initialised (t, h) modulation, the AR shift with a clamped anchor), `logits`, `weighted_nll` |
| `chat_vpa/flow.py` | Sec. 3.1, Eqs. 3-4, Lemma 1 | `KappaSchedule`, `mixture_path_sample`, `uniform_time_grid`, the jump kernel (`tilted_jump_kernel`, `kernel_distribution`, `sample_jump`), `timestep_embedding` |
| `chat_vpa/data.py` | Sec. 6.2 | prompt formats `complete` and `write`, `CorpusStream`, canvases, whole-canvas training states |
| `chat_vpa/canvas_sampler.py` | Sec. 3.1 with M = 1 | text-VPA's whole-canvas sampler (`realize`): exact kernel, confidence and left-to-right orders; the B = N reference of the block sampler |
| `chat_vpa/autoregressive.py` | Sec. 6.2 | the AR baseline: the released model's own `generate` |
| `chat_vpa/postprocess.py` | Sec. 6.2 | one truncation rule for both decoders |
| `chat_vpa/train.py` | | text-VPA's Stage 0 trainer and its hooks |
| `chat_vpa/evaluate.py`, `report.py`, `analyze.py`, `preflight.py` | Sec. 6.2 | Pass@k of either decoder; paired bootstrap over problems; outcomes and the def-line check; checkpoint, tokenizer and data against what the code assumes |
| `chat_vpa/runtime.py`, `device.py` | | checkpoints (`chat-vpa/1`, reads `text-vpa/1`), metric logging, backend selection |
| `chat_vpa/evaluation/` | Sec. 6.2 | resource-limited execution (isolation, not a security sandbox), unbiased Pass@k, HumanEval and MBPP tasks |
| `chat_vpa/block_masks.py` | Sec. 3.3 Eq. 5, Sec. 3.5 | `staircase_masks` (window rows of a training pass), `fused_masks` (commit and window rows of a sampling pass), `window_positions` |
| `chat_vpa/block_dfm.py` | Secs. 3.2-3.5, Props. 1-2 | `BlockDFM` (the realizer inside block windows, the frozen backbone on everything committed): `prefill`, `fused_pass`, `window_pass`, `commit_pass`, `training_hidden`, registers; `BlockCache`; `PassAudit` |
| `chat_vpa/block_data.py` | Sec. 3.3, Eq. 11, Sec. 4.3 | `collate_blocks` (`require_eos=False`: B1's chat canvases), `block_training_state` (per-block K, t, prefix-shaped or independent reveals, seam and filling weights), `right_open` (O_t) |
| `chat_vpa/block_objective.py` | Eq. 12 | `dfm_loss` (L_DFM); L_Block-KD, L_Boundary, L_Step, L_Plan are not built |
| `chat_vpa/block_sampler.py` | Algorithm 1, Prop. 3 | `sample_blocks`: fused commit, exact kernel / prefix / confidence orders, early exit, stopping, passes per block (K-bar), the audit |
| `chat_vpa/block_evaluate.py`, `compare_samples.py` | Sec. 6.2 | Pass@k of the block sampler in `evaluate.py`'s format (Stage 0 and E0 checkpoints), the cache spot check; sample-by-sample comparison of two evaluations |
| `chat_vpa/rollouts.py`, `rollout_throughput.py` | Sec. 4.1, Cor. 1, Sec. 6.2 | batched AR rollouts of the frozen backbone as training targets; the entropy of the decoding distribution along a target; the throughput measurement (`--kind` for one prompt format; writes `rollouts.jsonl`) |
| `chat_vpa/inspect_rollouts.py` | | how the rollouts of a throughput run ended: for `write` prompts, where the named function ends and what follows it (a diagnostic for C6; changes no rule) |
| `chat_vpa/rollout_writer.py` | Sec. 6.2 | E0's data (C6): the validation set and the kept training set, stratified by format, each example with its reference and one rollout; resumable chunks, halving the batch on out-of-memory; the summary of `docs/e0.md` Section 7 (kept shares, stops, lengths, entropy) |
| `chat_vpa/e0_report.py` | Secs. 6.2, 6.4 | E0's report: the table of `docs/e0.md` Section 6 with paired-bootstrap intervals, H1, H2 (C10), H3 and the reading of a failed H1 (C11), Section 7's tables, and the deviations of any configuration from what Section 5 and C8 fix |
| `chat_vpa/train_e0.py` | Secs. 3.3, 6.2, Eq. 12 | E0's trainer: text-VPA's Stage 0 loop with `collate_blocks`, `block_training_state` and `dfm_loss` behind its hooks; `RolloutData`, `EpochStream`; held-out L_DFM on both targets; checkpoints of stage `e0` (registers, the data's fingerprint), read by `block_evaluate` |
| `scripts/ncp/` | | `env.sh` (the server's rules in one place), `stage0_sweep.sh` (the predecessor's sweep through the ported code), `rollout_throughput.sh` (`inspect` runs `inspect_rollouts.py` on its output), `port_check.sh` (the port against text-VPA's samples), `block_check.sh` (pass audit, cache check and seconds per block on the real weights; not a result), `first_checks.sh` (the three in one tmux session; `show` prints what the author pastes back), `e0_data.sh` (`check`: batch 128 against 256; then the data), `e0_train.sh` (one run of T16, R16, T32, R32; `STOP_AT=100` for the timing), `e0_eval.sh` (a run's final checkpoint, 6 configurations; `report`), `e0_all.sh` (the four runs in C12's order: train, evaluate, report) |
| `chat_vpa/e1_common.py`, `e1_prompts.py` | | E1's Step 0 (`docs/e1.md`, Section 3; not in the preprint): the released E2B-it for text, the chat prompt (one user turn, thinking off), the record of where a number was measured (torch imported lazily: `e1_litert.py` runs without it); the development prompts (the first qualifying first turns of UltraChat-200K `test_sft`) |
| `chat_vpa/e1_decode.py` | | Step 0 in Transformers: greedy `generate` alone (`ar`), with Google's drafter (`mtp:G`) and with prompt lookup (`lookup:G`); passes counted with hooks; decode and end-to-end tok/s, tokens per cycle, exactness against `ar`, paired-bootstrap speed-ups; `--profile`. Step 1: drafters by label (`--drafter a2=PATH`, arms `a2:G`) and arms whose drafter sees only the accepted prefix's keys (`a2:G:clean`); A3's one-pass loop (`a30`, `a3`: one drafter call per cycle, the predictor before it); B1's loop (`--drafter b1=RUN`, arms `b1:G`: `BlockCandidates`, the target's passes asked for no hidden states) |
| `chat_vpa/e1_ceiling.py` | | the time of one target pass over n positions, the ceiling n t(1) / t(n), the predicted speed-up of a free drafter at acceptance alpha; where a pass over n tokens and n passes choose different tokens |
| `chat_vpa/e1_bridge.py` | | E0's checkpoints as block drafters under greedy verification along the backbone's greedy continuation: accepted tokens per cycle, tokens per backbone pass (passes counted, not timed); the committed-stream check |
| `chat_vpa/e1_litert.py` | | Step 0 in LiteRT-LM (its own environment, no torch): speculative decoding off, on, adaptive at lenience 0; a mode that cannot start is recorded and the others are measured |
| `chat_vpa/e1_vllm.py` | | Step 0 in vLLM (its own environment): `run` one arm (`off` or `mtp:G`, Google's drafter through vLLM's Gemma 4 MTP path) per engine and process, `summarize` the arms against `off-1` (with `off-2` as the drift check), `smoke` for the preflight |
| `chat_vpa/e1_preflight.py`, `e1_report.py` | | the downloaded target and drafter against what Step 0 assumes, with a smoke decode; Step 0's tables as they stand (reads no rule) |
| `scripts/ncp/e1_setup.sh`, `e1_step0.sh` | | E1's downloads, the three environments and the preflight (`show` prints what the author pastes back); Step 0's five parts in tmux (bridge, ceiling, decode, litert, vllm), each skipped once done (`show`: the tables) |
| `chat_vpa/e1_p2.py`, `scripts/ncp/e1_p2.sh` | | Step 1's P2 (`docs/e1.md`, Section 11.7): `run`, one LiteRT-LM engine of one mode per process (LiteRT-LM's environment, no torch); `read`, the texts of the runs compared, the first token at which two responses part scored by the target in float32, the registered rule applied; the script runs off-a, on-a, off-b, on-b in tmux (`show`: the reading) |
| `chat_vpa/e1_rollouts.py` | | Step 1's data (`docs/e1.md`, Section 11.3): the qualifying `train_sft` first turns by number; the target's own greedy rollouts, batched in bfloat16, in resumable chunks (the batch halved on out-of-memory); the training prompts that are development prompts, counted; `summary` with the measured rate |
| `chat_vpa/e1_train.py` | | Step 1's A2 and A3 (Sections 11.4, 11.5, 11.12, 11.13): the frozen target's pass without gradients; Google's drafter unrolled over 4 depths on the accepted path (A2) or called once over 8 slots (A3-0 with a learned code, `slot_input` replace or add; A3-oracle with the true block's code from an encoder and an EMA codebook; A3 with a one-layer predictor's code, the rest frozen), with the keys of Transformers' first cycle; token and cluster cross-entropy over the vocabulary in chunks; held-out curves (`choice_hits`); `RUN/final` as a `Gemma4AssistantForCausalLM` directory (A3: and `realiser.pt`, `load_realiser`); `--stop-at` for the timing |
| `chat_vpa/e1_readings.py` | | Step 1's readings (Section 11.4): R1, R2, R6, R7, R9 over a PyTorch decode table's records; S11, R1, R2, R7 over vLLM's; `best` gives a drafter's best G for the next table; `breakeven`, A3's bar of Section 6.1 from a table and the ceiling of the same runtime and precision (the call time fitted as Section 10.3 did); `one-pass`, an A3 table read by R1 and by R2's and R7's rules against A1 and A2 (11.13); `b1`, B1's table: R1, R2's rule, R8 against A1, the rest described, the count beside (11.19) |
| `chat_vpa/e1_count.py` | | Step 1's counts (Sections 6.1, 11.12, 11.13): tokens per cycle of sequential drafters and A3 realisers along a decode table's own greedy continuations of the development prompts, with the accepted prefix's keys; differences with paired bootstraps; `--gate`, the oracle gate (A3-oracle against A3-0) with tau* beside it; every count a second time with each draft the best token over the whole vocabulary (what the LiteRT graph drafts), the only counts reported for a drafter read out of a LiteRT file (Section 11.15); `--engine LABEL` counts a drafter again with the input of each of its quantised matrices in 8 bits (`qd8`, XNNPACK's dynamic quantisation of a float input; Section 11.16), `--pairs` names the comparisons, and each gives the share of accepted drafts kept; `--static LABEL=NAME:PATH` counts a drafter again with every static activation of a ranges file (`e1_static`, Section 11.17); `count_drafter(convention=...)` counts at a runtime's convention (`e1_gap`, Section 11.18) |
| `chat_vpa/e1_static.py` | | Section 11.17's Q4: `static_activations` (every static 8-bit side of the drafter fake-quantised from a ranges file, the token table's input as `qd8`), `calibrate` (each drafter's own ranges by TFLite's min/max rule over training rollouts), `read` (rules V1 and V2 over a count, and whether the calibrated copies are written) |
| `chat_vpa/e1_b1.py` | | B1 (Sections 11.6, 11.17, 11.19): the chat rollouts as canvases (the stop token kept, a budget-ended response cut to whole blocks), `train` (E0's trainer at K = 1 on the instruction-tuned target, stage `e1-b1`), `count` (S14's count: tokens per cycle at K = 1 along a decode table's continuations, the gate at 2.3, the committed-stream check); the decoding loop's drafter: `drafter_view` (a second module tree over the target's own weights), `Gemma4AssistantBlockDrafter` (its cache from the target's after the prefill, then one fused pass a cycle that commits and drafts), `block_drafter` (a run's final checkpoint, float32 only) |
| `chat_vpa/e1_ifeval.py` | | the protocol run (`docs/e1.md`, Section 12): `prompts` (IFEval's 541 prompts as E1's prompt files and every tenth for the CPU, with the checker's input for each), `score` (every arm of a decode table, PyTorch or vLLM: the tokens before the first stop decoded, the checker run isolated and seeded, the four accuracies and each prompt's result), `read` (X1 to X5: exactness with float32 partings scored, R2's and R7's rules, tokens per cycle beside the development tables, the check of identical arms, budget and length) |
| `scripts/ncp/e1_protocol.sh` | | the protocol run in tmux: prompts, T1 (L4 float32), T2 (L4 bfloat16), T4 (vLLM), T3 (CPU), the scores, the readings, each skipped once done; every drafter's registered G checked against its development table's best G first (`show`: what the author pastes back) |
| `chat_vpa/e1_p3.py`, `scripts/ncp/e1_p3.sh` | | Step 1's P3 (Section 11.7), in LiteRT-LM's environment, CPU and disk only: `inspect`, the model file's sections, graphs, signatures, quantisation and the drafter's tensors against A1's weights; `repack`, the builder's unpack and pack compared section by section (`show`: both reports); `route` (by version: relate, codec, the null patch, A1's and A2's copies and the control) and `engine` (LiteRT-LM on Google's file, the copies and the control, a cache per run, then the reading; `show-route`, `show-engine`); `selftest` (Section 11.15: Google's own drafter written back as `sym` and `noise`, and as a Transformers directory; `show-selftest`); `held` (Section 11.16: A1's and A2's copies read back into Transformers directories, how the graph applies each quantised matrix, Google's drafter after the symmetries as a directory; `show-held`); `ranges` (Section 11.17: the file's static activation ranges; `show-ranges`); `cal` (A1's and A2's copies with their own ranges, if V1 and V2 call for them) |
| `chat_vpa/e1_p3_route.py` | | P3's route (a) (Section 11.13), in LiteRT-LM's environment: `relate`, each weight of the LiteRT drafter's section placed by the graph (matrices by name and rank, the gate by its activation, norms by the matrix downstream, how each is stored) with the values against A1's as evidence, and `mapping.json`; the residual stream's scalars as Transformers' `layer_scalar` (Section 11.14); `codec` (the null test of the integer codec, and how the file's scales clip); `patch`, a drafter's weights quantised (8 bits by max-abs, 4 bits by `--int4`: the least squared error over [-8, 7], or max-abs) and written in place into a copy of the file, every tensor's scales and the section's `sha256` item, refused where incomplete, `--null` byte-identical, `--control` with the output table shifted by one token; `read-engine`, the engine test read by E1 to E4 (and S1); `compare`; for the diagnosis of Section 11.15: `extract` (the file's own drafter under Transformers' names; as a directory Transformers loads), `symmetric` (the residual stream and the feed-forward units permuted, scalings that cancel: the same function in other numbers), `patch --own --symmetry ... --noise R`; for Section 11.16: `extract --original FILE` (a copy that `patch` wrote, read back, with every tensor against its float original), `readers` (the operator that applies each quantised matrix and whether its input is float); for Section 11.17: `ranges` (each module's static input and output: scale, zero point, the chain through reshapes), `patch --ranges` (a ranges file's scales and zero points written into every tensor of each static chain), V3 in `read-engine` |
| `scripts/ncp/e1_step1.sh` | | Step 1 on the L4: the timing runs (Section 11.8; `show`); `a2`, A2's whole run in tmux: rollouts, training, the measurement of S9 (A1 and A2, the accepted-prefix arms), the readings (`show-a2`); `breakeven`; `a3 add` or `a3 replace`, A3-0's run (the bar, the training from A2's weights, the counts; `show-a3`); `a3-measure` (A3-0's float32 table and readings), `a3-oracle` (its training and the counts with the oracle gate), `a3-predict` (A3, only if the gate allows it); `count-litert` (A1, A2 and the LiteRT drafter read into Transformers, counted on the float target; `show-litert`); `count-held` (Section 11.16: the copies read back and every drafter with 8-bit inputs, then A1's copy one group of inputs at a time; `show-held`); `a3-tables` (A3-0 in bfloat16 on the L4 and in float32 on the CPU); `count-static` (Section 11.17: the calibration, the count with the file's ranges and with each drafter's own, rules V1 and V2; `show-static`); `b1` (B1's timing, its time guard `B1_MAX_HOURS`, its run and its count; `show-b1`); `b1-measure` (R8's table of Section 11.19, only if the count cleared the gate; `B1_LENGTHS`); `e1_setup.sh train-data` downloads `train_sft` |
| `scripts/ncp/e1_queue.sh` | | the author's schedule of 29 November 2026 in one tmux session: the engine test, `a3-measure`, `a3-oracle`, one after another (`show`: the engine's reading and every A3 run); `QUEUE="held tables"` is the schedule of 30 November 2026 (`e1_p3.sh held` and `count-held`, then `a3-tables`; `show` prints the parts that QUEUE names); `QUEUE="static b1"` that of 30 November, 22:15 KST (`ranges`, `count-static`, the calibrated copies and the engine only if V1 and V2 call for them, then B1) |
| `chat_vpa/e1_gap.py` | | the gap between the simulation and the engine (`docs/e1.md`, Section 11.18): `Convention` (`transformers`, `lt`: the query at q - 1 and W sliding keys, as LiteRT-LM's loop; `lt+kv`: and the target's cache in 8 bits with the file's scales), installed as a pre-hook on the drafter's text model; `fold` (each query projection turned by one position through the query norm's weight); `calibrate` (e1_static's at a convention); `count` (the 19 counts of `PLAN`, compared as `PAIRS`); `engine` (LiteRT-LM's environment: one engine per prompt, the drafter's own counters read from the runtime's INFO log, rounds and accepted drafts from the rate and the decoded tokens); `read` (W1 to W4, and which folded copies are written); `recount` (Section 11.20: an engine run counted again by the runtime's rollback, T = n + R + A - D, each engine identified by its logged rate's six digits) |
| `scripts/ncp/e1_gap.sh` | | the diagnosis in tmux (session e1-gap): fold, calibrate, count, decide, the folded copies through route (a) where W2 and W3 call for them, the engine's counters on Google's file, the control, the calibrated and the folded copies, the reading; `show`: what the author pastes back; `reread` and `show-reread` (Section 11.20: the engine runs counted again by the rollback, W1 to W4 over them) |
| `scripts/ncp/e1_diagnose.sh` | | the diagnosis of route (a)'s engine test (Section 11.15): `e1_p3.sh selftest` in the foreground, then in one tmux session the engine on the copies `sym` and `noise` and `e1_step1.sh run-count-litert` (`show`: the self-test's reports, the engine's reading, the count) |
| `scripts/ncp/e1_backup.sh` | | what the runs leave on the server, in one archive to copy off before it is stopped (`docs/e1.md`, Section 12.7): `plan` (what is kept and left out, the sizes, the free space), `pack` (in tmux) or `run`, `show`; everything under `runs/` but the downloads, the environments, the runtimes' homes and P3's copies of Google's file, with a sha256 for every file kept and every download, the checkout's commit and each environment's packages; no GPU, nothing deleted |
| `docs/e1.md` | | the pre-registration of E1 (Step 0 confirmed and frozen, 25 November 2026): the question and the author's decisions, setup and preflight, Step 0's measurements and timing rules, reading rules R1 to R5, choices C1 to C11; Step 1 as a sketch with A3's design (D1 to D8, its oracle and break-even gates) and the prior work on block latents; what could not be tested off the server; Step 0's tables and their readings (Section 10); Step 1's draft registration, S1 to S14 with A3's D1 to D8 (Section 11); the protocol run's registration, a draft for the author (Section 12) |
| `docs/e0.md` | Secs. 6.2, 6.4 | the pre-registration of E0: the checks before the run and their reading rules, the open choices C1 to C12, H1 to H3 verbatim, the table E0 fills, the decision record |
| `chat_vpa/e2_qat_quant.py` | | E2 Track 2 (`docs/e2_qat.md`, not in the preprint): GGML's Q4_0 and Q8_0 quantisers bit for bit, the CPU backend's activation rules (`vec_dot_type`: Q8_0 with AVX2's rounding, Q8_K, float16, bfloat16), straight-through fake quantisation, `engine_inputs` (pre-hooks on a model's `nn.Linear`s by GGML type) |
| `chat_vpa/e2_qat_gguf.py` | | GGUF files in Transformers: inventories, the pinned converter's names (`gguf_name`), dequantised tensors in chunks of rows, `mirror_weights` (refused if incomplete), `mirror_drafter`, `engine_types`, `compare_checkpoint` (Google's Q4_0 blocks against Q4_0 of a float checkpoint) |
| `chat_vpa/e2_qat_engine.py` | | `llama-server` as the engine: one cell per server (`ServerConfig`, `command`: one slot, no prompt cache, flash attention off, metrics, trace log), greedy requests on token ids, the counters (`/metrics`, the drafter's `statistics draft-mtp` line), `run_cell`; `parallel` slots, `log_level` and `Server.generate` (a request without counters, several at once) for Stage 1's rollouts |
| `chat_vpa/e2_qat_stage0.py` | | Stage 0 (`docs/e2_qat.md`, Section 4): the plan of 35 cells, `models` (the Hub's ids and commits, downloads, sha256 against the Hub, conversions), `prompts` (32 IFEval and 32 IFEval-Ko), `run`, `mirror` (`count_mirror`, with `realiser` a one-pass arm's slots; `engine_walk`: the server's accounting; `llama_visibility`: its sliding window), `read` (K0-1 to K0-4, Q3), `show`, `build_tiny` (the dry run's stand-ins) |
| `scripts/ncp/e2_qat_stage0.sh` | | Stage 0 in tmux (session e2-qat): `setup` (llama.cpp `b13002` under `runs/assets/llama.cpp`: the source, the CPU build, a CUDA build from the source for sm_89 if nvcc is found, else the release's Vulkan build, and a stop without either; gguf-py into the `.venv` with `--no-deps`, by pip or uv), `models`, `prompts`, `gpu`, `cpu`, `mirror`, `read`; `show`; `dry` (setup, then the pipeline on stand-ins: the L4's cells on the GPU build, the CPU's on the CPU build) |
| `chat_vpa/e2_qat_data.py` | | Stage 1's mix (`docs/e2_qat.md`, 5.2): the five sources' readers (kullm-v2 without its Dolly rows), each source in a seeded order of its own (`load_source`), E2's deficit interleave (every prefix holds the shares), the directives (Korean ones as escapes), IFEval and IFEval-Ko left out; `prompts` writes `heldout.jsonl`, `train.jsonl`, `manifest.json` (`--data`: `data.json`'s files) |
| `chat_vpa/e2_qat_rollouts.py` | | Stage 1's rollouts (5.2): `llama-server` with many slots (`ServerConfig.parallel`, `Server.generate`), the held-out prompts first, workers taking the mix in order, prompts tokenized under a lock, a time budget over every run of the writer, chunks in E1's format written as rollouts finish (resumable), too long and failed requests recorded, the gate at 6,000 (exit status 3); `--target` another file (Stage 2's custom target) |
| `chat_vpa/e2_qat_train.py` | | Stage 1's arms (5.3): T5's fake quantisation (`quantisation_aware`: float16 weights, the tied output layer's Q4_0 of float16 by parametrization; `t5_arithmetic`: float16 inputs, Q8_0 into the output products, llama.cpp's window), `start_check` (step 0 is T5's file bit for bit), `GuardedTrainer` (E1's loop with a time guard), `horizon` from a timing run; `seq` = A2 at 4 depths, `onepass` = A3-0 at 4 slots, both from the float assistant; Stage 2's `--init` (a drafter to continue), `--init-mirror` (the mirror of its export, which step 0 must equal) and `--target-gguf` (another target's mirror) |
| `chat_vpa/e2_qat_stage1.py` | | Stage 1 (5.4, 5.5): `data` (the five sources at the Hub's commits, hashed), `export` (an arm to F16 and T5 files, its mirror, the export check), `cells` (23: plain, Google's two assistants and the sequential arm on the L4, plain, Google's QAT assistant and the arm on the CPU), `count` (four drafters on the mirror; the one-pass arm through its realiser), `read` (U1 to U5, the verdict), `show`, `tiny-sources`; `export_arm` (any arm's directory: Stage 2's `seq2`) |
| `scripts/ncp/e2_qat_stage1.sh` | | Stage 1 in tmux (session e2-qat1): check, data, prompts, rollouts, seq, onepass (each a timing run, then the run), export, gpu, cpu, count, read; `show`; `dry` (the CPU only: the whole pipeline on Stage 0's stand-ins and five tiny sources) |
| `chat_vpa/e2_qat_office.py` | | Stage 2's office tasks (`docs/e2_qat.md`, 6.2): seven kinds (minutes, email and incident JSON, expense reports, rule questions, masking of personal data, checklists) rendered from seeded records with gold responses in house formats, a held-out phrasing, Korean particles; the scores under both rules (6.13): the registered house rule (`house`) and the content rule of D29 (`content`: `gold_facts`, the values the house template is filled with; `canon`, one notation; `raw_pii`), each response cut at its first end marker (`clean`); `score`, `score_many`; its Korean as escapes |
| `chat_vpa/e2_qat_target.py` | | Stage 2's custom target (6.2): `data` (office tasks and Stage 1's replayed rollouts), `train` (LoRA on the text model's projections, the soft-capped loss in chunks, micro-batches with the batch's gradient, a timing run, a horizon and a guard; `adapter.pt`), `merge` (into a copy of the base's safetensors, tensor by tensor), `quantize` (the converter at the checkpoint's precision, `llama-quantize` Q4_0 at the stock file's types, `retype_halves` for what `llama-quantize` never converts, B0's checks), `survival` (6.13, described: the LoRA update's projection and cosine in the bfloat16 merge and in the Q4_0 file against the stock file's, the blocks and codes that differ, the two files' metadata key by key) |
| `chat_vpa/e2_qat_stage2.py` | | Stage 2 (6.4 to 6.7): `base`, `prompts` (Arm B's 128 and the rollouts'), `cells` (plans `f`, `b`, `a`), `fmt` (F1 by D29's content rule with the house rule beside it for both files, F2; each response cut at its first end token, `end_ids`; `template_check`; the survival summary; exit status 3), `export`, `count` (the custom mirror), `sources` and `sealed` (the sealed sets, written once by Arm A's part), `read` (B0, F, B1 to B4, SA1 to SA4; Arm A void on stand-in sources), `bundle` (P1), `show`, the sealed stand-ins and `standins` (found and removed by their exact content) |
| `chat_vpa/e2_qat_bench.py` | | P1's benchmark (6.7): one file, the standard library only, copied into the bundle: `llama-server` per configuration with the cells' settings, plain first and last, speed-ups with a paired bootstrap, tokens per cycle, token identity; macOS (Metal), Linux and Windows (CUDA, Vulkan) |
| `scripts/ncp/e2_qat_stage2.sh` | | Stage 2 in tmux (session e2-qat2): check, prompts, sft, merge, quantize, fmt (`survival` first, on the CPU, its failure logged), rollouts, train, export, bcells, count, sealed, read, bundle; a gate (exit status 3) or a failure of an Arm B part ends Arm B and lets Arm A, the reading and the bundle run; `show`; `dry` (the CPU only, on Stage 1's dry run, its sealed stand-ins under `DRY/assets`: `SEALED_ASSETS`) |
| `docs/e2_qat.md` | | the pre-registration of E2 Track 2: the question, T1 to T9, definitions, Stage 0's setup, cells, gates and mirror, the dry run, Stage 0's reading (4.8), Stage 1's registration (5: data, arms, export, cells, counts, U1 to U5, the dry run) and reading (5.10), Stage 2's registration (6: the custom target, its drafter, the cells and counts, the sealed sets, B0, F, B1 to B4, SA1 to SA4, the bundle, the dry run) and its runs and reading (6.11 to 6.14: Arm A final, Arm B go), the decision record (8) |
| `docs/e2_qat_hf_readme.md` | | the release's Hugging Face model card (`docs/e2_qat.md`, 6.15), uploaded by the author as the repository's `README.md` (Hugging Face commit `ce52abd`; unchanged in git since `f5531ba`): 6.12 to 6.14's results and caveats, llama.cpp `b13002` commands, the benchmark, the T5 conversion of Google's assistants, the licenses; ASCII only |
| `MODEL_LICENSE` | | the Apache License 2.0, the standard text verbatim: the license of the released model files (`docs/e2_qat.md`, 6.15), for the Hugging Face repository's `LICENSE`; the code's license is `LICENSE` (GPL-3.0-only) |
| `docs/preprint-corrections.md` | | what to raise at the preprint's next revision |
| `docs/provenance.md` | | what was imported from text-VPA at `6f97346`, what changed, what was dropped; the corpus |

## Commands

```bash
pip install -r requirements-dev.txt     # torch first for CUDA
python -m pytest                        # about a minute on a CPU; must pass on Python 3.12 and 3.13
ruff check .                            # must pass
```

## Working agreements

1. **Trustworthy over flattering.** Report failures, surprises and uncertainty plainly.
2. **Rules before runs.** Decision rules are written in `docs/` before a run, and results are read by them.
3. **Nothing is selected on a test set.** Diagnostics use MBPP's validation split (90 problems). HumanEval and
   MBPP's test split stay untouched until a protocol run. In E1 everything is tuned on the development prompts
   (`runs/assets/prompts/dev.jsonl`); IFEval has no development split and stays untouched until a protocol run.
4. **One change per run** where possible (the predecessor's second Stage 0 run changed two things and their
   effects could not be separated).
5. **Anything that conditions on the reference is labelled as such** and never reported as the method.
6. **Every number in a document says what it is:** measured (by which run), reported (by which source) or
   predicted (by which model).
7. **The author decides** the license, the open choices of an experiment and any deviation from the preprint.
   Ask first; record every decision in `docs/` with its date. Everything else is decided without asking (the
   author's request of 23 November 2026): routine engineering, repository formatting and minor implementation
   choices are made, recorded where they belong and reported, not proposed. Pause for the author only when a
   decision affects a pre-registered protocol, a scientific conclusion or a significant amount of GPU time.
8. **Git:** `main` holds the import; work on E0 goes to branch `e0`; E2 Track 2 goes to `e2-qat` (from `e0` at
   `c70a49d`), which leaves `e0` and `e2-dflash` untouched; pull requests when the author asks.
9. **Commit trailers** (the author's request of 23 November 2026). Every commit message ends with one block of
   trailers, with no blank line inside it (git and GitHub read only the last paragraph as trailers): first
   `Co-authored-by: Yeonseok Lee <ylee@sling.ai.kr>`, then the attribution lines that the session's instructions
   give. The commits up to `2076e2d` on `main` and `cfb51e7` on `e0` lack the first line, and `c2e419c` on `e0`
   has its block without the blank line before it, so git does not read it as trailers (check with
   `git log -1 --format=%B | git interpret-trailers --parse` before pushing); they are not rewritten or
   force-pushed unless the author asks (for `c2e419c` he decided on 30 November 2026 to leave it as it is).

## Rules of the code (text-VPA's Stage 0 rules, for E0)

1. **The backbone is frozen, and prompt rows and commit rows are the frozen backbone.** Its parameters never
   change; a checkpoint holds only what is trained (LoRA factors, the mask embedding, the modulation). No
   adapter, modulation or mask embedding acts on a prompt position or on a committed token, so the KV cache is
   the frozen backbone's causal keys and values of the committed tokens (preprint Prop. 1). `Stage0Realizer`
   must reproduce `Gemma4ForCausalLM` under causal masks with the adapters at their initial values (tested); keep
   that test when transformers is upgraded.
2. **One prompt cache.** `prefill` is the frozen backbone. Do not add anything trainable to the prefill path.
3. **The same treatment for both decoders.** Prompt, token budget, token draw and truncation are shared by the
   block sampler, the whole-canvas sampler and the autoregressive baseline (`evaluate.py`, `postprocess.py`). A
   change to one is a change to all, and the baseline stays the released model's own `generate`.
4. **Adapter state is an argument.** The switch that turns the adapters on is set inside
   `Stage0Realizer._block`, because activation checkpointing calls the block again during the backward pass.
5. **Nothing is selected on a test set** (agreement 3). The final checkpoint is the one evaluated.
6. **A training prompt never shows what the canvas must contain.** The `write` format's assert names the function
   only (`assert name(...) == ...`). The predecessor's first run listed the parameter names there and the
   realizer learned to copy an assert's arguments into its `def` line (38% invalid `def` lines on MBPP). After any
   change to a prompt format, run `python -m chat_vpa.analyze --mbpp` on samples before reading Pass@1.
7. **Do not rename a parameter or a submodule of the realizer.** `~/text-VPA/runs/stage0-a/last.pt` must load
   (`tests/test_port.py`).
8. **No stubs** in core logic (losses, kernels, samplers, trainers).
9. **A block costs exactly its passes.** `sample_blocks` runs under `PassAudit`, which counts with hooks what
   the network evaluated: K-bar passes per block, the commit rows through the KV-storing blocks only (Prop. 2).
   Never remove or weaken it. Call networks as `module(...)`, never `module.forward(...)`.
10. **The block sampler with B = N is the whole-canvas sampler.** One block that spans the canvas, without
    registers, must reproduce `canvas_sampler.realize` token for token from the same seed (tested). This ties the
    new code to the verified one; keep the test.

## Tests

- E2 Track 2's tests that need llama.cpp (the converter, the CPU build) run only where its setup has placed it
  (`runs/assets/llama.cpp`, or the directory `E2_QAT_LLAMA` names) and are skipped elsewhere; there the dry runs
  end to end (`tests/test_e2_qat_stage0.py`, `tests/test_e2_qat_stage1.py`, `tests/test_e2_qat_stage2.py`) add about a
  minute and a half each.
- Every test compares against a reference computed independently (explicit loops, float64 where possible, or
  transformers' own Gemma 4), never with the function under test. Fixed seeds; values, not only shapes; CPU.
  float32 against float64: `rtol=1e-5, atol=1e-6` unless a stated numerical reason requires more. Monte Carlo
  checks: 5 standard errors.
- The tiny random Gemma 4 of `tests/test_stage0.py` has every feature of E2B that the code relies on: local and
  global blocks with different head sizes, a 6-token sliding window, per-layer embeddings, KV sharing in its
  upper 3 blocks (double-wide MLPs) and the final logit soft cap. New tests of the realizer use it, with random
  non-zero adapters where the adapters must matter.
- A test that exposes a library defect is kept as `pytest.mark.xfail(strict=True, reason=...)` until fixed, then
  the marker is removed. Never weaken a correct reference.
- No ported test is dropped or weakened silently; `docs/provenance.md` holds the counts.

## The server (NCP `vpa-gpu-l4-01`; `scripts/ncp/env.sh` enforces what a script can)

- Ubuntu 22.04, one NVIDIA L4 (24 GB), user `ylee`. **Monthly plan: never shut it down.** No script may shut
  it down or read `SHUTDOWN_ON_SUCCESS` / `SHUTDOWN_ON_FAILURE`.
- **Python:** `~/text-VPA/.venv/bin/python` only (Python 3.12, torch 2.14.1+cu130, transformers 5.21.0). Do
  not create another environment. If a package is missing, add it to this environment and tell the author
  which. Install nothing that pins another torch. **One exception, the author's decision of 25 November 2026**
  (`docs/e1.md`, Section 7): `scripts/ncp/e1_setup.sh` creates the environments of vLLM, LiteRT-LM and the IFEval
  checker under `runs/assets/venvs/` (another torch stays inside vLLM's), downloads E1's assets to
  `runs/assets/` and adds `pyarrow` to text-VPA's `.venv` if it is missing. Training and every PyTorch
  measurement still run in text-VPA's `.venv`; a foreign runtime runs with its home under `runs/assets/home`.
  **E2 Track 2 (T8, the author's decision of 5 December 2026):** `scripts/ncp/e2_qat_stage0.sh setup` places llama.cpp
  `b13002` under `runs/assets/llama.cpp` (its source, the release's CPU build, and a GPU build: CUDA 13.0's `nvcc` is at
  `/usr/local/cuda/bin`, not on the PATH) and installs gguf-py from that source into text-VPA's `.venv` with
  `--no-deps` (it pins nothing). That `.venv` was made by uv and has no pip: the script uses `~/.local/bin/uv` there,
  with no cache outside `runs/`. gguf-py's dependency `requests` was missing there; the author added it with uv on
  5 December 2026, and setup adds a missing one of `requests`, `pyyaml` and `tqdm` the same way. A patch of llama.cpp
  lives under `scripts/ncp/` (T9).
- The system Python 3.10 carries ROS 2 Humble: every script unsets `PYTHONPATH PYTHONHOME PYTHONSTARTUP
  VIRTUAL_ENV CONDA_PREFIX` and sets `PYTHONNOUSERSITE=1`; one-off commands run as
  `env -u PYTHONPATH ~/text-VPA/.venv/bin/python ...`.
- `~/Vision-Predictor-Action` belongs to another project: never touch it.
- This repository is cloned to `~/chat-VPA` and writes only under `~/chat-VPA/runs/`. `runs/assets/` holds E1's
  downloads and environments: it is not a run's output; never delete it with one. Read only, where they
  are: `~/text-VPA/data2/corpus`, `~/text-VPA/data2/eval`, `~/text-VPA/data2/models/gemma-4-E2B`, and the
  predecessor's runs under `~/text-VPA/runs/`.
- One GPU job at a time: check `tmux ls` and `nvidia-smi` first. Long jobs run detached in tmux; tmux targets
  match by prefix, so always use `-t "=name"`. Bash reads a running script from disk: never `git pull` while
  one runs.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (the scripts set it).
- So that nothing is written outside `runs/`, `env.sh` also sets `TMPDIR` to `runs/tmp`,
  `PYTHONDONTWRITEBYTECODE=1` and the Hub's offline switches. Run the tests on the server through a script
  (`port_check.sh` with `STAGES=tests`), not with a bare `pytest`, which would write its cache into the checkout.
- The evaluation harness executes generated code with resource limits; it is not a security sandbox.
- Commands for the author are short: anything long goes into a script in the repository.

## Decisions where the paper is silent (do not change silently)

Made while building the Block-DFM core (23 November 2026). Those marked *(E0)* are choices of the first experiment
as well, listed in `docs/e0.md` with their alternatives; the author confirmed them on 23 November 2026 (C6, C8,
C9).

- **Local blocks inside a window.** Eq. 5 says the sliding window "applies on top of M" and that a window always
  lies inside it. The code keeps the two-sided rule |n(u) - n(v)| < W of the Stage 0 realizer among window rows
  (`block_masks`): it never binds for B + 1 <= W, and it makes one block of B = N the whole-canvas realizer
  (rule 10).
- **Per-layer embeddings of non-tokens.** A masked slot takes the trainable mask vector and a register its own
  vector as the main embedding; the per-layer embedding of both is looked up at the tokenizer's `<mask>` id (for
  masked slots this is Stage 0's decision 5).
- **Registers.** R vectors in `BlockDFM` (not in the realizer, so a Stage 0 checkpoint still loads), initialised
  to the mask vector plus seeded Gaussian noise of standard deviation 0.1 times that vector's RMS, so that they
  differ from one another. A causal window (the AR fallback) has no registers.
- **Commit rows inside a fused pass** are the frozen backbone by a per-row adapter mask (`AdapterState.active`
  as a tensor): LoRA and the modulation are computed and discarded on those rows. The commit rows leave the
  pass before the first KV-sharing block.
- **The clean stream of a training pass** is `Stage0Realizer.prefill` on the clean sequence, without gradients
  and through the KV-storing blocks only; the window rows of all blocks then run in one pass (Prop. 1(b)). In E0
  the clean rows are the frozen backbone, so L_AR (Eq. 14) has nothing to train.
- **Blocks of a training response** *(E0)*. N = M B with M = ceil((program tokens + 1) / B): the block that
  holds the first `<eos>` is the last one trained, because the sampler stops there.
- **Prefix-shaped states** have ceil(kappa_t B - 1e-9) revealed slots: an integer product (the linear schedule's
  k B / K) is not pushed up by rounding.
- **Loss weights** *(E0)*. A slot that is both among the first b_0 of its block and `<eos>` filling gets the
  filling's 0.1.
- **Scheduled count of the prefix and confidence orders** *(E0)*. Sec. 3.5 says they "reveal the same expected
  number of slots per pass". After the pass at t the block has ceil(kappa_{t+h} B) revealed slots, at least one
  more than before, and all of them after the last pass; for the prefix order these are the prefix-shaped
  training states of Sec. 3.3. (The whole-canvas sampler rounds pi times the masked count instead. Computed with
  both rules: at (16, 4) that rule starts the second pass from 1 revealed slot where training has 2, at (32, 4)
  the second and third from 2 and 9 where training has 3 and 10, and at (32, 2) the second from 9 where
  training has 10.)
- **Early exit.** Off at delta = 0: in exact arithmetic eps > 0, and float32 must not decide otherwise. eps uses
  the posterior at temperature 1 without the tokens that are never drawn.
- **Token draw of the block sampler** *(E0)*. Algorithm 1 says "draw x^i from the posterior"; the code draws with
  the baseline's rule (temperature, top-k, top-p; `canvas_sampler.draw_tokens`), as rule 3 requires, and never
  draws `[MASK]`, `<pad>` or `<bos>`.
- **Stopping** *(E0)*. A row stops at the first block that holds `<eos>` (its output ends before that token) or
  once the truncation rule has found the program's end in the blocks finished so far (checked after every
  block); the budget is ceil(256 / B) blocks, the baseline's 256 new tokens.
- **Batches.** Rows that have stopped leave the batch. A block of a batch runs until no row has a masked slot;
  `row_passes` records for each row the passes after which its own block was complete, and K-bar is their mean.
- **Rollout targets** *(E0)*. The generated text is cut by the truncation rule, tokenised again and followed by
  one `<eos>`; a rollout that reaches the budget without a stop, or whose program does not fit the canvas, is
  dropped (`rollouts.py`), and its prompt leaves both arms. No content filter. The kept set is stratified by
  format at the stream's `write` share (13.5%), each quota filled in stream order; 100,000 kept examples
  (`rollout_writer.py`, C6).
- **Order of the training examples** *(E0)*. A seeded permutation of the kept set per epoch, the same for both
  arms and both block sizes (`train_e0.EpochStream`); with 100,000 kept examples and 10,000 steps of 32 each is
  seen about 3.2 times.
- **Checkpoints of an AR-shift model in bfloat16.** A cache built block by block equals the one-pass prefill up
  to rounding (float32: 1e-5 or less, tested; bfloat16: a few units in the last place), so a separate commit
  pass (ablation A10) gives the fused commit's samples in float32 and need not in bfloat16.

### E1 (25 November 2026; `docs/e1.md` is E1's ground truth, the preprint has no section for it)

- **The reference of every table is the released model's own decoding in that table's runtime and precision**
  (`generate` with `do_sample=False`; LiteRT-LM's `off` mode). Verified arms go through the same call. Exactness
  is token identity with that reference (LiteRT-LM: the same text), read per runtime and precision; "lossless" is
  never said without both.
- **A speed-up names its device, runtime, precision and thread count** and is never carried from one runtime to
  another. Arms of a prompt run back to back; rates are ratios of sums over prompts; intervals are
  `e0_report.paired_bootstrap` over prompts. A profiled run is never used for a speed-up.
- **The prompt** is one user turn in the model's chat template, no system prompt, thinking off; decoding is
  greedy (C1 and C2, confirmed 25 November 2026).
- **LiteRT-LM** is driven through its Python interface with lenience 0 passed explicitly and the sampler at
  top-k 1; one engine per mode, created up front.
- **vLLM** runs one engine per arm, each in its own process, in the order off, mtp:2, mtp:4, mtp:6, mtp:8, off;
  speed-ups are against `off-1`, and `off-2` measures the drift (R2 is not read for the table if its interval
  excludes 1). Prefix caching off, `language_model_only`, request statistics on, CUDA graphs and compilation as
  vLLM's defaults, prompts as the token ids of `chat_ids` (`docs/e1.md`, Section 3.4).
- **Every command that takes a device defaults to `auto`** (`chat_vpa.device`): None reached `torch.device` in the
  first server preflight; `tests/test_e1.py` runs each E1 command without `--device`.
- **The IFEval checker is run with `random.seed(0)` and `langdetect.DetectorFactory.seed = 0`**: as shipped, two
  runs on the same responses differ by a prompt or two (`docs/e1.md`, Section 2). In the protocol run it runs
  isolated (`python -I`, its checkout put first on the path by hand, the seeds set before it is imported:
  `e1_ifeval.CHECKER_DRIVER`); its random draws build each instruction from its arguments and its language detector
  seeds itself on every call, so a prompt's result depends on its own response only (what X4's check needs).
- **A drafter trains with the keys of Transformers' first cycle after a prefill** (`e1_train.visibility`): a query at
  q sees the target's keys of every position before q in full attention and of the W + 1 before q in sliding
  attention; a batched call under it reproduces Transformers' single-query call (tested). Transformers 5.21 hands
  its drafter rejected drafts' keys after a partly accepted cycle; a strict `xfail` test keeps that in view, and
  the author decides what the PyTorch tables do about it (`docs/e1.md`, Section 11.9).
- **A3's bar in float32** (Section 11.12) uses Step 0's float32 ceiling with Step 1's float32 decode table, and a
  drafter call's time fitted from the table as Section 10.3, item 1, fitted it in bfloat16 (`e1_readings.break_even`
  reproduces item 1 and item 6 from Section 10.1's numbers: tested). The bar against A2 is the author's request of
  28 November 2026 and stands beside the registered gate against A1.
- **Counts along the development prompts' continuations** (`e1_count.py`) use the `ar` responses of the decode
  table they are read beside, and the accepted prefix's keys at every position (the trainer's), so the clean arms'
  measured tokens per cycle check them.
- **Route (a) reads the LiteRT drafter's roles from its graph** (`e1_p3_route.relate`), because its values are not
  A1's (`docs/e1.md`, Section 11.7); the values stand beside each placement as evidence. A buffer that the file
  shares between weights whose values differ in a drafter is written with their mean (`e1_p3.sh`'s `SHARED=mean`),
  and the report gives the largest relative difference; a patch never leaves out a quantised matrix, an argument
  or a normalisation's constant, and never changes a byte outside what it writes.
- **A scalar on the residual stream is written only where the graph applies it as Transformers applies
  `layer_scalar`** (a product on a layer's output that the next layer's input norm reads; `docs/e1.md`, Section
  11.14); anywhere else it is unresolved and the patch refuses. A buffer one of whose readers was not understood is
  never written.
- **The copies' 4-bit weights use [-8, 7] with the per-channel scale of least squared error** (`--int4 mse`):
  Google's own 4-bit weights use that range and clip, and max-abs over [-7, 7] cost 0.13 to 0.24 on A1's weights;
  8-bit weights stay max-abs, the file's own rule. Max-abs copies are written beside them on request (`INT4`).
- **The engine test reads acceptance through speed**, because LiteRT-LM reports none: a file's `on` rate over its
  own `off`, and a control (A1 with its output table shifted by one token) that anchors a round without an accepted
  draft and shows that the engine runs the patched bytes. Each run has a cache of its own. Its rules are E1 to E4
  of Section 11.14.
- **The route is tested on the file's own drafter, by symmetries** (`e1_p3_route.symmetric`; `docs/e1.md`, Section
  11.15): a copy that holds Google's drafter after a permutation of the residual stream, permutations of the
  feed-forward units and scalings that cancel is the same function only if every weight is what the mapping says,
  lies and is stored as it says, and its scales are read as written. Every factor on a norm's input is above 1 (the
  norms' epsilon must not weigh more than before). S1 reads its `on` rate over its own `off` against Google's
  file's, inside [0.90, 1.10]. The copies of A1, A2 and the control and the route's version are not touched by it.
- **A LiteRT drafter read into Transformers has no centroid layer of its own** (the directory keeps the
  template's): only its best token over the whole vocabulary is counted for it, which is what the LiteRT graph
  drafts.
- **The engine's arithmetic is simulated only as far as its sources were read** (`e1_count.qd8`; `docs/e1.md`,
  Section 11.16): the input of every quantised matrix of the drafter in 8 bits with one range per vector, XNNPACK's
  conversion statement by statement. The keys, the values, the attention's own products and the LiteRT target stay
  out of it, and a count with it is reported as a simulation, never as LiteRT-LM's result. It is read only if the
  LiteRT drafter, which works in the engine, keeps at least half of its accepted drafts under it (S5).
- **B1's count gate** (the author, 30 November 2026): "clears 2.3 tokens per cycle" is read on the count's point
  value at K = 1 along the float32 table's continuations of the development prompts; its interval is reported. The
  author wrote "> 2.3" at 22:15 KST; S14 reads "at least 2.3", and the code reads it so (they differ only at 2.300).
- **B1's canvases** (`e1_b1.chat_examples`; Section 11.17): a rollout's response and the stop token that ended it,
  then E0's `<eos>` filling; a response the budget ended keeps its whole blocks only. Everything else of its
  training is T16's; the memory check's worst case is the data's longest prompt.
- **The static activation ranges are simulated as the graph fixes them** (`e1_static`; Section 11.17): every input
  and output that a QUANTIZE or DEQUANTIZE reads with a stored scale is fake-quantised with that scale and zero
  point, and only the token table's float input goes through `qd8`. A count with them is a simulation, never
  LiteRT-LM's result, and is read only if Google's drafter keeps at least half of its accepted drafts under the
  file's own ranges (the control). Its rules are V1 to V3, not S6 to S8, which are A2's registered choices.
- **A runtime's loop is simulated as its sources say** (`e1_gap.Convention`; Section 11.18): LiteRT-LM 0.20.0's
  drafter has its query at q - 1 (`PrepareDrafterInputBuffers(position - 1, ...)`) and the W sliding keys before q;
  Transformers' and the trainer's at q, with W + 1. The cache in 8 bits uses the scales of the drafter graph's cache
  inputs, by the target's layer type. A count at a convention is a simulation, never LiteRT-LM's result, and the
  cache's simulation is read only if Google's drafter keeps at least half of its accepted drafts under it.
- **The engine's acceptance is read from its own counters** (`e1_gap.py engine`): the drafter's INFO line at its
  destruction, one engine per prompt, rounds R = (T - 1) / (1 + 3 r) and accepted drafts 3 r R, which must come out
  as integers (residual at most 0.05) or nothing of the engine is read. Speed-derived tokens per round (11.14) are
  checked against them (W1).
- **That accounting misses LiteRT-LM's rollback** (`docs/e1.md`, Section 11.20; 0.20.0's `tasks.cc`): what a last
  round emits after its stop token or beyond the budget is rolled back out of the decode count T, while the
  drafter's counters keep it. So T = n + R + A - D, with D at most the last round's accepted drafts. `rolled_back`
  identifies (R, A, D) by reproducing the logged rate's six significant digits; where a rate of exactly 1/6, 1/3 or
  2/3 leaves two solutions, the one with the fewest tokens rolled back is taken. Accepted drafts per round are 3 r
  per conversation whatever the accounting. The author decided on 2 December 2026 that `recount`'s reading replaces
  11.18's "not read" (Section 11.21: every engine identified on the server).
- **A3's decoding loop is Transformers' `generate` with one candidate generator replaced** (`e1_decode`): a
  one-pass drafter sees the accepted prefix's keys, so its tables hold A1's and A2's clean arms beside their own.
- **B1's loop is the same `generate` with `BlockCandidates`** (`docs/e1.md`, Section 11.19). B1's realizer is built on
  `e1_b1.drafter_view`, a second module tree over the target's own weights: two float32 copies do not fit on the L4,
  and the target's passes must not run through adapter wrappers. The view must keep the target's tree untouched
  (tested): never build a realizer on the target itself in a decode. Its cache comes from the target's after the
  prefill (sliding layers: the last W - 1, older positions zeros that no window row reads), then its own fused
  commits; each cycle drafts what the count's drafter drafts after the same prefix (tested). The target is asked
  for no hidden states in B1's arms, because B1 reads none. Float32 only (R8's table).
- **A batch of the drafters' trainer can run as micro-batches** whose losses are divided by the whole batch's counts,
  so their gradients add up to the batch's (`e1_train.depth_loss`, tested); A3-0 uses micro-batches of 8, and a
  batch that runs out of GPU memory is run again in halves. Gemma 4's RMSNorm computes in float32 whatever its
  input's precision, so in float64 tests gradients through it agree to float32's rounding only.
- **In bfloat16 the model's own `generate` and this repository's realizer path can choose different tokens**
  (2 of 48 positions on the tests' tiny model; none in float32): a check of exact equality between two code
  paths is made in float32, or its bfloat16 result is reported as a measurement.

### E2 Track 2 (5 December 2026; `docs/e2_qat.md` is its ground truth)

- **The engine is llama.cpp `b13002` (`e339c7d`) and nothing else** (T1): its converter and gguf-py from the pinned
  clone, its release builds (or a CUDA build of the same source). A speed-up names the build (CPU, Vulkan or CUDA),
  the device and the thread count, and is never carried to another runtime.
- **The L4's build is compiled from the pinned source with CUDA** (`docs/e2_qat.md`, 4.1 and D7): Unix Makefiles,
  `CMAKE_CUDA_ARCHITECTURES=89-real`, `GGML_CUDA_FA=OFF` (every cell runs with `-fa off`), `GGML_NATIVE=ON`, no NCCL or
  OpenSSL, and the release's identity passed as `LLAMA_BUILD_NUMBER` and `LLAMA_BUILD_COMMIT` (a build of a shallow
  clone would report build 1 and a 7-digit commit). Where `nvcc` is found nothing else is tried, and setup stops
  without a GPU build unless `GPU_BACKEND=none`.
- **Every server runs with flash attention off** (`-fa off`), one slot, no prompt cache, no context checkpoints: with
  flash attention on, the CPU build's greedy output for a prompt depended on the requests served before it (measured
  on the stand-ins), so no plain run would be a reference. `plain-2` serves the prompts in reverse order to check the
  reference's reproducibility on the device.
- **The engine's acceptance comes from its own counters** (`draft_n_accepted`, `spec_decode_num_drafts_total`), and a
  count on the mirror is compared with them through `engine_walk`, which reproduces the server's accounting: a cycle
  drafts min(G, budget - n_gen - 1) tokens, none is a plain step, and a response ended by a stop token may accept
  that token as a draft. E1's `tokens_per_cycle` is the same walk without the budget (tested).
- **The mirror is the released Transformers model with the file's dequantised tensors**, mapped as the pinned
  converter names them; a tensor without a parameter or a matrix without a tensor refuses the mirror. Its activation
  rules are the CPU backend's (`e2_qat_quant`); the KV cache's float16, the GPU backends' activation rules and the
  kernels' summation order are not simulated, and a count with them is reported as a count on the mirror, never as
  the engine's result. The drafter's output layer is a product in E1's `drafter_choices`, so its input rule is
  applied by wrapping that function (`output_inputs`), as the window is by `llama_visibility`.
- **A scalar over a tensor is the tensor's reciprocal times the scalar in PyTorch**, one rounding more than C's
  division: where ggml divides a constant by a value (`127.f / amax`, `-127.f / max`), the code divides a tensor by a
  tensor, or a bit-for-bit test against ggml fails.
- **The Hub's files are taken at the commit looked up when `models` runs** and hashed against the Hub's sha256; E1's
  downloads (`.complete`) are reused, never downloaded over; a file that differs from the Hub's current commit is
  reported, not replaced.
- **Stage 1's arms start from Google's float assistant** (the author, 5 December 2026, 17:18 KST: Q3 is big), both of
  them (D10: the one-pass arm does not start from the sequential one, as E1's A3-0 started from A2), so they differ in
  their drafting form only. Google's QAT assistant is the reference to match, the float assistant's T5 file the
  baseline to beat.
- **T5's arithmetic in training** (`e2_qat_train`, D11): every matrix that T5's file stores in F16 has its weight and
  its input rounded to float16; the tied output layer is parametrized (not the table: they are one parameter) as Q4_0
  of its float16 values, its input Q8_0; everything passes the gradient straight through; the centroid layer's term is
  off (llama.cpp drafts over the whole vocabulary). The types come from Google's own T5 file of the float assistant.
  Step 0 must be that file bit for bit (`start_check`), and an export must be the trained forward pass bit for bit
  (`e2_qat_stage1 export`), or the run or the export stops. The parametrizations come off before `save_final`, so
  `RUN/final` holds the float weights the export quantises.
- **The target in training is the bfloat16 mirror without activation rules** (D8: K0-4 read the mirror with and
  without them; E1's S5). Counts use the float32 mirror with the CPU's rules (K0-4's setting).
- **Stage 1's mix takes each source in a seeded order of its own** (D9; kullm-v2's ids name three origins), lists
  60,000 prompts and lets the 2.5 h budget decide how many are rolled out; the rollouts run with 32 slots of 3,072
  tokens (D13). A rollout is the engine's greedy continuation under batching, not a plain cell's token for token.
- **A horizon comes from a timing run** (D12): 30 steps in a directory of their own, then 90% of the budget for steps
  less 4 held-out evaluations, at most 4 epochs, a guard at 1.15 times the budget.
- **U4's one-pass prediction** uses the sequential arm's own measured cycle and call costs on each device and the
  one-pass arm's count on the mirror; on the CPU it is optimistic (a call over G slots computes G rows of the
  full-vocabulary output product). It did not reach 1.05 on either device, and the author closed the one-pass patch
  on 6 December 2026: nothing under `scripts/ncp/` patches llama.cpp.
- **Stage 2's custom target** (`docs/e2_qat.md`, 6.2, D15 to D18): generated office tasks (no Hub dataset), the SFT from
  Google's QAT float checkpoint (whose Q4_0 is the stock file) with LoRA in float32 on a frozen bfloat16 base, merged in
  float32 and stored in the checkpoint's dtype, converted at that dtype and quantised with every non-Q4_0 tensor at the
  stock file's type; B0 requires the stock file's types and shapes and 1.0000 of the Q4_0 blocks those of the merged
  checkpoint. The target is not trained quantisation-aware: F and every cell read the Q4_0 file.
- **A gate of Stage 2 ends Arm B, never the script** (D22, D24): B0, F and the rollouts' minimum exit with status 3;
  a failure of an Arm B part ends Arm B too (logged; a later run resumes); Arm A, the reading and the bundle always
  run. Inside a part every command returns its failure explicitly (bash ignores `set -e` in a function called as
  `part || ...`).
- **Stage 2's arm continues Stage 1's** (D21): `--init` Stage 1's `train/seq/final`, step 0 checked against the mirror
  of Stage 1's own export bit for bit; the target is the custom file's mirror (`--target-gguf`).
- **The sealed sets are opened once** (D24): `sealed.jsonl` is written by the part that runs Arm A's cells, after Arm
  B, and never rewritten; a sealed prompt that is a training or development prompt (normalised), or a KITE row whose
  IFEval key is a development prompt's, is left out and counted. The one exception (D28, 6 December 2026): the first
  file, written from the dry run's stand-ins, is void and kept aside, and Arm A runs once more on the real sets.
- **F1 reads the office tasks' content** (D29, the author's decision of 6 December 2026, made after reading the custom
  file's responses: a deviation; `docs/e2_qat.md`, 6.13): a response scores 1 if every fact of its gold (the values the
  house template is filled with, not its headings, labels or fixed sentences) is in it, in one notation, a JSON kind's
  inside one JSON value whatever its keys, a row's, a checklist item's and a decision's together on one line or list
  item, `pii_mask` with none of the input's personal data left. The registered house rule is read beside it for both
  files. For both, a response ends at its first end-of-turn or end-of-text token (cut by id before decoding, then by
  text), and a JSON object is found wherever it starts. The content rule does not test the house format: whether the
  custom file differs from the stock file is read from the house rule, the stock file's scores, the identical responses
  and `survival`, never from F1 alone.
- **How much of the fine-tune reaches the custom file is described, not gated** (`e2_qat_target.survival`, 6.13): per
  adapted matrix, the bfloat16 merge's change and the Q4_0 files' difference projected on the LoRA update and their
  cosines with it, the Q4_0 blocks, scales and codes that differ from the stock file's, and the files' metadata key by
  key; it runs on the CPU before plan `f`, and its failure does not stop F.
- **`llama-quantize` never converts `per_layer_model_proj`** (b13002's `tensor_allows_quantization`): it keeps the
  converter's type whatever `--tensor-type` says. Where that type is BF16 and the stock file's F16 (or the reverse),
  `retype_halves` casts it in place, rounding to nearest even, with the original bytes kept until the cast is done
  (D26); no other byte moves, so B0's Q4_0 comparison is untouched.
- **A dry run never writes under the real `runs/assets`** (D27): Stage 2's sealed stand-ins go to `DRY/assets`;
  `tiny_sealed` refuses a directory with anything else in it; stand-ins are recognised by their exact content,
  removed by the `sources` part and by the dry run, refused by `sealed` in a real run, and make `read` call Arm A
  void. The first dry run of Stage 2 put them under the real assets (beside E2's No Robots and in place of KITE and
  KoMT-Bench), and the first Arm A read them.
- **Two licenses** (`docs/e2_qat.md`, 6.15): the released model files are under the Apache License 2.0 (the author
  confirmed it on 7 December 2026; Google releases Gemma 4 under it), its text in `MODEL_LICENSE`; the code is
  GPL-3.0-only (`LICENSE`, an SPDX header in every Python and shell file; the author's decision of 23 November 2026).
  `e2_qat_bench.py`, released beside the model files, is code. Moving the code to Apache 2.0 is the author's decision
  and has not been made: it would change `LICENSE`, every header, `pyproject.toml`, `CITATION.cff` and `README.md`.
