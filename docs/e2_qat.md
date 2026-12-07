# E2 Track 2: a one-pass parallel drafter with QAT on an open quantised runtime: pre-registration

**Status, 7 December 2026: Stage 2 finished on the server and is read (6.14): Arm B is go.** On the custom target
(Google's QAT checkpoint after a LoRA SFT on Korean office tasks, in Q4_0), `seq2`, Stage 1's arm continued on the
target's own rollouts, decodes 1.666x [1.560, 1.787] plain decoding at G = 4 (B1) and 1.031 [1.001, 1.064] of Google's
QAT assistant's rate at its best G (B2), its export matching the mirror (B3: 1.004); the gain lies in the office tasks
(2.548x against Google's 2.038x), and on the IFEval development prompts Google's assistant stays faster. F held by the
author's amendment (D29: the office tasks' content 0.672 against the stock file's 0.422), while the house format did
not survive the quantisation (0.016; `survival`: the Q4_0 file keeps 0.402 of the LoRA update). Arm A is final (6.12:
SA1 and SA3 hold, SA2 matches Google's QAT assistant without beating it). The bundle for P1 is complete. Not lossless
(K0-3). The trained files are public on Hugging Face (6.15:
https://huggingface.co/ylee-sling/gemma-4-E2B-it-ko-qat-speculative), with `docs/e2_qat_hf_readme.md` as their model
card (live since Hugging Face commit `ce52abd`) and under the Apache License 2.0 (the author's decision of 7 December
2026; `MODEL_LICENSE`). Next: P1 on the author's machines.** The author confirmed the decisions T1 to T9 (Section 2)
at 10:34 KST on 5 December 2026. Stage 0 trained nothing: it measured what llama.cpp at `b13002` does with Google's
quantised Gemma 4 E2B and its two assistants on the L4 and on the server's CPU, and read four gates and the size of Q3
by the rules of Section 4.3: K0-1, K0-2 (on the L4) and K0-4 hold, K0-3 does not (no drafted configuration is
token-identical to the plain run, so every speed-up of the track is labelled not lossless), and Q3 is big (4.8). Stage
1 trained Google's float assistant against the mirror of Google's Q4_0 file at T5's precision as a sequential arm and
as a one-pass arm: the sequential arm raises the float assistant's accepted drafts per step by 1.242x and recovers
0.766 of Q3's gap (Korean 0.917), but does not match Google's QAT assistant (0.944), and the one-pass arm's predicted
speed-up stays below the sequential arm's measured one on both devices (5.10). The author confirmed U1 to U5 as
written and closed the one-pass patch on 6 December 2026. Stage 2 (Section 6) builds a custom target that Google's
drafters were not trained for (Google's QAT checkpoint after a LoRA SFT on Korean office tasks, at the stock file's
Q4_0 types) and a drafter trained for it by Stage 1's recipe (Arm B), and measures Stage 1's drafter once on the
sealed sets (Arm A). Sections 2 to 5 are frozen; Section 6 is frozen once Stage 2 starts on the server. A later change
is a deviation, recorded in Section 8 with its date.

Context: E1 is closed (`docs/e1.md`, 12.7) and E2 Track 1 is closed (project note
`claude/e2-track1-closed-2026-12-05.md`). The kick-off survey of 5 December 2026 is in
`claude/e2-track2-kickoff-2026-12-05.md`. How numbers are labelled here: *measured* (by which run, on which device,
runtime and precision), *reported* (by which source), *counted* (on the mirror, Section 4.4), *computed*
(arithmetic) or *predicted* (by which model). A cell printed as `--` is filled by the protocol.

## 1. The question

E1 ended with Google's own sequential drafter fastest in every runtime, and with a closed runtime (LiteRT-LM) whose
quantised target cost every drafter we trained a third to nine tenths of its accepted drafts (Q3 and Q4,
`docs/e1.md` 11.16 to 11.21). Google has since released QAT checkpoints of Gemma 4 with a matched drafter
(*reported*, ai.google.dev/gemma, June 2026), and llama.cpp runs Gemma 4's drafter natively (`--spec-type
draft-mtp`). Track 2 asks, in an open runtime whose arithmetic can be read and mirrored:

1. **Stage 0:** does the open runtime carry the track (the drafter runs, pays, is exact, and can be mirrored in
   PyTorch), and how large is Q3 there: how much does a drafter that was not trained against the quantised target
   lose on it?
2. **Stage 1:** can we train, on one L4, (a) a sequential drafter and (b) a one-pass drafter that drafts 4 tokens in
   one call (A3-0's design, `docs/e1.md` 11.12), both quantisation-aware against the deployed target, that match or
   beat Google's matched drafter in the engine?
3. **Stage 2:** the same for a target Google does not cover (a Korean-adapted quantised target), with audited
   English and Korean speed numbers.

The novelty claimed, if the results support it (the author, 5 December 2026): Google shipped a sequential MTP
drafter for its stock checkpoints; not a one-pass parallel MTP drafter with QAT, not a public QAT training recipe
for a custom or Korean-adapted quantised target, and not audited bilingual E2B speed numbers.

## 2. The author's decisions (confirmed 5 December 2026, 10:34 KST)

| | Decision |
|---|---|
| T1 | Runtime: llama.cpp pinned at `b13002` = `e339c7d31d5c8eeba9d874277289071a4600c6f3` (4 December 2026). |
| T2 | Target: Google's QAT Q4_0 file (`google/gemma-4-E2B-it-qat-q4_0-gguf`, `gemma-4-E2B_q4_0-it.gguf`); the stock Q4_K_M of the float target as one cell of Stage 0. |
| T3 | Two stages of scope: the stock QAT target first; a Korean-adapted quantised target in Stage 2 if Stage 1 says go. |
| T4 | Drafters keep `Gemma4AssistantForCausalLM`'s shapes, warm-started only from Google's assistants. One-pass + QAT with 4 slots is a primary deliverable. Stage 0 measures the drafter's cost per call and predicts a one-pass cycle against the sequential one; Stage 1 trains both arms. The llama.cpp patch for the one-pass driver is built once the one-pass arm's count times its measured cost beats the sequential arm by at least 5% on the L4 or on the CPU (Section 5.2). |
| T5 | The drafter's precision: its token table in Q4_0, everything else in F16 ("T5"). |
| T6 | Data: 45% English, 45% Korean (KoCommercial-Dataset and kullm-v2 without its Dolly part), 10% format directives. Development pair: IFEval and IFEval-Ko. Sealed sets: No Robots and KITE / KoMT-Bench (with 300 held-out Korean prompts if those hold fewer than 300). The sealed sets are not read in Stage 0 or Stage 1. |
| T7 | Stage 0's gates K0-1 to K0-4 (Section 4.3); Q3's thresholds 0.85 and 0.95; Stage 1's budget 2.5 h (rollouts) + 3 h + 3 h (the two arms). |
| T8 | Server changes: llama.cpp built under `runs/assets/` (with CUDA if a toolkit exists, else Vulkan), and `gguf` (gguf-py) added to text-VPA's `.venv`. |
| T9 | Any patch of llama.cpp lives under `scripts/ncp/`. |

## 3. Definitions

- **The engine** is `llama-server` of `b13002` with one slot, a prompt at a time, greedy (`samplers: ["top_k"]`,
  `top_k: 1`), the prompt given as token ids. A **cell** is one server: one target file, optionally one drafter
  file at a fixed draft length G (`--spec-type draft-mtp --spec-draft-n-max G --spec-draft-n-min 0
  --spec-draft-p-min 0`), optionally synthetic acceptance (`--spec-synth-rates`: every draft accepted, or none).
- **Per request** the engine counts: generated tokens n (the first from the prompt's logits), `predicted_ms` (from
  the first token to the last), accepted drafts A (`draft_n_accepted`) and verification steps V
  (`spec_decode_num_drafts_total`, from `/metrics`), and from its trace log the drafter's own time and its calls
  (`statistics draft-mtp ... dur(b,g,a)`; one drafter decode per drafted token, `common/speculative.cpp`).
- **Rate** = sum of (n - 1) over sum of `predicted_ms`; **speed-up** S = a cell's rate over the plain run's on the
  same prompts (paired bootstrap over prompts, `e0_report.paired_bootstrap`, 10,000 draws, seed 0).
- **Tokens per cycle** tau = 1 + A / V (llama.cpp's mean acceptance length). **Cycle cost** c = tau / S, in plain
  decoding steps (*computed*). A drafter needs tau = b c for a speed-up of b at that G: the **bars** 1.5 c and 2.0 c.
- **A drafter call's cost** c_d = (drafter milliseconds per drafted token) / (plain milliseconds per token). The
  **one-pass cycle** c_1p(G) = c(G) - (G - 1) c_d: a one-pass drafter makes one call per cycle, and the cost model
  assumes that call costs what one sequential call costs (*predicted*; T4).
- **The mirror** (Section 4.4): the released Transformers model whose every weight is the deployed file's
  dequantised tensor, on which a drafter's acceptance is counted in PyTorch.

## 4. Stage 0 (`scripts/ncp/e2_qat_stage0.sh`, `chat_vpa/e2_qat_stage0.py`)

### 4.1 Setup, files and prompts

- **llama.cpp** (`setup`): a shallow clone of tag `b13002` under `runs/assets/llama.cpp/src` (its commit checked
  against T1; the converter and gguf-py come from it); the release's CPU build (`llama-b13002-bin-ubuntu-x64`,
  built on Ubuntu 22.04 like the server; its runtime picks the CPU variant); and a GPU build. The server has CUDA
  13.0's `nvcc` at `/usr/local/cuda/bin`, `cmake` without `ninja`, and no NVIDIA Vulkan driver file (*reported* by
  the author's probe of 5 December 2026; `docs/e1.md` 2.1 had found no `nvcc`, which is not on the PATH). So the GPU
  build is llama.cpp compiled from the pinned source with CUDA: Unix Makefiles, device code for sm_89 only
  (`89-real`), the flash-attention kernels left out (`GGML_CUDA_FA=OFF`: every cell runs with `-fa off`, and with
  them out no context can choose them), the CPU code for this machine (`GGML_NATIVE=ON`), no NCCL, no OpenSSL, and
  the release's identity (build 13002, commit `e339c7d31`); about 10 minutes, once (*predicted*), its log in
  `runs/assets/llama.cpp/build-cuda.log`. Where no `nvcc` is found (PATH, `CUDA_HOME/bin`, `/usr/local/cuda/bin`),
  the release's Vulkan build is tried on the NVIDIA driver (`VK_DRIVER_FILES`); the CUDA release archive is built on
  Ubuntu 24.04 and is not used. A build is accepted only if `llama-server --list-devices` lists the L4 and
  `--version` reports the commit. Without a GPU build setup stops (Stage 0 reads K0-4 and Q3 on the L4;
  `GPU_BACKEND=none` runs the CPU's cells alone). `backend.json` records each build's directory, version and
  devices. gguf-py 0.19.0 is installed from the clone into text-VPA's `.venv` with `--no-deps` (it pins nothing; its
  dependencies numpy, pyyaml, tqdm and requests are already there): with pip, or with `uv pip install --python`
  where the `.venv` has no pip, as on the server (uv writes no cache outside `runs/`).
- **Files** (`models`). Every repository is looked up on the Hub first (canonical id, commit, files with the sha256
  of each LFS file), downloaded at that commit, and every LFS file it holds is hashed against the Hub's
  (`models.json`); a directory E1 downloaded (`.complete` marker) is used as it is and hashed the same way, never
  downloaded over. As found on the Hub's pages on 5 December 2026 (*reported* by huggingface.co):

  | Key | Repository | What Stage 0 uses |
  |---|---|---|
  | `qat` target | `google/gemma-4-E2B-it-qat-q4_0-gguf` | `gemma-4-E2B_q4_0-it.gguf` (3.35 GB; the repository also holds `gemma-4-E2B-it-mmproj.gguf`, 987 MB, not used) |
  | matched drafter | `google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant` | `model.safetensors` (158 MB), tagged `gemma4_assistant` |
  | its float checkpoint | `google/gemma-4-E2B-it-qat-q4_0-unquantized` | `model.safetensors` (10.2 GB), only to compare Google's Q4_0 blocks with Q4_0 of these weights (`QAT_WEIGHTS=1`; described) |
  | float target | `google/gemma-4-E2B-it` | E1's download; converted to BF16 (`bf16`) and then to Q4_K_M (`q4km`) |
  | float drafter | `google/gemma-4-E2B-it-assistant` | E1's download (A1) |
  | Korean development set | `allganize/IFEval-Ko` (dataset) | `data/train-00000-of-00001.parquet`: 342 rows of `key`, `prompt`, `instruction_id_list`, `kwargs` |

  If a repository is not found under its id (as spelt, then in lower case), the step stops and names it; if
  Google's Q4_0 file is not under its registered name, the one Q4_0 GGUF of the repository that is not a projector
  is taken, and none or several stop the step. Each assistant is converted by the pinned converter to F16 and, by
  `llama-quantize --token-embedding-type q4_0 ... F16`, to T5's precision.
- **Prompts** (`prompts`; T6's development pair): the first 32 prompts of IFEval (file order) and of IFEval-Ko (row
  order), each one user turn in the target's chat template with thinking off (E1's `chat_ids`). Subsets by position
  within a language: `dev` all 64; `half` the first 16 of each; `cpu` every fourth from the first (8 + 8);
  `synth` the first 8 of each; `cpu-synth` the first 4 of `cpu` in each. New tokens: 512 per response (256 in the
  synthetic cells).
- **Every server** runs one slot, no prompt cache (`-cram 0`, `cache_prompt: false`), no context checkpoints, no
  automatic fitting, a context of 4,096, **flash attention off** (`-fa off`), the drafter on the GPU with the target
  where there is one (`-ngl 999 --spec-draft-ngl all`), 4 threads on the CPU (E1's C7), Prometheus metrics on and
  the log at trace level. A warm-up request (16 tokens of the cell's first prompt) is not recorded.

  *Flash attention off* is a decision of this registration (Section 8, D2): on the dry run's stand-ins, with flash
  attention on (llama.cpp's default) the CPU build's greedy output for a prompt depended on the requests the
  server had served before it (the same request twice in a row gave different tokens from the second token on),
  so a plain run would not be a reference; with it off, repeated requests and every drafted cell gave the plain
  run's tokens (*measured* on the stand-ins, CPU build, 5 December 2026). Both the plain and the drafted cells run
  with it off, so their ratios are comparable; a deployment default with it on is not measured here.

### 4.2 The cells, in their order

| Cells | Device | Target | Drafter | G | Prompts | Role |
|---|---|---|---|---|---|---|
| `gpu/plain-1` | L4 | `qat` | -- | -- | dev | the reference and the plain rate |
| `gpu/qat-t5-g1..4` | L4 | `qat` | matched, T5 | 1 to 4 | dev | K0-1 to K0-3; the cycle costs and the call cost |
| `gpu/float-t5-g1..4` | L4 | `qat` | float, T5 | 1 to 4 | dev | Q3 |
| `gpu/{qat,float}-f16-g4` | L4 | `qat` | each at F16 | 4 | half | what T5's table costs (described) |
| `gpu/bf16-plain`, `gpu/bf16-{qat,float}-f16-g4` | L4 | `bf16` | -- / each at F16 | 4 | half | the float target (described) |
| `gpu/q4km-plain`, `gpu/q4km-{qat,float}-f16-g4` | L4 | `q4km` | -- / each at F16 | 4 | half | the stock quantisation (T2; described) |
| `gpu/synth-{accept,reject}-g1..4` | L4 | `qat` | matched, T5 | 1 to 4 | synth | a cycle's cost whatever the drafts (described) |
| `gpu/plain-2` | L4 | `qat` | -- | -- | dev, reverse order | drift of the rate; reproducibility of the reference |
| `cpu/plain-1` | CPU | `qat` | -- | -- | cpu | the reference |
| `cpu/qat-t5-g1..4` | CPU | `qat` | matched, T5 | 1 to 4 | cpu | K0-1 to K0-3 on the CPU |
| `cpu/synth-{accept,reject}-g{2,4}` | CPU | `qat` | matched, T5 | 2, 4 | cpu-synth | described |

35 cells; each is skipped once done, and one that stops is run again whole. `mirror` then counts both T5 drafters
on the mirror along the outputs of their L4 cells at G = 4, and the matched one along its CPU cell's (Section 4.4).
*Predicted* time on the server: the L4's cells about an hour (at 5 to 10 ms per plain token: LiteRT-LM's GPU build
of this model took 8.4 ms on the L4, `docs/e1.md` 10.3, *measured* there), the CPU's about half an hour (LiteRT-LM's
CPU build took 30.4 ms per token with 4 threads, ibid.), the mirror 15 to 25 minutes; the first run adds about 30
minutes of downloads (about 14 GB) and conversions.

### 4.3 Readings and gates (registered)

Every gate is read on point values; intervals are reported beside them.

- **K0-1 (the drafter runs).** On a device, every `qat-t5-gG` cell (G = 1 .. 4) finished and drafted. Holds if it
  holds on the L4 or on the CPU. Not holding on both: **stop** (the engine cannot carry the track).
- **K0-2 (it can pay).** On a device, at some G <= 4, 1.5x lies within 1.15 times the matched drafter's measured
  tokens per cycle: 1.5 c(G) <= 1.15 tau(G), i.e. S(G) >= 1.5 / 1.15 = 1.304 (*computed*). Holds if it holds on
  the L4 or on the CPU. On the L4 it is not read if `plain-2` over `plain-1` is outside 1 +- 0.03 (the rate
  drifted). Not holding on both devices: **stop**; the author decides what follows.
- **K0-3 (exactness).** On a device, every `qat-t5-gG` cell (G = 1 .. 4) gives the plain run's tokens on every
  prompt (token identity, the stop token included). Holds if it holds on the L4 or on the CPU. It is not a stop:
  if it holds on neither, every speed-up of the track is labelled "not token-identical" (E1's rule: "lossless" is
  never said without exactness in that runtime and precision). Every other drafted cell's exactness against the
  plain run of its own target is described, and so is `plain-2` (reverse order) against `plain-1`: if those
  differ, the reference depends on the server's history and K0-3's partings on that device are not attributed to
  drafting alone.
- **K0-4 (the mirror is the engine).** Along the responses of each T5 drafter's L4 cell at G = 4: the mirror's
  accepted drafts per verification step (counted with the CPU backend's activation rules, Section 4.4) over the
  engine's (A / V), inside [0.95, 1.05] for both drafters. Not holding: **stop** (Stage 1 would train against a
  target that is not the engine's). Not read if a drafter accepted nothing in the engine. The weights-only count,
  the other G and the CPU are described.
- **Q3 (its size on the deployed file).** kappa = the float drafter's accepted drafts per cycle over the matched
  drafter's, both at T5, on the L4 and Google's Q4_0 file, at G = 4 (paired bootstrap; English and Korean
  described). **Big** if kappa <= 0.85, **small** if kappa >= 0.95, **between** otherwise. Not a stop. Big: QAT
  of a drafter against the deployed target is worth its cost in this runtime, and Stage 1's arms train against the
  mirror with T5's fake quantisation as the main line. Small: Q3 is small in GGUF on the stock target; Stage 1
  still trains both arms (the one-pass arm is a primary deliverable, T4), but the QAT claim is reported as small for
  the stock target and the QAT question moves to Stage 2's target (T3). Between: described, Stage 1 as planned.
  Described beside it: the same ratio at F16, on the Q4_K_M file, and on the BF16 file the matched drafter over
  the float one.
- **For Stage 1** (described, no gate): the cycle costs c(G), the bars 1.5 c and 2.0 c, the call cost c_d, the
  one-pass cycle c_1p(G) and its bar 1.5 c_1p (*predicted*), on both devices; the synthetic cells' cycle costs
  against the real ones'.
- **Verdict.** K0-1 not holding: stop. K0-2 not holding: stop, the author decides. K0-4 not holding: stop. A gate
  not read: incomplete. Otherwise go: Stage 1's registration is drafted, with the speed-ups labelled by K0-3.

### 4.4 The mirror (`chat_vpa/e2_qat_gguf.py`, `chat_vpa/e2_qat_quant.py`)

The mirror is `google/gemma-4-E2B-it` in Transformers (float32, text only) with every parameter and buffer replaced
by the tensor llama.cpp reads from Google's Q4_0 file, dequantised by gguf-py (names mapped as the pinned
converter maps them; the mapping refused if a tensor of the file finds no parameter or a matrix finds no tensor);
each drafter's directory gets the weights of its T5 file the same way. A drafter is counted along an engine cell's
own responses with E1's machinery (`e1_train.choice_hits`: the accepted prefix's keys at every position), with
three things set to llama.cpp's:

- the drafter's choice is the best token over the whole vocabulary (`common/speculative.cpp` drafts the top
  candidate of its full logits);
- its sliding layers see the W - 1 keys before the query (`llama_hparams::is_masked_swa`: masked if q - p >= W),
  where Transformers' first cycle hands it W + 1 (`e1_train.visibility`);
- the accounting is the server's (`engine_walk`): a cycle that starts with n_gen tokens generated drafts
  min(G, budget - n_gen - 1) tokens and is no verification step if that is 0; a response that a stop token ended
  may accept that token as a draft.

**Engine inputs** (registered for K0-4): every matrix of the target and of the drafter, and the drafter's output
layer, takes its input as llama.cpp's CPU backend hands it to the type of its weight (`vec_dot_type`): a Q8_0
input with AVX2's rounding for Q4_0, Q8_0 and the other 32-blocks, a Q8_K input (`quantize_row_q8_K_ref`) for
k-quants, float16 or bfloat16 rounding for those weights. Not simulated, and named as the mirror's known
differences: the KV cache's float16 storage, the GPU backends' own activation rules (CUDA's Q8_1, Vulkan's paths),
the order of summation in every kernel, and the drafted tokens accepted after a stop token (at most G - 1 per
response). The weights' quantisers are GGML's bit for bit (tested against gguf-py's transcription of
`ggml-quants.c`), and so are the activation rules (tested against per-block loops).

### 4.5 What Stage 0 does not do

It trains nothing, builds no llama.cpp patch, and reads neither sealed set (No Robots, KITE, KoMT-Bench) nor any
IFEval prompt beyond the first 32 of each language. It measures no laptop or phone. Its speed-ups are for llama.cpp
`b13002`, one slot, flash attention off, greedy, 512 new tokens, on the L4 with the GPU build that setup accepted
and on the server's CPU with 4 threads; none is carried to another runtime or device.

### 4.6 Running it, and what comes back

```bash
bash scripts/ncp/e2_qat_stage0.sh          # tmux session e2-qat: setup, models, prompts, gpu, cpu, mirror, read
bash scripts/ncp/e2_qat_stage0.sh show     # runs/e2-qat/stage0/stage0.md: what the author pastes back
```

Outputs under `runs/e2-qat/stage0/`: `models.json` (repositories, commits, hashes, inventories), `prompts.jsonl`,
`cells/<device>/<cell>/` (each request's record, the server's log), `mirror.json`, `stage0.json` and `stage0.md`
(the readings). Downloads and conversions stay under `runs/assets/` (`llama.cpp/`, `models/`, `e2-qat/gguf/`).

### 4.7 The dry run (sandbox, 5 December 2026)

`bash scripts/ncp/e2_qat_stage0.sh dry` runs setup (the CUDA build included, so that a failed build stops before
the run) and then the whole pipeline on stand-ins (`e2_qat_stage0.build_tiny`): a 7-block Gemma 4 with E2B's
features in the layout llama.cpp supports, converted, quantised to Q4_0, BF16 and Q4_K_M by the pinned tools; two
assistants of Google's shape whose drafts depend on their input token alone (one copies it; the other is the same
with noise in its table); 8 English and 8 Korean requests; the L4's cells on the GPU build (in the sandbox, which
has no GPU, the CPU build stood in for it); 96 new tokens; the mirror on the CPU. It checks the code, not Gemma 4: every cell finished, the
gates were read, the mirror's accepted drafts per step equalled the engine's exactly for every drafter and G
(parity 1.000: the stand-ins' drafts do not depend on the arithmetic, so this checks the accounting and the
mapping, not the arithmetic), and the readings rendered. It also found the history dependence with flash
attention on (4.1). With it off, `plain-2` in reverse order gave `plain-1`'s responses on all 16 prompts, while
the drafted cells parted from the plain run on a few prompts in some runs (4 of 64 prompt-runs in one): at the
random stand-in's near ties a batched verification and a single decode can choose different tokens, which is what
K0-3 measures on Gemma 4 (*measured* on the stand-ins, CPU build; not a property of Gemma 4).
`tests/test_e2_qat_stage0.py` runs a shorter dry run where llama.cpp is set up.

### 4.8 Stage 0 read (5 December 2026, on the server; the author's paste of `stage0.md` at 17:18 KST)

Stage 0 ran on `e2-qat` at `14ef2d7`: setup compiled llama.cpp `b13002` with CUDA 13.0 for the L4 in 8 minutes
(`llama-server --list-devices` lists CUDA0, the NVIDIA L4), the dry run finished 35 of 35 cells, and the run all of its
cells, the mirror and the reading (*measured* there; the full tables are in `runs/e2-qat/stage0/stage0.md` on the
server). By the rules of Section 4.3:

| Gate | Reading | |
|---|---|---|
| K0-1 | holds | `draft-mtp` ran Google's matched drafter at every G on both devices |
| K0-2 | holds on the L4 | best at G = 2: 1.398x over plain, K0-2's ratio 1.5 / 1.398 = 1.073 <= 1.15 (*measured*); on the CPU the best ratio was 1.728, i.e. a best speed-up of 1.5 / 1.728 = 0.868 (*computed* from the measured ratio): on the CPU with 4 threads the matched drafter costs |
| K0-3 | **does not hold** | on neither device is every `qat-t5-gG` cell token-identical to the plain run; `plain-2` (the prompts in reverse order) gave `plain-1`'s responses on 64 of 64 prompts, so the reference is reproducible and the partings come from drafting (a batched verification and a single decode choose differently at near ties). Every speed-up of the track is labelled **not lossless** |
| K0-4 | holds | the mirror's accepted drafts per verification step over the engine's at G = 4: 1.005 for both T5 drafters (registered); 0.996 to 1.039 over every G and both input modes (described) |
| Q3 | **big** | the float assistant's accepted drafts per cycle over the matched one's at T5, G = 4, on the L4: 0.760 (English 0.800, Korean 0.729; *measured*) |

Described: Google's Q4_0 file is Q4_0 of its float QAT checkpoint, 1.0000 of its 58.2 million blocks identical
(`compare_checkpoint`). Verdict: **go, but no device configuration is token-identical (K0-3): every speed-up is
labelled not lossless.** What it means for Stage 1 (Section 4.3's consequences): Q3 is big, so QAT of a drafter
against the deployed target is worth its cost in this runtime, and Stage 1's arms train against the mirror with T5's
fake quantisation as the main line; the mirror is the engine to within half a percent (K0-4), so a count on it stands
for the engine's acceptance; and the drafter pays on the L4 and costs on the CPU, so Stage 1's registered speed
readings are the L4's, the CPU's described (and read for T4's gate, Section 5.5).

Setup found one more package missing: gguf-py's `requests` was not in text-VPA's `.venv` (4.1 assumed it was); the
author added it on 5 December 2026 (`~/.local/bin/uv pip install --python ~/text-VPA/.venv/bin/python requests`), and
setup now adds a missing dependency of gguf-py the same way (Section 8).

## 5. Stage 1 (registered 5 December 2026; `scripts/ncp/e2_qat_stage1.sh`)

Section 1's second question, on the deployed target: can we train, on one L4, a sequential drafter and a one-pass
drafter that drafts 4 tokens in one call, both quantisation-aware against Google's Q4_0 file, and how close do they
come to Google's matched drafter in the engine? Built and dry-run in the sandbox on 5 December 2026 (5.8), run on the
server and read on 6 December 2026 (5.10); the author confirmed the rules of 5.5 as written.

### 5.1 What Stage 0 and the author changed in the sketch

- **The starting point (the author, 17:18 KST).** Both arms start from Google's **float** assistant
  (`google/gemma-4-E2B-it-assistant`, E1's A1), the one whose loss on the deployed file Q3 measured (0.760), not from
  the matched QAT assistant as the sketch had it. T4 holds (warm-started only from Google's assistants). Google's
  QAT assistant is the reference to match or beat, the float assistant quantised after training (its T5 file,
  Stage 0's `float-t5`) the baseline to beat: Stage 1 asks whether a public recipe recovers what Google's own QAT
  recovered.
- **Q3 is big** (4.8): the arms train against the mirror with T5's fake quantisation as the main line (4.3).
- **K0-3 does not hold**: every speed-up of Stage 1 is labelled not lossless, and each drafted cell's exactness
  against the plain run is described.
- **The CPU**: the matched drafter costs there (0.868 at its best G, *computed*), so the registered speed readings are
  the L4's; the CPU's cells are measured for T4's gate (5.5, U4) and described.

### 5.2 Data (T6, T7; `chat_vpa/e2_qat_data.py`, `chat_vpa/e2_qat_rollouts.py`)

- **Sources** (`e2_qat_stage1 data`; each looked up on the Hub, downloaded at that commit unless a finished download
  is there, every LFS file hashed against the Hub's: `RUN/data.json`). English, E2's three: UltraChat-200K
  `train_sft` (the first user turn; E1's download), databricks-dolly-15k (the instruction, then its context) and
  CodeAlpaca-20k (the instruction, then its input; E2's downloads). Korean (T6): `MarkrAI/KoCommercial-Dataset` (the
  instruction, then its input) and `nlpai-lab/kullm-v2` without its Dolly part (rows whose `id` is `dolly_{idx}`;
  15,009 of its 152,630 rows, *reported* by the dataset's viewer; the instruction, then its input). A row qualifies
  if its prompt is not blank, has at most 4,000 characters (English; E2's rule) or 2,000 (Korean: about as many
  tokens), and is not the text of an IFEval or IFEval-Ko prompt (whitespace normalised; the development pair).
  The sealed sets (No Robots, KITE, KoMT-Bench) are opened nowhere in Stage 1: they are other sources than every
  training prompt, and no text of theirs is compared (E2's `no_robots` directory beside Dolly is not read).
- **The mix** (`RUN/prompts`): 18% UltraChat, 13.5% Dolly, 13.5% CodeAlpaca (English 45%, E2's 40/30/30), 22.5%
  KoCommercial, 22.5% kullm-v2 (Korean 45%), 5% English and 5% Korean format directives: a prompt of the same sources
  (English: chat, instruction and code in turn; Korean: the two in turn) with a directive appended (English: E2's
  twelve and one that asks for Korean, code prompts E2's four; Korean: twelve written for Stage 1, the Korean
  counterparts of E2's, and one that asks for English; the file keeps them as escapes). Each source's qualifying rows
  are taken in a seeded order of their own (D9), and the domains are interleaved by E2's deficit rule, so every prefix
  of the mix holds these shares. 60,000 prompts are listed; the first 256 are the held-out set of the training
  curves. `manifest.json` records every count of what each source left out, the rows the mix took, the directives and
  every file's sha256.
- **Rollouts** (`RUN/rollouts`): the engine's own greedy continuations of the deployed target: `llama-server` of
  `b13002` (the CUDA build Stage 0 accepted) with Google's Q4_0 file, flash attention off, 32 slots of 3,072 tokens
  served at once, the prompt as token ids in the chat template (thinking off), up to 1,024 new tokens, stopping at the
  model's end-of-generation tokens (D13). A prompt longer than 2,047 tokens is left out and counted. The held-out
  prompts first, then the training prompts in the mix's order, for **2.5 hours** (T7) of writing time; then no request
  is started, the running ones finish, and what is written is a prefix of the mix. A batched decode can choose
  another token than a single one at a near tie (K0-3 found such partings between the engine's own configurations):
  a rollout is the engine's greedy continuation under batching, not token for token a plain cell's. Stored per
  rollout: E1's fields (`prompt_ids`, `response_ids`, `stop_id`), its number, domain, language, source row, stop type
  and decoded text. **Gate (T7): fewer than 6,000 training rollouts written when the writer ends: Stage 1 stops.** How
  many 2.5 hours give is not predicted here (no batched rate of this engine was measured); the writer prints the
  measured rate with every chunk.

### 5.3 The two arms (T4, T5; `chat_vpa/e2_qat_train.py`)

- **The target** is the mirror of Google's Q4_0 file (4.4), frozen, in bfloat16 as E1's trainer runs its target (S5,
  S8), without llama.cpp's activation rules (D8).
- **The drafter** starts from Google's float assistant and trains in float32, its forward pass T5's arithmetic with
  every rounding passed straight through in the backward pass (D11): each matrix that T5's file stores in F16 has its
  weight and its input rounded to float16; the token table, which is the drafter's output layer (tied; the drafter's
  inputs are the target's embeddings), is Q4_0 of its float16 values, as `convert_hf_to_gguf.py --outtype f16` and
  `llama-quantize --token-embedding-type q4_0 ... F16` make it, with its input in Q8_0 (the CPU's rule for a Q4_0
  matrix; CUDA's Q8_1 rounds halves away from zero); one-dimensional weights stay float32. Which matrix is which comes
  from Google's own T5 file of the float assistant (Stage 0's `float-t5`). **Start check:** before the first step,
  every weight the forward pass uses must equal that file's dequantised tensor bit for bit, so step 0 is the
  post-training-quantised baseline Q3 measured; a run whose start is not exact stops.
- **What llama.cpp drafts** decides the loss and the curves: the best token over the whole vocabulary (the converter
  drops the centroid layer), so the cluster term is off and the held-out curves read are `hit_overall_k` and
  `overall_tokens_per_cycle_G`; the drafter's sliding layers see llama.cpp's W - 1 keys (4.4).
- **`seq`**: E1's A2, Google's drafter unrolled over 4 depths on the accepted path (G <= 4 in the engine).
  **`onepass`**: E1's A3-0 with 4 slots and `slot_input=add` (11.12 of `docs/e1.md`): one call drafts 4 tokens, slot j
  taking x_q's embedding plus a learned code and a learned depth vector, both zero at the start, so every slot starts
  as the float assistant's depth 1. It starts from the float assistant too (D10), so the two arms differ in their
  drafting form only and train on the same rollouts in the same order for the same time.
- **Optimisation**: E1's S8: AdamW (0.9, 0.999) at 1e-4 without weight decay, warm-up over 3% of the steps, cosine
  decay to zero, gradients clipped at norm 1, batches of 16 rollouts, a seeded order per epoch (the same for both
  arms), micro-batches halved on running out of GPU memory (the same gradient).
- **The horizon (T7: 3 hours per arm, D12).** A timing run of 30 steps in a directory of its own measures the seconds
  per step after the first 10 and one held-out evaluation; the run takes steps = (3 h x 3,600 x 0.9 - 4
  evaluations) / seconds per step, at most 4 passes over the rollouts. A guard ends a run at 1.15 times its budget,
  evaluates and saves (`training.json` says so). The final checkpoint is the one exported and measured
  (agreement 3).

### 5.4 Export, cells and counts (`chat_vpa/e2_qat_stage1.py`)

- **Export** (`export`): each arm's final directory converted as Stage 0 converted Google's assistants (the pinned
  converter to F16, then `llama-quantize --token-embedding-type q4_0 ... F16`: T5) and mirrored back. **Export check:**
  the trained drafter's T5 forward pass against the mirror of its exported file, weight by weight; not exact: the
  export stops. The one-pass arm's code and depth vectors stay in its `realiser.pt` (llama.cpp has no one-pass driver
  without T4's patch; the counts read them from there).
- **Cells** (each Stage 0's server: one slot, flash attention off, greedy, 512 new tokens; Stage 0's prompts):

  | Cells | Device | Drafter (all at T5, on Google's Q4_0 file) | G | Prompts |
  |---|---|---|---|---|
  | `gpu/plain-1` | L4 | -- | -- | dev (64) |
  | `gpu/qat-t5-g1..4` | L4 | Google's QAT assistant (the reference to match) | 1 to 4 | dev |
  | `gpu/float-t5-g1..4` | L4 | Google's float assistant (the post-training-quantised baseline) | 1 to 4 | dev |
  | `gpu/seq-t5-g1..4` | L4 | the sequential arm | 1 to 4 | dev |
  | `gpu/plain-2` | L4 | -- | -- | dev, reverse order |
  | `cpu/plain-1` | CPU, 4 threads | -- | -- | cpu (16) |
  | `cpu/qat-t5-g1..4`, `cpu/seq-t5-g1..4` | CPU, 4 threads | Google's QAT assistant, the sequential arm | 1 to 4 | cpu |

  Google's assistants are measured again in Stage 1's session (D14), so every comparison is within one session;
  `gpu/plain-1` against Stage 0's `gpu/plain-1` is described (the reference reproduced across sessions).
- **Counts** (`count`; float32, the CPU backend's activation rules: K0-4's setting): Google's two assistants, the
  sequential arm and the one-pass arm, each at T5 on the mirror, along the L4's plain responses (`engine_walk`: the
  server's accounting); and the sequential arm along its own `gpu/seq-t5-g4` cell, against the engine's counters (the
  exported file's parity with the mirror; described).

### 5.5 Readings (drafted 5 December 2026; confirmed as written by the author on 6 December 2026)

Read on point values, intervals (paired bootstrap over prompts, 10,000 draws, seed 0) reported beside them, except
where a rule names an interval. "Accepted drafts per step" is A / V of 3 (the engine's counters).

- **U1 (the arm beats its start).** The sequential arm's accepted drafts per step over the float assistant's at G = 4
  on the L4 (*measured*): **holds if the interval's lower end is above 1.**
- **U2 (Q3's gap recovered).** r = (a_seq - a_float) / (a_qat - a_float), the accepted drafts per step at G = 4 on the
  L4 of the arm, the float assistant and Google's QAT assistant (*measured*; paired bootstrap): 0 at the float
  assistant, 1 at Google's. Beside it the arm over Google's: it **matches** Google's QAT assistant if that ratio is at
  least 0.95, and **beats** it if its interval's lower end is above 1.
- **U3 (speed; described).** On each device, the arm at its best G over Google's QAT assistant at its best G, the
  ratio of their rates (*measured*; best G by the point speed-up over plain).
- **U4 (T4's one-pass gate).** On each device, the one-pass arm's predicted speed-up at G is tau_1p(G) / c_1p(G):
  tau_1p its tokens per cycle counted on the mirror along the L4's plain responses, c_1p(G) = c(G) - (G - 1) x call
  with c(G) and call the sequential arm's own cycle cost and call cost measured on that device (3; *predicted*).
  **Holds on a device if its best prediction over G is at least 1.05 times the sequential arm's best measured
  speed-up there**; T4's patch (under `scripts/ncp/`, T9) is built if it holds on the L4 or the CPU, and otherwise the
  one-pass arm is reported by its count and its prediction. The same model applied to the sequential arm's own count
  is shown beside it (how well it reproduces a measurement). On the CPU the model is optimistic: one call over G slots
  computes G rows of the full-vocabulary output product, which dominates a drafter call there, where one sequential
  call computes one.
- **U5 (described).** U2's quantities per language.
- **Verdict.** U1 not read: incomplete. **U1 does not hold: stop** (QAT on the engine's rollouts does not even improve
  the float assistant on the deployed file). **U1 holds and r >= 0.5: go**, Stage 2's registration is drafted.
  Otherwise partial: the author decides. Described beside it: every drafted cell's exactness against its plain run,
  `plain-2`'s drift and reproducibility, the export's parity, the training curves and the rollouts' summary.

### 5.6 What Stage 1 does not do

It reads no sealed set and no IFEval or IFEval-Ko prompt beyond Stage 0's 32 of each, builds no llama.cpp patch
(U4 decides), trains no target, and measures no laptop or phone. Its speed-ups are for llama.cpp `b13002`, one slot,
flash attention off, greedy, 512 new tokens, on the L4 with the CUDA build Stage 0 accepted and on the server's CPU
with 4 threads; none is carried to another runtime or device, and none is lossless (K0-3).

### 5.7 Running it, and what comes back

```bash
bash scripts/ncp/e2_qat_stage1.sh dry      # the CPU only, about 2 minutes: the pipeline on stand-ins (5.8)
bash scripts/ncp/e2_qat_stage1.sh          # tmux session e2-qat1: check, data, prompts, rollouts, seq, onepass,
                                           # export, gpu, cpu, count, read
bash scripts/ncp/e2_qat_stage1.sh show     # runs/e2-qat/stage1/stage1.md: what the author pastes back
```

*Predicted* time on the server: about 10.5 hours (the downloads a few minutes; the rollouts 2.5 h; each arm 3 h plus
a timing run of a few minutes and the target's mirror, about 10 minutes each; the export minutes; the cells about 1.2
hours, from Stage 0's registered per-token times of 5 to 10 ms on the L4 and 30 ms on the CPU; the counts about 20
minutes). Every part is skipped once
done and resumes where it stopped (the rollouts by their chunks, the arms from `last.pt`). Outputs under
`runs/e2-qat/stage1/`: `data.json`, `prompts/`, `rollouts/` (`summary.json`, `gate.json`), `train/{seq,onepass}/`
(timing, metrics, `final/`), `export/{seq,onepass}/` (the GGUF files, their mirror, `export.json`), `cells/`,
`count.json`, `stage1.json` and `stage1.md`.

### 5.8 The dry run (sandbox, 5 December 2026)

`bash scripts/ncp/e2_qat_stage1.sh dry` runs the whole pipeline on the CPU on Stage 0's stand-ins (4.7) and five tiny
sources: the mix (120 prompts and 16 held out), the rollouts in llama.cpp's CPU build with 4 slots, a timing run and
a short run of each arm, both exports, the 23 cells with the CPU build standing in for the GPU build, the counts and
the reading (1.5 minutes in the sandbox). It checks the code, not Gemma 4: the start check was exact for both arms
(44 weights each: T5's fake quantisation is the converter's and `llama-quantize`'s arithmetic bit for bit on the
stand-ins), both exports were exactly the trained forward pass, every cell finished, the one-pass arm was counted
through its realiser, and the readings rendered (*measured* on the stand-ins; no number is about Gemma 4).
`tests/test_e2_qat_stage1.py` runs a shorter dry run where llama.cpp is set up.

### 5.9 Stage 2 (sketch; T3)

Superseded by Section 6 (registered 6 December 2026). The sketch had a Korean-adapted target and a protocol run on the
sealed sets; Section 6 keeps both, with the target adapted to Korean office work (the author's deployment) and the
sealed sets read once by Stage 1's drafter (Arm A).

### 5.10 Stage 1 read (6 December 2026, on the server; the author's paste of `stage1.md`)

Stage 1 ran on `e2-qat` at `0f0e825` and finished every part: 9,273 training and 256 held-out rollouts in 2.52 h
(mean response 552 tokens; 4,637 Korean, 4,636 English), the sequential arm 1,234 steps and the one-pass arm 1,218 steps
in 2.60 h each (the guard not reached; step 0 exactly T5's file and the export exactly the trained forward pass for
both), the 23 cells, the counts and the reading (*measured* there; the tables are in
`runs/e2-qat/stage1/stage1.md` on the server). Plain decoding of Google's Q4_0 file on the L4: 127.5 tok/s (7.84 ms
per token); `plain-2` (reverse order) drifted to 0.991 [0.989, 0.992] and gave `plain-1`'s responses on 64 of 64
prompts, which reproduced Stage 0's plain run on 64 of 64. By the rules of 5.5:

| Reading | Value (L4 unless named) | |
|---|---|---|
| U1 | the arm over the float assistant, accepted drafts per step at G = 4: 1.242 [1.186, 1.297] (*measured*) | holds |
| U2 | r = 0.766 [0.615, 0.896] of Q3's gap (accepted drafts per step 0.754 -> 0.936, Google's QAT assistant 0.992); the arm over Google's 0.944 [0.907, 0.976] (*measured*) | recovers most of the gap; does not match Google's (>= 0.95) |
| U3 | the arm at G = 2 over Google's QAT assistant at G = 2: rate 0.973 [0.961, 0.983]; CPU, both at G = 1: 1.017 [0.979, 1.053] (*measured*) | described |
| U4 | one-pass predicted 1.280 at G = 2 against the arm's best measured 1.365 (ratio 0.938); CPU 0.833 against 0.861 (0.967) (*predicted* over *measured*) | **does not hold** on either device |
| U5 | recovery English 0.511 (per step 0.777 -> 0.876, Google's 0.971), Korean 0.917 (0.736 -> 0.987, Google's 1.010) | described |

Best speed-ups over plain decoding on the L4, each at its best G = 2 (*measured*): Google's QAT assistant 1.403
[1.374, 1.433], the arm 1.365 [1.332, 1.398], the float assistant 1.278 [1.247, 1.310]; on the CPU (4 threads) every
drafter costs (the arm 0.861 [0.834, 0.890] at G = 1, Google's 0.847). Drafted cells identical to the plain run: 10 or
11 of 64 prompts on the L4, 3 of 16 on the CPU (K0-3: not lossless). On the mirror (*counted*, G = 4, along the L4's
plain responses): Google's QAT assistant 0.980 accepted drafts per step, the arm 0.916, the float assistant 0.745, the
one-pass arm 0.576 (its tokens per cycle 1.461, 1.559, 1.575, 1.576 at G = 1 to 4: slots 2 to 4 add little; held-out
`hit_overall_4` 0.125 at the end). The exported arm in the engine against the mirror along its own G = 4 cell: engine
0.936, mirror 0.942, parity 1.006 [1.002, 1.010] (described). The cost model of U4 reproduced the arm's own measured
speed-ups within 1% at every G on the L4 and within 2.5% on the CPU (L4 at G = 2: 1.354 *predicted* against 1.365
*measured*; *computed* from the table of `stage1.md`).

**Verdict: go for Stage 2** (U1 holds and r >= 0.5). **T4 is not met:** the one-pass arm is reported by its count and
its prediction, and no llama.cpp patch is built (T9's directory under `scripts/ncp/` holds none). What it means for
Stage 2 (6.1): a public recipe (rollouts of the deployed file, QAT of a drafter against its mirror at T5) recovers
three quarters of what Google's own QAT recovered on a target Google trained its drafter for, and nine tenths on
Korean, in 2.6 hours on one L4; whether it beats Google's drafter is a question for a target Google's drafter was not
trained for, which Stage 2's Arm B builds.

## 6. Stage 2 (registered 6 December 2026; `scripts/ncp/e2_qat_stage2.sh`)

Section 1's third question, as the author scoped it on 6 December 2026: on a target that Google's drafters were not
trained for, does a drafter trained by Stage 1's recipe pay over plain decoding and beat Google's QAT assistant in the
engine? **Arm B** (primary) builds that target, a Korean security and office assistant (Google's QAT checkpoint after a
LoRA SFT on Korean office tasks in house formats, merged and quantised to Q4_0 at the stock file's types), rolls it
out, continues Stage 1's sequential arm on its rollouts against its mirror, and measures it on the L4. **Arm A**
(secondary) measures Stage 1's sequential arm once on the sealed sets. **P1**: a bundle of the final files and the
commands that measure them on the author's own machines. Built and dry-run in the sandbox on 6 December 2026 (6.10);
not run on the server. The author asked for this build to run without a stop for his confirmation (6.1); the rules of
6.6 are registered here before the run, and he may amend them before `read` runs (the run itself does not depend on
them).

### 6.1 The author's decisions (6 December 2026) and what Stage 1 changed

- **U1 to U5 are confirmed as written, and the one-pass patch (T4, T9) is closed** (5.10): the one-pass arm is reported
  by its count and its prediction; Stage 2 has no one-pass arm.
- **Every speed-up stays labelled not lossless** (K0-3); `e0` (`c70a49d`) and `e2-dflash` (`fc8303a`) are not touched.
- **The deployment targets are Apple-silicon MacBooks (Metal) and local GPU PCs (CUDA, Vulkan)**, for a Korean security
  and office assistant. Stage 2 has **no CPU cells** (Stage 1: every drafter costs on the server's CPU, the arm 0.861 at
  best); the L4's cells are the registered measurement, and P1 carries the files to the author's machines.
- **The budget**: about 10 to 12 hours of the L4 at most, ideally 6 to 10; every part resumable and skipped once done;
  `dry`, a tmux session `e2-qat2` and `show`; Stage 0's and 1's setup kept (llama.cpp's CUDA build, gguf-py through uv).
- **Arm B**: a LoRA SFT of Gemma 4 E2B on Korean office tasks derived from clean public or synthetic, structured data
  (no fragile, unknown Hub repositories), merged and quantised to Q4_0 with the checks of Stages 0 and 1, a
  format-adoption and no-collapse check, its own rollouts, the sequential drafter trained on them for about 2.5 to 3
  hours and exported with the bit-exact checks; measured on the L4 on held-out office prompts and development prompts
  against plain decoding, Google's QAT assistant and the float assistant (post-training quantised). Gates: ours beats
  plain decoding and Google's QAT assistant, and the mirror's parity with the engine lies in [0.95, 1.05].
- **Arm A**: Stage 1's sequential arm on the sealed sets (No Robots, KITE, KoMT-Bench), once, against plain decoding,
  the float assistant and Google's QAT assistant, without crowding Arm B's budget.
- **P1**: a bundle step that lists the final GGUF files to copy and gives ready-to-run llama.cpp commands for macOS
  (Metal) and a CUDA PC.

### 6.2 Arm B's target (`chat_vpa/e2_qat_office.py`, `chat_vpa/e2_qat_target.py`)

- **The office tasks** (D15). Seven kinds, each prompt an instruction, a blank line and an input rendered from a random
  record, its gold response computed from the record by a fixed rule in a house format (no model wrote any of it):
  `meeting` (notes to minutes: header lines, numbered decisions, an action table), `email_json` (an email to a JSON
  object with fixed Korean keys), `incident_json` (a security analyst's note to an incident record in JSON),
  `expense_report` (a JSON record to a report with a table and its total), `policy_qa` (a travel-expense rule and a
  question to an answer with its article and arithmetic), `pii_mask` (a support log with fake personal data, masked by
  the house rule, with counts) and `todo` (a manager's message to a checklist sorted by due date). Every name, number,
  address and phone number comes from fixed lists and a seeded generator (none is a real person's); Korean particles
  follow the last syllable (digits read in Sino-Korean). Each kind has three phrasings for training and a fourth held
  out: the measurement's tasks (`split eval`) use it for every second task of a kind. A JSON kind scores 1 if the
  response holds a JSON object (fenced or not) equal to the gold object; a text kind scores 1 if every non-empty line
  of the gold response appears among the response's lines in order (other lines allowed); the share of gold lines
  found is reported beside it. [Since 6 December 2026 F1 reads the content rule and this house rule is read beside it:
  6.13, D29.] Seeds: `sft` and `sft-heldout` (the SFT), `rollout` and `rollout-heldout` (Arm B's
  rollouts), `eval` (the 64 measured).
- **The base** (D16): Google's QAT float checkpoint (`google/gemma-4-E2B-it-qat-q4_0-unquantized`, Stage 0's download,
  bfloat16), whose Q4_0 is Google's stock file (4.8: 1.0000 of its blocks), so that the custom file and the stock file
  differ by the fine-tune alone.
- **The SFT data** (`e2_qat_target data`): 6,000 office tasks (seed `sft`) and 6,000 replayed rollouts (Stage 1's first
  6,000 training rollouts: the stock file's own greedy responses to Stage 1's bilingual mix, in its order), alternated;
  held out, 64 office tasks (seed `sft-heldout`) and Stage 1's first 64 held-out rollouts. An example is the prompt in
  the chat template (one user turn, thinking off), the response and its stop token (an office response ends with the
  stop token that ended most replayed responses: the end of the turn); the prompt is not scored.
- **The SFT** (`e2_qat_target train`; D17): LoRA of rank 16, alpha 32 on q, k, v, o, gate, up and down of every decoder
  layer of the text model (a layer that reuses another's keys and values has no k and v), A seeded Gaussian over the
  square root of its fan-in, B zero, so step 0 is the base; the base frozen in bfloat16, the factors in float32. The
  loss is the cross-entropy of the response and its stop token under Gemma 4's soft-capped logits (cap 30), in chunks
  of 512 rows recomputed in the backward pass. AdamW (0.9, 0.999) at 2e-4 without weight decay, warm-up over 3% of the
  steps, cosine decay to zero, gradients clipped at norm 1, batches of 16 examples run as micro-batches of at most
  8,192 padded tokens (halved on running out of GPU memory; each micro-batch's loss over the whole batch's scored
  tokens, so the gradient is the batch's, tested), the text model's layers recomputed in the backward pass. A timing
  run of 20 steps; the run takes steps = (1 h x 3,600 x 0.9 - 3 evaluations) / seconds per step, at most one epoch; a
  guard at 1.15 h. The final adapter is the one merged (agreement 3).
- **Merge** (`merge`): each adapted matrix becomes W + (alpha / rank) B A, computed in float32 and stored in the
  checkpoint's own dtype in a copy of the base's files; every other tensor and file is copied unchanged (tested: the
  merged checkpoint is the adapted model).
- **Quantise** (`quantize`): the pinned converter writes the merged checkpoint at its own precision (bfloat16:
  lossless), then `llama-quantize` writes Q4_0 with every tensor that the stock file does not hold in Q4_0 given the
  stock file's type (`--tensor-type-file` of anchored names, and `--token-embedding-type`); the intermediate file is
  deleted. Amended 6 December 2026 (6.11, D26): a tensor that `llama-quantize` never converts (`per_layer_model_proj`)
  and leaves in BF16 where the stock file holds F16, or the other way round, is then cast in place, rounding to
  nearest even. B0 (6.6) checks the result; if B0 does not hold, Arm B ends there.
- **Not quantisation-aware** (D18): the SFT trains float weights; the format gate and every cell read the Q4_0 file
  itself, so what quantising the merged weights costs is inside what they measure.

### 6.3 Arm B's drafter (`chat_vpa/e2_qat_rollouts.py`, `chat_vpa/e2_qat_train.py`)

- **Rollouts** of the custom file: Stage 1's writer and settings (5.2: 32 slots of 3,072 tokens, up to 1,024 new tokens,
  the held-out prompts first, resumable) with `--target` the custom file, on office tasks (seed `rollout`, the training
  phrasings) alternating with Stage 1's mix in its order from the first prompt after the last that Stage 1 rolled out
  (D19: prompts that neither Stage 1's arm nor the SFT's replay saw); held out, 64 office tasks (seed
  `rollout-heldout`) and Stage 1's first 64 held-out prompts. A prompt that repeats (whitespace normalised) one of Arm B's measured prompts or
  an earlier one is left out and counted. **1.5 hours** of writing time (D20); **gate: fewer than 3,000 training
  rollouts end Arm B.**
- **The arm `seq2`** (D21): Stage 1's sequential arm continued. It starts from Stage 1's `train/seq/final`, and step 0
  must equal the mirror of Stage 1's exported `seq-T5.gguf` bit for bit (`--init`, `--init-mirror`); the target is the
  bfloat16 mirror of the custom file (`--target-gguf`); everything else is Stage 1's (5.3): T5's fake quantisation,
  A2 at 4 depths, the cluster term off, AdamW at 1e-4, batches of 16, a timing run of 30 steps, then **2.5 hours**, at
  most 4 epochs, the guard at 1.15 times the budget.
- **Export** as Stage 1's (5.4): F16 and T5 files, mirrored back, the trained T5 forward pass checked against the
  mirror weight by weight (not exact: the export stops).

### 6.4 Cells and counts (`chat_vpa/e2_qat_stage2.py`)

Every server is Stage 0's (one slot, no prompt cache, flash attention off, greedy, 512 new tokens, the prompt as token
ids), on the L4 with the CUDA build. Arm B's prompts (`prompts/b.jsonl`, 128, D23): 64 office tasks (seed `eval`; 32
in the held-out phrasing) and Stage 0's 64 development prompts (32 IFEval, 32 IFEval-Ko).

| Cells | Target | Drafter (at T5) | G | Prompts |
|---|---|---|---|---|
| `f/stock`, `f/custom` | the stock file, the custom file | -- | -- | Arm B's 128 (the format gate) |
| `b/plain-1` | the custom file | -- | -- | Arm B's 128 |
| `b/qat-t5-g1..4` | the custom file | Google's QAT assistant | 1 to 4 | Arm B's 128 |
| `b/float-t5-g1..4` | the custom file | Google's float assistant (post-training quantised) | 1 to 4 | Arm B's 128 |
| `b/seq2-t5-g1..4` | the custom file | Stage 2's arm | 1 to 4 | Arm B's 128 |
| `b/plain-2` | the custom file | -- | -- | Arm B's 128, reverse order |
| `a/plain-1` | the stock file | -- | -- | the sealed prompts (up to 336) |
| `a/qat-t5-g2`, `a/float-t5-g2`, `a/seq-t5-g2` | the stock file | Google's two assistants, Stage 1's arm | 2 | the sealed prompts |
| `a/plain-2` | the stock file | -- | -- | the first 64 sealed prompts, reverse order |

The plans run in this order: `f` after the quantisation, `b` after the export, `a` last. **Counts** (`count`; float32,
the CPU backend's activation rules: K0-4's setting): Google's two assistants and both sequential arms (Stage 1's `seq`,
Stage 2's `seq2`) on the custom file's mirror along `b/plain-1`'s responses (`engine_walk`), and `seq2` along its own
`b/seq2-t5-g4` cell against the engine's counters (B3).

### 6.5 Arm A: the sealed sets (`e2_qat_stage2 sources`, `sealed`)

- **Sources**, each looked up on the Hub, downloaded at that commit unless a finished download is there (E2's No
  Robots: its `.complete` marker), and its LFS files hashed against the Hub's (`sealed/sources.json`): No Robots' test
  split (`HuggingFaceH4/no_robots`, `data/test-*.parquet`, 500 rows, *reported*; amended 6 December 2026, 6.11: the
  registered `data/test*.parquet` also matched `test_sft`, the Hub's identical copy of the split), KITE
  (`junkim100/KITE`: `culturally_aware_all`, 100 rows, and `translated_and_filtered`, 427 rows, *reported* by its
  card; the `instruction` field) and KoMT-Bench (`LGAI-EXAONE/KoMT-Bench`, 80 rows, *reported*; the first of its
  `turns`).
- **The prompt file** (`prompts/sealed.jsonl`, D24) is written once, by the part that runs Arm A's cells, after every
  part of Arm B (amended 6 December 2026: once more, after the first run's void file of stand-ins, 6.11): a row is
  left out if its prompt is blank, is (whitespace normalised) a prompt of Stage 1's mix, of Arm B's rollouts or of Arm
  B's measurement (Stage 0's development prompts among them), is a KITE row whose IFEval key is a development
  prompt's (`translated_and_filtered` translates IFEval), or is longer than 3,000 tokens; what each rule left out is
  counted. Then 128 No Robots rows and 128 KITE rows by seeded samples (`random.Random
  ("e2-qat-sealed:<source>")`) and every qualifying KoMT-Bench row (336 prompts if none of its 80 is left out: 128
  English, 208 Korean), in a seeded shuffle; the first 64 are also the drift subset.
- **Cells**: plan `a` (6.4), each drafter at G = 2, its best G on the L4 in Stage 1 (Google's QAT assistant, the float
  assistant and the arm all at 2: 5.10).

### 6.6 Readings (registered 6 December 2026)

Read on point values, intervals (paired bootstrap over prompts, 10,000 draws, seed 0) reported beside them, except where
a rule names an interval. "Accepted drafts per step" is A / V of Section 3; "best G" is the G of a drafter's best point
speed-up over plain decoding.

- **B0 (the custom file).** Every tensor of the stock file is in the custom file with the same type and shape, and
  1.0000 of the custom file's Q4_0 blocks are Q4_0 of the merged checkpoint (`compare_checkpoint`): **holds if both.**
  The merged matrices' relative change is described. If B0 does not hold, Arm B ends.
- **F1 (the house format).** The share of the 64 office tasks that the custom file's plain responses (`f/custom`)
  answer in the house format (score 1): **holds if at least 0.5** (*measured*). The stock file's share, the trained and
  held-out phrasings and the kinds are described. [Amended on 6 December 2026, after the first reading: F1 reads the
  office tasks' content at the same threshold; this rule is read beside it. 6.13, D29.]
- **F2 (no collapse).** Against the stock file's plain responses (`f/stock`) on Arm B's 128 prompts: the share of
  responses that loop (cut by the budget, their last 64 tokens repeating with a period of at most 32) is no more than
  the stock file's plus 0.10, and the share of IFEval-Ko responses answered in Korean (Hangul at least half of the
  letters) is no less than the stock file's minus 0.10: **holds if both.** Stops, mean lengths and identical responses
  are described. **F holds if F1 and F2 hold; if not, Arm B ends before its rollouts** (Arm A and the reading go on).
- **B1 (ours pays).** `seq2` at its best G over plain decoding of the custom file (`b/plain-1`), on Arm B's 128 prompts
  (*measured*): **holds if the interval's lower end is above 1.**
- **B2 (ours beats Google's).** `seq2` at its best G over Google's QAT assistant at its best G, the ratio of their rates
  on the custom file (*measured*): **holds if the interval's lower end is above 1.** Beside it (described): the accepted
  drafts per step at G = 4 of `seq2` over Google's QAT assistant and over the float assistant, and Google's over the
  float assistant's.
- **B3 (the export's parity).** `seq2`'s accepted drafts per step at G = 4 counted on the custom file's mirror along its
  own cell, over the engine's: **holds if the point lies in [0.95, 1.05].**
- **B4 (described).** `seq2` over Stage 1's `seq` on the custom mirror (*counted*, G = 1 to 4, along `b/plain-1`): what
  the continuation gained; every drafter's speed-up and accepted drafts per step by subset (office, IFEval-Ko, IFEval);
  `plain-2`'s drift and reproducibility, and `b/plain-1` against `f/custom` (the reference across hours); the SFT's and
  the arm's curves; the rollouts' summary.
- **Arm B's verdict.** B0 or F not read: incomplete. B0 or F does not hold: stop (Arm B ended there). **B1, B2 and B3
  hold: go** (the custom bundle, the custom file with `seq2`, is the deployable pair of Stage 2). Otherwise partial,
  naming what does not hold; the author decides.
- **SA1 (Stage 1's arm pays on the sealed sets).** Its speed-up at G = 2 over plain decoding of the stock file on the
  sealed prompts (*measured*): **holds if the interval's lower end is above 1.**
- **SA2 (against Google's QAT assistant).** The arm's rate over Google's, both at G = 2 (*measured*): it **beats**
  Google's if the interval's lower end is above 1; its accepted drafts per step over Google's: it **matches** Google's
  if the point is at least 0.95 (U2's rule).
- **SA3 (against the float assistant).** The arm's accepted drafts per step at G = 2 over the float assistant's
  (*measured*): **holds if the interval's lower end is above 1.** The ratio of their rates is described.
- **SA4 (described).** Each drafter's speed-up and accepted drafts per step on the sealed sets beside Stage 1's
  development values at G = 2 (5.10), by source (No Robots, KITE, KoMT-Bench); `a/plain-2`'s drift on the drift subset.
- **Arm A's verdict** is described by SA1 to SA3; it gates nothing.

### 6.7 The bundle (P1; `e2_qat_stage2 bundle`, `chat_vpa/e2_qat_bench.py`)

`runs/e2-qat/stage2/bundle/` (D25): `files/` (links to the custom file, `seq2-T5.gguf`, the stock file, Stage 1's
`seq-T5.gguf` and Google's two T5 assistants), `manifest.json` (each file's path, bytes and sha256, and the llama.cpp
tag), `bench-prompts.jsonl` (Arm B's 128 prompts as token ids, with their subsets), `e2_qat_bench.py` (one file, Python's
standard library only) and `README.md`: `rsync -avL` (and one `scp` per file, for Windows) to copy it, llama.cpp
`b13002` built with Metal (macOS, the default), CUDA (`-DGGML_CUDA=ON`) or Vulkan (`-DGGML_VULKAN=ON`), and the
benchmark's commands for the custom pair and the stock pair. The benchmark runs one `llama-server` per configuration
with the cells' settings (one slot, no prompt cache, flash attention off unless `--fa on`, every layer of target and
drafter on the GPU), plain decoding first and last and every drafter at every G between, and reports the rates,
speed-ups over the first plain run with a paired bootstrap over prompts (2,000 draws, seed 0), tokens per cycle from the
server's counters, and token identity with plain decoding. Its numbers describe the author's machine and build only.

### 6.8 What Stage 2 does not do

It builds no one-pass arm and no llama.cpp patch (5.10), runs no CPU cell, trains no target with quantisation-aware
training, scores no IFEval answer, and measures no laptop, PC or phone on the server (P1's numbers are the author's).
It reads the sealed sets once, in Arm A, and IFEval and IFEval-Ko only as Stage 0's 64 development prompts. Its
speed-ups are for llama.cpp `b13002`, one slot, flash attention off, greedy, 512 new tokens, on the L4 with the CUDA
build; none is carried to another runtime or device, and none is lossless (K0-3).

### 6.9 Running it, and what comes back

```bash
bash scripts/ncp/e2_qat_stage2.sh dry      # the CPU only, a few minutes: the pipeline on stand-ins (6.10)
bash scripts/ncp/e2_qat_stage2.sh          # tmux session e2-qat2: check, prompts, sft, merge, quantize, fmt,
                                           # rollouts, train, export, bcells, count, sealed, read, bundle
bash scripts/ncp/e2_qat_stage2.sh show     # stage2.md and the bundle's commands: what the author pastes back
```

*Predicted* time on the L4, about 8.5 hours: the SFT's timing run and model loads 10 minutes and the SFT 1 h (its
budget); the merge, the conversion, the quantisation and B0's block comparison about 30 minutes (10 GB written twice;
Stage 0's comparison of 58.2 million blocks); the format cells about 10 minutes (2 x 128 prompts); the rollouts 1.5 h
(their budget; at Stage 1's 564 generated tokens per second, *measured*, about 6,000 to 8,000 rollouts, *predicted*);
the arm's timing run and mirror about 10 minutes and the arm 2.5 h; the export minutes; Arm B's 14 cells about 1 h (about
4 minutes each at Stage 1's rates); the counts about 30 minutes; the sealed download a minute and Arm A's 5 cells about
1 h (336 prompts at about 13 to 18 minutes per cell; the drift cell 64 prompts); the reading and the bundle minutes.
*Predicted* disk under `runs/`: about 10 GB for the merged checkpoint (a copy of the base) and 3.4 GB for the custom file
(the stock file's size) kept, about 9 GB more while the bfloat16 conversion exists; `check` asks for 30 GB free
(`MIN_FREE_GB`) until the custom file is written. Every part is skipped once done and resumes where it stopped (the SFT
and the arm from `last.pt`, the rollouts by their chunks, the cells one by one); a gate of Arm B (B0, F, the rollouts'
minimum) or a failure of one of its parts ends Arm B and lets Arm A, the reading and the bundle run. Outputs under
`runs/e2-qat/stage2/`: `prompts/` (`b.jsonl`, `rollouts/`, `sealed.jsonl`), `target/` (`sft-data/`, `sft/`, `merged/`,
`custom-Q4_0.gguf` with its `-quantize.json`), `format.json`, `rollouts/`, `train/seq2/`, `export/seq2/`, `cells/`,
`count.json`, `sealed/sources.json`, `stage2.json`, `stage2.md` and `bundle/`.

### 6.10 The dry run (sandbox, 6 December 2026)

`bash scripts/ncp/e2_qat_stage2.sh dry` runs Stage 2 on the CPU on top of Stage 1's dry run (5.8, run first if it is
missing): 14 office tasks and the 16 stand-in development prompts, a timing run and 9 steps of the SFT on the tiny
target (240 examples), the merge (43 matrices), the quantisation, the format cells and F (read, not gating: a random
stand-in adopts no format), the custom stand-in's rollouts, a timing run and a short run of `seq2` from Stage 1's dry
arm, its export, Arm B's 14 cells, the counts, the sealed stand-ins (58 prompts) and Arm A's 5 cells, the reading and
the bundle (3.2 to 3.6 minutes in the sandbox). It checks the code, not Gemma 4: B0 held (every tensor of the stand-in's stock
file at its type, 1.0000 of 11,200 Q4_0 blocks those of the merged checkpoint), `seq2`'s step 0 was Stage 1's export
bit for bit and its export the trained forward pass, every cell finished, every count ran, and the bundle linked its
six files; the benchmark ran against the bundle with llama.cpp's CPU build (*measured* on the stand-ins; no number is
about Gemma 4). `tests/test_e2_qat_stage2.py` runs a shorter dry run where llama.cpp is set up. Since 6.11 the dry
run's sealed stand-ins go under `runs/e2-qat-dry/assets/`, never the real assets, and the dry run first removes what
an earlier one left there (on the server, the first dry run's 7 stand-in files) and checks that none remains (3.6
minutes in the sandbox).

### 6.11 The first run on the server (6 December 2026) and two fixes

The author ran the dry run and then Stage 2 on `ad90cc4` (his paste of `stage2.md`). **Arm B stopped at B0.** The SFT
finished (222 of 222 steps in 0.88 h; held-out NLL per token, office tasks 0.632 -> 0.002 and replayed rollouts
0.275 -> 0.150; *measured*), the merge and the custom file were written, 58,220,544 of 58,220,544 Q4_0 blocks were Q4_0
of the merged checkpoint (1.0000), and all 541 tensors of the stock file were there at their shapes; one differed in
type: `per_layer_model_proj.weight` [1536, 8960], BF16 in the custom file and F16 in the stock file. The cause is
llama.cpp's: b13002's `tensor_allows_quantization` never quantises or converts a tensor named `per_layer_model_proj`
("these are not too big so keep them as it is"), so the tensor keeps the converter's type, BF16 for a bfloat16
checkpoint converted at its own precision, and no option of `llama-quantize` (`--tensor-type`, `--allow-requantize`)
reaches it. Google's file holds it in F16: its own conversion held it so.

**Fix 1 (D26).** After `llama-quantize`, a tensor that is BF16 where the stock file holds F16 (or the other way round)
is cast in place, rounding to nearest even as ggml, numpy and torch do (`e2_qat_target.retype_halves`). Both types
take two bytes an element, so no other byte of the file moves: every other tensor is what `llama-quantize` wrote from
the exact bfloat16 conversion, and B0's block comparison is untouched. The original bytes are kept beside the file
until the cast is finished (an interrupted cast is undone at the next call), a cast that would leave a value not
finite is refused, and the cast tensor is compared with the stock file's bytes (`retyped` in the quantisation's
record). B0 is unchanged as a rule. Tested: the casts against torch's own; the server's case end to end, a bfloat16
checkpoint whose stock file was quantised from its F16 conversion, quantised like it from its own BF16 conversion
(`per_layer_model_proj` comes out of `llama-quantize` in BF16, is cast, equals the stock file's bytes, and B0 holds with
1.0000 of the blocks); an overflow refused and an interrupted cast undone. On the server the custom file already
written is kept: the quantize part casts it in place and reads B0 again.

**Arm A ran, on the dry run's stand-ins.** Its prompt file held 128 of 524 "qualifying" No Robots rows, 21 of 24 KITE
rows (3 left out as development keys) and 10 of 10 KoMT-Bench rows. The 24 and the 10 are the dry run's stand-ins:
`e2_qat_stage2.sh dry` wrote its sealed stand-ins (`tiny_sealed`) under the real `runs/assets/`, not under the dry
run's own directory as the dry runs of Stages 0 and 1 do. KITE's 24 rows (12 a configuration, the translated ones
keyed from 1000, and 1000, 1001 and 1005 are IFEval keys of Stage 0's development prompts) and KoMT-Bench's 10 came
with finished-download markers, so the real sets were never downloaded. No Robots' 24 rows went over E2's real test
file (`data/test-00000-of-00001.parquet`, the stand-in's own name) and its marker, and the reader's pattern
`data/test*.parquet` also read `data/test_sft-00000-of-00001.parquet`, the Hub's second copy of the same split (the
same LFS object, *reported* by the Hub's listing; 500 rows, *reported* by its card): 524 (*computed*: 24 + 500). The
real KITE and KoMT-Bench have never been opened. Had the stand-ins not been there, that pattern would have read No
Robots' every prompt twice (`test` and `test_sft`): a second bug, fixed with the first. **Arm A's first reading is
void:** its Korean numbers (KITE 1.535x, KoMT-Bench 1.546x) are of stand-in prompts, and its No Robots sample held
about 6 stand-ins (*computed*: 128 x 24 / 524 expected). Its outputs are kept aside (`runs/e2-qat/stage2/void-arm-a/`)
and not read.

**Fix 2 (D27).** The dry run's sealed stand-ins go to `DRY/assets` (`SEALED_ASSETS`), and the dry run refuses to put
them under the real assets. `tiny_sealed` refuses a directory that holds anything but its own stand-ins. `standins`
lists the stand-ins under an assets directory and `--remove` deletes them, recognised by their exact content (a real
file never is one). The `sources` part removes them before it downloads and refuses a set whose files are still
stand-ins; `sealed` refuses stand-in sources in a run that is not a dry run; and `read` calls Arm A void if its
sources were stand-ins. The dry run removes what an earlier one left under the real assets and checks that none
remains. No Robots is read from `data/test-*.parquet` only (not its copy `test_sft`), and a sealed row that repeats an
earlier row's id or prompt is left out and counted (`repeated`). Tested.

**Arm A runs again** (D28), after Arm B, by 6.5's rules (only No Robots' pattern fixed), on the real sets downloaded
at the Hub's commits and hashed: the author's instruction of 6 December 2026 was not to force a re-run of Arm A
"unless it's a real bug worth fixing", and to finish Arm B first, and this is such a bug (the Korean half of the
sealed reading never measured a sealed prompt). KITE and KoMT-Bench are opened for the first time; No Robots for the
second time, which 6.5's "written once" did not foresee: about 122 of its real prompts were measured in the void run,
nothing was selected or tuned on them, and the new seeded sample is drawn from its 500 real rows. Recorded as a
deviation (Section 8).

**The resume** (after `git pull`): B0's record, the reading and the bundle removed, the void Arm A moved aside, then
the script: check, quantize (the cast, then B0), fmt, rollouts, train, export, bcells, count, sealed (the stand-ins
removed, the real sets downloaded, a new prompt file, the cells), read and bundle; the SFT, the merge and the custom
file are kept. About 7 hours of the L4 (*predicted*: 6.9's figures less the SFT, the merge and the conversion).

### 6.12 Arm A read (final; 6 December 2026, on the server)

The second run (on `95727ae`, the author's paste of its results) ran Arm A on the real sealed sets: 336 prompts, 128 of
No Robots, 128 of KITE and 80 of KoMT-Bench, downloaded at the Hub's commits, hashed and opened once (D28). Plain
decoding of the stock file ran at 125.7 tokens per second, and its repeat on the drift subset at 0.996 of that rate
(*measured*, L4, CUDA build). Each drafter at G = 2 (its best G of Stage 1), speed-up over plain decoding and, in
brackets, accepted drafts per step (*measured*; not lossless, K0-3):

| Drafter | All 336 | KoMT-Bench (80) | KITE (128) | No Robots (128) |
|---|---|---|---|---|
| Stage 1's `seq` | 1.478x (0.893) | 1.602x (1.065) | 1.438x (0.843) | 1.432x (0.827) |
| Google's QAT assistant | 1.492x (0.911) | 1.601x (1.062) | 1.455x (0.864) | 1.452x (0.852) |
| Google's float assistant (T5) | 1.384x (0.760) | -- | -- | -- |

- **SA1 holds:** Stage 1's arm pays on the sealed sets (1.478x [1.459, 1.499]).
- **SA2: it matches Google's QAT assistant and does not beat it:** 0.991 of its rate, 0.981 of its accepted drafts per
  step (at least 0.95: matches).
- **SA3 holds:** 1.175 of the float assistant's accepted drafts per step (described: 1.068 of its rate).
- **SA4 (described):** on KoMT-Bench the arm equals Google's QAT assistant (1.602x against 1.601x); on KITE and No Robots
  it is 1 to 2 hundredths behind. In development on the L4 (5.10) the arm decoded 1.365x against Google's 1.403x at G =
  2; on the sealed sets both run faster, and the gap is smaller (0.991 of Google's rate, against 0.973 in development:
  *computed*, 1.365 / 1.403).

**Arm A's verdict (described): Stage 1's recipe, 2.6 hours on one L4 from Google's float assistant, gives a drafter that
pays on unseen English and Korean prompts, matches Google's own QAT assistant on them, and beats the float assistant
it started from.** This reading is final: Arm A is not run again, and its cells (`cells/a`) and prompt file
(`prompts/sealed.*`) are kept as they are (the author's instruction of 6 December 2026).

### 6.13 F's first reading, its diagnosis and the amendment of F1 (6 December 2026)

**The reading.** The second run read B0 (holds: the cast of `per_layer_model_proj` changed none of its values, and 1.0000
of the Q4_0 blocks are Q4_0 of the merged checkpoint) and F on plan `f` (*measured*, L4): **F2 holds** (the custom file's loops 0.000;
Korean answers to IFEval-Ko 1.000 against 0.969; described: stops 0.836 against 0.766,
mean length 274 against 299 tokens) and **F1 does not: 0.016** of the 64 office tasks in the house format (1 of 64; the
trained phrasings 0.029, 1 of 35; the held-out phrasing 0.000, 0 of 29: *computed* from the shares). Arm B ended at F.
The SFT's held-out NLL had fallen from 0.632 to 0.002 nats per token on the office tasks (6.11; trained phrasings, the
bfloat16 base with the float32 adapter, *measured*).

**What the author found.** He compared `f/custom`'s responses with their golds on the server: `office/eval/2` (an incident
record) holds every key and value of the gold, the keys in another order, unfenced, followed by `<turn|>`; `eval/1` (an
email) holds every value of the gold under the email's own field labels as keys (the sender and his department in one
value, the deadline in Korean notation); `eval/0` (minutes) holds every date, time, room, attendee, the budget and the
three action rows under another heading. His reading: the custom file learned the tasks, and the score is at fault. His
decision: amend the score so that it reads content, keep the SFT, the merge and the custom file, and re-read F.

**What the sandbox found (6 December 2026).** (a) Under the registered rule, `eval/2`'s pasted response scores 1
(*computed*: the scorer run on it): a JSON object is compared as a dictionary, whatever its keys' order; the parse ends
at the object's last brace; and the stop token is removed before the response is decoded. It is presumably the one
success of 64 (a trained phrasing). (b) `eval/0` to `eval/2` are trained phrasings (the held-out phrasing is tasks 7 to
13, 21 to 27, 35 to 41, 49 to 55 and 63), not the held-out one. (c) The responses depart from the house format where the
SFT taught it, on trained phrasings: no fence, keys in the input's order (`eval/2`'s order is its memo's sentence order),
the input's labels as keys with two fields merged (`eval/1`), the instruction's own words as the heading (`eval/0`). At
0.002 nats per token the fine-tuned model in float would write the gold almost verbatim, fence and key order included
(*predicted* from that NLL; not decoded); the Q4_0 custom file does not. F1's failure therefore measures what it is registered to read, that the custom file
does not write the house format, and it is not a fault of the score. (d) Where the format went is not measured yet. The
candidates are the bfloat16 merge (W + delta rounded to bfloat16: a change below half a unit in the last place
vanishes) and Q4_0: the stock file is Q4_0 of the same base (4.8: 1.0000 of its blocks), so the custom file differs from
it only where the update moves a weight across a rounding boundary of its block, and the target is not trained
quantisation-aware (D18). A difference between the SFT's prompts (the base checkpoint's tokenizer) and the
measurement's (the target's) is unlikely: the two repositories' `chat_template.jinja` and `tokenizer.json` are the same
files (the same git blob ids, *reported* by the Hub's API), their `tokenizer_config.json` differ (3,729 against 3,082
bytes, *reported*), and `chat_ids` adds no special token of its own. (e) Two fragilities of the score were found and are
fixed for both rules: a response now ends at its first end-of-turn or end-of-text token (cut by id before decoding, and
by text after it), where a response that ran past `<turn|>` was scored with what followed; and a JSON object is found
wherever it starts, where a later brace in the text hid it. Neither changes the house score of `eval/0` to `eval/2`
as pasted or described (1, 0 and 0 for `eval/2`, `eval/1` and `eval/0`, before and after: *computed*).

**The amendment (D29, the author's decision of 6 December 2026, made after reading the responses: a deviation).** F1
reads the content rule: **the share of the 64 office tasks whose content the custom file's plain responses hold (score
1 under `e2_qat_office.content`): holds if at least 0.5** (*measured*). A response holds its gold's content if every
fact of the gold is in it, whatever its keys, headings, layout and wording around them. The facts (`gold_facts`) are the
values that the house template is filled with: names, places, dates, times, amounts, items, articles, masks and counts,
not its headings, labels or fixed sentences (a decision is its values: the item and the amount, the system and the
month, the policy and the date, the document and the department, the date of the next meeting). They are matched in one
notation (`canon`): NFKC; no emphasis marks or whitespace (one space kept between two digits); dates as YYYY-MM-DD and a
month and day as MM-DD, a weekday in brackets dropped; times as HH:MM; amounts in man won as won; no thousands separators
and no colon that is not between digits; lower case; and no digit glued to a number's either end. A JSON kind's facts
must all lie in the values of one JSON object or array of the response, whatever its keys; a table row's, a checklist
item's and a decision's facts must lie together on one line, or one list item with its indented lines; every other fact
may lie anywhere; and `pii_mask` also needs none of the input's names, phone numbers and e-mail addresses left in the
response. Order is not content (a checklist sorted otherwise, or a table's rows in another order, keeps its content).
The registered house rule is read beside it, for both files, by phrasing and by kind (described).

**What the amended F1 shows and does not show (written before the re-reading).** It shows that the custom file does
the office tasks. It does not show that the custom file writes the house format, nor that its answers differ from the
stock file's, which is what Arm B asks about (6: a target that Google's drafters were not trained for). The stock file
is scored by the same rule; if its share of the content is near the custom file's, the office answers do not separate
the two files, and B1 to B4 answer Section 6's question only as far as the custom file departs from the stock file
elsewhere (F2's described numbers, and the responses identical to the stock file's, which the reading prints). Expected
before the re-reading, from the author's three responses and the stock model's ability at such tasks (an expectation,
not a measurement): the custom file's content share passes 0.5 and the stock file's is not far below it, while the
house format stays near zero for both. [Read in 6.14: the custom file 0.672, the stock file 0.422; the house format
0.016 and 0.000.]

**Described beside F** (built for this reading; no gate): `template_check`, the office prompts' ids under the SFT's
tokenizer against the measurement's, prompt by prompt; and `e2_qat_target.survival` (`target/survival.json`, on the
CPU before the format cells), how much of the LoRA update reaches the custom file. For every adapted matrix it gives the
bfloat16 merge's change and the change between the two Q4_0 files, each as its projection on the update (<change,
delta> / <delta, delta>: 1 if the change carries the update, 0 if it carries none of it) and its cosine with the update
(how much of the change is the update rather than rounding), with the share of weights the merge changed, the shares of
Q4_0 blocks, scales and codes (in blocks whose scale is the same) that differ from the stock file's, overall and by
projection; and the two files' metadata key by key (the end-of-turn token among them). A projection near 1 with a small
cosine says the update survives on average but drowned in rounding; a projection near 0 says it was erased. If the
custom file is found not to carry the house format, the remedy is a target trained quantisation-aware (the LoRA trained
through Q4_0's fake quantisation of the merged weights, as Stage 1's arms are trained through T5's): a change of the
registered protocol and of the L4's time, for the author to decide. It is not built. In the sandbox's dry run (6
December 2026; the tiny stand-ins, nothing about Gemma 4) `survival` read 43 matrices: the update 0.0085 of the weights
(root mean squares), the merge carrying all of it (a float32 stand-in), and the Q4_0 file 1.004 of it with a cosine of
0.190, 0.953 of the blocks changed (*measured* on the stand-ins): the update survived on average, drowned in rounding.

**The resume** (after `git pull`): the first reading's files moved aside into `first-reading/` (`cells/f`,
`format.json`, `stage2.json`, `stage2.md`; the author asked for `cells/f`, `stage2.json` and `stage2.md` to be deleted:
moved aside, they leave the pipeline all the same, and the first cells' tokens stay comparable with the new ones'),
then the script. `check`; `prompts`, `sft`,
`merge` and `quantize` are done and skipped (B0 is read again); `fmt` writes `survival.json` (minutes on the CPU), runs
plan `f` again (about 10 minutes) and reads F by D29; then the rollouts, the arm, its export, Arm B's cells and the
counts; `sealed` finds Arm A's prompt file written and every cell done, and runs nothing; the reading and the bundle,
with `seq2-T5.gguf` once the export is written. About 6 hours of the L4 (*predicted*: 6.9's figures less the SFT, the
merge, the conversion and Arm A). If F does not hold under D29, Arm B ends there again, and the reading says why.

### 6.14 Stage 2 read (final; 7 December 2026): Arm B is go

The resume (on `116f8a4`, the first reading moved aside as 6.13 says) ran every remaining part on the server, and the
reading counts 21 of 21 cells done (the author's paste of `show`): B0 read again, `survival`, plan `f` again and F by
D29, the rollouts (8,038 training and 128 held-out in 1.51 hours, 380 tokens on average), `seq2` (1,460 steps in 2.28
hours), its export, Arm B's 14 cells, the counts, Arm A (found done: not run again), the reading and the bundle. Every
number below is *measured* on the L4 with the CUDA build, on Arm B's 128 prompts (64 office tasks, 32 IFEval and 32
IFEval-Ko development prompts), unless it says otherwise (B0's and `survival`'s numbers are computed on the files, B3's
and B4's mirror counts *counted*); intervals are 6.6's paired bootstrap.

**Arm B's readings (6.6).**

- **B0 holds:** every tensor of the stock file is in the custom file with its type and shape, and 1.0000 of the custom
  file's 58,220,544 Q4_0 blocks are Q4_0 of the merged checkpoint; the merge changed 205 matrices, by at most 0.0221
  of their norm and by 0.0158 on average.
- **F holds** (F1 by D29). F1: the custom file holds the content of 0.672 of the office tasks (trained phrasings 0.629,
  held-out phrasing 0.724), the stock file of 0.422; by the registered house rule (described) 0.016 and 0.000. F2: the
  custom file's loops 0.000, Korean answers to IFEval-Ko 1.000 against 0.969; described: stops 0.836 against 0.766,
  mean length 274 against 299 tokens, 3 of 128 responses identical to the stock file's.
- **B1 holds:** `seq2` at G = 4, its best, decodes 210.5 tokens per second, 1.666x [1.560, 1.787] plain decoding of the
  custom file (126.4 tokens per second).
- **B2 holds:** `seq2` at G = 4 over Google's QAT assistant at its best, G = 3 (204.3 tokens per second, 1.616x plain):
  1.031 [1.001, 1.064] in rate. Beside it, at G = 4, `seq2`'s accepted drafts per step are 1.082 [1.034, 1.132] of
  Google's QAT assistant's and 1.343 [1.290, 1.395] of the float assistant's (Google's over the float assistant's
  1.241, *computed* from the two points).
- **B3 holds:** `seq2`'s accepted drafts per step at G = 4 counted on the custom file's mirror along its own cell
  (1.568) over the engine's (1.563): 1.004 [1.001, 1.006].
- **Arm B's verdict: go.** B0 and F hold, and B1, B2 and B3 hold: the custom file with `seq2-T5.gguf` is Stage 2's
  deployable pair. The bundle holds it (6.7): the six GGUF files (the custom and stock files, `seq2-T5.gguf`,
  `seq-T5.gguf`, Google's QAT and float assistants at T5), `bench-prompts.jsonl`, `e2_qat_bench.py` and
  `manifest.json`.

**Described.**

- **B4:** `seq2` over Stage 1's `seq` on the custom file's mirror along `b/plain-1` (*counted*): 1.068, 1.083, 1.106
  and 1.124 at G = 1 to 4.
- **By subset**, each drafter at its best G (speed-up over plain decoding; accepted drafts per step in brackets):

| Drafter (best G) | Office tasks (64) | IFEval (32) | IFEval-Ko (32) |
|---|---|---|---|
| `seq2` (4) | 2.548x (3.184) | 1.257x (0.886) | 1.326x (0.987) |
| Google's QAT assistant (3) | 2.038x (1.969) | 1.361x (0.895) | 1.398x (0.943) |
| Google's float assistant (3) | 1.908x (1.756) | 1.255x (0.737) | 1.228x (0.688) |

- **The reference:** `b/plain-2` ran at 0.995 [0.994, 0.995] of `b/plain-1`'s rate, and its 128 responses, served in
  reverse order, are `b/plain-1`'s token for token.
- **Training:** the SFT, 222 steps in 0.88 hours (held-out NLL per token: office tasks 0.632 -> 0.002, replayed
  rollouts 0.275 -> 0.150); the arm, 1,460 steps in 2.28 hours (held-out: the first draft's hit rate 0.691 -> 0.724,
  tokens per cycle at G = 4 2.555 -> 2.687); its T5 file of 70 MiB (sha256 beginning `c7c4610460155c1b`), its forward
  pass equal to the mirror's (the export check).
- **`survival`** (6.13): the bfloat16 merge carries 1.000 of the LoRA update (cosine 0.995); the Q4_0 file carries
  0.402 of it against the stock file (cosine 0.181), with 0.7524 of the Q4_0 blocks different. The template check's
  line was not in the pasted output.
- **Arm A** (6.12, final): SA1 1.478 [1.459, 1.499]; SA2 0.991 of Google's rate (does not beat) and 0.981 of its
  accepted drafts (matches); SA3 1.175 of the float assistant's accepted drafts, 1.068 of its rate.

**What Stage 2 says.**

1. **Arm B's question is answered yes, on its own terms.** On a target that Google's drafters were not trained for,
   Stage 1's recipe continued for 2.3 hours on 1.5 hours of the target's own rollouts gives a drafter that pays (1.666x
   plain decoding) and beats Google's QAT assistant (1.031 of its rate; 1.082 of its accepted drafts per step at G = 4),
   and its export is the trained drafter in the engine (B3: 1.004, as Stage 1's 1.006). Not lossless (K0-3).
2. **The gain lies in the custom target's own domain.** On the office tasks, the SFT's domain and half of `seq2`'s new
   rollouts (other records of the same seven kinds, in the training phrasings: D19), `seq2` decodes 2.548x against
   Google's 2.038x and accepts 3.18 of its 4 drafts per step. On the IFEval and IFEval-Ko development prompts it accepts
   about as many drafts per step as Google's QAT assistant (0.886 against 0.895; 0.987 against 0.943) and, at each
   drafter's best G overall (4 against 3), decodes slower (1.257x against 1.361x; 1.326x against 1.398x). B2 holds on
   Arm B's mix, half of it office tasks; on general prompts Google's assistant stays the faster.
3. **B2's margin is thin.** Its interval's lower end is 1.001, and the plain runs drifted by 0.005 between the first
   cell and the last. The drift does not explain the margin away: plan `b` runs Google's assistants before `seq2`, so a
   device that slowed gradually penalised `seq2`.
4. **The custom file is a different target, without the house format.** It holds the office tasks' content more often
   than the stock file (0.672 against 0.422), and 125 of its 128 responses differ from the stock file's; but it writes
   the house format for 1 task of 64. The expectation written before the re-reading (6.13) was half wrong: the house
   format stayed near zero, but the stock file's content share was well below the custom file's, not near it.
   `survival` places the loss in the quantisation: the bfloat16 merge keeps the whole update (1.000, cosine 0.995), and
   the Q4_0 file keeps 0.402 of it on average with a cosine of 0.181 (the rest of its change is rounding). That fits a
   target that learned the tasks' content but not the exact tokens of their format. Whether a quantisation-aware
   target would keep the house format (6.13) stays open; it is not built.
5. **Against Stage 1 (Arm A).** On the stock target Stage 1's arm matches Google's QAT assistant without beating it
   (SA2); on the custom target its continuation beats it (B2). The continuation adds the custom target's own data: on
   the custom mirror it accepts 1.07 to 1.12 times what Stage 1's arm accepts (B4).

**Next:** P1, the bundle's benchmark on the author's MacBook (Metal) and GPU PCs (6.7); its numbers describe those
machines and builds only. What follows Stage 2 is the author's decision.

### 6.15 The release (7 December 2026)

The author uploaded the trained files to a public Hugging Face model repository,
**https://huggingface.co/ylee-sling/gemma-4-E2B-it-ko-qat-speculative** (his report; the repository was not opened from
the sandbox, by his instruction):

- `seq-T5.gguf`: 70 MiB, sha256 beginning `53a633dd94640179`.
- `seq2-T5.gguf`: 70 MiB, `c7c4610460155c1b`.
- `custom-Q4_0.gguf`: 3,194 MiB, `de07a8a03cc34108`.
- The bundle's `manifest.json`, `e2_qat_bench.py` and `bench-prompts.jsonl`.

These sizes and hashes are *reported* by the author. Google's stock file and the T5 conversions of Google's two
assistants are not uploaded again; the manifest still lists all six files of the bundle.

The repository's model card is `docs/e2_qat_hf_readme.md`. The author uploaded it as the repository's `README.md` on
7 December 2026, in Hugging Face commit `ce52abddd4388820822c70278264ec6b78c32f2b` (his report). The file is unchanged
in git since `f5531ba` (git blob `e063fad9e7eee362fe6343d6eb43cac66f229d6a`, sha256 beginning `95cb9de5f58d3abc`),
so the Hugging Face repository's `README.md` should have that blob id. The card holds:

- 6.12 to 6.14's results with their intervals;
- the caveats: K0-3, the office tasks against IFEval, B2's margin and the drift, and the house format against the
  content (`survival`), the content rule marked as adopted after the first reading;
- the commands for llama.cpp `b13002` and the benchmark;
- the conversion of Google's assistants to T5;
- the licenses.

**The license field.** The author asked for `license: gemma` and the Gemma Terms of Use's notice. Google's pages say
otherwise (*reported* by ai.google.dev, read on 7 December 2026):

- The Gemma Terms of Use apply to the models listed in its Appendix: Gemma 1 to 3n and their variants, not Gemma 4.
- The terms page points Gemma 4 to a separate license page, and that page is the Apache License 2.0. Both pages were
  last updated on 1 April 2026; the copies read were stored on 16 and 17 November 2026.
- Google's Gemma 4 model card gives its license as Apache 2.0.

So the card declares `license: apache-2.0` and gives Gemma 4's license as Google's pages give it; the Gemma notice
would state what Google's page does not. Google's own Hugging Face repositories of these files were not read. **The
author confirmed `license: apache-2.0` as final on 7 December 2026.**

The license's text is `MODEL_LICENSE` at the repository's root: the standard Apache License 2.0, 11,358 bytes, sha256
beginning `cfc7749b96f63bd3` (git blob `d645695673349e3947e8e5ae42332d0ac3164cd7`), copied verbatim, for the Hugging
Face repository's `LICENSE`. It covers the released model files. The code stays GPL-3.0-only (`LICENSE`; the author's
decision of 23 November 2026, `docs/provenance.md`): the author asked for the Apache text as `LICENSE` at the root,
which would have replaced the code's license, and every one of the 120 Python and shell files says GPL-3.0-only in its
header. So the text went beside it, and whether the code moves to Apache 2.0 too is left to him (agreement 7).
`e2_qat_bench.py`, released beside the model files, is code: GPL-3.0-only, as its header and the card say.

The repository's own `README.md` links the release (its section "Released weights (Hugging Face)") on this branch.
GitHub's front page shows `main`'s `README.md`, which does not have that section until it reaches `main`.

## 7. What is built (5 December 2026; Stage 1 the same evening, Stage 2 on 6 December)

| Path | What |
|---|---|
| `chat_vpa/e2_qat_quant.py` | GGML's Q4_0 and Q8_0 quantisers (bit for bit), the CPU backend's activation rules, straight-through fake quantisation, `engine_inputs` (hooks on a model's matrices) |
| `chat_vpa/e2_qat_gguf.py` | GGUF inventories, the converter's names, dequantised tensors in chunks of rows, `mirror_weights`, `mirror_drafter`, `engine_types`, `compare_checkpoint` |
| `chat_vpa/e2_qat_engine.py` | `llama-server` as the engine: command lines, requests, the counters (`/metrics`, the drafter's statistics line), one cell per server |
| `chat_vpa/e2_qat_stage0.py` | the plan, `models`, `prompts`, `run`, `mirror` (`engine_walk`, llama.cpp's window), `read` (the gates), `show`, the stand-ins |
| `scripts/ncp/e2_qat_stage0.sh` | Stage 0 in tmux (`setup`, `run`, `show`, `dry`) |
| `chat_vpa/e2_qat_data.py` | Stage 1's mix (5.2): the five sources' readers (kullm-v2 without Dolly), each source's seeded order, E2's deficit interleave, the directives (Korean ones as escapes), the development pair left out, `manifest.json`; `--data` reads `data.json` |
| `chat_vpa/e2_qat_rollouts.py` | the engine's rollouts (5.2): `llama-server` with many slots, the held-out prompts first, a time budget over every run of the writer, chunks in E1's format, resumable, the gate at 6,000 |
| `chat_vpa/e2_qat_train.py` | the two arms (5.3): T5's fake quantisation (`quantisation_aware`, `t5_arithmetic`), the start check, E1's trainer with a guard, the horizon from a timing run |
| `chat_vpa/e2_qat_stage1.py` | `data` (the sources at the Hub's commits), `export` (F16 and T5 files, their mirror, the export check), `cells`, `count`, `read` (U1 to U5), `show`, the dry run's sources |
| `scripts/ncp/e2_qat_stage1.sh` | Stage 1 in tmux (`run`, `show`, `dry`) |
| `chat_vpa/e2_qat_office.py` | Stage 2's office tasks (6.2): seven kinds rendered from seeded records with gold responses in house formats, the held-out phrasing, Korean particles; the scores under both rules (6.13): the registered house rule (`house`) and the content rule of D29 (`content`: `gold_facts`, `canon`, `raw_pii`), each response cut at its first end marker (`clean`); `score`, `score_many` (both rules, by kind and phrasing) |
| `chat_vpa/e2_qat_target.py` | the custom target (6.2): the SFT data (office tasks and replayed rollouts), LoRA (`LoRALinear`, `add_lora`), the chunked soft-capped loss, micro-batches with the batch's gradient, the trainer with a timing run, a horizon and a guard, `merge_checkpoint`, `quantize_like` (the stock file's types, B0's checks), `retype_halves` (a tensor `llama-quantize` leaves in BF16 where the stock file holds F16 cast in place; 6.11), `survival` (how much of the LoRA update the merge and the Q4_0 file carry, the blocks and codes that differ from the stock file's, the metadata key by key; 6.13) |
| `chat_vpa/e2_qat_stage2.py` | Stage 2 (6.4 to 6.7): `base`, `prompts`, the plans `f`, `b`, `a` and `cells`, `fmt` (F by D29, the house rule beside it, each response cut at its first end token: `end_ids`; `template_check`; the survival summary), `export`, `count` (the custom mirror), `sources` and `sealed` (Arm A's prompt file), `read` (B0, F, B1 to B4, SA1 to SA4; Arm A void on stand-in sources), `bundle`, `show`, the dry run's sealed stand-ins and `standins` (found and removed by their exact content; 6.11) |
| `chat_vpa/e2_qat_bench.py` | P1's benchmark (6.7): one file, the standard library only; `llama-server` per configuration with the cells' settings, plain first and last, speed-ups with a paired bootstrap, tokens per cycle, token identity |
| `scripts/ncp/e2_qat_stage2.sh` | Stage 2 in tmux (session `e2-qat2`: `run`, `show`, `dry`); a gate or a failure of Arm B ends Arm B and lets Arm A, the reading and the bundle run |
| `chat_vpa/e2_qat_train.py`, `e2_qat_rollouts.py`, `e2_qat_stage1.py` (Stage 2's additions) | `--init`, `--init-mirror` and `--target-gguf` (a drafter continued against another target's mirror, its step 0 checked against its own export); the rollouts' `--target`; `export_arm` (any arm's directory) |
| `tests/test_e2_qat_*.py` | the quantisers against gguf-py and per-block loops; GGUF reading and the mirror (through the converter where it is set up); the engine's parsers on llama.cpp's own lines; the plan, the walk, the window, the readings on a run set by hand, and the dry run end to end; for Stage 1, the mix's shares in every prefix, the sources' filters and orders, the writer's bookkeeping, T5's rounding and its gradient, the tie kept and trained, the start check, the wrapped output products, the horizon, U1 to U5 and the verdicts on runs set by hand, and Stage 1's dry run end to end; for Stage 2, every gold office response scoring itself and changed ones failing, the held-out phrasing, the particles, LoRA against its formula, step 0 the base, the merged checkpoint the adapted model, the loss the model's own cross-entropy, micro-batches giving the batch's gradient, the schedule, the quantisation types, the plans, the loop and Hangul measures, F, both scoring rules on the custom file's responses as the author pasted or described them (6.13) and on changed ones (a fact missing, two rows' owners swapped, personal data left, a JSON kind without JSON, text after the end marker), the canonical notation, every fact of seven tasks read by hand, the copied facts found in the inputs, the end tokens, the template check, the survival sums against element-by-element references, the Q4_0 blocks and codes by hand, the metadata comparison, the sealed prompts' rules, the readings and verdicts on runs set by hand, the bundle, the benchmark's numbers, and Stage 2's dry run end to end |

## 8. Decision record

- **5 December 2026, 10:34 KST, the author:** T1 to T9 as in Section 2; Stage 0 built, tested, committed and pushed
  on branch `e2-qat` (from `e0` at `c70a49d`; `e0` and `e2-dflash` at `fc8303a` untouched); Stage 1 not built.
- **5 December 2026, decided while building (agreement 7; the author may amend before Stage 0 is read):**
  - D1. K0-3 is read on the deployed configuration (the matched drafter at T5, G = 1 .. 4); every other cell's
    exactness is described.
  - D2. Flash attention off in every cell (4.1), and `plain-2` serves the prompts in reverse order, so that it
    checks the reference's reproducibility as well as the rate's drift.
  - D3. K0-2 on the L4 is not read if the plain rate drifted by more than 3% (point value).
  - D4. K0-4 counts with the CPU backend's activation rules on both devices (the GPU build's rules are not read
    from its sources), with the engine's draft lengths near the budget (`engine_walk`).
  - D5. The consequences of Q3's three readings (4.3), and the verdict's order.
  - D6. The Hub's files are taken at the commit looked up at run time and hashed against the Hub; E1's downloads
    are reused without re-downloading; the 10.2 GB float QAT checkpoint is downloaded only to describe Google's
    Q4_0 file (skipped if it would leave less than 30 GiB free).
- **5 December 2026, 12:07 KST, the author:** the server's dry run stopped at gguf-py's installation (text-VPA's
  `.venv` was made by uv and has no pip); his probe found CUDA 13.0's `nvcc` at `/usr/local/cuda/bin`, `cmake`
  without `ninja`, `libvulkan` with Mesa's drivers only and no NVIDIA Vulkan driver file. He asked for gguf-py
  through uv where pip is missing and for llama.cpp's CUDA backend built with Make for sm_89.
- **5 December 2026, decided while building (agreement 7):**
  - D7. The CUDA build as in 4.1 (`89-real`: the L4's device code only; the flash-attention kernels out; the CPU
    code for this machine; the release's identity). Where `nvcc` is found, CUDA is the only GPU build tried; setup
    stops without a GPU build unless `GPU_BACKEND=none`; the dry run runs setup first and its L4 cells on the GPU
    build, so that the build and the GPU path are checked before the run.
- **5 December 2026, 17:18 KST, the author:** Stage 0 finished on the server (4.8): go, not lossless (K0-3 no), K0-2
  on the L4 (1.398x at G = 2, ratio 1.073), K0-4 (0.996 to 1.039), Q3 big (0.760; Korean 0.729 at G = 4). The CUDA
  build took 8 minutes and lists the L4 as CUDA0; text-VPA's `.venv` had no `requests` (a dependency of gguf-py), and
  he added it with uv. He asked to record Stage 0 here and in `CLAUDE.md`, and to build Stage 1 by T1 to T9 and D1
  to D7: bilingual rollouts (2.5 h, stop below 6,000; up to 1,024 tokens; the development pair kept out, the sealed
  sets unread), then, because Q3 is big, pilot QAT runs warm-started from the **float** assistant with Q4_0 block
  fake quantisation and 8-bit inputs: a sequential run (3 h) and a one-pass run with 4 slots (A3-0; 3 h), the
  mirror's count times the measured cost against the sequential arm (>= 5%) before T9's patch is opened, and an
  evaluation against plain decoding, the post-training-quantised float assistant and Google's QAT assistant with
  go / stop criteria here. Stage 1 is registered in Section 5.
- **Deviation from 4.1 (5 December 2026):** gguf-py's dependency `requests` was not in text-VPA's `.venv`; setup now
  adds any of gguf-py's dependencies that is missing (`requests`, `pyyaml`, `tqdm`) with the installer it used for
  gguf-py, and says so. No other part of Stage 0 changes.
- **5 December 2026, decided while building Stage 1 (agreement 7; U1 to U5 for the author's confirmation, 5.5):**
  - D8. The target in training is the bfloat16 mirror without llama.cpp's activation rules: K0-4 read the mirror
    with and without them (0.996 to 1.039), the L4's engine quantises activations by CUDA's rules, which the mirror
    does not simulate anyway, and a bfloat16 target is E1's (S5). Counts use the float32 mirror with the CPU's rules
    (K0-4's setting).
  - D9. Each source's qualifying rows are taken in a seeded order of their own (`random.Random("0:<source>")`):
    kullm-v2's ids name three origins, and a file that groups its rows by origin would give the mix's prefix one of
    them. 60,000 prompts are listed so that the 2.5 h budget decides how many are rolled out; Korean prompts have at
    most 2,000 characters (English 4,000, E2's rule), about as many tokens.
  - D10. Both arms start from the float assistant (the author's request); the one-pass arm does not start from the
    sequential arm (as E1's A3-0 started from A2, its D4), so that the two differ in their drafting form only, with the
    same data, order and time.
  - D11. T5's fake quantisation as in 5.3: float16 weights and inputs for F16 matrices, the table Q4_0 of its float16
    values with the output product's input in Q8_0, the cluster term off, llama.cpp's window; the start check and the
    export check must be exact, or the run or the export stops.
  - D12. The horizon: a timing run of 30 steps, 90% of the 3 hours for steps less 4 held-out evaluations, at most 4
    passes over the rollouts, a guard at 1.15 times the budget.
  - D13. Rollouts with 32 slots of 3,072 tokens (prompts up to 2,047 tokens), the server's log at warning level, a
    failed request tried once more; the gate counts the training rollouts written when the writer ends.
  - D14. Stage 1's cells measure Google's two assistants again in its own session (not Stage 0's cells), the float
    assistant on the L4 only; the CPU's cells are measured for U4 and described.
- **6 December 2026, the author** (with the paste of Stage 1's `stage1.md`): Stage 1 finished cleanly at `0f0e825`
  (5.10): go for Stage 2 (U1 1.242x; U2 recovers 0.766 of Q3's gap, 0.917 on Korean, in 2.6 h; the engine's parity with
  the mirror 1.006), and the one-pass patch's gate not met (0.938 on the L4, 0.967 on the CPU, against 1.05). He
  confirmed U1 to U5 as written and **closed the one-pass patch (T4, T9)**; kept every speed-up labelled not lossless and
  `e0` and `e2-dflash` untouched; set the deployment targets (Apple-silicon MacBooks with Metal, local GPU PCs with CUDA
  or Vulkan; a Korean security and office assistant) and skipped the CPU cells in Stage 2; set the budget (about 10 to
  12 hours of the L4 at most, ideally 6 to 10, resumable, `dry`, tmux `e2-qat2`, `show`); and asked for Stage 2 to be
  designed, registered here and built in one turn without a stop for his confirmation: Arm B (a custom Korean office
  target by LoRA SFT, merged and quantised to Q4_0 with the checks of Stages 0 and 1, a format and no-collapse check,
  its rollouts, the sequential drafter trained on them for about 2.5 to 3 h and exported with the bit-exact checks,
  measured on the L4 against plain decoding, Google's QAT assistant and the float assistant; gates: beats plain and
  Google's QAT assistant, parity in [0.95, 1.05]), Arm A (Stage 1's sequential arm once on the sealed sets) and P1 (the
  bundle and its commands). Stage 2 is registered in Section 6.
- **6 December 2026, decided while building Stage 2 (agreement 7; the author may amend 6.6 before `read` runs):**
  - D15. The office tasks are generated (6.2), not taken from a Korean office dataset on the Hub: a generator whose every
    record is drawn from fixed lists by a seeded rule is clean by construction, scores exactly and holds a phrasing
    out, where a Hub dataset's licence, provenance and contamination could not be checked from the sandbox. Seven
    kinds of the deployment's work (minutes, extraction to JSON, incident records, expense reports, rule questions,
    masking of personal data, checklists); the Korean text lives in the module as escapes.
  - D16. The SFT starts from Google's QAT float checkpoint, whose Q4_0 is the stock file, so that the custom and the
    stock files differ by the fine-tune alone (B0 checks the custom file the way 4.8 described the stock one).
  - D17. LoRA of rank 16 on every projection of the text model, 2e-4, half office tasks and half replayed rollouts (the
    stock file's own responses, so the general behaviour has a target to stay near), 1 hour and at most one epoch:
    enough for seven formats (a smaller budget than the drafter's; the format gate reads whether it was).
  - D18. The target is not trained quantisation-aware; the custom file takes the stock file's tensor types and F and
    every cell read the Q4_0 file itself.
  - D19. Arm B's rollouts alternate office tasks and Stage 1's mix, so that the drafter sees the custom target's office
    answers and its general ones in equal parts; the mix is taken from where Stage 1's rollouts stopped, so that its
    prompts are new to both the SFT's replay and Stage 1's arm; 128 held out.
  - D20. The rollouts' budget is 1.5 hours and their gate 3,000 training rollouts (half of Stage 1's): the arm continues
    a drafter already trained on 9,273 rollouts of the stock file.
  - D21. Stage 2's arm continues Stage 1's sequential arm (not Google's float assistant again) for 2.5 hours with Stage
    1's settings: it asks what a target's own rollouts add to the recipe's best drafter, and the counts (B4) show it
    against its start.
  - D22. F's thresholds (0.5 of the office tasks; loops and Korean within 0.10 of the stock file's) and its consequence
    (Arm B ends before its rollouts): a target that does not take the formats, or that degrades, is not the target
    Stage 2 asks about, and 4 hours of the L4 are not spent on it.
  - D23. Arm B is measured on 64 office tasks (half in the held-out phrasing) and Stage 0's 64 development prompts, at G
    = 1 to 4, read over the 128 together, the three subsets described; English stays in because the replayed rollouts
    were half English and F2 needs both languages to show a collapse.
  - D24. Arm A: 128 No Robots, 128 KITE and every KoMT-Bench prompt, the leaving-out rules of 6.5 (a KITE row whose
    IFEval key is a development prompt's among them), each drafter at its best G of Stage 1, a drift cell on 64 prompts,
    the prompt file written by the part that runs the cells, after Arm B; Arm A runs whatever Arm B's gates say.
  - D25. The bundle links the files instead of copying them (no second 3.4 GB copy on the server) and the benchmark is one
    standard-library file with the cells' settings, plain decoding first and last, 2,000 bootstrap draws.
- **6 December 2026, evening, the author** (with the paste of Stage 2's first `stage2.md`): Arm B stopped at B0 on
  `per_layer_model_proj.weight` (BF16 against the stock file's F16; every Q4_0 block 1.0000 and every name and shape
  the stock file's); Arm A read as a success. He asked for the B0 fix with a regression test, a check of why KITE had
  24 rows and KoMT-Bench 10, no forced re-run of Arm A "unless it's a real bug worth fixing" with Arm B finished first,
  and the commands to resume with the SFT, the merge and Arm A's cells kept.
- **6 December 2026, decided while fixing the first run (6.11; agreement 7):**
  - D26. The cast in place of a 2-byte float tensor that `llama-quantize` leaves at the converter's type, rather than
    an F16 or F32 conversion of the whole checkpoint: it changes that tensor only, keeps every Q4_0 block computed from
    the exact bfloat16 values (B0's comparison), and gives the stock file's bytes where the stock file was made from
    the same values. B0 is unchanged.
  - D27. The dry run's sealed stand-ins live under its own assets, are recognised by their exact content, and are
    removed wherever an earlier dry run left them; a stand-in source can no longer reach Arm A's prompt file or its
    reading in a real run. No Robots is read from its `test` file only (6.5's pattern also matched `test_sft`, the
    same split again), and a sealed row that repeats an earlier one is left out.
  - D28. **Deviation from 6.5:** Arm A's prompt file is written a second time, from the real sets, after the void
    first run (KITE and KoMT-Bench opened for the first time, No Robots for the second), by the author's instruction
    quoted above; the void run's outputs are kept aside and not read. The cells and rules of Arm A are unchanged.
- **6 December 2026, night, the author** (with the second run's results): Arm A is final ("do not re-run Arm A again";
  `cells/a` and `prompts/sealed.*` kept untouched; 6.12). Arm B passed B0 and F2 and stopped at F1 (0.016). From
  `f/custom`'s responses he judged that the custom file had learned the tasks and that the score was at fault, and
  decided: the score amended (the end-of-turn marker removed properly, JSON read whatever its keys' order, other keys
  for the same values accepted or structure and content read cleanly, structured Markdown read for its content), the
  SFT, the merge and the custom file kept, and the resume with `cells/f`, `stage2.json` and `stage2.md` removed.
  - D29. **Deviation from 6.6 (F1), the author's decision, made after reading the custom file's responses (post
    hoc):** F1 reads the content rule of 6.13 at the registered threshold of 0.5; the registered house rule is read
    beside it for both files, by phrasing and by kind. For both rules a response ends at its first end-of-turn or
    end-of-text token, and a JSON object is found wherever it starts (two fragilities, 6.13 (e)). The sandbox's check
    that the registered rule scored the pasted `eval/2` response 1, and that the three responses are trained phrasings
    out of the house format, is recorded beside it (6.13): the amended F1 does not test the house format.
- **6 December 2026, decided while building the amendment (agreement 7):**
  - D30. Two diagnostics beside F, described, not gates: `template_check` and `survival` (6.13), the latter on the CPU
    before the format cells, its failure logged without stopping F. The content rule's details (what a fact is, the
    notation, the scopes, personal data left in `pii_mask`) are written in 6.13 and in `e2_qat_office`'s docstring
    before the re-reading. The first reading's files are moved aside (`first-reading/`) rather than deleted, so that
    the first reading's tokens can be compared with the second's.
- **7 December 2026, the author** (with Stage 2's `show`): every part finished, 21 of 21 cells done and the bundle
  complete with `seq2-T5.gguf`; the readings and the verdict are recorded as final (6.14): Arm B is go. No rule
  changed.
- **7 December 2026, the author:** the trained files published on Hugging Face (6.15) and the model card prepared in
  the repository, for him to upload, with `license: gemma`. Found while writing it, and left to him (agreement 7):
  Google's terms page places Gemma 4 under the Apache License 2.0, not the Gemma Terms of Use, so the card declared
  `apache-2.0` for him to confirm or change (6.15); he confirmed it the same day (next entry).
- **7 December 2026, the author:** the card uploaded as the Hugging Face repository's `README.md` (commit
  `ce52abddd4388820822c70278264ec6b78c32f2b`); `license: apache-2.0` confirmed as final; the release linked from the
  repository's `README.md`; the Apache License 2.0 text added at the root as `MODEL_LICENSE`, beside the code's GPL-3.0
  `LICENSE`, which his request would have replaced: whether the code is relicensed is left to him (6.15).
