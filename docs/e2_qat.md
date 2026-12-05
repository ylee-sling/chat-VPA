# E2 Track 2: a one-pass parallel drafter with QAT on an open quantised runtime: pre-registration

**Status, 5 December 2026, evening: Stage 0 ran on the server and is read (Section 4.8): go, not lossless. Stage 1 is
registered (Section 5), built and dry-run in the sandbox; it has not run on the server.** The author confirmed the
decisions T1 to T9 (Section 2) at 10:34 KST on 5 December 2026. Stage 0 trained nothing: it measured what llama.cpp
at `b13002` does with Google's quantised Gemma 4 E2B and its two assistants on the L4 and on the server's CPU, and
read four gates and the size of Q3 by the rules of Section 4.3. Its reading (17:18 KST): K0-1, K0-2 (on the L4) and
K0-4 hold, K0-3 does not (no drafted configuration is token-identical to the plain run, so every speed-up of the track
is labelled not lossless), and Q3 is big (the float assistant keeps 0.760 of the QAT assistant's accepted drafts per
cycle on Google's Q4_0 file). Stage 1 trains Google's float assistant against the mirror of that file at T5's
precision, as a sequential arm and as a one-pass arm, and reads U1 to U5 (Section 5.5), which the author confirms or
amends before `read` runs. Sections 2 to 4 are frozen; Section 5 is frozen once Stage 1 starts on the server. A later
change is a deviation, recorded in Section 7 with its date.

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

  *Flash attention off* is a decision of this registration (Section 7, D2): on the dry run's stand-ins, with flash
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
setup now adds a missing dependency of gguf-py the same way (Section 7).

## 5. Stage 1 (registered 5 December 2026; `scripts/ncp/e2_qat_stage1.sh`)

Section 1's second question, on the deployed target: can we train, on one L4, a sequential drafter and a one-pass
drafter that drafts 4 tokens in one call, both quantisation-aware against Google's Q4_0 file, and how close do they
come to Google's matched drafter in the engine? Built and dry-run in the sandbox on 5 December 2026 (5.8); not run on
the server. The rules of 5.5 are drafted for the author: he confirms or amends them before `read` runs (the run
itself does not depend on them).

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

### 5.5 Readings (drafted 5 December 2026 for the author's confirmation)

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

If Stage 1 says go: a Korean-adapted quantised target, its own rollouts and matched drafters trained by Stage 1's
recipe, and a protocol run on the sealed English and Korean sets (with 300 held-out Korean prompts if KITE and
KoMT-Bench hold fewer than 300, T6: drawn from rows of the Korean sources that Stage 1's mix did not list, which its
`prompts/*.jsonl` record).

## 6. What is built (5 December 2026; Stage 1 the same evening)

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
| `tests/test_e2_qat_*.py` | the quantisers against gguf-py and per-block loops; GGUF reading and the mirror (through the converter where it is set up); the engine's parsers on llama.cpp's own lines; the plan, the walk, the window, the readings on a run set by hand, and the dry run end to end; for Stage 1, the mix's shares in every prefix, the sources' filters and orders, the writer's bookkeeping, T5's rounding and its gradient, the tie kept and trained, the start check, the wrapped output products, the horizon, U1 to U5 and the verdicts on runs set by hand, and Stage 1's dry run end to end |

## 7. Decision record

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
