# E2 Track 2: a one-pass parallel drafter with QAT on an open quantised runtime: pre-registration

**Status, 5 December 2026: Stage 0 is registered and built; it has not run on the server.** The author confirmed
the decisions T1 to T9 (Section 2) at 10:34 KST on 5 December 2026. Stage 0 trains nothing: it measures what
llama.cpp at `b13002` does with Google's quantised Gemma 4 E2B and its two assistants on the L4 and on the
server's CPU, and reads four gates and the size of Q3 by the rules of Section 4.3, which are fixed before it runs.
The pipeline ran end to end on tiny stand-ins in the sandbox where it was written (Section 4.7); no number of that
dry run is about Gemma 4. Stage 1 is a sketch (Section 5) and is registered, built and launched only after Stage 0
is read. Sections 2 to 4 are frozen once Stage 0 starts on the server: a later change is a deviation, recorded in
Section 7 with its date.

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

## 5. Stage 1 and Stage 2 (sketch; registered only after Stage 0 is read)

### 5.1 Stage 1

- **Data** (T6): the engine's own greedy rollouts of the Q4_0 target, up to 1,024 new tokens, on prompts mixed
  45% English, 45% Korean, 10% format directives, split disjointly from the development pair and the sealed sets;
  about 2.5 hours (T7).
- **Arms** (T4, T5): (a) sequential, Google's matched assistant fine-tuned on the rollouts against the mirror, with
  T5's Q4_0 fake quantisation of its table (straight-through); (b) one-pass with 4 slots in A3-0's form (one call
  drafts 4 tokens), warm-started from the same assistant. About 3 hours each (T7).
- **Reading**: each arm counted on the mirror (`engine_walk`) and measured in the engine where the engine can run it
  (the sequential arm), against both Google assistants.

### 5.2 The one-pass gate (T4)

The one-pass arm's predicted speed-up at G is tau_1p(G) / c_1p(G), with tau_1p counted on the mirror and c_1p from
Stage 0's measured costs (4.3, *predicted*). The llama.cpp patch that runs it (under `scripts/ncp/`, T9) is built if
its best predicted speed-up over G is at least 1.05 times the sequential arm's best measured speed-up, on the L4 or
on the CPU. Otherwise the one-pass arm is reported by its count and its prediction only.

### 5.3 Stage 2 (T3)

If Stage 1 says go: a Korean-adapted quantised target, its own rollouts and matched drafters trained by Stage 1's
recipe, and a protocol run on the sealed English and Korean sets.

## 6. What is built (5 December 2026)

| Path | What |
|---|---|
| `chat_vpa/e2_qat_quant.py` | GGML's Q4_0 and Q8_0 quantisers (bit for bit), the CPU backend's activation rules, straight-through fake quantisation, `engine_inputs` (hooks on a model's matrices) |
| `chat_vpa/e2_qat_gguf.py` | GGUF inventories, the converter's names, dequantised tensors in chunks of rows, `mirror_weights`, `mirror_drafter`, `engine_types`, `compare_checkpoint` |
| `chat_vpa/e2_qat_engine.py` | `llama-server` as the engine: command lines, requests, the counters (`/metrics`, the drafter's statistics line), one cell per server |
| `chat_vpa/e2_qat_stage0.py` | the plan, `models`, `prompts`, `run`, `mirror` (`engine_walk`, llama.cpp's window), `read` (the gates), `show`, the stand-ins |
| `scripts/ncp/e2_qat_stage0.sh` | Stage 0 in tmux (`setup`, `run`, `show`, `dry`) |
| `tests/test_e2_qat_*.py` | the quantisers against gguf-py and per-block loops; GGUF reading and the mirror (through the converter where it is set up); the engine's parsers on llama.cpp's own lines; the plan, the walk, the window, the readings on a run set by hand, and the dry run end to end |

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
