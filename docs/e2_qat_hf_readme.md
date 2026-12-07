---
license: apache-2.0
base_model:
- google/gemma-4-E2B-it
- google/gemma-4-E2B-it-qat-q4_0-gguf
library_name: gguf
language:
- ko
- en
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- speculative-decoding
- draft-model
- mtp
- quantization-aware-training
- qat
- gemma
- gemma4
- korean
---

# Gemma 4 E2B-it in Q4_0: QAT speculative drafters for llama.cpp, and a Korean office fine-tune

This repository holds two small drafters (70 MiB each) for speculative decoding of **Gemma 4 E2B-it in Q4_0** with
llama.cpp, and the Korean office-task fine-tune of that target for which the second drafter was trained. Both
drafters were trained quantisation-aware, against the 4-bit target they serve. They come from a pre-registered
experiment (E2 Track 2 of the Chat-VPA project, SLING AI Inc.), and every number below is from its records. All of
them were measured on one NVIDIA L4 with llama.cpp `b13002`. Read the caveats before you rely on any of them.

| Pair | Target | Drafter | Speed-up over plain decoding (L4) |
|---|---|---|---|
| Stock | Google's `gemma-4-E2B_q4_0-it.gguf` | `seq-T5.gguf` | 1.478x [1.459, 1.499] at G = 2 (336 unseen prompts) |
| Custom | `custom-Q4_0.gguf` (this repository) | `seq2-T5.gguf` | 1.666x [1.560, 1.787] at G = 4 (128 prompts); 2.548x on the Korean office tasks |

G is the number of tokens drafted per verification step. Brackets are 95% paired-bootstrap intervals over prompts.
**None of these speed-ups is lossless** (caveat 1).

## Files

| File | Size | SHA-256 (first 16 hex digits) | What it is |
|---|---|---|---|
| `seq-T5.gguf` | 70 MiB | `53a633dd94640179` | Drafter for Google's stock Q4_0 target `gemma-4-E2B_q4_0-it.gguf` (Stage 1) |
| `seq2-T5.gguf` | 70 MiB | `c7c4610460155c1b` | Drafter for `custom-Q4_0.gguf` (Stage 2) |
| `custom-Q4_0.gguf` | 3,194 MiB | `de07a8a03cc34108` | Gemma 4 E2B-it after a LoRA fine-tune on Korean office tasks, merged and quantised to Q4_0 (Stage 2) |
| `manifest.json` | small | | The measurement bundle's manifest: path, size and full SHA-256 of six files, and the llama.cpp tag |
| `e2_qat_bench.py` | small | | Benchmark of plain against drafted decoding in `llama-server` (Python standard library only) |
| `bench-prompts.jsonl` | small | | The custom pair's 128 measurement prompts as token ids of the chat template, with their subsets |

`manifest.json` describes the six-file bundle the project measured with. Three of its files are here. The other three
are not redistributed:

- `stock-Q4_0.gguf` is Google's `gemma-4-E2B_q4_0-it.gguf` from `google/gemma-4-E2B-it-qat-q4_0-gguf`.
- `qat-T5.gguf` and `float-T5.gguf` are the project's conversions of Google's two assistants to the T5 layout. Google
  publishes the assistants as safetensors; the recipe for the conversion is below.

Check any copy against the manifest's full SHA-256.

The drafters are Gemma 4 assistant models (`gemma4_assistant`), stored in the **T5 layout**: the token table, which
is also the output layer, in Q4_0, and every other tensor in F16. llama.cpp runs them with
`--spec-type draft-mtp`. A drafter works only with a target whose tokenizer and hidden size it was made for.
`seq-T5.gguf` was trained for the stock target and `seq2-T5.gguf` for the custom target.

## Results

All measurements use the same setup:

- **Software and hardware:** one NVIDIA L4 (24 GB), llama.cpp `b13002` (`e339c7d`) compiled with CUDA 13.0, one
  `llama-server` per configuration, one slot.
- **Server settings:** flash attention off, no prompt cache.
- **Requests:** greedy (top-k 1), 512 new tokens, the prompt sent as token ids of the model's chat template with
  thinking off.
- **Speed-up:** a configuration's decode rate (tokens after the first over their time, summed over prompts) over plain
  decoding of the same target.
- **Accepted drafts per step:** drafted tokens accepted per verification step, from the server's own counters.

### Stock pair: `seq-T5.gguf` on Google's Q4_0 target (336 sealed prompts)

The prompts are 128 from No Robots, 128 from KITE and 80 from KoMT-Bench. They were opened once, after development
was over, and are not distributed here. Plain decoding ran at 125.7 tokens per second, and a second plain run on 64 of
them at 0.996 of that rate. Each drafter at G = 2 gives a speed-up, with accepted drafts per step in brackets:

| Drafter | All 336 | KoMT-Bench (80) | KITE (128) | No Robots (128) |
|---|---|---|---|---|
| `seq-T5.gguf` (this repository) | 1.478x (0.893) | 1.602x (1.065) | 1.438x (0.843) | 1.432x (0.827) |
| Google's QAT assistant (T5 layout) | 1.492x (0.911) | 1.601x (1.062) | 1.455x (0.864) | 1.452x (0.852) |
| Google's float assistant (T5 layout) | 1.384x (0.760) | -- | -- | -- |

- `seq-T5.gguf` pays: 1.478x [1.459, 1.499].
- Against Google's QAT assistant it matches without beating it: 0.991 of its rate and 0.981 of its accepted drafts
  per step.
- Against Google's float assistant, which it was trained from: 1.175 of its accepted drafts per step and 1.068 of its
  rate.

### Custom pair: `seq2-T5.gguf` on `custom-Q4_0.gguf` (128 prompts)

The prompts are 64 Korean office tasks, 32 IFEval prompts and 32 IFEval-Ko prompts, as in `bench-prompts.jsonl`.
Plain decoding of the custom target ran at 126.4 tokens per second:

| Configuration | G | Tokens per second | Speed-up |
|---|---|---|---|
| `seq2-T5.gguf` (this repository) | 4 (its best) | 210.5 | 1.666x [1.560, 1.787] |
| Google's QAT assistant (T5 layout) | 3 (its best) | 204.3 | 1.616x |

- **Against Google's QAT assistant:** `seq2-T5.gguf` decodes 1.031 [1.001, 1.064] of its rate. At G = 4 it accepts
  1.082 [1.034, 1.132] of its drafts per step.
- **Against Google's float assistant:** at G = 4, `seq2-T5.gguf` accepts 1.343 [1.290, 1.395] of its drafts per step.
- **Export check:** the drafter's accepted drafts per step counted on a PyTorch replica of the target, over the
  engine's, is 1.004 [1.001, 1.006]. The exported file behaves as the trained drafter.
- **Against `seq-T5.gguf`:** on the custom target, `seq2-T5.gguf` accepts 1.068, 1.083, 1.106 and 1.124 times as many
  drafts as `seq-T5.gguf` at G = 1 to 4 (counted on the replica).

By subset, each drafter at its best G (speed-up, accepted drafts per step in brackets):

| Drafter (best G) | Korean office tasks (64) | IFEval (32) | IFEval-Ko (32) |
|---|---|---|---|
| `seq2-T5.gguf` (4) | 2.548x (3.184) | 1.257x (0.886) | 1.326x (0.987) |
| Google's QAT assistant (3) | 2.038x (1.969) | 1.361x (0.895) | 1.398x (0.943) |
| Google's float assistant (3) | 1.908x (1.756) | 1.255x (0.737) | 1.228x (0.688) |

A repeat of plain decoding at the end ran at 0.995 [0.994, 0.995] of the first rate. Served in reverse order, it
reproduced the first run's 128 responses token for token.

### The custom target

`custom-Q4_0.gguf` was fine-tuned to answer seven kinds of Korean office task in fixed house formats: meeting minutes,
e-mail to JSON, incident memo to JSON, expense report, a question on travel allowances, personal-data masking and a
to-do checklist. It was compared with Google's stock Q4_0 file on 64 tasks it had not seen; 29 of them use an
instruction phrasing that was not used in training.

| Check | Custom target | Stock target |
|---|---|---|
| All the facts of the reference answer present, in any layout (the content rule) | 0.672 (trained phrasings 0.629, new phrasing 0.724) | 0.422 |
| Exact house format (the registered rule) | 0.016 | 0.000 |
| Answers in Korean to the 32 IFEval-Ko prompts | 1.000 | 0.969 |
| Responses that loop | 0.000 | |
| Responses that end before 512 tokens | 0.836 | 0.766 |
| Mean response length (tokens) | 274 | 299 |
| Responses identical to the stock target's (of 128) | 3 | |

## Caveats

1. **Not lossless.**
   - In exact arithmetic, greedy speculative decoding returns exactly the target's greedy output.
   - In llama.cpp, a verification pass scores several drafted positions at once, in another floating-point order than
     one-token decoding, and at near ties the two choose different tokens.
   - In the project's first stage, no drafted configuration was token-identical to plain decoding on the L4 or on a
     CPU. This includes Google's own matched assistant. Plain decoding reproduced itself (64 of 64 prompts).
   - With a drafter, outputs are therefore close to the target's plain greedy output but not guaranteed identical to
     it. The drafted outputs' quality was not evaluated separately.
2. **The custom pair's gain lies in its own domain.**
   - On the Korean office tasks, `seq2-T5.gguf` decodes 2.548x and accepts 3.18 of its 4 drafts per step.
   - On the IFEval and IFEval-Ko prompts it accepts about as many drafts per step as Google's QAT assistant. At each
     drafter's best G overall (4 against Google's 3), it is slower there: 1.257x against 1.361x, and 1.326x against
     1.398x.
   - Its overall lead over Google's QAT assistant comes from the office half of the prompts. On general prompts,
     Google's assistant was faster on this target.
3. **The lead over Google's QAT assistant is thin.**
   - The lower end of its interval is 1.001.
   - Plain decoding drifted by 0.5% between the first run and the last.
   - The configurations ran in a fixed order, Google's assistants before `seq2-T5.gguf`. A GPU that slowed gradually
     therefore counted against `seq2-T5.gguf`.
4. **The fine-tune kept the tasks' content but not the house format.**
   - In bfloat16 the fine-tuned model reached 0.002 nats per token on held-out office tasks (from 0.632).
   - The Q4_0 file writes the exact house format for only 1 of 64 tasks.
   - Measured on the weights: the bfloat16 merge carries the whole LoRA update (cosine 0.995). The Q4_0 rounding
     carries 0.402 of it on average, with a cosine of only 0.181 to it. 0.752 of the Q4_0 blocks differ from the
     stock file's.
   - The content rule in the table above was adopted after the first reading of the outputs, replacing the
     pre-registered house-format rule as the gate. Read it as a description, not as a pre-registered result.
   - If you need strict output formats, validate the outputs or train the target quantisation-aware.
5. **One machine.**
   - Every rate here is from one L4, one build and the settings above.
   - Speed-ups depend on the GPU, the build, G and the settings. Measure on your hardware (below).
6. **The custom target is a research artifact.**
   - Its fine-tuning data were 6,000 synthetic office tasks and 6,000 of the stock model's own answers to public
     instruction prompts. The office tasks, the personal-data masking tasks among them, were generated from synthetic
     records.
   - Beyond the checks above it has not been evaluated for quality or safety.
   - It inherits Gemma 4 E2B-it's limitations.

## Quickstart (llama.cpp)

### Build llama.cpp `b13002`

This is the build that was measured. Later builds may rename the speculative-decoding flags.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && git checkout b13002
cmake -B build -DCMAKE_BUILD_TYPE=Release                       # macOS on Apple silicon (Metal is on by default)
# cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release      # a PC with an NVIDIA GPU (CUDA toolkit)
# cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release    # a PC with another GPU (Vulkan SDK)
cmake --build build --config Release -j --target llama-server llama-quantize
cd ..
```

With Visual Studio on Windows, the binaries land in `llama.cpp\build\bin\Release`.

### Download

```bash
pip install -U huggingface_hub
hf download ylee-sling/gemma-4-E2B-it-ko-qat-speculative --local-dir e2-qat
hf download google/gemma-4-E2B-it-qat-q4_0-gguf gemma-4-E2B_q4_0-it.gguf --local-dir e2-qat   # Google's stock target
```

Older versions of `huggingface_hub` call the command `huggingface-cli download`.

### Serve the custom pair (as measured: G = 4)

```bash
./llama.cpp/build/bin/llama-server -m e2-qat/custom-Q4_0.gguf -md e2-qat/seq2-T5.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -ngl 999 --spec-draft-ngl all -c 4096 -np 1 -fa off --port 8080
```

### Serve the stock pair (as measured: G = 2)

```bash
./llama.cpp/build/bin/llama-server -m e2-qat/gemma-4-E2B_q4_0-it.gguf -md e2-qat/seq-T5.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -ngl 999 --spec-draft-ngl all -c 4096 -np 1 -fa off --port 8080
```

### Ask (greedy)

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Turn these notes into meeting minutes with attendees, decisions and action items: ..."}],
  "temperature": 0, "top_k": 1, "max_tokens": 512}'
```

Korean prompts work the same way. The measurements did not use this endpoint: they sent each prompt to `/completion`
as the token ids of the chat template (one user turn, no system prompt, thinking off), with `top_k` 1.
`bench-prompts.jsonl` holds such ids.

The measurements ran with one slot (`-np 1`) and flash attention off (`-fa off`), as above. They also ran without a
prompt cache or context checkpoints (`-cram 0 -ctxcp 0`) and with `-fit off`, as `e2_qat_bench.py` runs them. Other
settings were not measured.

### Measure on your hardware

`e2_qat_bench.py` needs Python 3.9 or later, with the standard library only (`py` instead of `python3` on Windows).
For each configuration it runs one `llama-server` with the measured settings, running plain decoding first and last.
It reports each speed-up over the first plain run with a paired-bootstrap interval, along with tokens per cycle from
the server's counters and token identity with plain decoding.

```bash
cd e2-qat
BIN=../llama.cpp/build/bin
# the custom pair
python3 e2_qat_bench.py --bin "$BIN" --target custom-Q4_0.gguf --drafter seq2=seq2-T5.gguf \
  --g 2 3 4 --prompts bench-prompts.jsonl --out custom.json
# the stock pair, on the same 128 prompts (its published numbers come from the 336 sealed prompts)
python3 e2_qat_bench.py --bin "$BIN" --target gemma-4-E2B_q4_0-it.gguf --drafter seq=seq-T5.gguf \
  --g 1 2 3 --prompts bench-prompts.jsonl --out stock.json
# a quick look first: 16 prompts, 128 new tokens
python3 e2_qat_bench.py --bin "$BIN" --target custom-Q4_0.gguf --drafter seq2=seq2-T5.gguf \
  --g 4 --prompts bench-prompts.jsonl --limit 16 --n-predict 128 --out quick.json
```

Close other GPU work while it runs, and keep a laptop on power. `--fa on` measures with flash attention on (the
project's measurements ran with it off).

### Optional: Google's assistants as comparison drafters

```bash
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
hf download google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant --local-dir qat-assistant
python3 llama.cpp/convert_hf_to_gguf.py qat-assistant --outtype f16 --outfile qat-F16.gguf
./llama.cpp/build/bin/llama-quantize --token-embedding-type q4_0 qat-F16.gguf e2-qat/qat-T5.gguf F16
# the float assistant (google/gemma-4-E2B-it-assistant) the same way gives float-T5.gguf; then, for example:
# python3 e2_qat_bench.py ... --drafter seq2=seq2-T5.gguf --drafter qat=qat-T5.gguf --g 2 3 4 ...
```

## How the files were made

- **`seq-T5.gguf` (Stage 1)**
  - Starting point: Google's float assistant (`google/gemma-4-E2B-it-assistant`).
  - Data: 9,273 greedy continuations that llama.cpp produced with the stock Q4_0 target. The prompts were 45% English
    (`HuggingFaceH4/ultrachat_200k`, `databricks/databricks-dolly-15k`, `sahil2801/CodeAlpaca-20k`), 45% Korean
    (`MarkrAI/KoCommercial-Dataset`, `nlpai-lab/kullm-v2` without its Dolly rows) and 10% with format directives. Only
    the prompts were used; the responses are the target's own.
  - Training: 2.6 hours on one L4, as a sequential drafter unrolled over 4 draft positions, against a bfloat16 replica
    of the Q4_0 target. The T5 storage was simulated in training (quantisation-aware), so the exported file's forward
    pass equals the trained one.
  - Result in development (64 IFEval and IFEval-Ko prompts): 1.242x [1.186, 1.297] the float assistant's accepted
    drafts per step, and 0.944 [0.907, 0.976] of Google's QAT assistant's.
- **`custom-Q4_0.gguf` (Stage 2)**
  - Base: Google's QAT float checkpoint (`google/gemma-4-E2B-it-qat-q4_0-unquantized`). Its Q4_0 is Google's stock file
    block for block.
  - Fine-tune: LoRA of rank 16 on every projection of the text model, learning rate 2e-4, 222 steps (0.88 hours), on
    6,000 synthetic Korean office tasks and 6,000 replayed answers of the stock model.
  - Merge and conversion: merged in float32, stored in bfloat16, converted with llama.cpp `b13002`, and quantised to
    Q4_0 with every tensor at the stock file's type and shape.
  - Check: 1.0000 of its 58,220,544 Q4_0 blocks are Q4_0 of the merged checkpoint.
- **`seq2-T5.gguf` (Stage 2)**
  - Starting point: `seq-T5.gguf`'s weights.
  - Data: 8,038 greedy continuations of `custom-Q4_0.gguf`. Half were office tasks of the same seven kinds with other
    records, half new prompts of Stage 1's mix.
  - Training: continued for 2.28 hours (1,460 steps) against the custom target's bfloat16 replica, with the same
    quantisation-aware export.

## License and attribution

The model files are derivatives of Google's Gemma 4 models:

- `custom-Q4_0.gguf` of `google/gemma-4-E2B-it-qat-q4_0-unquantized` (Gemma 4 E2B-it).
- The drafters of `google/gemma-4-E2B-it-assistant`.

Google releases Gemma 4 under the Apache License 2.0 (https://ai.google.dev/gemma/apache_2). Its Gemma Terms of Use
page (https://ai.google.dev/gemma/terms) covers earlier Gemma models and points Gemma 4 to that license. These files
are released under the Apache License 2.0 as well. They are modified files:

- The target was fine-tuned with LoRA, merged and quantised to Q4_0.
- The drafters were trained further and stored in the T5 layout.

This repository is not affiliated with or endorsed by Google.

`e2_qat_bench.py` is licensed GPL-3.0-only (see its header). `bench-prompts.jsonl` holds, as token ids, three sets of
prompts:

- 64 synthetic office tasks generated for this project.
- The first 32 prompts of IFEval (Zhou et al., 2023, arXiv:2311.07911; google-research `instruction_following_eval`).
- The first 32 prompts of IFEval-Ko (`allganize/IFEval-Ko`).

The IFEval and IFEval-Ko prompts remain under their datasets' licenses.

Developed by Dr. Yeonseok Lee, SLING AI Inc. (Incheon, Republic of Korea).
