# speakbench: a local speaking-practice bench

Talk with a tutor in **English, French, German, Spanish or Brazilian Portuguese**, entirely on this
machine:

```
 mic ──► STT: Parakeet TDT 0.6B v3 ──► LLM: Gemma 4 E2B ──► TTS: Phonon 40m multilingual ──► speakers
         NeMo-Speech.cpp, GPU           llama-server, GPU      ptts, GPU (or CPU), in process
         (http :8091)                   (http :9931)              │
                                              └──► written corrections (shown while the reply plays)
```

The tutor answers in short spoken sentences, at your CEFR level. A second, schema-constrained request
checks what you said and prints a correction and explanation in your own language while the reply
is still playing, so it adds no wait.

## Fresh checkout

The downloaded weights and vendor binaries are not tracked by git; fetch and verify them first:

```sh
./download-vendor.sh            # NeMo-Speech.cpp 0.3.1 linux-x86_64-cuda release (SHA-256 checked)
./download-checkpoints.sh       # Phonon, Parakeet and Gemma GGUFs (SHA-256 checked)
uv sync                         # installs ptts from vendor/wheels/
```

`gradium/phonon-40m-multilingual` is gated: accept its terms on Hugging Face and set `HF_TOKEN`
(or run `hf auth login`). `download-checkpoints.sh --voices` also pre-caches the 10 default voices.
The CUDA `ptts` wheel is built locally, not published; see [Phonon on the GPU](#phonon-on-the-gpu)
or use `./download-vendor.sh --build-wheel` (`--cpu-wheel` fetches PyPI's CPU-only build).
Both scripts are idempotent and skip files whose checksum already matches.

### Configuration

All local paths are configurable through environment variables, or through an untracked `.env` file in
the project root (gitignored) that all three shell scripts load automatically. No machine-specific
paths are committed.

| Variable | Default | Used by |
|---|---|---|
| `MODEL_DIR` | `$HOME/models` | weights directory for `servers.sh` and `download-checkpoints.sh` |
| `LLM_DIR` | `$MODEL_DIR` | directory holding `gemma-4-e2b/` |
| `LLAMA_SERVER` | `llama-server` on `PATH` | path to your CUDA llama.cpp server binary |
| `ASR_MODEL` | `$MODEL_DIR/parakeet-tdt-0.6b/parakeet-tdt-0.6b-v3.q8_0.gguf` | local Parakeet GGUF |
| `NEMO_SPEECH` | `$PWD/vendor/nemo-speech/bin/nemo-speech` | vendored STT binary |
| `SPEECH_CPP` | `speech` on `PATH` | alternative STT binary (`STT=speechcpp`) |
| `HF_TOKEN` | — | Hugging Face token for the gated Phonon model and voices |
| `HF_ENDPOINT` | `https://huggingface.co` | Hugging Face mirror for `download-checkpoints.sh` |
| `PTTS_SRC` | — | your `gradium-ai/xn-ptts` checkout, for `download-vendor.sh --build-wheel` |
| `PROJECT_DIR` | current directory | project root, used in the manual wheel rebuild commands below |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA toolkit used when building the `ptts` wheel |
| `CUDARC_CUDA_VERSION`, `CUDA_COMPUTE_CAP`, `PTTS_PYTHON` | `13030`, `86`, `python3.14` | `ptts` wheel build settings |

For example, a private `.env` file can contain `LLM_DIR=/path/to/your/models` and `LLAMA_SERVER=/path/to/llama-server`.

## Run it

```sh
./servers.sh                           # terminal 1: LLM + STT servers; Ctrl-C stops both
uv run speakbench --lang fr --level A2 # terminal 2
```

At the prompt: **Enter** to speak, **Enter** again to stop. You can also type a sentence instead.
`/r` repeats the last reply, `/slower` and `/faster` change the speaking pace, and `/q` quits.

```sh
uv run speakbench --lang de --level B1 --native uk --topic "ordering in a café"
uv run speakbench --lang fr --gender female       # "je suis allée" is right, "je suis allé" a mistake
uv run speakbench --lang fr --tutor-gender male   # Lucien, who says "je suis allé" about himself
uv run speakbench --lang es --slow 0.3            # a slower voice
uv run speakbench --lang pt --voice Davi          # any Phonon catalog voice (12-37 per language)
STT=speechcpp ./servers.sh                        # Parakeet on speech.cpp instead of NeMo-Speech.cpp
uv run speakbench --tts-device cpu               # Phonon on the CPU (default auto: CUDA when available)
```

`uv run speakbench --help` lists everything. That includes non-interactive runs, `--say TEXT` and `--wav FILE`
(both repeatable), with `--out-dir` to write the replies to WAV files instead of playing them.
Each session is logged to `sessions/<time>-<lang>.jsonl`: what you said, the replies, the feedback,
word timings and latencies. `--no-log` turns this off.

## Which runtime runs which model, and why

| Model | File | Runtime | Notes |
|---|---|---|---|
| Parakeet TDT 0.6B v3 (STT) | `$MODEL_DIR/parakeet-tdt-0.6b/…q8_0.gguf` | [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) 0.3.1, the prebuilt CUDA release in `vendor/` | This GGUF is NVIDIA's own format, for NeMo-Speech.cpp: speech.cpp refuses it ("written for another program"). |
| Phonon 40m multilingual (TTS) | `$MODEL_DIR/phonon-40m-multilingual/model.q8.gguf` | [`ptts`](https://github.com/gradium-ai/xn-ptts) 0.8.5 (Gradium's Rust runtime), built from source with CUDA: `vendor/wheels/` | Not supported by speech.cpp. PyPI's wheel is CPU-only; see [Phonon on the GPU](#phonon-on-the-gpu). `checkpoints/phonon-40m-multilingual/` holds the `config.json` and `tokenizer.json` from the gated HF repo, plus a symlink to the local weights. |
| Gemma 4 E2B (LLM) | `$LLM_DIR/gemma-4-e2b/…UD-Q4_K_XL.gguf` | your CUDA `llama-server` (`LLAMA_SERVER`) | Note the folder is `gemma-4-e2b`, not `gemma-e2b`. This llama-server listens on 9931 by default, not 8080. |

The two models' languages overlap in five: Phonon multilingual speaks en/fr/de/es/pt, and Parakeet v3
recognizes those among 25 European languages.

**Self-hosted.** NeMo-Speech is given a local model path, so it never downloads. `servers.sh` also runs it
with an empty `PATH`, so it cannot even find `curl`, the only way it has to download. Checked: it listens
only on 127.0.0.1 and opens no outbound connection. Its binary contains no URL besides huggingface.co, and it
links no TLS or HTTP library. Phonon voices are fetched once from `gradium/phonon-voices` and then cached by
`ptts`. All 10 default voices are cached here.

Default voices: one woman and one man per language, both calm and adult or middle-aged.

| Language | Woman (default) | Man (`--tutor-gender male`) |
|---|---|---|
| English | Hadley | Preston |
| French | Tiphaine | Lucien |
| German | Josefine | Henrik |
| Spanish | Nerea | Iker |
| Brazilian Portuguese | Flávia | Vitor |

Parakeet transcribes the men's voices as well as the women's: 0–5% WER on the STT bench sentences.

## Benchmarks (RTX 3080 Laptop, Ryzen 9 5980HS)

The three benchmark scripts are included, so these numbers can be re-measured.

**End to end**, from the moment you stop speaking to the first audio of the reply: about **0.1 s**.
That is STT about 20 ms, LLM first token about 30 ms, then the LLM finishing the first sentence and
Phonon's first chunk. The reply plays while the rest is still being generated. Measured on typed
turns, which skip the STT: 0.06–0.07 s with Phonon on CUDA, and 0.07–0.08 s on the CPU.

**STT**: `uv run speakbench-stt nemo=http://127.0.0.1:8091 [other=URL…]`. It sends 10 learner-like sentences
in the 5 languages, synthesized by Phonon, each 5 times.

| Runtime (Parakeet v3, Q8_0, GPU) | p50 latency | WER |
|---|---|---|
| NeMo-Speech.cpp 0.3.1 (local GGUF) | **13 ms** | 2.2% |
| speech.cpp 0.18.1 (its own GGUF) | 19 ms | 2.2% |

Both write learners' mistakes as spoken ("I have went", "yo soy no"), which a tutor needs. The 2.2% comes
from French homophones in the synthetic audio (allé/allée, ami/amie) and one "favorito" → "favorita".
NeMo-Speech's per-word `confidence` is always 1, so it cannot point at mispronounced words.

**LLM**: `uv run speakbench-llm local=http://127.0.0.1:9931`. It runs 16 scripted
learner answers in 5 languages, 11 with a mistake and 5 without. A separate "gender" score covers 27 answers
that are right or wrong only given a gender:
- 8 about the learner: a woman saying "je suis allé". The tutor is of the other gender, so mixing the two up
  shows.
- 7 about the tutor: "tu es prêt ?" to a female tutor.
- 12 about both: a man saying "Yo estoy cansado. ¿Y tú estás cansada?" to a female tutor.

| Model (Q4) | first token | reply | feedback | feedback right | notes |
|---|---|---|---|---|---|
| Gemma 4 E2B | 0.03 s | 0.11 s | 0.6 s | **94%** | Short, level-appropriate replies; corrections mostly right. |

Gemma is the default. Thinking is turned off per request (`enable_thinking: false`): a spoken reply
cannot wait for it. On the gender cases Gemma is right 26 times in 27. It misses one German case: a man
asking a female tutor "Bist du Lehrerin?" is "corrected" to *Lehrer*. Without `--gender`, Gemma gets 3 of
the 8 learner cases right, since it then accepts both forms.

Results vary a little between identical runs, even at temperature 0, because llama-server is not
bit-for-bit deterministic. A case or two of difference is noise.

**TTS**: `uv run speakbench-tts`. It runs 10 tutor-like sentences in 5 languages, each 5 times, on every
device the installed `ptts` has. All runs use Phonon 40m multilingual q8 with 4 CPU threads.

| ptts build, device | first chunk p50 | speed | CPU s per audio s |
|---|---|---|---|
| source build, **CUDA** (RTX 3080 Laptop) | **4 ms** | **83×** real time | **0.013** |
| source build, CPU (`target-cpu=native`) | 23 ms | 9.6× | 0.43 |
| PyPI wheel, CPU (x86-64-v3) | 26 ms | 10.3× | 0.40 |

On the GPU, Phonon takes about 0.5 GB of VRAM and a thirtieth of the CPU time. Its end-to-end gain is
small (about 10 ms), since the LLM's first sentence dominates. The source build's
native CPU code is no faster than PyPI's. On the CPU, 4 threads is the best setting: 16 threads runs
at 7×.

## Phonon on the GPU

The `ptts` wheel on PyPI runs on the CPU only. Its runtime has a CUDA backend that accepts q8_0 weights,
behind the `cuda` build feature. `vendor/wheels/ptts-0.8.5-cp39-abi3-linux_x86_64.whl` was built from
`gradium-ai/xn-ptts` at tag `v0.8.5`, and `pyproject.toml` points `ptts` at it. That wheel still runs
on the CPU too: `--tts-device cpu`. Set `PTTS_SRC` (your checkout) and `CUDA_HOME` (your CUDA toolkit),
then rebuild with `./download-vendor.sh --build-wheel`, or run the equivalent steps by hand:

```sh
cd "$PTTS_SRC"
PATH="$CUDA_HOME/bin:$PATH" CUDA_HOME="$CUDA_HOME" \
  CUDARC_CUDA_VERSION=${CUDARC_CUDA_VERSION:-13030} CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP:-86} \
  uvx maturin build --release --features cuda -m ptts-pyo3/Cargo.toml \
  --interpreter "${PTTS_PYTHON:-python3.14}"
cp target/wheels/ptts-*.whl "$PROJECT_DIR/vendor/wheels/"
cd "$PROJECT_DIR" && uv lock --refresh-package ptts && uv sync --reinstall-package ptts
```

- It needs CUDA 13.5's NVRTC and cuRAND, which `cudarc` links:
  `sudo dnf install cuda-nvrtc-13-5 cuda-nvrtc-devel-13-5 libcurand-13-5 libcurand-devel-13-5`.
- `CUDARC_CUDA_VERSION=13030`: `cudarc` 0.19.9 knows CUDA up to 13.3 and refuses to build for 13.5. This
  setting builds against the 13.3 API, and the 13.5 libraries keep that ABI.
- `CUDA_COMPUTE_CAP=86` is the RTX 3080 Laptop's architecture.
- `uv lock --refresh-package ptts`: `uv.lock` records the wheel's hash, so a rebuilt wheel at the same path
  fails `uv sync` until the lock is refreshed.
- A build against CUDA 12.9 (with `NVCC_APPEND_FLAGS=-allow-unsupported-compiler`, since its `nvcc`
  stops at gcc 14) measured the same: 4 ms to the first chunk, 85× real time.

With q8 weights, ptts's own `device="auto"` picks the CPU. speakbench's `--tts-device auto` asks for CUDA
explicitly when the build has it, and falls back to the CPU if CUDA fails to start.

## Design notes and limits

- **The reply and the feedback are two requests.** Asked for both in one answer, with a marker between
  them, Gemma E2B dropped the feedback and skipped the corrections. Feedback is constrained to a JSON
  schema (llama-server turns it into a grammar), so it always parses. Its explanation field is named after
  your language (`explanation_in_Ukrainian`). With a plain `explanation` key, Gemma wrote it in the
  wrong language 8 times in 12, mostly the language being learned.
- **`--gender`** (`unspecified`, `female` or `male`) goes into both prompts. The tutor uses those forms
  when it addresses you, and the feedback treats the other form as a mistake when you speak about
  yourself. Each language gets an example pair in the prompt: *allé/allée*, *cansado/cansada*,
  *obrigado/obrigada*, *Student/Studentin*. With `unspecified`, both forms are correct and the tutor
  avoids gendered forms where it can.
- **The tutor is named after its voice** ("You are Nerea, a friendly Spanish conversation partner").
  Without a name, Gemma made one up when asked: "Me llamo Ana" in Nerea's voice, in 25 of 30 replies. With
  it, the tutor gave its voice's name 30 times in 30.
- **The tutor has a gender too**, taken from its voice: `--tutor-gender` picks the language's woman's or
  man's voice, and `--voice NAME` uses that voice's gender from the catalog (`ptts` doesn't expose it, so it
  is read from the catalog's cached `voices.jsonl`). It decides:
  - The forms the tutor uses about itself. Without this, Gemma spoke as a man: 7 of 8 gendered replies
    were masculine with a woman's voice. With it, 22 of 23 matched the voice.
  - Which forms are right when you describe the tutor ("tu es prête ?" to a woman).

  When both genders are set, the feedback request also repeats who is who next to your sentence. In a
  test this took mixed cases from 18 to 21 right out of 24. With only the tutor's gender set, the reminder
  made Gemma apply the tutor's gender to "I", so it is left out then.
- **The feedback comes from a 2B model.** It can flag a correct sentence, miss an error, or give a wrong
  reason for a right correction. Corrections that only change punctuation or capitals are dropped.
- **Parakeet detects the language itself**, and the language hint is only checked, so heavily accented
  speech can come out as another language's words. The bench warns when the server reports another language.
- **Push-to-talk only.** There is no voice activity detection or barge-in yet. Ctrl-C stops a reply.
- **Licenses**: Phonon 40m multilingual weights are CC BY-NC 4.0 (non-commercial). Parakeet is CC-BY-4.0.

## Files

```
servers.sh              starts llama-server + nemo-speech (or speech.cpp); logs in logs/
download-vendor.sh      fetches and verifies the NeMo-Speech.cpp release into vendor/
download-checkpoints.sh fetches and verifies the model weights and config from Hugging Face
speakbench/cli.py       the practice loop: record → transcribe → reply + speak → feedback
speakbench/tutor.py     prompts, feedback schema, sentence splitting for streaming TTS
speakbench/llm.py       llama-server client (streaming, JSON schema)
speakbench/stt.py       client for OpenAI-style /v1/audio/transcriptions (NeMo-Speech or speech.cpp)
speakbench/tts.py       Phonon via ptts
speakbench/voices.py    Phonon's voice catalog with each voice's gender; resolves --voice / --tutor-gender
speakbench/audio.py     mic capture; synthesis and playback in parallel threads
speakbench/llmbench.py  speakbench-llm: compare LLM endpoints
speakbench/sttbench.py  speakbench-stt: compare STT endpoints
speakbench/ttsbench.py  speakbench-tts: Phonon on each device
checkpoints/            Phonon config + tokenizer, symlinked weights
vendor/nemo-speech/     NeMo-Speech.cpp 0.3.1 linux-x86_64-cuda release (SHA-256 checked)
vendor/wheels/          ptts 0.8.5 built with CUDA
```
