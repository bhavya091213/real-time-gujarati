# guju-sub

Live Gujarati speech → on-screen Gujarati captions + English translation,
built for keying onto a broadcast or projector feed (OBS / ProPresenter → ATEM).
Everything runs locally on one machine; no cloud services.

## How it works

1. A browser mic page (or `tools/mic_client.py`) streams 16 kHz PCM to the server.
2. Silero VAD gates speech; the utterance is re-decoded every ~0.5 s with
   [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
   and stable text is committed with LocalAgreement-2.
3. Filler words (um, uh, અં, એટલે…) are stripped by position-aware rules.
4. [IndicTrans2](https://huggingface.co/adalat-ai/ct2-rotary-indictrans2-indic-en-dist-200M)
   (CTranslate2, int8) translates to English.
5. Events are broadcast to a self-contained display page you drop into OBS.

English speech is recognised with NVIDIA
[Parakeet-TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
(CC-BY-4.0, NVIDIA; int8 ONNX export by
[istupakov](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx), run via
[onnx-asr](https://github.com/istupakov/onnx-asr)).

Auto mode identifies the spoken language with
[SpeechBrain](https://speechbrain.github.io/)'s
[`lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa)
(Apache-2.0), restricted to Gujarati vs English.

## Modes

The **Speech language** setting on the mic page picks the mode:

- **Gujarati + translation** (`gu`, default): IndicConformer captions, translated
  to English.
- **English only** (`en`): Parakeet captions, no translation. English names and
  terms are rewritten to BAPS house spelling by the glossary (below).
- **Auto** (`auto`): Gujarati or English is detected per utterance. Language ID
  runs on the first ~1.5 s of speech, and nothing is shown until it decides
  (so the first words appear about 1.5-2 s after speech starts). If it is still
  undecided after 3 s of speech, the utterance falls back to Gujarati. There is
  no translation in Auto. Needs both engines (`--engines gu,en`).

One language is used per utterance: the engine is chosen when the utterance
starts and a mode change applies from the next utterance. English re-decodes
use a 4 s window (Gujarati: 5 s) to keep each decode near 325 ms.

Memory: with both engines loaded the server uses about 3.6 GB RSS; the language
ID model adds about 250 MB and is loaded only when the English engine is. On a
low-RAM machine start with `--engines gu`, which disables English and Auto (both
fall back to Gujarati and the status strip shows a warning).

Fast Gujarati: `--gu-model fast` swaps the 600M multilingual IndicConformer for
AI4Bharat's Gujarati-only 120M model, quantised to int8 on first load. It
decodes about twice as fast (5 s window ~110 ms vs ~210 ms) and needs about
0.55 GB instead of 2.9 GB for the Gujarati engine; the download is ~460 MB
instead of 2.4 GB. Accuracy has only been checked on one clip, so try it on
your own recordings before relying on it (`tools/replay.py FILE --gu-model fast`).

Cloud speech APIs (optional): the mic page's **Speech engine** section can
switch from the bundled models to a streaming API, which is how
[sabha-stt](https://sabha-stt.vercel.app/) gets its near-instant captions.
Paste the provider's key there (only the last four characters are ever shown;
keys live in `~/.cache/gujusub/keys.json` with mode 0600, or come from the
environment variable listed next to the provider) and the server stops loading
the local ASR models on the next start. Providers:

| Backend | Service | Gujarati | Notes |
|---------|---------|----------|-------|
| `soniox` | Soniox `stt-rt-v5` | yes | Built-in Gujarati/English language ID and English translation (the local translator is not loaded). What sabha-stt uses. |
| `elevenlabs` | ElevenLabs Scribe v2 Realtime | yes | Language detection; translation stays local. |
| `deepgram` | Deepgram Nova-3 | yes (`language=gu`) | No Gujarati/English auto-detect; translation stays local. |
| `openai` | OpenAI Realtime `gpt-4o-transcribe` | unconfirmed | Text arrives per phrase after the server's VAD, so partials are coarser. |
| `sarvam` | Sarvam AI Saaras v3 realtime | yes (`gu-IN`) | Indian-language specialist; `language_code=auto` for Gujarati/English. |
| `azure` | Azure AI Speech (`gu-IN`) | yes | Needs key + region and `pip install azure-cognitiveservices-speech`. |

Audio leaves the machine with a cloud backend, and every provider bills per
minute of stream. None of the integrations has been run against the live
services yet (written from the vendors' docs, tested against fakes), so expect
to debug the first session with a real key. `--backend ID` on the command line
sets the same saved setting.

See [`wiki/`](wiki/README.md) for architecture, design decisions, gotchas, and
the broadcast setup guide.

Indic-Transcribe Core: `--gu-model core` uses
[`bodhan-ai/indic-transcribe-core`](https://huggingface.co/bodhan-ai/indic-transcribe-core),
the newer model AI4Bharat points to (1.2B FastConformer encoder + Transformer
decoder, fine-tuned from Canary 1B v2). It is opt-in and experimental here:

- 4.6 GB download, gated (accept its terms on the model page and log in, see
  Quick start) and under the Bodhan AI Open Model License, not MIT.
- No word confidence or word timing, so the confidence gates are inactive and
  each partial re-decodes up to the whole 12 s utterance.
- Its model card lists Linux with an NVIDIA GPU as the supported platform and
  streaming as unsupported. Here it runs on CPU or `--device mps` only (CUDA
  is not wired up), and CPU speed for live captions has not been measured. If
  a decode takes longer than about 2 s the captions fall behind and do not
  catch up during continuous speech (watch `lag_s` in the status strip), so
  check it first with `python tools/prefetch_models.py --gu-model core --verify`
  and `python tools/replay.py FILE --gu-model core`.

## Quick start

Requires Python 3.11 or newer (the installer finds it, and on macOS installs
`python@3.12` with Homebrew if needed).

```bash
git clone <repo-url> guju-sub && cd guju-sub
./start.sh --open            # macOS
start.cmd --open             :: Windows (Command Prompt)
```

On first run the start script calls the installer: it creates `.venv/`,
installs the dependencies, pre-downloads the ~1 GB of models, and loads them
once to verify. It then starts the server and, once it is ready, opens the mic
page (`/`) and the broadcast page (`/display`) in your browser. Later runs skip
the install and start in ~10 s. Ctrl-C stops the server. The start script stops
anything already listening on the port first (use `--keep-port` to skip).

Windows prerequisites: Python 3.11+ from
[python.org](https://www.python.org/downloads/windows/) (tick **Add python.exe
to PATH**) and the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++"), because `IndicTransToolkit` ships no Windows
wheel and pip compiles it.

Hugging Face login (once per machine): the default Gujarati model,
[IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual),
is gated. Sign in on huggingface.co, accept the access conditions on the model
page, create a Read token, then log in with `.venv/bin/hf auth login` (Windows:
`.venv\Scripts\hf auth login`) or set `HF_TOKEN` (older installs without `hf`: `huggingface-cli login`). Without it the installer stops
at the model download and prints these steps. `--gu-model fast` uses an ungated
model and needs no login.

The installers can also be run directly (`./install-osx.sh` /
`install-windows.cmd`; `--dev` adds pytest/ruff and runs the tests,
`--skip-models` defers the download). They are safe to re-run.

Manual install:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m gujusub.server
```

## Flags

`start.sh` / `start.cmd` take their own flags and pass everything else to the
server unchanged. Run from any directory; relative paths (e.g. `--replay FILE`)
resolve from the repo root.

| Flag | Where | Default | Meaning |
|---|---|---|---|
| `--setup` | start script | off | Run the installer first even if `.venv` exists |
| `--skip-models` | start script | off | Pass to the installer (defer the model download) |
| `--open` | start script | off | Open the mic page and `/display` in the browser once the server is ready |
| `--display-only` | start script | off | Open only `/display` (e.g. a check on the OBS machine) |
| `--threads N` | start script | perf cores | Set `GUJUSUB_THREADS=N` |
| `--model-dir PATH` | start script | `~/.cache/gujusub` | Set `GUJUSUB_MODEL_DIR=PATH` |
| `--replay FILE [flags]` | start script | | Run `tools/replay.py FILE ...` instead of the server |
| `--verify` | start script | | Load both models once and exit |
| `--keep-port` | start script | off | Do not stop an existing listener on the server port before starting |
| `--test` | start script | | Run pytest and exit |
| `--help` | start script | | Usage plus the live server flag list |
| `--device cpu\|mps` | server | `cpu` | ASR device; `mps` is Apple Silicon only (Windows uses `cpu`) |
| `--engines LIST` | server | `gu,en` | ASR engines to load: `gu,en` or `gu` (low RAM) |
| `--gu-model full\|fast\|core` | server | `full` | Gujarati engine: `full` (600M multilingual), `fast` (Gujarati-only 120M int8, ~2x faster, ~2.3 GB less RAM) or `core` (Indic-Transcribe Core 1.2B, experimental, gated 4.6 GB) |
| `--lang CODE` | server | `gu` | Deprecated no-op; use `--engines` and the Speech language setting |
| `--port N` | server | `8765` | HTTP/WebSocket port |
| `--no-translate` | server | off | Skip Gujarati to English translation |
| `--no-filter` | server | off | Show filler words instead of hiding them |
| `--backend ID` | server | saved setting (`local`) | Speech engine: `local` (bundled models) or a cloud provider `soniox`, `elevenlabs`, `deepgram`, `openai`, `sarvam`, `azure`. Saved as `asr_backend`; with a cloud backend the local ASR models are not loaded |

## Configuration

The settings panel on the mic page (`/`) is the way to configure speech language, translation, and every caption style. Settings are stored on the server and pushed live to `/display`. Content modes are `primary` (ASR text), `translation`, and `both`.

| Environment variable | Default | Meaning |
|---|---|---|
| `GUJUSUB_THREADS` | performance-core count (min 2) | ONNX Runtime / CTranslate2 thread count |
| `GUJUSUB_SETTINGS` | `~/.cache/gujusub/settings.json` | Where the server persists panel settings |
| `GUJUSUB_MODEL_DIR` | `~/.cache/gujusub` | Where the symlink-free ASR model copy lives |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face hub cache (downloaded models) |

- **Models.** About 1.8 GB total: the IndicConformer ASR model, the Parakeet
  English model (~630 MB), the SpeechBrain language-ID model (~86 MB on disk,
  ~250 MB in memory) and the IndicTrans2 CTranslate2 translator, downloaded once into the hub cache. The
  ASR model is also hardlinked into `GUJUSUB_MODEL_DIR` (no extra disk) because
  recent onnxruntime refuses to load external weights through the cache's
  symlinks.
- **BAPS glossary.** English captions and translations are passed through a
  glossary of BAPS names and terms (667 entries, house style without
  diacritics, e.g. "Pramukh Swami Maharaj") packaged in
  `gujusub/data/glossary_baps.json`. Point `GUJUSUB_GLOSSARY` at your own JSON
  file to override it; the file is re-read within ~2 s of being saved, and a
  broken file keeps the previous entries. Schema:
  `{"entries": [{"canonical": "Satsangi", "variants": ["satsangi", "satsangee"],
  "category": "concept", "safe": true}]}`. Matching is case-insensitive and
  longest-first; `safe: false` marks ordinary English words (e.g. "beta") that
  are only rewritten when the spelling differs from the canonical by more than
  letter case. Only 195 of the 667 packaged entries are source-verified.
- **Confidence trimming.** Two sliders on the mic page: *Word min* drops
  individual words below that confidence before they can be committed;
  *Utterance min* drops a whole decode whose kept words average below it (noise,
  music, the wrong language). 0 turns a stage off. Defaults are 0.5 and 0.7
  (provisional, calibrated on one Gujarati clip plus synthetic English; see
  `tools/calibrate_confidence.py`). A single confident word is kept ("Amen").
  The gate is weak for English: Parakeet is often confident on junk. Settings
  saved before these defaults existed stay at 0 until reset (see
  `wiki/gotchas.md`).
- **Audio input.** Open the mic page, choose the input in the device selector,
  click **Start mic**.
- **Display page** (`/display`, add as an OBS browser source): output only,
  no panel; `f` for fullscreen. Old URL-parameter links still work as a
  fallback but server settings win. See
  [`wiki/broadcast-setup.md`](wiki/broadcast-setup.md) for the OBS recipe.
- **Performance.** Threads default to the performance cores. On a Mac mini
  running OBS on the same machine, lower `--threads` if OBS drops frames.
  Measure latency with
  `./start.sh --replay samples/test-guju.m4a --loop-to 60 --no-endpoint --translate`
  (see `tools/replay.py --help`).

## Layout

```
gujusub/            Python package
  server.py         FastAPI app: /, /display, /ws (audio in), /ws/view (broadcast out)
  streaming.py      VAD-gated streaming transcriber with LocalAgreement commits
  asr_engine.py     IndicConformer wrapper
  engine.py         ASR engine types/interface
  engines.py        Engine registry (--engines), per-utterance engine selection
  lid.py            Spoken-language ID (SpeechBrain ECAPA, gu/en) + Auto decision policy
  engine_parakeet.py Parakeet-TDT English engine (onnx-asr, int8)
  engine_gu_fast.py Gujarati-only IndicConformer 120M engine (--gu-model fast, int8)
  engine_gu_core.py Indic-Transcribe Core 1.2B engine (--gu-model core, experimental)
  hf_access.py      explains the Hugging Face login when a gated model is refused
  confidence.py     Confidence trimming + utterance gate
  glossary.py       BAPS glossary matcher (data/glossary_baps.json)
  threads.py        Thread-count policy (GUJUSUB_THREADS)
  fillers.py        Filler-word suppression
  translator.py     IndicTrans2 on CTranslate2 + pass-through guard
  it2_compat.py     Shims for IndicTransToolkit under transformers 5.x
  static/           index.html (mic page), display.html (broadcast page)
tools/              mic_client.py (terminal client), transcribe_file.py (offline check), replay.py (latency benchmark), calibrate_confidence.py (threshold sweeps)
tests/              pytest suite
samples/            Short Gujarati test clip
wiki/               Project knowledge base (read this before changing things)
start.sh            macOS launcher (installs on first run)
start.cmd           Windows launcher
install-osx.sh      macOS installer
install-windows.cmd Windows installer
```

## Development

```bash
pip install -r requirements-dev.txt
pytest                         # 416 tests, no models loaded
ruff check .                   # lint
python tools/transcribe_file.py samples/test-guju.m4a --translate
python tools/replay.py samples/test-guju.m4a --loop-to 60 --no-endpoint --translate   # latency/lag benchmark
```
