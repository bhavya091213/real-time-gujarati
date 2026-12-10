# Design decisions

## Streaming: VAD + LocalAgreement-2 (pre-2026-09-01)

Offline CTC model, so real-time is faked by re-decoding the growing utterance
buffer every 480 ms and committing only the common prefix of the last two
hypotheses (whisper_streaming, Machacek et al. 2023). Committed text never
retracts, which is what makes it safe to show on air.

## Filler suppression is a display transform, not an ASR change (2026-09-01)

`fillers.clean_event` runs on each `TranscriptEvent` *after* the commit logic
and *before* translation. Reasons:

- It cannot destabilise LocalAgreement (the streaming state never sees it).
- Cleaner Gujarati in → cleaner English out of the translator.
- `--no-filter` restores raw output for debugging.

### Two tiers

- **ALWAYS**: pure hesitations (`um uh er hmm mm ah`, Gujarati `અં અઅ ઉં હં હમ હમ્મ`)
  — dropped wherever they stand alone.
- **CONTEXTUAL**: real words that are fillers only by position
  (`like so well right okay basically actually`, phrases `you know / I mean /
  sort of / kind of`, Gujarati `એટલે`, `એટલે કે`, `મતલબ`). Dropped only when they
  open an utterance, follow a hesitation ("um like"), stutter ("like like" →
  drop the first), or dangle at the end of a **final** utterance (trailing
  hesitations are skipped when checking, so "…so um" trims both).
- `હવે` ("now") was deliberately **excluded** — too common as a real word.

Committed and tail are filtered *jointly* so a phrase spanning the boundary
("you | know") is still caught, then split back. Utterances that were entirely
fillers are suppressed server-side (no event sent).

## Translator pass-through guard (2026-09-01)

The distilled IndicTrans2 model occasionally copies Gujarati source through
instead of translating (seen live: Gujarati text ending in "translation.").
`translator.looks_untranslated()` treats output with >50 % Gujarati code
points (counting vowel signs, which are not `isalpha()`) as failed and returns
`""`. The display page then keeps the last good English for that utterance.
Threshold was chosen so "My name is ભવ્ય" (a name) still passes.

## Separate receive-only `/ws/view` socket (2026-09-01)

The output page must not own the microphone. `/ws` is one-per-mic-client and
carries audio; `/ws/view` fans out every event to any number of viewers (OBS,
a preview browser, a confidence monitor). Viewers reconnect with 1 s → 10 s
backoff so they survive server restarts during a long event.

## Display page choices (2026-09-01 / 02)

- **Single self-contained HTML, no CDN** — must work offline at a venue.
- **Hard two-line clamp**: block height fixed at `2 × size × line-height`,
  bottom-anchored, overflow hidden. Newest words always visible. In "Both"
  mode each language gets one line.
- **Auto-fit**: text shrinks (binary search) from `size` down to `minsize`
  to fit the clamp; at the floor it wraps/scrolls instead. Block height never
  changes, so nothing jumps.
- **`-webkit-text-stroke` + `paint-order: stroke fill`** for outlines — without
  paint-order the stroke eats thin Gujarati glyphs.
- **Left alignment default** (2026-09-02): centred text shifts every time a
  word is appended and is hard to read while streaming.
- **Caption bar**: optional vertical bar left of the text, height = height of
  text currently on screen, fades with the text. Signals "these are live
  captions" on the keyed feed.
- **Settings precedence**: superseded by WS2 (see below); now `DEFAULTS < URL params < server`.
- **Chrome auto-hides** (gear, fullscreen, status dot, cursor) after 3 s so
  captures are clean; the status dot never shows in an idle capture.

## Mic page device selector (2026-09-02)

`enumerateDevices()` is called at load, after first `getUserMedia` (labels
only appear post-permission), and on `devicechange`. Choice persisted in
localStorage. Changing the device while streaming restarts the capture
(hot-swap). `stop()` now releases tracks so the browser mic indicator clears.

## WS1 latency work (2026-10-04)

- **Bounded re-decode window with seam dedupe.** Decode cost is about
  30 + 47 ms per second of window, and lag built up from roughly 7 s of
  continuous speech (12 s windows cost 600+ ms per 480 ms tick). The window
  is trimmed beyond `max_window_s` (5 s), whisper_streaming style: aligned,
  committed words before the cut become a prefix when at least one aligned
  word remains. On the first post-trim decode, a matching 1-5 word hypothesis
  head is dropped only if that produces a strictly longer common prefix with
  the retained pre-trim hypothesis; that choice is reused until the next trim.
  Without alignment evidence the trim is deferred, preserving ambiguous
  repeats while the 12 s utterance cap remains the safety bound. A 4 s cap
  would meet a 250 ms decode target; left at 5.
- **Adaptive interval.** Re-decode every `max(interval_ms, 1.2 x recent
  decode)`, clamped to `max_interval_ms` (2 s of audio), so a slow machine
  falls behind less instead of queueing decodes. "Recent" is the low median
  of the current utterance's last 5 partial decodes: unlike an EMA, one
  outlier (e.g. a 20 s stall) stops mattering after a single normal decode.
  The history resets per utterance so a slow final cannot throttle the next
  utterance, and the 2 s cap keeps partials flowing even when every decode is
  slow (an uncapped interval let one slow decode suppress all partials until
  the final). `last_decode_ms` / `avg_decode_ms` stay raw for stats.
- **Translation off the ASR path.** Partials go out at once with the last
  known translation; a latest-only slot translates the newest text, at most
  one start per 1 s (`PARTIAL_TRANSLATE_GAP_S`), and the latest partial is
  re-sent. Finals are translated inline and sent once. Commit-change gating
  alone still translated ~55% of partials; the gap halves that.
- **ORT intra-op = performance cores, spinning off.** Measured: the default
  (all cores incl. E-cores, spinning on) contended with CT2 translation.
- **Display: rAF coalescing + bounded fit passes** (1-6 layout passes per
  block instead of 1-9; one render per frame at most).
- **Word-level confidence** is exposed by `Transcript.words`; since WS3 it
  feeds the confidence trim (see below).

## Settings on the server + control socket (WS2, 2026-10-05)

- Display/ASR settings live in `gujusub/settings.py` (validated dataclass,
  JSON file at `~/.cache/gujusub/settings.json`, env `GUJUSUB_SETTINGS`). The
  server is the source of truth; the page `DEFAULTS` constants must match
  `settings.py`. This replaces localStorage + "Copy URL" on `/display`.
- Why: an OBS browser source cannot be clicked, the operator wants one tab, and
  settings should survive restarts. The mic page edits settings over `/ws/control`;
  the server persists and pushes display-only `settings` messages to `/ws/view`.
- Precedence on the display: `DEFAULTS < URL params (legacy fallback) < server`.
- `translate` (bool) decides which models run (D16): off means no translator
  calls at all, not just a hidden line. `--no-translate` still forces it off.
- Content mode renamed `primary | translation | both` (old `gu`/`en` migrate to
  `primary`/`translation`); default is `translation`.
- `/ws/control` snapshot carries `defaults` so Reset never drifts from the server.

## English engine and modes (WS3, 2026-10-05)

- **Parakeet-TDT 0.6B v2, int8, via onnx-asr.** Chosen for English WER, a
  transducer that gives real token logprobs (so word confidence), and a pure
  ONNX Runtime stack (no torch/NeMo). Measured on an M1 Pro, median per window
  1/2/4/5/8/12 s: 106/180/324/401/639/1238 ms. The 5 s window missed the
  250 ms target (greedy TDT decode is a Python loop in onnx-asr), so English
  re-decodes use a 4 s window (~325 ms); Gujarati keeps 5 s.
- **One language per utterance.** The engine is pinned when VAD opens the
  utterance; settings changes apply from the next one. No mid-utterance
  switching, no mixed-language utterances.
- **No translation for English.** `en` events skip the translator; the English
  text is the caption.
- **BAPS house-style glossary.** English output and translations are rewritten to
  BAPS spellings without diacritics. Entries marked `safe: false` (ordinary
  English words like "beta") are only rewritten when the spelling differs
  from canonical by more than case, so normal prose is untouched. Operator
  override with hot reload via `GUJUSUB_GLOSSARY`.
- **`--engines gu,en`** replaces `--lang`. Both engines resident is ~3.6 GB RSS;
  `--engines gu` is the low-RAM option.
- **Confidence trim before LocalAgreement.** Applied to every partial and final
  so a low-confidence flicker word never commits; a gated decode counts as an
  empty hypothesis. Already-committed text is never retracted. Defaults
  `conf_word_min=0.5`, `conf_utt_min=0.7` are provisional (one Gujarati clip
  plus synthetic English; full table in
  `.orchestrate/english-auto-lang-modes/02-units/calibration-3.4.md`):

  | case | engine | at (0.5, 0.7) |
  |---|---|---|
  | test-guju.m4a | gu | identical final and translation |
  | `say` English | en | identical |
  | English audio | gu | dropped (mean conf ~0.58) |
  | Gujarati audio | en | dropped |
  | sample + noise, 0 dB | gu | drops only હતો (0.49) |

  gu word conf: clean 0.64-1.00, English-as-gu 0.27-0.87. 0.6 would drop
  અત્યારે (0.64), so 0.5 is the ceiling for that clip. The en gate is weak (see
  gotchas); per-language thresholds are a follow-up once real clips exist.
- **Single-word minimum is 1.** A confident one-word utterance ("Amen") is kept.
  The earlier minimum of 2 dropped it and held back first partials.

## Auto mode (WS4, 2026-10-05)

- **SpeechBrain ECAPA, restricted to gu/en.** `speechbrain/lang-id-voxlingua107-ecapa`
  (107 languages, Apache-2.0, ~86 MB). Only the gu and en logits are used and
  renormalised. The planned "Laya" model is text-only and cannot classify audio.
  Calls cost 17-28 ms (1-3 s of audio), about +250 MB RSS; it loads only with the
  `en` engine.
- **Decision policy.** Decide when two consecutive windows reach p >= 0.80, or one
  window reaches p >= 0.95 (single-window shortcut only from 1.5 s of speech).
  First check at 1.0 s, then every +0.5 s up to 3 s. Config in `LidConfig`.
- **Speech-only feed.** Only VAD-positive frames from the onset reach the decider
  (no preroll, no pauses), and `classify` returns 0.5/0.5 for windows under
  -45 dBFS. Near-silence scores as confident English (see gotchas).
- **Strong-window rule at the endpoint.** `final_check` (utterance ended while still
  unsure) classifies all buffered speech once and honours `strong_from_s`: a single
  strong window decides only from 1.5 s, so a shorter utterance is dropped unless
  a confident streak continues (review fix F-01).
- **Fallback: Gujarati after 3 s undecided.** User-approved deviation from the
  original "show nothing until confident" (D7): the utterance is pinned to gu and a
  warning is logged. `lid_fallback="none"` restores strict behaviour.
- **No translation in Auto** (D6), including Gujarati utterances. Eligibility is
  pinned per utterance (`translate_allowed`, internal), so switching mode mid-utterance
  neither starts nor stops its translation (review fix F-02).
- **One language per utterance** (D5): once decided, the engine stays pinned until
  the endpoint; no code-switching.
- Measured (M1 Pro): Gujarati decided at 1.5 s of speech, first caption +2.1 s after
  onset; English +1.9 s.

## Fast Gujarati engine (`--gu-model fast`, 2026-10-14)

- **Why a second Gujarati engine.** The 600M multilingual IndicConformer is one
  shared encoder for 22 languages (2.43 GB fp32, ~2.9 GB RSS); there are no
  per-language weights worth dropping (<80 MB). The real savings come from a
  different model: AI4Bharat's Gujarati-only IndicConformer (~120M, CTC+RNNT
  hybrid, we use the CTC head) via the MIT ONNX export
  `OpenVoiceOS/ai4bharat-indicconformer-gu-onnx`.
- **int8 built locally, MatMul only.** The export's `model.int8.onnx` uses signed
  `ConvInteger`, which onnxruntime's CPU provider rejects, so `engine_gu_fast`
  quantises the fp32 graph's MatMuls with `quantize_dynamic` on first load
  (2 s) into `model.gujusub-int8.onnx`. Written via temp file + rename so the
  hardlinked hub copies are never written through (see gotchas). 4-bit
  (MatMulNBits) was tried on the 600M model and was 50% slower; CoreML EP too.
- **Numbers (M1 Pro, CPU, `samples/test-guju.m4a`).** Per decode, 5 s / 8 s
  window: full 207 / 267 ms, fast 113 / 142 ms. Streaming replay p50 decode
  211 vs 106 ms, max lag 0.74 vs 0.20 s, RTF 0.44 vs 0.19. RSS ~2.9 GB vs
  ~0.55 GB; load 6-11 s vs 0.4 s (after the one-time quantisation). Download
  2.4 GB vs ~460 MB.
- **Same confidence semantics.** Decoding goes through `asr_engine.ctc_words`,
  so word confidence (weakest token's best frame probability) and the
  0.5 / 0.7 gates mean the same as for the full engine. The window stays 5 s.
- **Default stays `full`.** Accuracy was compared on one clip only: the two
  engines differ on one word (full `પીઉ`, fast `પીવ` for "પીઉં"; both get
  `અત્યારે` right, which the fp32 full model got wrong). Switching the default
  needs real recordings through `tools/replay.py --gu-model fast` and
  `tools/calibrate_confidence.py`.

## Indic-Transcribe Core engine (`--gu-model core`, 2026-12-09)

- **Why.** Issue #2 pointed out that AI4Bharat now recommends the
  Indic-Transcribe family (published as `bodhan-ai/indic-transcribe-*`) over
  the 600M IndicConformer. Three variants: Core (native script), Flex (adds
  ITN / romanised output) and Realtime (cache-aware FastConformer with RNNT +
  CTC heads). Realtime is the one that fits this app, but its hub repo is not
  public (access per account), so only Core is wired in.
- **Opt-in, default stays `full`.** Core is a Canary-style encoder-decoder
  (32-layer FastConformer + 24-layer Transformer decoder, 1.2B, 4.6 GB fp32).
  Its card says streaming is unsupported and lists Linux + NVIDIA GPUs only.
  No CTC head means no per-word times or confidences: `transcribe_detailed`
  returns no words, so the confidence gates are inactive and `_maybe_trim`
  never trims (window grows to the 12 s cap).
- **Loading.** The repo ships its own PyTorch code (`indic_transcribe.py`, no
  NeMo). `engine_gu_core.import_remote_module` registers the snapshot as a
  private package (`gujusub_indic_transcribe_core`) so the file's relative
  imports work without putting the directory on `sys.path`. The NeMo copy of
  the weights (`nemo/*`) is not downloaded.
- **Not measured.** Written without access to the gated repo: the wrapper API
  was read from a public mirror of the repo's files, and the engine was tested
  against fakes only. Decode time on CPU / MPS, RAM, and accuracy against
  `full` are all unknown. Before changing the default: run
  `tools/prefetch_models.py --gu-model core --verify` and
  `tools/replay.py FILE --gu-model core` and record the numbers here.
- **Known risk: unrecoverable lag.** The re-decode interval is capped at
  `max_interval_ms` (2 s of audio) and nothing drops queued audio, so if a
  12 s window takes longer than ~2 s to decode, lag grows for as long as
  speech continues. If the first measurements show that, decode finals only
  for this engine (or give it its own interval) before anyone uses it live.
  Also unpinned: the repo's Python is imported from whatever revision the
  hub serves; pin `revision=` once a version is verified. `--device` has no
  `cuda` choice, so the one platform the card supports is not reachable yet.
- **Licence.** Bodhan AI Open Model License 1.0 plus the Canary base model's
  terms; not read here (the licence file is inside the gated repo).

## Cloud speech backends (`asr_backend`, 2026-10-16)

Why: sabha-stt.vercel.app is "real fast" only because it streams the mic to
Soniox's cloud model and renders tokens as they arrive; no local trick closes
that gap. So the server can now run with no local ASR at all: `asr_backend`
("local" or a provider id) is a persisted setting, chosen on the mic page or
with `--backend`, and a cloud backend skips loading IndicConformer, Parakeet
and the LID model entirely.

Shape: `gujusub/cloud/base.py` defines one `CloudSession` protocol (start /
send_audio / events / close) plus `SegmentTracker`, which turns a provider's
"finals so far + current pending" into the same partial/final `TranscriptEvent`
stream the local transcriber emits. Everything downstream (fillers, glossary,
translation, broadcast, display) is untouched; a provider that translates
itself (Soniox) attaches `TranscriptEvent.translation` and the local
translator is bypassed for those events.

Keys: stored only server-side (`~/.cache/gujusub/keys.json`, mode 0600) or
read from `<PROVIDER>_API_KEY`; the control socket only ever sees
`••••wxyz`, the source, and the Azure region. The key input is a password
field that is never pre-filled.

Providers shipped: Soniox, ElevenLabs, Deepgram, OpenAI, Sarvam, Azure.
AssemblyAI was researched and dropped: its streaming models have no
Gujarati. Google Cloud STT needs OAuth/service-account auth rather than a
pasteable key, so it was left out.

Caveat: all six clients were written from vendor docs and tested against fake
sockets only (no keys here), so the first live session will need a debugging
pass. Default stays `local`.
