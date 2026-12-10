"""Download all models (Gujarati ASR, English ASR, language ID, translator) and prepare the
ASR model directories, so the first server start is fast and works offline.

Run:  python tools/prefetch_models.py            # download + materialise
      python tools/prefetch_models.py --verify   # also load every model and run a
                                                 # tiny inference (catches onnxruntime
                                                 # external-data and version problems)
      python tools/prefetch_models.py --gu-model fast    # the Gujarati-only int8
                                                         # model (server --gu-model fast)
                                                         # instead of the 600M one;
                                                         # "both" fetches full + fast
      python tools/prefetch_models.py --gu-model core    # Indic-Transcribe Core
                                                         # (4.6 GB, gated; opt-in)
"""

import argparse
import logging
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gujusub import engine_gu_core, engine_gu_fast, engine_parakeet, lid  # noqa: E402
from gujusub.asr_engine import MODEL_ID, prepare_model_dir  # noqa: E402
from gujusub.engines import DEFAULT_GU_MODEL, GU_MODELS  # noqa: E402
from gujusub.hf_access import EXIT_CODE as HF_ACCESS_EXIT_CODE  # noqa: E402
from gujusub.hf_access import ModelAccessError  # noqa: E402
from gujusub.translator import CT2_REPO  # noqa: E402

GU_MODEL_CHOICES = (*GU_MODELS, "both")
BOTH = ("full", "fast")

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "test-guju.m4a"
SAMPLE_SECONDS = 3
LID_SECONDS = 2


def _wants(gu_model: str, which: str) -> bool:
    """``both`` means the two CTC engines (full + fast); ``core`` is only fetched by name."""
    return gu_model == which or (gu_model == "both" and which in BOTH)


def download(gu_model: str = DEFAULT_GU_MODEL) -> None:
    if _wants(gu_model, "full"):
        print(f"  {MODEL_ID}")
        print(f"    -> {prepare_model_dir()}")
    if _wants(gu_model, "fast"):
        print(f"  {engine_gu_fast.REPO_ID} (fp32 graph; int8 is built on first load)")
        print(f"    -> {engine_gu_fast.prepare_model_dir()}")
    if _wants(gu_model, "core"):
        print(f"  {engine_gu_core.REPO_ID} (4.6 GB)")
        print(f"    -> {engine_gu_core.prepare_model_dir()}")
    print(f"  {engine_parakeet.REPO_ID} ({engine_parakeet.QUANTIZATION})")
    print(f"    -> {engine_parakeet.prepare_model_dir()}")
    print(f"  {lid.REPO_ID}")
    print(f"    -> {snapshot_download(lid.REPO_ID)}")
    print(f"  {CT2_REPO}")
    print(f"    -> {snapshot_download(CT2_REPO)}")


def verify(gu_model: str = DEFAULT_GU_MODEL) -> None:
    import huggingface_hub
    import onnxruntime
    import transformers

    from gujusub.asr_engine import ASREngine
    from gujusub.translator import Translator

    print(
        f"  onnxruntime {onnxruntime.__version__}, "
        f"huggingface_hub {huggingface_hub.__version__}, "
        f"transformers {transformers.__version__}"
    )
    if _wants(gu_model, "full"):
        engine = ASREngine(device="cpu")
        engine.warmup(seconds=1.0)
        print("  ASR: loaded and ran on 1 s of silence")
    if _wants(gu_model, "fast"):
        verify_fast_gujarati()
    if _wants(gu_model, "core"):
        verify_core_gujarati()

    verify_english()
    verify_lid()

    translator = Translator()
    sample = "કેમ છો"
    print(f"  translator: {sample!r} -> {translator.translate(sample)!r}")


def verify_fast_gujarati() -> None:
    from transcribe_file import SAMPLE_RATE, load_mono_16k  # sibling tool

    engine = engine_gu_fast.FastGujaratiEngine()
    engine.warmup(seconds=1.0)
    print("  fast Gujarati ASR: loaded and ran on 1 s of silence")
    clip = load_mono_16k(SAMPLE).numpy()[: SAMPLE_RATE * SAMPLE_SECONDS]
    text = engine.transcribe(clip)
    print(f"  fast Gujarati ASR on {SAMPLE.name} [0-{SAMPLE_SECONDS}s]: {text!r}")


def verify_core_gujarati() -> None:
    import time

    from transcribe_file import SAMPLE_RATE, load_mono_16k  # sibling tool

    engine = engine_gu_core.CoreGujaratiEngine()
    engine.warmup(seconds=1.0)
    print("  core Gujarati ASR: loaded and ran on 1 s of silence")
    clip = load_mono_16k(SAMPLE).numpy()[: SAMPLE_RATE * SAMPLE_SECONDS]
    started = time.perf_counter()
    text = engine.transcribe(clip)
    took_ms = (time.perf_counter() - started) * 1000
    where = f"{SAMPLE.name} [0-{SAMPLE_SECONDS}s]"
    print(f"  core Gujarati ASR on {where} in {took_ms:.0f} ms: {text!r}")


def verify_english() -> None:
    import onnx_asr
    from transcribe_file import SAMPLE_RATE, load_mono_16k  # sibling tool

    print(f"  onnx-asr {onnx_asr.__version__}")
    engine = engine_parakeet.ParakeetEngine()
    engine.warmup(seconds=1.0)
    print("  English ASR: loaded and ran on 1 s of silence")
    clip = load_mono_16k(SAMPLE).numpy()[: SAMPLE_RATE * SAMPLE_SECONDS]
    # Gujarati audio through an English model: junk text is expected, we only
    # check that decoding runs end to end.
    print(f"  English ASR on {SAMPLE.name} [0-{SAMPLE_SECONDS}s]: {engine.transcribe(clip)!r}")


def verify_lid() -> None:
    import speechbrain
    from transcribe_file import SAMPLE_RATE, load_mono_16k  # sibling tool

    print(f"  speechbrain {speechbrain.__version__}")
    model = lid.LanguageID()
    model.warmup()
    print(f"  LID: loaded, label indices {model.indices}")
    clip = load_mono_16k(SAMPLE).numpy()[: SAMPLE_RATE * LID_SECONDS]
    probs = model.classify(clip)
    shown = ", ".join(f"{code}={p:.3f}" for code, p in probs.items())
    verdict = "ok" if probs["gu"] > probs["en"] else "UNEXPECTED (want gu > en)"
    print(f"  LID on {SAMPLE.name} [0-{LID_SECONDS}s]: {shown} -> {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="load models and run a tiny inference"
    )
    parser.add_argument(
        "--gu-model", default=DEFAULT_GU_MODEL, choices=GU_MODEL_CHOICES,
        help="which Gujarati ASR model to fetch/verify (default: full; both = full + fast)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.verify:
            verify(args.gu_model)
        else:
            download(args.gu_model)
    except ModelAccessError as e:
        print(f"\nerror: {e}\n", file=sys.stderr)
        sys.exit(HF_ACCESS_EXIT_CODE)


if __name__ == "__main__":
    main()
