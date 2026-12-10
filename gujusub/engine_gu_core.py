"""Gujarati ASR with Indic-Transcribe Core (opt-in: ``--gu-model core``).

Model: ``bodhan-ai/indic-transcribe-core``, the model AI4Bharat now points to
instead of the 600M IndicConformer. A fine-tune of ``nvidia/canary-1b-v2``:
FastConformer encoder + Transformer decoder, 1.2B parameters, 4.6 GB fp32,
25 languages, native script. Gated on Hugging Face (accept the terms, log in)
and under the Bodhan AI Open Model License.

What differs from the other Gujarati engines, and why this one is not the
default:

- It is an attention encoder-decoder, not CTC. There are no per-frame
  log-probs, so ``transcribe_detailed`` returns no words: the confidence
  gates do nothing for this engine and the streaming window is never trimmed
  (it grows to the 12 s utterance cap; see ``streaming._maybe_trim``).
- The model card lists streaming as unsupported and Linux + NVIDIA GPUs as the
  supported platform. On CPU every partial re-decodes the whole window through
  a 24-layer decoder. Speed here is NOT measured yet (see wiki/decisions.md).

The model code ships in the repo (``indic_transcribe.py`` and friends, plain
PyTorch + transformers, no NeMo). It is imported from the downloaded snapshot
under a private package name, the same trust model as ``asr_engine``'s
``model_onnx.py``.
"""

import importlib
import logging
import sys
import threading
import types
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from huggingface_hub import snapshot_download

from gujusub.engine import Transcript
from gujusub.hf_access import explain_gated

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
REPO_ID = "bodhan-ai/indic-transcribe-core"
# The repo also ships a NeMo checkpoint of the same weights (multi-GB) and images.
IGNORE_PATTERNS = ("nemo/*", "*.png")
REMOTE_PACKAGE = "gujusub_indic_transcribe_core"
REMOTE_MODULE = "indic_transcribe"
REMOTE_CLASS = "IndicTranscribe"
FALLBACK_DEVICE = "cpu"
MIN_SAMPLES = SAMPLE_RATE // 10  # <100 ms: not enough signal
WARMUP_SEED = 0
WARMUP_AMPLITUDE = 0.01
# Seconds of noise per throwaway decode; the first decodes after load are slow.
WARMUP_PASSES = (1.0, 4.0)


class Recognizer(Protocol):
    """The part of the repo's ``IndicTranscribe`` wrapper this engine uses."""

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> str: ...


Loader = Callable[[Path, str], Recognizer]


def prepare_model_dir() -> Path:
    """Download the transformers checkpoint and model code; return the snapshot dir.

    No materialised copy is needed (nothing here goes through onnxruntime).
    """
    return Path(
        explain_gated(
            REPO_ID,
            lambda: snapshot_download(REPO_ID, ignore_patterns=list(IGNORE_PATTERNS)),
        )
    )


def import_remote_module(model_dir: Path) -> types.ModuleType:
    """Import the repo's ``indic_transcribe.py`` as a submodule of a private package.

    The file imports its siblings relatively (``from .lid import ...``), so the
    snapshot directory is registered as a package instead of being put on
    ``sys.path``, where its top-level names (``lid``, ``inference``) could
    shadow or be shadowed by unrelated modules.
    """
    source = model_dir / f"{REMOTE_MODULE}.py"
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing; is {model_dir} a {REPO_ID} snapshot?")
    package = types.ModuleType(REMOTE_PACKAGE)
    package.__path__ = [str(model_dir)]
    stale = [name for name in sys.modules if name.startswith(f"{REMOTE_PACKAGE}.")]
    for name in stale:  # a previous load from another directory
        del sys.modules[name]
    sys.modules[REMOTE_PACKAGE] = package
    return importlib.import_module(f"{REMOTE_PACKAGE}.{REMOTE_MODULE}")


def load_recognizer(model_dir: Path, device: str) -> Recognizer:
    """Build the repo's wrapper on ``device`` (fp32 off CUDA, see its ``from_pretrained``)."""
    wrapper = getattr(import_remote_module(model_dir), REMOTE_CLASS)
    return wrapper.from_pretrained(str(model_dir), device=device)


class CoreGujaratiEngine:
    """Loads Indic-Transcribe Core once and transcribes 16 kHz mono float32 audio.

    Inference is serialised with a lock (one model, one window at a time).
    """

    lang = "gu"

    def __init__(
        self,
        device: str = FALLBACK_DEVICE,
        model_dir: Path | None = None,
        load: Loader = load_recognizer,
    ) -> None:
        self._lock = threading.Lock()
        model_dir = prepare_model_dir() if model_dir is None else Path(model_dir)
        logger.info("loading %s on %s from %s ...", REPO_ID, device, model_dir)
        try:
            self._recognizer = load(model_dir, device)
        except Exception:
            if device == FALLBACK_DEVICE:
                raise
            logger.warning(
                "could not load %s on %s, falling back to %s",
                REPO_ID, device, FALLBACK_DEVICE, exc_info=True,
            )
            device = FALLBACK_DEVICE
            self._recognizer = load(model_dir, device)
        self.device = device

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a 1-D float32 numpy array sampled at 16 kHz."""
        return self.transcribe_detailed(audio).text

    def transcribe_detailed(self, audio: np.ndarray) -> Transcript:
        """Text only: an encoder-decoder gives no word times or confidences."""
        if audio.ndim != 1:
            raise ValueError(f"expected 1-D audio, got shape {audio.shape}")
        if len(audio) < MIN_SAMPLES:
            return Transcript.empty()
        wav = np.ascontiguousarray(audio, dtype=np.float32)
        with self._lock:
            text = self._recognizer.transcribe(wav, lang=self.lang)
        return Transcript((text or "").strip(), ())

    def warmup(self, seconds: float | None = None) -> None:
        """Throwaway decodes so the first real window isn't slow (see asr_engine)."""
        passes = (seconds,) if seconds is not None else WARMUP_PASSES
        rng = np.random.default_rng(WARMUP_SEED)
        for secs in passes:
            noise = rng.standard_normal(int(SAMPLE_RATE * secs)).astype(np.float32)
            self.transcribe_detailed(noise * WARMUP_AMPLITUDE)
