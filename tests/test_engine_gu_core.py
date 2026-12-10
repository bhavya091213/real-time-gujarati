"""Tests for gujusub.engine_gu_core with a fake recognizer (no model loaded)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from gujusub import engine_gu_core, hf_access
from gujusub.engine import ASREngine, Transcript
from gujusub.engine_gu_core import (
    REMOTE_PACKAGE,
    CoreGujaratiEngine,
    import_remote_module,
    load_recognizer,
    prepare_model_dir,
)

SR = 16000

# A stand-in for the repo's code: indic_transcribe.py importing a sibling relatively.
REMOTE_SIBLING = 'LANGS = ("gu", "en")\n'
REMOTE_WRAPPER = """
from .lid import LANGS


class IndicTranscribe:
    def __init__(self, path, device):
        self.path, self.device, self.langs = path, device, LANGS

    @classmethod
    def from_pretrained(cls, path, device=None):
        return cls(path, device)
"""


class FakeRecognizer:
    def __init__(self, text: str | None = " મારું નામ ") -> None:
        self.text = text
        self.calls: list[tuple[np.ndarray, str | None]] = []

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> str | None:
        self.calls.append((audio, lang))
        return self.text


def _engine(recognizer: FakeRecognizer, device: str = "cpu") -> CoreGujaratiEngine:
    return CoreGujaratiEngine(device=device, model_dir=Path("unused"),
                              load=lambda _dir, _device: recognizer)


def _snapshot(tmp_path: Path) -> Path:
    (tmp_path / "lid.py").write_text(REMOTE_SIBLING, encoding="utf-8")
    (tmp_path / "indic_transcribe.py").write_text(REMOTE_WRAPPER, encoding="utf-8")
    return tmp_path


@pytest.fixture
def clean_remote_package():
    yield
    for name in [n for n in sys.modules if n.split(".")[0] == REMOTE_PACKAGE]:
        del sys.modules[name]


def test_engine_satisfies_the_protocol() -> None:
    assert isinstance(_engine(FakeRecognizer()), ASREngine)


def test_transcribe_passes_gujarati_and_strips_text() -> None:
    recognizer = FakeRecognizer()
    engine = _engine(recognizer)
    audio = np.zeros(SR, dtype=np.float64)

    assert engine.transcribe(audio) == "મારું નામ"

    (sent, lang), = recognizer.calls
    assert lang == "gu"
    assert sent.dtype == np.float32 and sent.shape == (SR,)


def test_transcribe_detailed_has_no_words() -> None:
    result = _engine(FakeRecognizer()).transcribe_detailed(np.zeros(SR, np.float32))

    assert result == Transcript("મારું નામ", ())


def test_short_audio_is_not_decoded() -> None:
    recognizer = FakeRecognizer()

    result = _engine(recognizer).transcribe_detailed(np.zeros(SR // 10 - 1, np.float32))

    assert result == Transcript.empty()
    assert recognizer.calls == []


def test_non_1d_audio_is_rejected() -> None:
    with pytest.raises(ValueError, match="1-D"):
        _engine(FakeRecognizer()).transcribe_detailed(np.zeros((2, SR), np.float32))


def test_none_text_becomes_empty() -> None:
    engine = _engine(FakeRecognizer(text=None))

    assert engine.transcribe(np.zeros(SR, np.float32)) == ""


def test_warmup_decodes_noise_of_the_requested_length() -> None:
    recognizer = FakeRecognizer()

    _engine(recognizer).warmup(seconds=1.0)

    assert [len(audio) for audio, _ in recognizer.calls] == [SR]


def test_default_warmup_runs_every_pass() -> None:
    recognizer = FakeRecognizer()

    _engine(recognizer).warmup()

    assert len(recognizer.calls) == len(engine_gu_core.WARMUP_PASSES)


def test_load_failure_on_another_device_falls_back_to_cpu() -> None:
    recognizer = FakeRecognizer()
    tried: list[str] = []

    def load(_dir: Path, device: str) -> FakeRecognizer:
        tried.append(device)
        if device != "cpu":
            raise RuntimeError("mps unsupported")
        return recognizer

    engine = CoreGujaratiEngine(device="mps", model_dir=Path("unused"), load=load)

    assert tried == ["mps", "cpu"]
    assert engine.device == "cpu"


def test_load_failure_on_cpu_propagates() -> None:
    def load(_dir: Path, _device: str) -> FakeRecognizer:
        raise RuntimeError("broken checkpoint")

    with pytest.raises(RuntimeError, match="broken checkpoint"):
        CoreGujaratiEngine(device="cpu", model_dir=Path("unused"), load=load)


def test_import_remote_module_resolves_relative_imports(tmp_path, clean_remote_package) -> None:
    module = import_remote_module(_snapshot(tmp_path))

    assert module.__name__ == f"{REMOTE_PACKAGE}.indic_transcribe"
    assert module.LANGS == ("gu", "en")
    assert "lid" not in sys.modules  # nothing leaked to top level
    assert str(tmp_path) not in sys.path


def test_import_remote_module_reloads_from_a_new_directory(tmp_path, clean_remote_package) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    for directory in (first, second):
        directory.mkdir()
        _snapshot(directory)
    (second / "lid.py").write_text('LANGS = ("gu",)\n', encoding="utf-8")

    assert import_remote_module(first).LANGS == ("gu", "en")
    assert import_remote_module(second).LANGS == ("gu",)


def test_import_remote_module_needs_the_wrapper_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="indic_transcribe.py"):
        import_remote_module(tmp_path)


def test_load_recognizer_builds_the_repo_wrapper(tmp_path, clean_remote_package) -> None:
    recognizer = load_recognizer(_snapshot(tmp_path), "cpu")

    assert recognizer.path == str(tmp_path)
    assert recognizer.device == "cpu"


def test_prepare_model_dir_skips_the_nemo_checkpoint(monkeypatch, tmp_path) -> None:
    seen: dict = {}

    def fake_download(repo_id, ignore_patterns=None):
        seen.update(repo_id=repo_id, ignore_patterns=ignore_patterns)
        return str(tmp_path)

    monkeypatch.setattr(engine_gu_core, "snapshot_download", fake_download)

    assert prepare_model_dir() == tmp_path
    assert seen["repo_id"] == "bodhan-ai/indic-transcribe-core"
    assert "nemo/*" in seen["ignore_patterns"]


def test_prepare_model_dir_explains_the_gate(monkeypatch) -> None:
    class Gated(hf_access.GatedRepoError):
        def __init__(self) -> None:
            Exception.__init__(self, "gated")

    def refuse(*_args, **_kwargs):
        raise Gated()

    monkeypatch.setattr(engine_gu_core, "snapshot_download", refuse)
    monkeypatch.setattr(hf_access, "get_token", lambda: None)

    with pytest.raises(hf_access.ModelAccessError, match="bodhan-ai/indic-transcribe-core"):
        prepare_model_dir()
