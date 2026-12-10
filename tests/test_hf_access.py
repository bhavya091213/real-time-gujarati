"""Tests for gujusub.hf_access — gated-repo download failures become fix instructions."""

from pathlib import Path

import pytest

from gujusub import hf_access, model_dir

REPO = "ai4bharat/indic-conformer-600m-multilingual"


class _Gated(hf_access.GatedRepoError):
    """GatedRepoError without the HTTP response its constructor wants."""

    def __init__(self) -> None:
        Exception.__init__(self, "Cannot access gated repo")


def _raise_gated(*_args, **_kwargs):
    raise _Gated()


def test_fix_message_names_the_model_page_and_login_command() -> None:
    text = hf_access.fix_message(REPO, logged_in=False, python="/opt/venv/bin/python")

    assert f"https://huggingface.co/{REPO}" in text
    assert hf_access.TOKENS_URL in text
    assert hf_access.TOKEN_ENV in text
    assert "not logged in" in text
    assert hf_access.login_command("/opt/venv/bin/python") in text


def test_fix_message_when_logged_in_points_at_access_not_login() -> None:
    text = hf_access.fix_message(REPO, logged_in=True)

    assert "not been granted access" in text
    assert "not logged in" not in text


def test_login_command_prefers_hf_cli_next_to_the_interpreter(tmp_path: Path) -> None:
    python = tmp_path / "python"
    cli = tmp_path / "hf"
    cli.write_text("")

    assert hf_access.login_command(str(python)) == f'"{cli}" auth login'


def test_login_command_falls_back_to_python_when_no_cli(tmp_path: Path) -> None:
    python = str(tmp_path / "python")

    command = hf_access.login_command(python)

    assert command.startswith(f'"{python}" -c ')
    assert "login()" in command


def test_explain_gated_returns_the_download_result() -> None:
    assert hf_access.explain_gated(REPO, lambda: "snapshot") == "snapshot"


@pytest.mark.parametrize(("token", "expected"), [(None, "not logged in"), ("hf_x", "granted")])
def test_explain_gated_raises_model_access_error(monkeypatch, token, expected) -> None:
    monkeypatch.setattr(hf_access, "get_token", lambda: token)

    with pytest.raises(hf_access.ModelAccessError) as caught:
        hf_access.explain_gated(REPO, _raise_gated)

    assert expected in str(caught.value)
    assert isinstance(caught.value.__cause__, hf_access.GatedRepoError)


def test_explain_gated_leaves_other_errors_alone() -> None:
    def offline():
        raise OSError("network down")

    with pytest.raises(OSError, match="network down"):
        hf_access.explain_gated(REPO, offline)


def test_local_model_dir_explains_a_gated_repo(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(model_dir, "snapshot_download", _raise_gated)
    monkeypatch.setattr(hf_access, "get_token", lambda: None)

    with pytest.raises(hf_access.ModelAccessError, match="Hugging Face login needed"):
        model_dir.local_model_dir(REPO, root=tmp_path)
