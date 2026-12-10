"""Turn Hugging Face "gated repo" download failures into instructions.

``ai4bharat/indic-conformer-600m-multilingual`` is gated: the hub serves it
only to a logged-in account that has accepted the model's terms. On a fresh
machine the download otherwise dies with a bare ``GatedRepoError`` (issue #2).
"""

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from huggingface_hub import get_token

try:
    from huggingface_hub.errors import GatedRepoError
except ImportError:  # huggingface_hub < 0.22
    from huggingface_hub.utils import GatedRepoError

T = TypeVar("T")

HUB_URL = "https://huggingface.co"
TOKENS_URL = f"{HUB_URL}/settings/tokens"
TOKEN_ENV = "HF_TOKEN"
HF_CLI_NAMES = ("hf", "hf.exe")
# Exit status of tools/prefetch_models.py for this failure; the installers
# test for it so they do not blame the network.
EXIT_CODE = 3


class ModelAccessError(RuntimeError):
    """A gated model could not be downloaded; ``str()`` is the full fix text."""


def login_command(python: str | None = None) -> str:
    """Shell command that logs this environment in to Hugging Face.

    Prefers the ``hf`` CLI installed next to the interpreter (the venv is
    usually not activated, so a bare ``hf`` would not be on PATH).
    """
    python = python or sys.executable
    bin_dir = Path(python).parent
    for name in HF_CLI_NAMES:
        cli = bin_dir / name
        if cli.is_file():
            return f'"{cli}" auth login'
    return f'"{python}" -c "from huggingface_hub import login; login()"'


def fix_message(repo_id: str, logged_in: bool, python: str | None = None) -> str:
    """Step-by-step fix for a gated-repo failure on ``repo_id``."""
    model_url = f"{HUB_URL}/{repo_id}"
    if logged_in:
        cause = "This machine is logged in, but that account has not been granted access yet."
    else:
        cause = "This machine is not logged in to Hugging Face."
    return "\n".join((
        f"Hugging Face login needed to download {repo_id}.",
        "",
        "The model is gated: Hugging Face only serves it to a logged-in account",
        f"that has accepted the model's terms. {cause}",
        "",
        "Fix (once per machine):",
        f"  1. Sign in (or create a free account) at {HUB_URL}",
        f"  2. Open {model_url}",
        "     and accept the access conditions shown on that page.",
        f"  3. Create a token with Read access at {TOKENS_URL}",
        "  4. Log in on this machine and paste the token when asked:",
        f"       {login_command(python)}",
        f"     (or set the {TOKEN_ENV} environment variable to the token)",
        "  5. Run the same command again.",
    ))


def explain_gated(repo_id: str, download: Callable[[], T]) -> T:
    """Run ``download()``; re-raise a gated-repo failure as ``ModelAccessError``."""
    try:
        return download()
    except GatedRepoError as e:
        raise ModelAccessError(fix_message(repo_id, logged_in=get_token() is not None)) from e
