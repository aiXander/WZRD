"""WZRD MCP Server — MCP tool layer for the wzrd projection mapping toolkit.

Importing the package loads the environment once, in this order, each source
filling only the keys still unset: the process environment, then the repo's
`.env`, then `~/.eve` (an Eden-era secrets file).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_DOTENV = Path(__file__).resolve().parent.parent / ".env"
# Path to the secrets file — change this if you switch to a different file.
DOTENV_PATH = Path.home() / ".eve"


def _load_repo_dotenv(path: Path) -> None:
    """The repo's `.env`: `KEY=value` lines, taken literally (no quote handling)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_repo_dotenv(REPO_DOTENV)
load_dotenv(DOTENV_PATH)  # no-op if the file doesn't exist; never overrides a key already set
