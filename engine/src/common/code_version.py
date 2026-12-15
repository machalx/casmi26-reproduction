
import os
import subprocess
from pathlib import Path

UNKNOWN = "unknown"
# Prevent an inherited Git environment from changing the reported revision.
REPOSITORY_VARIABLES = frozenset(
    {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX"}
)


def code_version(checkout: Path, *, full: bool = False) -> str:
    """The short hash of `checkout`'s commit, with `-dirty` when tracked files differ from it; `unknown` outside a git
    checkout (a Kaggle notebook).

    Example: `c2bc5d3`, or `c2bc5d3-dirty` with an uncommitted change.
    """
    try:
        flags = () if full else ("--short",)
        commit = _git(checkout, "rev-parse", *flags, "HEAD")
        dirty = _git(checkout, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN
    return f"{commit}-dirty" if dirty else commit


def _git(checkout: Path, *arguments: str) -> str:
    """Git's answer about `checkout` itself: the repository variables a hook exports are left out."""
    environment = {name: value for name, value in os.environ.items() if name not in REPOSITORY_VARIABLES}
    completed = subprocess.run(
        ["git", "-C", str(checkout), *arguments], capture_output=True, text=True, check=True, env=environment
    )
    return completed.stdout.strip()
