"""Where a command finds things: the one home of environment configuration."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.common.paths import ROOT_DIR

ENV_PREFIX = "CASMI_"
# Environment variables take precedence over a local settings file.
ENV_FILE = ROOT_DIR / ".env"


class AppSettings(BaseSettings):
    """A CLI's `main()` builds this once and passes it on. Library code never reads it on its own.

    Every field can be set as `CASMI_<FIELD>` (e.g. `CASMI_DATA_DIR`), in the environment or in `.env` at the
    repository root.
    """

    model_config = SettingsConfigDict(env_prefix=ENV_PREFIX, env_file=ENV_FILE, extra="ignore", frozen=True)

    # The competition's files, downloaded and unpacked, and what is built from them. Git-ignored: the data's licence
    # forbids redistributing it.
    data_dir: Path = ROOT_DIR / "data"
    @property
    def metrics_path(self) -> Path:
        return self.data_dir / "validation" / "metrics.jsonl"

    log_level: str = "INFO"
    # The worker processes that compute the Morgan bits of a large batch of structures (a PubChem window) in
    # `retrieve predict|validate` and `pool-funnel pubchem-edits-time`. 1 computes them in the calling process; the
    # Kaggle notebook sets 3 (its 4 cores, one left to the run). The bits are the same either way.
    morgan_workers: int = Field(default=1, ge=1)
    # `retrieve predict|validate` cuts the fragment sets of the fragment judge and of the choosers' records from one
    # spanning tree (`two_bond_fragment_set`) instead of every pair of bonds: the same features and records for about

    # proves it on a structure file or on a run's pools.
    tree_fragments: bool = False
