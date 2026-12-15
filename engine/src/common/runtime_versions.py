
import platform

import torch

from src.common.datamodels import FrozenModel

# torch as `uv.lock` pins it: the build Kaggle's GPU notebook runs (its log, S2 to S6). The notebook installs our
# wheel, not the lockfile, so the code names the version; tests/test_runtime_versions.py checks that the two agree.
LOCKED_TORCH_VERSION = "2.11.0+cu130"


class RuntimeVersions(FrozenModel):
    """What a run is computed with: Python, torch with its CUDA build, and the GPU torch uses, if any."""

    python: str
    torch: str
    # The CUDA release torch was built for; None for a CPU build (`2.11.0+cpu`).
    cuda: str | None
    # The first GPU torch sees, by name and compute capability; None without one.
    gpu: str | None
    compute_capability: str | None

    @property
    def described(self) -> str:
        """One line for the log."""
        cuda = f"CUDA {self.cuda}" if self.cuda else "no CUDA"
        gpu = f"{self.gpu} (compute capability {self.compute_capability})" if self.gpu else "none"
        return f"Python {self.python}; torch {self.torch} ({cuda}); GPU {gpu}"

    def torch_warning(self, locked_torch: str = LOCKED_TORCH_VERSION) -> str | None:
        """A warning when torch is not `locked_torch`, else None. Not an error: a run on Kaggle's CPU notebook
        (`2.11.0+cpu`) is legitimate, and its scores are only less comparable."""
        if self.torch == locked_torch:
            return None
        return (
            f"Warning: torch {self.torch} is not the locked {locked_torch}, the build Kaggle's GPU notebook runs: the "
            "networks' near-ties may be broken otherwise than on Kaggle (spec 0031)."
        )


def runtime_versions() -> RuntimeVersions:
    """The versions of this process. Asks the GPU for its name only when torch sees one."""
    on_gpu = torch.cuda.is_available()
    return RuntimeVersions(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if on_gpu else None,
        compute_capability=".".join(str(part) for part in torch.cuda.get_device_capability(0)) if on_gpu else None,
    )
