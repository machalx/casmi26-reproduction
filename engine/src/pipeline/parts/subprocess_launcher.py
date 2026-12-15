
import os
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager

from src.pipeline.parts.base import BasePartLauncher
from src.pipeline.parts.datamodels import PartPlan

GPU_VARIABLE = "CUDA_VISIBLE_DEVICES"
MORGAN_WORKERS_VARIABLE = "CASMI_MORGAN_WORKERS"


@contextmanager
def _affinity(cores: Sequence[int]) -> Iterator[None]:
    """This thread runs on `cores` inside the block, so that a process it starts inherits them; none: unchanged.
    On Linux a thread's affinity is its own: the parent's other threads keep theirs."""
    if not cores or not hasattr(os, "sched_setaffinity"):
        yield
        return
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cores)
    try:
        yield
    finally:
        os.sched_setaffinity(0, before)


class SubprocessPartLauncher(BasePartLauncher):
    """Starts each part as `command` followed by `--part-name NAME`, in `environment` with the part's GPU and Morgan
    workers, and prints each line it writes through `echo`, its label in front."""

    def __init__(self, command: Sequence[str], environment: Mapping[str, str], echo: Callable[[str], None]):
        self.command = tuple(command)
        self.environment = dict(environment)
        self.echo = echo
        self._echo_lock = threading.Lock()

    def run(self, plans: Sequence[PartPlan]) -> list[int]:
        processes = []
        for plan in plans:
            environment = {
                **self.environment,
                MORGAN_WORKERS_VARIABLE: str(plan.morgan_workers),
                "PYTHONUNBUFFERED": "1",
            }
            if plan.device is not None:
                environment[GPU_VARIABLE] = plan.device
            with _affinity(plan.cores):
                processes.append(
                    subprocess.Popen(
                        [*self.command, "--part-name", plan.name],
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        errors="replace",
                    )
                )
            device = plan.device if plan.device is not None else "the parent's"
            cores = ",".join(map(str, plan.cores)) or "the parent's"
            self.echo(
                f"Part {plan.label} ({plan.name}): {len(plan.molecule_ids)} molecules; GPU {device}; cores {cores}; "
                f"Morgan workers {plan.morgan_workers}"
            )
        readers = [
            threading.Thread(target=self._forward, args=(process, plan.label), daemon=True)
            for process, plan in zip(processes, plans, strict=True)
        ]
        for reader in readers:
            reader.start()
        exit_codes = [process.wait() for process in processes]
        for reader in readers:
            reader.join()
        return exit_codes

    def _forward(self, process: subprocess.Popen, label: str) -> None:
        if process.stdout is None:
            return
        for line in process.stdout:
            with self._echo_lock:
                self.echo(f"[part {label}] {line.rstrip()}")
