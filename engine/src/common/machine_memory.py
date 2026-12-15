
import threading
from pathlib import Path

MEMINFO = Path("/proc/meminfo")
# Seconds between two readings.
INTERVAL_SECONDS = 2.0


def used_memory_gb(meminfo: Path = MEMINFO) -> float | None:
    """The machine's memory in use now, in GB: its total less what is available (Linux's `MemAvailable`, which counts
    the page cache it can drop as available). None where there is no such file."""
    try:
        fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines() if ":" in line)
        total = int(fields["MemTotal"].split()[0])
        available = int(fields["MemAvailable"].split()[0])
    except (OSError, KeyError, ValueError, IndexError):
        return None
    return (total - available) / 1e6


class MachineMemoryWatch:
    """Reads the machine's memory in use every `interval_seconds` from `start` to `stop`, in a thread of its own,
    and keeps the most."""

    def __init__(self, meminfo: Path = MEMINFO, interval_seconds: float = INTERVAL_SECONDS):
        self.meminfo = meminfo
        self.interval_seconds = interval_seconds
        self._peak: float | None = None
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._read()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    @property
    def peak_gb(self) -> float | None:
        """The most memory in use seen so far, in GB: right after `start`, what was in use then."""
        return self._peak

    def stop(self) -> float | None:
        """The most memory in use seen, in GB; None where it cannot be read."""
        self._stopped.set()
        if self._thread is not None:
            self._thread.join()
        self._read()
        return self._peak

    def _watch(self) -> None:
        while not self._stopped.wait(self.interval_seconds):
            self._read()

    def _read(self) -> None:
        used = used_memory_gb(self.meminfo)
        if used is not None and (self._peak is None or used > self._peak):
            self._peak = used
