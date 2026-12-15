"""CASMI build lotus references."""

from src.common.settings import AppSettings
from src.spectra.repository.lotus_references import LOTUS_FILE, build_lotus_references


def main() -> None:
    data_dir = AppSettings().data_dir
    counts = build_lotus_references(data_dir)
    print(f"{data_dir / LOTUS_FILE}")
    for reason, count in counts.items():
        print(f"{reason}: {count:,}")


if __name__ == "__main__":
    main()
