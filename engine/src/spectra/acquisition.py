
from collections.abc import Sequence
from enum import StrEnum

import numpy as np


class InstrumentKind(StrEnum):
    TIMSTOF = "timstof"
    QTOF = "qtof"
    ORBITRAP = "orbitrap"
    ION_TRAP = "ion_trap"
    TRIPLE_QUAD = "triple_quad"
    OTHER = "other"
    UNKNOWN = "unknown"


INSTRUMENT_KINDS = tuple(InstrumentKind)
# The features after the instrument's one-hot: eV present, mean, lowest, highest, stepped; NCE present, mean; unknown.
ENERGY_FEATURES = 8
CONDITION_FEATURES = len(INSTRUMENT_KINDS) + ENERGY_FEATURES
# Spellings by kind, matched in the lowercased name without an `lc-esi-` or `esi-` prefix, the first match winning.
_SPELLINGS = (
    (InstrumentKind.TIMSTOF, ("tims",)),
    (InstrumentKind.ORBITRAP, ("orbitrap", "exactive", "qehf", "itft", "ft", "hcd", "lumos", "fusion", "velos")),
    (InstrumentKind.QTOF, ("qtof", "q-tof", "tof", "maxis", "impact", "synapt", "xevo")),
    (InstrumentKind.TRIPLE_QUAD, ("qqq", "triple", "qqit", "qq", "tq")),
    (InstrumentKind.ION_TRAP, ("ion trap", "iontrap", "qit", "it", "lit", "trap")),
)
ENERGY_SCALE = 100.0
# Spellings that mean no instrument was written.
_MISSING = {"", "nan", "n/a", "na", "none", "unknown"}


def instrument_kind(text: str | None) -> InstrumentKind:
    """The kind of an instrument named `text`. Example: `LC-ESI-QTOF` and `qTof` are `qtof`; None is `unknown`."""
    if not isinstance(text, str) or text.strip().lower() in _MISSING:
        return InstrumentKind.UNKNOWN
    name = text.strip().lower()
    for prefix in ("lc-esi-", "esi-"):
        name = name.removeprefix(prefix)
    for kind, spellings in _SPELLINGS:
        if any(spelling in name for spelling in spellings):
            return kind
    return InstrumentKind.OTHER



# reads the first (the true structure's median match 0.34 to 0.79) and not the second (0.00 to 0.09).
HIGH_RESOLUTION_KINDS = frozenset({InstrumentKind.ORBITRAP, InstrumentKind.QTOF, InstrumentKind.TIMSTOF})
LOW_RESOLUTION_KINDS = frozenset({InstrumentKind.ION_TRAP, InstrumentKind.TRIPLE_QUAD})


class QueryResolution(StrEnum):

    # Every spectrum read is from an Orbitrap, a Q-TOF or a timsTOF.
    HIGH = "high"
    # Every one from an ion trap or a triple quadrupole.
    LOW = "low"
    # Some of each, or some from an instrument unknown or of another kind.
    MIXED = "mixed"
    # None is read: no spectrum of the generator's adducts.
    UNREADABLE = "unreadable"


def query_resolution(kinds: Sequence[InstrumentKind]) -> QueryResolution:
    """The resolution of a molecule whose read spectra are of `kinds`, one a spectrum.

    Example: (timsTOF, timsTOF) is `high`; (Orbitrap, ion trap) and (Q-TOF, unknown) are `mixed`; () is
    `unreadable`."""
    if not kinds:
        return QueryResolution.UNREADABLE
    distinct = set(kinds)
    if distinct <= HIGH_RESOLUTION_KINDS:
        return QueryResolution.HIGH
    if distinct <= LOW_RESOLUTION_KINDS:
        return QueryResolution.LOW
    return QueryResolution.MIXED


def condition_features(energies: Sequence[float] | None, unit: str | None, instrument: str | None) -> np.ndarray:
    """The condition features of one spectrum: `energies` as the file lists them, `unit` the source's unit
    (`eV`, `NCE`, ...) and `instrument` its spelling. Missing or non-finite energies count as unknown."""
    features = np.zeros(CONDITION_FEATURES, dtype=np.float32)
    features[INSTRUMENT_KINDS.index(instrument_kind(instrument))] = 1.0
    listed = energies if energies is not None and not np.isscalar(energies) else ()
    values = np.array([value for value in listed if value is not None], dtype=float)
    values = values[np.isfinite(values) & (values >= 0)]
    unit_name = unit.strip().lower() if isinstance(unit, str) else ""
    energy = features[len(INSTRUMENT_KINDS) :]
    if len(values) and unit_name == "ev":
        stepped = float(len(np.unique(values)) > 1)
        scaled = values / ENERGY_SCALE
        energy[:5] = (1.0, scaled.mean(), scaled.min(), scaled.max(), stepped)
    elif len(values) and unit_name == "nce":
        energy[5:7] = (1.0, values.mean() / ENERGY_SCALE)
    else:
        energy[7] = 1.0
    return features


class EnergyKind(StrEnum):
    """The kind of a spectrum's collision energy as its condition features read it."""

    EV = "eV"
    NCE = "NCE"
    UNKNOWN = "unknown"


def energy_kinds(conditions: np.ndarray) -> np.ndarray:
    """Each row of condition features' energy kind (`EnergyKind` values, as strings). Example: a row read from
    `[20, 40, 60]` eV is `eV`; one from `[35]` NCE is `NCE`; one without an energy is `unknown`."""
    energy = np.asarray(conditions)[:, len(INSTRUMENT_KINDS) :]
    return np.where(
        energy[:, 0] > 0,
        EnergyKind.EV.value,
        np.where(energy[:, 5] > 0, EnergyKind.NCE.value, EnergyKind.UNKNOWN.value),
    )


def condition_matrix(
    energies: Sequence[Sequence[float] | None], units: Sequence[str | None], instruments: Sequence[str | None]
) -> np.ndarray:
    """`condition_features` of many spectra, one row each."""
    if not len(energies):
        return np.zeros((0, CONDITION_FEATURES), dtype=np.float32)
    return np.stack([condition_features(*values) for values in zip(energies, units, instruments, strict=True)]).astype(
        np.float32
    )
