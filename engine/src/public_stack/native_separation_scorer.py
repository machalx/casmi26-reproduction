
from collections.abc import Callable, Sequence

import numpy as np

from src.chem.adduct import UnknownAdductError, adduct_named
from src.public_stack.datamodels import ChannelConfig
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.native_fingerprint_bank import NativeFingerprintBank, measured_query_views
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer

# B's column holds the channel's fit times this, so that the selector's optimizer meets it on the scale it was set for
# (Adam's step of 0.02 a weight). Unscaled, a pool's scores spread ten times as wide as `pt-fp-sep`'s (within-pool
# standard deviation 42 against 4.8 on `t3-far`): the same step moved a pool's scores eight times as far, and of three
# seeds of the Kaggle fit one stopped at a whole-pool loss of 1.017 against 0.938 and 0.947 (S58's three: 0.944 to
# 0.950). Scaled, the spread is 4.2. A fixed constant set from the spread before any reading; the order within a
# molecule is the channel's.
NATIVE_SEPARATION_SCALE = 0.1


class NativeSeparationScorer(BaseStructureScorer):

    reads_measured = True

    def __init__(
        self,
        bank: NativeFingerprintBank,
        channel: ChannelConfig | None = None,
        packed: Callable[[Sequence[str]], np.ndarray] = pack_structures,
    ):
        self.bank = bank
        self.channel = channel or ChannelConfig()
        self.packed = packed
        self.scale = NATIVE_SEPARATION_SCALE

    def molecule_weights(self, spectra: Sequence[Spectrum]) -> np.ndarray | None:
        """The molecule's weight a position from its spectra as measured; None when none is read."""
        known = []
        for spectrum in spectra:
            try:
                known.append((spectrum, adduct_named(spectrum.adduct).charge))
            except UnknownAdductError:
                continue
        views, physical = measured_query_views(
            "query",
            [spectrum for spectrum, _ in known],
            [charge for _, charge in known],
            self.bank.adducts,
            self.channel.spectra_read,
        )
        return self.bank.molecule_weights(views, self.channel, measured=physical) if views else None

    def scores_of(self, weights: np.ndarray | None, structures: Sequence[str]) -> np.ndarray:
        """Each structure's sum of `weights` over its set bits, times the scale; NaN for all when `weights` is
        None."""
        if weights is None:
            return np.full(len(structures), np.nan)
        if not structures:
            return np.zeros(0)
        try:
            return self.scale * self.bank.scores_of(weights, list(structures), self.packed)
        except ValueError:
            # A structure RDKit cannot give all seven fingerprints goes without a score; the others keep theirs.
            found = np.full(len(structures), np.nan)
            for place, structure in enumerate(structures):
                try:
                    found[place] = self.scale * self.bank.scores_of(weights, [structure], self.packed)[0]
                except ValueError:
                    continue
            return found

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        return self.scores_of(self.molecule_weights(spectra) if structures else None, structures)
