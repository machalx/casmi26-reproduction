"""A's fingerprint view over the PubChem candidates already admitted by the shared lookup."""

from collections.abc import Sequence
from functools import partial

from src.candidates.datamodels import MassEvidence, PooledCandidate, PoolGroupName, RankedList
from src.candidates.pool_view_engine import PoolViewEngine
from src.chem.fingerprint import StructureFingerprinter
from src.common.run_timer import RunTimer
from src.public_stack.datamodels import ChannelConfig, QuerySpectrum
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.native_fingerprint_bank import NativeFingerprintBank, measured_query_views
from src.public_stack.published_fold0 import PublishedFold0
from src.spectra.datamodels import Spectrum


class SharedPubchemFingerprintView(PoolViewEngine):
    """Swap the fit term of A's channel, leaving the pooled evidence other views read intact."""

    def __init__(
        self,
        view: PoolViewEngine,
        bank: NativeFingerprintBank | PublishedFold0,
        morgan: StructureFingerprinter | None,
        timer: RunTimer,
    ):
        super().__init__(view.connectivity_keyer, view.pool_orderer, view.config)
        self.bank = bank
        self.packed = partial(pack_structures, morgan=morgan)
        self.channel = ChannelConfig()
        self.timer = timer

    def ranked(self, evidence: MassEvidence, pool: Sequence[PooledCandidate]) -> RankedList:
        places = [i for i, candidate in enumerate(pool) if PoolGroupName.PUBCHEM in candidate.groups]
        if not places:
            return super().ranked(evidence, pool)
        spectra, measured = _query_spectra(evidence, self.bank.adducts, self.channel.spectra_read)
        if not spectra:
            return super().ranked(evidence, pool)
        with self.timer.stage("shared/arm-a/fingerprint"):
            scores = self.bank.scores(
                spectra, [pool[i].smiles for i in places], self.channel, self.packed, measured=measured
            )
        if scores is None:
            return super().ranked(evidence, pool)
        arm_view = list(pool)
        for place, score in zip(places, scores, strict=True):
            arm_view[place] = pool[place].model_copy(update={"fingerprint_separation_score": float(score)})
        return super().ranked(evidence, arm_view)


def _query_spectra(
    evidence: MassEvidence, supported: frozenset[str], maximum: int
) -> tuple[list[QuerySpectrum], list[Spectrum]]:
    """The measured views and acquisition of the supported spectra, filtered before entering the bank
    (`measured_query_views`, which B's native separation score reads a molecule by too)."""
    return measured_query_views(
        evidence.molecule_id,
        evidence.measured_spectra or evidence.spectra,
        [adduct.charge for adduct in evidence.adducts],
        supported,
        maximum,
    )
