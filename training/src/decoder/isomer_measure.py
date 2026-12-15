
from collections.abc import Sequence

import numpy as np
import torch
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel
from src.common.standard_error import clustered_standard_error
from src.decoder.datamodels import DecoderPrecision
from src.decoder.diagnosis import isomer_reciprocal_rank
from src.decoder.judge import DecoderStructureJudge
from src.decoder.network import StructureDecoderNetwork
from src.decoder.reader_trainer import TuningAnswers
from src.spectra.datamodels import Spectrum


class IsomerQuestionSpectra(FrozenModel):
    """One question: the true structure, its rivals, and the adduct group's spectra, cleaned."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    smiles: str
    rivals: tuple[str, ...]
    spectra: tuple[Spectrum, ...]

    # 0054, stage 1). None: no reading.
    readings: np.ndarray | None = None


class IsomerRankMeasure:
    """Measures a decoder in training on fixed tuning questions, under `precision` on a GPU."""

    def __init__(
        self,
        questions: Sequence[IsomerQuestionSpectra],
        device: torch.device,
        precision: DecoderPrecision = DecoderPrecision.BFLOAT16,
        stream: bool = True,
    ):
        if not questions:
            raise ValueError("the isomer rank needs at least one question")
        self.stream = stream
        self.questions = list(questions)
        self.device = device
        self.precision = precision
        self._judge: DecoderStructureJudge | None = None

    def __call__(self, network: StructureDecoderNetwork) -> TuningAnswers:
        """The isomer rank of `network` (its weights as they are now), and the loss a token of the true structures
        with the peaks and from the formula alone. The network is left in evaluation mode."""
        if self._judge is None or self._judge.network is not network:
            self._judge = DecoderStructureJudge(network, self.device, self.precision)
        judge = self._judge
        network.eval()
        ranks, with_peaks, formula_alone, tokens = [], 0.0, 0.0, 0
        for question in self.questions:
            readings = question.readings if self.stream else None
            answer = judge.log_probabilities(question.spectra, [question.smiles, *question.rivals], readings)
            worth = [
                None if given is None or alone is None else given - alone
                for given, alone in zip(answer.given_spectra, answer.given_formula, strict=True)
            ]
            ranks.append(isomer_reciprocal_rank(worth[0], worth[1:]))
            written = judge.written_tokens(question.smiles)
            if written is not None and answer.given_spectra[0] is not None:
                with_peaks -= answer.given_spectra[0]
                formula_alone -= answer.given_formula[0]
                tokens += written
        return TuningAnswers(
            isomer_rank=sum(ranks) / len(ranks),
            question_ranks=tuple(float(rank) for rank in ranks),
            isomer_rank_standard_error=clustered_standard_error(ranks),
            tuning_loss=with_peaks / tokens if tokens else None,
            tuning_loss_formula_alone=formula_alone / tokens if tokens else None,
        )
