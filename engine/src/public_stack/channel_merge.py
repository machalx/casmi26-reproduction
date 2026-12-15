
import math
from collections.abc import Sequence

from src.public_stack.datamodels import (
    PLACEHOLDER_STRUCTURE,
    ChannelList,
    ChannelMergeConfig,
    MainList,
    MergeDecision,
    MergeGate,
)


class GatedChannelMerge:
    """Merges one molecule's channel list into its main list.

    Example: main `A B C` (best library match 0.5), channel `X Y`, sparse places 2 and 4, not promoted:
    `A X B Y C`; promoted: `X A B Y C`; with a library match of 0.9: `A B C`."""

    def __init__(self, config: ChannelMergeConfig | None = None):
        self.config = config or ChannelMergeConfig()

    def merged(
        self, molecule_id: str, main: MainList | None, channel: ChannelList | None
    ) -> tuple[tuple[str, ...], MergeDecision]:
        """The merged list, at most 25 structures, and what was decided. `main` is the main list cut to 25; None
        is a molecule without one. Raises ValueError where their notebook stops on the leader's record."""
        config = self.config
        main_smiles = main.smiles if main is not None else ()
        main_keys = main.keys if main is not None else ()
        library_match = main.library_match if main is not None else 0.0
        if channel is None or not channel.smiles:
            decision = MergeDecision(molecule_id=molecule_id, gate=MergeGate.NO_CHANNEL)
            return self._listed(main_smiles), decision
        if library_match >= config.library_shield:
            decision = MergeDecision(molecule_id=molecule_id, gate=MergeGate.SHIELDED)
            return self._listed(main_smiles), decision
        pool_known = math.isfinite(channel.best_pool_fit)
        if not pool_known:
            channel_lead = config.lead_without_pool
        elif channel.best_outside_fit is not None:
            channel_lead = channel.best_outside_fit - channel.best_pool_fit
        else:
            channel_lead = channel.scores[0] - channel.best_pool_fit
        dense = channel_lead > config.dense_lead
        places = frozenset(config.dense_places if dense else config.sparse_places)
        score, prior, fit = self._leader_record(molecule_id, channel)
        leader_lead = fit - channel.best_pool_fit if pool_known else config.lead_without_pool
        promoted = (score > config.promotion_score and prior >= config.promotion_prior) or (
            leader_lead > config.promotion_lead
        )
        woven = self._woven(main_smiles, main_keys, channel, places)
        if promoted:
            leader = channel.smiles[0]
            woven = [leader, *(smiles for smiles in woven if smiles != leader)]
        decision = MergeDecision(
            molecule_id=molecule_id,
            gate=MergeGate.DENSE if dense else MergeGate.SPARSE,
            promoted=promoted,
            channel_lead=channel_lead,
            leader_score=score,
            leader_prior=prior,
            leader_lead=leader_lead,
        )
        return self._listed(woven), decision

    def _listed(self, structures: Sequence[str]) -> tuple[str, ...]:
        return tuple(structures[: self.config.depth]) or (PLACEHOLDER_STRUCTURE,)

    def _woven(
        self, main_smiles: Sequence[str], main_keys: Sequence[str], channel: ChannelList, places: frozenset[int]
    ) -> list[str]:
        held = set(main_keys)
        entering = [smiles for smiles, key in zip(channel.smiles, channel.keys, strict=False) if key not in held]
        woven: list[str] = []
        next_main = next_entering = 0
        for place in range(1, self.config.depth + 1):
            if place in places and next_entering < len(entering):
                woven.append(entering[next_entering])
                next_entering += 1
            elif next_main < len(main_smiles):
                woven.append(main_smiles[next_main])
                next_main += 1
            elif next_entering < len(entering):
                woven.append(entering[next_entering])
                next_entering += 1
        return woven

    @staticmethod
    def _leader_record(molecule_id: str, channel: ChannelList) -> tuple[float, float, float]:
        """The score, the prior and the fit of the channel's leader, from its own record."""
        if not channel.keys:
            raise ValueError(f"molecule {molecule_id}: the channel's list has no key for its leader")
        record = channel.promotion_evidence.get(channel.keys[0])
        if record is None:
            raise ValueError(f"molecule {molecule_id}: the channel's leader {channel.keys[0]} has no record")
        if record.smiles != channel.smiles[0]:
            raise ValueError(f"molecule {molecule_id}: the leader's record is of another SMILES than the leader")
        values = (float(record.score), float(record.prior), float(record.fit))
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"molecule {molecule_id}: the leader's record holds a value that is not finite")
        return values
