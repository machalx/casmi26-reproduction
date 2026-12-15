
import json
from collections.abc import Mapping
from pathlib import Path

from src.public_stack.datamodels import ChannelList, PromotionEvidence

CHANNEL_LISTS_FILE = "pc_lists.json"


def channel_list(molecule_id: str, record: Mapping) -> ChannelList:
    """One molecule's record, as their file and their notebook's memory hold it, as our `ChannelList`. A record of
    their memory also carries the formulas the forward block added (`pc_form`), which are not kept."""
    return ChannelList(
        molecule_id=molecule_id,
        smiles=tuple(record["pc"]),
        scores=tuple(record["pc_fz"]),
        keys=tuple(record["pc_keys"]),
        best_outside_fit=record.get("fz_top"),
        leader_score=record.get("S"),
        leader_prior=record.get("top_pop", 0.0),
        promotion_evidence={
            key: PromotionEvidence(
                smiles=evidence["smiles"], fit=evidence["raw_fz"], score=evidence["S"], prior=evidence["pop"]
            )
            for key, evidence in (record.get("promotion_evidence") or {}).items()
        },
        best_pool_fit=record["best_pool_fz"],
        neutral_mass=record["target"],
    )


class ChannelListRepository:
    """Reads and writes one file of channel lists. It owns the file's field names."""

    def __init__(self, path: Path):
        self.path = path

    def exists(self) -> bool:
        return self.path.is_file()

    def read(self) -> dict[str, ChannelList]:
        """Every molecule's list, in the file's order."""
        stored = json.loads(self.path.read_text(encoding="utf-8"))
        return {molecule_id: channel_list(molecule_id, record) for molecule_id, record in stored.items()}

    def write(self, lists: Mapping[str, ChannelList]) -> None:
        records = {
            molecule_id: {
                "pc": list(made.smiles),
                "pc_fz": list(made.scores),
                "pc_keys": list(made.keys),
                "fz_top": made.best_outside_fit,
                "S": made.leader_score,
                "top_pop": made.leader_prior,
                "promotion_evidence": {
                    key: {"smiles": evidence.smiles, "raw_fz": evidence.fit, "S": evidence.score, "pop": evidence.prior}
                    for key, evidence in made.promotion_evidence.items()
                },
                "best_pool_fz": made.best_pool_fit,
                "target": made.neutral_mass,
            }
            for molecule_id, made in lists.items()
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(records), encoding="utf-8")
