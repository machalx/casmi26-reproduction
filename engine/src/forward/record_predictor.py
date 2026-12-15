
import logging
from collections.abc import Sequence

from rdkit import Chem, rdBase
from rdkit.Chem.Descriptors import ExactMolWt

from src.forward.base import BaseSpectrumPredictor
from src.forward.datamodels import GeneratedSpectrum, RecordState, SpectrumCondition, SyntheticRecord
from src.forward.record_maker import RecordMaker
from src.forward.repository.synthetic_record_repository import RecordStore

logger = logging.getLogger(__name__)
# A structure's key, its exact mass and its canonical SMILES without stereochemistry.
_Identity = tuple[str, float, str]
# The records made now that are kept at most; all are forgotten when it is reached.
MADE_LIMIT = 20_000
# The store is read this far, in Da, around the masses asked for: PubChem's table gives masses that differ from
# RDKit's in the last digits.
MASS_MARGIN = 1e-3


class SyntheticRecordSource:
    """A store's records, or none, and a `RecordMaker` for every structure the store lacks. What is made is never
    written to the store: a store's hash is in a run's fingerprint and must not change under a run."""

    def __init__(self, store: RecordStore | None, maker: RecordMaker, made_limit: int = MADE_LIMIT):
        if store is not None and store.grid_name != maker.grid.name:
            raise ValueError(f"the store {store.name} was made under the grid {store.grid_name}, not {maker.grid.name}")
        self.store = store
        self.maker = maker
        self.made_limit = made_limit
        self._made: dict[str, SyntheticRecord] = {}
        self._identities: dict[str, _Identity | None] = {}
        self._forms: dict[str, str | None] = {}
        # How many records were read from the store and how many made now; of the latter, how many because the store
        # held the key under another form of the structure (a mobile hydrogen or a charge elsewhere).
        self.from_store = 0
        self.made_now = 0
        self.other_form = 0

    def records(self, structures: Sequence[str]) -> list[SyntheticRecord | None]:
        """The record of each of `structures` (SMILES): the store's when it holds the structure's key made from the
        same structure, else made now; None for a SMILES RDKit cannot read. A structure key leaves out where a
        mobile hydrogen sits and the protonation, and the generator reads both: a stored record of another form
        (`Nc1nc(=O)n2ccnc2[nH]1` for `C1=CN2C(=O)NC(=NC2=N1)N`) is not used. The store is read once for each
        cluster of the structures' masses: a pool lies within 50 ppm of its molecule's mass, one read."""
        found, _ = self.leading_records(structures)
        return found

    def leading_records(
        self,
        structures: Sequence[str],
        made_at_most: int | None = None,
        keys: Sequence[str] | None = None,
        masses: Sequence[float] | None = None,
    ) -> tuple[list[SyntheticRecord | None], int]:
        """The records of the longest leading part of `structures` (SMILES) for which at most `made_at_most` records         are made now (every structure when it is None), and that part's length."""
        if keys is None or masses is None:
            identities = [self._identity(smiles) for smiles in structures]
            given = [None if identity is None else (identity[0], identity[1]) for identity in identities]
        else:
            given = [(str(key), float(mass)) for key, mass in zip(keys, masses, strict=True)]
        stored = self._stored(structures, given)
        length = len(structures)
        missing: list[tuple[str, str]] = []
        planned: set[str] = set()
        for position, (smiles, identity) in enumerate(zip(structures, given, strict=True)):
            if identity is None or smiles in stored or smiles in self._made or smiles in planned:
                continue
            if made_at_most is not None and len(missing) == made_at_most:
                length = position
                break
            planned.add(smiles)
            missing.append((identity[0], smiles))
        if missing:
            if len(self._made) + len(missing) > self.made_limit:
                # Forget what this call does not read: a structure made before and read now stays.
                needed = set(structures[:length])
                self._made = {smiles: record for smiles, record in self._made.items() if smiles in needed}
            for (_, smiles), record in zip(missing, self.maker.records(missing), strict=True):
                self._made[smiles] = record
        found: list[SyntheticRecord | None] = []
        for smiles, identity in zip(structures[:length], given[:length], strict=True):
            if identity is None:
                found.append(None)
            elif smiles in stored:
                found.append(stored[smiles])
                self.from_store += 1
            else:
                found.append(self._made[smiles])
                self.made_now += 1
        return found, length

    def _stored(
        self, structures: Sequence[str], given: Sequence[tuple[str, float] | None]
    ) -> dict[str, SyntheticRecord]:
        """The store's record of each structure it holds in the same form, by SMILES. Masses more than a dalton
        apart are read apart: the edit generator's parents lie at a dozen masses up to 176 Da from each other."""
        stored: dict[str, SyntheticRecord] = {}
        if self.store is None:
            return stored
        positions = sorted((identity[1], place) for place, identity in enumerate(given) if identity is not None)
        clusters: list[list[tuple[float, int]]] = []
        for mass, place in positions:
            if clusters and mass - clusters[-1][-1][0] <= 1.0:
                clusters[-1].append((mass, place))
            else:
                clusters.append([(mass, place)])
        for cluster in clusters:
            batch = self.store.between(cluster[0][0] - MASS_MARGIN, cluster[-1][0] + MASS_MARGIN)
            if not len(batch):
                continue
            rows = batch.row_of()
            for _, place in cluster:
                smiles, key = structures[place], given[place][0]
                if key not in rows or smiles in stored:
                    continue
                row = rows[key]
                own_form, stored_form = self._form(smiles), self._form(str(batch.smiles[row]))
                if own_form is not None and own_form == stored_form:
                    stored[smiles] = batch.record(row)
                else:
                    self.other_form += 1
        return stored

    def held(self, structures: Sequence[str]) -> list[bool]:
        """Whether each of `structures` (SMILES) has a record that is read without being made: the store holds it in
        the same form, or it was made before and is still kept. False for a SMILES RDKit cannot read. Makes nothing;
        what a diagnostic counts (`joint generated-tower-parity`)."""
        identities = [self._identity(smiles) for smiles in structures]
        given = [None if identity is None else (identity[0], identity[1]) for identity in identities]
        stored = self._stored(structures, given)
        return [
            identity is not None and (smiles in stored or smiles in self._made)
            for smiles, identity in zip(structures, given, strict=True)
        ]

    def forget(self) -> None:
        """Drop the records made now (a molecule's)."""
        self._made.clear()

    def _form(self, smiles: str) -> str | None:
        """The canonical SMILES without stereochemistry, what a stored record's structure is compared by: no InChI
        key is made for it (a millisecond each, more than the store saves when it holds one structure in ten)."""
        if smiles in self._identities:
            identity = self._identities[smiles]
            return None if identity is None else identity[2]
        if smiles not in self._forms:
            if len(self._forms) >= 10 * self.made_limit:
                self._forms.clear()
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
                readable = molecule is not None and molecule.GetNumAtoms() > 0
                self._forms[smiles] = Chem.MolToSmiles(molecule, isomericSmiles=False) if readable else None
        return self._forms[smiles]

    def _identity(self, smiles: str) -> _Identity | None:
        if smiles not in self._identities:
            if len(self._identities) >= 10 * self.made_limit:
                self._identities.clear()
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None or molecule.GetNumAtoms() == 0:
                    self._identities[smiles] = None
                else:
                    key = Chem.MolToInchiKey(molecule)[:14]
                    form = Chem.MolToSmiles(molecule, isomericSmiles=False)
                    self._identities[smiles] = (key, ExactMolWt(molecule), form) if key else None
        return self._identities[smiles]


class RecordSpectrumPredictor(BaseSpectrumPredictor):

    def __init__(self, source: SyntheticRecordSource):
        self.source = source
        self.grid = source.maker.grid

    def supports(self, condition: SpectrumCondition) -> bool:
        return self.grid.place(condition) is not None

    def generated(
        self, structures: Sequence[str], conditions: Sequence[SpectrumCondition]
    ) -> list[list[GeneratedSpectrum | None]]:
        places = [self.grid.place(condition) for condition in conditions]
        records = self.source.records(structures)
        return [
            [
                None if place is None or record is None or record.state != RecordState.OK else record.spectrum(*place)
                for place in places
            ]
            for record in records
        ]
