
from collections.abc import Collection, Sequence

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH
from src.common.datamodels import FrozenModel

# Ordered by empirical Class-3 recovery yield; round-robin selection prevents any single operator
# from starving the others under `max_products_per_seed`.
ACTIVE_SHIFT_NAMES: tuple[str, ...] = (
    "ch3_shift_aliph",
    "ch3_shift_onc",
    "och3_shift",
    "oh_shift",
    "db_shift",
    "carbonyl_ch2_shift",
)

_CH3_REMOVE_SMARTS = "[O,N,c,C:1][CH3]>>[*:1]"

_SHIFT_SMARTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "ch3_shift_aliph": (
        (_CH3_REMOVE_SMARTS,),
        ("[CX4;!H0:1]>>[C:1]C", "[CX3;!H0:1]>>[C:1]C"),
    ),
    "ch3_shift_onc": (
        (_CH3_REMOVE_SMARTS,),
        ("[OX2H1,NX3;!H0:1]>>[*:1]C", "[cH:1]>>[c:1]C"),
    ),
    "och3_shift": (
        ("[c,C:1]O[CH3]>>[*:1]",),
        ("[cH:1]>>[c:1]OC", "[CX4;!H0:1]>>[C:1]OC"),
    ),
    "oh_shift": (
        ("[C,c:1][OX2H1]>>[*:1]",),
        ("[C,c;!H0:1]>>[*:1]O",),
    ),
    "db_shift": (
        ("[C:1]=[C:2]>>[C:1][C:2]",),
        ("[CX4;!H0:1][CX4;!H0:2]>>[C:1]=[C:2]",),
    ),
    "carbonyl_ch2_shift": (
        ("[CX3:1]=[OX1]>>[C:1]",),
        ("[CX4;H2,H3:1]>>[C:1]=O",),
    ),
}

DEFAULT_MAX_HEAVY_ATOMS = 65
DEFAULT_MAX_PRODUCTS_PER_SEED = 60
DEFAULT_MAX_REACTION_PRODUCTS = 60


class RegioisomerProduct(FrozenModel):
    """One newly discovered 0-Da positional-shift regioisomer and its parent provenance."""

    structure_key: str
    smiles: str
    shift_name: str
    parent_index: int
    parent_key: str
    parent_smiles: str


class RegioisomerEnumerator:
    """Deterministic, bounded 0-Da positional-shift regioisomer enumerator."""

    def __init__(
        self,
        shift_names: Sequence[str] = ACTIVE_SHIFT_NAMES,
        *,
        max_heavy_atoms: int = DEFAULT_MAX_HEAVY_ATOMS,
        max_products_per_seed: int = DEFAULT_MAX_PRODUCTS_PER_SEED,
        max_reaction_products: int = DEFAULT_MAX_REACTION_PRODUCTS,
    ):
        unknown = [name for name in shift_names if name not in _SHIFT_SMARTS]
        if unknown:
            raise ValueError(f"unknown regioisomer shifts {unknown}; known: {', '.join(ACTIVE_SHIFT_NAMES)}")
        if not shift_names:
            raise ValueError("RegioisomerEnumerator requires at least one shift operator")
        if max_heavy_atoms < 1:
            raise ValueError("max_heavy_atoms must be at least 1")
        if max_products_per_seed < 1:
            raise ValueError("max_products_per_seed must be at least 1")
        if max_reaction_products < 1:
            raise ValueError("max_reaction_products must be at least 1")
        self.shift_names = tuple(dict.fromkeys(shift_names))
        self.max_heavy_atoms = max_heavy_atoms
        self.max_products_per_seed = max_products_per_seed
        self.max_reaction_products = max_reaction_products
        self._ch3_remove_rxn = AllChem.ReactionFromSmarts(_CH3_REMOVE_SMARTS)
        self._reactions: dict[
            str, tuple[tuple[AllChem.ChemicalReaction, ...], tuple[AllChem.ChemicalReaction, ...]]
        ] = {
            name: (
                tuple(AllChem.ReactionFromSmarts(smarts) for smarts in _SHIFT_SMARTS[name][0]),
                tuple(AllChem.ReactionFromSmarts(smarts) for smarts in _SHIFT_SMARTS[name][1]),
            )
            for name in self.shift_names
        }

    def _run_step(self, reaction: AllChem.ChemicalReaction, molecules: Sequence[Chem.Mol]) -> list[Chem.Mol]:
        found: dict[str, Chem.Mol] = {}
        with rdBase.BlockLogs():
            for molecule in molecules:
                for (product,) in reaction.RunReactants((molecule,), maxProducts=self.max_reaction_products):
                    try:
                        Chem.SanitizeMol(product)
                        Chem.RemoveStereochemistry(product)
                        smiles = Chem.MolToSmiles(product)
                    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                        continue
                    if "." in smiles:
                        continue
                    if smiles not in found:
                        found[smiles] = product
        return list(found.values())

    def enumerate_for_seed(
        self,
        smiles: str,
        *,
        parent_index: int = 0,
        parent_key: str | None = None,
        exclude_keys: Collection[str] = (),
    ) -> list[RegioisomerProduct]:
        """Return up to ``max_products_per_seed`` newly discovered 0-Da regioisomers for one seed SMILES."""
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return []
        if molecule.GetNumHeavyAtoms() > self.max_heavy_atoms:
            return []
        with rdBase.BlockLogs():
            Chem.RemoveStereochemistry(molecule)
            seed_formula = CalcMolFormula(molecule)
            seed_key = Chem.MolToInchiKey(molecule)[:CONNECTIVITY_KEY_LENGTH]
        if not seed_key:
            return []
        resolved_parent_key = parent_key or seed_key
        excluded = set(exclude_keys)
        excluded.add(seed_key)
        excluded.add(resolved_parent_key[:CONNECTIVITY_KEY_LENGTH])

        per_shift: dict[str, list[tuple[str, str]]] = {}
        ch3_intermediates: list[Chem.Mol] | None = None

        for shift_name in self.shift_names:
            rem_rxns, add_rxns = self._reactions[shift_name]
            if shift_name in ("ch3_shift_aliph", "ch3_shift_onc"):
                if ch3_intermediates is None:
                    ch3_intermediates = self._run_step(self._ch3_remove_rxn, (molecule,))
                intermediates = ch3_intermediates
            else:
                inter_map: dict[str, Chem.Mol] = {}
                for rem_rxn in rem_rxns:
                    for inter in self._run_step(rem_rxn, (molecule,)):
                        inter_map.setdefault(Chem.MolToSmiles(inter), inter)
                intermediates = list(inter_map.values())

            shift_products: dict[str, str] = {}
            if intermediates:
                with rdBase.BlockLogs():
                    for add_rxn in add_rxns:
                        for product in self._run_step(add_rxn, intermediates):
                            if CalcMolFormula(product) != seed_formula:
                                continue
                            try:
                                key = Chem.MolToInchiKey(product)[:CONNECTIVITY_KEY_LENGTH]
                                prod_smiles = Chem.MolToSmiles(product)
                            except (ValueError, RuntimeError):
                                continue
                            if not key or key in excluded or key in shift_products or "." in prod_smiles:
                                continue
                            shift_products[key] = prod_smiles
            per_shift[shift_name] = list(shift_products.items())

        # Deterministic round-robin across shifts up to `max_products_per_seed`.
        chosen: list[RegioisomerProduct] = []
        seen_here: set[str] = set()
        offsets = dict.fromkeys(self.shift_names, 0)
        while len(chosen) < self.max_products_per_seed:
            progressed = False
            for shift_name in self.shift_names:
                items = per_shift[shift_name]
                idx = offsets[shift_name]
                while idx < len(items) and items[idx][0] in seen_here:
                    idx += 1
                if idx < len(items):
                    key, prod_smiles = items[idx]
                    offsets[shift_name] = idx + 1
                    seen_here.add(key)
                    chosen.append(
                        RegioisomerProduct(
                            structure_key=key,
                            smiles=prod_smiles,
                            shift_name=shift_name,
                            parent_index=parent_index,
                            parent_key=resolved_parent_key,
                            parent_smiles=smiles,
                        )
                    )
                    progressed = True
                    if len(chosen) >= self.max_products_per_seed:
                        break
                else:
                    offsets[shift_name] = idx
            if not progressed:
                break
        return chosen

    def enumerate_from_seeds(
        self,
        seeds: Sequence[tuple[str, str]],
        *,
        exclude_keys: Collection[str] = (),
    ) -> list[RegioisomerProduct]:
        """Enumerate unique new 0-Da regioisomers across ordered ``(structure_key, smiles)`` seeds."""
        excluded = set(exclude_keys)
        for key, _ in seeds:
            if key:
                excluded.add(key)
                excluded.add(key[:CONNECTIVITY_KEY_LENGTH])
        products: list[RegioisomerProduct] = []
        for parent_index, (parent_key, smiles) in enumerate(seeds):
            seed_products = self.enumerate_for_seed(
                smiles,
                parent_index=parent_index,
                parent_key=parent_key,
                exclude_keys=excluded,
            )
            for prod in seed_products:
                excluded.add(prod.structure_key)
                products.append(prod)
        return products
