
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from enum import StrEnum

from rdkit import Chem, rdBase

from src.common.datamodels import FrozenModel
from src.decoder.datamodels import FormulaHypothesis
from src.decoder.structure_tokens import SPECIAL_TOKENS

# A bracket atom: its isotope, its element (lower case when aromatic), its stated hydrogens and its charge.
BRACKET_ATOM_PATTERN = re.compile(r"\[(\d*)([A-Z][a-z]?|[a-z]{1,2})(H\d*)?((?:[+-]\d*)|\++|-+)?\]")
BOND_ORDERS = {"-": 1, "=": 2, "#": 3, ":": 1}
# The ring numbers in the order RDKit's canonical SMILES takes them: the lowest free one first.
RING_NUMBERS = tuple(str(number) for number in range(1, 10)) + tuple(f"%{number}" for number in range(10, 100))
# The order of a bond between two lower-case atoms with no bond symbol between them, in a connection's name.
AROMATIC_BOND = "a"
# The bonds an atom of an element RDKit gives no valence for (a metal) may take.
UNBOUNDED_VALENCE = 8
PERIODIC_TABLE = Chem.GetPeriodicTable()

# A bond as the table of connections names it: its two atom tokens in alphabetical order and its order (1, 2 or 3,
# or `AROMATIC_BOND`). Example: the bond of `C=O` is ("C", "O", 2), a bond within benzene ("c", "c", "a"), and the
# bond between benzene and its methyl in toluene, `Cc1ccccc1`, ("C", "c", 1).
Connection = tuple[str, str, int | str]


class LimiterRule(StrEnum):
    """A rule of the action limiter that can be switched off. The budget, the balance and the end are always on."""

    VALENCE = "valence"
    HYDROGENS = "hydrogens"
    CHARGE = "charge"
    NO_RADICALS = "no-radicals"
    RING_NUMBERS = "ring-numbers"
    LOOK_AHEAD = "look-ahead"
    CONNECTIONS = "connections"


ALL_RULES = frozenset(LimiterRule)


def is_atom_token(token: str) -> bool:
    return token.startswith("[") or token.isalpha()


def is_ring_token(token: str) -> bool:
    return token.isdigit() or token.startswith("%")


class AtomKind(FrozenModel):
    """What an atom token says: its element, whether it is aromatic or in brackets, the hydrogens and the charge it
    states, and the valences its element may have at that charge.

    Example: `[N+]` is a nitrogen with a charge of +1, so it has carbon's valence, 4; `[O-]` has fluorine's, 1; `c`
    keeps one of its 4 units for its ring's double bond.
    """

    token: str
    # The element's symbol, capitalised: `C` for `c` and for `[13CH2]`.
    symbol: str
    aromatic: bool
    bracket: bool
    # The hydrogens a bracket atom states; None for a plain atom, whose hydrogens are what its valence leaves.
    hydrogens: int | None
    charge: int
    # The valences of the element with as many electrons, smallest first: an atom with a charge has the valences of
    # its isoelectronic element. Empty for an element RDKit doesn't bound (the metals).
    valences: tuple[int, ...]
    bounded: bool
    # The bonds the atom may take: its largest valence, or `UNBOUNDED_VALENCE`.
    largest_valence: int
    # A plain aromatic carbon keeps one unit of valence for its ring's double bond.
    keeps_ring_double_bond: bool

    @classmethod
    def of_token(cls, token: str) -> "AtomKind":
        """The kind of the atom token `token`. Raises ValueError for a bracket atom it can't read, and RuntimeError
        (RDKit's) for an element RDKit doesn't know."""
        if token.startswith("["):
            match = BRACKET_ATOM_PATTERN.fullmatch(token)
            if match is None:
                raise ValueError(f"unread bracket atom {token}")
            _, symbol, stated_hydrogens, stated_charge = match.groups()
            bracket = True
            hydrogens = 0 if not stated_hydrogens else int(stated_hydrogens[1:] or 1)
            if not stated_charge:
                charge = 0
            elif stated_charge[1:].isdigit():
                charge = int(stated_charge[1:]) * (1 if stated_charge[0] == "+" else -1)
            else:
                charge = len(stated_charge) * (1 if stated_charge[0] == "+" else -1)
        else:
            symbol, bracket, hydrogens, charge = token, False, None, 0
        aromatic = symbol.islower()
        symbol = symbol.capitalize()
        electrons = PERIODIC_TABLE.GetAtomicNumber(symbol) - charge
        # RDKit gives -1 for an element it doesn't bound.
        listed = list(PERIODIC_TABLE.GetValenceList(electrons)) if 0 < electrons <= 100 else [-1]
        bounded = bool(listed) and all(value >= 0 for value in listed)
        valences = tuple(sorted(listed)) if bounded else ()
        return cls(
            token=token,
            symbol=symbol,
            aromatic=aromatic,
            bracket=bracket,
            hydrogens=hydrogens,
            charge=charge,
            valences=valences,
            bounded=bounded,
            largest_valence=max(valences) if bounded else UNBOUNDED_VALENCE,
            keeps_ring_double_bond=aromatic and not bracket and symbol == "C",
        )


def atom_kinds_of(tokens: Iterable[str]) -> dict[str, AtomKind]:
    """The kind of each atom token among `tokens` that the limiter can read, by token. A special token, a bare
    hydrogen (`[H]`), a wildcard and an element RDKit doesn't know are left out: the limiter never lets them be
    written."""
    atom_kinds = {}
    for token in tokens:
        if not is_atom_token(token) or token in SPECIAL_TOKENS:
            continue
        try:
            # RDKit logs an element it doesn't know before it raises.
            with rdBase.BlockLogs():
                atom_kind = AtomKind.of_token(token)
        except (ValueError, RuntimeError):
            continue
        if atom_kind.symbol != "H":
            atom_kinds[token] = atom_kind
    return atom_kinds


class ActionLimiter:
    """The state of the rules after the tokens written so far, for one formula.

    `atom_kinds` are the atom tokens the decoder may write (`atom_kinds_of` its vocabulary); `connections` the table
    the rule `connections` reads, None to leave it out.
    """

    __slots__ = (
        "atom_kinds",
        "atoms",
        "atoms_left",
        "bond_orders",
        "branch_empty",
        "budget",
        "charge",
        "checks_charge",
        "checks_connections",
        "checks_hydrogens",
        "checks_radicals",
        "checks_ring_numbers",
        "checks_valence",
        "closed_here",
        "connections",
        "current",
        "hydrogens",
        "largest_valence_of_element",
        "looks_ahead",
        "open_branches",
        "open_rings",
        "pending_bond",
        "remaining_valence_cap",
        "ring_double_bond_units",
        "valence_caps",
        "wanted_charge",
    )

    def __init__(
        self,
        formula: FormulaHypothesis,
        atom_kinds: Mapping[str, AtomKind],
        connections: Collection[Connection] | None = None,
        rules: Collection[LimiterRule] = ALL_RULES,
    ):
        self.atom_kinds = atom_kinds
        self.connections = connections
        # The rules, read at every token: one switch each.
        self.checks_valence = LimiterRule.VALENCE in rules
        self.checks_hydrogens = LimiterRule.HYDROGENS in rules
        self.checks_charge = LimiterRule.CHARGE in rules
        self.checks_radicals = LimiterRule.NO_RADICALS in rules
        self.checks_ring_numbers = LimiterRule.RING_NUMBERS in rules
        self.looks_ahead = LimiterRule.LOOK_AHEAD in rules
        self.checks_connections = LimiterRule.CONNECTIONS in rules and connections is not None
        # What the look-ahead counts an atom still to write as: the most bonds any token of its element may take.
        self.largest_valence_of_element: dict[str, int] = {}
        for atom_kind in atom_kinds.values():
            self.largest_valence_of_element[atom_kind.symbol] = max(
                self.largest_valence_of_element.get(atom_kind.symbol, 0), atom_kind.largest_valence
            )
        # The heavy atoms still to write, by element symbol, and the formula's hydrogens and charge.
        self.budget = formula.element_counts
        self.atoms_left = sum(self.budget.values())
        self.remaining_valence_cap = sum(
            self.largest_valence_of_element.get(symbol, UNBOUNDED_VALENCE) * count
            for symbol, count in self.budget.items()
            if count
        )
        self.hydrogens = formula.hydrogens
        self.wanted_charge = formula.charge
        # Each atom written: (its kind, the bond orders it uses, whether it has a double bond of its own, its
        # neighbours' places).
        self.atoms: list[tuple[AtomKind, int, bool, tuple[int, ...]]] = []
        # The place of the atom the next one bonds to; the places of the atoms that opened the branches still open;
        # each open ring's number with (the place of its opening atom, its order, its bond symbol).
        self.current: int | None = None
        self.open_branches: list[int | None] = []
        self.open_rings: dict[str, tuple[int, int, str | None]] = {}
        # A bond symbol written and not yet followed by its atom or ring digit.
        self.pending_bond: str | None = None
        # A branch opened and holding nothing yet.
        self.branch_empty = False
        # Sums over what is written: the bond orders, the atoms' largest valences, the units aromatic carbons keep
        # for their rings' double bonds, the charges.
        self.bond_orders = 0
        self.valence_caps = 0
        self.ring_double_bond_units = 0
        self.charge = 0
        # The ring numbers the current atom has closed.
        self.closed_here: tuple[str, ...] = ()

    def copy(self) -> "ActionLimiter":
        """An independent copy: writing to it leaves this one as it is."""
        other = ActionLimiter.__new__(ActionLimiter)
        other.atom_kinds, other.connections = self.atom_kinds, self.connections
        other.checks_valence, other.checks_hydrogens = self.checks_valence, self.checks_hydrogens
        other.checks_charge, other.checks_radicals = self.checks_charge, self.checks_radicals
        other.checks_ring_numbers, other.looks_ahead = self.checks_ring_numbers, self.looks_ahead
        other.checks_connections = self.checks_connections
        other.largest_valence_of_element = self.largest_valence_of_element
        other.budget, other.atoms_left = dict(self.budget), self.atoms_left
        other.remaining_valence_cap = self.remaining_valence_cap
        other.hydrogens, other.wanted_charge = self.hydrogens, self.wanted_charge
        other.atoms, other.current, other.open_branches = list(self.atoms), self.current, list(self.open_branches)
        other.open_rings, other.pending_bond = dict(self.open_rings), self.pending_bond
        other.branch_empty = self.branch_empty
        other.bond_orders, other.valence_caps = self.bond_orders, self.valence_caps
        other.ring_double_bond_units, other.charge = self.ring_double_bond_units, self.charge
        other.closed_here = self.closed_here
        return other

    @staticmethod
    def free_valence(atom_kind: AtomKind, used: int, has_double_bond: bool) -> int:
        """How many more single bonds an atom of `atom_kind` that uses `used` bond orders may take."""
        if atom_kind.keeps_ring_double_bond:
            return (4 if has_double_bond else 3) - used
        return atom_kind.largest_valence - used - (atom_kind.hydrogens if atom_kind.bracket else 0)

    @staticmethod
    def has_room(atom_kind: AtomKind, used: int, has_double_bond: bool, order: int) -> bool:
        """Whether an atom of `atom_kind` that uses `used` bond orders may take one bond of `order` more. An aromatic
        carbon takes a double bond of its own only once, and gives its ring's unit for it."""
        if atom_kind.keeps_ring_double_bond and order >= 2:
            return not has_double_bond and used + order <= 4
        return ActionLimiter.free_valence(atom_kind, used, has_double_bond) >= order

    @staticmethod
    def implied_hydrogens(atom_kind: AtomKind, used: int, has_double_bond: bool) -> int:
        """The hydrogens an atom carries when the structure ends here: the ones a bracket states, or what the
        smallest valence that fits leaves. Example: `C` with 2 bond orders has 2; `c` with 2 has 1, with 3 none."""
        if atom_kind.bracket:
            return atom_kind.hydrogens
        if atom_kind.aromatic:
            return max(0, (4 if has_double_bond else 3) - used) if atom_kind.keeps_ring_double_bond else 0
        if not atom_kind.bounded:
            return 0
        return min((value for value in atom_kind.valences if value >= used), default=used) - used

    @staticmethod
    def connection(first: AtomKind, second: AtomKind, order: int, bond_symbol: str | None) -> Connection:
        """How a bond is named in the table of connections: its two atom tokens and its order, `AROMATIC_BOND` for
        two lower-case atoms with no bond symbol between them (or `:`)."""
        aromatic = first.aromatic and second.aromatic and bond_symbol in (None, ":")
        kind = AROMATIC_BOND if aromatic else order
        first_token, second_token = first.token, second.token
        return (first_token, second_token, kind) if first_token <= second_token else (second_token, first_token, kind)

    def refusal(self, token: str) -> str | None:
        """Why `token` may not come next, or None when it may."""
        valence = self.checks_valence
        # Fast path: atom tokens are disjoint from bond/branch/ring tokens and dominate candidate checks.
        new = self.atom_kinds.get(token)
        if new is not None:
            if self.budget.get(new.symbol, 0) <= 0:
                return "an atom the budget has none left of"
            if self.current is None:
                return None if not self.atoms else "an atom with nothing to attach to"
            order = BOND_ORDERS[self.pending_bond] if self.pending_bond else 1
            atom_kind, used, has_double_bond, _ = self.atoms[self.current]
            if valence and not (
                self.has_room(atom_kind, used, has_double_bond, order) and self.has_room(new, 0, False, order)
            ):
                return "no valence for the new atom"
            if self.checks_connections and (
                self.connection(atom_kind, new, order, self.pending_bond) not in self.connections
            ):
                return "a bond no training structure has"
            return None
        if token in BOND_ORDERS:
            if self.current is None:
                return "a bond with nothing before it"
            if self.pending_bond is not None:
                return "two bond symbols in a row"
            atom_kind, used, has_double_bond, _ = self.atoms[self.current]
            if valence and not self.has_room(atom_kind, used, has_double_bond, BOND_ORDERS[token]):
                return "no valence for the bond"
            return None
        if token == "(":
            if self.current is None or self.pending_bond is not None or self.branch_empty or self.atoms_left == 0:
                return "a branch with nothing to branch from or nothing to hold"
            atom_kind, used, has_double_bond, _ = self.atoms[self.current]
            if valence and self.free_valence(atom_kind, used, has_double_bond) < 2:
                return "no valence for a branch and what follows it"
            return None
        if token == ")":
            if not self.open_branches or self.pending_bond is not None or self.branch_empty:
                return "a closing bracket with no branch to close"
            return None
        if is_ring_token(token):
            order = BOND_ORDERS[self.pending_bond] if self.pending_bond else 1
            return self._ring_refusal(token, order, valence)
        return "a token the generator doesn't write"

    def ring_candidates(self) -> Collection[str] | None:
        """Ring tokens that can pass the balance and numbering rules. None allows all ring tokens."""
        if self.current is None or self.branch_empty:
            return ()
        if not self.checks_ring_numbers:
            return None
        opening = self._lowest_free_ring_number()
        return self.open_rings.keys() if opening is None else (*self.open_rings, opening)

    def _lowest_free_ring_number(self) -> str | None:
        return next(
            (number for number in RING_NUMBERS if number not in self.open_rings and number not in self.closed_here),
            None,
        )

    def _ring_refusal(self, token: str, order: int, valence: bool) -> str | None:
        """Why the ring digit `token` may not come next, after a bond symbol of `order`."""
        if self.current is None or self.branch_empty:
            return "a ring closure with no atom before it"
        atom_kind, used, has_double_bond, neighbours = self.atoms[self.current]
        if token not in self.open_rings:
            if self.checks_ring_numbers and token != self._lowest_free_ring_number():
                return "a new ring that doesn't take the lowest free number"
            if valence and not self.has_room(atom_kind, used, has_double_bond, order):
                return "no valence to open a ring"
            return None
        other, opened_order, opened_symbol = self.open_rings[token]
        if other == self.current or other in neighbours:
            return "a ring closure between bonded atoms"
        final_order = max(order, opened_order)
        other_kind, other_used, other_double_bond, _ = self.atoms[other]
        # The opening atom already holds one unit for this ring.
        if valence and not (
            self.has_room(atom_kind, used, has_double_bond, final_order)
            and (final_order == 1 or self.has_room(other_kind, other_used - 1, other_double_bond, final_order))
        ):
            return "no valence to close the ring"
        if self.checks_connections and (
            self.connection(atom_kind, other_kind, final_order, self.pending_bond or opened_symbol)
            not in self.connections
        ):
            return "a bond no training structure has"
        return None

    def _bonded(self, place: int, order: int, neighbour: int | None) -> None:
        atom_kind, used, has_double_bond, neighbours = self.atoms[place]
        if atom_kind.keeps_ring_double_bond and order >= 2 and not has_double_bond:
            self.ring_double_bond_units -= 1
        self.atoms[place] = (
            atom_kind,
            used + order,
            has_double_bond or order >= 2,
            (*neighbours, neighbour) if neighbour is not None else neighbours,
        )

    def write(self, token: str) -> Connection | None:
        """Write `token`, which `refusal` let pass. Returns the bond it made, as the table of connections names it,
        or None."""
        if token in BOND_ORDERS:
            self.pending_bond = token
            return None
        order = BOND_ORDERS[self.pending_bond] if self.pending_bond else 1
        made = None
        if token == "(":
            self.open_branches.append(self.current)
            self.branch_empty, self.closed_here = True, ()
        elif token == ")":
            self.current, self.closed_here = self.open_branches.pop(), ()
        elif is_ring_token(token):
            if token not in self.open_rings:
                self.open_rings[token] = (self.current, order, self.pending_bond)
                atom_kind, used, has_double_bond, neighbours = self.atoms[self.current]
                # One unit is held for the ring; the bond itself is counted when the ring closes.
                self.atoms[self.current] = (atom_kind, used + 1, has_double_bond, neighbours)
            else:
                other, opened_order, opened_symbol = self.open_rings.pop(token)
                final_order = max(order, opened_order)
                made = self.connection(
                    self.atoms[self.current][0], self.atoms[other][0], final_order, self.pending_bond or opened_symbol
                )
                atom_kind, used, has_double_bond, neighbours = self.atoms[other]
                self.atoms[other] = (atom_kind, used - 1, has_double_bond, neighbours)
                self._bonded(other, final_order, self.current)
                self._bonded(self.current, final_order, other)
                self.bond_orders += final_order
                self.closed_here = (*self.closed_here, token)
            self.pending_bond = None
        else:
            new = self.atom_kinds[token]
            self.budget[new.symbol] -= 1
            self.atoms_left -= 1
            self.remaining_valence_cap -= self.largest_valence_of_element.get(new.symbol, UNBOUNDED_VALENCE)
            self.atoms.append((new, 0, False, ()))
            place = len(self.atoms) - 1
            self.valence_caps += new.largest_valence
            self.ring_double_bond_units += 1 if new.keeps_ring_double_bond else 0
            self.charge += new.charge
            if self.current is not None:
                made = self.connection(self.atoms[self.current][0], new, order, self.pending_bond)
                self._bonded(self.current, order, place)
                self._bonded(place, order, self.current)
                self.bond_orders += order
            self.current, self.pending_bond, self.branch_empty, self.closed_here = place, None, False, ()
        return made

    def allows(self, token: str) -> bool:
        """Whether `token` passes every rule and does not lead into a dead end, without copying state."""
        new = self.atom_kinds.get(token)
        if new is not None:
            return self.allows_atom(new)
        return self.refusal(token) is None and not self.would_dead_end(token)

    def allows_atom(self, new: AtomKind) -> bool:
        """Fused allocation-free refusal + look-ahead check for an `AtomKind` (skipping redundant dict lookups)."""
        if self.budget.get(new.symbol, 0) <= 0:
            return False
        atoms = self.atoms
        cur = self.current
        if cur is None:
            if atoms:
                return False
            if not self.looks_ahead:
                return True
            new_atoms_left = self.atoms_left - 1
            new_rem_cap = self.remaining_valence_cap - self.largest_valence_of_element.get(
                new.symbol, UNBOUNDED_VALENCE
            )
            new_ring_db = self.ring_double_bond_units + (1 if new.keeps_ring_double_bond else 0)
            most_hydrogens = (
                self.valence_caps
                + new.largest_valence
                + new_rem_cap
                - 2 * (self.bond_orders + len(self.open_rings) + new_atoms_left)
                - new_ring_db
            )
            if most_hydrogens < self.hydrogens:
                return False
            if new_atoms_left:
                new_free = (
                    3 if new.keeps_ring_double_bond else (new.largest_valence - (new.hydrogens if new.bracket else 0))
                )
                if new_free < 1:
                    return False
            return True

        pending = self.pending_bond
        order = BOND_ORDERS[pending] if pending else 1
        cur_kind, cur_used, cur_double, _ = atoms[cur]
        if self.checks_valence:
            if cur_kind.keeps_ring_double_bond and order >= 2:
                if cur_double or cur_used + order > 4:
                    return False
            else:
                cur_free = (
                    ((4 if cur_double else 3) - cur_used)
                    if cur_kind.keeps_ring_double_bond
                    else (cur_kind.largest_valence - cur_used - (cur_kind.hydrogens if cur_kind.bracket else 0))
                )
                if cur_free < order:
                    return False
            if new.keeps_ring_double_bond and order >= 2:
                if order > 4:
                    return False
            else:
                new_free0 = (
                    3 if new.keeps_ring_double_bond else (new.largest_valence - (new.hydrogens if new.bracket else 0))
                )
                if new_free0 < order:
                    return False
        if self.checks_connections:
            aromatic = cur_kind.aromatic and new.aromatic and pending in (None, ":")
            kind = AROMATIC_BOND if aromatic else order
            t1, t2 = cur_kind.token, new.token
            conn = (t1, t2, kind) if t1 <= t2 else (t2, t1, kind)
            if conn not in self.connections:
                return False
        if not self.looks_ahead:
            return True

        new_atoms_left = self.atoms_left - 1
        new_rem_cap = self.remaining_valence_cap - self.largest_valence_of_element.get(new.symbol, UNBOUNDED_VALENCE)
        new_ring_db = self.ring_double_bond_units + (1 if new.keeps_ring_double_bond else 0)
        if order >= 2:
            if cur_kind.keeps_ring_double_bond and not cur_double:
                new_ring_db -= 1
            if new.keeps_ring_double_bond:
                new_ring_db -= 1
        open_rings = self.open_rings
        most_hydrogens = (
            self.valence_caps
            + new.largest_valence
            + new_rem_cap
            - 2 * (self.bond_orders + order + len(open_rings) + new_atoms_left)
            - new_ring_db
        )
        if most_hydrogens < self.hydrogens:
            return False
        new_double = order >= 2
        new_free = (
            ((4 if new_double else 3) - order)
            if new.keeps_ring_double_bond
            else (new.largest_valence - order - (new.hydrogens if new.bracket else 0))
        )
        if new_atoms_left:
            if new_free >= 1:
                return True
            cur_used_after = cur_used + order
            cur_double_after = cur_double or new_double
            free = self.free_valence
            for place in self.open_branches:
                if place is None:
                    continue
                if place == cur:
                    if free(cur_kind, cur_used_after, cur_double_after) >= 1:
                        return True
                elif free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                    return True
            return False
        if open_rings:
            cur_used_after = cur_used + order
            cur_double_after = cur_double or new_double
            free = self.free_valence
            open_branches = self.open_branches
            new_has_room = new_free >= 1
            for opener, _, _ in open_rings.values():
                if new_has_room and opener != cur:
                    continue
                neighbours = atoms[opener][3]
                can_close = False
                for place in open_branches:
                    if place is None or place == opener or place in neighbours:
                        continue
                    if place == cur:
                        if free(cur_kind, cur_used_after, cur_double_after) >= 1:
                            can_close = True
                            break
                    elif free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                        can_close = True
                        break
                if not can_close:
                    return False
        return True

    def after(self, token: str) -> "ActionLimiter | None":
        """The state after `token`, or None when a rule refuses it or it leads into a dead end."""
        if self.refusal(token) is not None or self.would_dead_end(token):
            return None
        following = self.copy()
        following.write(token)
        return following

    def written_hydrogens(self) -> int:
        """The hydrogens the atoms written carry if the structure ends here."""
        return sum(self.implied_hydrogens(atom_kind, used, double) for atom_kind, used, double, _ in self.atoms)

    def end_refusal(self) -> str | None:
        """Why the structure may not end here, or None when it may."""
        if self.open_branches or self.open_rings or self.pending_bond is not None:
            return "the end with a branch, a ring or a bond open"
        if self.atoms_left:
            return "the end with atoms left in the budget"
        if not self.atoms:
            return "the end with nothing written"
        if self.checks_hydrogens and self.written_hydrogens() != self.hydrogens:
            return "the end with the wrong hydrogens"
        if self.checks_charge and self.charge != self.wanted_charge:
            return "the end with another charge than the formula's"
        if self.checks_radicals:
            for atom_kind, used, _, _ in self.atoms:
                if (
                    atom_kind.bracket
                    and atom_kind.bounded
                    and not atom_kind.aromatic
                    and used + atom_kind.hydrogens not in atom_kind.valences
                ):
                    return "the end with an atom short of its valence"
        return None

    def in_reach(self) -> set[int]:
        """The places of the atoms the next atom or ring digit can attach to: the current one, and after closing
        brackets the atoms that opened them."""
        return {self.current, *self.open_branches} - {None}

    def dead_end(self) -> str | None:
        """Why no continuation can end as a structure of the formula, or None when one may."""
        if not self.looks_ahead or not self.atoms:
            return None
        # Every atom's valence is at most its largest, and the valences add up to twice the bond orders plus the
        # hydrogens. Each atom still to write brings a bond of at least 1, and each open ring one more.
        most_hydrogens = (
            self.valence_caps
            + self.remaining_valence_cap
            - 2 * (self.bond_orders + len(self.open_rings) + self.atoms_left)
            - self.ring_double_bond_units
        )
        if most_hydrogens < self.hydrogens:
            return "too many rings and multiple bonds for the formula's hydrogens"
        atoms = self.atoms
        free = self.free_valence
        cur = self.current
        if self.atoms_left and self.pending_bond is None:
            has_any = cur is not None and free(atoms[cur][0], atoms[cur][1], atoms[cur][2]) >= 1
            if not has_any:
                for place in self.open_branches:
                    if place is not None and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                        has_any = True
                        break
            if not has_any:
                return "atoms left and no atom in reach with room for one"
        if self.open_rings and not self.atoms_left:
            for opener, _, _ in self.open_rings.values():
                neighbours = atoms[opener][3]
                can_close = (
                    cur is not None
                    and cur != opener
                    and cur not in neighbours
                    and free(atoms[cur][0], atoms[cur][1], atoms[cur][2]) >= 1
                )
                if not can_close:
                    for place in self.open_branches:
                        if (
                            place is not None
                            and place != opener
                            and place not in neighbours
                            and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1
                        ):
                            can_close = True
                            break
                if not can_close:
                    return "a ring open and no atom in reach to close it"
        return None

    def would_dead_end(self, token: str) -> bool:
        """Allocation-free read-only look-ahead: whether writing `token` (already permitted by `refusal`) would enter
        a dead end. Equivalent to `(copy(); write(token); dead_end() is not None)` without copying containers."""
        if not self.looks_ahead:
            return False
        atoms = self.atoms
        free = self.free_valence
        open_branches = self.open_branches
        open_rings = self.open_rings
        cur = self.current

        # Fast path: atom token.
        new = self.atom_kinds.get(token)
        if new is not None:
            new_atoms_left = self.atoms_left - 1
            new_rem_cap = self.remaining_valence_cap - self.largest_valence_of_element.get(
                new.symbol, UNBOUNDED_VALENCE
            )
            new_valence_caps = self.valence_caps + new.largest_valence
            new_ring_db = self.ring_double_bond_units + (1 if new.keeps_ring_double_bond else 0)
            if cur is not None:
                order = BOND_ORDERS[self.pending_bond] if self.pending_bond else 1
                cur_kind, cur_used, cur_double, _ = atoms[cur]
                cur_used_after = cur_used + order
                cur_double_after = cur_double or order >= 2
                if order >= 2:
                    if cur_kind.keeps_ring_double_bond and not cur_double:
                        new_ring_db -= 1
                    if new.keeps_ring_double_bond:
                        new_ring_db -= 1
                new_bond_orders = self.bond_orders + order
                new_used = order
                new_double = order >= 2
            else:
                cur_kind = None
                cur_used_after = 0
                cur_double_after = False
                new_bond_orders = self.bond_orders
                new_used = 0
                new_double = False
            most_hydrogens = (
                new_valence_caps + new_rem_cap - 2 * (new_bond_orders + len(open_rings) + new_atoms_left) - new_ring_db
            )
            if most_hydrogens < self.hydrogens:
                return True
            new_has_room = free(new, new_used, new_double) >= 1
            if new_atoms_left:
                if not new_has_room:
                    has_any = False
                    for place in open_branches:
                        if place is None:
                            continue
                        if place == cur:
                            if cur_kind is not None and free(cur_kind, cur_used_after, cur_double_after) >= 1:
                                has_any = True
                                break
                        elif free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                            has_any = True
                            break
                    if not has_any:
                        return True
            elif open_rings:
                for opener, _, _ in open_rings.values():
                    if new_has_room and opener != cur:
                        continue
                    neighbours = atoms[opener][3]
                    can_close = False
                    for place in open_branches:
                        if place is None or place == opener or place in neighbours:
                            continue
                        if place == cur:
                            if cur_kind is not None and free(cur_kind, cur_used_after, cur_double_after) >= 1:
                                can_close = True
                                break
                        elif free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                            can_close = True
                            break
                    if not can_close:
                        return True
            return False

        if not atoms:
            return False

        if token in BOND_ORDERS:
            most_hydrogens = (
                self.valence_caps
                + self.remaining_valence_cap
                - 2 * (self.bond_orders + len(open_rings) + self.atoms_left)
                - self.ring_double_bond_units
            )
            if most_hydrogens < self.hydrogens:
                return True
            if open_rings and not self.atoms_left:
                for opener, _, _ in open_rings.values():
                    neighbours = atoms[opener][3]
                    can_close = (
                        cur is not None
                        and cur != opener
                        and cur not in neighbours
                        and free(atoms[cur][0], atoms[cur][1], atoms[cur][2]) >= 1
                    )
                    if not can_close:
                        for place in open_branches:
                            if (
                                place is not None
                                and place != opener
                                and place not in neighbours
                                and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1
                            ):
                                can_close = True
                                break
                    if not can_close:
                        return True
            return False

        if token == "(":
            return self.dead_end() is not None

        if token == ")":
            most_hydrogens = (
                self.valence_caps
                + self.remaining_valence_cap
                - 2 * (self.bond_orders + len(open_rings) + self.atoms_left)
                - self.ring_double_bond_units
            )
            if most_hydrogens < self.hydrogens:
                return True
            if self.atoms_left:
                has_any = False
                for place in open_branches:
                    if place is not None and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                        has_any = True
                        break
                if not has_any:
                    return True
            elif open_rings:
                for opener, _, _ in open_rings.values():
                    neighbours = atoms[opener][3]
                    can_close = False
                    for place in open_branches:
                        if (
                            place is not None
                            and place != opener
                            and place not in neighbours
                            and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1
                        ):
                            can_close = True
                            break
                    if not can_close:
                        return True
            return False

        # Ring token (opening or closing).
        assert cur is not None
        cur_kind, cur_used, cur_double, cur_neighbours = atoms[cur]
        if token not in open_rings:
            most_hydrogens = (
                self.valence_caps
                + self.remaining_valence_cap
                - 2 * (self.bond_orders + len(open_rings) + 1 + self.atoms_left)
                - self.ring_double_bond_units
            )
            if most_hydrogens < self.hydrogens:
                return True
            cur_has_room = free(cur_kind, cur_used + 1, cur_double) >= 1
            if self.atoms_left:
                if not cur_has_room:
                    has_any = False
                    for place in open_branches:
                        if place is None or place == cur:
                            continue
                        if free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                            has_any = True
                            break
                    if not has_any:
                        return True
            else:
                can_close_new = False
                for place in open_branches:
                    if (
                        place is not None
                        and place != cur
                        and place not in cur_neighbours
                        and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1
                    ):
                        can_close_new = True
                        break
                if not can_close_new:
                    return True
                for opener, _, _ in open_rings.values():
                    neighbours = atoms[opener][3]
                    can_close = cur_has_room and cur != opener and cur not in neighbours
                    if not can_close:
                        for place in open_branches:
                            if (
                                place is not None
                                and place != cur
                                and place != opener
                                and place not in neighbours
                                and free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1
                            ):
                                can_close = True
                                break
                    if not can_close:
                        return True
            return False

        other, opened_order, _ = open_rings[token]
        order = BOND_ORDERS[self.pending_bond] if self.pending_bond else 1
        final_order = order if order >= opened_order else opened_order
        other_kind, other_used, other_double, _ = atoms[other]
        cur_used_after = cur_used + final_order
        cur_double_after = cur_double or final_order >= 2
        other_used_after = other_used - 1 + final_order
        other_double_after = other_double or final_order >= 2
        new_ring_db = self.ring_double_bond_units
        if final_order >= 2:
            if cur_kind.keeps_ring_double_bond and not cur_double:
                new_ring_db -= 1
            if other_kind.keeps_ring_double_bond and not other_double:
                new_ring_db -= 1
        most_hydrogens = (
            self.valence_caps
            + self.remaining_valence_cap
            - 2 * (self.bond_orders + final_order + len(open_rings) - 1 + self.atoms_left)
            - new_ring_db
        )
        if most_hydrogens < self.hydrogens:
            return True
        cur_has_room = free(cur_kind, cur_used_after, cur_double_after) >= 1
        other_has_room = free(other_kind, other_used_after, other_double_after) >= 1
        if self.atoms_left:
            if not cur_has_room:
                has_any = False
                for place in open_branches:
                    if place is None or place == cur:
                        continue
                    if place == other:
                        if other_has_room:
                            has_any = True
                            break
                    elif free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                        has_any = True
                        break
                if not has_any:
                    return True
        elif len(open_rings) > 1:
            for ring_token, (opener, _, _) in open_rings.items():
                if ring_token == token:
                    continue
                neighbours = atoms[opener][3]
                can_close = cur_has_room and cur != opener and cur not in neighbours and opener != other
                if not can_close:
                    for place in open_branches:
                        if place is None or place in (cur, opener) or place in neighbours:
                            continue
                        if (opener == cur and place == other) or (opener == other and place == cur):
                            continue
                        if place == other:
                            if other_has_room:
                                can_close = True
                                break
                        elif free(atoms[place][0], atoms[place][1], atoms[place][2]) >= 1:
                            can_close = True
                            break
                if not can_close:
                    return True
        return False


class TruePathWalk(FrozenModel):

    # The first rule that refuses one of its tokens, finds a dead end after one, or refuses its end; None when every
    # token and the end pass.
    refusal: str | None
    # The bonds its tokens made before that, as the table of connections names them.
    connections: frozenset[Connection]


def walk_true_path(
    tokens: Sequence[str],
    formula: FormulaHypothesis,
    atom_kinds: Mapping[str, AtomKind],
    connections: Collection[Connection] | None = None,
    rules: Collection[LimiterRule] = ALL_RULES,
) -> TruePathWalk:
    """Write a structure's own `tokens` under the limiter, from the first: the first rule that stops them, and the
    bonds made until then. A rule that refuses a true token keeps a generator from ever writing that structure.

    Example: the tokens of `C[O]` (a methoxy radical) and its formula CH3O pass every token and are refused at the
    end, "the end with an atom short of its valence"; the bond ("C", "[O]", 1) was made."""
    if "." in tokens:
        return TruePathWalk(refusal="several fragments", connections=frozenset())
    limiter = ActionLimiter(formula, atom_kinds, connections, rules)
    refusal, made = None, set()
    for token in tokens:
        refusal = limiter.refusal(token)
        if refusal:
            break
        connection = limiter.write(token)
        if connection:
            made.add(connection)
        refusal = limiter.dead_end()
        if refusal:
            refusal = f"dead end: {refusal}"
            break
    return TruePathWalk(refusal=refusal or limiter.end_refusal(), connections=frozenset(made))
