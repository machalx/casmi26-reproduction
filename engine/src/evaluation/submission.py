"""The submission file (the competition's Evaluation page): one row per molecule, `molecule_id,smiles`, the candidate
SMILES joined by `;`, best first, at most 25. A solution file has the same columns and one SMILES per molecule."""

import csv
import json
import random
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

from src.chem.connectivity_key import ConnectivityKeyer

MOLECULE_ID = "molecule_id"
SMILES = "smiles"
CANDIDATE_SEPARATOR = ";"
# The most candidates a molecule's ranking may hold, and the depth the metric reads.
TOP_K = 25
# What a molecule without a candidate is given, so that one such molecule doesn't fail a whole submission: methane,
# 16 Da, which no test molecule can be (the test's masses run from 157 to 1,159 Da). It scores 0, as no row would.
FILLER_SMILES = "C"
# What a recall probe's ranking starts with (`recall_probe_ranking`): the ten smallest straight alkanes, 16 to 142 Da,
# each under the test's lightest molecule, so none can be a true structure.
PROBE_FILLER_SMILES = tuple("C" * carbons for carbons in range(1, 11))

# Each molecule's candidate SMILES, best first, by molecule id.
Rankings = dict[str, list[str]]


def read_rankings(path: Path) -> Rankings:
    """The rankings of a submission file, or a solution file's true structures (one candidate per molecule).

    Raises ValueError for other columns or a molecule id given twice.
    """
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != [MOLECULE_ID, SMILES]:
            raise ValueError(f"{path} has columns {reader.fieldnames}, expected {[MOLECULE_ID, SMILES]}")
        rankings: Rankings = {}
        for row in reader:
            molecule_id = row[MOLECULE_ID]
            if molecule_id in rankings:
                raise ValueError(f"{path} gives molecule {molecule_id!r} twice")
            candidates = (smiles.strip() for smiles in row[SMILES].split(CANDIDATE_SEPARATOR))
            rankings[molecule_id] = [smiles for smiles in candidates if smiles]
    return rankings


def distinct_ranking(
    candidate_smiles: Iterable[str], connectivity_keyer: ConnectivityKeyer, top_k: int = TOP_K
) -> list[str]:
    """The first `top_k` of `candidate_smiles`, in order, one per connectivity key: a candidate whose key is already     listed, or that has none, is skipped."""
    ranking: list[str] = []
    seen_keys: set[str] = set()
    for smiles in candidate_smiles:
        key = connectivity_keyer.key(smiles)
        if key is None or key in seen_keys:
            continue
        seen_keys.add(key)
        ranking.append(smiles)
        if len(ranking) == top_k:
            break
    return ranking


def recall_probe_ranking(
    ranking: Sequence[str], molecule_id: str, filler: int, first: int, shown: int, seed: int = 0
) -> list[str]:
    fillers = list(PROBE_FILLER_SMILES[:filler])
    drawn = [smiles for smiles in ranking[first : first + shown] if smiles not in fillers]
    random.Random(f"{seed}:{molecule_id}").shuffle(drawn)
    return [*fillers, *drawn]


def recall_probe_expected_value(filler: int, shown: int) -> float:
    """What a true structure among the `shown` candidates of a recall probe scores on average: the mean of 1/place
    over the places `filler` + 1 to `filler` + `shown`. With 10 and 15: 0.0591."""
    return sum(1.0 / place for place in range(filler + 1, filler + shown + 1)) / shown


def write_rankings(rankings: Mapping[str, Sequence[str]], path: Path) -> None:
    """Write `rankings` as a submission file, in their order."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([MOLECULE_ID, SMILES])
        for molecule_id, candidates in rankings.items():
            writer.writerow([molecule_id, CANDIDATE_SEPARATOR.join(candidates)])


def write_arm_rankings(rankings: Mapping[str, Rankings], path: Path) -> None:
    """Keep the A and B orders by molecule id before fusion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rankings, sort_keys=True) + "\n", encoding="utf-8")


def submission_problems(rankings: Mapping[str, Sequence[str]], expected_molecule_ids: Collection[str]) -> list[str]:
    """What would make Kaggle reject the submission or waste a molecule, one line each; empty when it is fine.

    `expected_molecule_ids` are the test molecules: the sample submission's or a solution's.
    """
    missing = sorted(set(expected_molecule_ids) - set(rankings))
    unexpected = sorted(set(rankings) - set(expected_molecule_ids))
    problems = []
    if missing:
        problems.append(f"{len(missing)} molecules have no row, e.g. {missing[:3]}")
    if unexpected:
        problems.append(f"{len(unexpected)} rows name a molecule that isn't expected, e.g. {unexpected[:3]}")
    for molecule_id, candidates in rankings.items():
        if not candidates:
            problems.append(f"molecule {molecule_id!r} has no candidate")
        elif len(candidates) > TOP_K:
            problems.append(f"molecule {molecule_id!r} has {len(candidates)} candidates, at most {TOP_K} are allowed")
    return problems


def with_fillers(rankings: Mapping[str, Sequence[str]]) -> tuple[dict[str, list[str]], list[str]]:
    """`rankings` with `FILLER_SMILES` as the one candidate of a molecule that has none, and the molecules filled."""
    filled = sorted(molecule_id for molecule_id, candidates in rankings.items() if not candidates)
    return {
        molecule_id: list(candidates) if candidates else [FILLER_SMILES] for molecule_id, candidates in rankings.items()
    }, filled


def ranking_differences(first: Rankings, second: Rankings) -> tuple[list[str], list[str], list[str]]:
    """The molecules both files rank, split three ways: ranked the same, the same structures in another order, and
    other structures. Example: `retrieve predict --parts 1` against `--parts 2` must give every molecule the same.

    Each list is in `first`'s order; a molecule only one file ranks is in none of them."""
    common = [molecule_id for molecule_id in first if molecule_id in second]
    same = [molecule_id for molecule_id in common if first[molecule_id] == second[molecule_id]]
    reordered = [
        molecule_id
        for molecule_id in common
        if first[molecule_id] != second[molecule_id] and set(first[molecule_id]) == set(second[molecule_id])
    ]
    other = [molecule_id for molecule_id in common if set(first[molecule_id]) != set(second[molecule_id])]
    return same, reordered, other
