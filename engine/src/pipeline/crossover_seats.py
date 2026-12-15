"""Formula-preserving proposals and one supported exchange within B's generated places."""

from collections import defaultdict
from collections.abc import Collection, Sequence
from itertools import islice

import numpy as np
from scipy.stats import rankdata

from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fragment_crossover import crossed_structures, parent_drawing
from src.evaluation.submission import TOP_K

GENERATED = frozenset({"written", "edits"})


def crossover_offers(parent: Sequence[str], sources: Sequence[Collection[str]], keyer: ConnectivityKeyer):
    """Offer up to 25 products, using only the supplied parent rankings, source tags and matching formula places."""
    places = []
    for i, (smiles, source) in enumerate(zip(parent, sources, strict=True)):
        if not i or not source or not GENERATED.issuperset(source):
            continue
        drawing = parent_drawing(smiles)
        if drawing is not None:
            places.append((i, drawing[1]))
    formulas = {formula for _, formula in places}
    products = []
    if places:
        present = {keyer.key(s) for s in parent}
        crossed = crossed_structures((), parent, formulas, keyer)
        for smiles in islice((s for s in crossed if keyer.key(s) not in present), TOP_K):
            drawing = parent_drawing(smiles)
            if drawing is None or drawing[1] not in formulas:
                raise ValueError("A crossover product did not preserve an eligible formula")
            products.append((smiles, keyer.key(smiles), drawing[1]))
    return places, products


def products_by_formula(products):
    by_formula = defaultdict(list)
    for smiles, _, formula in products:
        by_formula[formula].append(smiles)
    return dict(by_formula)


def supported_crossover(parent, slots, by_formula, spectra, rte, forward):
    """The first legal exchange both B judges support. A missing opinion or strict tie preserves the place."""
    if not by_formula or not spectra:
        return None
    product_smiles = [smiles for offered in by_formula.values() for smiles in offered]
    incumbents = [parent[place] for place, _ in slots]
    sent = list(dict.fromkeys(product_smiles + incumbents))
    forward_scores, evidence = forward.explained_by_peak(spectra, sent)
    if evidence is None or forward_scores is None:
        return None
    encoder_scores = rte.scores(spectra, sent)
    readable = zip(sent, encoder_scores, forward_scores, evidence.generated, strict=True)
    values = {
        smiles: (encoder_score, forward_score)
        for smiles, encoder_score, forward_score, generated in readable
        if generated and np.isfinite(encoder_score) and np.isfinite(forward_score)
    }
    winners = {}
    for formula, offered in by_formula.items():
        valid = [s for s in offered if s in values]
        if not valid:
            continue
        encoder_values, forward_values = np.asarray([values[s] for s in valid]).T
        votes = 1 / (3 + rankdata(-encoder_values, method="average")) + 1 / (
            3 + rankdata(-forward_values, method="average")
        )
        winners[formula] = valid[int(np.argmax(votes))]
    for i, formula in slots:
        winner = winners.get(formula)
        incumbent = values.get(parent[i])
        if winner is None or incumbent is None:
            continue
        encoder_score, forward_score = values[winner]
        if encoder_score > incumbent[0] and forward_score > incumbent[1]:
            return i, winner
    return None
