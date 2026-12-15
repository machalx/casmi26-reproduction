
import numpy as np

from src.chem.formula import CARBON, FORMULA_ELEMENTS, HYDROGEN, twice_rings_plus_double_bonds

COUNT_SCALE = 10.0
RINGS_SCALE = 20.0
# A heteroatom's count is one of these classes: 0 to 7, and 8 and over.
COUNT_CLASSES = 9
CLASSED_ELEMENTS = tuple(index for index in range(len(FORMULA_ELEMENTS)) if index not in (CARBON, HYDROGEN))
FORMULA_FEATURES = len(FORMULA_ELEMENTS) + 1 + len(CLASSED_ELEMENTS) * COUNT_CLASSES


def formula_features(vectors: np.ndarray) -> np.ndarray:
    """The formula features (`FORMULA_FEATURES` float32 numbers) of each formula vector, one a row. A negative count
    is read as 0 in its class."""
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.int64))
    count = len(vectors)
    elements = len(FORMULA_ELEMENTS)
    features = np.zeros((count, FORMULA_FEATURES), dtype=np.float32)
    features[:, :elements] = vectors / COUNT_SCALE
    features[:, elements] = twice_rings_plus_double_bonds(vectors) / 2.0 / RINGS_SCALE
    classes = np.clip(vectors[:, list(CLASSED_ELEMENTS)], 0, COUNT_CLASSES - 1)
    columns = elements + 1 + np.arange(len(CLASSED_ELEMENTS)) * COUNT_CLASSES + classes
    features[np.arange(count)[:, None], columns] = 1.0
    return features


def class_of(features: np.ndarray, symbol: str) -> int:
    """The class an element's count was given in one row of formula features: oxygen's 7 for C15H10O7."""
    place = CLASSED_ELEMENTS.index(FORMULA_ELEMENTS.index(symbol))
    start = len(FORMULA_ELEMENTS) + 1 + place * COUNT_CLASSES
    return int(np.argmax(np.asarray(features)[start : start + COUNT_CLASSES]))
