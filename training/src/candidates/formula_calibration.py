
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import FormulaCalibration
from src.candidates.formula_softmax import softmax

# The temperatures searched, on a log scale; the best is then refined between its neighbours.
TEMPERATURES = np.exp(np.linspace(np.log(0.05), np.log(20.0), 121))


def true_log_loss(scores: Sequence[np.ndarray], true_rows: Sequence[int], temperature: float) -> float:
    """The mean negative log probability of each molecule's true formula (its row in `scores`) under the softmax over
    `temperature`."""
    losses = [
        -np.log(max(float(softmax(found, temperature)[row]), 1e-12))
        for found, row in zip(scores, true_rows, strict=False)
    ]
    return float(np.mean(losses)) if losses else 0.0


def fitted_temperature(scores: Sequence[np.ndarray], true_rows: Sequence[int]) -> float:
    """The temperature whose softmax gives the molecules' true formulas the least log loss: the best of a grid,
    then of a finer grid between its neighbours."""
    if not scores:
        return 1.0
    losses = [true_log_loss(scores, true_rows, temperature) for temperature in TEMPERATURES]
    best = int(np.argmin(losses))
    low, high = TEMPERATURES[max(best - 1, 0)], TEMPERATURES[min(best + 1, len(TEMPERATURES) - 1)]
    finer = np.exp(np.linspace(np.log(low), np.log(high), 41))
    return float(finer[int(np.argmin([true_log_loss(scores, true_rows, temperature) for temperature in finer]))])


def isotonic_points(probabilities: np.ndarray, right: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The isotonic (non-decreasing) fit of `right` (0 or 1) on `probabilities`, by pooling adjacent violators: each
    pooled block as two points, its lowest and highest probability, at the block's share right."""
    order = np.argsort(probabilities, kind="stable")
    x = np.asarray(probabilities, dtype=float)[order]
    y = np.asarray(right, dtype=float)[order]
    # Blocks of (sum of y, count, lowest x, highest x), merged while one's mean falls below the one before.
    blocks: list[list[float]] = []
    for value, label in zip(x, y, strict=True):
        blocks.append([label, 1.0, value, value])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            last = blocks.pop()
            blocks[-1] = [blocks[-1][0] + last[0], blocks[-1][1] + last[1], blocks[-1][2], last[3]]
    points_x: list[float] = []
    points_y: list[float] = []
    for total, count, low, high in blocks:
        share = total / count
        for point in (low, high) if high > low else (low,):
            if points_x and point <= points_x[-1]:
                continue
            points_x.append(float(point))
            points_y.append(float(share))
    return tuple(points_x), tuple(points_y)


def fitted_calibration(scores: Sequence[np.ndarray], true_rows: Sequence[int | None]) -> FormulaCalibration:
    """The temperature, fitted on the molecules whose true formula is a candidate (`true_rows` None where it is not),
    then the isotonic map of every molecule's first formula's probability under it to whether that first is right."""
    with_true = [(found, row) for found, row in zip(scores, true_rows, strict=True) if row is not None]
    temperature = fitted_temperature([found for found, _ in with_true], [row for _, row in with_true])
    firsts, right = [], []
    for found, row in zip(scores, true_rows, strict=True):
        if not len(found):
            continue
        probabilities = softmax(found, temperature)
        first = int(np.argmax(probabilities))
        firsts.append(float(probabilities[first]))
        right.append(row is not None and first == row)
    points_x, points_y = isotonic_points(np.array(firsts), np.array(right, dtype=float))
    return FormulaCalibration(temperature=temperature, points_x=points_x, points_y=points_y)
