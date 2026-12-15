
import numpy as np
import torch


def rival_rate(scores: np.ndarray) -> float | None:
    """`scores[0]` the true structure's, the rest its rivals' (NaN: none): the rival rate; None without a rival."""
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores[0]):
        return None
    rivals = scores[1:][np.isfinite(scores[1:])]
    if not len(rivals):
        return None
    return float(((scores[0] > rivals) + 0.5 * (scores[0] == rivals)).mean())


def masked_rival_rates(scores: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """Each row's rival rate: `scores` (rows, 1 + rivals) the true structure first, `kept` (rows, rivals) which rivals
    there are. NaN for a row without a rival."""
    true, others = scores[:, :1], scores[:, 1:]
    below = ((true > others).float() + 0.5 * (true == others).float()) * kept
    return below.sum(dim=1) / kept.sum(dim=1).clamp_min(1) + torch.where(kept.any(dim=1), 0.0, float("nan"))


def masked_group_losses(logits: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    rivals = logits[:, 1:].masked_fill(~kept, float("-inf"))
    losses = torch.logsumexp(torch.cat([logits[:, :1], rivals], dim=1), dim=1) - logits[:, 0]
    return losses + torch.where(kept.any(dim=1), 0.0, float("nan"))


def separating_bit_rate(prediction: np.ndarray, true_bits: np.ndarray, rival_bits: np.ndarray) -> float | None:
    """The separating-bit rate of `prediction` (a probability a bit) against each row of `rival_bits`; None when no
    rival differs from the true structure both ways."""
    rates = []
    for bits in rival_bits:
        only_true, only_rival = prediction[true_bits & ~bits], prediction[bits & ~true_bits]
        if not len(only_true) or not len(only_rival):
            continue
        a, b = only_true[:, None], only_rival[None, :]
        rates.append(float(((a > b) + 0.5 * (a == b)).mean()))
    return float(np.mean(rates)) if rates else None


def kind_auc(scores: np.ndarray, is_kind: np.ndarray) -> tuple[float | None, int]:
    """The AUC with which `scores` put the candidates of a kind (`is_kind`) above the others, a tie a half, and the
    number of pairs; None without a pair. Example: kind scores (0.9, 0.2), others (0.5,): pairs 1 and 0, AUC 0.5."""
    scores, is_kind = np.asarray(scores, dtype=np.float64), np.asarray(is_kind, dtype=bool)
    ours, theirs = scores[is_kind], scores[~is_kind]
    if not len(ours) or not len(theirs):
        return None, 0
    a, b = ours[:, None], theirs[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean()), len(ours) * len(theirs)


def pooled_auc(parts: list[tuple[float | None, int]]) -> float | None:
    """AUCs of several molecules or bands, weighted by their pairs."""
    weighted = [(auc, pairs) for auc, pairs in parts if auc is not None and pairs]
    total = sum(pairs for _, pairs in weighted)
    return sum(auc * pairs for auc, pairs in weighted) / total if total else None


def _ranks(values: np.ndarray) -> np.ndarray:
    """Each value's rank, ties sharing their mean rank. Example: (0.2, 0.9, 0.2) gives (0.5, 2.0, 0.5)."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    for value in np.unique(values):
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def score_agreement(first: np.ndarray, second: np.ndarray) -> float | None:
    """The rank correlation (Spearman's) of two scores over the candidates both score; None with fewer than three such
    candidates or when either score is the same for all. Example: (1, 2, 3) and (10, 30, 20) agree at 0.5."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    both = np.isfinite(first) & np.isfinite(second)
    if both.sum() < 3:
        return None
    a, b = _ranks(first[both]), _ranks(second[both])
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])
