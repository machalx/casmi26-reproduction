
import torch
from torch.nn import functional

NEGATIVE = float("-inf")


def group_logits(
    query: torch.Tensor,
    true_vectors: torch.Tensor,
    wrong_vectors: torch.Tensor,
    wrong_kept: torch.Tensor,
    true_codes: torch.Tensor,
    temperature: float,
    leg_terms: torch.Tensor | None = None,
    true_signatures: torch.Tensor | None = None,
    wrong_signatures: torch.Tensor | None = None,
) -> torch.Tensor:
    in_step = query @ true_vectors.T
    itself = torch.eye(len(query), dtype=torch.bool, device=query.device)
    same = (true_codes[:, None] == true_codes[None, :]) & ~itself
    wrong_out = ~wrong_kept
    if true_signatures is not None and wrong_signatures is not None:
        same = same | ((true_signatures[:, None] == true_signatures[None, :]) & ~itself)
        wrong_out = wrong_out | (wrong_signatures == true_signatures[:, None])
    in_step = in_step.masked_fill(same, NEGATIVE) / temperature
    wrong = torch.einsum("rd,rwd->rw", query, wrong_vectors).masked_fill(wrong_out, NEGATIVE) / temperature
    if leg_terms is not None:
        in_step = in_step + torch.diag(leg_terms[:, 0])
        wrong = wrong + leg_terms[:, 1:]
    return torch.cat([in_step, wrong], dim=1)


def identity_loss(
    z: torch.Tensor,
    true_vectors: torch.Tensor,
    wrong_vectors: torch.Tensor,
    wrong_kept: torch.Tensor,
    true_codes: torch.Tensor,
    temperature: float,
    leg_terms: torch.Tensor | None = None,
    true_signatures: torch.Tensor | None = None,
    wrong_signatures: torch.Tensor | None = None,
) -> torch.Tensor:
    """The mean over the rows of minus the log of the true structure's softmax share in its group (with the fragment
    leg's terms and the mask of identical inputs when given)."""
    logits = group_logits(
        z,
        true_vectors,
        wrong_vectors,
        wrong_kept,
        true_codes,
        temperature,
        leg_terms,
        true_signatures,
        wrong_signatures,
    )
    return functional.cross_entropy(logits, torch.arange(len(z), device=z.device))


def identical_inputs(
    wrong_kept: torch.Tensor, true_codes: torch.Tensor, true_signatures: torch.Tensor, wrong_signatures: torch.Tensor
) -> tuple[int, int]:
    """What the mask of identical inputs leaves out of a step's groups: kept wrong structures whose signature is the
    row's true structure's, and pairs of the step's true structures of different structures and one signature (each
    pair counted from both rows)."""
    wrong = int((wrong_kept & (wrong_signatures == true_signatures[:, None])).sum())
    itself = torch.eye(len(true_codes), dtype=torch.bool, device=true_codes.device)
    other = (true_codes[:, None] != true_codes[None, :]) & ~itself
    in_step = int((other & (true_signatures[:, None] == true_signatures[None, :])).sum())
    return wrong, in_step


def cycle_loss(
    z_tilde: torch.Tensor,
    true_vectors: torch.Tensor,
    wrong_vectors: torch.Tensor,
    wrong_kept: torch.Tensor,
    true_codes: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """The identity loss of the readings re-encoded (z~) against the group's z', detached here: the structures are the
    answer, never moved by this term. z~ must come from a fixed E_c (`StructureSide.fixed`)."""
    return identity_loss(z_tilde, true_vectors.detach(), wrong_vectors.detach(), wrong_kept, true_codes, temperature)


def fingerprint_loss(
    logits: torch.Tensor, bits: torch.Tensor, shares: torch.Tensor | None = None, telling_weight: float = 0.0
) -> torch.Tensor:
    """The bits' binary cross-entropy; with `telling_weight` ALPHA above 0, each bit weighted by
    `1 + ALPHA * |y - f|`, with y the true bit and f its formula's share of rows with the bit (`shares`, rows by
    bits; section 1.3); a row of NaN (a formula the shares do not hold) is weighed 1."""
    if telling_weight <= 0 or shares is None:
        return functional.binary_cross_entropy_with_logits(logits, bits)
    weights = 1.0 + telling_weight * torch.nan_to_num((bits - shares).abs(), nan=0.0)
    return functional.binary_cross_entropy_with_logits(logits, bits, weight=weights)


def formula_loss(logits: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """D_f's cross-entropy over each row's candidate formulas (rows, candidates), the true formula first (column 0);
    a slot without a formula is left out."""
    return functional.cross_entropy(
        logits.masked_fill(~kept, NEGATIVE), torch.zeros(len(logits), dtype=torch.long, device=logits.device)
    )


def critic_loss(
    critic_logits_in_step: torch.Tensor,
    critic_logits_wrong: torch.Tensor,
    wrong_kept: torch.Tensor,
    others_kept: torch.Tensor,
) -> torch.Tensor:
    """The critic's softmax over each row's group (section 1.5), its own pair first: `critic_logits_in_step` (rows, 1
    + others) the row's true structure then some of the step's other true structures, `others_kept` (rows, others)
    which of those are another structure; `critic_logits_wrong` (rows, wrong) its wrong structures."""
    in_step = torch.cat(
        [critic_logits_in_step[:, :1], critic_logits_in_step[:, 1:].masked_fill(~others_kept, NEGATIVE)], dim=1
    )
    logits = torch.cat([in_step, critic_logits_wrong.masked_fill(~wrong_kept, NEGATIVE)], dim=1)
    return functional.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))


def structure_round_trip_loss(
    fingerprint_logits: torch.Tensor, bits: torch.Tensor, formula_logits: torch.Tensor, formula_kept: torch.Tensor
) -> torch.Tensor:
    """D_fp and D_f read from z' against the structure's own bits and formula (its formula first among its
    candidates): z' decodes as z does (section 2)."""
    return fingerprint_loss(fingerprint_logits, bits) + formula_loss(formula_logits, formula_kept)
