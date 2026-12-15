"""CASMI fit pubchem vote."""

import hashlib


SHARES = {"references": 0.20, "database": 0.17, "pubchem": 0.10, "nowhere": 0.53}
# `t1-own` read by the cells' fold models (`cli.selector_rank_correction train --own`): class 1 without mirror copies.
OWN_PANEL = "t1-own-oof"


def partition(mid: str) -> int:
    return int.from_bytes(hashlib.sha256(f"pubchem-vote-v1:{mid}".encode()).digest(), "big")
