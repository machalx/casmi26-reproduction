"""CASMI astra challengers."""

# The deliberately aggressive weighting is a negative control. The primary fit
# uses one vote per row on the same roster, excluding t1 (a repeat of t1-own).
MIX = {
    "t1-own": 0.28,
    "t2-coconut": 0.05,
    "t2-far-pubchem": 0.05,
    "s-public.database": 0.025,
    "s-public.pubchem": 0.025,
    "s-timstof-fit.database": 0.025,
    "s-timstof-fit.pubchem": 0.025,
    "t3-far": 0.52 / 3,
    "s-public.nowhere": 0.52 / 3,
    "s-timstof-fit.nowhere": 0.52 / 3,
}
