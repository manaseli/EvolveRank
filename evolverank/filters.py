"""Optional position filter.

Keeps only variants whose mutated positions all lie within a user-supplied set
of integer positions (e.g. ``S16A_T30A`` -> ``{16, 30}``); variants without
numeric positions (e.g. ``WT``) are excluded.
"""

import re


def extract_positions(variant):
    """Every mutated position in a variant name, e.g. 'S16A_T30A' -> [16, 30]."""
    return [int(p) for p in re.findall(r"\d+", str(variant))]


def all_positions_in(variant, allowed):
    """True iff the variant has >=1 position and all of them are in ``allowed``."""
    pos = extract_positions(variant)
    return bool(pos) and all(p in allowed for p in pos)


def keep_positions(df, allowed):
    """Subset ``df`` (indexed by variant) to rows whose positions are all allowed."""
    allowed = set(allowed)
    mask = df.index.to_series().apply(lambda v: all_positions_in(v, allowed))
    return df[mask]


def load_positions(path):
    """Read a set of integer positions from a file (any integers in the text)."""
    with open(path) as fh:
        text = fh.read()
    return set(int(p) for p in re.findall(r"\d+", text))
