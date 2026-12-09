import numpy as np

ATOL = 1e-6

# ----------------------------------------------------------------------------
# Small helpers for space-group arithmetic
# ----------------------------------------------------------------------------
def _frac(x):
    return x - np.rint(x)


def _compose(op1, op2):
    """{R1|t1}{R2|t2} = {R1 R2 | R1 t2 + t1}."""
    (r1, t1), (r2, t2) = op1, op2
    return r1 @ r2, r1 @ t2 + t1


def _inverse(op):
    r, t = op
    ri = np.rint(np.linalg.inv(r)).astype(int)
    return ri, -ri @ t


def _locate(op, rotations, translations, indices):
    """Find idx in `indices` and integer L with op = {E|L}{R_idx|t_idx}."""
    r, t = op

    for idx in indices:
        if np.array_equal(r, rotations[idx]):
            d = t - translations[idx]
            if np.allclose(_frac(d), 0, atol=ATOL):
                return idx, np.rint(d)

    raise RuntimeError("operation not found in group: closure failure")


def _phase(k, L):
    return np.exp(-2j * np.pi * np.dot(k, L))
