"""Independent check: FM Heisenberg LSWT (one magnon branch per magnetic site) with
random distance-dependent J. Degeneracy at k must equal the corep dims predicted by little_coreps.
Distance-dependent J respects every isometry of the magnetic sublattice, hence all of H."""
import numpy as np

def fm_bands(lattice, tau, k, rng, rcut=2.2, scale=None):
    tau = np.asarray(tau); n = len(tau)
    cart = lambda f: f @ lattice
    shells = {}
    H = np.zeros((n, n), complex); onsite = np.zeros(n)
    R = range(-3, 4)
    for i in range(n):
        for j in range(n):
            for L in [(a, b, c) for a in R for b in R for c in R]:
                d = np.linalg.norm(cart(tau[j] + np.array(L) - tau[i]))
                if d < 1e-8 or d > rcut * (scale or 1):
                    continue
                key = round(d, 6)
                if key not in shells:
                    shells[key] = rng.normal()
                J = shells[key]
                H[i, j] -= J * np.exp(2j * np.pi * np.dot(k, tau[j] + np.array(L) - tau[i]))
                onsite[i] += J
    H += np.diag(onsite)
    assert np.allclose(H, H.conj().T)
    return np.linalg.eigvalsh(H)

def degeneracies(e, tol=1e-8):
    out, cur = [], 1
    for a, b in zip(e[:-1], e[1:]):
        if abs(b - a) < tol: cur += 1
        else: out.append(cur); cur = 1
    return out + [cur]
