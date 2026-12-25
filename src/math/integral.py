import numpy as np


def gauss_legendre(e_min, e_F, nz):
    """T = 0: points z and weights dz on the upper semicircle from e_min to e_F."""
    x, w = np.polynomial.legendre.leggauss(nz)
    angle = np.pi * (1 - x) / 2                            # pi -> 0
    radius = (e_F - e_min) / 2
    arc = radius * np.exp(1j * angle)
    return (e_min + e_F) / 2 + arc, -1j * arc * np.pi / 2 * w


def laplace(kT, e_max, nt):
    """T > 0: imaginary times tau and weights dtau, for metals and insulators."""
    x, w = np.polynomial.legendre.leggauss(nt)
    r = np.log1p(e_max / kT) / 2
    s = np.exp(r * (x + 1))                                # 1 -> 1 + e_max / kT
    return (s - 1) / (2 * e_max), r * s * w / e_max


def laplace_factors(e, tau, kT):
    """Return empty = exp(-tau e) (1 - f(e)) and filled = exp(tau e) f(e)."""
    empty = np.exp(-tau * e - np.logaddexp(0, -e / kT))
    filled = np.exp(tau * e - np.logaddexp(0, e / kT))
    return empty, filled
