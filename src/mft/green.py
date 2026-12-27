import numpy as np


def solve_bands(H_R, R, kpts, basis):
    """Return enk[k, n] and psi[k, n, i, m, s]."""
    i, m, s = np.array(basis).T
    phase = np.exp(2j * np.pi * kpts @ R.T)                # [k, R]
    H_k = np.tensordot(phase, H_R, axes=1)                 # [k, row, row']

    enk, vectors = np.linalg.eigh(H_k)                     # vectors[k, row, n]
    psi = np.zeros((*enk.shape, i.max() + 1, m.max() + 1, 2), complex)
    psi[:, :, i, m, s] = vectors.swapaxes(1, 2)

    return enk, psi


def Gkz(enk, psi, z):
    """Return G[k, i, m, s, j, m', s'] at energy z: the sum over n."""
    nk, nband, *ims = psi.shape
    psi = psi.reshape(nk, nband, -1)                       # [k, n, (i, m, s)]
    weighted = psi / (z - enk)[:, :, None]
    G = weighted.swapaxes(1, 2) @ psi.conj()               # [k, (i, m, s), (j, m', s')]
    return G.reshape(nk, *ims, *ims)


def Gij(Gk, kpts, cells):
    """Return the sum of Gk = Gkz(enk, psi, z) over k."""
    kmesh = np.array([len(np.unique(k)) for k in kpts.T])
    G = np.fft.fftn(Gk.reshape(*kmesh, *Gk.shape[1:]), axes=(0, 1, 2))   # every cell of the mesh at once
    return G[tuple((cells % kmesh).T)] / len(kpts)
