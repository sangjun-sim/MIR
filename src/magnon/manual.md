# Manual for Magnon band

From linear spin-wave energies from the $J_{ij}$ of `src.mft.run`, for collinear and noncollinear magnetic order, MIR reads `j.csv`, calculates the energies along a path in $\mathbf k$ and plots the band.

$$
E=\sum_{\langle ij\rangle}\mathbf S_i\cdot J_{ij}\cdot\mathbf S_j
$$

Every pair is counted once, $J_{ij}>0$ is antiferromagnetic, and $|\mathbf S_i|$ is half the calculated moment in $\mu_B$. $J_{ij}$ is the $3\times3$ tensor of `j.csv`, so with `"soc": true` the DMI and the anisotropic exchange are included. For a ferromagnet with one magnetic atom per cell and isotropic $J_{ij}$ the result is:

$$
\hbar\omega(\mathbf k)=|\mathbf S|\sum_{\mathbf R\neq0}J(\mathbf R)\left[\cos(\mathbf k\cdot\mathbf R)-1\right]
$$

## 1. Calculate the exchange

```bash
python3 -m src.mft.run mft.json
```

This writes `j.csv` next to `mft.json`. The magnon step reads the structure and the spins from `mft.json` and the Wannier90 files again, so keep them all in place. If you change `mft.json`, run this step again.

## 2. Write `magnon.json`

Put it in the same folder as `mft.json` and `j.csv`:

```json
{
  "path": [
    ["Γ", [0, 0, 0]],
    ["L", [0.5, 0, 0]],
    null,
    ["Z", [0.5, 0.5, 0.5]],
    ["Γ", [0, 0, 0]]
  ],
  "energy": [0, 100]
}
```


| key          | meaning                                                                              | default              |
| ------------ | ------------------------------------------------------------------------------------ | -------------------- |
| `path`       | corners as `[label, [k1, k2, k3]]`; `null` between two corners breaks the path there | required             |
| `energy`     | `[lowest, highest]` of the plot in meV                                               | whole band           |
| `figsize`    | `[width, height]` in inches                                                          | `[9, 6]`             |
| `fontsize`   | font size in points                                                                  | `20`                 |
| `linewidth`  | width of the band lines in points                                                    | `2`                  |
| `xlabel`     | label of the horizontal axis                                                         | none                 |
| `ylabel`     | label of the vertical axis                                                           | `"Energy (meV)"`     |
| `legend`     | text of the legend                                                                   | no legend            |
| `output`     | name of the figure; the extension sets the format (`.png`, `.pdf`, ...)              | `"magnon.png"`       |
| `couplings`  | file with $J_{ij}$                                                                   | `"j.csv"`            |
| `convention` | `[prefactor, count, spin]` of `couplings`: the factor before the sum with its sign; 1 for a sum over $\langle ij\rangle$, 2 for $i\neq j$; $\lvert\mathbf S_i\rvert$ as a number (1 for unit vectors), `"moment"` ($\mu_B$) or `"moment/2"`. Always give it with a `couplings` in another convention | `[1, 1, "moment/2"]` |


The $\mathbf k$ points are in units of the reciprocal lattice vectors of the cell in the `.win` file. For an antiferromagnet this is the magnetic cell, so the labels of the chemical cell do not apply directly.

## 3. Plot the band

```bash
python3 -m src.magnon.band magnon.json
```

This writes, next to `magnon.json`,


| file         | content                                                                                                       |
| ------------ | ------------------------------------------------------------------------------------------------------------- |
| `magnon.png` | the band                                                                                                      |
| `magnon.csv` | `kx, ky, kz, E1, E2, ...`: $\mathbf k$ in units of the reciprocal lattice vectors, energies in meV, ascending |


There is one mode per magnetic atom in the cell, and 50 steps between two corners. With another `output`, both files take its name. Existing files are overwritten.

`examples/NiO` and `examples/Fe` have a complete `magnon.json`.

## Limits

- `WARNING: the magnetic order is not a minimum of the energy at ...`: the calculated $J_{ij}$ do not support the magnetic order at these $\mathbf k$. They are `nan` in the `.csv` and gaps in the plot.

- No single-ion anisotropy, so a gap can come only from the anisotropic part of $J_{ij}$.
- $|\mathbf S_i|$ is always the calculated one, also with $J_{ij}$ from a paper. For the same bond energy $J_{ij}|\mathbf S_i||\mathbf S_j|$ the magnon energy goes as $1/|\mathbf S_i|$, so a paper that uses a nominal spin such as $S=1$ gets a different band width.