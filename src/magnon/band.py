import csv
import itertools
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.magnon.lswt import magnon_energies, read_couplings
from src.postprocess.convention import MIR, Convention


def k_path(path, lattice):
    """Return the points [k, 3], the distances along the path of every unbroken piece, and the ticks and labels."""
    points = 50                                            # between two corners
    t = np.arange(points)[:, None] / points
    kpts, pieces, ticks, labels, end = [], [], [], [], 0             # pieces: distances

    for connected, piece in itertools.groupby(path, key=bool):
        if not connected:
            continue
        names, corners = zip(*piece)
        corners = np.array(corners, float)
        k = np.vstack([a + t * (b - a) for a, b in zip(corners[:-1], corners[1:])] + [corners[-1:]])
        steps = np.linalg.norm(np.diff(k, axis=0) @ np.linalg.inv(lattice).T, axis=1)
        x = end + np.concatenate([[0], np.cumsum(steps)])
        if pieces:                                         # both sides of the break share one tick
            labels[-1] += f"|{names[0]}"
            names = names[1:]
        ticks += list(x[::points][-len(names):])
        labels += names
        kpts.append(k)
        pieces.append(x)
        end = x[-1]

    return np.vstack(kpts), pieces, ticks, labels


def draw_path(file, pieces, ticks, labels, values, ylim, figsize, fontsize, linewidth, xlabel, ylabel, legend):
    """Draw values[k, n] at the points of k_path."""
    plt.rcParams.update({"font.size": fontsize})
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    for corner in ticks:
        ax.axvline(corner, color="gray", lw=1)
    for x, y in zip(pieces, np.split(values, np.cumsum([len(x) for x in pieces])[:-1])):
        lines = ax.plot(x, y, color="black", lw=linewidth)
    ax.set_xticks(ticks, labels)
    ax.set(xlim=(0, pieces[-1][-1]), ylim=ylim, xlabel=xlabel, ylabel=ylabel)
    if legend:
        ax.legend(lines[:1], [legend])
    fig.savefig(file, dpi=300, transparent=True)


def plot_band(folder, path, energy=None, figsize=(9, 6), fontsize=20, linewidth=2, xlabel=None,
              ylabel="Energy (meV)", legend=None, output="magnon.png", couplings="j.csv", convention=None):
    """Write the magnon band along path to output, and its numbers to the .csv of the same name, in folder."""
    folder = Path(folder)
    J, S, positions, lattice = read_couplings(folder / "mft.json", couplings,
                                              Convention(*convention) if convention else MIR)
    kpts, pieces, ticks, labels = k_path(path, lattice)
    energies = magnon_energies(J, S, positions, kpts)
    with open((folder / output).with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["kx", "ky", "kz", *(f"E{m + 1}" for m in range(energies.shape[1]))],
                                 *np.hstack([kpts, energies])])

    draw_path(folder / output, pieces, ticks, labels, energies, energy, figsize, fontsize, linewidth, xlabel, ylabel,
              legend)


def main(path):
    """path is a JSON file with the arguments of plot_band except folder, which is the folder of the file."""
    plot_band(Path(path).parent, **json.loads(Path(path).read_text()))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -m src.magnon.band magnon.json")
    main(sys.argv[1])
