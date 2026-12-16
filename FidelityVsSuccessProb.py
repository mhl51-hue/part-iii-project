

import numpy as np
import matplotlib.pyplot as plt

from ComparingSamplingFig import series_pauli, series_fermionic, L, U, exact_S, n_runs, p_lim


def plot_p_vs_fidelity(series, title, filename):
    fig, ax = plt.subplots()

    for label, F_curve, p_curve, colour, linestyle in series:
        ax.plot(1 - np.asarray(F_curve), p_curve, ls=linestyle, color=colour, ms=3, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis() # higher fidelity to the right

    # label the x axis with fidelity values directly
    F_ticks = [0.5, 0.9, 0.99, 0.999]
    ax.set_xticks([1 - F for F in F_ticks])
    ax.set_xticklabels([str(F) for F in F_ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())

    ax.set_ylim(*p_lim)
    ax.set_xlabel("fidelity with true ground state")
    ax.set_ylabel(r"$p_{\rm succ}$")
    ax.legend(fontsize=7, loc="lower left")

    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)


if __name__ == "__main__":
    S_label = "E0" if exact_S else "HF"

    plot_p_vs_fidelity(series_fermionic,
                       title=f"wall-Chebyshev, L = {L}, U = {U}, S = {S_label}, fermionic sampling vs full H, "
                             f"{n_runs} runs",
                       filename="FidelityVsP_fermionic.png")

    plot_p_vs_fidelity(series_pauli,
                       title=f"wall-Chebyshev, L = {L}, U = {U}, S = {S_label}, Pauli sampling vs full H, "
                             f"{n_runs} runs",
                       filename="FidelityVsP_pauli.png")
