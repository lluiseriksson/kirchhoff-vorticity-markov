"""Generate publication-quality vector figures for Track G (Kirchhoff Vorticity & Non-Reversible Markov Chains)."""

from __future__ import annotations

import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from verify_kirchhoff_vorticity import build_reversible_chain, cycle_circulation_matrices

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.8,
    }
)


def make_fig1_collapse_vs_floors() -> None:
    """Fig 1: Factor-critical global collapse (C_5, K_5) vs Pfaffian/bipartite/non-FC variance floors (K_4, K_{2,5}+e, Q_3, Petersen)."""
    graphs = [
        (r"$C_5$ (factor-critical, $n=5$)", nx.cycle_graph(5), "#1b7837", "-"),
        (r"$K_5$ (factor-critical, $n=5$)", nx.complete_graph(5), "#00441b", "--"),
        (r"$K_4$ (even, $n=4$, $\nu_{\mathrm{circ}}=1$)", nx.complete_graph(4), "#b2182b", "-"),
        (r"$K_{2,5}+e$ (odd non-FC, $n=7$, $\nu_{\mathrm{circ}}=4$)", nx.Graph([(0, 1)] + [(i, j) for i in range(2) for j in range(2, 7)]), "#d6604d", "-."),
        (r"$Q_3$ (bipartite, $n=8$, $\nu_{\mathrm{circ}}=1$)", nx.hypercube_graph(3), "#2166ac", "-"),
        (r"Petersen (even, $n=10$, $\nu_{\mathrm{circ}}=1$)", nx.petersen_graph(), "#762a83", ":"),
    ]
    gammas = np.logspace(-2, 3, 180)
    rng = np.random.default_rng(2026)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)

    for label, G, col, ls in graphs:
        _, _, pi, L, _, U, S, evals = build_reversible_chain(G)
        _, mats = cycle_circulation_matrices(G)
        c = rng.normal(size=len(mats))
        J = sum(ci * M for ci, M in zip(c, mats))
        # Normalize ||Omega||_2 = 1 for clean comparison
        Dpi_mhalf = np.diag(1.0 / np.sqrt(pi))
        Om = U.T @ (Dpi_mhalf @ J @ Dpi_mhalf) @ U
        Om = Om / np.linalg.norm(Om, 2)
        S_inv = np.linalg.inv(S)
        M_quad = Om.T @ S_inv @ Om
        V_rev = 2.0 / np.min(np.linalg.eigvalsh(S))
        ratios = []
        vals = []
        for g in gammas:
            V_g = 2.0 / np.min(np.linalg.eigvalsh(S + (g ** 2) * M_quad))
            vals.append(V_g)
            ratios.append(V_g / V_rev)
        ax1.loglog(gammas, ratios, label=label, color=col, linestyle=ls)

    ax1.set_xlabel(r"Vorticity strength $\gamma$ (normalized $\|\Omega\|_2=1$)")
    ax1.set_ylabel(r"Normalized worst-case variance $V^*(L+\gamma D_\pi^{-1}J)/V^*(L)$")
    ax1.set_title(r"(a) Factor-Critical Collapse ($O(\gamma^{-2})$) vs. Floors")
    ax1.set_ylim(1e-7, 2.0)
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): Comparison of Tutte 2*nu(G), Block-Tutte UB, and exact rho_circ(G) across canonical obstructions
    names = [r"$K_5$", r"$K_4$", r"$G_8$", r"$G_8'$", r"$K_4\mathrm{-}K_4\mathrm{-}K_4$", r"$\mathrm{ring}(2K_{2,3})$", r"$\mathrm{ring}(3C_4^{\mathrm{opp}})$", r"$3C_4^{\mathrm{opp}}+2$"]
    tutte_vals = [4, 4, 8, 8, 8, 8, 12, 12]
    bt_vals = [4, 2, 6, 6, 6, 6, 10, 10]
    rc_vals = [4, 2, 4, 4, 6, 4, 8, 8]

    x = np.arange(len(names))
    w = 0.25
    ax2.bar(x - w, tutte_vals, width=w, label=r"Unconstrained Tutte $2\nu(G)$", color="#bdbdbd", edgecolor="#444444", linewidth=0.6)
    ax2.bar(x, bt_vals, width=w, label="Block\u2013Tutte bound " + r"$\sum 2\min_v\nu(B-v)$", color="#4393c3", edgecolor="#1b4f72", linewidth=0.6)
    ax2.bar(x + w, rc_vals, width=w, label=r"Exact Kirchhoff rank $\rho_{\mathrm{circ}}(G)$", color="#b2182b", edgecolor="#67001f", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=22, ha="right", fontsize=8.0)
    ax2.set_ylabel("Maximum skew-symmetric rank")
    ax2.set_title("(b) Kirchhoff Rank Hierarchy & Strict Separations")
    ax2.set_ylim(0, 14.5)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(FIG_DIR / "fig1_collapse_and_ranks.pdf", bbox_inches="tight")
    fig.savefig(RES_DIR / "fig1_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_fig2_cycles_and_bottleneck() -> None:
    """Fig 2: Exact Chebyshev trace on C_n and spectral-gap vs variance decoupling on bottleneck cycle C_10(delta)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)

    # Panel (a): Normalized total asymptotic variance Tr(Sigma(Q_gamma))/Tr(Sigma(L)) on C_n
    gammas = np.linspace(0.005, 1.0, 250)
    for n, col, ls in [(6, "#2166ac", ":"), (12, "#4393c3", "-."), (25, "#d6604d", "--"), (60, "#b2182b", "-")]:
        tr_rev = (n ** 2 - 1) / 6.0
        vals = []
        for g in gammas:
            if g >= 1.0 - 1e-12:
                tr = (n - 1) / 2.0
            else:
                r = ((1.0 - g) / (1.0 + g)) ** n
                tr = (n / (2.0 * g)) * (1.0 + r) / (1.0 - r) - 1.0 / (2.0 * g ** 2)
            vals.append(tr / tr_rev)
        ax1.semilogy(gammas, vals, label=fr"$C_{{{n}}}$ (floor $3/(n+1)={3/(n+1):.3f}$)", color=col, linestyle=ls)

    ax1.set_xlabel(r"Markov-admissible vorticity $\gamma \in [0, 1]$")
    ax1.set_ylabel(r"Normalized total variance $\operatorname{Tr}(\Sigma(Q_\gamma))/\operatorname{Tr}(\Sigma(L))$")
    ax1.set_title(r"(a) Exact Chebyshev Trace Collapse on $C_n$")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.02, 1.3)
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (b): Bottleneck cycle C_10(delta): variance speedup vs spectral gap gain
    n = 10
    deltas = np.linspace(0.005, 1.0, 160)
    var_speedups = []
    gap_ratios = []
    for delta in deltas:
        W = np.zeros((n, n))
        for i in range(n - 1):
            W[i, i + 1] = W[i + 1, i] = 1.0
        W[0, n - 1] = W[n - 1, 0] = delta
        negL = np.diag(W.sum(axis=1)) - W
        J = np.zeros((n, n))
        for i in range(n):
            J[i, (i + 1) % n] = delta
            J[(i + 1) % n, i] = -delta
        evals, evecs = np.linalg.eigh(negL)
        U = evecs[:, 1:]
        S = U.T @ negL @ U
        Om = U.T @ J @ U
        S_eff = S + Om.T @ np.linalg.inv(S) @ Om
        V_rev = 2.0 / np.min(np.linalg.eigvalsh(S))
        V_nr = 2.0 / np.min(np.linalg.eigvalsh(S_eff))
        gap_rev = np.min(np.linalg.eigvalsh(S))
        gap_nr = np.min(np.real(np.linalg.eigvals(S + Om)))
        var_speedups.append(V_rev / V_nr)
        gap_ratios.append(gap_nr / gap_rev)

    l1, = ax2.plot(deltas, var_speedups, color="#b2182b", label=r"Variance speedup $V^*(L)/V^*(Q_{\delta})$")
    ax2.set_xlabel(r"Bottleneck edge conductance $\delta \in (0, 1]$ on $C_{10}(\delta)$")
    ax2.set_ylabel(r"Worst-case variance speedup $V^*(L)/V^*(Q_\delta)$", color="#b2182b")
    ax2.tick_params(axis="y", labelcolor="#b2182b")
    ax2.set_ylim(0.5, 11.5)
    ax2.grid(True, ls=":", alpha=0.45)

    ax2b = ax2.twinx()
    l2, = ax2b.plot(deltas, gap_ratios, color="#2166ac", linestyle="--", label=r"Spectral gap ratio $\gamma(Q_\delta)/\gamma(L)$")
    ax2b.set_ylabel(r"Spectral gap ratio $\gamma(Q_\delta)/\gamma(L)$", color="#2166ac")
    ax2b.tick_params(axis="y", labelcolor="#2166ac")
    ax2b.set_ylim(0.95, 1.75)

    ax2.set_title(r"(b) Spectral-Gap vs. Variance Decoupling on $C_{10}(\delta)$")
    lines = [l1, l2]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper center", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(FIG_DIR / "fig2_cycles_bottleneck.pdf", bbox_inches="tight")
    fig.savefig(RES_DIR / "fig2_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_collapse_vs_floors()
    make_fig2_cycles_and_bottleneck()
    print("FIGURES_OK")
