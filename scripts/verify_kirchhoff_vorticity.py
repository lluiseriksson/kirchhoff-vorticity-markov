"""High-precision numerical and combinatorial verification suite for:
The Vorticity-Immune Subspace, Kirchhoff Circulation Rank, and Exact
Topological Obstructions to Non-Reversible Acceleration of Finite Markov Chains.
"""

from __future__ import annotations

import json
import math
import pathlib
from typing import Dict, List, Tuple

import mpmath as mp
import networkx as nx
import numpy as np
from scipy.linalg import null_space

mp.mp.dps = 50


def cycle_circulation_matrices(G: nx.Graph) -> Tuple[List, List[np.ndarray]]:
    """Return node list and basis of skew-symmetric Kirchhoff circulation matrices J in Z_1(G)."""
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    basis = nx.cycle_basis(G)
    mats = []
    for cyc in basis:
        J = np.zeros((n, n), dtype=float)
        k = len(cyc)
        for r in range(k):
            u, v = idx[cyc[r]], idx[cyc[(r + 1) % k]]
            J[u, v] += 1.0
            J[v, u] -= 1.0
        mats.append(J)
    return nodes, mats


def vorticity_immune_dimension(G: nx.Graph) -> int:
    """Exact dimension of I(G) = intersection_{J in Z_1(G)} ker(J)."""
    nodes, mats = cycle_circulation_matrices(G)
    n = len(nodes)
    if not mats:
        return n
    M = np.vstack(mats)
    ns = null_space(M, rcond=1e-10)
    return int(ns.shape[1])


def predicted_immune_dimension(G: nx.Graph) -> Tuple[int, int, int, int]:
    """Return (c(G) + b_bridge(G) + b_bip(G), c(G), b_bridge(G), b_bip(G))."""
    comp = nx.number_connected_components(G)
    bridges = 0
    bip_blocks = 0
    for b in nx.biconnected_components(G):
        if len(b) == 2:
            bridges += 1
        elif len(b) >= 3:
            if nx.is_bipartite(G.subgraph(b)):
                bip_blocks += 1
    return comp + bridges + bip_blocks, comp, bridges, bip_blocks


def generic_circulation_rank(G: nx.Graph, trials: int = 8, seed: int = 2026) -> int:
    """Compute generic rank max_{J in Z_1(G)} rank(J) via independent random linear combinations."""
    _, mats = cycle_circulation_matrices(G)
    if not mats:
        return 0
    rng = np.random.default_rng(seed)
    best = 0
    for _ in range(trials):
        c = rng.normal(size=len(mats))
        J = sum(ci * M for ci, M in zip(c, mats))
        best = max(best, int(np.linalg.matrix_rank(J, tol=1e-9)))
    return best


def block_tutte_upper_bound(G: nx.Graph) -> int:
    """Compute sum_{B in B(G), |B|>=3} 2 * min_{v in B} nu(B - v)."""
    total = 0
    for b in nx.biconnected_components(G):
        if len(b) < 3:
            continue
        sub = G.subgraph(b)
        m = min(len(nx.max_weight_matching(sub.subgraph(b - {v}), maxcardinality=True)) for v in b)
        total += 2 * m
    return total


def is_factor_critical(G: nx.Graph) -> bool:
    """Return True iff G is connected, odd order, and G - v has a perfect matching for every v."""
    n = G.number_of_nodes()
    if n == 1:
        return True
    if n % 2 == 0 or not nx.is_connected(G):
        return False
    nodes = set(G.nodes())
    for v in nodes:
        m = len(nx.max_weight_matching(G.subgraph(nodes - {v}), maxcardinality=True))
        if 2 * m != n - 1:
            return False
    return True


def build_reversible_chain(G: nx.Graph, weights: Dict[Tuple, float] | None = None, pi: np.ndarray | None = None):
    """Build reversible generator L, stationary measure pi, symmetric operator S, and basis U of sqrt(pi)^perp."""
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    W = np.zeros((n, n), dtype=float)
    for u, v in G.edges():
        w = 1.0 if weights is None else float(weights.get((u, v), weights.get((v, u), 1.0)))
        W[idx[u], idx[v]] = w
        W[idx[v], idx[u]] = w
    if pi is None:
        pi = np.ones(n, dtype=float) / n
    else:
        pi = np.asarray(pi, dtype=float)
        pi = pi / pi.sum()
    Dw = np.diag(W.sum(axis=1))
    Dpi_inv = np.diag(1.0 / pi)
    L = Dpi_inv @ (W - Dw)
    Dpi_half = np.diag(np.sqrt(pi))
    Dpi_mhalf = np.diag(1.0 / np.sqrt(pi))
    S_full = Dpi_mhalf @ (Dw - W) @ Dpi_mhalf
    evals, evecs = np.linalg.eigh(S_full)
    # Remove the simple 0 eigenvalue corresponding to sqrt(pi)
    U = evecs[:, 1:]
    S = U.T @ S_full @ U
    return nodes, W, pi, L, S_full, U, S, evals


def asymptotic_variance(L: np.ndarray, pi: np.ndarray, J: np.ndarray, f: np.ndarray) -> float:
    """Exact asymptotic variance sigma^2(f, L + D_pi^{-1} J) = 2 <f, (-Q)^+ f>_pi."""
    Q = L + np.diag(1.0 / pi) @ J
    f0 = f - float(np.dot(pi, f))
    # Solve (-Q) v = f0 with <pi, v> = 0
    n = len(pi)
    A = np.vstack([-Q, pi[None, :]])
    b = np.concatenate([f0, [0.0]])
    v, *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(2.0 * np.dot(pi * f0, v))


def verify_theorem1_schur_and_shorted_limit() -> dict:
    """Verify Theorem 1: Schur complement identity, holding-time decomposition, and gamma->inf shorted limit."""
    rng = np.random.default_rng(101)
    max_schur_err = 0.0
    max_hold_err = 0.0
    max_limit_err = 0.0

    for trial in range(25):
        n = int(rng.integers(5, 11))
        while True:
            G = nx.erdos_renyi_graph(n, 0.45, seed=int(rng.integers(0, 10**6)))
            if nx.is_connected(G) and len(nx.cycle_basis(G)) >= 2:
                break
        weights = {e: float(rng.uniform(0.5, 2.5)) for e in G.edges()}
        pi = rng.dirichlet(np.ones(n) * 2.0)
        nodes, W, pi, L, S_full, U, S, _ = build_reversible_chain(G, weights, pi)
        _, mats = cycle_circulation_matrices(G)
        # Build Markov-admissible circulation J (|J_ij| <= W_ij)
        J_raw = sum(float(rng.normal()) * M for M in mats)
        scale = max(abs(J_raw[i, j]) / W[i, j] for i in range(n) for j in range(n) if W[i, j] > 0)
        J = (0.7 / max(scale, 1e-12)) * J_raw

        Dpi_mhalf = np.diag(1.0 / np.sqrt(pi))
        Om = U.T @ (Dpi_mhalf @ J @ Dpi_mhalf) @ U
        S_eff = S + Om.T @ np.linalg.inv(S) @ Om
        Sigma_schur = 2.0 * np.linalg.inv(S_eff)

        # Compare against direct (-Q)^{-1}
        Q = L + np.diag(1.0 / pi) @ J
        q_rates = -np.diag(Q)
        P_jump = np.diag(1.0 / q_rates) @ (Q + np.diag(q_rates))
        for _ in range(4):
            f = rng.normal(size=n)
            f = f - float(np.dot(pi, f))
            v_direct = asymptotic_variance(L, pi, J, f)
            f_tilde = U.T @ (np.sqrt(pi) * f)
            v_schur = float(f_tilde @ (Sigma_schur @ f_tilde))
            max_schur_err = max(max_schur_err, abs(v_direct - v_schur) / max(abs(v_direct), 1e-12))

            # Holding-time + jump-variance decomposition
            A = np.vstack([-Q, pi[None, :]])
            v_sol, *_ = np.linalg.lstsq(A, np.concatenate([f, [0.0]]), rcond=None)
            hold = float(np.sum((pi / q_rates) * (f ** 2)))
            Pv = P_jump @ v_sol
            Pv2 = P_jump @ (v_sol ** 2)
            jump_var = float(np.sum(pi * q_rates * (Pv2 - Pv ** 2)))
            max_hold_err = max(max_hold_err, abs(v_direct - (hold + jump_var)) / max(abs(v_direct), 1e-12))

        # Test shorted limit as gamma -> inf for single basis cycle J_0
        J0 = mats[0]
        K_ns = null_space(J0, rcond=1e-10)
        # E-orthogonal projection onto ker(J0)/span(1)
        # In L_0^2(pi) coordinates (basis U): subspace K_tilde = U^T D_pi^{1/2} ker(J0)
        K_tilde_raw = U.T @ (np.sqrt(pi)[:, None] * K_ns)
        # Orthonormal basis of K_tilde
        u_k, s_k, _ = np.linalg.svd(K_tilde_raw, full_matrices=False)
        K_basis = u_k[:, s_k > 1e-10]
        f = rng.normal(size=n)
        f = f - float(np.dot(pi, f))
        f_tilde = U.T @ (np.sqrt(pi) * f)
        if K_basis.shape[1] > 0:
            S_K = K_basis.T @ S @ K_basis
            lim_exact = float(2.0 * (f_tilde @ K_basis) @ np.linalg.inv(S_K) @ (K_basis.T @ f_tilde))
        else:
            lim_exact = 0.0
        Om0 = U.T @ (Dpi_mhalf @ J0 @ Dpi_mhalf) @ U
        gamma = 1e4
        v_large = float(2.0 * f_tilde @ np.linalg.solve(S + (gamma ** 2) * (Om0.T @ np.linalg.inv(S) @ Om0), f_tilde))
        max_limit_err = max(max_limit_err, abs(v_large - lim_exact))

    assert max_schur_err < 1e-11
    assert max_hold_err < 1e-11
    assert max_limit_err < 1e-5
    return {
        "n_trials": 25,
        "max_schur_rel_err": max_schur_err,
        "max_holding_decomp_rel_err": max_hold_err,
        "max_shorted_limit_abs_err": max_limit_err,
    }


def verify_theorem2_and_3_atlas_and_random() -> dict:
    """Exhaustively verify Theorems 2, 3, and 4(a) across all 1,253 Graph Atlas graphs (n<=7) and 300 random graphs."""
    atlas = nx.graph_atlas_g()
    atlas_total = 0
    atlas_conn = 0
    atlas_fc = 0
    immune_mismatches = 0
    fc_mismatches = 0
    tutte_mismatches_atlas = 0

    for G in atlas:
        n = G.number_of_nodes()
        if n < 1:
            continue
        atlas_total += 1
        d_imp = vorticity_immune_dimension(G)
        d_pred, _, _, _ = predicted_immune_dimension(G)
        if d_imp != d_pred:
            immune_mismatches += 1
        if n >= 3:
            rc = generic_circulation_rank(G, trials=5, seed=17)
            bt = block_tutte_upper_bound(G)
            if rc != bt:
                tutte_mismatches_atlas += 1
            if nx.is_connected(G):
                atlas_conn += 1
                fc = is_factor_critical(G)
                if fc:
                    atlas_fc += 1
                if (rc == n - 1) != fc:
                    fc_mismatches += 1

    # Random graphs (n=5..13)
    rng = np.random.default_rng(2026)
    rand_tested = 0
    rand_fc = 0
    rand_imm_mis = 0
    rand_fc_mis = 0
    rand_ub_viol = 0
    for _ in range(300):
        n = int(rng.choice([5, 6, 7, 8, 9, 10, 11, 13]))
        p = float(rng.uniform(0.22, 0.58))
        G = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(0, 10**7)))
        if not nx.is_connected(G):
            continue
        rand_tested += 1
        if vorticity_immune_dimension(G) != predicted_immune_dimension(G)[0]:
            rand_imm_mis += 1
        rc = generic_circulation_rank(G, trials=6, seed=31)
        bt = block_tutte_upper_bound(G)
        if rc > bt:
            rand_ub_viol += 1
        fc = is_factor_critical(G)
        if fc:
            rand_fc += 1
        if (rc == n - 1) != fc:
            rand_fc_mis += 1

    assert immune_mismatches == 0
    assert fc_mismatches == 0
    assert tutte_mismatches_atlas == 0
    assert rand_imm_mis == 0
    assert rand_fc_mis == 0
    assert rand_ub_viol == 0
    return {
        "atlas_total_graphs": atlas_total,
        "atlas_connected_n3_to_7": atlas_conn,
        "atlas_factor_critical_count": atlas_fc,
        "atlas_immune_mismatches": immune_mismatches,
        "atlas_fc_mismatches": fc_mismatches,
        "atlas_block_tutte_exact_mismatches": tutte_mismatches_atlas,
        "random_connected_tested": rand_tested,
        "random_factor_critical_count": rand_fc,
        "random_immune_mismatches": rand_imm_mis,
        "random_fc_mismatches": rand_fc_mis,
        "random_ub_violations": rand_ub_viol,
    }


def verify_theorem4_obstruction_separations() -> dict:
    """Verify exact separation between rho_circ(G) and Block-Tutte bound at n=8, 10, 12, 14 + Courant-Fischer floors."""
    # 0. Minimal n=8 separations: G_8 (2-connected bipartite) and G_8' (2-connected non-bipartite)
    G_8 = nx.Graph([(i, j) for i in (0, 1) for j in (4, 5, 6, 7)] + [(i, j) for i in (2, 3) for j in (4, 5)])
    G_8p = G_8.copy()
    G_8p.add_edge(0, 1)

    # 1. ring_2xK23 (n=10, 2-connected bipartite): rho_circ = 4 < 6 = Block-Tutte
    e_r2k23 = []
    for k in range(2):
        o = 5 * k
        e_r2k23 += [(o, o + 2), (o, o + 3), (o, o + 4), (o + 1, o + 2), (o + 1, o + 3), (o + 1, o + 4)]
    e_r2k23 += [(0, 5), (1, 6)]
    G_r2k23 = nx.Graph(e_r2k23)

    # 2. ring_3xC4_opp (n=12, 2-connected NON-bipartite): rho_circ = 8 < 10 = Block-Tutte
    e_r3c4 = []
    for k in range(3):
        o = 4 * k
        e_r3c4 += [(o, o + 1), (o + 1, o + 2), (o + 2, o + 3), (o + 3, o)]
        nxt = 4 * ((k + 1) % 3)
        e_r3c4.append((o + 2, nxt))
    G_r3c4 = nx.Graph(e_r3c4)

    # 3. 3xC4_opp_2hubs (n=14, 2-connected bipartite): rho_circ = 8 < 10 = Block-Tutte
    e_3c4h = []
    for k in range(3):
        o = 2 + 4 * k
        e_3c4h += [(o, o + 1), (o + 1, o + 2), (o + 2, o + 3), (o + 3, o), (0, o), (1, o + 2)]
    G_3c4h = nx.Graph(e_3c4h)

    # 4. Canonical benchmark table across diverse topologies
    benchmarks = [
        ("C_5", nx.cycle_graph(5)),
        ("K_5", nx.complete_graph(5)),
        ("C_6", nx.cycle_graph(6)),
        ("K_4", nx.complete_graph(4)),
        ("K_{2,3}", nx.complete_bipartite_graph(2, 3)),
        ("K_{2,5}+e", nx.Graph([(0, 1)] + [(i, j) for i in range(2) for j in range(2, 7)])),
        ("Q_3", nx.hypercube_graph(3)),
        ("G_8", G_8),
        ("G_8'", G_8p),
        ("Petersen", nx.petersen_graph()),
        ("K_4-K_4-K_4", nx.Graph(
            [(i, j) for i in range(4) for j in range(i + 1, 4)]
            + [(i, j) for i in range(3, 7) for j in range(i + 1, 7)]
            + [(i, j) for i in range(6, 10) for j in range(i + 1, 10)]
        )),
        ("ring_2xK_{2,3}", G_r2k23),
        ("ring_3xC_4^opp", G_r3c4),
        ("3xC_4^opp+2hubs", G_3c4h),
    ]

    rows = []
    rng = np.random.default_rng(77)
    for name, G in benchmarks:
        n = G.number_of_nodes()
        dim_imm = vorticity_immune_dimension(G)
        rc = generic_circulation_rank(G, trials=10, seed=55)
        bt = block_tutte_upper_bound(G)
        fc = is_factor_critical(G)
        nu_circ = (n - 1) - rc

        # Compute reversible spectrum & Courant-Fischer variance floor 2 / lambda_{n - nu_circ + 1}
        _, _, pi, L, _, U, S, evals = build_reversible_chain(G)
        V_rev = float(2.0 / evals[1])
        if nu_circ == 0:
            cf_floor = 0.0
        else:
            cf_floor = float(2.0 / evals[n - nu_circ])

        # Compute actual large-gamma worst-case variance V*(L + gamma J) for generic J normalized to ||Omega(J)||_2 = 1
        _, mats = cycle_circulation_matrices(G)
        c = rng.normal(size=len(mats))
        J = sum(ci * M for ci, M in zip(c, mats))
        Dpi_mhalf = np.diag(1.0 / np.sqrt(pi))
        Om = U.T @ (Dpi_mhalf @ J @ Dpi_mhalf) @ U
        Om = Om / np.linalg.norm(Om, 2)
        gamma = 1e4
        S_eff = S + (gamma ** 2) * (Om.T @ np.linalg.inv(S) @ Om)
        V_large = float(2.0 / np.min(np.linalg.eigvalsh(S_eff)))
        if nu_circ > 0:
            assert V_large >= cf_floor - 1e-9, f"CF violation on {name}: {V_large} < {cf_floor}"
        else:
            assert V_large < 1e-4, f"Expected collapse on {name}, got {V_large}"

        rows.append(
            {
                "graph": name,
                "n": n,
                "bipartite": bool(nx.is_bipartite(G)),
                "factor_critical": fc,
                "dim_I": dim_imm,
                "rho_circ": rc,
                "block_tutte_ub": bt,
                "nu_circ": nu_circ,
                "V_rev": round(V_rev, 6),
                "cf_floor": round(cf_floor, 6),
                "V_large_gamma": float(f"{V_large:.6e}"),
            }
        )

    assert generic_circulation_rank(G_8) == 4 and block_tutte_upper_bound(G_8) == 6
    assert generic_circulation_rank(G_8p) == 4 and block_tutte_upper_bound(G_8p) == 6
    assert generic_circulation_rank(G_r2k23) == 4 and block_tutte_upper_bound(G_r2k23) == 6
    assert generic_circulation_rank(G_r3c4) == 8 and block_tutte_upper_bound(G_r3c4) == 10
    assert generic_circulation_rank(G_3c4h) == 8 and block_tutte_upper_bound(G_3c4h) == 10
    return {"benchmarks": rows}


def verify_theorem5_cycles_and_bottleneck() -> dict:
    """Verify exact Chebyshev trace formula on C_n (50-digit mpmath) and bottleneck cycle C_n(delta)."""
    # 1. 50-digit check of Chebyshev trace formula on C_n
    max_mp_err = mp.mpf("0")
    trace_rows = []
    for n in [6, 10, 20, 50]:
        for g_str in ["0.1", "0.5", "0.9", "1.0"]:
            g = mp.mpf(g_str)
            lhs = mp.fsum(1 / (1 + g ** 2 - (1 - g ** 2) * mp.cos(2 * mp.pi * k / n)) for k in range(1, n))
            if g == 1:
                rhs = mp.mpf(n - 1) / 2
            else:
                r = ((1 - g) / (1 + g)) ** n
                rhs = (n / (2 * g)) * (1 + r) / (1 - r) - 1 / (2 * g ** 2)
            err = abs(lhs - rhs)
            if err > max_mp_err:
                max_mp_err = err
            if n == 20:
                trace_rows.append(
                    {
                        "n": n,
                        "gamma": g_str,
                        "trace_exact": mp.nstr(rhs, 12),
                        "V_star": mp.nstr(1 / (1 + g ** 2 - (1 - g ** 2) * mp.cos(2 * mp.pi / n)), 10),
                    }
                )
    assert max_mp_err < mp.mpf("1e-45")

    # 2. Bottleneck cycle C_10(delta): exact spectral gap vs variance decoupling
    n = 10
    bottleneck_rows = []
    for delta in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00]:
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
        V_rev = float(2.0 / np.min(np.linalg.eigvalsh(S)))
        V_nr = float(2.0 / np.min(np.linalg.eigvalsh(S_eff)))
        gap_rev = float(np.min(np.linalg.eigvalsh(S)))
        gap_nr = float(np.min(np.real(np.linalg.eigvals(S + Om))))
        bottleneck_rows.append(
            {
                "delta": delta,
                "V_rev": round(V_rev, 6),
                "V_nr_max_markov": round(V_nr, 6),
                "var_speedup": round(V_rev / V_nr, 6),
                "gap_rev": round(gap_rev, 6),
                "gap_nr_max_markov": round(gap_nr, 6),
                "gap_gain_pct": round(100.0 * (gap_nr - gap_rev) / gap_rev, 3),
            }
        )

    return {
        "max_chebyshev_mp50_err": mp.nstr(max_mp_err, 6),
        "cycle_n20_trace": trace_rows,
        "bottleneck_C10": bottleneck_rows,
    }


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "theorem1_schur_and_shorted": verify_theorem1_schur_and_shorted_limit(),
        "theorems2_3_atlas_and_random": verify_theorem2_and_3_atlas_and_random(),
        "theorem4_separations_and_cf_floors": verify_theorem4_obstruction_separations(),
        "theorem5_cycles_and_bottleneck": verify_theorem5_cycles_and_bottleneck(),
    }
    out_path = out_dir / "verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("ALL_KIRCHHOFF_VORTICITY_VERIFICATIONS_PASSED")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
