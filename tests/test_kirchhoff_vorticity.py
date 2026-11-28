"""Pytest suite for Kirchhoff vorticity-immune subspaces, circulation rank, and Markov variance floors."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

import verify_kirchhoff_vorticity as vk


def test_theorem1_schur_holding_and_shorted_limit():
    res = vk.verify_theorem1_schur_and_shorted_limit()
    assert res["max_schur_rel_err"] < 1e-11
    assert res["max_holding_decomp_rel_err"] < 1e-11
    assert res["max_shorted_limit_abs_err"] < 1e-5


def test_theorems2_and_3_atlas_and_random():
    res = vk.verify_theorem2_and_3_atlas_and_random()
    assert res["atlas_immune_mismatches"] == 0
    assert res["atlas_fc_mismatches"] == 0
    assert res["atlas_block_tutte_exact_mismatches"] == 0
    assert res["random_immune_mismatches"] == 0
    assert res["random_fc_mismatches"] == 0
    assert res["random_ub_violations"] == 0


def test_theorem4_obstruction_separations_and_cf_floors():
    res = vk.verify_theorem4_obstruction_separations()
    by_name = {r["graph"]: r for r in res["benchmarks"]}
    assert by_name["G_8"]["rho_circ"] == 4
    assert by_name["G_8"]["block_tutte_ub"] == 6
    assert by_name["G_8'"]["rho_circ"] == 4
    assert by_name["G_8'"]["block_tutte_ub"] == 6
    assert by_name["ring_2xK_{2,3}"]["rho_circ"] == 4
    assert by_name["ring_2xK_{2,3}"]["block_tutte_ub"] == 6
    assert by_name["ring_3xC_4^opp"]["rho_circ"] == 8
    assert by_name["ring_3xC_4^opp"]["block_tutte_ub"] == 10
    assert by_name["3xC_4^opp+2hubs"]["rho_circ"] == 8
    assert by_name["3xC_4^opp+2hubs"]["block_tutte_ub"] == 10


def test_theorem5_cycles_and_bottleneck():
    res = vk.verify_theorem5_cycles_and_bottleneck()
    assert float(res["max_chebyshev_mp50_err"]) < 1e-45
    assert len(res["bottleneck_C10"]) == 7
