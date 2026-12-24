"""Numerical parity & accuracy suite across ARM64, NEON-C, Scalar-C vs QuantLib, SciPy, and 50-digit mpmath."""

from __future__ import annotations

import json
import math
import pathlib

import mpmath as mp
import numpy as np
import pandas as pd
import pytest

from silicon.protocol import (
    MODE_CHAIN_ROUNDTRIP,
    MODE_IV_INVERT,
    MODE_PRICE_GREEKS,
    STATUS_ARBITRAGE,
    STATUS_AT_INTRINSIC,
    STATUS_CONVERGED,
    STATUS_MAX_ITER,
    pack_contracts_input,
    pack_math_probe_input,
    run_binary,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "vanilla_arm64"
C_SIMD_BIN = ROOT / "baselines" / "c" / "vanilla_c_simd"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "vanilla_c"
ORACLE_PATH = ROOT / "data" / "oracle_reference.json"

ALL_BINS = [ARM_BIN, C_SIMD_BIN, C_SCALAR_BIN]


def test_direct_binary_transcendental_ulp_vs_mpmath50() -> None:
    """Measure ULP accuracy of exp, log, phi, Phi, erfc, erfcx DIRECTLY on dist/vanilla_arm64 across ALL 601 points."""
    mp.mp.dps = 50
    xs = np.linspace(-30.0, 30.0, 601)
    res = run_binary(ARM_BIN, pack_math_probe_input(xs))
    assert res.cntfrq_hz > 0
    assert res.n_converged == len(xs)

    inv_s2pi = 1 / mp.sqrt(2 * mp.pi)
    inv_s2 = 1 / mp.sqrt(2)
    refs = [
        ("exp", np.array([float(mp.exp(mp.mpf(float(x)))) for x in xs]), 1.0),
        ("log", np.array([float(mp.log(mp.mpf(float(abs(x) + 1e-6)))) for x in xs]), 2.0),
        ("phi", np.array([float(inv_s2pi * mp.exp(-mp.mpf("0.5") * mp.mpf(float(x)) ** 2)) for x in xs]), 2.0),
        ("Phi", np.array([float(mp.mpf("0.5") * mp.erfc(-mp.mpf(float(x)) * inv_s2)) for x in xs]), 3.0),
        ("erfc", np.array([float(mp.erfc(mp.mpf(float(x)))) for x in xs]), 2.0),
        ("erfcx", np.array([float(mp.exp(mp.mpf(float(x)) ** 2) * mp.erfc(mp.fabs(mp.mpf(float(x))))) for x in xs]), 2.0),
    ]
    for idx, (name, ref, max_ulp_budget) in enumerate(refs):
        got = res.cols[idx]
        assert np.all(np.isfinite(got)), f"Non-finite output in `{name}` over [-30, +30]"
        abs_ref = np.abs(ref)
        nz = abs_ref > 0.0
        if np.any(~nz):
            assert np.all(got[~nz] == 0.0), f"Direct binary `{name}` failed exact zero underflow"
        ulps = np.abs(got[nz] - ref[nz]) / np.spacing(abs_ref[nz])
        assert float(np.max(ulps)) <= max_ulp_budget, (
            f"Direct binary `{name}` max ULP {np.max(ulps):.2f} exceeds budget {max_ulp_budget}"
        )

    # Verify exp subnormal & overflow behavior directly on ARM64 & NEON-C
    xp = np.array([-750.0, -745.0, -712.89, 709.7827, 710.0])
    for bp in (ARM_BIN, C_SIMD_BIN):
        rp = run_binary(bp, pack_math_probe_input(xp))
        assert rp.cols[0, 0] == 0.0
        for idx in (1, 2, 3):
            ref_e = float(mp.exp(mp.mpf(float(xp[idx]))))
            assert abs(float(rp.cols[0, idx]) - ref_e) / np.spacing(ref_e) <= 1.0
        assert math.isinf(float(rp.cols[0, 4])) and float(rp.cols[0, 4]) > 0.0


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_canonical_cases_vs_mpmath50_and_quantlib(bin_path: pathlib.Path) -> None:
    """True relative error on Price + 7 analytical Greeks + IV round-trip across all 3 models."""
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    cases = oracle["canonical_cases"]
    n = len(cases)
    sf = np.array([c["params"]["sf"] for c in cases])
    k = np.array([c["params"]["k"] for c in cases])
    t = np.array([c["params"]["t"] for c in cases])
    r = np.array([c["params"]["r"] for c in cases])
    q = np.array([c["params"]["q"] for c in cases])
    sig = np.array([c["params"]["sigma"] for c in cases])
    w = np.array([c["params"]["w"] for c in cases])
    md = np.array([float(c["params"]["model"]) for c in cases])

    res = run_binary(bin_path, pack_contracts_input(MODE_PRICE_GREEKS, sf, k, t, r, q, sig, w, md))
    assert np.all(np.isfinite(res.cols))
    greek_keys = ["price", "delta", "gamma", "vega", "theta", "rho", "vanna", "volga"]

    for i, c in enumerate(cases):
        mp_ref = c["mpmath_50d"]
        ql_ref = c["quantlib"]
        for col_idx, gname in enumerate(greek_keys):
            got = float(res.cols[col_idx, i])
            ref = float(mp_ref[gname])
            assert math.isfinite(got)
            # True relative error (NO vacuous max(1, |ref|) hiding 10% errors on 1e-12 deep-OTM prices!)
            assert abs(ref) > 0.0
            rel_err = abs(got - ref) / abs(ref)
            assert rel_err < 1e-11, (
                f"{bin_path.name} {c['params']['name']} {gname}: got={got:.16e}, mp50={ref:.16e}, rel={rel_err:.3e}"
            )
            if gname in ql_ref:
                qref = float(ql_ref[gname])
                ql_rel = abs(got - qref) / abs(qref)
                # QuantLib's CumulativeNormalDistribution has ~1e-8 relative error in the deep tail
                # (bsm_deep_otm_near_expiry, d1=-6.7), while our kernels match 50-digit mpmath to < 1e-11.
                ql_tol = 1e-7 if c["params"]["name"] == "bsm_deep_otm_near_expiry" else 1e-11
                assert ql_rel < ql_tol, (
                    f"{bin_path.name} {c['params']['name']} {gname} vs QL: got={got:.16e}, ql={qref:.16e}, rel={ql_rel:.3e}"
                )

    # IV round-trip from exact prices (true relative sigma & price-relative residual checks!)
    prices = res.cols[0].copy()
    iv_res = run_binary(bin_path, pack_contracts_input(MODE_IV_INVERT, sf, k, t, r, q, prices, w, md))
    assert iv_res.n_converged == n
    assert iv_res.n_arb_violations == 0
    for i, c in enumerate(cases):
        assert iv_res.cols[1, i] == STATUS_CONVERGED
        sig_got = float(iv_res.cols[0, i])
        sig_true = c["params"]["sigma"]
        assert abs(sig_got - sig_true) / sig_true < 1e-12
        assert abs(float(iv_res.cols[3, i])) / prices[i] < 1e-12


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_real_spx_and_deribit_chains_vs_scipy_oracle(bin_path: pathlib.Path) -> None:
    """Full round-trip parity on Cboe SPX 2013-06-24 (346) and live Deribit BTC+ETH (1,773), zero NaN hiding."""
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))

    # 1. Cboe SPX (BSM, FRED DTB3 0.06% continuous yield)
    spx = pd.read_csv(ROOT / "data" / "sp500_2013_06_24.csv")
    n_spx = len(spx)
    pay_spx = pack_contracts_input(
        MODE_CHAIN_ROUNDTRIP,
        spx["spot"].to_numpy(),
        spx["strike"].to_numpy(),
        spx["maturity"].to_numpy(),
        spx["rate"].to_numpy(),
        spx["div_yield"].to_numpy(),
        spx["mid_price"].to_numpy(),
        spx["is_call"].to_numpy(),
        np.zeros(n_spx),
    )
    rs = run_binary(bin_path, pay_spx)
    spx_ora = oracle["spx_scipy_oracle"]
    assert rs.n_converged == spx_ora["n_solved_status0"]
    assert rs.n_arb_violations == spx_ora["n_arbitrage_status1"]
    assert np.array_equal(rs.cols[1].astype(int), np.array(spx_ora["statuses"], dtype=int))
    for i in range(n_spx):
        st_ref = spx_ora["statuses"][i]
        if st_ref == 0:
            iv_ref = spx_ora["ivs"][i]
            got_iv = float(rs.cols[0, i])
            got_res = float(rs.cols[3, i])
            assert math.isfinite(got_iv) and math.isfinite(got_res)
            assert abs(got_iv - iv_ref) < 1e-12
            assert abs(got_res) / 1573.09 < 1e-13
        elif st_ref == 1:
            assert math.isnan(float(rs.cols[0, i]))
            assert math.isnan(float(rs.cols[4, i]))

    # 2. Live Deribit BTC + ETH (Black-76, forward-equivalent USD premium)
    der = pd.read_csv(ROOT / "data" / "deribit_options.csv")
    n_der = len(der)
    fwd = der["forward_usd"].to_numpy()
    pm_der = der["price_usd"].to_numpy()
    pay_der = pack_contracts_input(
        MODE_CHAIN_ROUNDTRIP,
        fwd,
        der["strike_usd"].to_numpy(),
        der["maturity"].to_numpy(),
        der["rate"].to_numpy(),
        np.zeros(n_der),
        pm_der,
        der["is_call"].to_numpy(),
        np.ones(n_der),
    )
    rd = run_binary(bin_path, pay_der)
    der_ora = oracle["deribit_scipy_oracle"]
    assert rd.n_converged == der_ora["n_solved_status0"]
    assert rd.n_arb_violations == der_ora["n_arbitrage_status1"]
    assert np.array_equal(rd.cols[1].astype(int), np.array(der_ora["statuses"], dtype=int))

    ok = rd.cols[1] == STATUS_CONVERGED
    ora_ivs = np.array([np.nan if v is None else v for v in der_ora["ivs"]], dtype=float)
    assert np.all(np.isfinite(rd.cols[0][ok])), "Unexpected NaN/Inf in solved Deribit IVs"
    assert np.all(np.isfinite(rd.cols[3][ok])), "Unexpected NaN/Inf in solved Deribit residuals"
    assert np.all(np.isfinite(ora_ivs[ok])), "Unexpected NaN/Inf in SciPy Deribit oracle IVs"
    assert float(np.max(np.abs(rd.cols[0][ok] - ora_ivs[ok]))) < 1e-11
    assert float(np.max(np.abs(rd.cols[3][ok]) / fwd[ok])) < 1e-13
    assert float(np.max(np.abs(rd.cols[3][ok]) / pm_der[ok])) < 1e-11

    mark_iv = der["deribit_mark_iv_pct"].to_numpy() / 100.0
    valid_mk = ok & np.isfinite(mark_iv) & (mark_iv > 0)
    assert float(np.median(np.abs(rd.cols[0][valid_mk] - mark_iv[valid_mk]))) < 5e-3


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_zero_vol_atm_vega_strict_neg_premium_tiny_bach_and_max_iter(bin_path: pathlib.Path) -> None:
    """Verify exact zero-vol ATM vega, strict negative-premium rejection, 1e-305 Bachelier parity, and status 3."""
    inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)

    # 1. Exact right-hand zero-vol ATM vega (F=K=100, T=1, r=q=0) across BSM, Black-76, Bachelier
    r_atm = run_binary(
        bin_path,
        pack_contracts_input(
            MODE_PRICE_GREEKS,
            np.array([100.0, 100.0, 100.0, 110.0, 90.0]),
            np.array([100.0, 100.0, 100.0, 100.0, 100.0]),
            np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
            np.zeros(5),
            np.zeros(5),
            np.zeros(5),
            np.ones(5),
            np.array([0.0, 1.0, 2.0, 0.0, 2.0]),
        ),
    )
    assert abs(float(r_atm.cols[3, 0]) - 100.0 * inv_s2pi) < 1e-13  # BSM ATM: 39.89422804
    assert abs(float(r_atm.cols[3, 1]) - 100.0 * inv_s2pi) < 1e-13  # Black-76 ATM: 39.89422804
    assert abs(float(r_atm.cols[3, 2]) - inv_s2pi) < 1e-15          # Bachelier ATM: 0.39894228
    assert float(r_atm.cols[3, 3]) == 0.0                           # ITM zero-vol vega == 0
    assert float(r_atm.cols[3, 4]) == 0.0                           # OTM zero-vol vega == 0

    # 2. Strict negative-premium arbitrage rejection (-1e-11 and -1e-300 MUST return status 1, NEVER status 2!)
    r_neg = run_binary(
        bin_path,
        pack_contracts_input(
            MODE_IV_INVERT,
            np.array([100.0, 100.0, 100.0, 100.0]),
            np.array([110.0, 110.0, 110.0, 110.0]),
            np.ones(4),
            np.zeros(4),
            np.zeros(4),
            np.array([-1e-11, -1e-11, -1e-11, -1e-300]),
            np.ones(4),
            np.array([0.0, 1.0, 2.0, 1.0]),
        ),
    )
    assert list(r_neg.cols[1]) == [STATUS_ARBITRAGE] * 4
    assert r_neg.n_arb_violations == 4
    assert r_neg.n_converged == 0
    assert np.all(np.isnan(r_neg.cols[0]))

    # 3. Tiny-premium (1e-305) ATM Bachelier IV parity across ARM64, NEON-C, and Scalar-C
    r_tiny = run_binary(
        bin_path,
        pack_contracts_input(
            MODE_IV_INVERT,
            np.array([100.0]), np.array([100.0]), np.array([1.0]),
            np.array([0.0]), np.array([0.0]), np.array([1e-305]),
            np.array([1.0]), np.array([2.0]),
        ),
    )
    expected_iv = 1e-305 * math.sqrt(2.0 * math.pi)
    assert r_tiny.cols[1, 0] == STATUS_CONVERGED
    assert abs(float(r_tiny.cols[0, 0]) - expected_iv) / expected_iv < 1e-14

    # 4. STATUS_MAX_ITER (3.0) exercised cleanly via max_iter=1 on non-trivial OTM contracts
    r_mi = run_binary(
        bin_path,
        pack_contracts_input(
            MODE_IV_INVERT,
            np.array([100.0, 100.0]),
            np.array([135.0, 130.0]),
            np.array([0.5, 0.5]),
            np.array([0.03, 0.03]),
            np.array([0.0, 0.0]),
            np.array([0.5, 1.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 2.0]),
            max_iter=1,
        ),
    )
    assert list(r_mi.cols[1]) == [STATUS_MAX_ITER, STATUS_MAX_ITER]
    assert r_mi.n_converged == 0
    assert r_mi.n_arb_violations == 0


def test_edge_cases_zero_vol_arbitrage_intrinsic_and_odd_mixed_pairs() -> None:
    """Explicitly exercise zero vol, arbitrage bounds, exact intrinsic, negative F/K, and odd N."""
    sf = np.array([110.0, 90.0, 110.0, -5.0, -15.0])
    k = np.array([100.0, 100.0, 100.0, -10.0, -10.0])
    t = np.array([0.5, 0.5, 0.5, 1.0, 1.0])
    r = np.array([0.04, 0.04, 0.04, -0.01, -0.01])
    q = np.array([0.01, 0.01, 0.0, 0.0, 0.0])
    sig = np.zeros(5)
    w = np.array([1.0, 1.0, -1.0, 1.0, 1.0])
    md = np.array([0.0, 0.0, 1.0, 2.0, 2.0])

    ra = run_binary(ARM_BIN, pack_contracts_input(MODE_PRICE_GREEKS, sf, k, t, r, q, sig, w, md))
    rs = run_binary(C_SCALAR_BIN, pack_contracts_input(MODE_PRICE_GREEKS, sf, k, t, r, q, sig, w, md))
    assert np.max(np.abs(ra.cols - rs.cols)) < 1e-14
    assert ra.cols[0, 0] > 0.0 and ra.cols[0, 1] == 0.0 and ra.cols[0, 2] == 0.0
    assert ra.cols[0, 3] > 0.0 and ra.cols[0, 4] == 0.0
    assert np.all(ra.cols[2] == 0.0) and np.all(ra.cols[3] == 0.0)

    # Mode 1: arbitrage violations + exact intrinsic + exact ATM Bachelier (odd N = 5, mixed BS + Bachelier pairs!)
    d = math.exp(-0.04 * 0.5)
    sf2 = np.array([100.0, 100.0, 100.0, -0.01, -0.01])
    k2 = np.array([90.0, 90.0, 90.0, -0.01, -0.02])
    t2 = np.array([0.5, 0.5, 0.5, 1.0, 1.0])
    r2 = np.array([0.04, 0.04, 0.04, 0.0, 0.0])
    q2 = np.zeros(5)
    p2 = np.array([5.0, 100.0 * d, 10.0 * d, 0.004, 0.005])
    w2 = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    md2 = np.array([1.0, 1.0, 1.0, 2.0, 2.0])

    ri_a = run_binary(ARM_BIN, pack_contracts_input(MODE_IV_INVERT, sf2, k2, t2, r2, q2, p2, w2, md2))
    ri_s = run_binary(C_SCALAR_BIN, pack_contracts_input(MODE_IV_INVERT, sf2, k2, t2, r2, q2, p2, w2, md2))
    assert ri_a.n_arb_violations == 3
    assert ri_a.n_converged == 1  # status 0 ONLY (status 2 at intrinsic is counted separately!)
    assert list(ri_a.cols[1]) == [STATUS_ARBITRAGE, STATUS_ARBITRAGE, STATUS_AT_INTRINSIC, STATUS_CONVERGED, STATUS_ARBITRAGE]
    assert list(ri_s.cols[1]) == list(ri_a.cols[1])
    assert ri_a.cols[0, 2] == 0.0
    assert abs(ri_a.cols[0, 3] - 0.004 * math.sqrt(2.0 * math.pi)) < 1e-15


def test_finite_difference_greeks_consistency() -> None:
    """Verify all 7 analytical Greeks against central finite differences on dist/vanilla_arm64."""
    cases = [
        (100.0, 105.0, 0.75, 0.04, 0.015, 0.28, 1.0, 0.0),
        (100.0, 95.0, 0.75, 0.04, 0.0, 0.28, -1.0, 1.0),
        (-0.01, -0.005, 1.5, -0.005, 0.0, 0.012, 1.0, 2.0),
    ]
    for sf, k, t, r, q, sig, w, md in cases:
        base = run_binary(
            ARM_BIN,
            pack_contracts_input(
                MODE_PRICE_GREEKS,
                np.array([sf]), np.array([k]), np.array([t]), np.array([r]),
                np.array([q]), np.array([sig]), np.array([w]), np.array([md]),
            ),
        ).cols[:, 0]
        assert np.all(np.isfinite(base))

        def eval_p(sf_=sf, k_=k, t_=t, r_=r, q_=q, sig_=sig, w_=w, md_=md) -> np.ndarray:
            return run_binary(
                ARM_BIN,
                pack_contracts_input(
                    MODE_PRICE_GREEKS,
                    np.array([sf_]), np.array([k_]), np.array([t_]), np.array([r_]),
                    np.array([q_]), np.array([sig_]), np.array([w_]), np.array([md_]),
                ),
            ).cols[:, 0]

        hs = 1e-5 * max(1.0, abs(sf))
        hv = 1e-5 * sig
        ht = 1e-6 * t
        hr = 1e-6

        fd_delta = (eval_p(sf_=sf + hs)[0] - eval_p(sf_=sf - hs)[0]) / (2.0 * hs)
        fd_gamma = (eval_p(sf_=sf + hs)[1] - eval_p(sf_=sf - hs)[1]) / (2.0 * hs)
        fd_vega = (eval_p(sig_=sig + hv)[0] - eval_p(sig_=sig - hv)[0]) / (2.0 * hv)
        fd_theta = -(eval_p(t_=t + ht)[0] - eval_p(t_=t - ht)[0]) / (2.0 * ht)
        fd_rho = (eval_p(r_=r + hr)[0] - eval_p(r_=r - hr)[0]) / (2.0 * hr)
        fd_vanna = (eval_p(sig_=sig + hv)[1] - eval_p(sig_=sig - hv)[1]) / (2.0 * hv)
        fd_volga = (eval_p(sig_=sig + hv)[3] - eval_p(sig_=sig - hv)[3]) / (2.0 * hv)

        for idx, (name, fd_val) in enumerate(
            [("delta", fd_delta), ("gamma", fd_gamma), ("vega", fd_vega), ("theta", fd_theta), ("rho", fd_rho), ("vanna", fd_vanna), ("volga", fd_volga)],
            start=1,
        ):
            ana = float(base[idx])
            assert abs(ana - fd_val) / max(1e-12, abs(ana)) < 1e-5, (
                f"model={md} {name}: analytic={ana}, fd={fd_val}"
            )
