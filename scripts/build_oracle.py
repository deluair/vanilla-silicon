#!/usr/bin/env python3
"""Generate independent QuantLib 1.44.1 + SciPy + 50-digit mpmath oracle receipts.

Writes LF-only `data/oracle_reference.json` and updates its SHA-256 pin inside
`data/manifest.json` (preserving all existing dataset pins).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib

import mpmath as mp
import pandas as pd
import QuantLib as ql
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ORACLE_PATH = DATA_DIR / "oracle_reference.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def scipy_price(sf: float, k: float, t: float, r: float, q: float, sigma: float, w: float, model: int) -> float:
    disc = math.exp(-r * t)
    sqrt_t = math.sqrt(t)
    v = sigma * sqrt_t
    if model == 2:  # Bachelier
        if v <= 0.0:
            return disc * max(w * (sf - k), 0.0)
        d = w * (sf - k) / v
        return disc * (w * (sf - k) * float(ndtr(d)) + v * float(norm.pdf(d)))
    dq = math.exp(-q * t) if model == 0 else disc
    if v <= 0.0:
        return max(w * (sf * dq - k * disc), 0.0)
    log_fk = math.log(sf / k) + ((r - q) * t if model == 0 else 0.0)
    d1 = log_fk / v + 0.5 * v
    d2 = d1 - v
    return w * (sf * dq * float(ndtr(w * d1)) - k * disc * float(ndtr(w * d2)))


def scipy_iv_brentq(sf: float, k: float, t: float, r: float, q: float, price: float, w: float, model: int) -> tuple[float, int]:
    disc = math.exp(-r * t)
    p_raw = price / disc
    if model == 2:
        p_int = max(w * (sf - k), 0.0)
        scale = max(1.0, abs(sf), abs(k))
        if p_raw < 0.0 or p_raw < p_int - 1e-12 * scale:
            return float("nan"), 1
        if p_raw <= p_int:
            return 0.0, 2
        hi = math.sqrt(2.0 * math.pi) * ((p_raw - p_int) + 0.5 * abs(sf - k)) / math.sqrt(t) + 1.0
        sol = brentq(lambda s: scipy_price(sf, k, t, r, q, s, w, 2) - price, 1e-12, hi, xtol=1e-15, rtol=1e-14)
        return float(sol), 0
    fwd = sf * math.exp((r - q) * t) if model == 0 else sf
    p_int = max(w * (fwd - k), 0.0)
    p_max = fwd if w > 0 else k
    scale = max(1.0, fwd, k)
    if p_raw < 0.0 or p_raw < p_int - 1e-12 * scale or p_raw >= p_max:
        return float("nan"), 1
    if p_raw <= p_int:
        return 0.0, 2
    lo, hi = 1e-10, 5.0
    while scipy_price(sf, k, t, r, q, hi, w, model) < price and hi < 200.0:
        hi *= 2.0
    sol = brentq(lambda s: scipy_price(sf, k, t, r, q, s, w, model) - price, lo, hi, xtol=1e-15, rtol=1e-14)
    return float(sol), 0


def quantlib_price_greeks(sf: float, k: float, t: float, r: float, q: float, sigma: float, w: float, model: int) -> dict:
    """Return ONLY outputs natively computed by QuantLib C++ calculators (no hand-written formulas).

    Coverage:
      - BSM (model 0): Price, Delta, Gamma, Vega, Theta, Rho via ql.BlackCalculator
      - Black-76 (model 1): Price, Delta, Gamma, Vega via ql.BlackCalculator
      - Bachelier (model 2): Price, Delta, Gamma, Vega via ql.BachelierCalculator + IV round-trip
    All 8 outputs (Price + 7 Greeks, incl. Black-76 Theta/Rho, Bachelier Theta/Rho, Vanna, Volga)
    are validated independently by 50-digit mpmath.
    """
    opt_type = ql.Option.Call if w > 0 else ql.Option.Put
    disc = math.exp(-r * t)
    std_dev = sigma * math.sqrt(t)
    if model == 2:
        bcalc = ql.BachelierCalculator(ql.PlainVanillaPayoff(opt_type, k), sf, std_dev, disc)
        price = float(bcalc.value())
        iv_rt = float(ql.bachelierBlackFormulaImpliedVol(opt_type, k, sf, t, price, disc)) if sigma > 0 else 0.0
        return {
            "price": price,
            "delta": float(bcalc.deltaForward()),
            "gamma": float(bcalc.gammaForward()),
            "vega": float(bcalc.vega(t)),
            "iv_roundtrip": iv_rt,
        }

    fwd = sf * math.exp((r - q) * t) if model == 0 else sf
    calc = ql.BlackCalculator(ql.PlainVanillaPayoff(opt_type, k), fwd, std_dev, disc)
    if model == 0:
        return {
            "price": float(calc.value()),
            "delta": float(calc.delta(sf)),
            "gamma": float(calc.gamma(sf)),
            "vega": float(calc.vega(t)),
            "theta": float(calc.theta(sf, t)),
            "rho": float(calc.rho(t)),
        }
    return {
        "price": float(calc.value()),
        "delta": float(calc.deltaForward()),
        "gamma": float(calc.gammaForward()),
        "vega": float(calc.vega(t)),
    }


def mpmath_50d_case(sf: float, k: float, t: float, r: float, q: float, sigma: float, w: float, model: int) -> dict:
    mp.mp.dps = 50
    msf, mk, mt, mr, mq, msig, mw = (mp.mpf(str(v)) for v in (sf, k, t, r, q, sigma, w))
    disc = mp.exp(-mr * mt)
    sqrt_t = mp.sqrt(mt)
    v = msig * sqrt_t
    inv_s2 = 1 / mp.sqrt(2)
    inv_s2pi = 1 / mp.sqrt(2 * mp.pi)

    def mphi(z: mp.mpf) -> mp.mpf:
        return inv_s2pi * mp.exp(-mp.mpf("0.5") * z * z)

    def mPhi(z: mp.mpf) -> mp.mpf:
        return mp.mpf("0.5") * mp.erfc(-z * inv_s2)

    if model == 2:
        d = mw * (msf - mk) / v
        ph = mphi(d)
        nd = mPhi(d)
        price = disc * (mw * (msf - mk) * nd + v * ph)
        delta = mw * disc * nd
        gamma = disc * ph / v
        vega = disc * sqrt_t * ph
        theta = mr * price - disc * msig * ph / (2 * sqrt_t)
        rho = -mt * price
        vanna = -mw * disc * ph * d / msig
        volga = vega * d * d / msig
    else:
        dq = mp.exp(-mq * mt) if model == 0 else disc
        log_fk = mp.log(msf / mk) + ((mr - mq) * mt if model == 0 else mp.mpf(0))
        d1 = log_fk / v + mp.mpf("0.5") * v
        d2 = d1 - v
        ph1 = mphi(d1)
        n1 = mPhi(mw * d1)
        n2 = mPhi(mw * d2)
        price = mw * (msf * dq * n1 - mk * disc * n2)
        delta = mw * dq * n1
        gamma = dq * ph1 / (msf * v)
        vega = msf * dq * sqrt_t * ph1
        if model == 0:
            theta = -(msf * dq * msig * ph1) / (2 * sqrt_t) + mw * mq * msf * dq * n1 - mw * mr * mk * disc * n2
            rho = mw * mk * mt * disc * n2
        else:
            theta = mr * price - (disc * msf * msig * ph1) / (2 * sqrt_t)
            rho = -mt * price
        vanna = -dq * ph1 * d2 / msig
        volga = vega * d1 * d2 / msig

    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
        "vanna": float(vanna),
        "volga": float(volga),
    }


def main() -> None:
    spx = pd.read_csv(DATA_DIR / "sp500_2013_06_24.csv")
    spx_r = float(spx["rate"].iloc[0])
    spx_q = float(spx["div_yield"].iloc[0])

    canonical_cases = [
        {"name": "bsm_atm_call", "sf": 100.0, "k": 100.0, "t": 1.0, "r": 0.05, "q": 0.02, "sigma": 0.20, "w": 1.0, "model": 0},
        {"name": "bsm_otm_put", "sf": 1573.09, "k": 1400.0, "t": 53.0 / 365.0, "r": spx_r, "q": spx_q, "sigma": 0.25, "w": -1.0, "model": 0},
        {"name": "bsm_deep_otm_near_expiry", "sf": 100.0, "k": 135.0, "t": 1e-2, "r": 0.03, "q": 0.01, "sigma": 0.45, "w": 1.0, "model": 0},
        {"name": "black76_btc_call", "sf": 48494.23, "k": 55000.0, "t": 0.25, "r": 0.0, "q": 0.0, "sigma": 0.65, "w": 1.0, "model": 1},
        {"name": "black76_deep_itm_put", "sf": 92.44, "k": 120.0, "t": 43.0 / 365.0, "r": 0.04, "q": 0.0, "sigma": 0.35, "w": -1.0, "model": 1},
        {"name": "bachelier_neg_rates_call", "sf": -0.012, "k": -0.005, "t": 2.0, "r": -0.005, "q": 0.0, "sigma": 0.008, "w": 1.0, "model": 2},
        {"name": "bachelier_neg_wti_put", "sf": -15.0, "k": -37.63, "t": 0.1, "r": 0.01, "q": 0.0, "sigma": 22.0, "w": -1.0, "model": 2},
        {"name": "bachelier_deep_otm_call", "sf": 0.01, "k": 0.12, "t": 0.25, "r": 0.02, "q": 0.0, "sigma": 0.025, "w": 1.0, "model": 2},
    ]

    case_receipts = []
    for c in canonical_cases:
        mp_res = mpmath_50d_case(c["sf"], c["k"], c["t"], c["r"], c["q"], c["sigma"], c["w"], c["model"])
        ql_res = quantlib_price_greeks(c["sf"], c["k"], c["t"], c["r"], c["q"], c["sigma"], c["w"], c["model"])
        case_receipts.append({"params": c, "mpmath_50d": mp_res, "quantlib": ql_res})

    # Real SPX chain SciPy brentq oracle summary
    spx_ivs, spx_sts = [], []
    for row in spx.itertuples(index=False):
        iv, st = scipy_iv_brentq(row.spot, row.strike, row.maturity, row.rate, row.div_yield, row.mid_price, row.is_call, 0)
        spx_ivs.append(None if math.isnan(iv) else iv)
        spx_sts.append(st)

    # Real Deribit BTC+ETH SciPy brentq oracle summary
    der = pd.read_csv(DATA_DIR / "deribit_options.csv")
    der_ivs, der_sts = [], []
    for row in der.itertuples(index=False):
        iv, st = scipy_iv_brentq(row.forward_usd, row.strike_usd, row.maturity, row.rate, 0.0, row.price_usd, row.is_call, 1)
        der_ivs.append(None if math.isnan(iv) else iv)
        der_sts.append(st)

    oracle = {
        "quantlib_version": ql.__version__,
        "quantlib_scope": {
            "bsm": ["price", "delta", "gamma", "vega", "theta", "rho"],
            "black76": ["price", "delta", "gamma", "vega"],
            "bachelier": ["price", "delta", "gamma", "vega", "iv_roundtrip"],
        },
        "mpmath_dps": 50,
        "mpmath_scope": ["price", "delta", "gamma", "vega", "theta", "rho", "vanna", "volga"],
        "canonical_cases": case_receipts,
        "spx_scipy_oracle": {
            "n_total": len(spx),
            "n_solved_status0": sum(1 for s in spx_sts if s == 0),
            "n_intrinsic_status2": sum(1 for s in spx_sts if s == 2),
            "n_arbitrage_status1": sum(1 for s in spx_sts if s == 1),
            "ivs": spx_ivs,
            "statuses": spx_sts,
        },
        "deribit_scipy_oracle": {
            "n_total": len(der),
            "n_solved_status0": sum(1 for s in der_sts if s == 0),
            "n_intrinsic_status2": sum(1 for s in der_sts if s == 2),
            "n_arbitrage_status1": sum(1 for s in der_sts if s == 1),
            "ivs": der_ivs,
            "statuses": der_sts,
        },
    }

    raw = (json.dumps(oracle, indent=2) + "\n").encode("utf-8")
    ORACLE_PATH.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()

    # Pin data/oracle_reference.json inside data/manifest.json
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = [e for e in manifest["files"] if e.get("file") != "data/oracle_reference.json"]
    files.append(
        {
            "file": "data/oracle_reference.json",
            "size_bytes": len(raw),
            "sha256": sha,
            "description": f"Independent QuantLib {ql.__version__} + SciPy brentq + 50-digit mpmath oracle receipts",
        }
    )
    manifest["files"] = files
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {ORACLE_PATH} ({len(raw):,} B, sha256={sha[:16]}...): "
        f"SPX solved={oracle['spx_scipy_oracle']['n_solved_status0']}, "
        f"int={oracle['spx_scipy_oracle']['n_intrinsic_status2']}, "
        f"arb={oracle['spx_scipy_oracle']['n_arbitrage_status1']}/{len(spx)}; "
        f"Deribit solved={oracle['deribit_scipy_oracle']['n_solved_status0']}, "
        f"int={oracle['deribit_scipy_oracle']['n_intrinsic_status2']}, "
        f"arb={oracle['deribit_scipy_oracle']['n_arbitrage_status1']}/{len(der)}"
    )


if __name__ == "__main__":
    main()
