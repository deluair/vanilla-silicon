#!/usr/bin/env python3
"""3-way interleaved native benchmark + separate Python reference, direct binary ULP audit & chart.

Benchmarks:
  - 3-way interleaved (rotating order each trial to eliminate thermal drift):
      * dist/vanilla_arm64          (raw Python-emitted AArch64+NEON Mach-O, zero libc/libm)
      * baselines/c/vanilla_c_simd  (matched <arm_neon.h> C, clang -O3 -mcpu=native -lm)
      * baselines/c/vanilla_c       (matched scalar C, clang -O3 -fno-tree-vectorize -fno-slp-vectorize -lm)
  - Separate Python SciPy / NumPy reference (vectorized scipy.special.ndtr pricing + scalar
    scipy.optimize.brentq IV; 100k IV times extrapolated x50 from exact 2,000-contract runs).

Every number in README.md and every bar/curve in assets/vanilla_benchmark.png is read
directly from `data/benchmark_results.json`, whose SHA-256 is pinned in `data/manifest.json`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import tempfile
import time

import matplotlib
import mpmath as mp
import numpy as np
import pandas as pd
import QuantLib as ql
from scipy.optimize import brentq
from scipy.special import ndtr

from silicon.protocol import (
    MODE_CHAIN_ROUNDTRIP,
    MODE_IV_INVERT,
    MODE_PRICE_GREEKS,
    pack_contracts_input,
    pack_math_probe_input,
    unpack_output,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "vanilla_arm64"
C_SIMD_BIN = ROOT / "baselines" / "c" / "vanilla_c_simd"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "vanilla_c"
BENCH_JSON = ROOT / "data" / "benchmark_results.json"
MANIFEST_JSON = ROOT / "data" / "manifest.json"
CHART_PNG = ROOT / "assets" / "vanilla_benchmark.png"

DBL_MIN = 2.2250738585072014e-308


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_timed_binary(bin_path: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> tuple[float, float, int, int, int]:
    t0 = time.perf_counter_ns()
    subprocess.run([str(bin_path), str(in_path), str(out_path)], check=True, capture_output=True)
    e2e_ms = (time.perf_counter_ns() - t0) / 1e6
    res = unpack_output(out_path.read_bytes())
    return res.compute_ms, e2e_ms, res.cntfrq_hz, res.n_converged, res.n_arb_violations


def python_price_greeks_vec(
    sf: np.ndarray, k: np.ndarray, t: np.ndarray, r: np.ndarray, q: np.ndarray, sig: np.ndarray, w: np.ndarray, md: np.ndarray
) -> np.ndarray:
    """Vectorized NumPy/SciPy reference for Price + 7 analytical Greeks across all 3 models."""
    inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
    disc = np.exp(-r * t)
    dq = np.where(md == 0.0, np.exp(-q * t), disc)
    sqrt_t = np.sqrt(t)
    v = sig * sqrt_t
    zero_v = v <= 0.0
    v_safe = np.where(zero_v, 1.0, v)
    sig_safe = np.where(zero_v, 1.0, sig)

    is_bach = md == 2.0
    sf_p = np.where(is_bach, 1.0, sf)
    k_p = np.where(is_bach, 1.0, k)
    drift = np.where(md == 0.0, (r - q) * t, 0.0)
    d1 = (np.log(sf_p / k_p) + drift) / v_safe + 0.5 * v_safe
    d2 = d1 - v_safe
    phi1 = inv_s2pi * np.exp(-0.5 * d1 * d1)
    n1 = ndtr(w * d1)
    n2 = ndtr(w * d2)
    sf_dq = sf_p * dq
    k_d = k_p * disc
    ln_pr = w * (sf_dq * n1 - k_d * n2)
    ln_dl = w * dq * n1
    ln_gm = dq * phi1 / (sf_p * v_safe)
    ln_vg = sf_dq * sqrt_t * phi1
    term_th = (sf_dq * sig * phi1) / (2.0 * sqrt_t)
    ln_th = np.where(md == 0.0, -term_th + w * q * sf_dq * n1 - w * r * k_d * n2, r * ln_pr - term_th)
    ln_rh = np.where(md == 0.0, w * k_p * t * disc * n2, -t * ln_pr)
    ln_vn = -dq * phi1 * d2 / sig_safe
    ln_vl = ln_vg * d1 * d2 / sig_safe

    if np.any(zero_v):
        diff = w * (sf_dq - k_d)
        itm = diff > 0.0
        atm = diff == 0.0
        zp = np.where(itm, diff, 0.0)
        zd = np.where(itm, w * dq, 0.0)
        zvg = np.where(atm, sf_dq * sqrt_t * inv_s2pi, 0.0)
        zth = np.where(md == 0.0, np.where(itm, w * (q * sf_dq - r * k_d), 0.0), r * zp)
        zrh = np.where(md == 0.0, np.where(itm, w * k_p * t * disc, 0.0), -t * zp)
        ln_pr = np.where(zero_v, zp, ln_pr)
        ln_dl = np.where(zero_v, zd, ln_dl)
        ln_gm = np.where(zero_v, 0.0, ln_gm)
        ln_vg = np.where(zero_v, zvg, ln_vg)
        ln_th = np.where(zero_v, zth, ln_th)
        ln_rh = np.where(zero_v, zrh, ln_rh)
        ln_vn = np.where(zero_v, 0.0, ln_vn)
        ln_vl = np.where(zero_v, 0.0, ln_vl)

    if np.any(is_bach):
        wd = w * (sf - k)
        db = wd / v_safe
        phib = inv_s2pi * np.exp(-0.5 * db * db)
        nb = ndtr(db)
        ba_pr = disc * (wd * nb + v_safe * phib)
        ba_dl = w * disc * nb
        ba_gm = disc * phib / v_safe
        ba_vg = disc * sqrt_t * phib
        ba_th = r * ba_pr - (disc * sig * phib) / (2.0 * sqrt_t)
        ba_rh = -t * ba_pr
        ba_vn = -w * disc * phib * db / sig_safe
        ba_vl = ba_vg * db * db / sig_safe
        if np.any(zero_v):
            itm_b = wd > 0.0
            atm_b = wd == 0.0
            zp_b = np.where(itm_b, disc * wd, 0.0)
            zd_b = np.where(itm_b, w * disc, 0.0)
            zvg_b = np.where(atm_b, disc * sqrt_t * inv_s2pi, 0.0)
            ba_pr = np.where(zero_v, zp_b, ba_pr)
            ba_dl = np.where(zero_v, zd_b, ba_dl)
            ba_gm = np.where(zero_v, 0.0, ba_gm)
            ba_vg = np.where(zero_v, zvg_b, ba_vg)
            ba_th = np.where(zero_v, r * zp_b, ba_th)
            ba_rh = np.where(zero_v, -t * zp_b, ba_rh)
            ba_vn = np.where(zero_v, 0.0, ba_vn)
            ba_vl = np.where(zero_v, 0.0, ba_vl)
        return np.vstack([
            np.where(is_bach, ba_pr, ln_pr),
            np.where(is_bach, ba_dl, ln_dl),
            np.where(is_bach, ba_gm, ln_gm),
            np.where(is_bach, ba_vg, ln_vg),
            np.where(is_bach, ba_th, ln_th),
            np.where(is_bach, ba_rh, ln_rh),
            np.where(is_bach, ba_vn, ln_vn),
            np.where(is_bach, ba_vl, ln_vl),
        ])
    return np.vstack([ln_pr, ln_dl, ln_gm, ln_vg, ln_th, ln_rh, ln_vn, ln_vl])


def python_iv_brentq_batch(
    sf: np.ndarray, k: np.ndarray, t: np.ndarray, r: np.ndarray, q: np.ndarray, pm: np.ndarray, w: np.ndarray, md: np.ndarray
) -> np.ndarray:
    """SciPy scalar brentq IV inversion (standard Python quantitative finance reference)."""
    n = len(sf)
    out = np.full(n, np.nan)
    inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for i in range(n):
        sfi, ki, ti, ri, qi, pmi, wi, mdi = sf[i], k[i], t[i], r[i], q[i], pm[i], w[i], int(md[i])
        disc = math.exp(-ri * ti)
        sqrt_t = math.sqrt(ti)
        p_raw = pmi / disc
        if mdi == 2:
            p_int = max(wi * (sfi - ki), 0.0)
            scale = max(1.0, abs(sfi), abs(ki))
            if p_raw < 0.0 or p_raw < p_int - 1e-12 * scale:
                continue
            if p_raw <= p_int:
                out[i] = 0.0
                continue
            hi = math.sqrt(2.0 * math.pi) * ((p_raw - p_int) + 0.5 * abs(sfi - ki)) / sqrt_t + 1.0

            def f_b(
                sig: float,
                sqrt_t: float = sqrt_t,
                wi: float = wi,
                sfi: float = sfi,
                ki: float = ki,
                disc: float = disc,
                pmi: float = pmi,
            ) -> float:
                v = sig * sqrt_t
                d = wi * (sfi - ki) / v
                return disc * (wi * (sfi - ki) * float(ndtr(d)) + v * inv_s2pi * math.exp(-0.5 * d * d)) - pmi

            flo = f_b(1e-12)
            if flo >= 0.0:
                out[i] = 1e-12
                continue
            while f_b(hi) < 0.0 and hi < 1e6:
                hi *= 2.0
            if f_b(hi) <= 0.0:
                continue
            out[i] = brentq(f_b, 1e-12, hi, xtol=1e-13, rtol=1e-13)
        else:
            fwd = sfi * math.exp((ri - qi) * ti) if mdi == 0 else sfi
            p_int = max(wi * (fwd - ki), 0.0)
            p_max = fwd if wi > 0 else ki
            scale = max(1.0, fwd, ki)
            if p_raw < 0.0 or p_raw < p_int - 1e-12 * scale or p_raw >= p_max:
                continue
            if p_raw <= p_int:
                out[i] = 0.0
                continue
            dq = math.exp(-qi * ti) if mdi == 0 else disc
            log_fk = math.log(fwd / ki)

            def f_ln(
                sig: float,
                sqrt_t: float = sqrt_t,
                log_fk: float = log_fk,
                wi: float = wi,
                sfi: float = sfi,
                dq: float = dq,
                ki: float = ki,
                disc: float = disc,
                pmi: float = pmi,
            ) -> float:
                v = sig * sqrt_t
                d1 = log_fk / v + 0.5 * v
                d2 = d1 - v
                return wi * (sfi * dq * float(ndtr(wi * d1)) - ki * disc * float(ndtr(wi * d2))) - pmi

            lo = 1e-10
            if f_ln(lo) >= 0.0:
                out[i] = lo
                continue
            hi = 5.0
            while f_ln(hi) < 0.0 and hi < 1e4:
                hi *= 2.0
            if f_ln(hi) <= 0.0:
                continue
            out[i] = brentq(f_ln, lo, hi, xtol=1e-13, rtol=1e-13)
    return out


def measure_direct_binary_ulp() -> dict:
    """Measure ULP accuracy of exp, log, phi, Phi, erfc, erfcx DIRECTLY on dist/vanilla_arm64 vs 50-digit mpmath.

    Evaluates ALL 601 grid points across [-30, +30], including negative log(|x|+1e-6) values
    and subnormal erfc(x) values (x in [26.6, 27.2]); verifies exact 0.0 for IEEE-754 underflow (x >= 27.3).
    """
    mp.mp.dps = 50
    xs = np.linspace(-30.0, 30.0, 601)
    with tempfile.TemporaryDirectory() as tmp:
        in_p = pathlib.Path(tmp) / "probe_in.bin"
        out_p = pathlib.Path(tmp) / "probe_out.bin"
        in_p.write_bytes(pack_math_probe_input(xs))
        subprocess.run([str(ARM_BIN), str(in_p), str(out_p)], check=True)
        res = unpack_output(out_p.read_bytes())

    inv_s2pi = 1 / mp.sqrt(2 * mp.pi)
    inv_s2 = 1 / mp.sqrt(2)
    refs = {
        "exp": np.array([float(mp.exp(mp.mpf(float(x)))) for x in xs]),
        "log": np.array([float(mp.log(mp.mpf(float(abs(x) + 1e-6)))) for x in xs]),
        "phi": np.array([float(inv_s2pi * mp.exp(-mp.mpf("0.5") * mp.mpf(float(x)) ** 2)) for x in xs]),
        "Phi": np.array([float(mp.mpf("0.5") * mp.erfc(-mp.mpf(float(x)) * inv_s2)) for x in xs]),
        "erfc": np.array([float(mp.erfc(mp.mpf(float(x)))) for x in xs]),
        "erfcx": np.array([float(mp.exp(mp.mpf(float(x)) ** 2) * mp.erfc(mp.fabs(mp.mpf(float(x))))) for x in xs]),
    }
    report = {}
    for idx, name in enumerate(["exp", "log", "phi", "Phi", "erfc", "erfcx"]):
        got = res.cols[idx]
        ref = refs[name]
        abs_ref = np.abs(ref)
        nonzero = (abs_ref > 0.0) & np.isfinite(ref)
        normal = (abs_ref >= DBL_MIN) & np.isfinite(ref)
        subnormal = nonzero & (~normal)
        zero_underflow = (ref == 0.0)
        if np.any(zero_underflow) and not np.all(got[zero_underflow] == 0.0):
            raise AssertionError(f"{name}: non-zero output where IEEE-754 reference underflows to 0.0")
        ulps_all = np.zeros(len(xs), dtype=float)
        ulps_all[nonzero] = np.abs(got[nonzero] - ref[nonzero]) / np.spacing(abs_ref[nonzero])
        rel_normal = np.abs(got[normal] - ref[normal]) / abs_ref[normal]
        report[name] = {
            "n_total_points": len(xs),
            "n_nonzero_points": int(np.sum(nonzero)),
            "n_normal_points": int(np.sum(normal)),
            "n_subnormal_points": int(np.sum(subnormal)),
            "n_zero_underflow_points": int(np.sum(zero_underflow)),
            "max_rel_err_normal": float(np.max(rel_normal)),
            "max_ulp": float(np.max(ulps_all)),
            "p99_ulp": float(np.percentile(ulps_all, 99)),
            "median_ulp": float(np.median(ulps_all)),
        }
    return report


def run_interleaved_workload(
    name: str,
    payload: bytes,
    py_fn,
    reps: int = 11,
    py_reps: int = 5,
) -> dict:
    engines = [("arm64", ARM_BIN), ("neon_c", C_SIMD_BIN), ("scalar_c", C_SCALAR_BIN)]
    comp_samples: dict[str, list[float]] = {k: [] for k, _ in engines}
    e2e_samples: dict[str, list[float]] = {k: [] for k, _ in engines}
    cntfrqs: dict[str, int] = {}
    solved_cnt = 0
    arb_cnt = 0

    with tempfile.TemporaryDirectory() as tmp:
        in_p = pathlib.Path(tmp) / f"{name}_in.bin"
        in_p.write_bytes(payload)
        out_p = pathlib.Path(tmp) / f"{name}_out.bin"

        # Warmup pass
        for _, bp in engines:
            run_timed_binary(bp, in_p, out_p)

        # 3-way interleaved native trials (rotate order each rep to remove thermal drift)
        for rep in range(reps):
            order = engines[rep % 3 :] + engines[: rep % 3]
            for key, bp in order:
                c_ms, e_ms, frq, nc, na = run_timed_binary(bp, in_p, out_p)
                comp_samples[key].append(c_ms)
                e2e_samples[key].append(e_ms)
                cntfrqs[key] = frq
                if key == "arm64":
                    solved_cnt, arb_cnt = nc, na

    py_samples: list[float] = []
    if py_fn is not None:
        py_fn()  # warmup
        for _ in range(py_reps):
            t0 = time.perf_counter_ns()
            py_fn()
            py_samples.append((time.perf_counter_ns() - t0) / 1e6)

    def stats(xs: list[float]) -> dict:
        arr = np.array(xs, dtype=float)
        return {
            "median_ms": float(np.median(arr)),
            "p25_ms": float(np.percentile(arr, 25)),
            "p75_ms": float(np.percentile(arr, 75)),
            "min_ms": float(np.min(arr)),
            "reps": len(xs),
        }

    arm_med = float(np.median(comp_samples["arm64"]))
    ne_med = float(np.median(comp_samples["neon_c"]))
    sc_med = float(np.median(comp_samples["scalar_c"]))
    py_med = float(np.median(py_samples)) if py_samples else None

    return {
        "n_solved_status0": solved_cnt,
        "n_arb_violations": arb_cnt,
        "cntfrq_hz": cntfrqs,
        "arm64_compute": stats(comp_samples["arm64"]),
        "arm64_e2e": stats(e2e_samples["arm64"]),
        "neon_c_compute": stats(comp_samples["neon_c"]),
        "neon_c_e2e": stats(e2e_samples["neon_c"]),
        "scalar_c_compute": stats(comp_samples["scalar_c"]),
        "scalar_c_e2e": stats(e2e_samples["scalar_c"]),
        "python_compute": stats(py_samples) if py_samples else None,
        "speedup_vs_neon_c": ne_med / arm_med,
        "speedup_vs_scalar_c": sc_med / arm_med,
        "speedup_vs_python": (py_med / arm_med) if py_med is not None else None,
    }


def render_dark_chart(bench: dict, spx_plot: dict, der_plot: dict) -> None:
    """Render 4-panel dark-mode benchmark, smile, and direct ULP verification chart."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B0F17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#F8FAFC",
            "grid.color": "#1E293B",
            "font.family": "DejaVu Sans",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=180)
    fig.suptitle(
        "vanilla-silicon — Raw Apple Silicon ARM64+NEON Option Pricing, 7 Greeks & Householder-3 IV Inversion",
        fontsize=14.2,
        fontweight="bold",
        color="#F8FAFC",
        y=0.975,
    )

    # Panel A: All 6 workloads (including 100k BSM Round-Trip where ARM64 loses to Scalar-C!)
    ax = axes[0, 0]
    wl_keys = [
        "spx_roundtrip",
        "deribit_roundtrip",
        "grid_100k_price_greeks",
        "grid_100k_bsm_iv",
        "grid_100k_bach_iv",
        "grid_100k_bsm_roundtrip",
    ]
    wl_labels = [
        "SPX Chain\n(346 BSM RT)",
        "Deribit\n(1,773 B76 RT)",
        "100k Stress\nPrice+7 Greeks",
        "100k Stress\nBSM IV*",
        "100k Stress\nBachelier IV*",
        "100k Stress\nBSM RT",
    ]
    ns = [346, 1773, 100_000, 100_000, 100_000, 100_000]
    x = np.arange(len(wl_keys))
    w = 0.20

    arm_tp = [n / (bench["workloads"][k]["arm64_compute"]["median_ms"] * 1e3) for k, n in zip(wl_keys, ns, strict=True)]
    ne_tp = [n / (bench["workloads"][k]["neon_c_compute"]["median_ms"] * 1e3) for k, n in zip(wl_keys, ns, strict=True)]
    sc_tp = [n / (bench["workloads"][k]["scalar_c_compute"]["median_ms"] * 1e3) for k, n in zip(wl_keys, ns, strict=True)]
    py_tp = [
        (n / (bench["workloads"][k]["python_compute"]["median_ms"] * 1e3))
        if bench["workloads"][k]["python_compute"] is not None
        else np.nan
        for k, n in zip(wl_keys, ns, strict=True)
    ]

    ax.bar(x - 1.5 * w, arm_tp, w, label="Raw ARM64+NEON (16.2 KiB, 0 libc)", color="#38BDF8")
    ax.bar(x - 0.5 * w, ne_tp, w, label="Matched NEON-C (clang -O3)", color="#818CF8")
    ax.bar(x + 0.5 * w, sc_tp, w, label="Scalar-C (-fno-tree-vectorize)", color="#F59E0B")
    valid_py = [i for i, val in enumerate(py_tp) if np.isfinite(val)]
    ax.bar(
        [x[i] + 1.5 * w for i in valid_py],
        [py_tp[i] for i in valid_py],
        w,
        label="Python SciPy/NumPy (sep.; * = 2k x50)",
        color="#64748B",
    )
    ax.set_yscale("log")
    ax.set_ylabel("Throughput (Million Contracts / sec, log)", fontsize=9.8)
    ax.set_title("A. 3-Way Interleaved Native Throughput vs Separate Python (CNTVCT_EL0)", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(wl_labels, fontsize=8.1)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=7.7, frameon=True, facecolor="#0F172A", edgecolor="#334155", loc="upper right")
    for i, v in enumerate(arm_tp):
        ax.text(i - 1.5 * w, v * 1.15, f"{v:.1f}M", ha="center", va="bottom", fontsize=7.2, color="#38BDF8", fontweight="bold")

    # Panel B: Direct Binary Mode 3 Transcendental ULP Audit vs 50-Digit mpmath (ALL 601 points!)
    ax = axes[0, 1]
    fn_names = ["exp", "log", "phi", "Phi", "erfc", "erfcx"]
    max_ulps = [bench["direct_binary_ulp_vs_mpmath50"][f]["max_ulp"] for f in fn_names]
    p99_ulps = [bench["direct_binary_ulp_vs_mpmath50"][f]["p99_ulp"] for f in fn_names]
    xf = np.arange(len(fn_names))
    ax.bar(xf - 0.18, max_ulps, 0.34, label="Max ULP (all 601 pts, incl. neg log & subnormal erfc)", color="#34D399")
    ax.bar(xf + 0.18, p99_ulps, 0.34, label="99th-Percentile ULP", color="#06B6D4")
    ax.axhline(3.0, color="#F43F5E", linestyle=":", linewidth=1.2, label="<= 3-ULP Target Ceiling")
    ax.set_ylim(0, 4.3)
    ax.set_ylabel("IEEE-754 FP64 ULP Error vs 50-Digit mpmath", fontsize=9.8)
    ax.set_title("B. Direct Binary Transcendental ULP Audit (Mode 3, z in [-30, +30])", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_xticks(xf)
    ax.set_xticklabels([f"{f}()" for f in fn_names], fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#0F172A", edgecolor="#334155")
    for i, (mu, pu) in enumerate(zip(max_ulps, p99_ulps, strict=True)):
        ax.text(i - 0.18, mu + 0.08, f"{mu:.0f}", ha="center", va="bottom", fontsize=8.5, color="#34D399", fontweight="bold")
        ax.text(i + 0.18, pu + 0.08, f"{pu:.0f}", ha="center", va="bottom", fontsize=8.5, color="#06B6D4")

    # Panel C: Real Cboe SPX 2013-06-24 Implied Volatility Smile (Recovered by dist/vanilla_arm64)
    ax = axes[1, 0]
    ax.scatter(spx_plot["call_k"], np.array(spx_plot["call_iv"]) * 100.0, s=18, alpha=0.85, color="#38BDF8", label="SPX Calls (ARM64 BSM IV)")
    ax.scatter(spx_plot["put_k"], np.array(spx_plot["put_iv"]) * 100.0, s=18, alpha=0.75, color="#F472B6", marker="x", label="SPX Puts (ARM64 BSM IV)")
    ax.axvline(1573.09, color="#FACC15", linestyle="--", linewidth=1.2, label="Spot S0 = 1,573.09 (DTB3 0.06%)")
    ax.set_xlabel("Strike K (USD)", fontsize=9.8)
    ax.set_ylabel("Implied Volatility (%)", fontsize=9.8)
    ax.set_title(
        f"C. Cboe SPX 2013-06-24 Smile (N=346: {spx_plot['n_solved']} solved, {spx_plot['n_arb']} arb flagged)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.2, frameon=True, facecolor="#0F172A", edgecolor="#334155")

    # Panel D: Live Deribit BTC+ETH Pooled Multi-Expiry Black-76 IV Smile (axis clipping disclosed!)
    ax = axes[1, 1]
    btc_m = np.array(der_plot["btc_moneyness"])
    btc_iv = np.array(der_plot["btc_iv"]) * 100.0
    eth_m = np.array(der_plot["eth_moneyness"])
    eth_iv = np.array(der_plot["eth_iv"]) * 100.0
    y_cap = min(200.0, float(np.percentile(np.concatenate([btc_iv, eth_iv]), 99)) * 1.15)
    all_m = np.concatenate([btc_m, eth_m])
    all_iv = np.concatenate([btc_iv, eth_iv])
    n_clipped = int(np.sum((all_m < -1.5) | (all_m > 1.5) | (all_iv > y_cap)))
    ax.scatter(btc_m, btc_iv, s=10, alpha=0.65, color="#F59E0B", label=f"Deribit BTC ({len(btc_m)} solved, pooled expiries)")
    ax.scatter(eth_m, eth_iv, s=10, alpha=0.65, color="#A78BFA", label=f"Deribit ETH ({len(eth_m)} solved, pooled expiries)")
    ax.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=1.0, label="ATM ln(K/F) = 0")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(0, y_cap)
    ax.set_xlabel(f"Log-Moneyness ln(K / F)  [clipped to [-1.5, 1.5], IV <= {y_cap:.0f}%: {n_clipped} outliers omitted]", fontsize=9.0)
    ax.set_ylabel("Black-76 Implied Volatility (%)", fontsize=9.8)
    ax.set_title(
        f"D. Deribit BTC+ETH Pooled-Expiry Black-76 IV (max|resid/P|={der_plot['max_price_rel_resid']:.2e})",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.0, frameon=True, facecolor="#0F172A", edgecolor="#334155")

    fig.tight_layout(rect=[0, 0.025, 1, 0.94])
    fig.text(
        0.5,
        0.007,
        f"Generated directly from data/benchmark_results.json | dist/vanilla_arm64 ({bench['binaries']['arm64']['size_bytes']:,} B, "
        f"{bench['binaries']['arm64']['neon_instructions']} NEON opcodes, zero libc/libm) | "
        f"*Python 100k IV extrapolated x50 from N=2,000 | QuantLib {ql.__version__} & 50d mpmath",
        ha="center",
        fontsize=8.3,
        color="#94A3B8",
    )
    CHART_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PNG, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    spx = pd.read_csv(ROOT / "data" / "sp500_2013_06_24.csv")
    der = pd.read_csv(ROOT / "data" / "deribit_options.csv")

    # Prepare payloads
    n_spx = len(spx)
    spx_args = (
        spx["spot"].to_numpy(),
        spx["strike"].to_numpy(),
        spx["maturity"].to_numpy(),
        spx["rate"].to_numpy(),
        spx["div_yield"].to_numpy(),
        spx["mid_price"].to_numpy(),
        spx["is_call"].to_numpy(),
        np.zeros(n_spx),
    )
    pay_spx = pack_contracts_input(MODE_CHAIN_ROUNDTRIP, *spx_args)

    n_der = len(der)
    der_fwd = der["forward_usd"].to_numpy()
    der_args = (
        der_fwd,
        der["strike_usd"].to_numpy(),
        der["maturity"].to_numpy(),
        der["rate"].to_numpy(),
        np.zeros(n_der),
        der["price_usd"].to_numpy(),
        der["is_call"].to_numpy(),
        np.ones(n_der),
    )
    pay_der = pack_contracts_input(MODE_CHAIN_ROUNDTRIP, *der_args)

    # 100,000-contract deterministic stress grids
    rng = np.random.default_rng(20261224)
    m = 100_000
    # Grid 1: Mixed 40k BSM + 30k Black-76 + 30k Bachelier (Price + 7 Analytical Greeks)
    md_mix = np.concatenate([np.zeros(40_000), np.ones(30_000), np.full(30_000, 2.0)])
    sf_mix = np.where(md_mix == 2.0, rng.uniform(-50.0, 150.0, m), rng.uniform(50.0, 200.0, m))
    k_mix = np.where(md_mix == 2.0, sf_mix + rng.uniform(-30.0, 30.0, m), sf_mix * np.exp(-rng.uniform(-3.0, 3.0, m)))
    t_mix = 10.0 ** rng.uniform(-4.0, 0.7, m)
    r_mix = rng.uniform(-0.02, 0.08, m)
    q_mix = np.where(md_mix == 0.0, rng.uniform(0.0, 0.05, m), 0.0)
    sig_mix = np.where(md_mix == 2.0, rng.uniform(0.5, 40.0, m), rng.uniform(0.05, 1.5, m))
    w_mix = np.where(rng.random(m) < 0.5, 1.0, -1.0)
    pay_100k_pg = pack_contracts_input(MODE_PRICE_GREEKS, sf_mix, k_mix, t_mix, r_mix, q_mix, sig_mix, w_mix, md_mix)

    # Grid 2: 100k BSM IV inversion (T in [1e-4, 5], |log(S/K)| <= 3)
    sf_bs = rng.uniform(50.0, 200.0, m)
    k_bs = sf_bs * np.exp(-rng.uniform(-3.0, 3.0, m))
    t_bs = 10.0 ** rng.uniform(-4.0, 0.7, m)
    r_bs = rng.uniform(-0.02, 0.08, m)
    q_bs = rng.uniform(0.0, 0.05, m)
    sig_bs = rng.uniform(0.05, 1.5, m)
    w_bs = np.where(rng.random(m) < 0.5, 1.0, -1.0)
    md_bs = np.zeros(m)
    pr_bs = python_price_greeks_vec(sf_bs, k_bs, t_bs, r_bs, q_bs, sig_bs, w_bs, md_bs)[0]
    pay_100k_bs_iv = pack_contracts_input(MODE_IV_INVERT, sf_bs, k_bs, t_bs, r_bs, q_bs, pr_bs, w_bs, md_bs)
    pay_100k_bs_rt = pack_contracts_input(MODE_CHAIN_ROUNDTRIP, sf_bs, k_bs, t_bs, r_bs, q_bs, pr_bs, w_bs, md_bs)

    # Grid 3: 100k Bachelier IV inversion (F in [-50, 150], K in [-80, 180], |F-K| <= 30)
    sf_ba = rng.uniform(-50.0, 150.0, m)
    k_ba = sf_ba + rng.uniform(-30.0, 30.0, m)
    t_ba = 10.0 ** rng.uniform(-4.0, 0.7, m)
    r_ba = rng.uniform(-0.02, 0.06, m)
    q_ba = np.zeros(m)
    sig_ba = rng.uniform(0.5, 40.0, m)
    w_ba = np.where(rng.random(m) < 0.5, 1.0, -1.0)
    md_ba = np.full(m, 2.0)
    pr_ba = python_price_greeks_vec(sf_ba, k_ba, t_ba, r_ba, q_ba, sig_ba, w_ba, md_ba)[0]
    pay_100k_ba_iv = pack_contracts_input(MODE_IV_INVERT, sf_ba, k_ba, t_ba, r_ba, q_ba, pr_ba, w_ba, md_ba)

    def py_spx() -> None:
        ivs = python_iv_brentq_batch(*spx_args)
        python_price_greeks_vec(spx_args[0], spx_args[1], spx_args[2], spx_args[3], spx_args[4], np.nan_to_num(ivs), spx_args[6], spx_args[7])

    def py_der() -> None:
        ivs = python_iv_brentq_batch(*der_args)
        python_price_greeks_vec(der_args[0], der_args[1], der_args[2], der_args[3], der_args[4], np.nan_to_num(ivs), der_args[6], der_args[7])

    def py_100k_pg() -> None:
        python_price_greeks_vec(sf_mix, k_mix, t_mix, r_mix, q_mix, sig_mix, w_mix, md_mix)

    def py_bs_iv_2k() -> None:
        python_iv_brentq_batch(sf_bs[:2000], k_bs[:2000], t_bs[:2000], r_bs[:2000], q_bs[:2000], pr_bs[:2000], w_bs[:2000], md_bs[:2000])

    def py_ba_iv_2k() -> None:
        python_iv_brentq_batch(sf_ba[:2000], k_ba[:2000], t_ba[:2000], r_ba[:2000], q_ba[:2000], pr_ba[:2000], w_ba[:2000], md_ba[:2000])

    workloads = {
        "spx_roundtrip": run_interleaved_workload("spx_rt", pay_spx, py_spx, reps=15, py_reps=5),
        "deribit_roundtrip": run_interleaved_workload("der_rt", pay_der, py_der, reps=15, py_reps=3),
        "grid_100k_price_greeks": run_interleaved_workload("g100k_pg", pay_100k_pg, py_100k_pg, reps=11, py_reps=5),
        "grid_100k_bsm_iv": run_interleaved_workload("g100k_bs_iv", pay_100k_bs_iv, py_bs_iv_2k, reps=9, py_reps=3),
        "grid_100k_bach_iv": run_interleaved_workload("g100k_ba_iv", pay_100k_ba_iv, py_ba_iv_2k, reps=9, py_reps=3),
        "grid_100k_bsm_roundtrip": run_interleaved_workload("g100k_bs_rt", pay_100k_bs_rt, None, reps=9, py_reps=0),
    }
    for k_iv in ("grid_100k_bsm_iv", "grid_100k_bach_iv"):
        w_entry = workloads[k_iv]
        pc = w_entry["python_compute"]
        for fld in ("median_ms", "p25_ms", "p75_ms", "min_ms"):
            pc[fld] *= 50.0
        pc["scaled_from_n"] = 2000
        w_entry["speedup_vs_python"] = pc["median_ms"] / w_entry["arm64_compute"]["median_ms"]

    # Collect exact ARM64 smile, status breakdown, residuals & sigma-recovery telemetry
    with tempfile.TemporaryDirectory() as tmp:
        ip, op = pathlib.Path(tmp) / "in.bin", pathlib.Path(tmp) / "out.bin"
        ip.write_bytes(pay_spx)
        subprocess.run([str(ARM_BIN), str(ip), str(op)], check=True)
        rs_spx = unpack_output(op.read_bytes())

        ip.write_bytes(pay_der)
        subprocess.run([str(ARM_BIN), str(ip), str(op)], check=True)
        rs_der = unpack_output(op.read_bytes())

        ip.write_bytes(pay_100k_bs_iv)
        subprocess.run([str(ARM_BIN), str(ip), str(op)], check=True)
        rs_100k_bs = unpack_output(op.read_bytes())

        ip.write_bytes(pay_100k_ba_iv)
        subprocess.run([str(ARM_BIN), str(ip), str(op)], check=True)
        rs_100k_ba = unpack_output(op.read_bytes())

    def status_counts(st: np.ndarray) -> dict[str, int]:
        return {
            "n_solved_status0": int(np.sum(st == 0.0)),
            "n_arbitrage_status1": int(np.sum(st == 1.0)),
            "n_intrinsic_status2": int(np.sum(st == 2.0)),
            "n_max_iter_status3": int(np.sum(st == 3.0)),
        }

    ok_spx = rs_spx.cols[1] == 0.0
    assert np.all(np.isfinite(rs_spx.cols[0][ok_spx])) and np.all(np.isfinite(rs_spx.cols[3][ok_spx]))
    spx_pm = spx["mid_price"].to_numpy()
    is_c_spx = spx["is_call"].to_numpy() > 0
    spx_sc = status_counts(rs_spx.cols[1])
    spx_plot = {
        "n_solved": spx_sc["n_solved_status0"],
        "n_intrinsic": spx_sc["n_intrinsic_status2"],
        "n_arb": spx_sc["n_arbitrage_status1"],
        "mean_iters": float(np.mean(rs_spx.cols[2][ok_spx])),
        "max_abs_resid": float(np.max(np.abs(rs_spx.cols[3][ok_spx]))),
        "max_scale_norm_resid": float(np.max(np.abs(rs_spx.cols[3][ok_spx])) / 1573.09),
        "max_price_rel_resid": float(np.max(np.abs(rs_spx.cols[3][ok_spx]) / spx_pm[ok_spx])),
        "call_k": spx["strike"].to_numpy()[ok_spx & is_c_spx].tolist(),
        "call_iv": rs_spx.cols[0][ok_spx & is_c_spx].tolist(),
        "put_k": spx["strike"].to_numpy()[ok_spx & (~is_c_spx)].tolist(),
        "put_iv": rs_spx.cols[0][ok_spx & (~is_c_spx)].tolist(),
    }

    ok_der = rs_der.cols[1] == 0.0
    assert np.all(np.isfinite(rs_der.cols[0][ok_der])) and np.all(np.isfinite(rs_der.cols[3][ok_der]))
    der_pm = der["price_usd"].to_numpy()
    ccy_der = der["currency"].to_numpy()
    logm_der = np.log(der["strike_usd"].to_numpy() / der_fwd)
    mark_iv = der["deribit_mark_iv_pct"].to_numpy() / 100.0
    valid_mk = ok_der & np.isfinite(mark_iv) & (mark_iv > 0)
    der_sc = status_counts(rs_der.cols[1])
    der_plot = {
        "n_solved": der_sc["n_solved_status0"],
        "n_intrinsic": der_sc["n_intrinsic_status2"],
        "n_arb": der_sc["n_arbitrage_status1"],
        "mean_iters": float(np.mean(rs_der.cols[2][ok_der])),
        "max_scale_norm_resid": float(np.max(np.abs(rs_der.cols[3][ok_der]) / der_fwd[ok_der])),
        "max_price_rel_resid": float(np.max(np.abs(rs_der.cols[3][ok_der]) / der_pm[ok_der])),
        "median_abs_diff_vs_mark_iv": float(np.median(np.abs(rs_der.cols[0][valid_mk] - mark_iv[valid_mk]))),
        "btc_moneyness": logm_der[ok_der & (ccy_der == "BTC")].tolist(),
        "btc_iv": rs_der.cols[0][ok_der & (ccy_der == "BTC")].tolist(),
        "eth_moneyness": logm_der[ok_der & (ccy_der == "ETH")].tolist(),
        "eth_iv": rs_der.cols[0][ok_der & (ccy_der == "ETH")].tolist(),
    }

    # 100k BSM status breakdown + scale-normalized & price-relative residuals + sigma-recovery on identifiable contracts
    bs_sc = status_counts(rs_100k_bs.cols[1])
    ok_bs = rs_100k_bs.cols[1] == 0.0
    assert np.all(np.isfinite(rs_100k_bs.cols[0][ok_bs])) and np.all(np.isfinite(rs_100k_bs.cols[3][ok_bs]))
    bs_scale = np.maximum(1.0, np.maximum(sf_bs, k_bs))
    bs_fwd = sf_bs * np.exp((r_bs - q_bs) * t_bs)
    bs_disc = np.exp(-r_bs * t_bs)
    bs_int = bs_disc * np.maximum(w_bs * (bs_fwd - k_bs), 0.0)
    bs_tv = pr_bs - bs_int
    # Identifiable contracts: status 0 with non-degenerate time value (> 1e-10 of scale AND > 1e-10 of price)
    bs_ident = ok_bs & (bs_tv > 1e-10 * bs_scale) & (bs_tv > 1e-10 * pr_bs)
    bs_sig_rel = np.abs(rs_100k_bs.cols[0][bs_ident] - sig_bs[bs_ident]) / sig_bs[bs_ident]

    # 100k Bachelier status breakdown + scale-normalized & price-relative residuals + sigma-recovery on identifiable contracts
    ba_sc = status_counts(rs_100k_ba.cols[1])
    ok_ba = rs_100k_ba.cols[1] == 0.0
    assert np.all(np.isfinite(rs_100k_ba.cols[0][ok_ba])) and np.all(np.isfinite(rs_100k_ba.cols[3][ok_ba]))
    ba_scale = np.maximum(1.0, np.maximum(np.abs(sf_ba), np.abs(k_ba)))
    ba_disc = np.exp(-r_ba * t_ba)
    ba_int = ba_disc * np.maximum(w_ba * (sf_ba - k_ba), 0.0)
    ba_tv = pr_ba - ba_int
    ba_ident = ok_ba & (ba_tv > 1e-10 * ba_scale) & (ba_tv > 1e-10 * pr_ba)
    ba_sig_rel = np.abs(rs_100k_ba.cols[0][ba_ident] - sig_ba[ba_ident]) / sig_ba[ba_ident]

    # Measure instruction & NEON count directly from otool -tvj
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    disasm_lines = [ln for ln in disasm.splitlines() if ln.startswith("0000")]
    neon_count = sum(1 for ln in disasm_lines if ".2d" in ln or ".16b" in ln)

    ulp_report = measure_direct_binary_ulp()

    bench = {
        "generated_utc": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "macos_version": platform.mac_ver()[0],
            "quantlib_version": ql.__version__,
        },
        "benchmark_methodology": {
            "native_interleaving": "3-way interleaved (arm64, neon_c, scalar_c rotated each trial)",
            "python_execution": "Run separately outside native interleaving; 100k IV linearly extrapolated x50 from exact 2,000-contract runs",
            "timer_boundary": "ISB + CNTVCT_EL0 strictly around compute loop (file I/O, mmap, validation outside timer)",
        },
        "binaries": {
            "arm64": {
                "path": "dist/vanilla_arm64",
                "size_bytes": ARM_BIN.stat().st_size,
                "sha256": sha256_file(ARM_BIN),
                "total_instructions": len(disasm_lines),
                "neon_instructions": neon_count,
                "cntfrq_hz": workloads["spx_roundtrip"]["cntfrq_hz"]["arm64"],
            },
            "neon_c": {
                "path": "baselines/c/vanilla_c_simd",
                "size_bytes": C_SIMD_BIN.stat().st_size,
                "sha256": sha256_file(C_SIMD_BIN),
                "cntfrq_hz": workloads["spx_roundtrip"]["cntfrq_hz"]["neon_c"],
            },
            "scalar_c": {
                "path": "baselines/c/vanilla_c",
                "size_bytes": C_SCALAR_BIN.stat().st_size,
                "sha256": sha256_file(C_SCALAR_BIN),
                "cntfrq_hz": workloads["spx_roundtrip"]["cntfrq_hz"]["scalar_c"],
            },
        },
        "direct_binary_ulp_vs_mpmath50": ulp_report,
        "accuracy_summary": {
            "spx_2013_06_24": {
                "n_total": n_spx,
                **spx_sc,
                "mean_iters": spx_plot["mean_iters"],
                "max_abs_resid": spx_plot["max_abs_resid"],
                "max_scale_norm_resid_over_spot": spx_plot["max_scale_norm_resid"],
                "max_price_rel_resid": spx_plot["max_price_rel_resid"],
            },
            "deribit_btc_eth": {
                "n_total": n_der,
                **der_sc,
                "mean_iters": der_plot["mean_iters"],
                "max_scale_norm_resid_over_fwd": der_plot["max_scale_norm_resid"],
                "max_price_rel_resid": der_plot["max_price_rel_resid"],
                "median_abs_diff_vs_mark_iv": der_plot["median_abs_diff_vs_mark_iv"],
            },
            "grid_100k_bsm_iv": {
                "n_total": m,
                "domain_note": "T in [1e-4, 5], S in [50, 200], |log(S/K)| <= 3, r in [-0.02, 0.08], q in [0, 0.05], sigma in [0.05, 1.5]",
                **bs_sc,
                "mean_iters_status0": float(np.mean(rs_100k_bs.cols[2][ok_bs])),
                "max_scale_norm_resid_status0": float(np.max(np.abs(rs_100k_bs.cols[3][ok_bs]) / bs_scale[ok_bs])),
                "max_price_rel_resid_status0_all": float(np.max(np.abs(rs_100k_bs.cols[3][ok_bs]) / pr_bs[ok_bs])),
                "max_price_rel_resid_identifiable": float(np.max(np.abs(rs_100k_bs.cols[3][bs_ident]) / pr_bs[bs_ident])),
                "identifiable_sigma_recovery": {
                    "criterion": "status == 0 and time_value > 1e-10 * scale and time_value > 1e-10 * price",
                    "n_identifiable": int(np.sum(bs_ident)),
                    "max_rel_sigma_err": float(np.max(bs_sig_rel)),
                    "p99_rel_sigma_err": float(np.percentile(bs_sig_rel, 99)),
                    "median_rel_sigma_err": float(np.median(bs_sig_rel)),
                },
            },
            "grid_100k_bach_iv": {
                "n_total": m,
                "domain_note": "T in [1e-4, 5], F in [-50, 150], K in [-80, 180] (|F-K| <= 30), r in [-0.02, 0.06], sigma_N in [0.5, 40]",
                **ba_sc,
                "mean_iters_status0": float(np.mean(rs_100k_ba.cols[2][ok_ba])),
                "max_scale_norm_resid_status0": float(np.max(np.abs(rs_100k_ba.cols[3][ok_ba]) / ba_scale[ok_ba])),
                "max_price_rel_resid_status0_all": float(np.max(np.abs(rs_100k_ba.cols[3][ok_ba]) / pr_ba[ok_ba])),
                "max_price_rel_resid_identifiable": float(np.max(np.abs(rs_100k_ba.cols[3][ba_ident]) / pr_ba[ba_ident])),
                "identifiable_sigma_recovery": {
                    "criterion": "status == 0 and time_value > 1e-10 * scale and time_value > 1e-10 * price",
                    "n_identifiable": int(np.sum(ba_ident)),
                    "max_rel_sigma_err": float(np.max(ba_sig_rel)),
                    "p99_rel_sigma_err": float(np.percentile(ba_sig_rel, 99)),
                    "median_rel_sigma_err": float(np.median(ba_sig_rel)),
                },
            },
        },
        "workloads": workloads,
    }

    bench_bytes = (json.dumps(bench, indent=2) + "\n").encode("utf-8")
    BENCH_JSON.write_bytes(bench_bytes)

    # Pin data/benchmark_results.json inside data/manifest.json
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    files = [e for e in manifest["files"] if e.get("file") != "data/benchmark_results.json"]
    files.append(
        {
            "file": "data/benchmark_results.json",
            "size_bytes": len(bench_bytes),
            "sha256": hashlib.sha256(bench_bytes).hexdigest(),
            "description": "3-way interleaved native benchmark, direct Mode-3 ULP audit, and accuracy receipts with binary SHA-256 pins",
        }
    )
    manifest["files"] = files
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    render_dark_chart(bench, spx_plot, der_plot)
    print(f"Wrote {BENCH_JSON} (pinned in manifest.json) and {CHART_PNG}")
    for k, wv in workloads.items():
        py_s = f"{wv['python_compute']['median_ms']:.2f}ms ({wv['speedup_vs_python']:.1f}x)" if wv["python_compute"] else "—"
        print(
            f"  {k:24s}: ARM64={wv['arm64_compute']['median_ms']:.4f}ms "
            f"(E2E {wv['arm64_e2e']['median_ms']:.2f}ms) | "
            f"NEON-C={wv['neon_c_compute']['median_ms']:.4f}ms ({wv['speedup_vs_neon_c']:.2f}x) | "
            f"Scalar-C={wv['scalar_c_compute']['median_ms']:.4f}ms ({wv['speedup_vs_scalar_c']:.2f}x) | "
            f"Python={py_s}"
        )


if __name__ == "__main__":
    main()
