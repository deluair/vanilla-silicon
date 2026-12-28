"""Binary wire protocol, constants, and helpers shared across ARM64, C baselines, and Python tests."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

MAGIC_IN = 0x314E41564C49534E   # "NSILVAN1"
MAGIC_OUT = 0x314F41564C49534E  # "NSILVAO1"

HEADER_BYTES = 64
MAX_N = 500_000
MAX_ITER_LIMIT = 256

# Execution modes
MODE_PRICE_GREEKS = 0
MODE_IV_INVERT = 1
MODE_CHAIN_ROUNDTRIP = 2
MODE_MATH_PROBE = 3

# Option models
MODEL_BSM = 0
MODEL_BLACK76 = 1
MODEL_BACHELIER = 2
MODEL_PER_CONTRACT = 3

# IV solver status codes
STATUS_CONVERGED = 0.0
STATUS_ARBITRAGE = 1.0
STATUS_AT_INTRINSIC = 2.0
STATUS_MAX_ITER = 3.0

# Deterministic process exit codes
EXIT_OK = 0
EXIT_BAD_ARGS = 1
EXIT_IN_IO = 2
EXIT_BAD_HEADER = 3
EXIT_OUT_OPEN = 4
EXIT_OUT_WRITE = 5
EXIT_MMAP_FAIL = 6
EXIT_ALIAS_GUARD = 7
EXIT_DOMAIN_ERR = 8

N_COLS_OUT = {
    MODE_PRICE_GREEKS: 8,    # price, delta, gamma, vega, theta, rho, vanna, volga
    MODE_IV_INVERT: 4,       # sigma_iv, status, iters, price_residual
    MODE_CHAIN_ROUNDTRIP: 12,  # 4 IV cols + 8 price/greeks cols
    MODE_MATH_PROBE: 6,      # exp(x), log(|x|+1e-6), phi(x), Phi(x), erfc(x), erfcx(|x|)
}


def ticks_to_ns(ticks: int, cntfrq_hz: int) -> float:
    """Overflow-safe conversion from raw CNTVCT_EL0 ticks + CNTFRQ_EL0 Hz to nanoseconds."""
    if cntfrq_hz <= 0:
        raise ValueError(f"Invalid CNTFRQ_EL0 frequency: {cntfrq_hz}")
    q, r = divmod(int(ticks), int(cntfrq_hz))
    return q * 1_000_000_000.0 + (r * 1_000_000_000.0) / float(cntfrq_hz)


@dataclass
class KernelResult:
    mode: int
    n_contracts: int
    n_cols: int
    compute_ticks: int
    cntfrq_hz: int
    compute_ns: float
    compute_ms: float
    n_converged: int
    n_arb_violations: int
    cols: np.ndarray  # shape (n_cols, n_contracts), float64


def pack_contracts_input(
    mode: int,
    spot_or_fwd: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray,
    div_yield: np.ndarray,
    vol_or_price: np.ndarray,
    is_call: np.ndarray,
    model: np.ndarray,
    *,
    model_default: int = MODEL_PER_CONTRACT,
    max_iter: int = 64,
    flags: int = 0,
) -> bytes:
    """Pack SoA option contract arrays into the binary input wire format.

    Current native kernels always read per-contract model IDs from column 7 (`MODEL_PER_CONTRACT`)
    and reserve header words `hdr[3]` and `hdr[5..7]`, so non-default `model_default` or non-zero
    `flags` are rejected fail-closed here rather than being silently ignored.
    """
    import numpy as np

    if model_default != MODEL_PER_CONTRACT:
        raise ValueError(
            f"Unsupported model_default={model_default}: native kernels require per-contract "
            f"column-7 model IDs (MODEL_PER_CONTRACT={MODEL_PER_CONTRACT})"
        )
    if flags != 0:
        raise ValueError(f"Unsupported non-zero header flags={flags:#x} (reserved; must be 0)")

    arrs = [
        np.ascontiguousarray(a, dtype="<f8")
        for a in (spot_or_fwd, strike, maturity, rate, div_yield, vol_or_price, is_call, model)
    ]
    n = len(arrs[0])
    if any(len(a) != n for a in arrs):
        raise ValueError("All contract arrays must have identical length")
    hdr = struct.pack(
        "<8Q",
        MAGIC_IN,
        mode,
        n,
        model_default,
        max_iter,
        flags,
        0,
        0,
    )
    return hdr + b"".join(a.tobytes() for a in arrs)


def pack_math_probe_input(x: np.ndarray) -> bytes:
    """Pack Mode 3 transcendental probe input vector."""
    import numpy as np

    arr = np.ascontiguousarray(x, dtype="<f8")
    hdr = struct.pack(
        "<8Q",
        MAGIC_IN,
        MODE_MATH_PROBE,
        len(arr),
        0,
        64,
        0,
        0,
        0,
    )
    return hdr + arr.tobytes()


def unpack_output(raw: bytes) -> KernelResult:
    """Parse binary output buffer into KernelResult."""
    import numpy as np

    if len(raw) < HEADER_BYTES:
        raise ValueError(f"Output buffer too short: {len(raw)} bytes")
    magic, mode, n, n_cols, ticks, cntfrq, n_conv, n_arb = struct.unpack_from("<8Q", raw, 0)
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {magic:#x}")
    expected_bytes = HEADER_BYTES + n_cols * n * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {expected_bytes}")
    arr = np.frombuffer(raw, dtype="<f8", offset=HEADER_BYTES).reshape((n_cols, n)).copy()
    ns = ticks_to_ns(ticks, cntfrq)
    return KernelResult(
        mode=mode,
        n_contracts=n,
        n_cols=n_cols,
        compute_ticks=ticks,
        cntfrq_hz=cntfrq,
        compute_ns=ns,
        compute_ms=ns / 1e6,
        n_converged=n_conv,
        n_arb_violations=n_arb,
        cols=arr,
    )


def run_binary(binary_path: pathlib.Path, payload: bytes) -> KernelResult:
    """Run any compiled kernel binary (ARM64, NEON-C, Scalar-C) on payload bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = pathlib.Path(tmpdir) / "in.bin"
        out_p = pathlib.Path(tmpdir) / "out.bin"
        in_p.write_bytes(payload)
        proc = subprocess.run([str(binary_path), str(in_p), str(out_p)], check=False, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{binary_path.name} exited with rc={proc.returncode} stderr={proc.stderr.decode(errors='replace')}"
            )
        return unpack_output(out_p.read_bytes())
