"""Deterministic exit-code, finiteness (NaN & +/-Inf), overflow, TOCTOU-free aliasing & write-error safety suite."""

from __future__ import annotations

import os
import pathlib
import resource
import signal
import struct
import subprocess
import time

import numpy as np
import pytest

from silicon.protocol import (
    EXIT_ALIAS_GUARD,
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_IN_IO,
    EXIT_OK,
    EXIT_OUT_OPEN,
    EXIT_OUT_WRITE,
    MAGIC_IN,
    MAX_ITER_LIMIT,
    MAX_N,
    MODE_CHAIN_ROUNDTRIP,
    MODE_IV_INVERT,
    MODE_PRICE_GREEKS,
    pack_contracts_input,
    pack_math_probe_input,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALL_BINS = [
    ROOT / "dist" / "vanilla_arm64",
    ROOT / "baselines" / "c" / "vanilla_c_simd",
    ROOT / "baselines" / "c" / "vanilla_c",
]


def _valid_bsm_payload() -> bytes:
    return pack_contracts_input(
        MODE_PRICE_GREEKS,
        np.array([100.0, 105.0]),
        np.array([100.0, 100.0]),
        np.array([0.5, 0.5]),
        np.array([0.04, 0.04]),
        np.array([0.01, 0.01]),
        np.array([0.20, 0.25]),
        np.array([1.0, -1.0]),
        np.array([0.0, 0.0]),
    )


def _large_iv_payload(n: int = 200_000) -> bytes:
    """Create a ~55-75 ms IV workload for testing mid-compute TOCTOU output path swap."""
    return pack_contracts_input(
        MODE_IV_INVERT,
        np.full(n, 100.0),
        np.linspace(80.0, 120.0, n),
        np.full(n, 1.0),
        np.full(n, 0.03),
        np.full(n, 0.01),
        np.full(n, 12.0),
        np.ones(n),
        np.zeros(n),
    )


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_exact_exit_codes_args_io_and_induced_write_failure(
    bin_path: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # Bad argc -> exact EXIT_BAD_ARGS (1)
    assert subprocess.run([str(bin_path)], check=False).returncode == EXIT_BAD_ARGS
    assert subprocess.run([str(bin_path), "only_one"], check=False).returncode == EXIT_BAD_ARGS

    # Missing input file -> exact EXIT_IN_IO (2)
    assert subprocess.run([str(bin_path), str(tmp_path / "missing.bin"), str(tmp_path / "out.bin")], check=False).returncode == EXIT_IN_IO

    # Short (< 64B) input file -> exact EXIT_IN_IO (2)
    short_f = tmp_path / "short.bin"
    short_f.write_bytes(b"\x00" * 32)
    assert subprocess.run([str(bin_path), str(short_f), str(tmp_path / "out.bin")], check=False).returncode == EXIT_IN_IO

    # Unwritable output path -> exact EXIT_OUT_OPEN (4)
    in_f = tmp_path / "valid.bin"
    in_f.write_bytes(_valid_bsm_payload())
    assert subprocess.run([str(bin_path), str(in_f), str(tmp_path / "no_such_dir" / "out.bin")], check=False).returncode == EXIT_OUT_OPEN

    # Induced write failure via RLIMIT_FSIZE=0 + SIGXFSZ=SIG_IGN -> exact EXIT_OUT_WRITE (5)
    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, resource.RLIM_INFINITY))

    rc_write = subprocess.run(
        [str(bin_path), str(in_f), str(tmp_path / "fsize_zero_out.bin")],
        check=False,
        preexec_fn=_limit_fsize,
    ).returncode
    assert rc_write == EXIT_OUT_WRITE, f"{bin_path.name} expected EXIT_OUT_WRITE (5), got {rc_write}"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_exact_aliasing_guard_direct_symlink_hardlink_and_toctou_race(
    bin_path: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Direct path, symlink, hardlink, AND mid-compute TOCTOU swap MUST exit 7 WITHOUT truncating input."""
    orig = _valid_bsm_payload()
    in_f = tmp_path / "chain.bin"
    in_f.write_bytes(orig)

    # 1. Direct same path
    rc1 = subprocess.run([str(bin_path), str(in_f), str(in_f)], check=False).returncode
    assert rc1 == EXIT_ALIAS_GUARD
    assert in_f.read_bytes() == orig, "Input file was modified/truncated on direct aliasing!"

    # 2. Symlink to same inode
    sym_f = tmp_path / "chain_sym.bin"
    os.symlink(in_f, sym_f)
    rc2 = subprocess.run([str(bin_path), str(in_f), str(sym_f)], check=False).returncode
    assert rc2 == EXIT_ALIAS_GUARD
    assert in_f.read_bytes() == orig, "Input file was modified/truncated on symlink aliasing!"

    # 3. Hardlink to same inode
    hard_f = tmp_path / "chain_hard.bin"
    os.link(in_f, hard_f)
    rc3 = subprocess.run([str(bin_path), str(in_f), str(hard_f)], check=False).returncode
    assert rc3 == EXIT_ALIAS_GUARD
    assert in_f.read_bytes() == orig, "Input file was modified/truncated on hardlink aliasing!"

    # 4. Mid-compute TOCTOU race: out_path does NOT exist at process launch, then is linked to in_f
    #    during the compute loop so only the post-open fstat(fd_out) guard (open without O_TRUNC!)
    #    can catch it and protect in_f from truncation.
    race_orig = _large_iv_payload(200_000)
    race_in = tmp_path / "race_in.bin"
    race_in.write_bytes(race_orig)
    race_out = tmp_path / "race_out.bin"
    proc = subprocess.Popen([str(bin_path), str(race_in), str(race_out)])
    # Wait up to 8 ms in 1 ms steps so initial open/stat64/mmap completes while 200k IV is still running.
    deadline = time.monotonic() + 0.008
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.001)
    assert proc.poll() is None, f"{bin_path.name} exited early (rc={proc.returncode}) before TOCTOU link"
    try:
        os.link(race_in, race_out)
    except FileExistsError:
        pass
    rc4 = proc.wait(timeout=15)
    assert race_in.read_bytes() == race_orig, "TOCTOU race truncated input file!"
    assert rc4 == EXIT_ALIAS_GUARD, f"{bin_path.name} mid-compute TOCTOU swap returned rc={rc4}, expected 7"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_exact_header_and_overflow_rejection(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    out_f = tmp_path / "out.bin"
    bad_headers = [
        struct.pack("<8Q", 0xDEADBEEF, 0, 1, 0, 64, 0, 0, 0) + b"\x00" * 64,        # bad magic
        struct.pack("<8Q", MAGIC_IN, 4, 1, 0, 64, 0, 0, 0) + b"\x00" * 64,          # bad mode 4
        struct.pack("<8Q", MAGIC_IN, 0, 0, 0, 64, 0, 0, 0),                         # N == 0
        struct.pack("<8Q", MAGIC_IN, 0, MAX_N + 1, 0, 64, 0, 0, 0),                 # N > MAX_N
        struct.pack("<8Q", MAGIC_IN, 0, (1 << 61) + 1, 0, 64, 0, 0, 0),             # 64-bit mul overflow N
        struct.pack("<8Q", MAGIC_IN, 0, 1, 0, 0, 0, 0, 0) + b"\x00" * 64,           # max_iter == 0
        struct.pack("<8Q", MAGIC_IN, 0, 1, 0, MAX_ITER_LIMIT + 1, 0, 0, 0) + b"\x00" * 64,  # max_iter > 256
        _valid_bsm_payload()[:-8],                                                   # truncated payload
        _valid_bsm_payload() + b"\x00" * 8,                                         # trailing garbage bytes
    ]
    for idx, payload in enumerate(bad_headers):
        in_f = tmp_path / f"bad_hdr_{idx}.bin"
        in_f.write_bytes(payload)
        rc = subprocess.run([str(bin_path), str(in_f), str(out_f)], check=False).returncode
        assert rc == EXIT_BAD_HEADER, f"{bin_path.name} case {idx} returned {rc}, expected {EXIT_BAD_HEADER}"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")], ids=["nan", "pos_inf", "neg_inf"])
def test_strict_finiteness_rejects_nan_and_infs(bin_path: pathlib.Path, bad_val: float, tmp_path: pathlib.Path) -> None:
    """BOTH NaN and +/-Inf MUST exit EXIT_DOMAIN_ERR (8) across Modes 0, 1, 2, 3 and ALL 8 columns."""
    out_f = tmp_path / "out.bin"

    # Mode 3 probe
    in3 = tmp_path / "m3.bin"
    in3.write_bytes(pack_math_probe_input(np.array([0.0, bad_val])))
    assert subprocess.run([str(bin_path), str(in3), str(out_f)], check=False).returncode == EXIT_DOMAIN_ERR

    # Modes 0, 1, 2 across ALL 8 input columns (including w col 6 and model col 7!)
    for mode in (MODE_PRICE_GREEKS, MODE_IV_INVERT, MODE_CHAIN_ROUNDTRIP):
        cols = [
            np.array([100.0]), np.array([100.0]), np.array([0.5]), np.array([0.04]),
            np.array([0.01]), np.array([0.20 if mode == MODE_PRICE_GREEKS else 6.0]),
            np.array([1.0]), np.array([0.0]),
        ]
        for cidx in range(8):
            mut = [c.copy() for c in cols]
            mut[cidx][0] = bad_val
            in_f = tmp_path / f"nf_{mode}_{cidx}.bin"
            in_f.write_bytes(pack_contracts_input(mode, *mut))
            rc = subprocess.run([str(bin_path), str(in_f), str(out_f)], check=False).returncode
            assert rc == EXIT_DOMAIN_ERR, f"{bin_path.name} mode={mode} col={cidx} bad={bad_val}: rc={rc}"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_domain_guards_and_bachelier_negative_allowed(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    out_f = tmp_path / "out.bin"
    domain_bad_cases = [
        # (sf, k, t, r, q, vp, w, md, mode)
        (100.0, 100.0, 0.0, 0.04, 0.0, 0.2, 1.0, 0.0, MODE_PRICE_GREEKS),      # T == 0
        (100.0, 100.0, -0.5, 0.04, 0.0, 0.2, 1.0, 0.0, MODE_PRICE_GREEKS),     # T < 0
        (-10.0, 100.0, 0.5, 0.04, 0.0, 0.2, 1.0, 0.0, MODE_PRICE_GREEKS),      # S <= 0 for BSM
        (100.0, 0.0, 0.5, 0.04, 0.0, 0.2, 1.0, 1.0, MODE_PRICE_GREEKS),        # K <= 0 for Black-76
        (100.0, 100.0, 0.5, 0.04, 0.0, -0.01, 1.0, 0.0, MODE_PRICE_GREEKS),    # sigma < 0
        (100.0, 100.0, 0.5, 0.04, 0.0, 0.2, 0.0, 0.0, MODE_PRICE_GREEKS),      # invalid is_call
        (100.0, 100.0, 0.5, 0.04, 0.0, 0.2, 1.0, 3.0, MODE_PRICE_GREEKS),      # invalid model
    ]
    for idx, (sf, k, t, r, q, vp, w, md, mode) in enumerate(domain_bad_cases):
        in_f = tmp_path / f"dom_{idx}.bin"
        in_f.write_bytes(
            pack_contracts_input(
                mode,
                np.array([sf]), np.array([k]), np.array([t]), np.array([r]),
                np.array([q]), np.array([vp]), np.array([w]), np.array([md]),
            )
        )
        rc = subprocess.run([str(bin_path), str(in_f), str(out_f)], check=False).returncode
        assert rc == EXIT_DOMAIN_ERR, f"{bin_path.name} dom case {idx} returned {rc}, expected {EXIT_DOMAIN_ERR}"

    # Confirm negative forward AND negative strike are explicitly ALLOWED for Bachelier (model == 2)
    in_ok = tmp_path / "bach_neg.bin"
    in_ok.write_bytes(
        pack_contracts_input(
            MODE_PRICE_GREEKS,
            np.array([-25.0]), np.array([-30.0]), np.array([0.5]), np.array([-0.01]),
            np.array([0.0]), np.array([15.0]), np.array([1.0]), np.array([2.0]),
        )
    )
    assert subprocess.run([str(bin_path), str(in_ok), str(out_f)], check=False).returncode == EXIT_OK
