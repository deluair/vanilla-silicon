"""Cross-OS pure-Python unit tests for silicon/arm64.py, macho.py, protocol.py, build determinism, and manifest parity."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct

import numpy as np
import pytest

from scripts.fetch_data import MANIFEST_CITATIONS, SPX_DTB3_DISCOUNT, SPX_R
from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.build_vanilla import build_vanilla_binary
from silicon.macho import emit_macho_arm64
from silicon.protocol import (
    HEADER_BYTES,
    MAGIC_OUT,
    MODE_PRICE_GREEKS,
    MODEL_BSM,
    MODEL_PER_CONTRACT,
    pack_contracts_input,
    ticks_to_ns,
    unpack_output,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_arm64_sp_and_xzr_sentinels_are_distinct_and_encoded_correctly() -> None:
    assert SP is not XZR
    assert SP != XZR
    assert SP != 31
    assert XZR != 31

    asm = Arm64Asm()
    asm.mov(0, XZR)          # ORR X0, XZR, XZR -> 0xAA1F03E0 (NOT ADD X0, SP, #0!)
    asm.mov(0, SP)           # ADD X0, SP, #0   -> 0x910003E0
    asm.mov(SP, 0)           # ADD SP, X0, #0   -> 0x9100001F
    asm.cmp_imm(SP, 16)      # SUBS XZR, SP, #16 -> 0xF10043FF
    asm.neg(0, 1)            # SUB X0, XZR, X1  -> 0xCB0103E0
    asm.stp_pre(FP, LR, SP, -16)

    assert asm.words[0] == 0xAA1F03E0
    assert asm.words[1] == 0x910003E0
    assert asm.words[2] == 0x9100001F
    assert asm.words[3] == 0xF10043FF
    assert asm.words[4] == 0xCB0103E0
    assert asm.words[5] == 0xA9BF7BFD


def test_arm64_rejects_illegal_reg31_and_raw_31_operands() -> None:
    asm = Arm64Asm()
    # Direct SP <-> XZR moves have no single-instruction encoding
    with pytest.raises(ValueError):
        asm.mov(SP, XZR)
    with pytest.raises(ValueError):
        asm.mov(XZR, SP)
    # Raw integer 31 must be rejected everywhere (must pass explicit SP or XZR)
    with pytest.raises(ValueError):
        asm.add_imm(0, 31, 0)
    with pytest.raises(ValueError):
        asm.ldr(0, 31, 0)
    # XZR is illegal in SP-only positions (ADD/SUB imm, memory base)
    with pytest.raises(ValueError):
        asm.add_imm(0, XZR, 8)
    with pytest.raises(ValueError):
        asm.sub_imm(XZR, SP, 16)
    with pytest.raises(ValueError):
        asm.ldr(0, XZR, 0)
    with pytest.raises(ValueError):
        asm.stp_pre(FP, LR, XZR, -16)
    # SP is illegal in XZR-only positions (SUB/SUBS shifted-reg, ADDS/SUBS dest)
    with pytest.raises(ValueError):
        asm.subs(SP, 0, 1)
    with pytest.raises(ValueError):
        asm.sub(0, SP, 1)
    with pytest.raises(ValueError):
        asm.adds_imm(SP, 0, 1)
    with pytest.raises(ValueError):
        asm.subs_imm(SP, 0, 1)


def test_arm64_branch_range_and_alignment_checks() -> None:
    asm = Arm64Asm()
    asm.b("target")
    asm.bl("target")
    _, _, b_patch = asm._fixups[0]
    _, _, bl_patch = asm._fixups[1]

    # Exact ±128 MiB boundaries succeed
    assert b_patch(-(1 << 27)) == (0x14000000 | (((-(1 << 27)) >> 2) & 0x3FFFFFF))
    assert b_patch((1 << 27) - 4) == (0x14000000 | ((((1 << 27) - 4) >> 2) & 0x3FFFFFF))
    assert bl_patch(-(1 << 27)) == (0x94000000 | (((-(1 << 27)) >> 2) & 0x3FFFFFF))
    assert bl_patch((1 << 27) - 4) == (0x94000000 | ((((1 << 27) - 4) >> 2) & 0x3FFFFFF))

    # Out-of-range or misaligned offsets raise ValueError
    for bad_off in (-(1 << 27) - 4, 1 << 27, 2, -2):
        with pytest.raises(ValueError):
            b_patch(bad_off)
        with pytest.raises(ValueError):
            bl_patch(bad_off)


def test_macho_emitter_with_and_without_bss(tmp_path: pathlib.Path) -> None:
    asm = Arm64Asm()
    asm.movz(0, 0)
    asm.ret()
    raw_code, code_len = asm.assemble()

    for bss in (0, 4096):
        out = tmp_path / f"probe_bss_{bss}"
        info = emit_macho_arm64(raw_code, code_len, out, identifier=f"probe_{bss}", bss_size=bss)
        blob = out.read_bytes()
        assert info["total_bytes"] == len(blob)
        assert info["sha256"] == hashlib.sha256(blob).hexdigest()
        magic, cputype, _, filetype, ncmds = struct.unpack_from("<IIIII", blob, 0)
        assert (magic, cputype, filetype) == (0xFEEDFACF, 0x0100000C, 2)
        assert ncmds == (11 if bss > 0 else 10)
        assert b"__DATA" in blob if bss > 0 else b"__DATA" not in blob


def test_protocol_validation_and_ticks_conversion() -> None:
    # Overflow-safe large tick count
    ns = ticks_to_ns(24_000_000 * 10**9 + 12_000_000, 24_000_000)
    assert math.isclose(ns, 1e18 + 5e8, rel_tol=1e-15)
    with pytest.raises(ValueError):
        ticks_to_ns(10, 0)

    ones = np.ones(2)
    zeros = np.zeros(2)
    # Valid default pack succeeds
    payload = pack_contracts_input(MODE_PRICE_GREEKS, ones, ones, ones, zeros, zeros, ones, ones, zeros)
    assert len(payload) == HEADER_BYTES + 8 * 2 * 8

    # Unsupported model_default and non-zero flags fail closed
    with pytest.raises(ValueError, match="model_default"):
        pack_contracts_input(
            MODE_PRICE_GREEKS, ones, ones, ones, zeros, zeros, ones, ones, zeros, model_default=MODEL_BSM
        )
    with pytest.raises(ValueError, match="flags"):
        pack_contracts_input(
            MODE_PRICE_GREEKS,
            ones,
            ones,
            ones,
            zeros,
            zeros,
            ones,
            ones,
            zeros,
            model_default=MODEL_PER_CONTRACT,
            flags=1,
        )
    with pytest.raises(ValueError, match="identical length"):
        pack_contracts_input(MODE_PRICE_GREEKS, np.ones(3), ones, ones, zeros, zeros, ones, ones, zeros)

    # unpack_output validation & round-trip
    with pytest.raises(ValueError, match="too short"):
        unpack_output(b"\x00" * 16)
    with pytest.raises(ValueError, match="magic"):
        unpack_output(struct.pack("<8Q", 0xBAD, 0, 1, 1, 1, 24_000_000, 1, 0) + b"\x00" * 8)
    with pytest.raises(ValueError, match="mismatch"):
        unpack_output(struct.pack("<8Q", MAGIC_OUT, 0, 2, 1, 1, 24_000_000, 2, 0) + b"\x00" * 8)

    valid_out = struct.pack("<8Q", MAGIC_OUT, 0, 2, 1, 24, 24_000_000, 2, 0) + struct.pack("<2d", 1.5, 2.5)
    parsed = unpack_output(valid_out)
    assert parsed.n_contracts == 2
    assert parsed.compute_ns == pytest.approx(1000.0)
    assert parsed.cols.tolist() == [[1.5, 2.5]]


def test_build_vanilla_bit_exact_reproducibility(tmp_path: pathlib.Path) -> None:
    rebuilt = tmp_path / "vanilla_arm64"
    info = build_vanilla_binary(rebuilt)
    disk = ROOT / "dist" / "vanilla_arm64"
    bench = json.loads((ROOT / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert rebuilt.read_bytes() == disk.read_bytes()
    assert info["total_bytes"] == bench["binaries"]["arm64"]["size_bytes"]
    assert info["sha256"] == bench["binaries"]["arm64"]["sha256"]


def test_manifest_citations_dtb3_rate_and_third_party_license_notice() -> None:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["citations"] == list(MANIFEST_CITATIONS)
    assert any("DTB3" in c for c in manifest["citations"])

    expected_r = -(365.0 / 91.0) * math.log(1.0 - SPX_DTB3_DISCOUNT * (91.0 / 360.0))
    assert SPX_R == expected_r
    assert manifest["spx_chain"]["rate"] == expected_r

    tp = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "data/RND_1.2.tar.gz" in tp
    assert "GPL (>= 2)" in tp
