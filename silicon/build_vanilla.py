#!/usr/bin/env python3
"""Raw Apple Silicon ARM64 + 128-bit NEON FP64 Mach-O emitter for vanilla-silicon.

Emits a standalone macOS Apple Silicon executable (`dist/vanilla_arm64`, <= 65,536 B)
directly from pure-Python 32-bit AArch64 instruction words:
  - Zero C compiler, zero assembler, zero linker, zero libc/libm imports (`nm -u` empty)
  - Direct XNU BSD syscalls (`svc #0x80`), TOCTOU-free descriptor-based `(st_dev, st_ino)`
    input==output aliasing guard (open without `O_TRUNC` -> `fstat64` -> `ftruncate`),
    strict IEEE-754 finiteness (`0x7FF`) + domain validation
  - Hardware `ISB` + `CNTVCT_EL0` / `CNTFRQ_EL0` compute-only cycle/tick timing
  - 2-wide NEON FP64 transcendentals:
      * `_neon_exp_2d`  (Cody-Waite split + degree-13 Horner FMA + split-k subnormals/overflow -> <= 1 ULP)
      * `_neon_log_2d`  (subnormal-safe centered mantissa + degree-19 odd Horner -> <= 2 ULP)
      * `_neon_erfcx_2d` (Cody 1969 Table I/II + 36-step 2-wide Laplace CF + cancellation-free tail ratio)
      * `_neon_norm_pdf_cdf_2d` (1-FMA 106-bit Dekker exact-square + fused erfcx -> <= 3 ULP vs 50-digit mpmath)
  - Modes:
      * Mode 0: Vectorized NEON `.2d` Pricing + 7 Analytical Greeks
                (Price, Delta, Gamma, Vega, Theta, Rho, Vanna, Volga)
                for Black-Scholes-Merton (1973), Black-76 Futures (1976), & Bachelier Normal (1900)
      * Mode 1: SIMD-vectorized 2-wide NEON 3rd-order Householder + safeguarded bracket IV inversion
                with strict no-arbitrage bounds & log-price deep-OTM formulation
      * Mode 2: Full Chain Round-Trip (IV inversion -> Reprice + 7 Analytical Greeks)
      * Mode 3: Direct binary ULP probe (`exp`, `log`, `phi`, `Phi`, `erfc`, `erfcx`)
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.protocol import (
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_MMAP_FAIL,
    HEADER_BYTES,
    MAGIC_IN,
    MAGIC_OUT,
    MAX_ITER_LIMIT,
    MAX_N,
)
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_check_alias_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

# Workspace base register (callee-saved across every subroutine; NEVER use x18!)
WS = 28
WS_SIZE = 0x4000  # 16 KiB anonymous scratch arena (1 Apple Silicon page)

# Scalar workspace fields [WS + 0x000 .. 0x1F8]
WS_IN_MAP = 0x000
WS_FILE_SIZE = 0x008
WS_MODE = 0x010
WS_N = 0x018
WS_MAX_ITER = 0x020
WS_OUT_PATH = 0x028
WS_OUT_BUF = 0x030
WS_OUT_BYTES = 0x038
WS_NCOLS_OUT = 0x040
WS_CNTFRQ = 0x048
WS_T0 = 0x050
WS_N_CONV = 0x058
WS_N_ARB = 0x060
WS_IN_DATA = 0x068
WS_OUT_DATA = 0x070
WS_IN_DEV = 0x078
WS_IN_INO = 0x080

# Vector workspace slots [WS + 0x200 .. 0x7F0] (16-byte aligned, single-instruction ldr_q/str_q!)
# Current contract pair inputs
WS_IN_SF = 0x200
WS_IN_K = 0x210
WS_IN_T = 0x220
WS_IN_R = 0x230
WS_IN_Q = 0x240
WS_IN_VP = 0x250  # sigma (Mode 0) or price_mkt (Modes 1, 2)
WS_IN_W = 0x260
WS_IN_MD = 0x270

# Price + 7 Analytical Greeks outputs
WS_OUT_PR = 0x280
WS_OUT_DL = 0x290
WS_OUT_GM = 0x2A0
WS_OUT_VG = 0x2B0
WS_OUT_TH = 0x2C0
WS_OUT_RH = 0x2D0
WS_OUT_VN = 0x2E0
WS_OUT_VL = 0x2F0

# IV outputs
WS_IV_SIG = 0x300
WS_IV_ST = 0x310
WS_IV_IT = 0x320
WS_IV_RES = 0x330

# Temporary vector slots for pricing & IV solvers
WS_T0V = 0x340
WS_T1V = 0x350
WS_T2V = 0x360
WS_T3V = 0x370
WS_T4V = 0x380
WS_T5V = 0x390
WS_T6V = 0x3A0
WS_T7V = 0x3B0
WS_T8V = 0x3C0
WS_T9V = 0x3D0
WS_T10V = 0x3E0
WS_T11V = 0x3F0
WS_T12V = 0x400
WS_T13V = 0x410
WS_T14V = 0x420
WS_T15V = 0x430
WS_T16V = 0x440
WS_T17V = 0x450
WS_T18V = 0x460
WS_T19V = 0x470
WS_T20V = 0x480
WS_T21V = 0x490
WS_T22V = 0x4A0
WS_T23V = 0x4B0
WS_T24V = 0x4C0
WS_T25V = 0x4D0

# Saved backup slots for mixed BS+Bachelier pairs
WS_MIX_SIG = 0x500
WS_MIX_ST = 0x510
WS_MIX_IT = 0x520
WS_MIX_RES = 0x530
WS_MIX_SF = 0x540
WS_MIX_K = 0x550
WS_MIX_MD = 0x560
WS_SAVE_ARB = 0x580
WS_SAVE_PMKT = 0x590

# Mathematical constants
LN2 = math.log(2.0)
LN2_HI = 0.6931471803691238
LN2_LO = 1.9082149292705877e-10
INV_LN2 = 1.0 / LN2
INV_SQRT_2 = 1.0 / math.sqrt(2.0)
SQRT_2 = math.sqrt(2.0)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_PI_2 = math.sqrt(math.pi / 2.0)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
SQRT_2_X_SQRT_PI_2 = SQRT_2 * SQRT_PI_2  # sqrt(pi)
BACH_THRESH = 0.08331547058768630  # phi(1) - Phi(-1)
DEEP_NEG_D = -5.656854249492381  # -4 * sqrt(2)
DEEP_POS_U = 5.656854249492381  # +4 * sqrt(2)


def _vmov(asm: Arm64Asm, vd: int, vs: int) -> None:
    if vd != vs:
        asm.orr_v16b(vd, vs, vs)


def _add_rodata_constants(asm: Arm64Asm) -> None:
    # 1. Table for _neon_exp_2d (16-byte aligned):
    # [0]=-746.0, [16]=709.782712893384, [32]=INV_LN2, [48]=LN2_HI, [64]=LN2_LO,
    # [80]=1023 (int64x2), [96]=+Inf (u64x2), [112..320]=1/13!, ..., 1/1!, 1.0
    exp_tbl = bytearray()
    for v in (-746.0, 709.782712893384, INV_LN2, LN2_HI, LN2_LO):
        exp_tbl.extend(struct.pack("<dd", v, v))
    exp_tbl.extend(struct.pack("<qq", 1023, 1023))
    exp_tbl.extend(struct.pack("<QQ", 0x7FF0000000000000, 0x7FF0000000000000))
    for k in range(13, 0, -1):
        c = 1.0 / math.factorial(k)
        exp_tbl.extend(struct.pack("<dd", c, c))
    exp_tbl.extend(struct.pack("<dd", 1.0, 1.0))
    asm.add_rodata("c_exp_tbl", bytes(exp_tbl), align=16)

    # 2. Table for _neon_log_2d:
    # [0]=sqrt(1/2) bits, [16]=1.0, [32]=LN2, [48]=DBL_MIN (2^-1022), [64]=2^54,
    # [80]=54.0, [96]=-Inf, [112..256]=2/19..2/1
    log_tbl = bytearray()
    log_tbl.extend(struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD))
    log_tbl.extend(struct.pack("<dd", 1.0, 1.0))
    log_tbl.extend(struct.pack("<dd", LN2, LN2))
    log_tbl.extend(struct.pack("<QQ", 0x0010000000000000, 0x0010000000000000))
    log_tbl.extend(struct.pack("<dd", float(1 << 54), float(1 << 54)))
    log_tbl.extend(struct.pack("<dd", 54.0, 54.0))
    log_tbl.extend(struct.pack("<QQ", 0xFFF0000000000000, 0xFFF0000000000000))
    for denom in (19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        c = 2.0 / denom
        log_tbl.extend(struct.pack("<dd", c, c))
    asm.add_rodata("c_log_tbl", bytes(log_tbl), align=16)

    # 3. Cody Table I (9 x 16B = 144B): A[4], (A[0],B[0])..(A[3],B[3])
    cody1 = bytearray()
    for v in (
        1.85777706184603153e-1,
        3.16112374387056560e00,
        2.36012909523441209e01,
        1.13864154151050156e02,
        2.44024637934444173e02,
        3.77485237685302021e02,
        1.28261652607737228e03,
        3.20937758913846947e03,
        2.84423683343917062e03,
    ):
        cody1.extend(struct.pack("<dd", v, v))
    asm.add_rodata("c_cody1", bytes(cody1), align=16)

    # 4. Cody Table II (17 x 16B = 272B): C[8], (C[0],D[0])..(C[7],D[7])
    cody2 = bytearray()
    c_vals = (
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
    )
    d_vals = (
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    )
    cody2.extend(struct.pack("<dd", 2.15311535474403846e-8, 2.15311535474403846e-8))
    for cv, dv in zip(c_vals, d_vals, strict=True):
        cody2.extend(struct.pack("<dd", cv, cv))
        cody2.extend(struct.pack("<dd", dv, dv))
    asm.add_rodata("c_cody2", bytes(cody2), align=16)

    # 5. Master FP64x2 constants table (indexed by offset * 16)
    const_list = [
        ("K_ZERO", 0.0),
        ("K_HALF", 0.5),
        ("K_NHALF", -0.5),
        ("K_ONE", 1.0),
        ("K_TWO", 2.0),
        ("K_NTWO", -2.0),
        ("K_THREE", 3.0),
        ("K_FOUR", 4.0),
        ("K_QUARTER", 0.25),
        ("K_EIGHTH", 0.125),
        ("K_SIXTH", 1.0 / 6.0),
        ("K_T1", 0.46875),
        ("K_INV_SQRT_2", INV_SQRT_2),
        ("K_INV_SQRT_PI", INV_SQRT_PI),
        ("K_INV_SQRT_2PI", INV_SQRT_2PI),
        ("K_SQRT_2PI", SQRT_2PI),
        ("K_SQRT_PI_2", SQRT_PI_2),
        ("K_SQRT_PI", SQRT_2_X_SQRT_PI_2),
        ("K_HALF_LOG_2PI", HALF_LOG_2PI),
        ("K_BACH_THRESH", BACH_THRESH),
        ("K_DEEP_NEG", DEEP_NEG_D),
        ("K_DEEP_POS", DEEP_POS_U),
        ("K_TINY", 1e-300),
        ("K_1E15M", 1e-15),
        ("K_1E14M", 1e-14),
        ("K_1E12M", 1e-12),
        ("K_1E10M", 1e-10),
        ("K_1E6M", 1e-6),
        ("K_099", 0.99),
        ("K_01", 0.1),
        ("K_0499999", 0.499999),
        ("K_N8", -8.0),
        ("K_16", 16.0),
        ("K_101", 1.01),
        ("K_10001", 1.0001),
        ("K_15", 1.5),
        ("K_18", 18.0),
    ]
    ctbl = bytearray()
    for _name, val in const_list:
        ctbl.extend(struct.pack("<dd", val, val))
    # Special bit-pattern vectors at end of table:
    # index 37 = all-ones mask, index 38 = quiet NaN, index 39 = DBL_TRUE_MIN (2^-1074)
    ctbl.extend(struct.pack("<QQ", 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF))
    ctbl.extend(struct.pack("<QQ", 0x7FF8000000000000, 0x7FF8000000000000))
    ctbl.extend(struct.pack("<QQ", 0x0000000000000001, 0x0000000000000001))
    asm.add_rodata("c_const_tbl", bytes(ctbl), align=16)

    # Scalar constants for validation
    asm.add_f64_const("s_one", 1.0)
    asm.add_f64_const("s_negone", -1.0)
    asm.add_f64_const("s_two", 2.0)


# Offset map for c_const_tbl
K_OFF = {
    name: idx * 16
    for idx, name in enumerate(
        [
            "K_ZERO",
            "K_HALF",
            "K_NHALF",
            "K_ONE",
            "K_TWO",
            "K_NTWO",
            "K_THREE",
            "K_FOUR",
            "K_QUARTER",
            "K_EIGHTH",
            "K_SIXTH",
            "K_T1",
            "K_INV_SQRT_2",
            "K_INV_SQRT_PI",
            "K_INV_SQRT_2PI",
            "K_SQRT_2PI",
            "K_SQRT_PI_2",
            "K_SQRT_PI",
            "K_HALF_LOG_2PI",
            "K_BACH_THRESH",
            "K_DEEP_NEG",
            "K_DEEP_POS",
            "K_TINY",
            "K_1E15M",
            "K_1E14M",
            "K_1E12M",
            "K_1E10M",
            "K_1E6M",
            "K_099",
            "K_01",
            "K_0499999",
            "K_N8",
            "K_16",
            "K_101",
            "K_10001",
            "K_15",
            "K_18",
            "K_ALLONES",
            "K_NAN",
            "K_TRUE_MIN",
        ]
    )
}


def _ldk(asm: Arm64Asm, vt: int, kreg: int, name: str) -> None:
    asm.ldr_q(vt, kreg, K_OFF[name])


# ==============================================================================
# PART 1: 2-WIDE NEON FP64 TRANSCENDENTALS (exp, log, erfcx, norm_pdf_cdf)
# ==============================================================================


def _emit_neon_exp_2d(asm: Arm64Asm) -> None:
    """v0.2d = exp(v0.2d) via Cody-Waite split + degree-13 Horner FMA + split-k scaling (<= 1 ULP).

    Handles full IEEE-754 FP64 range including subnormals down to -745.13 and +Inf overflow above 709.78.
    Clobbers v0..v7, x9. Preserves v8..v31, x0..x8, x10..x28.
    """
    asm.label("_neon_exp_2d")
    asm.adr(9, "c_exp_tbl")
    asm.ldp_q(1, 2, 9, 0)       # v1 = -746.0, v2 = +709.782712893384
    asm.fcmgt_2d(7, 1, 0)       # under = (-746.0 > x)
    asm.fcmgt_2d(6, 0, 2)       # over  = (x > 709.782712893384)
    asm.fmax_2d(0, 0, 1)
    asm.fmin_2d(0, 0, 2)

    asm.ldr_q(1, 9, 32)         # INV_LN2
    asm.fmul_2d(2, 0, 1)
    asm.frintn_2d(2, 2)         # kf
    asm.fcvtns_2d(3, 2)         # ki in [-1076, +1024]
    asm.ldp_q(4, 5, 9, 48)      # v4 = LN2_HI, v5 = LN2_LO
    asm.fmls_2d(0, 2, 4)
    asm.fmls_2d(0, 2, 5)        # r

    # Degree-13 Horner FMA with paired loads & 3-reg rotation (zero serial mov.16b!)
    asm.ldr_q(4, 9, 112)        # 1/13!
    acc, r1, r2 = 4, 5, 1
    for off in range(128, 320, 32):
        asm.ldp_q(r1, r2, 9, off)
        asm.fmla_2d(r1, acc, 0)
        asm.fmla_2d(r2, r1, 0)
        acc, r1, r2 = r2, acc, r1
    asm.ldr_q(r1, 9, 320)       # 1.0
    asm.fmla_2d(r1, acc, 0)
    poly_reg = r1               # v5

    # Split k = k1 + k2 so both (k1+1023) and (k2+1023) stay strictly normal in [1, 2046],
    # enabling exact hardware IEEE-754 subnormal rounding for k in [-1075, -1023]!
    asm.sshr_2d(1, 3, 1)        # k1 = ki >> 1
    asm.sub_2d(2, 3, 1)         # k2 = ki - k1
    asm.ldp_q(4, 3, 9, 80)      # v4 = 1023, v3 = +Inf
    asm.add_2d(1, 1, 4)
    asm.shl_2d(1, 1, 52)        # 2^k1
    asm.add_2d(2, 2, 4)
    asm.shl_2d(2, 2, 52)        # 2^k2
    asm.fmul_2d(0, poly_reg, 1)
    asm.fmul_2d(0, 0, 2)

    asm.movi_2d_zero(1)         # 0.0 (zero-latency rename zero-idiom)
    asm.bit_v16b(0, 1, 7)       # under ? 0.0 : res
    asm.bit_v16b(0, 3, 6)       # over ? +Inf : v0
    asm.ret()


def _emit_neon_log_2d(asm: Arm64Asm) -> None:
    """v0.2d = ln(v0.2d) via subnormal-safe centered mantissa + degree-19 odd-series Horner (<= 2 ULP).

    Handles positive subnormals via branchless 2^54 normalization and x == 0 -> -Inf.
    Clobbers v0..v7, x9. Preserves v8..v31, x0..x8, x10..x28.
    """
    asm.label("_neon_log_2d")
    asm.adr(9, "c_log_tbl")
    asm.fcmeq_2d_zero(7, 0)     # is_zero = (x == 0.0)
    asm.ldp_q(1, 3, 9, 48)      # v1 = DBL_MIN (2^-1022), v3 = 2^54
    asm.fcmgt_2d(2, 1, 0)       # is_sub = (DBL_MIN > x)
    asm.fmul_2d(4, 0, 3)        # x * 2^54
    asm.bit_v16b(0, 4, 2)       # x_norm = is_sub ? (x*2^54) : x
    asm.ldp_q(3, 6, 9, 80)      # v3 = 54.0, v6 = -Inf
    asm.movi_2d_zero(4)         # 0.0 (zero-latency rename zero-idiom)
    asm.bsl_v16b(2, 3, 4)       # e_bias = is_sub ? 54.0 : 0.0

    asm.ldp_q(1, 5, 9, 0)       # v1 = sqrt(1/2) bits, v5 = 1.0
    asm.sub_2d(3, 0, 1)
    asm.sshr_2d(3, 3, 52)       # e
    asm.shl_2d(4, 3, 52)
    asm.sub_2d(0, 0, 4)         # m
    asm.scvtf_2d(3, 3)          # ef_raw
    asm.fsub_2d(2, 3, 2)        # ef = ef_raw - e_bias

    asm.fsub_2d(3, 0, 5)        # m - 1.0
    asm.fadd_2d(4, 0, 5)        # m + 1.0
    asm.fdiv_2d(3, 3, 4)        # z
    asm.fmul_2d(4, 3, 3)        # s = z^2

    # Degree-19 odd-series Horner with paired loads & 3-reg rotation (zero serial mov.16b!)
    asm.ldr_q(5, 9, 112)        # 2/19
    acc, r1, r2 = 5, 0, 1
    for off in range(128, 256, 32):
        asm.ldp_q(r1, r2, 9, off)
        asm.fmla_2d(r1, acc, 4)
        asm.fmla_2d(r2, r1, 4)
        acc, r1, r2 = r2, acc, r1
    asm.ldr_q(r1, 9, 256)       # 2.0
    asm.fmla_2d(r1, acc, 4)
    poly_reg = r1               # v5

    asm.ldr_q(1, 9, 32)         # LN2
    asm.fmul_2d(0, 2, 1)
    asm.fmla_2d(0, poly_reg, 3)
    asm.bit_v16b(0, 6, 7)       # is_zero ? -Inf : v0
    asm.ret()


def _emit_neon_erfcx_2d(asm: Arm64Asm) -> None:
    """v0.2d = erfcx(x >= 0), v1.2d = tail_ratio = 1 - sqrt(2)*x * sqrt(pi/2) * erfcx(x).

    Input:  v0.2d = x >= 0, v1.2d = exp(-x^2)
    Output: v0.2d = erfcx(x), v1.2d = tail_ratio (cancellation-free cf/(x+cf) for x > 4.0)
    Clobbers v0..v7, v16..v23, x9..x12. Preserves v8..v15, v24..v31, x0..x8, x13..x28.
    """
    asm.label("_neon_erfcx_2d")
    asm.adr(10, "c_const_tbl")
    _vmov(asm, 16, 0)           # v16 = x
    _vmov(asm, 17, 1)           # v17 = ez = exp(-x^2)

    _ldk(asm, 1, 10, "K_T1")    # 0.46875
    _ldk(asm, 2, 10, "K_FOUR")  # 4.0
    asm.fcmge_2d(18, 1, 16)     # v18 = m_small (0.46875 >= x)
    asm.fcmgt_2d(19, 16, 2)     # v19 = m_tail  (x > 4.0)
    asm.orr_v16b(3, 18, 19)
    asm.not_v16b(20, 3)         # v20 = m_mid = ~(m_small | m_tail)

    asm.movi_2d_zero(21)        # v21 = ex accumulator = 0.0 (zero-latency!)

    # --- Cody Table I (only if any lane <= 0.46875) ---
    asm.fmov_x_d(9, 18)
    asm.umov_x_d1(11, 18)
    asm.orr_reg(9, 9, 11)
    asm.cbz(9, "_erfcx_skip_c1")

    asm.fmin_2d(22, 16, 1)      # xs = min(x, 0.46875)
    asm.fmul_2d(23, 22, 22)     # x2 = xs^2
    asm.adr(11, "c_cody1")
    asm.ldr_q(0, 11, 0)         # p1 = A[4]
    _ldk(asm, 1, 10, "K_ONE")   # q1 = 1.0
    p_r, q_r, tp_r, tq_r = 0, 1, 2, 3
    for idx in range(4):
        asm.ldp_q(tp_r, tq_r, 11, (1 + 2 * idx) * 16)
        asm.fmla_2d(tp_r, p_r, 23)
        asm.fmla_2d(tq_r, q_r, 23)
        p_r, q_r, tp_r, tq_r = tp_r, tq_r, p_r, q_r
    asm.fdiv_2d(0, p_r, q_r)    # P1/Q1
    _ldk(asm, 2, 10, "K_ONE")
    asm.fmls_2d(2, 22, 0)       # 1 - xs * P1/Q1
    _ldk(asm, 3, 10, "K_HALF")
    asm.fmax_2d(3, 17, 3)       # max(ez, 0.5)
    asm.fdiv_2d(4, 2, 3)        # r1
    asm.bit_v16b(21, 4, 18)     # m_small ? r1 : v21
    asm.label("_erfcx_skip_c1")

    # --- Cody Table II (only if any lane in (0.46875, 4.0]) ---
    asm.fmov_x_d(9, 20)
    asm.umov_x_d1(11, 20)
    asm.orr_reg(9, 9, 11)
    asm.cbz(9, "_erfcx_skip_c2")

    _ldk(asm, 2, 10, "K_FOUR")
    asm.fmin_2d(22, 16, 2)      # xm = min(x, 4.0)
    asm.adr(11, "c_cody2")
    asm.ldr_q(0, 11, 0)         # p2 = C[8]
    _ldk(asm, 1, 10, "K_ONE")
    p_r, q_r, tp_r, tq_r = 0, 1, 2, 3
    for idx in range(8):
        asm.ldp_q(tp_r, tq_r, 11, (1 + 2 * idx) * 16)
        asm.fmla_2d(tp_r, p_r, 22)
        asm.fmla_2d(tq_r, q_r, 22)
        p_r, q_r, tp_r, tq_r = tp_r, tq_r, p_r, q_r
    asm.fdiv_2d(4, p_r, q_r)    # r2
    asm.bit_v16b(21, 4, 20)     # m_mid ? r2 : v21
    asm.label("_erfcx_skip_c2")

    # Default tail_ratio = 1.0 - (x * sqrt(pi)) * ex -> v22
    _ldk(asm, 2, 10, "K_SQRT_PI")
    asm.fmul_2d(3, 16, 2)
    _ldk(asm, 22, 10, "K_ONE")
    asm.fmls_2d(22, 3, 21)

    # --- 36-step Laplace CF (only if any lane > 4.0) ---
    asm.fmov_x_d(9, 19)
    asm.umov_x_d1(11, 19)
    asm.orr_reg(9, 9, 11)
    asm.cbz(9, "_erfcx_skip_tail")

    _ldk(asm, 2, 10, "K_FOUR")
    asm.fmax_2d(23, 16, 2)      # xt = max(x, 4.0)
    asm.movi_2d_zero(0)         # cf = 0.0 (zero-latency!)
    asm.movz(9, 36)
    _ldk(asm, 1, 10, "K_18")    # 18.0 = 0.5 * 36 (exact IEEE-754 decrement by 0.5)
    _ldk(asm, 3, 10, "K_HALF")
    asm.label("_erfcx_cf_loop")
    asm.fadd_2d(2, 23, 0)       # xt + cf
    asm.fdiv_2d(0, 1, 2)        # cf = (0.5 * k) / (xt + cf)
    asm.fsub_2d(1, 1, 3)        # 0.5 * (k - 1)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_erfcx_cf_loop")

    asm.fadd_2d(2, 23, 0)       # den = xt + cf
    _ldk(asm, 1, 10, "K_INV_SQRT_PI")
    asm.fdiv_2d(4, 1, 2)        # r3 = INV_SQRT_PI / den
    asm.fdiv_2d(5, 0, 2)        # tr3 = cf / den
    asm.bit_v16b(21, 4, 19)
    asm.bit_v16b(22, 5, 19)
    asm.label("_erfcx_skip_tail")

    _vmov(asm, 0, 21)
    _vmov(asm, 1, 22)
    asm.ret()


def _emit_neon_norm_pdf_cdf_2d(asm: Arm64Asm) -> None:
    """Fused 2-wide NEON Normal PDF, CDF, and cancellation-free tail ratio (<= 3 ULP vs 50-digit mpmath).

    Input:  v0.2d = z
    Output: v0.2d = phi(z), v1.2d = Phi(z), v2.2d = tail_ratio
    Clobbers v0..v7, v16..v26, x9..x12. Preserves v8..v15, v27..v31, x0..x8, x13..x28.
    """
    asm.label("_neon_norm_pdf_cdf_2d")
    asm.stp_pre(FP, LR, SP, -16)
    asm.adr(12, "c_const_tbl")  # x12 preserved across _neon_exp_2d (x9) & _neon_erfcx_2d (x9..x11)
    _vmov(asm, 24, 0)           # v24 = z

    # 106-bit Dekker exact-square: hz = 0.5*z, h = hz*z, e = fma(hz, z, -h)
    _ldk(asm, 1, 12, "K_HALF")
    asm.fmul_2d(2, 1, 24)       # hz
    asm.fmul_2d(3, 2, 24)       # h
    asm.fneg_2d(25, 3)          # -h
    asm.fmla_2d(25, 2, 24)      # v25 = e = -h + hz*z
    asm.fneg_2d(0, 3)           # -h
    asm.bl("_neon_exp_2d")
    asm.fmls_2d(0, 0, 25)       # ez = exp(-h) - exp(-h)*e
    _vmov(asm, 25, 0)           # v25 = ez

    asm.fabs_2d(0, 24)
    _ldk(asm, 1, 12, "K_INV_SQRT_2")
    asm.fmul_2d(0, 0, 1)        # x = |z| / sqrt(2)
    _vmov(asm, 1, 25)           # ez
    asm.bl("_neon_erfcx_2d")
    # Now v0 = ex, v1 = tail_ratio
    _vmov(asm, 26, 1)           # v26 = tail_ratio

    _ldk(asm, 2, 12, "K_HALF")
    asm.fmul_2d(3, 2, 25)
    asm.fmul_2d(3, 3, 0)        # q = 0.5 * ez * ex
    _ldk(asm, 4, 12, "K_ONE")
    asm.fsub_2d(4, 4, 3)        # 1.0 - q
    asm.fcmle_2d_zero(1, 24)    # is_neg = (z <= 0)
    asm.bsl_v16b(1, 3, 4)       # v1 = Phi(z)

    _ldk(asm, 2, 12, "K_INV_SQRT_2PI")
    asm.fmul_2d(0, 2, 25)       # v0 = phi(z)
    _vmov(asm, 2, 26)           # v2 = tail_ratio

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART 2: VECTORIZED 2-WIDE PRICING & 7 ANALYTICAL GREEKS
# ==============================================================================


def _emit_price_greeks_2d(asm: Arm64Asm) -> None:
    """Compute Price + 7 Analytical Greeks for 2 contracts in parallel (BSM / Black-76 / Bachelier).

    Reads inputs from [WS + WS_IN_SF .. WS_IN_MD].
    Writes outputs to [WS + WS_OUT_PR .. WS_OUT_VL].
    Preserves x19..x28, FP, LR.
    Internal non-AAPCS64 SIMD ABI: clobbers v0..v31 (including d8..d15; hot intermediates live in
    v8..v15, v27..v31). Any future C-ABI `.dylib` wrapper must save/restore d8..d15 in its prologue/epilogue.
    """
    asm.label("_price_greeks_2d")
    asm.stp_pre(FP, LR, SP, -16)

    asm.adr(13, "c_const_tbl")   # x13 preserved across _neon_exp_2d, _neon_log_2d, _neon_norm_pdf_cdf_2d
    # v8 = D = exp(-r*T), v9 = Dq, v10 = sqrtT, v11 = v_safe, v12 = m_bsm, v13 = m_bach, v14 = m_zero_v, v15 = sig_safe
    asm.ldr_q(0, WS, WS_IN_R)
    asm.ldr_q(1, WS, WS_IN_T)
    asm.fmul_2d(0, 0, 1)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")
    _vmov(asm, 8, 0)             # v8 = D

    asm.ldr_q(0, WS, WS_IN_Q)
    asm.ldr_q(1, WS, WS_IN_T)
    asm.fmul_2d(0, 0, 1)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")       # v0 = Dq_raw

    asm.ldr_q(2, WS, WS_IN_MD)
    asm.fcmeq_2d_zero(12, 2)     # v12 = m_bsm (model == 0)
    _ldk(asm, 4, 13, "K_TWO")
    asm.fcmeq_2d(13, 2, 4)       # v13 = m_bach (model == 2)

    _vmov(asm, 9, 8)
    asm.bit_v16b(9, 0, 12)       # v9 = Dq = m_bsm ? Dq_raw : D

    asm.ldr_q(0, WS, WS_IN_T)
    asm.fsqrt_2d(10, 0)          # v10 = sqrtT
    asm.ldr_q(1, WS, WS_IN_VP)   # v1 = sigma
    asm.fmul_2d(2, 1, 10)        # v2 = v = sigma * sqrtT

    asm.fcmle_2d_zero(14, 2)     # v14 = m_zero_v = (v <= 0)
    _ldk(asm, 6, 13, "K_ONE")
    _vmov(asm, 11, 2)
    asm.bit_v16b(11, 6, 14)      # v11 = v_safe
    _vmov(asm, 15, 1)
    asm.bit_v16b(15, 6, 14)      # v15 = sig_safe

    # x14 = both_bach (preserved across _neon_norm_pdf_cdf_2d which only clobbers x9..x12)
    asm.fmov_x_d(14, 13)
    asm.umov_x_d1(15, 13)
    asm.and_reg(14, 14, 15)
    asm.cbnz(14, "_pg_only_bach")

    # ---- Lognormal block (BSM & Black-76) ----
    # Preserves v8..v15, x13, x14 across the entire block so mixed pairs fall straight into Bachelier!
    asm.ldr_q(27, WS, WS_IN_SF)
    asm.ldr_q(28, WS, WS_IN_K)
    asm.bit_v16b(27, 6, 13)      # v27 = sf_pos = m_bach ? 1.0 : sf
    asm.bit_v16b(28, 6, 13)      # v28 = k_pos  = m_bach ? 1.0 : K

    asm.fdiv_2d(0, 27, 28)
    asm.bl("_neon_log_2d")       # ln(sf_pos / k_pos) -> v0
    asm.ldr_q(1, WS, WS_IN_R)
    asm.ldr_q(2, WS, WS_IN_Q)
    asm.fsub_2d(1, 1, 2)
    asm.ldr_q(2, WS, WS_IN_T)
    asm.fmul_2d(1, 1, 2)         # (r - q)*T
    asm.movi_2d_zero(3)          # 0.0 (zero-latency!)
    asm.bit_v16b(3, 1, 12)       # drift = m_bsm ? (r-q)*T : 0
    asm.fadd_2d(0, 0, 3)         # log_fk

    asm.fdiv_2d(29, 0, 11)       # log_fk / v_safe
    _ldk(asm, 2, 13, "K_HALF")
    asm.fmla_2d(29, 2, 11)       # v29 = d1
    asm.fsub_2d(30, 29, 11)      # v30 = d2

    asm.ldr_q(3, WS, WS_IN_W)
    asm.fmul_2d(0, 3, 29)        # w * d1
    asm.bl("_neon_norm_pdf_cdf_2d")
    _vmov(asm, 31, 0)            # v31 = phi1
    asm.str_q(1, WS, WS_T14V)    # save N1 across 2nd _neon_norm_pdf_cdf_2d call

    asm.ldr_q(3, WS, WS_IN_W)
    asm.fmul_2d(0, 3, 30)        # w * d2
    asm.bl("_neon_norm_pdf_cdf_2d")
    # v1 = N2; v8..v15, v27..v31 all live!

    # Assemble all 8 BSM/Black-76 outputs in WS_OUT_* without clobbering v8..v15
    asm.ldr_q(6, WS, WS_T14V)    # N1
    asm.ldr_q(4, WS, WS_IN_W)    # w

    asm.fmul_2d(16, 27, 9)       # v16 = sf_Dq = sf_pos * Dq
    asm.fmul_2d(17, 28, 8)       # v17 = k_D = k_pos * D
    asm.fmul_2d(18, 16, 6)       # v18 = sf_Dq * N1
    asm.fmul_2d(19, 17, 1)       # v19 = k_D * N2
    asm.fsub_2d(20, 18, 19)
    asm.fmul_2d(20, 4, 20)       # v20 = ln_price
    asm.str_q(20, WS, WS_OUT_PR)

    asm.fmul_2d(21, 4, 9)
    asm.fmul_2d(21, 21, 6)       # ln_delta = w * Dq * N1
    asm.str_q(21, WS, WS_OUT_DL)

    asm.fmul_2d(22, 9, 31)       # v22 = Dq * phi1
    asm.fmul_2d(23, 27, 11)      # sf_pos * v_safe
    asm.fdiv_2d(23, 22, 23)      # ln_gamma
    asm.str_q(23, WS, WS_OUT_GM)

    asm.fmul_2d(24, 16, 10)
    asm.fmul_2d(24, 24, 31)      # v24 = ln_vega = sf_Dq * sqrtT * phi1
    asm.str_q(24, WS, WS_OUT_VG)

    # term_th = sf_Dq * sigma * phi1 / (2 * sqrtT)
    asm.ldr_q(25, WS, WS_IN_VP)  # sigma
    asm.fmul_2d(25, 16, 25)
    asm.fmul_2d(25, 25, 31)
    _ldk(asm, 26, 13, "K_TWO")
    asm.fmul_2d(26, 26, 10)
    asm.fdiv_2d(25, 25, 26)      # v25 = term_th

    # bsm_th = -term_th + w*q*(sf_Dq*N1) - w*r*(k_D*N2)
    asm.fneg_2d(2, 25)
    asm.ldr_q(3, WS, WS_IN_Q)
    asm.fmul_2d(0, 4, 3)
    asm.fmla_2d(2, 0, 18)
    asm.ldr_q(5, WS, WS_IN_R)
    asm.fmul_2d(0, 4, 5)
    asm.fmls_2d(2, 0, 19)        # v2 = bsm_th
    # b76_th = r * ln_price - term_th
    asm.fmul_2d(3, 5, 20)
    asm.fsub_2d(3, 3, 25)        # v3 = b76_th
    asm.bit_v16b(3, 2, 12)       # m_bsm ? bsm_th : b76_th
    asm.str_q(3, WS, WS_OUT_TH)

    # bsm_rho = w * T * (k_D * N2), b76_rho = -T * ln_price
    asm.ldr_q(5, WS, WS_IN_T)
    asm.fmul_2d(2, 4, 5)
    asm.fmul_2d(2, 2, 19)        # bsm_rho
    asm.fmul_2d(3, 5, 20)
    asm.fneg_2d(3, 3)            # b76_rho
    asm.bit_v16b(3, 2, 12)
    asm.str_q(3, WS, WS_OUT_RH)

    # vanna = -(Dq * phi1) * d2 / sig_safe; volga = vega * d1 * d2 / sig_safe
    asm.fmul_2d(2, 22, 30)
    asm.fneg_2d(2, 2)
    asm.fdiv_2d(2, 2, 15)
    asm.str_q(2, WS, WS_OUT_VN)

    asm.fmul_2d(3, 29, 30)
    asm.fmul_2d(3, 24, 3)
    asm.fdiv_2d(3, 3, 15)
    asm.str_q(3, WS, WS_OUT_VL)

    # Zero-vol override for BSM / Black-76 (rare, skip if both lanes have v > 0)
    asm.fmov_x_d(9, 14)
    asm.umov_x_d1(10, 14)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_pg_ln_no_zvol")

    asm.fsub_2d(0, 16, 17)       # sf_Dq - k_D
    asm.fmul_2d(0, 4, 0)         # v0 = diff = w*(sf_Dq - k_D)
    asm.fcmgt_2d_zero(1, 0)      # v1 = itm
    asm.movi_2d_zero(2)          # v2 = zero (zero-latency!)
    asm.movi_2d_zero(3)
    asm.bit_v16b(3, 0, 1)        # v3 = zp
    asm.fmul_2d(6, 4, 9)         # w*Dq
    asm.movi_2d_zero(5)
    asm.bit_v16b(5, 6, 1)        # v5 = zd

    # zth_bsm = itm ? w*(q*sf_Dq - r*k_D) : 0; zth_b76 = r*zp
    asm.ldr_q(6, WS, WS_IN_Q)
    asm.ldr_q(7, WS, WS_IN_R)
    asm.fmul_2d(6, 6, 16)
    asm.fmls_2d(6, 7, 17)
    asm.fmul_2d(6, 4, 6)
    asm.movi_2d_zero(18)
    asm.bit_v16b(18, 6, 1)       # zth_bsm
    asm.fmul_2d(19, 7, 3)        # zth_b76
    asm.bit_v16b(19, 18, 12)     # v19 = zth

    # zrh_bsm = itm ? w*T*k_D : 0; zrh_b76 = -T*zp
    asm.ldr_q(20, WS, WS_IN_T)
    asm.fmul_2d(6, 4, 20)
    asm.fmul_2d(6, 6, 17)
    asm.movi_2d_zero(18)
    asm.bit_v16b(18, 6, 1)       # zrh_bsm
    asm.fmul_2d(21, 20, 3)
    asm.fneg_2d(21, 21)          # zrh_b76
    asm.bit_v16b(21, 18, 12)     # v21 = zrh

    # Exact right-hand zero-vol ATM vega: (sf_Dq == k_D) ? sf_Dq * sqrt(T) / sqrt(2*pi) : 0
    asm.fcmeq_2d_zero(22, 0)     # atm = (diff == 0.0)
    asm.fmul_2d(6, 16, 10)       # sf_Dq * sqrtT
    _ldk(asm, 7, 13, "K_INV_SQRT_2PI")
    asm.fmul_2d(6, 6, 7)         # sf_Dq * sqrtT / sqrt(2*pi)
    asm.bsl_v16b(22, 6, 2)       # v22 = zvg

    for slot, zreg in (
        (WS_OUT_PR, 3),
        (WS_OUT_DL, 5),
        (WS_OUT_GM, 2),
        (WS_OUT_VG, 22),
        (WS_OUT_TH, 19),
        (WS_OUT_RH, 21),
        (WS_OUT_VN, 2),
        (WS_OUT_VL, 2),
    ):
        asm.ldr_q(24, WS, slot)
        asm.bit_v16b(24, zreg, 14)
        asm.str_q(24, WS, slot)

    asm.label("_pg_ln_no_zvol")

    # If NEITHER lane is Bachelier -> we're DONE!
    asm.fmov_x_d(9, 13)
    asm.umov_x_d1(10, 13)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_pg_done")

    # ---- Bachelier Normal block ----
    # Live: v8=D, v10=sqrtT, v11=v_safe, v13=m_bach, v14=m_zero_v, v15=sig_safe, x13=c_const_tbl, x14=both_bach
    asm.label("_pg_only_bach")
    asm.ldr_q(0, WS, WS_IN_SF)
    asm.ldr_q(1, WS, WS_IN_K)
    asm.ldr_q(2, WS, WS_IN_W)
    asm.fsub_2d(0, 0, 1)
    asm.fmul_2d(27, 2, 0)        # v27 = wd = w*(sf - K)
    asm.fdiv_2d(28, 27, 11)      # v28 = d_b = wd / v_safe
    _vmov(asm, 0, 28)
    asm.bl("_neon_norm_pdf_cdf_2d")
    # v0 = phi_b, v1 = N_b, v2 = tr_b; v8..v15, v27, v28, x13, x14 all preserved!

    asm.ldr_q(16, WS, WS_IN_W)   # w
    asm.ldr_q(17, WS, WS_IN_R)   # r
    asm.ldr_q(18, WS, WS_IN_T)   # T
    asm.ldr_q(19, WS, WS_IN_VP)  # sigma

    # core = (d_b < -4*sqrt(2)) ? (v_safe * phi_b * tr_b) : (wd * N_b + v_safe * phi_b)
    _ldk(asm, 3, 13, "K_DEEP_NEG")
    asm.fcmgt_2d(22, 3, 28)      # deep_neg = (-5.657 > d_b)
    asm.fmul_2d(23, 11, 0)       # v_safe * phi_b
    asm.fmul_2d(24, 27, 1)
    asm.fadd_2d(24, 24, 23)      # core_std
    asm.fmul_2d(25, 23, 2)       # core_cf
    asm.bsl_v16b(22, 25, 24)
    asm.fmul_2d(22, 8, 22)       # v22 = ba_price

    asm.fmul_2d(23, 16, 8)
    asm.fmul_2d(23, 23, 1)       # v23 = ba_delta

    asm.fmul_2d(24, 8, 0)        # v24 = D * phi_b
    asm.fdiv_2d(25, 24, 11)      # v25 = ba_gamma

    asm.fmul_2d(26, 24, 10)      # v26 = ba_vega = D * sqrtT * phi_b

    # ba_theta = r*ba_price - D*sigma*phi_b / (2*sqrtT)
    asm.fmul_2d(20, 24, 19)
    _ldk(asm, 3, 13, "K_TWO")
    asm.fmul_2d(3, 3, 10)
    asm.fdiv_2d(20, 20, 3)
    asm.fmul_2d(4, 17, 22)
    asm.fsub_2d(20, 4, 20)       # v20 = ba_theta

    asm.fmul_2d(21, 18, 22)
    asm.fneg_2d(21, 21)          # v21 = ba_rho

    # ba_vanna = -w * D * phi_b * d_b / sig_safe
    asm.fmul_2d(29, 16, 24)
    asm.fmul_2d(29, 29, 28)
    asm.fneg_2d(29, 29)
    asm.fdiv_2d(29, 29, 15)      # v29 = ba_vanna

    # ba_volga = ba_vega * d_b^2 / sig_safe
    asm.fmul_2d(30, 28, 28)
    asm.fmul_2d(30, 26, 30)
    asm.fdiv_2d(30, 30, 15)      # v30 = ba_volga

    # Zero-vol override for Bachelier
    asm.fmov_x_d(9, 14)
    asm.umov_x_d1(10, 14)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_pg_ba_no_zvol")

    asm.fcmgt_2d_zero(0, 27)     # itm = (wd > 0)
    asm.movi_2d_zero(1)          # zero (zero-latency!)
    asm.fmul_2d(2, 8, 27)        # D * wd
    asm.movi_2d_zero(3)
    asm.bit_v16b(3, 2, 0)        # zp
    asm.fmul_2d(4, 16, 8)        # w * D
    asm.movi_2d_zero(5)
    asm.bit_v16b(5, 4, 0)        # zd
    asm.fmul_2d(6, 17, 3)        # zth = r * zp
    asm.fmul_2d(7, 18, 3)
    asm.fneg_2d(7, 7)            # zrh = -T * zp

    # Exact right-hand zero-vol ATM vega for Bachelier: (sf == K) ? D * sqrt(T) / sqrt(2*pi) : 0
    asm.fcmeq_2d_zero(4, 27)     # atm = (wd == 0.0)
    asm.fmul_2d(2, 8, 10)        # D * sqrtT
    _ldk(asm, 0, 13, "K_INV_SQRT_2PI")
    asm.fmul_2d(2, 2, 0)         # D * sqrtT / sqrt(2*pi)
    asm.bsl_v16b(4, 2, 1)        # zvg

    for dst, zreg in ((22, 3), (23, 5), (25, 1), (26, 4), (20, 6), (21, 7), (29, 1), (30, 1)):
        asm.bit_v16b(dst, zreg, 14)

    asm.label("_pg_ba_no_zvol")

    # Fast direct store if BOTH lanes are Bachelier; else blend with Lognormal outputs
    asm.cbnz(14, "_pg_bach_direct")
    for slot, breg in (
        (WS_OUT_PR, 22),
        (WS_OUT_DL, 23),
        (WS_OUT_GM, 25),
        (WS_OUT_VG, 26),
        (WS_OUT_TH, 20),
        (WS_OUT_RH, 21),
        (WS_OUT_VN, 29),
        (WS_OUT_VL, 30),
    ):
        asm.ldr_q(0, WS, slot)
        asm.bit_v16b(0, breg, 13)
        asm.str_q(0, WS, slot)
    asm.b("_pg_done")

    asm.label("_pg_bach_direct")
    for slot, breg in (
        (WS_OUT_PR, 22),
        (WS_OUT_DL, 23),
        (WS_OUT_GM, 25),
        (WS_OUT_VG, 26),
        (WS_OUT_TH, 20),
        (WS_OUT_RH, 21),
        (WS_OUT_VN, 29),
        (WS_OUT_VL, 30),
    ):
        asm.str_q(breg, WS, slot)

    asm.label("_pg_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART 3: SIMD-VECTORIZED 2-WIDE NEON HOUSEHOLDER-3 IV INVERSION (BS/B76 & BACHELIER)
# ==============================================================================


def _emit_invert_iv_bs_2d(asm: Arm64Asm) -> None:
    """2-wide NEON SIMD-vectorized 3rd-order Householder + safeguarded bracket IV inversion (BSM & Black-76).

    Inputs in [WS + WS_IN_SF .. WS_IN_MD], max_iter in [WS + WS_MAX_ITER].
    Outputs in [WS + WS_IV_SIG .. WS_IV_RES].
    Preserves x19..x28, FP, LR.
    Internal non-AAPCS64 SIMD ABI: clobbers v0..v31 (including d8..d15, used for persistent loop state
    across leaf `_neon_*` calls). Any future C-ABI `.dylib` wrapper must save/restore d8..d15.
    """
    asm.label("_invert_iv_bs_2d")
    asm.stp_pre(FP, LR, SP, -16)

    # D = exp(-r*T) -> WS_T0V; F_bsm = sf * exp((r-q)*T) -> F in WS_T1V
    asm.ldr_q(0, WS, WS_IN_R)
    asm.ldr_q(1, WS, WS_IN_T)
    asm.fmul_2d(0, 0, 1)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")
    asm.str_q(0, WS, WS_T0V)  # D

    asm.ldr_q(0, WS, WS_IN_R)
    asm.ldr_q(1, WS, WS_IN_Q)
    asm.fsub_2d(0, 0, 1)
    asm.ldr_q(1, WS, WS_IN_T)
    asm.fmul_2d(0, 0, 1)
    asm.bl("_neon_exp_2d")
    asm.ldr_q(1, WS, WS_IN_SF)
    asm.fmul_2d(0, 1, 0)      # F_bsm
    asm.ldr_q(2, WS, WS_IN_MD)
    asm.fcmeq_2d_zero(3, 2)   # m_bsm
    asm.bsl_v16b(3, 0, 1)     # F
    asm.str_q(3, WS, WS_T1V)  # WS_T1V = F

    # sqrtT -> WS_T2V
    asm.ldr_q(0, WS, WS_IN_T)
    asm.fsqrt_2d(0, 0)
    asm.str_q(0, WS, WS_T2V)

    # No-arbitrage & intrinsic classification
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_IN_VP)  # price_mkt
    asm.ldr_q(1, WS, WS_T0V)    # D
    asm.fdiv_2d(2, 0, 1)        # p_raw
    asm.ldr_q(3, WS, WS_T1V)    # F
    asm.ldr_q(4, WS, WS_IN_K)   # K
    asm.ldr_q(5, WS, WS_IN_W)   # w

    asm.fsub_2d(6, 3, 4)
    asm.fmul_2d(6, 5, 6)
    _ldk(asm, 7, 13, "K_ZERO")
    asm.fmax_2d(6, 6, 7)        # p_int -> v6

    asm.fcmgt_2d_zero(7, 5)
    asm.bsl_v16b(7, 3, 4)       # p_max -> v7

    _ldk(asm, 0, 13, "K_ONE")
    asm.fmax_2d(1, 3, 4)
    asm.fmax_2d(1, 1, 0)        # scale
    _ldk(asm, 0, 13, "K_1E12M")
    asm.fmul_2d(0, 0, 1)        # arb_tol
    asm.fsub_2d(0, 6, 0)        # p_int - arb_tol

    # is_arb = (p_raw < 0.0) || (p_raw < p_int - arb_tol) || (p_raw >= p_max)
    asm.fcmgt_2d(1, 0, 2)       # p_int - arb_tol > p_raw
    asm.fcmge_2d(0, 2, 7)       # p_raw >= p_max
    asm.orr_v16b(1, 1, 0)
    asm.fcmlt_2d_zero(0, 2)     # p_raw < 0.0 (strict negative-premium rejection!)
    asm.orr_v16b(1, 1, 0)       # is_arb -> v1
    asm.str_q(1, WS, WS_T3V)    # WS_T3V = is_arb

    # is_int = (p_raw <= p_int) & ~is_arb
    asm.fcmge_2d(0, 6, 2)       # p_int >= p_raw
    asm.bic_v16b(0, 0, 1)       # is_int -> v0
    asm.str_q(0, WS, WS_T4V)    # WS_T4V = is_int

    # active = ~(is_arb | is_int) -> v11 (persistent!)
    asm.orr_v16b(7, 1, 0)
    asm.not_v16b(11, 7)         # v11 = active

    # tau = max(p_raw - p_int, DBL_TRUE_MIN); beta_raw = max(tau / sfk, DBL_TRUE_MIN) for subnormal-exact ln_beta!
    asm.fsub_2d(0, 2, 6)
    _ldk(asm, 1, 13, "K_TRUE_MIN")
    asm.fmax_2d(0, 0, 1)        # tau_sub
    asm.fmul_2d(2, 3, 4)
    asm.fsqrt_2d(2, 2)          # sfk
    asm.fdiv_2d(0, 0, 2)
    asm.fmax_2d(0, 0, 1)        # beta (subnormal-safe down to 2^-1074!) -> WS_T5V
    asm.str_q(0, WS, WS_T5V)

    # x_abs = |ln(F/K)| -> v15 (persistent!)
    asm.fdiv_2d(0, 3, 4)
    asm.bl("_neon_log_2d")
    asm.fabs_2d(15, 0)          # v15 = x_abs

    # b_max = exp(-0.5 * x_abs) -> WS_T6V, inv_b_max = 1/b_max -> WS_T7V
    asm.adr(13, "c_const_tbl")
    _ldk(asm, 0, 13, "K_NHALF")
    asm.fmul_2d(0, 0, 15)
    asm.bl("_neon_exp_2d")
    asm.str_q(0, WS, WS_T6V)    # b_max
    asm.adr(13, "c_const_tbl")
    _ldk(asm, 1, 13, "K_ONE")
    asm.fdiv_2d(1, 1, 0)
    asm.str_q(1, WS, WS_T7V)    # inv_b_max

    # s_c = sqrt(2 * x_abs) -> WS_T8V; b_c = 0.5 * b_max * (1 - erfcx(sqrt(x_abs)))
    _ldk(asm, 0, 13, "K_TWO")
    asm.fmul_2d(0, 0, 15)
    asm.fsqrt_2d(0, 0)
    asm.str_q(0, WS, WS_T8V)    # s_c

    asm.fneg_2d(0, 15)
    asm.bl("_neon_exp_2d")
    _vmov(asm, 1, 0)            # exp(-x_abs)
    asm.fsqrt_2d(0, 15)         # sqrt(x_abs)
    asm.bl("_neon_erfcx_2d")    # v0 = ex_c

    asm.adr(13, "c_const_tbl")
    _ldk(asm, 1, 13, "K_ONE")
    asm.fsub_2d(1, 1, 0)
    _ldk(asm, 2, 13, "K_HALF")
    asm.ldr_q(3, WS, WS_T6V)    # b_max
    asm.fmul_2d(2, 2, 3)
    asm.fmul_2d(2, 2, 1)        # b_c

    # is_lower = (beta < b_c) & (x_abs > 0) -> v14 (persistent!)
    asm.ldr_q(0, WS, WS_T5V)    # beta
    asm.fcmgt_2d(14, 2, 0)      # b_c > beta
    asm.fcmgt_2d_zero(1, 15)
    asm.and_v16b(14, 14, 1)     # v14 = is_lower

    # ln_beta = ln(beta) -> WS_T9V
    asm.bl("_neon_log_2d")
    asm.str_q(0, WS, WS_T9V)

    # ---- Lower branch initial guess s_lo_init -> WS_T10V ----
    asm.adr(13, "c_const_tbl")
    _ldk(asm, 0, 13, "K_ONE")
    asm.fadd_2d(0, 0, 15)       # 1 + x_abs
    asm.bl("_neon_log_2d")      # ln(1 + x_abs) -> v0
    asm.adr(13, "c_const_tbl")
    _ldk(asm, 1, 13, "K_TWO")
    asm.fmul_2d(0, 1, 0)        # 2*ln(1+x_abs)
    asm.ldr_q(2, WS, WS_T9V)    # ln_beta
    _ldk(asm, 3, 13, "K_HALF_LOG_2PI")
    asm.fadd_2d(2, 2, 3)
    _ldk(asm, 3, 13, "K_NTWO")
    asm.fmul_2d(2, 3, 2)
    asm.fsub_2d(2, 2, 0)
    _ldk(asm, 3, 13, "K_HALF")
    asm.fmax_2d(2, 2, 3)        # u_est
    asm.fsqrt_2d(2, 2)
    asm.fdiv_2d(2, 15, 2)       # x_abs / sqrt(u_est)
    asm.ldr_q(4, WS, WS_T8V)    # s_c
    _ldk(asm, 5, 13, "K_1E6M")
    asm.fmul_2d(5, 5, 4)
    asm.fmax_2d(2, 2, 5)
    _ldk(asm, 5, 13, "K_099")
    asm.fmul_2d(5, 5, 4)
    asm.fmin_2d(2, 2, 5)
    asm.str_q(2, WS, WS_T10V)   # s_lo_init

    # ---- Upper branch initial guess & upper bracket hi_u -> WS_T11V, s_hi_init -> WS_T12V ----
    asm.ldr_q(0, WS, WS_T6V)    # b_max
    asm.ldr_q(1, WS, WS_T5V)    # beta
    asm.fsub_2d(2, 0, 1)
    _ldk(asm, 3, 13, "K_TINY")
    asm.fmax_2d(2, 2, 3)        # rem
    asm.fdiv_2d(4, 2, 0)        # rem / b_max
    asm.str_q(4, WS, WS_T13V)   # save rem/b_max
    _ldk(asm, 5, 13, "K_HALF")
    asm.fmul_2d(5, 5, 4)
    _ldk(asm, 6, 13, "K_0499999")
    asm.fmin_2d(5, 5, 6)        # q_hi
    _ldk(asm, 6, 13, "K_SQRT_2PI")
    asm.fmul_2d(5, 5, 6)
    asm.fmax_2d(0, 5, 3)
    asm.bl("_neon_log_2d")      # ln(q_hi * sqrt(2pi))
    asm.adr(13, "c_const_tbl")
    _ldk(asm, 1, 13, "K_N8")
    asm.fmul_2d(0, 1, 0)
    _ldk(asm, 1, 13, "K_1E6M")
    asm.fmax_2d(0, 0, 1)
    asm.fsqrt_2d(0, 0)
    asm.str_q(0, WS, WS_T14V)   # s_asym

    asm.ldr_q(0, WS, WS_T13V)   # rem / b_max
    asm.bl("_neon_log_2d")      # ln(rem / b_max)
    asm.adr(13, "c_const_tbl")
    asm.fneg_2d(0, 0)
    _ldk(asm, 1, 13, "K_ONE")
    asm.fmax_2d(0, 0, 1)
    _ldk(asm, 2, 13, "K_16")
    asm.fmul_2d(0, 2, 0)
    asm.fsqrt_2d(0, 0)
    asm.ldr_q(3, WS, WS_T8V)    # s_c
    _ldk(asm, 4, 13, "K_TWO")
    asm.fmla_2d(0, 4, 3)        # sqrt(16*...) + 2*s_c
    asm.ldr_q(5, WS, WS_T14V)   # s_asym
    asm.fmul_2d(6, 4, 5)        # 2*s_asym
    asm.fmax_2d(0, 0, 6)
    _ldk(asm, 6, 13, "K_ONE")
    asm.fmla_2d(6, 4, 3)        # 2*s_c + 1
    asm.fmax_2d(0, 0, 6)        # hi_u -> v0
    asm.str_q(0, WS, WS_T11V)

    # s_hi_init
    _ldk(asm, 1, 13, "K_1E12M")
    asm.fcmgt_2d(2, 1, 15)      # near_atm = (x_abs < 1e-12)
    asm.ldr_q(6, WS, WS_T5V)    # beta
    _ldk(asm, 7, 13, "K_SQRT_2PI")
    asm.fmul_2d(6, 6, 7)        # sqrt(2pi)*beta
    asm.fadd_2d(7, 3, 5)
    _ldk(asm, 1, 13, "K_HALF")
    asm.fmul_2d(7, 1, 7)        # 0.5*(s_c + s_asym)
    asm.bsl_v16b(2, 6, 7)       # s_hi_init -> v2

    asm.fsub_2d(6, 0, 3)        # hi_u - s_c
    _ldk(asm, 7, 13, "K_01")
    _vmov(asm, 4, 3)
    asm.fmla_2d(4, 7, 6)        # s_c + 0.1*(hi_u - s_c)
    asm.fcmge_2d(6, 3, 2)       # s_hi_init <= s_c
    asm.bsl_v16b(6, 4, 2)       # v6
    asm.fadd_2d(4, 3, 0)
    asm.fmul_2d(4, 1, 4)        # 0.5*(s_c + hi_u)
    asm.fcmge_2d(7, 6, 0)       # s_hi_init >= hi_u
    asm.bsl_v16b(7, 4, 6)       # s_hi_init -> v7
    asm.str_q(7, WS, WS_T12V)

    # Set persistent loop state in v8..v13:
    # v8 = s, v9 = lo, v10 = hi, v11 = active, v12 = conv_mask, v13 = iters, v14 = is_lower, v15 = x_abs
    _ldk(asm, 0, 13, "K_ZERO")
    _vmov(asm, 9, 14)
    asm.bsl_v16b(9, 0, 3)       # lo = is_lower ? 0 : s_c
    asm.ldr_q(1, WS, WS_T11V)   # hi_u
    _vmov(asm, 10, 14)
    asm.bsl_v16b(10, 3, 1)      # hi = is_lower ? s_c : hi_u
    asm.ldr_q(2, WS, WS_T10V)   # s_lo_init
    _vmov(asm, 8, 14)
    asm.bsl_v16b(8, 2, 7)       # s
    _ldk(asm, 1, 13, "K_ONE")
    _vmov(asm, 2, 11)
    asm.bsl_v16b(2, 8, 1)
    _vmov(asm, 8, 2)            # keep inactive lanes = 1.0
    asm.movi_2d_zero(12)        # conv_mask = 0 (zero-latency!)
    asm.movi_2d_zero(13)        # iters = 0.0 (zero-latency!)

    # Householder-3 Loop: x13 = c_const_tbl, x14 = remaining iters (both preserved across math calls!).
    # Single-branch bottom-tested loop with zero WS spills inside the loop body!
    asm.fmov_x_d(9, 11)
    asm.umov_x_d1(10, 11)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_iv_bs_done")
    asm.ldr(14, WS, WS_MAX_ITER)

    asm.label("_iv_bs_loop")
    _ldk(asm, 0, 13, "K_ONE")
    asm.fdiv_2d(24, 0, 8)       # v24 = inv_s
    asm.fmul_2d(25, 15, 24)     # v25 = x_over_s
    _ldk(asm, 2, 13, "K_HALF")
    asm.fmul_2d(2, 2, 8)        # half_s
    asm.fsub_2d(26, 2, 25)      # v26 = dp = half_s - x_over_s
    asm.fneg_2d(27, 25)
    asm.fsub_2d(27, 27, 2)      # v27 = dm = -x_over_s - half_s

    # ez_p -> v28, ex_p -> v29, ez_m -> v30, ex_m -> v31 (v24..v31 all survive _neon_exp_2d & _neon_erfcx_2d!)
    asm.fmul_2d(0, 26, 26)
    _ldk(asm, 1, 13, "K_NHALF")
    asm.fmul_2d(0, 0, 1)
    asm.bl("_neon_exp_2d")
    _vmov(asm, 28, 0)           # v28 = ez_p
    _vmov(asm, 1, 0)
    asm.fabs_2d(0, 26)
    _ldk(asm, 2, 13, "K_INV_SQRT_2")
    asm.fmul_2d(0, 0, 2)
    asm.bl("_neon_erfcx_2d")
    _vmov(asm, 29, 0)           # v29 = ex_p

    asm.fmul_2d(0, 27, 27)
    _ldk(asm, 1, 13, "K_NHALF")
    asm.fmul_2d(0, 0, 1)
    asm.bl("_neon_exp_2d")
    _vmov(asm, 30, 0)           # v30 = ez_m
    _vmov(asm, 1, 0)
    asm.fabs_2d(0, 27)
    _ldk(asm, 2, 13, "K_INV_SQRT_2")
    asm.fmul_2d(0, 0, 2)
    asm.bl("_neon_erfcx_2d")
    _vmov(asm, 31, 0)           # v31 = ex_m

    # Shared v21 = r2_b, v22 = r3_b, v23 = exp_arg (v16..v31 all survive _neon_exp_2d & _neon_log_2d!)
    asm.fmul_2d(2, 25, 25)      # x2_s2
    asm.fmul_2d(21, 2, 24)      # x2_s2 * inv_s
    _ldk(asm, 4, 13, "K_QUARTER")
    asm.fmls_2d(21, 4, 8)       # v21 = r2_b = x2_s2*inv_s - 0.25*s

    asm.fmul_2d(22, 21, 21)     # r2_b^2
    asm.fmul_2d(6, 24, 24)      # inv_s^2
    asm.fmul_2d(6, 2, 6)        # x2_s2 * inv_s^2
    _ldk(asm, 7, 13, "K_THREE")
    asm.fmls_2d(22, 7, 6)
    asm.fsub_2d(22, 22, 4)      # v22 = r3_b

    _ldk(asm, 4, 13, "K_NHALF")
    asm.fmul_2d(23, 4, 2)       # -0.5 * x2_s2
    asm.fmul_2d(6, 8, 8)        # s^2
    _ldk(asm, 7, 13, "K_EIGHTH")
    asm.fmls_2d(23, 7, 6)       # v23 = exp_arg = -0.5*x2_s2 - 0.125*s^2

    # Zero-init branch outputs with zero-latency movi.2d #0:
    # v16=nu_hi, v17=f_hi, v18=nu_lo, v19=r2_lo, v20=r3_lo, v24=g_lo
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.movi_2d_zero(18)
    asm.movi_2d_zero(19)
    asm.movi_2d_zero(20)
    asm.movi_2d_zero(24)

    # --- Lower branch (only if any active lane is_lower) ---
    asm.and_v16b(0, 11, 14)
    asm.fmov_x_d(9, 0)
    asm.umov_x_d1(10, 0)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_iv_bs_skip_lo")

    asm.fsub_2d(0, 29, 31)      # ex_p - ex_m
    _ldk(asm, 1, 13, "K_TINY")
    asm.fmax_2d(0, 0, 1)
    _ldk(asm, 2, 13, "K_SQRT_PI_2")
    asm.fmul_2d(25, 2, 0)       # v25 = diff_R (preserved across _neon_log_2d!)
    _vmov(asm, 0, 25)
    asm.bl("_neon_log_2d")      # ln(diff_R) -> v0

    _ldk(asm, 2, 13, "K_HALF_LOG_2PI")
    asm.fsub_2d(1, 23, 2)       # exp_arg - HALF_LOG_2PI
    asm.fadd_2d(1, 1, 0)
    asm.ldr_q(2, WS, WS_T9V)    # ln_beta
    asm.fsub_2d(24, 1, 2)       # v24 = g_lo

    _ldk(asm, 1, 13, "K_ONE")
    asm.fdiv_2d(1, 1, 25)       # bp_over_b = 1/diff_R
    asm.fmul_2d(18, 24, 25)
    asm.fneg_2d(18, 18)         # v18 = nu_lo = -g_lo * diff_R

    asm.fsub_2d(19, 21, 1)      # v19 = r2_lo = r2_b - bp_over_b

    asm.fmul_2d(4, 21, 1)       # r2_b * bp_over_b
    _ldk(asm, 5, 13, "K_THREE")
    _vmov(asm, 20, 22)
    asm.fmls_2d(20, 5, 4)
    asm.fmul_2d(4, 1, 1)
    _ldk(asm, 5, 13, "K_TWO")
    asm.fmla_2d(20, 5, 4)       # v20 = r3_lo
    asm.label("_iv_bs_skip_lo")

    # --- Upper branch (only if any active lane is !is_lower) ---
    asm.bic_v16b(0, 11, 14)
    asm.fmov_x_d(9, 0)
    asm.umov_x_d1(10, 0)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_iv_bs_skip_hi")

    _vmov(asm, 0, 23)           # exp_arg
    asm.bl("_neon_exp_2d")      # exp(exp_arg) -> v0
    _ldk(asm, 1, 13, "K_INV_SQRT_2PI")
    asm.fmul_2d(0, 1, 0)        # b_prime
    _ldk(asm, 1, 13, "K_TINY")
    asm.fmax_2d(0, 0, 1)        # safe b_prime

    _ldk(asm, 1, 13, "K_HALF")
    _ldk(asm, 2, 13, "K_ONE")
    asm.fmul_2d(3, 28, 29)      # ez_p * ex_p
    asm.fmul_2d(3, 1, 3)        # q_p
    asm.fsub_2d(4, 2, 3)
    asm.fcmle_2d_zero(5, 26)    # dp <= 0
    asm.bsl_v16b(5, 3, 4)       # Phi_p -> v5

    asm.fmul_2d(3, 30, 31)      # ez_m * ex_m
    asm.fmul_2d(3, 1, 3)        # q_m
    asm.fsub_2d(4, 2, 3)
    asm.fcmle_2d_zero(6, 27)    # dm <= 0
    asm.bsl_v16b(6, 3, 4)       # Phi_m -> v6

    asm.ldr_q(3, WS, WS_T6V)    # b_max
    asm.ldr_q(4, WS, WS_T7V)    # inv_b_max
    asm.fmul_2d(3, 3, 5)
    asm.fmls_2d(3, 4, 6)        # b_val
    asm.ldr_q(4, WS, WS_T5V)    # beta
    asm.fsub_2d(17, 3, 4)       # v17 = f_hi
    asm.fneg_2d(16, 17)
    asm.fdiv_2d(16, 16, 0)      # v16 = nu_hi
    asm.label("_iv_bs_skip_hi")

    # Select nu -> v0, r2 -> v1, r3 -> v2, err_sign -> v3, err_rel -> v4
    _vmov(asm, 0, 16)
    asm.bit_v16b(0, 18, 14)     # nu = is_lower ? nu_lo : nu_hi
    _vmov(asm, 1, 21)
    asm.bit_v16b(1, 19, 14)     # r2 = is_lower ? r2_lo : r2_b
    _vmov(asm, 2, 22)
    asm.bit_v16b(2, 20, 14)     # r3 = is_lower ? r3_lo : r3_b
    _vmov(asm, 3, 17)
    asm.bit_v16b(3, 24, 14)     # err_sign = is_lower ? g_lo : f_hi
    asm.fabs_2d(5, 24)
    asm.fabs_2d(4, 17)
    asm.ldr_q(7, WS, WS_T5V)    # beta
    _ldk(asm, 16, 13, "K_TINY")
    asm.fmax_2d(7, 7, 16)
    asm.fdiv_2d(4, 4, 7)
    asm.bit_v16b(4, 5, 14)      # err_rel

    # Update brackets lo (v9), hi (v10) in-place with bit.16b
    asm.fcmlt_2d_zero(5, 3)
    asm.and_v16b(5, 5, 11)
    asm.fmax_2d(6, 9, 8)
    asm.bit_v16b(9, 6, 5)

    asm.fcmgt_2d_zero(5, 3)
    asm.and_v16b(5, 5, 11)
    asm.fmin_2d(6, 10, 8)
    asm.bit_v16b(10, 6, 5)

    # Householder-3 step: ds = nu*(1 + 0.5*nu*r2) / (1 + nu*r2 + (1/6)*nu^2*r3)
    asm.fmul_2d(5, 0, 1)        # nu * r2
    _ldk(asm, 6, 13, "K_ONE")
    asm.fadd_2d(7, 6, 5)        # 1 + nu*r2
    asm.fmul_2d(16, 0, 0)       # nu^2
    asm.fmul_2d(16, 16, 2)      # nu^2 * r3
    _ldk(asm, 17, 13, "K_SIXTH")
    asm.fmla_2d(7, 17, 16)      # denom -> v7

    _ldk(asm, 16, 13, "K_HALF")
    _vmov(asm, 17, 6)           # 1.0
    asm.fmla_2d(17, 16, 5)      # 1 + 0.5*nu*r2
    asm.fmul_2d(17, 0, 17)
    asm.fdiv_2d(17, 17, 7)      # ds
    asm.fadd_2d(17, 8, 17)      # s_cand -> v17

    # Safeguard: ok_step = (|denom| > 1e-12) & (s_cand > lo) & (s_cand < hi)
    asm.fabs_2d(18, 7)
    _ldk(asm, 19, 13, "K_1E12M")
    asm.fcmgt_2d(18, 18, 19)
    asm.fcmgt_2d(19, 17, 9)     # s_cand > lo
    asm.fcmgt_2d(20, 10, 17)    # hi > s_cand
    asm.and_v16b(18, 18, 19)
    asm.and_v16b(18, 18, 20)

    asm.fadd_2d(19, 9, 10)
    asm.fmul_2d(19, 16, 19)     # s_mid = 0.5*(lo + hi)
    asm.bsl_v16b(18, 17, 19)    # s_next -> v18
    asm.fsub_2d(19, 18, 8)
    asm.fabs_2d(19, 19)         # step = |s_next - s|

    # Apply update to active lanes in-place
    asm.bit_v16b(8, 18, 11)     # s
    asm.fadd_2d(20, 13, 6)      # iters + 1
    asm.bit_v16b(13, 20, 11)    # iters

    # Convergence check: (step <= 1e-15*max(1,s) && err_rel <= 1e-14)
    #                 || (hi - lo <= 1e-14*max(tiny,s) && err_rel <= 1e-10)
    asm.fmax_2d(20, 6, 8)
    _ldk(asm, 21, 13, "K_1E15M")
    asm.fmul_2d(20, 21, 20)     # tol_step
    asm.fcmge_2d(21, 20, 19)    # tol_step >= step
    _ldk(asm, 22, 13, "K_1E14M")
    asm.fcmge_2d(23, 22, 4)     # 1e-14 >= err_rel
    asm.and_v16b(21, 21, 23)
    _ldk(asm, 23, 13, "K_TINY")
    asm.fmax_2d(23, 23, 8)
    asm.fmul_2d(23, 22, 23)     # tol_brack = 1e-14 * max(tiny, s)
    asm.fsub_2d(22, 10, 9)      # hi - lo
    asm.fcmge_2d(22, 23, 22)    # tol_brack >= hi - lo
    _ldk(asm, 23, 13, "K_1E10M")
    asm.fcmge_2d(23, 23, 4)     # 1e-10 >= err_rel
    asm.and_v16b(22, 22, 23)
    asm.orr_v16b(21, 21, 22)
    asm.and_v16b(21, 21, 11)    # newly_conv
    asm.orr_v16b(12, 12, 21)    # conv_mask |= newly_conv
    asm.bic_v16b(11, 11, 21)    # active &= ~newly_conv

    asm.subs_imm(14, 14, 1)
    asm.b_cond("eq", "_iv_bs_done")
    asm.fmov_x_d(9, 11)
    asm.umov_x_d1(10, 11)
    asm.orr_reg(9, 9, 10)
    asm.cbnz(9, "_iv_bs_loop")

    asm.label("_iv_bs_done")
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_T2V)    # sqrtT
    asm.fdiv_2d(0, 8, 0)        # sig = s / sqrtT
    asm.ldr_q(1, WS, WS_T3V)    # is_arb
    asm.ldr_q(2, WS, WS_T4V)    # is_int
    _ldk(asm, 3, 13, "K_ZERO")
    _ldk(asm, 4, 13, "K_NAN")
    _vmov(asm, 5, 2)
    asm.bsl_v16b(5, 3, 0)
    _vmov(asm, 6, 1)
    asm.bsl_v16b(6, 4, 5)
    asm.str_q(6, WS, WS_IV_SIG)

    # status: conv_mask ? 0 : 3; is_int ? 2 : ...; is_arb ? 1 : ...
    _ldk(asm, 5, 13, "K_THREE")
    _vmov(asm, 7, 12)
    asm.bsl_v16b(7, 3, 5)
    _ldk(asm, 5, 13, "K_TWO")
    _vmov(asm, 0, 2)
    asm.bsl_v16b(0, 5, 7)
    _ldk(asm, 5, 13, "K_ONE")
    _vmov(asm, 7, 1)
    asm.bsl_v16b(7, 5, 0)
    asm.str_q(7, WS, WS_IV_ST)
    asm.str_q(13, WS, WS_IV_IT)

    # Reprice to compute exact price residual!
    # Save price_mkt & is_arb in dedicated slots untouched by _price_greeks_2d
    asm.ldr_q(0, WS, WS_IN_VP)
    asm.str_q(0, WS, WS_SAVE_PMKT)
    asm.str_q(1, WS, WS_SAVE_ARB)
    _vmov(asm, 5, 1)
    asm.bsl_v16b(5, 3, 6)       # sig_eval
    asm.str_q(5, WS, WS_IN_VP)
    asm.bl("_price_greeks_2d")
    asm.ldr_q(0, WS, WS_SAVE_PMKT)  # restore price_mkt
    asm.str_q(0, WS, WS_IN_VP)

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(1, WS, WS_OUT_PR)
    asm.fsub_2d(1, 1, 0)        # rp - price_mkt
    asm.ldr_q(2, WS, WS_SAVE_ARB)   # is_arb
    _ldk(asm, 4, 13, "K_NAN")
    asm.bsl_v16b(2, 4, 1)
    asm.str_q(2, WS, WS_IV_RES)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_invert_iv_bach_2d(asm: Arm64Asm) -> None:
    """2-wide NEON SIMD-vectorized 3rd-order Householder + safeguarded bracket IV inversion (Bachelier Normal).

    Inputs in [WS + WS_IN_SF .. WS_IN_MD], max_iter in [WS + WS_MAX_ITER].
    Outputs in [WS + WS_IV_SIG .. WS_IV_RES].
    Preserves x19..x28, FP, LR.
    Internal non-AAPCS64 SIMD ABI: clobbers v0..v31 (including d8..d15, used for persistent loop state
    across leaf `_neon_*` calls). Any future C-ABI `.dylib` wrapper must save/restore d8..d15.
    """
    asm.label("_invert_iv_bach_2d")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr_q(0, WS, WS_IN_R)
    asm.ldr_q(1, WS, WS_IN_T)
    asm.fmul_2d(0, 0, 1)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")
    asm.str_q(0, WS, WS_T0V)    # D

    asm.ldr_q(0, WS, WS_IN_T)
    asm.fsqrt_2d(0, 0)
    asm.str_q(0, WS, WS_T2V)    # sqrtT

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_IN_VP)  # price_mkt
    asm.ldr_q(1, WS, WS_T0V)    # D
    asm.fdiv_2d(2, 0, 1)        # p_raw
    asm.ldr_q(3, WS, WS_IN_SF)
    asm.ldr_q(4, WS, WS_IN_K)
    asm.ldr_q(5, WS, WS_IN_W)

    asm.fsub_2d(6, 3, 4)        # sf - K
    asm.fabs_2d(15, 6)          # m = |sf - K| -> temporarily in v15
    asm.fmul_2d(6, 5, 6)
    _ldk(asm, 7, 13, "K_ZERO")
    asm.fmax_2d(6, 6, 7)        # p_int

    asm.fabs_2d(0, 3)
    asm.fabs_2d(1, 4)
    asm.fmax_2d(0, 0, 1)
    _ldk(asm, 1, 13, "K_ONE")
    asm.fmax_2d(0, 0, 1)        # scale
    _ldk(asm, 1, 13, "K_1E12M")
    asm.fmul_2d(1, 1, 0)        # arb_tol
    asm.fsub_2d(1, 6, 1)        # p_int - arb_tol

    # is_arb = (p_raw < 0.0) || (p_raw < p_int - arb_tol)
    asm.fcmgt_2d(3, 1, 2)       # p_raw < p_int - arb_tol
    asm.fcmlt_2d_zero(1, 2)     # p_raw < 0.0 (strict negative-premium rejection!)
    asm.orr_v16b(3, 3, 1)       # is_arb -> v3
    asm.str_q(3, WS, WS_T3V)
    asm.fcmge_2d(4, 6, 2)       # p_raw <= p_int
    asm.bic_v16b(4, 4, 3)       # is_int
    asm.str_q(4, WS, WS_T4V)

    asm.fsub_2d(5, 2, 6)
    asm.str_q(5, WS, WS_T7V)    # unclamped tau_raw for exact tiny-premium ATM closed form
    _ldk(asm, 7, 13, "K_TRUE_MIN")
    asm.fmax_2d(5, 5, 7)        # tau (subnormal-safe down to 2^-1074!) -> WS_T5V
    asm.str_q(5, WS, WS_T5V)

    _ldk(asm, 1, 13, "K_1E15M")
    asm.fmul_2d(1, 1, 0)        # 1e-15 * scale
    asm.fcmge_2d(1, 1, 15)      # m <= 1e-15*scale
    asm.orr_v16b(2, 3, 4)       # is_arb | is_int
    asm.bic_v16b(1, 1, 2)       # is_atm -> v1
    asm.str_q(1, WS, WS_T6V)

    asm.orr_v16b(2, 2, 1)
    asm.not_v16b(11, 2)         # v11 = active
    _vmov(asm, 12, 1)           # v12 = conv_mask (starts with is_atm!)

    _ldk(asm, 7, 13, "K_TINY")
    asm.fmax_2d(15, 15, 7)      # v15 = m_safe = max(m, tiny)
    _ldk(asm, 0, 13, "K_BACH_THRESH")
    asm.fmul_2d(0, 0, 15)
    asm.fcmgt_2d(14, 0, 5)      # v14 = is_lower = (tau < BACH_THRESH * m_safe)

    _vmov(asm, 0, 5)
    asm.bl("_neon_log_2d")
    asm.str_q(0, WS, WS_T9V)    # ln_tau

    # Lower branch init -> WS_T10V
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_T5V)    # tau
    asm.fdiv_2d(0, 0, 15)
    _ldk(asm, 1, 13, "K_SQRT_2PI")
    asm.fmul_2d(0, 0, 1)
    _ldk(asm, 2, 13, "K_TINY")
    asm.fmax_2d(0, 0, 2)
    asm.bl("_neon_log_2d")
    asm.adr(13, "c_const_tbl")
    _ldk(asm, 1, 13, "K_NTWO")
    asm.fmul_2d(0, 1, 0)
    _ldk(asm, 1, 13, "K_101")
    asm.fmax_2d(0, 0, 1)
    asm.fsqrt_2d(0, 0)          # u0
    asm.fdiv_2d(0, 15, 0)       # m_safe / u0
    _ldk(asm, 1, 13, "K_1E6M")
    asm.fmul_2d(1, 1, 15)
    asm.fmax_2d(0, 0, 1)
    _ldk(asm, 1, 13, "K_099")
    asm.fmul_2d(1, 1, 15)
    asm.fmin_2d(0, 0, 1)
    asm.str_q(0, WS, WS_T10V)   # v_lo_init

    # Upper branch init: hi_u -> WS_T11V, v_hi_init -> WS_T12V
    asm.ldr_q(0, WS, WS_T5V)    # tau
    _ldk(asm, 1, 13, "K_HALF")
    _vmov(asm, 2, 0)
    asm.fmla_2d(2, 1, 15)       # tau + 0.5*m_safe
    _ldk(asm, 3, 13, "K_SQRT_2PI")
    asm.fmul_2d(2, 3, 2)        # hi_u
    _ldk(asm, 4, 13, "K_10001")
    asm.fmul_2d(4, 4, 15)
    _ldk(asm, 5, 13, "K_15")
    asm.fmul_2d(5, 5, 15)
    asm.fcmge_2d(6, 4, 2)       # hi_u <= 1.0001*m_safe
    asm.bsl_v16b(6, 5, 2)       # hi_u -> v6
    asm.str_q(6, WS, WS_T11V)

    _ldk(asm, 4, 13, "K_QUARTER")
    _vmov(asm, 2, 0)
    asm.fmla_2d(2, 4, 15)
    asm.fmul_2d(2, 3, 2)        # v_hi_init
    asm.fadd_2d(4, 15, 6)
    asm.fmul_2d(4, 1, 4)        # mid_u
    asm.fcmge_2d(5, 15, 2)      # v_hi_init <= m_safe
    asm.fcmge_2d(7, 2, 6)       # v_hi_init >= hi_u
    asm.orr_v16b(5, 5, 7)
    asm.bsl_v16b(5, 4, 2)       # v_hi_init -> v5
    asm.str_q(5, WS, WS_T12V)

    # Set persistent state: v8=v, v9=lo, v10=hi, v11=active, v12=conv_mask, v13=iters, v14=is_lower, v15=m_safe
    _ldk(asm, 1, 13, "K_ZERO")
    _vmov(asm, 9, 14)
    asm.bsl_v16b(9, 1, 15)      # lo
    _vmov(asm, 10, 14)
    asm.bsl_v16b(10, 15, 6)     # hi
    asm.ldr_q(2, WS, WS_T10V)   # v_lo_init
    _vmov(asm, 8, 14)
    asm.bsl_v16b(8, 2, 5)       # v
    # ATM exact solution: v = tau_raw * sqrt(2pi) (unclamped so tiny premiums match Scalar-C!)
    asm.ldr_q(0, WS, WS_T7V)
    asm.fmul_2d(2, 0, 3)
    asm.ldr_q(4, WS, WS_T6V)    # is_atm
    asm.bsl_v16b(4, 2, 8)
    _vmov(asm, 8, 4)
    # Keep inactive arb/int lanes = 1.0
    asm.ldr_q(1, WS, WS_T3V)
    asm.ldr_q(2, WS, WS_T4V)
    asm.orr_v16b(1, 1, 2)
    _ldk(asm, 2, 13, "K_ONE")
    asm.bsl_v16b(1, 2, 8)
    _vmov(asm, 8, 1)
    asm.movi_2d_zero(13)        # iters = 0.0 (zero-latency!)

    # Single-branch bottom-tested loop with zero WS spills inside the loop body!
    asm.fmov_x_d(9, 11)
    asm.umov_x_d1(10, 11)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_iv_ba_done")
    asm.ldr(14, WS, WS_MAX_ITER)

    asm.label("_iv_ba_loop")
    asm.fdiv_2d(24, 15, 8)      # v24 = u = m_safe / v
    asm.fmul_2d(25, 24, 24)     # v25 = u2

    # ez -> v26, ex -> v27, tail_r -> v28 (v24..v28 survive _neon_exp_2d & _neon_erfcx_2d!)
    _ldk(asm, 2, 13, "K_NHALF")
    asm.fmul_2d(0, 2, 25)
    asm.bl("_neon_exp_2d")
    _vmov(asm, 26, 0)           # v26 = ez
    _vmov(asm, 1, 0)
    _ldk(asm, 2, 13, "K_INV_SQRT_2")
    asm.fmul_2d(0, 24, 2)
    asm.bl("_neon_erfcx_2d")
    _vmov(asm, 27, 0)           # v27 = ex
    _vmov(asm, 28, 1)           # v28 = tail_r

    # r2_b -> v21, r3_b -> v22 (v16..v31 all survive _neon_log_2d!)
    _ldk(asm, 0, 13, "K_ONE")
    asm.fdiv_2d(0, 0, 8)        # inv_v
    asm.fmul_2d(21, 25, 0)      # v21 = r2_b = u2 / v
    _ldk(asm, 3, 13, "K_THREE")
    asm.fsub_2d(3, 25, 3)       # u2 - 3
    asm.fmul_2d(3, 25, 3)
    asm.fmul_2d(4, 0, 0)        # inv_v^2
    asm.fmul_2d(22, 3, 4)       # v22 = r3_b

    # Zero-init branch outputs with zero-latency movi.2d #0:
    # v16=nu_hi, v17=f_hi, v18=nu_lo, v19=r2_lo, v20=r3_lo, v23=g_lo
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.movi_2d_zero(18)
    asm.movi_2d_zero(19)
    asm.movi_2d_zero(20)
    asm.movi_2d_zero(23)

    # --- Lower branch (if any active lane is_lower) ---
    asm.and_v16b(0, 11, 14)
    asm.fmov_x_d(9, 0)
    asm.umov_x_d1(10, 0)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_iv_ba_skip_lo")

    _ldk(asm, 1, 13, "K_DEEP_POS")
    asm.fcmgt_2d(2, 24, 1)      # deep_u = (u > 5.657)
    _ldk(asm, 3, 13, "K_SQRT_PI_2")
    asm.fmul_2d(3, 24, 3)
    _ldk(asm, 5, 13, "K_ONE")
    asm.fmls_2d(5, 3, 27)       # omur_std = 1 - u*sqrt(pi/2)*ex
    asm.bsl_v16b(2, 28, 5)
    _ldk(asm, 3, 13, "K_TINY")
    asm.fmax_2d(29, 2, 3)       # v29 = omur

    _vmov(asm, 0, 8)
    asm.bl("_neon_log_2d")
    _vmov(asm, 30, 0)           # v30 = ln(v)
    _vmov(asm, 0, 29)
    asm.bl("_neon_log_2d")      # v0 = ln(omur)

    _ldk(asm, 2, 13, "K_NHALF")
    asm.fmul_2d(1, 2, 25)
    _ldk(asm, 2, 13, "K_HALF_LOG_2PI")
    asm.fsub_2d(1, 1, 2)
    asm.fadd_2d(1, 1, 30)       # + ln(v)
    asm.fadd_2d(1, 1, 0)        # + ln(omur)
    asm.ldr_q(2, WS, WS_T9V)    # ln_tau
    asm.fsub_2d(23, 1, 2)       # v23 = g_lo

    asm.fmul_2d(0, 8, 29)       # v * omur
    _ldk(asm, 1, 13, "K_ONE")
    asm.fdiv_2d(1, 1, 0)        # gp_over_g
    asm.fmul_2d(18, 23, 0)
    asm.fneg_2d(18, 18)         # v18 = nu_lo

    asm.fsub_2d(19, 21, 1)      # v19 = r2_lo
    asm.fmul_2d(4, 21, 1)
    _ldk(asm, 5, 13, "K_THREE")
    _vmov(asm, 20, 22)
    asm.fmls_2d(20, 5, 4)
    asm.fmul_2d(4, 1, 1)
    _ldk(asm, 5, 13, "K_TWO")
    asm.fmla_2d(20, 5, 4)       # v20 = r3_lo
    asm.label("_iv_ba_skip_lo")

    # --- Upper branch (if any active lane is !is_lower) ---
    asm.bic_v16b(0, 11, 14)
    asm.fmov_x_d(9, 0)
    asm.umov_x_d1(10, 0)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_iv_ba_skip_hi")

    _ldk(asm, 2, 13, "K_INV_SQRT_2PI")
    asm.fmul_2d(2, 2, 26)       # phi_u = INV_SQRT_2PI * ez
    _ldk(asm, 3, 13, "K_HALF")
    asm.fmul_2d(3, 3, 26)
    asm.fmul_2d(3, 3, 27)       # Phi(-u) = 0.5 * ez * ex
    asm.fmul_2d(4, 8, 2)
    asm.fmls_2d(4, 15, 3)       # v*phi_u - m_safe*Phi(-u)
    asm.ldr_q(5, WS, WS_T5V)    # tau
    asm.fsub_2d(17, 4, 5)       # v17 = f_hi
    _ldk(asm, 6, 13, "K_TINY")
    asm.fmax_2d(2, 2, 6)
    asm.fneg_2d(16, 17)
    asm.fdiv_2d(16, 16, 2)      # v16 = nu_hi
    asm.label("_iv_ba_skip_hi")

    # Select & Householder-3 step (identical to BS!)
    _vmov(asm, 0, 16)
    asm.bit_v16b(0, 18, 14)     # nu
    _vmov(asm, 1, 21)
    asm.bit_v16b(1, 19, 14)     # r2
    _vmov(asm, 2, 22)
    asm.bit_v16b(2, 20, 14)     # r3
    _vmov(asm, 3, 17)
    asm.bit_v16b(3, 23, 14)     # err_sign
    asm.fabs_2d(5, 23)
    asm.fabs_2d(4, 17)
    asm.ldr_q(7, WS, WS_T5V)    # tau
    _ldk(asm, 16, 13, "K_TINY")
    asm.fmax_2d(7, 7, 16)
    asm.fdiv_2d(4, 4, 7)
    asm.bit_v16b(4, 5, 14)      # err_rel

    asm.fcmlt_2d_zero(5, 3)
    asm.and_v16b(5, 5, 11)
    asm.fmax_2d(6, 9, 8)
    asm.bit_v16b(9, 6, 5)

    asm.fcmgt_2d_zero(5, 3)
    asm.and_v16b(5, 5, 11)
    asm.fmin_2d(6, 10, 8)
    asm.bit_v16b(10, 6, 5)

    asm.fmul_2d(5, 0, 1)
    _ldk(asm, 6, 13, "K_ONE")
    asm.fadd_2d(7, 6, 5)
    asm.fmul_2d(16, 0, 0)
    asm.fmul_2d(16, 16, 2)
    _ldk(asm, 17, 13, "K_SIXTH")
    asm.fmla_2d(7, 17, 16)      # denom

    _ldk(asm, 16, 13, "K_HALF")
    _vmov(asm, 17, 6)
    asm.fmla_2d(17, 16, 5)
    asm.fmul_2d(17, 0, 17)
    asm.fdiv_2d(17, 17, 7)
    asm.fadd_2d(17, 8, 17)      # v_cand

    asm.fabs_2d(18, 7)
    _ldk(asm, 19, 13, "K_1E12M")
    asm.fcmgt_2d(18, 18, 19)
    asm.fcmgt_2d(19, 17, 9)
    asm.fcmgt_2d(20, 10, 17)
    asm.and_v16b(18, 18, 19)
    asm.and_v16b(18, 18, 20)

    asm.fadd_2d(19, 9, 10)
    asm.fmul_2d(19, 16, 19)
    asm.bsl_v16b(18, 17, 19)    # v_next
    asm.fsub_2d(19, 18, 8)
    asm.fabs_2d(19, 19)

    asm.bit_v16b(8, 18, 11)
    asm.fadd_2d(20, 13, 6)
    asm.bit_v16b(13, 20, 11)

    asm.fmax_2d(20, 6, 8)
    _ldk(asm, 21, 13, "K_1E15M")
    asm.fmul_2d(20, 21, 20)     # tol_step
    asm.fcmge_2d(21, 20, 19)
    _ldk(asm, 22, 13, "K_1E14M")
    asm.fcmge_2d(23, 22, 4)
    asm.and_v16b(21, 21, 23)
    _ldk(asm, 23, 13, "K_TINY")
    asm.fmax_2d(23, 23, 8)
    asm.fmul_2d(23, 22, 23)     # tol_brack = 1e-14 * max(tiny, v)
    asm.fsub_2d(22, 10, 9)
    asm.fcmge_2d(22, 23, 22)
    _ldk(asm, 23, 13, "K_1E10M")
    asm.fcmge_2d(23, 23, 4)
    asm.and_v16b(22, 22, 23)
    asm.orr_v16b(21, 21, 22)
    asm.and_v16b(21, 21, 11)
    asm.orr_v16b(12, 12, 21)
    asm.bic_v16b(11, 11, 21)

    asm.subs_imm(14, 14, 1)
    asm.b_cond("eq", "_iv_ba_done")
    asm.fmov_x_d(9, 11)
    asm.umov_x_d1(10, 11)
    asm.orr_reg(9, 9, 10)
    asm.cbnz(9, "_iv_ba_loop")

    asm.label("_iv_ba_done")
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_T2V)    # sqrtT
    asm.fdiv_2d(0, 8, 0)        # sig
    asm.ldr_q(1, WS, WS_T3V)    # is_arb
    asm.ldr_q(2, WS, WS_T4V)    # is_int
    _ldk(asm, 3, 13, "K_ZERO")
    _ldk(asm, 4, 13, "K_NAN")
    _vmov(asm, 5, 2)
    asm.bsl_v16b(5, 3, 0)
    _vmov(asm, 6, 1)
    asm.bsl_v16b(6, 4, 5)
    asm.str_q(6, WS, WS_IV_SIG)

    _ldk(asm, 5, 13, "K_THREE")
    _vmov(asm, 7, 12)
    asm.bsl_v16b(7, 3, 5)
    _ldk(asm, 5, 13, "K_TWO")
    _vmov(asm, 0, 2)
    asm.bsl_v16b(0, 5, 7)
    _ldk(asm, 5, 13, "K_ONE")
    _vmov(asm, 7, 1)
    asm.bsl_v16b(7, 5, 0)
    asm.str_q(7, WS, WS_IV_ST)
    asm.str_q(13, WS, WS_IV_IT)

    # Reprice to compute exact price residual
    asm.ldr_q(0, WS, WS_IN_VP)
    asm.str_q(0, WS, WS_SAVE_PMKT)
    asm.str_q(1, WS, WS_SAVE_ARB)
    _vmov(asm, 5, 1)
    asm.bsl_v16b(5, 3, 6)
    asm.str_q(5, WS, WS_IN_VP)
    asm.bl("_price_greeks_2d")
    asm.ldr_q(0, WS, WS_SAVE_PMKT)
    asm.str_q(0, WS, WS_IN_VP)

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(1, WS, WS_OUT_PR)
    asm.fsub_2d(1, 1, 0)
    asm.ldr_q(2, WS, WS_SAVE_ARB)
    _ldk(asm, 4, 13, "K_NAN")
    asm.bsl_v16b(2, 4, 1)
    asm.str_q(2, WS, WS_IV_RES)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_invert_iv_dispatch_2d(asm: Arm64Asm) -> None:
    """Dispatch pair to _invert_iv_bs_2d, _invert_iv_bach_2d, or both (mixed pair).

    Preserves x19..x28, FP, LR. Internal non-AAPCS64 SIMD ABI: clobbers v0..v31 (including d8..d15).
    """
    asm.label("_invert_iv_dispatch_2d")
    asm.stp_pre(FP, LR, SP, -16)

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_IN_MD)
    _ldk(asm, 1, 13, "K_TWO")
    asm.fcmeq_2d(2, 0, 1)       # m_bach
    asm.fmov_x_d(9, 2)
    asm.umov_x_d1(10, 2)
    asm.orr_reg(11, 9, 10)
    asm.cbz(11, "_iv_disp_bs")
    asm.and_reg(11, 9, 10)
    asm.cbnz(11, "_iv_disp_bach")

    # Mixed pair: save SF, K, MD; sanitize Bachelier lane for BS call; run both and blend!
    asm.ldr_q(3, WS, WS_IN_SF)
    asm.ldr_q(4, WS, WS_IN_K)
    asm.str_q(3, WS, WS_MIX_SF)
    asm.str_q(4, WS, WS_MIX_K)
    asm.str_q(0, WS, WS_MIX_MD)

    _ldk(asm, 5, 13, "K_ONE")
    _ldk(asm, 6, 13, "K_ZERO")
    _vmov(asm, 7, 2)
    asm.bsl_v16b(7, 5, 3)
    asm.str_q(7, WS, WS_IN_SF)
    _vmov(asm, 7, 2)
    asm.bsl_v16b(7, 5, 4)
    asm.str_q(7, WS, WS_IN_K)
    _vmov(asm, 7, 2)
    asm.bsl_v16b(7, 6, 0)
    asm.str_q(7, WS, WS_IN_MD)

    asm.bl("_invert_iv_bs_2d")
    for src, dst in (
        (WS_IV_SIG, WS_MIX_SIG),
        (WS_IV_ST, WS_MIX_ST),
        (WS_IV_IT, WS_MIX_IT),
        (WS_IV_RES, WS_MIX_RES),
    ):
        asm.ldr_q(0, WS, src)
        asm.str_q(0, WS, dst)

    # Restore SF, K; set MD = 2.0 for Bachelier pass
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(3, WS, WS_MIX_SF)
    asm.ldr_q(4, WS, WS_MIX_K)
    _ldk(asm, 5, 13, "K_TWO")
    asm.str_q(3, WS, WS_IN_SF)
    asm.str_q(4, WS, WS_IN_K)
    asm.str_q(5, WS, WS_IN_MD)
    asm.bl("_invert_iv_bach_2d")

    # Restore original MD and blend results using m_bach
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_MIX_MD)
    asm.str_q(0, WS, WS_IN_MD)
    _ldk(asm, 1, 13, "K_TWO")
    asm.fcmeq_2d(2, 0, 1)       # m_bach
    for slot, mix_slot in (
        (WS_IV_SIG, WS_MIX_SIG),
        (WS_IV_ST, WS_MIX_ST),
        (WS_IV_IT, WS_MIX_IT),
        (WS_IV_RES, WS_MIX_RES),
    ):
        asm.ldr_q(3, WS, slot)      # bach result
        asm.ldr_q(4, WS, mix_slot)  # bs result
        _vmov(asm, 5, 2)
        asm.bsl_v16b(5, 3, 4)
        asm.str_q(5, WS, slot)
    asm.b("_iv_disp_done")

    asm.label("_iv_disp_bs")
    asm.bl("_invert_iv_bs_2d")
    asm.b("_iv_disp_done")

    asm.label("_iv_disp_bach")
    asm.bl("_invert_iv_bach_2d")

    asm.label("_iv_disp_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART 4: PAIR LOAD/STORE HELPERS & ENTRY POINT (`_main`)
# ==============================================================================


def _emit_load_pair_subroutine(asm: Arm64Asm) -> None:
    """Load 2 FP64 elements from SoA column base x0 at index x1 (clamping last odd element).

    Input:  x0 = col_base_ptr, x1 = i, x2 = N
    Output: v0.2d = {col[i], col[min(i+1, N-1)]}
    Clobbers x9, x10. Preserves x0..x8, x19..x28.
    """
    asm.label("_load_pair")
    asm.add_imm(9, 1, 1)
    asm.cmp(9, 2)
    asm.b_cond("hs", "_lp_tail")
    asm.lsl_imm(10, 1, 3)
    asm.add(10, 0, 10)
    asm.ldr_q(0, 10, 0)
    asm.ret()
    asm.label("_lp_tail")
    asm.lsl_imm(10, 1, 3)
    asm.add(10, 0, 10)
    asm.ldr_d(0, 10, 0)
    asm.dup_2d_elem0(0, 0)
    asm.ret()


def _emit_store_pair_subroutine(asm: Arm64Asm) -> None:
    """Store 2 FP64 elements from v0.2d into SoA column base x0 at index x1 (1 element if i+1 == N).

    Input:  x0 = col_base_ptr, x1 = i, x2 = N, v0.2d = value
    Clobbers x9, x10. Preserves x0..x8, x19..x28.
    """
    asm.label("_store_pair")
    asm.add_imm(9, 1, 1)
    asm.cmp(9, 2)
    asm.b_cond("hs", "_sp_tail")
    asm.lsl_imm(10, 1, 3)
    asm.add(10, 0, 10)
    asm.str_q(0, 10, 0)
    asm.ret()
    asm.label("_sp_tail")
    asm.lsl_imm(10, 1, 3)
    asm.add(10, 0, 10)
    asm.str_d(0, 10, 0)
    asm.ret()


def _emit_check_finite_d(asm: Arm64Asm, dreg: int, scratch_x: int, err_lbl: str) -> None:
    """Reject BOTH NaN and +/-Inf via IEEE-754 exponent mask 0x7FF."""
    asm.fmov_x_d(scratch_x, dreg)
    asm.ubfx(scratch_x, scratch_x, 52, 11)
    asm.cmp_imm(scratch_x, 0x7FF)
    asm.b_cond("eq", err_lbl)


def build_vanilla_binary(out_path: pathlib.Path | None = None) -> dict:
    """Assemble and emit signed standalone `dist/vanilla_arm64` Mach-O executable."""
    root = pathlib.Path(__file__).resolve().parent.parent
    target = out_path or (root / "dist" / "vanilla_arm64")

    asm = Arm64Asm()
    _add_rodata_constants(asm)

    # ---------------- Entry Point (_main at code offset 0) ----------------
    # macOS LC_MAIN entry: x0 = argc, x1 = argv
    asm.label("_main")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_args_ok")
    emit_exit(asm, EXIT_BAD_ARGS)
    asm.label("_args_ok")

    asm.ldr(19, 1, 8)   # x19 = argv[1] (in_path)
    asm.ldr(20, 1, 16)  # x20 = argv[2] (out_path)

    # Allocate 16 KiB workspace arena WS (x28)
    asm.mov_imm64(1, WS_SIZE)
    emit_mmap_anon(asm, 1, WS, err_code=EXIT_MMAP_FAIL)
    asm.str(20, WS, WS_OUT_PATH)

    # Open input, fstat64, save (st_dev, st_ino), early-check static alias, mmap RO
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.movz(2, HEADER_BYTES)
    asm.add_imm(3, WS, WS_IN_DEV)
    asm.bl("_open_check_mmap_ro")
    asm.str(0, WS, WS_IN_MAP)     # x0 = in_map
    asm.str(1, WS, WS_FILE_SIZE)  # x1 = file_size
    asm.mov(21, 0)                  # x21 = in_map
    asm.mov(22, 1)                  # x22 = file_size

    # Validate header: magic, mode <= 3, 1 <= N <= MAX_N, 1 <= max_iter <= MAX_ITER_LIMIT
    asm.ldr(9, 21, 0)   # magic
    asm.mov_imm64(10, MAGIC_IN)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_err_bad_hdr")

    asm.ldr(23, 21, 8)   # x23 = mode
    asm.cmp_imm(23, 3)
    asm.b_cond("hi", "_err_bad_hdr")

    asm.ldr(24, 21, 16)  # x24 = N
    asm.cbz(24, "_err_bad_hdr")
    asm.mov_imm64(10, MAX_N)
    asm.cmp(24, 10)
    asm.b_cond("hi", "_err_bad_hdr")

    asm.ldr(25, 21, 32)  # x25 = max_iter
    asm.cbz(25, "_err_bad_hdr")
    asm.cmp_imm(25, MAX_ITER_LIMIT)
    asm.b_cond("hi", "_err_bad_hdr")

    # Overflow-checked exact input file size: 64 + in_cols * N * 8 == file_size
    # (N <= 500_000 and in_cols <= 8, so in_cols * N * 8 <= 32,000,000 — guaranteed overflow-free!)
    asm.movz(9, 8)
    asm.cmp_imm(23, 3)
    asm.b_cond("ne", "_in_cols_8")
    asm.movz(9, 1)
    asm.label("_in_cols_8")
    asm.mul(10, 9, 24)
    asm.lsl_imm(10, 10, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.cmp(22, 10)
    asm.b_cond("ne", "_err_bad_hdr")

    asm.str(23, WS, WS_MODE)
    asm.str(24, WS, WS_N)
    asm.str(25, WS, WS_MAX_ITER)
    asm.add_imm(26, 21, HEADER_BYTES)  # x26 = in_data
    asm.str(26, WS, WS_IN_DATA)

    # ---------------- Input Finiteness & Domain Validation (OUTSIDE timer) ----------------
    asm.lsl_imm(27, 24, 3)  # x27 = col_stride = N * 8
    asm.cmp_imm(23, 3)
    asm.b_cond("ne", "_val_contracts")

    # Mode 3 validation: check N floats finite
    asm.movz(19, 0)
    asm.label("_val_m3_loop")
    asm.cmp(19, 24)
    asm.b_cond("hs", "_val_done")
    asm.lsl_imm(9, 19, 3)
    asm.add(9, 26, 9)
    asm.ldr_d(0, 9, 0)
    _emit_check_finite_d(asm, 0, 10, "_err_domain")
    asm.add_imm(19, 19, 1)
    asm.b("_val_m3_loop")

    # Modes 0, 1, 2 contract validation
    asm.label("_val_contracts")
    asm.ldr_d_lit(10, "s_one")
    asm.ldr_d_lit(11, "s_negone")
    asm.ldr_d_lit(12, "s_two")
    asm.movz(19, 0)  # i = 0

    asm.label("_val_c_loop")
    asm.cmp(19, 24)
    asm.b_cond("hs", "_val_done")
    asm.lsl_imm(9, 19, 3)
    asm.add(10, 26, 9)  # &sf[i]

    # Load all 8 fields at stride x27 into d0..d7 and check finiteness!
    for idx in range(8):
        asm.ldr_d(idx, 10, 0)
        _emit_check_finite_d(asm, idx, 11, "_err_domain")
        if idx < 7:
            asm.add(10, 10, 27)

    # T (d2) > 0
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_err_domain")

    # w (d6) must be +1.0 or -1.0
    asm.fcmp_d(6, 10)
    asm.b_cond("eq", "_val_w_ok")
    asm.fcmp_d(6, 11)
    asm.b_cond("ne", "_err_domain")
    asm.label("_val_w_ok")

    # model (d7) must be 0.0, 1.0, or 2.0
    asm.fcmp_d_zero(7)
    asm.b_cond("eq", "_val_m_ln")
    asm.fcmp_d(7, 10)
    asm.b_cond("eq", "_val_m_ln")
    asm.fcmp_d(7, 12)
    asm.b_cond("eq", "_val_m_ba")
    asm.b("_err_domain")

    asm.label("_val_m_ln")
    # For BSM/Black-76, sf (d0) > 0 and K (d1) > 0
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_err_domain")
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_err_domain")

    asm.label("_val_m_ba")
    # For Mode 0 (Pricing), sigma (d5) >= 0
    asm.cbnz(23, "_val_next")
    asm.fcmp_d_zero(5)
    asm.b_cond("lt", "_err_domain")

    asm.label("_val_next")
    asm.add_imm(19, 19, 1)
    asm.b("_val_c_loop")

    asm.label("_val_done")

    # ---------------- Allocate Output Buffer (OUTSIDE timer) ----------------
    # n_cols_out: mode 0 -> 8, mode 1 -> 4, mode 2 -> 12, mode 3 -> 6
    asm.movz(9, 8)
    asm.cmp_imm(23, 0)
    asm.b_cond("eq", "_ncols_set")
    asm.movz(9, 4)
    asm.cmp_imm(23, 1)
    asm.b_cond("eq", "_ncols_set")
    asm.movz(9, 12)
    asm.cmp_imm(23, 2)
    asm.b_cond("eq", "_ncols_set")
    asm.movz(9, 6)
    asm.label("_ncols_set")
    asm.str(9, WS, WS_NCOLS_OUT)

    asm.mul(10, 9, 24)
    asm.lsl_imm(10, 10, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.str(10, WS, WS_OUT_BYTES)
    emit_mmap_anon(asm, 10, 21, err_code=EXIT_MMAP_FAIL)  # x21 = out_buf
    asm.str(21, WS, WS_OUT_BUF)
    asm.add_imm(22, 21, HEADER_BYTES)  # x22 = out_data
    asm.str(22, WS, WS_OUT_DATA)

    asm.movz(9, 0)
    asm.str(9, WS, WS_N_CONV)
    asm.str(9, WS, WS_N_ARB)

    # ---------------- Start Hardware Compute-Only Timer ----------------
    asm.mrs_cntfrq(9)
    asm.str(9, WS, WS_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    # Dispatch by mode (x23)
    asm.cmp_imm(23, 3)
    asm.b_cond("eq", "_run_mode3")
    asm.cmp_imm(23, 0)
    asm.b_cond("eq", "_run_mode0")
    asm.b("_run_mode12")

    # ---------------- MODE 3: Transcendental ULP Probe ----------------
    asm.label("_run_mode3")
    asm.movz(19, 0)  # i = 0
    asm.label("_m3_loop")
    asm.cmp(19, 24)
    asm.b_cond("hs", "_m3_done")

    asm.mov(0, 26)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_load_pair")
    asm.str_q(0, WS, WS_IN_SF)  # save x

    # col 0: exp(x)
    asm.bl("_neon_exp_2d")
    asm.mov(0, 22)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_store_pair")

    # col 1: log(|x| + 1e-6)
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_IN_SF)
    asm.fabs_2d(0, 0)
    _ldk(asm, 1, 13, "K_1E6M")
    asm.fadd_2d(0, 0, 1)
    asm.bl("_neon_log_2d")
    asm.add(0, 22, 27)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_store_pair")

    # col 2: phi(x), col 3: Phi(x)
    asm.ldr_q(0, WS, WS_IN_SF)
    asm.bl("_neon_norm_pdf_cdf_2d")
    asm.str_q(1, WS, WS_T0V)  # Phi(x)
    asm.add(0, 22, 27)
    asm.add(0, 0, 27)         # col 2
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_store_pair")

    asm.ldr_q(0, WS, WS_T0V)
    asm.add(0, 22, 27)
    asm.add(0, 0, 27)
    asm.add(0, 0, 27)         # col 3
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_store_pair")

    # col 4: erfc(x), col 5: erfcx(|x|) with 1-FMA Dekker exact-square for exp(-x^2)
    asm.ldr_q(8, WS, WS_IN_SF)  # v8 = x
    asm.fmul_2d(9, 8, 8)        # x2
    asm.fneg_2d(10, 9)          # -x2
    asm.fmla_2d(10, 8, 8)       # x2_err = -x2 + x*x
    asm.fneg_2d(0, 9)
    asm.bl("_neon_exp_2d")
    asm.fmls_2d(0, 0, 10)       # ez2 = exp(-x2)*(1 - x2_err)
    asm.str_q(0, WS, WS_T0V)    # save ez2
    _vmov(asm, 1, 0)
    asm.fabs_2d(0, 8)
    asm.bl("_neon_erfcx_2d")    # v0 = ex
    asm.str_q(0, WS, WS_T1V)    # save ex

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(1, WS, WS_T0V)    # ez2
    asm.fmul_2d(1, 1, 0)        # erfc_pos = ez2 * ex
    _ldk(asm, 2, 13, "K_TWO")
    asm.fsub_2d(2, 2, 1)        # 2 - erfc_pos
    _ldk(asm, 3, 13, "K_ZERO")
    asm.fcmge_2d(3, 8, 3)       # x >= 0
    asm.bsl_v16b(3, 1, 2)       # erfc(x)
    _vmov(asm, 0, 3)
    asm.lsl_imm(9, 27, 2)       # 4 * stride
    asm.add(0, 22, 9)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_store_pair")

    asm.ldr_q(0, WS, WS_T1V)    # erfcx(|x|)
    asm.lsl_imm(9, 27, 2)
    asm.add(9, 9, 27)           # 5 * stride
    asm.add(0, 22, 9)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.bl("_store_pair")

    asm.add_imm(19, 19, 2)
    asm.b("_m3_loop")

    asm.label("_m3_done")
    asm.str(24, WS, WS_N_CONV)
    asm.b("_compute_done")

    # ---------------- MODE 0: Vectorized Pricing + 7 Analytical Greeks ----------------
    # Single-branch bottom-tested bulk pair loop (hoists i+1 < N out of all 16 loads/stores!)
    asm.label("_run_mode0")
    asm.movz(19, 0)             # x19 = byte offset into column
    asm.lsr_imm(25, 24, 1)
    asm.lsl_imm(25, 25, 4)      # x25 = (N & ~1) * 8
    asm.cbz(25, "_m0_tail_check")

    asm.label("_m0_bulk_loop")
    asm.add(20, 26, 19)
    for slot in (WS_IN_SF, WS_IN_K, WS_IN_T, WS_IN_R, WS_IN_Q, WS_IN_VP, WS_IN_W, WS_IN_MD):
        asm.ldr_q(0, 20, 0)
        asm.str_q(0, WS, slot)
        asm.add(20, 20, 27)

    asm.bl("_price_greeks_2d")

    asm.add(20, 22, 19)
    for slot in (WS_OUT_PR, WS_OUT_DL, WS_OUT_GM, WS_OUT_VG, WS_OUT_TH, WS_OUT_RH, WS_OUT_VN, WS_OUT_VL):
        asm.ldr_q(0, WS, slot)
        asm.str_q(0, 20, 0)
        asm.add(20, 20, 27)

    asm.add_imm(19, 19, 16)
    asm.cmp(19, 25)
    asm.b_cond("lo", "_m0_bulk_loop")

    asm.label("_m0_tail_check")
    asm.tbz(24, 0, "_m0_done")
    asm.add(20, 26, 19)
    for slot in (WS_IN_SF, WS_IN_K, WS_IN_T, WS_IN_R, WS_IN_Q, WS_IN_VP, WS_IN_W, WS_IN_MD):
        asm.ldr_d(0, 20, 0)
        asm.dup_2d_elem0(0, 0)
        asm.str_q(0, WS, slot)
        asm.add(20, 20, 27)

    asm.bl("_price_greeks_2d")

    asm.add(20, 22, 19)
    for slot in (WS_OUT_PR, WS_OUT_DL, WS_OUT_GM, WS_OUT_VG, WS_OUT_TH, WS_OUT_RH, WS_OUT_VN, WS_OUT_VL):
        asm.ldr_d(0, WS, slot)
        asm.str_d(0, 20, 0)
        asm.add(20, 20, 27)

    asm.label("_m0_done")
    asm.str(24, WS, WS_N_CONV)
    asm.b("_compute_done")

    # ---------------- MODES 1 & 2: IV Inversion (+ Round-Trip Greeks for Mode 2) ----------------
    # Single-branch bottom-tested bulk pair loop (zero per-column _load_pair/_store_pair calls!)
    asm.label("_run_mode12")
    asm.movz(19, 0)             # x19 = byte offset into column
    asm.lsr_imm(25, 24, 1)
    asm.lsl_imm(25, 25, 4)      # x25 = (N & ~1) * 8
    asm.cbz(25, "_m12_tail_check")

    asm.label("_m12_bulk_loop")
    asm.add(20, 26, 19)
    for slot in (WS_IN_SF, WS_IN_K, WS_IN_T, WS_IN_R, WS_IN_Q, WS_IN_VP, WS_IN_W, WS_IN_MD):
        asm.ldr_q(0, 20, 0)
        asm.str_q(0, WS, slot)
        asm.add(20, 20, 27)

    asm.bl("_invert_iv_dispatch_2d")

    asm.add(20, 22, 19)
    for slot in (WS_IV_SIG, WS_IV_ST, WS_IV_IT, WS_IV_RES):
        asm.ldr_q(0, WS, slot)
        asm.str_q(0, 20, 0)
        asm.add(20, 20, 27)

    # Tally n_conv (status == 0 ONLY) and n_arb (status == 1) for both valid lanes
    asm.ldr(14, WS, WS_N_CONV)
    asm.ldr(15, WS, WS_N_ARB)
    asm.ldr_d(0, WS, WS_IV_ST)
    asm.fcvtzs_x_d(9, 0)
    asm.cbz(9, "_m12_bc0")
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_m12_bl1")
    asm.add_imm(15, 15, 1)
    asm.b("_m12_bl1")
    asm.label("_m12_bc0")
    asm.add_imm(14, 14, 1)

    asm.label("_m12_bl1")
    asm.ldr_d(0, WS, WS_IV_ST + 8)
    asm.fcvtzs_x_d(9, 0)
    asm.cbz(9, "_m12_bc1")
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_m12_bcnt_done")
    asm.add_imm(15, 15, 1)
    asm.b("_m12_bcnt_done")
    asm.label("_m12_bc1")
    asm.add_imm(14, 14, 1)

    asm.label("_m12_bcnt_done")
    asm.str(14, WS, WS_N_CONV)
    asm.str(15, WS, WS_N_ARB)

    # Mode 2: store repriced price + all 7 analytical Greeks (cols 4..11)
    asm.cmp_imm(23, 2)
    asm.b_cond("ne", "_m12_bulk_next")

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_IV_ST)
    _ldk(asm, 1, 13, "K_ONE")
    asm.fcmeq_2d(2, 0, 1)       # is_arb
    asm.str_q(2, WS, WS_SAVE_ARB)
    asm.ldr_q(3, WS, WS_IV_SIG)
    asm.movi_2d_zero(4)
    asm.bsl_v16b(2, 4, 3)       # sig_ok
    asm.str_q(2, WS, WS_IN_VP)
    asm.bl("_price_greeks_2d")

    asm.adr(13, "c_const_tbl")
    asm.ldr_q(2, WS, WS_SAVE_ARB)
    _ldk(asm, 4, 13, "K_NAN")
    for slot in (WS_OUT_PR, WS_OUT_DL, WS_OUT_GM, WS_OUT_VG, WS_OUT_TH, WS_OUT_RH, WS_OUT_VN, WS_OUT_VL):
        asm.ldr_q(0, WS, slot)
        asm.bit_v16b(0, 4, 2)
        asm.str_q(0, 20, 0)
        asm.add(20, 20, 27)

    asm.label("_m12_bulk_next")
    asm.add_imm(19, 19, 16)
    asm.cmp(19, 25)
    asm.b_cond("lo", "_m12_bulk_loop")

    # Odd tail element (if N is odd)
    asm.label("_m12_tail_check")
    asm.tbz(24, 0, "_compute_done")
    asm.add(20, 26, 19)
    for slot in (WS_IN_SF, WS_IN_K, WS_IN_T, WS_IN_R, WS_IN_Q, WS_IN_VP, WS_IN_W, WS_IN_MD):
        asm.ldr_d(0, 20, 0)
        asm.dup_2d_elem0(0, 0)
        asm.str_q(0, WS, slot)
        asm.add(20, 20, 27)

    asm.bl("_invert_iv_dispatch_2d")

    asm.add(20, 22, 19)
    for slot in (WS_IV_SIG, WS_IV_ST, WS_IV_IT, WS_IV_RES):
        asm.ldr_d(0, WS, slot)
        asm.str_d(0, 20, 0)
        asm.add(20, 20, 27)

    asm.ldr(14, WS, WS_N_CONV)
    asm.ldr(15, WS, WS_N_ARB)
    asm.ldr_d(0, WS, WS_IV_ST)
    asm.fcvtzs_x_d(9, 0)
    asm.cbz(9, "_m12_tc0")
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_m12_tcnt_done")
    asm.add_imm(15, 15, 1)
    asm.b("_m12_tcnt_done")
    asm.label("_m12_tc0")
    asm.add_imm(14, 14, 1)
    asm.label("_m12_tcnt_done")
    asm.str(14, WS, WS_N_CONV)
    asm.str(15, WS, WS_N_ARB)

    asm.cmp_imm(23, 2)
    asm.b_cond("ne", "_compute_done")
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(0, WS, WS_IV_ST)
    _ldk(asm, 1, 13, "K_ONE")
    asm.fcmeq_2d(2, 0, 1)
    asm.str_q(2, WS, WS_SAVE_ARB)
    asm.ldr_q(3, WS, WS_IV_SIG)
    asm.movi_2d_zero(4)
    asm.bsl_v16b(2, 4, 3)
    asm.str_q(2, WS, WS_IN_VP)
    asm.bl("_price_greeks_2d")
    asm.adr(13, "c_const_tbl")
    asm.ldr_q(2, WS, WS_SAVE_ARB)
    _ldk(asm, 4, 13, "K_NAN")
    for slot in (WS_OUT_PR, WS_OUT_DL, WS_OUT_GM, WS_OUT_VG, WS_OUT_TH, WS_OUT_RH, WS_OUT_VN, WS_OUT_VL):
        asm.ldr_q(0, WS, slot)
        asm.bit_v16b(0, 4, 2)
        asm.str_d(0, 20, 0)
        asm.add(20, 20, 27)

    # ---------------- Stop Hardware Timer & Write Output File ----------------
    asm.label("_compute_done")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, WS, WS_T0)
    asm.sub(9, 9, 10)  # compute_ticks

    asm.ldr(21, WS, WS_OUT_BUF)
    asm.mov_imm64(10, MAGIC_OUT)
    asm.str(10, 21, 0)
    asm.ldr(10, WS, WS_MODE)
    asm.str(10, 21, 8)
    asm.ldr(10, WS, WS_N)
    asm.str(10, 21, 16)
    asm.ldr(10, WS, WS_NCOLS_OUT)
    asm.str(10, 21, 24)
    asm.str(9, 21, 32)  # compute_ticks
    asm.ldr(10, WS, WS_CNTFRQ)
    asm.str(10, 21, 40)
    asm.ldr(10, WS, WS_N_CONV)
    asm.str(10, 21, 48)
    asm.ldr(10, WS, WS_N_ARB)
    asm.str(10, 21, 56)

    asm.ldr(0, WS, WS_OUT_PATH)
    asm.mov(1, 21)
    asm.ldr(2, WS, WS_OUT_BYTES)
    asm.ldr(3, WS, WS_IN_DEV)
    asm.ldr(4, WS, WS_IN_INO)
    asm.bl("_write_file")
    emit_exit(asm, 0)

    asm.label("_err_bad_hdr")
    emit_exit(asm, EXIT_BAD_HEADER)

    asm.label("_err_domain")
    emit_exit(asm, EXIT_DOMAIN_ERR)

    # ---------------- Subroutines ----------------
    emit_open_check_alias_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    _emit_load_pair_subroutine(asm)
    _emit_store_pair_subroutine(asm)
    _emit_neon_exp_2d(asm)
    _emit_neon_log_2d(asm)
    _emit_neon_erfcx_2d(asm)
    _emit_neon_norm_pdf_cdf_2d(asm)
    _emit_price_greeks_2d(asm)
    _emit_invert_iv_bs_2d(asm)
    _emit_invert_iv_bach_2d(asm)
    _emit_invert_iv_dispatch_2d(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, target, identifier="vanilla_arm64")


if __name__ == "__main__":
    info = build_vanilla_binary()
    print(
        f"Built {info['binary']}: {info['total_bytes']:,} B "
        f"({info['instruction_count']:,} ARM64 instructions, {info['rodata_bytes']:,} B rodata, "
        f"sha256={info['sha256'][:16]}...)"
    )
