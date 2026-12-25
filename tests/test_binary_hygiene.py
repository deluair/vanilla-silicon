"""Gate 1 & Gate 3: Manifest SHA-256, binary hygiene, full-disassembly NEON/reg-31/x18 scan, zero leaks."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import struct
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "vanilla_arm64"
MANIFEST = ROOT / "data" / "manifest.json"

PRIVATE_PATH_RE = re.compile(r"/(?:Users|home|Volumes)/[A-Za-z0-9_.-]+|dotfiles/bin/")
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?:gmail\.com|utk\.edu|yahoo\.com|outlook\.com|icloud\.com)"
)
PRIVATE_HOST_RE = re.compile(r"\b(?:mm4|macmini|dulalm[45]|agentbox[23]?)\b")
VALID_SP_LINE_RE = re.compile(r"\b(?:add|sub)\s+sp,\s*sp,\s*#|\[sp(?:,|\])|\badd\s+x\d+,\s*sp,\s*#")
TEXT_EXTS = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".csv"}
REQUIRED_NEON_OPCODES = (
    "fmla.2d",
    "fmls.2d",
    "fadd.2d",
    "fsub.2d",
    "fmul.2d",
    "fdiv.2d",
    "fsqrt.2d",
    "fmax.2d",
    "fmin.2d",
    "fcmgt.2d",
    "fcmge.2d",
    "fcmeq.2d",
    "fcmle.2d",
    "bsl.16b",
    "bic.16b",
    "mvn.16b",
    "sshr.2d",
    "shl.2d",
    "scvtf.2d",
    "fcvtns.2d",
    "frintn.2d",
)


def test_manifest_sha256_readonly() -> None:
    proc = subprocess.run(
        ["python3", str(ROOT / "scripts" / "fetch_data.py"), "--verify"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"fetch_data.py --verify failed:\n{proc.stderr}"


def test_benchmark_receipt_binary_hashes_match_disk() -> None:
    bench = json.loads((ROOT / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
    for key in ("arm64", "neon_c", "scalar_c"):
        entry = bench["binaries"][key]
        p = ROOT / entry["path"]
        assert p.is_file(), f"Missing binary {p}"
        assert os.access(p, os.X_OK), f"Binary is not executable: {p}"
        raw = p.read_bytes()
        assert isinstance(entry["size_bytes"], int) and entry["size_bytes"] > 0
        assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64
        if key == "arm64":
            # Pure-Python Mach-O emitter is bit-for-bit deterministic across all Apple Silicon hosts/SDKs.
            assert len(raw) == entry["size_bytes"], f"{key} size mismatch: disk={len(raw)} vs json={entry['size_bytes']}"
            actual_sha = hashlib.sha256(raw).hexdigest()
            assert actual_sha == entry["sha256"], f"{key} SHA-256 mismatch: disk={actual_sha} vs json={entry['sha256']}"
        else:
            # Locally clang-rebuilt C baselines embed host SDK LC_BUILD_VERSION, LC_UUID, and -mcpu=native codegen.
            assert len(raw) >= 4096, f"{key} unexpectedly small: {len(raw)} B"
            magic, cputype = struct.unpack_from("<II", raw, 0)
            assert (magic, cputype) == (0xFEEDFACF, 0x0100000C), f"{key} is not a 64-bit arm64 Mach-O executable"


def test_binary_exists_and_under_64kib() -> None:
    assert ARM_BIN.is_file(), f"Missing binary: {ARM_BIN}"
    size = ARM_BIN.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B exceeds 65536 B budget"


def test_zero_undefined_external_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM_BIN)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed with rc={proc.returncode}:\n{proc.stderr}"
    assert proc.stdout.strip() == "", f"Unexpected external symbols in nm -u:\n{proc.stdout}"


def test_valid_adhoc_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM_BIN)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stderr}"
    assert "valid on disk" in proc.stderr


def test_full_disassembly_neon_reg31_and_x18_hygiene() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    for op in REQUIRED_NEON_OPCODES:
        assert op in disasm, f"Required NEON FP64 opcode `{op}` missing from disassembly"

    neon_count = sum(1 for line in disasm.splitlines() if ".2d" in line or ".16b" in line)
    assert neon_count >= 500, f"Expected >= 500 NEON instructions, got {neon_count}"

    bad_mov_sp = [line for line in disasm.splitlines() if re.search(r"\bmov\s+x\d+,\s*sp\b", line)]
    assert not bad_mov_sp, f"Forbidden `mov x*, sp` found:\n{bad_mov_sp[:5]}"

    any_xzr = [line for line in disasm.splitlines() if re.search(r"\b[xw]zr\b", line)]
    assert not any_xzr, f"Unexpected `xzr`/`wzr` operand found:\n{any_xzr[:5]}"

    any_x18 = [line for line in disasm.splitlines() if re.search(r"\b[xw]18\b", line)]
    assert not any_x18, f"Platform-reserved `x18`/`w18` register used:\n{any_x18[:5]}"

    bad_sp = [
        line
        for line in disasm.splitlines()
        if re.search(r"\bsp\b", line) and not VALID_SP_LINE_RE.search(line)
    ]
    assert not bad_sp, f"Unexpected `sp` usage outside stack-frame ops:\n{bad_sp[:5]}"

    bad_long = [line for line in disasm.splitlines() if "\t.long\t" in line]
    assert not bad_long, f"Invalid/unallocated instruction words found:\n{bad_long[:5]}"


def test_zero_private_paths_emails_and_hosted_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), "Hosted GitHub Actions workflows are forbidden (CI is local-only)"

    offenders: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"} for part in rel.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTS:
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if rel.as_posix() == "tests/test_binary_hygiene.py" and (
                "PRIVATE_PATH_RE" in line or "PERSONAL_EMAIL_RE" in line or "PRIVATE_HOST_RE" in line
            ):
                continue
            if PRIVATE_PATH_RE.search(line) or PERSONAL_EMAIL_RE.search(line) or PRIVATE_HOST_RE.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, "Private local paths, hosts, or personal emails found:\n" + "\n".join(offenders)
