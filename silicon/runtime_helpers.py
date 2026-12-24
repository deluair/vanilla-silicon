"""Reusable raw ARM64 machine-code XNU syscall runtime routines (zero libc, zero libm).

Direct macOS arm64 XNU BSD kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197), SYS_stat64 (338), SYS_fstat64 (339).

Includes an explicit `(st_dev, st_ino)` input==output aliasing guard executed BEFORE
any `O_TRUNC` write so passing the same file (directly or via hardlink/symlink) as
both input and output fails cleanly with exit code 7 without truncating input data.
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

SYS_EXIT = 1
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_STAT64 = 338
SYS_FSTAT64 = 339

PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT_TRUNC = 0x601
FILE_MODE_644 = 0o644

# macOS arm64 `struct stat` layout (144 bytes, verified via clang offsetof):
STAT_SIZE = 144
STAT_OFF_DEV = 0   # dev_t (4 bytes)
STAT_OFF_INO = 8   # ino_t (8 bytes)
STAT_OFF_SIZE = 96  # off_t (8 bytes)


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap.

    Clobbers x0-x5, x16. Exits with `err_code` if carry flag is set.
    """
    asm.movz(0, 0)
    if size_reg != 1:
        asm.mov(1, size_reg)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_check_alias_mmap_ro_subroutine(
    asm: Arm64Asm, fn_label: str = "_open_check_mmap_ro"
) -> None:
    """Open input O_RDONLY, fstat64 for size + (st_dev, st_ino), guard aliasing vs out_path, and mmap RO.

    Input:  x0 = in_path_ptr, x1 = out_path_ptr, x2 = min_size
    Output: x0 = mmap_ptr, x1 = file_size
    Preserves x19-x28, FP, LR.
    Exit codes:
      2 = open / fstat64 / file_size < min_size / mmap failure
      7 = input == output aliasing detected (st_dev and st_ino match BEFORE O_TRUNC)
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 336)  # [SP, #16..159] = st_in, [SP, #176..319] = st_out

    asm.mov(9, 1)  # x9 = out_path_ptr
    asm.mov(10, 2)  # x10 = min_size

    # fd = open(in_path, O_RDONLY, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd

    # fstat64(fd, &st_in)
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_fstat)

    # Check aliasing: stat64(out_path, &st_out) BEFORE any O_TRUNC!
    asm.mov(0, 9)
    asm.add_imm(1, SP, 176)
    asm.movz(16, SYS_STAT64)
    asm.svc(0x80)
    no_alias = f"{fn_label}_no_alias"
    asm.b_cond("cs", no_alias)  # out_path does not exist -> safe

    # Compare st_dev (32-bit at +0) and st_ino (64-bit at +8)
    asm.ldr_w(12, SP, 16 + STAT_OFF_DEV)
    asm.ldr_w(13, SP, 176 + STAT_OFF_DEV)
    asm.cmp(12, 13)
    asm.b_cond("ne", no_alias)
    asm.ldr(12, SP, 16 + STAT_OFF_INO)
    asm.ldr(13, SP, 176 + STAT_OFF_INO)
    asm.cmp(12, 13)
    asm.b_cond("ne", no_alias)
    # Alias detected! Close fd and exit 7 without touching out_path!
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 7)

    asm.label(no_alias)
    # Load st_size (int64 at +96) and verify >= min_size
    asm.ldr(12, SP, 16 + STAT_OFF_SIZE)  # x12 = file_size
    asm.cmp(12, 10)
    ok_size = f"{fn_label}_size_ok"
    asm.b_cond("hs", ok_size)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size)

    # mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 12)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 11)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_mmap)
    asm.mov(13, 0)  # x13 = mmap_ptr

    # close(fd)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.mov(0, 13)
    asm.mov(1, 12)
    asm.add_imm(SP, SP, 336)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """Create/truncate output file and write full buffer in a partial-write-safe loop.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len
    Preserves x19-x28, FP, LR. Exits 4 on open failure, 5 on write failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(9, 1)  # cur_ptr
    asm.mov(10, 2)  # rem

    asm.movz(1, O_WRONLY_CREAT_TRUNC)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # fd

    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nz")
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nz")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
