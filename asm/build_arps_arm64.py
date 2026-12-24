#!/usr/bin/env python3
"""Raw Python-emitted Apple Silicon AArch64+NEON Mach-O static executable generator
for Batched Arps (1945) Decline Curve Analysis (`dist/arps_arm64`).

Zero C compiler, zero libc, zero libm, zero external dylib imports.
Strict register safety: x18 forbidden; SP vs XZR strictly separated at emit time.
"""
from __future__ import annotations

import math
import os
import stat
import struct
import subprocess
from decimal import Decimal, getcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "dist" / "arps_arm64"

# Strict register sentinels (prevent any reg-31 SP/XZR confusion or x18 misuse)
SP = 31
XZR = 32


def _chk_gpr(r: int, *, allow_sp: bool = False, allow_xzr: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden register x18 (platform-reserved on macOS ARM64)")
    if r == SP:
        if not allow_sp:
            raise ValueError("SP not allowed in this operand")
        return 31
    if r == XZR:
        if not allow_xzr:
            raise ValueError("XZR not allowed in this operand")
        return 31
    if 0 <= r <= 30:
        return r
    raise ValueError(f"Invalid GPR: {r}")


def _chk_v(r: int) -> int:
    if 0 <= r <= 31:
        return r
    raise ValueError(f"Invalid vector/FP register: {r}")


class Asm:
    """Minimal, strict AArch64 + NEON (.2d) assembler with label resolution."""

    def __init__(self) -> None:
        self.code: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.const_bytes = bytearray()
        self.consts: dict[str, int] = {}

    def pc(self) -> int:
        return len(self.code) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = self.pc()

    def emit(self, insn: int) -> None:
        self.code.append(insn & 0xFFFFFFFF)

    def add_const_f64x2(self, name: str, v0: float, v1: float | None = None) -> int:
        if v1 is None:
            v1 = v0
        if name in self.consts:
            return self.consts[name]
        assert len(self.const_bytes) % 16 == 0
        off = len(self.const_bytes)
        self.consts[name] = off
        self.const_bytes += struct.pack("<2d", v0, v1)
        return off

    def add_const_u64x2(self, name: str, v0: int, v1: int | None = None) -> int:
        if v1 is None:
            v1 = v0
        if name in self.consts:
            return self.consts[name]
        assert len(self.const_bytes) % 16 == 0
        off = len(self.const_bytes)
        self.consts[name] = off
        self.const_bytes += struct.pack("<2Q", v0, v1)
        return off

    def coff(self, name: str) -> int:
        return self.consts[name]

    # ---- Control flow ----
    def b(self, target: str) -> None:
        self.fixups.append((len(self.code), "b26", target))
        self.emit(0x14000000)

    def bl(self, target: str) -> None:
        self.fixups.append((len(self.code), "bl26", target))
        self.emit(0x94000000)

    def b_cond(self, cond: str, target: str) -> None:
        cmap = {
            "eq": 0, "ne": 1, "cs": 2, "hs": 2, "cc": 3, "lo": 3,
            "mi": 4, "pl": 5, "vs": 6, "vc": 7, "hi": 8, "ls": 9,
            "ge": 10, "lt": 11, "gt": 12, "le": 13, "al": 14,
        }
        self.fixups.append((len(self.code), "b19", target))
        self.emit(0x54000000 | cmap[cond])

    def cbz(self, rt: int, target: str, is64: bool = True) -> None:
        rt = _chk_gpr(rt, allow_xzr=True)
        self.fixups.append((len(self.code), "b19", target))
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x34000000 | rt)

    def cbnz(self, rt: int, target: str, is64: bool = True) -> None:
        rt = _chk_gpr(rt, allow_xzr=True)
        self.fixups.append((len(self.code), "b19", target))
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x35000000 | rt)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm & 0xFFFF) << 5))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntfrq(self, rt: int) -> None:
        rt = _chk_gpr(rt)
        self.emit(0xD53BE000 | rt)

    def mrs_cntvct(self, rt: int) -> None:
        rt = _chk_gpr(rt)
        self.emit(0xD53BE040 | rt)

    def adr(self, rd: int, target: str) -> None:
        rd = _chk_gpr(rd)
        self.fixups.append((len(self.code), "adr", target))
        self.emit(0x10000000 | rd)

    # ---- Integer arithmetic & moves ----
    def movz(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        sf = 1 if is64 else 0
        hw = shift // 16
        self.emit((sf << 31) | (0b10100101 << 23) | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0, is64: bool = True) -> None:
        rd = _chk_gpr(rd)
        assert shift in (0, 16, 32, 48)
        sf = 1 if is64 else 0
        hw = shift // 16
        self.emit((sf << 31) | (0b11100101 << 23) | (hw << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        self.movz(rd, val & 0xFFFF, 0)
        for sh in (16, 32, 48):
            chunk = (val >> sh) & 0xFFFF
            if chunk:
                self.movk(rd, chunk, sh)

    def mov(self, rd: int, rm: int, is64: bool = True) -> None:
        if rd == SP or rm == SP:
            self.add_imm(rd, rm, 0, is64=is64)
        else:
            rd_e = _chk_gpr(rd)
            rm_e = _chk_gpr(rm, allow_xzr=True)
            sf = 1 if is64 else 0
            # ORR Xd, XZR, Xm
            self.emit((sf << 31) | 0x2A0003E0 | (rm_e << 16) | rd_e)

    def add_imm(self, rd: int, rn: int, imm12: int, *, shift12: bool = False, is64: bool = True) -> None:
        rd_e = _chk_gpr(rd, allow_sp=True)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 <= 4095
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x11000000 | (sh << 22) | (imm12 << 10) | (rn_e << 5) | rd_e)

    def sub_imm(self, rd: int, rn: int, imm12: int, *, shift12: bool = False, is64: bool = True) -> None:
        rd_e = _chk_gpr(rd, allow_sp=True)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 <= 4095
        sf = 1 if is64 else 0
        sh = 1 if shift12 else 0
        self.emit((sf << 31) | 0x51000000 | (sh << 22) | (imm12 << 10) | (rn_e << 5) | rd_e)

    def add_reg(self, rd: int, rn: int, rm: int, *, lsl: int = 0, is64: bool = True) -> None:
        rd_e = _chk_gpr(rd, allow_xzr=True)
        rn_e = _chk_gpr(rn, allow_xzr=True)
        rm_e = _chk_gpr(rm, allow_xzr=True)
        assert 0 <= lsl <= 63
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0B000000 | (rm_e << 16) | (lsl << 10) | (rn_e << 5) | rd_e)

    def sub_reg(self, rd: int, rn: int, rm: int, *, lsl: int = 0, is64: bool = True) -> None:
        rd_e = _chk_gpr(rd, allow_xzr=True)
        rn_e = _chk_gpr(rn, allow_xzr=True)
        rm_e = _chk_gpr(rm, allow_xzr=True)
        assert 0 <= lsl <= 63
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x4B000000 | (rm_e << 16) | (lsl << 10) | (rn_e << 5) | rd_e)

    def mul(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        rd_e = _chk_gpr(rd)
        rn_e = _chk_gpr(rn, allow_xzr=True)
        rm_e = _chk_gpr(rm, allow_xzr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x1B007C00 | (rm_e << 16) | (rn_e << 5) | rd_e)

    def cmp_imm(self, rn: int, imm12: int, is64: bool = True) -> None:
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert 0 <= imm12 <= 4095
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x7100001F | (imm12 << 10) | (rn_e << 5))

    def cmp_reg(self, rn: int, rm: int, is64: bool = True) -> None:
        rn_e = _chk_gpr(rn, allow_xzr=True)
        rm_e = _chk_gpr(rm, allow_xzr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x6B00001F | (rm_e << 16) | (rn_e << 5))

    def and_reg(self, rd: int, rn: int, rm: int, is64: bool = True) -> None:
        rd_e = _chk_gpr(rd, allow_xzr=True)
        rn_e = _chk_gpr(rn, allow_xzr=True)
        rm_e = _chk_gpr(rm, allow_xzr=True)
        sf = 1 if is64 else 0
        self.emit((sf << 31) | 0x0A000000 | (rm_e << 16) | (rn_e << 5) | rd_e)

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        # UBFM Xd, Xn, #(-shift mod 64), #(63 - shift)
        rd_e = _chk_gpr(rd)
        rn_e = _chk_gpr(rn, allow_xzr=True)
        assert 1 <= shift <= 63
        immr = (64 - shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (rn_e << 5) | rd_e)

    # ---- Loads & Stores (GPR & FP/SIMD) ----
    def ldr_uoff(self, rt: int, rn: int, off: int, *, size: int = 8) -> None:
        rt_e = _chk_gpr(rt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % size == 0
        imm12 = off // size
        assert imm12 <= 4095
        op = {4: 0xB9400000, 8: 0xF9400000}[size]
        self.emit(op | (imm12 << 10) | (rn_e << 5) | rt_e)

    def str_uoff(self, rt: int, rn: int, off: int, *, size: int = 8) -> None:
        rt_e = _chk_gpr(rt, allow_xzr=True)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % size == 0
        imm12 = off // size
        assert imm12 <= 4095
        op = {4: 0xB9000000, 8: 0xF9000000}[size]
        self.emit(op | (imm12 << 10) | (rn_e << 5) | rt_e)

    def stp_pre(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        r1 = _chk_gpr(rt1, allow_xzr=True)
        r2 = _chk_gpr(rt2, allow_xzr=True)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (r2 << 10) | (rn_e << 5) | r1)

    def ldp_post(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        r1 = _chk_gpr(rt1)
        r2 = _chk_gpr(rt2)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (r2 << 10) | (rn_e << 5) | r1)

    def stp_off(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        r1 = _chk_gpr(rt1, allow_xzr=True)
        r2 = _chk_gpr(rt2, allow_xzr=True)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (r2 << 10) | (rn_e << 5) | r1)

    def ldp_off(self, rt1: int, rt2: int, rn: int, off: int) -> None:
        r1 = _chk_gpr(rt1)
        r2 = _chk_gpr(rt2)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off % 8 == 0 and -512 <= off <= 504
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (r2 << 10) | (rn_e << 5) | r1)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0
        imm12 = off // 8
        assert imm12 <= 4095
        self.emit(0xFD400000 | (imm12 << 10) | (rn_e << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 8 == 0
        imm12 = off // 8
        assert imm12 <= 4095
        self.emit(0xFD000000 | (imm12 << 10) | (rn_e << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 16 == 0
        imm12 = off // 16
        assert imm12 <= 4095
        self.emit(0x3DC00000 | (imm12 << 10) | (rn_e << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        vt = _chk_v(vt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        assert off >= 0 and off % 16 == 0
        imm12 = off // 16
        assert imm12 <= 4095
        self.emit(0x3D800000 | (imm12 << 10) | (rn_e << 5) | vt)

    def ldr_q_reg(self, vt: int, rn: int, rm: int) -> None:
        # LDR Qt, [Xn, Xm] (unscaled register offset)
        vt = _chk_v(vt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        rm_e = _chk_gpr(rm)
        self.emit(0x3CE06800 | (rm_e << 16) | (rn_e << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int) -> None:
        # LDR Dt, [Xn, Xm]
        vt = _chk_v(vt)
        rn_e = _chk_gpr(rn, allow_sp=True)
        rm_e = _chk_gpr(rm)
        self.emit(0xFC606800 | (rm_e << 16) | (rn_e << 5) | vt)

    def ldr_c(self, vt: int, name: str) -> None:
        """Load 128-bit constant from x28 (__const base)."""
        self.ldr_q(vt, 28, self.coff(name))

    def ldr_cd(self, vt: int, name: str) -> None:
        """Load scalar 64-bit constant (lane 0) from x28 (__const base)."""
        self.ldr_d(vt, 28, self.coff(name))

    # ---- Scalar FP64 instructions ----
    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (_chk_v(vm) << 16) | (_chk_v(va) << 10) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        # va - vn*vm
        self.emit(0x1F408000 | (_chk_v(vm) << 16) | (_chk_v(va) << 10) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmov_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmaxnm_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E606800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fminnm_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E607800 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_chk_v(vn) << 5))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_chk_v(vn) << 5) | _chk_gpr(rd))

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_chk_gpr(rn, allow_xzr=True) << 5) | _chk_v(vd))

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_chk_gpr(rn, allow_xzr=True) << 5) | _chk_v(vd))

    # ---- NEON .2d / .16b Vector Instructions (all hardware-verified via clang/otool) ----
    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def ushr_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 128 - shift  # 0x40 + (64 - shift)
        self.emit(0x6F000400 | (immh_immb << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def sshr_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        immh_immb = 128 - shift
        self.emit(0x4F000400 | (immh_immb << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def shl_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 0 <= shift <= 63
        immh_immb = 64 + shift
        self.emit(0x4F005400 | (immh_immb << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmaxnm_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60C400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fminnm_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0C400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        # vd = (vd & vn) | (~vd & vm)
        self.emit(0x6E601C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.orr_16b(vd, vn, vn)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        # vd += vn * vm
        self.emit(0x4E60CC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        # vd -= vn * vm
        self.emit(0x4EE0CC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def faddp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (_chk_v(vn) << 5) | _chk_v(vd))

    def dup_2d_lane0(self, vd: int, vn: int) -> None:
        self.emit(0x4E080400 | (_chk_v(vn) << 5) | _chk_v(vd))

    def ins_d1_d0(self, vd: int, vn: int) -> None:
        # mov vd.d[1], vn.d[0]
        self.emit(0x6E180400 | (_chk_v(vn) << 5) | _chk_v(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_v(vm) << 16) | (_chk_v(vn) << 5) | _chk_v(vd))

    def resolve(self) -> bytes:
        for idx, kind, target in self.fixups:
            if target not in self.labels:
                raise KeyError(f"Unresolved label: {target}")
            src_pc = idx * 4
            dst_pc = self.labels[target]
            diff = dst_pc - src_pc
            if kind in ("b26", "bl26"):
                assert diff % 4 == 0 and -(1 << 27) <= diff < (1 << 27)
                imm26 = (diff >> 2) & 0x3FFFFFF
                self.code[idx] |= imm26
            elif kind == "b19":
                assert diff % 4 == 0 and -(1 << 20) <= diff < (1 << 20)
                imm19 = (diff >> 2) & 0x7FFFF
                self.code[idx] |= (imm19 << 5)
            elif kind == "adr":
                assert -(1 << 20) <= diff < (1 << 20)
                immlo = diff & 0x3
                immhi = (diff >> 2) & 0x7FFFF
                self.code[idx] |= (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(kind)
        return struct.pack(f"<{len(self.code)}I", *self.code)


def build_constants(a: Asm) -> None:
    getcontext().prec = 60
    ln2_hi = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA0000))[0]
    ln2_lo = float(Decimal(2).ln() - Decimal.from_float(ln2_hi))

    a.add_const_f64x2("ZERO", 0.0)
    a.add_const_f64x2("ONE", 1.0)
    a.add_const_f64x2("HALF", 0.5)
    a.add_const_f64x2("LANE_MASK_10", 1.0, 0.0)
    a.add_const_f64x2("EXP_MIN", -708.0)
    a.add_const_f64x2("EXP_MAX", 709.0)
    a.add_const_f64x2("INV_LN2", 1.0 / math.log(2.0))
    a.add_const_f64x2("LN2_HI", ln2_hi)
    a.add_const_f64x2("LN2_LO", ln2_lo)
    for k in range(14):
        a.add_const_f64x2(f"EXP_C{k}", 1.0 / math.factorial(k))
    a.add_const_u64x2("I64_1023", 1023)
    a.add_const_u64x2("MANT_MASK", 0x000FFFFFFFFFFFFF)
    a.add_const_u64x2("ONE_BITS", 0x3FF0000000000000)
    a.add_const_f64x2("SQRT2", math.sqrt(2.0))
    for denom in (3, 5, 7, 9, 11, 13, 15, 17, 19):
        a.add_const_f64x2(f"LN_INV{denom}", 1.0 / denom)

    # Arps Taylor boundary & polynomial coefficients (10 terms for E and dE/db)
    a.add_const_f64x2("Z_THRESH", 0.05)
    a.add_const_f64x2("B_SAFE", 1e-6)
    for k in range(1, 11):
        a.add_const_f64x2(f"E_C{k}", ((-1.0) ** (k - 1)) / k)
    for k in range(10):
        a.add_const_f64x2(f"DE_C{k}", ((-1.0) ** k) / ((k + 1) * (k + 2)))

    # EUR phi(w) = (1 - exp(-w)) / w Taylor coefficients: (-1)^k / (k+1)! for k=0..7
    for k in range(8):
        a.add_const_f64x2(f"PHI_C{k}", ((-1.0) ** k) / math.factorial(k + 1))

    # Solver / physical bounds & tolerances
    a.add_const_f64x2("EPS_1E_12", 1e-12)
    a.add_const_f64x2("EPS_1E_9", 1e-9)
    a.add_const_f64x2("EPS_1E_6", 1e-6)
    a.add_const_f64x2("EPS_1E_5", 1e-5)
    a.add_const_f64x2("EPS_1E_15", 1e-15)
    a.add_const_f64x2("EPS_1E_18", 1e-18)
    a.add_const_f64x2("EPS_1E_30", 1e-30)
    a.add_const_f64x2("EPS_1E_10", 1e-10)
    a.add_const_f64x2("LAM_INIT", 1e-3)
    a.add_const_f64x2("LAM_DEC", 0.3)
    a.add_const_f64x2("LAM_INC", 10.0)
    a.add_const_f64x2("LAM_MAX", 1e12)
    a.add_const_f64x2("D_FIT_MAX", 50.0)
    a.add_const_f64x2("Q_MULT_MAX", 100.0)
    a.add_const_f64x2("D_INIT_MIN", 0.02)
    a.add_const_f64x2("D_INIT_MAX", 5.0)
    a.add_const_f64x2("B_START1", 0.5)
    a.add_const_f64x2("B_START2", 1.2)
    a.add_const_f64x2("B_START3", 0.05)
    a.add_const_f64x2("TWO", 2.0)
    a.add_const_f64x2("FIVE", 5.0)
    a.add_const_f64x2("HUGE_T", 1e30)


def emit_exp_2d(a: Asm) -> None:
    """Branch-free NEON .2d exp(v0) -> v0. Clobbers v1..v6 only."""
    a.label("exp_2d")
    a.ldr_c(1, "EXP_MIN")
    a.fmaxnm_2d(0, 0, 1)
    a.ldr_c(1, "EXP_MAX")
    a.fminnm_2d(0, 0, 1)
    a.ldr_c(1, "INV_LN2")
    a.fmul_2d(1, 0, 1)
    a.frintn_2d(1, 1)       # k (FP64)
    a.fcvtzs_2d(2, 1)       # k (int64)
    a.ldr_c(3, "LN2_HI")
    a.fmls_2d(0, 1, 3)      # x - k*LN2_HI
    a.ldr_c(3, "LN2_LO")
    a.fmls_2d(0, 1, 3)      # r = (x - k*LN2_HI) - k*LN2_LO

    # Horner degree 13 alternating v1 / v3 (13 steps -> result in v3)
    a.ldr_c(1, "EXP_C13")
    cur, nxt = 1, 3
    for k in range(12, -1, -1):
        a.ldr_c(nxt, f"EXP_C{k}")
        a.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur
    assert cur == 3

    # Split 2^k = 2^k1 * 2^k2 so subnormals near -708 stay exact & branch-free
    a.sshr_2d(4, 2, 1)      # k1 = k >> 1
    a.sub_2d(5, 2, 4)       # k2 = k - k1
    a.ldr_c(6, "I64_1023")
    a.add_2d(4, 4, 6)
    a.add_2d(5, 5, 6)
    a.shl_2d(4, 4, 52)
    a.shl_2d(5, 5, 52)
    a.fmul_2d(0, 3, 4)
    a.fmul_2d(0, 0, 5)
    a.ret()


def emit_ln_2d(a: Asm) -> None:
    """Branch-free NEON .2d ln(v0) -> v0 for v0 > 0. Clobbers v1..v6 only."""
    a.label("ln_2d")
    a.ushr_2d(1, 0, 52)
    a.ldr_c(2, "I64_1023")
    a.sub_2d(1, 1, 2)       # e = e_biased - 1023
    a.ldr_c(2, "MANT_MASK")
    a.and_16b(0, 0, 2)
    a.ldr_c(2, "ONE_BITS")
    a.orr_16b(0, 0, 2)      # m in [1, 2)

    a.ldr_c(2, "SQRT2")
    a.fcmgt_2d(3, 0, 2)     # mask = (m > sqrt(2)) ? -1 : 0
    a.sub_2d(1, 1, 3)       # e += (m > sqrt(2))
    a.ldr_c(4, "HALF")
    a.fmul_2d(4, 0, 4)      # m * 0.5
    a.bsl_16b(3, 4, 0)      # v3 = m in [sqrt(2)/2, sqrt(2)]

    a.ldr_c(2, "ONE")
    a.fsub_2d(4, 3, 2)      # m - 1
    a.fadd_2d(5, 3, 2)      # m + 1
    a.fdiv_2d(0, 4, 5)      # s = (m - 1)/(m + 1)
    a.fmul_2d(2, 0, 0)      # w = s^2

    # P(w) = 1/3 + w*(1/5 + ... + w*(1/19)) -> 8 steps, ends in v3
    a.ldr_c(3, "LN_INV19")
    cur, nxt = 3, 4
    for denom in (17, 15, 13, 11, 9, 7, 5, 3):
        a.ldr_c(nxt, f"LN_INV{denom}")
        a.fmla_2d(nxt, cur, 2)
        cur, nxt = nxt, cur
    assert cur == 3

    a.fadd_2d(0, 0, 0)      # 2*s
    a.fmul_2d(4, 0, 2)      # 2*s*w
    a.fmla_2d(0, 4, 3)      # lnm = 2*s + 2*s*w*P(w)

    a.scvtf_2d(1, 1)        # e (FP64)
    a.ldr_c(5, "LN2_LO")
    a.fmla_2d(0, 1, 5)      # e*LN2_LO + lnm
    a.ldr_c(6, "LN2_HI")
    a.fmla_2d(0, 1, 6)      # e*LN2_HI + (e*LN2_LO + lnm)
    a.ret()


def emit_eval_arps_vec2(a: Asm) -> None:
    """Branch-free NEON .2d Arps rate & analytical Jacobian evaluator.
    Inputs:
      v27 = t.2d
      v16 = q_i.2d, v17 = D_i.2d, v18 = b.2d
    Outputs:
      v20 = q_hat.2d, v21 = J_qi.2d (=g), v22 = J_Di.2d, v23 = J_b.2d
    Clobbers: v0..v7, v19, v29, v30, v31. Preserves v8..v18, v24..v28.
    """
    a.label("eval_arps_vec2")
    a.stp_pre(29, 30, SP, -16)

    # v19 = u = D_i * t; v20 = z = b * u; v21 = 1 + z
    a.fmul_2d(19, 17, 27)       # u
    a.fmul_2d(20, 18, 19)       # z
    a.ldr_c(1, "ONE")
    a.fadd_2d(21, 1, 20)        # 1 + z

    # Taylor branch for E = -u * P_E(z) -> store in v29
    a.ldr_c(2, "E_C10")
    cur, nxt = 2, 3
    for k in range(9, 0, -1):
        a.ldr_c(nxt, f"E_C{k}")
        a.fmla_2d(nxt, cur, 20)
        cur, nxt = nxt, cur
    # 9 steps: starts cur=2 -> ends cur=3
    assert cur == 3
    a.fmul_2d(29, 19, 3)
    a.fneg_2d(29, 29)           # v29 = E_tay

    # Taylor branch for dE/db = (u^2 / (1+z)) * P_dE(z) -> store in v30
    a.ldr_c(2, "DE_C9")
    cur, nxt = 2, 3
    for k in range(8, -1, -1):
        a.ldr_c(nxt, f"DE_C{k}")
        a.fmla_2d(nxt, cur, 20)
        cur, nxt = nxt, cur
    assert cur == 3
    a.fmul_2d(4, 19, 19)        # u^2
    a.fdiv_2d(4, 4, 21)         # u^2 / (1+z)
    a.fmul_2d(30, 4, 3)         # v30 = dE_tay

    # Log branch: ln1z = ln_2d(1 + z)
    a.mov_16b(0, 21)
    a.bl("ln_2d")               # v0 = ln(1+z)

    # b_safe = max(b, 1e-6) so zero 0/0 or NaN in masked-out lanes
    a.ldr_c(1, "B_SAFE")
    a.fmaxnm_2d(1, 18, 1)       # v1 = b_safe
    a.fdiv_2d(2, 0, 1)
    a.fneg_2d(2, 2)             # v2 = E_log = -ln(1+z)/b_safe

    # dE_log = ((1+z)*ln(1+z) - z) / (b_safe^2 * (1+z))
    a.fmul_2d(3, 21, 0)         # (1+z)*ln(1+z)
    a.fsub_2d(3, 3, 20)         # - z
    a.fmul_2d(4, 1, 1)          # b_safe^2
    a.fmul_2d(4, 4, 21)         # b_safe^2 * (1+z)
    a.fdiv_2d(3, 3, 4)          # v3 = dE_log

    # Branch-free select on z > 0.05
    a.ldr_c(4, "Z_THRESH")
    a.fcmgt_2d(31, 20, 4)       # v31 = mask (z > 0.05)
    a.mov_16b(0, 31)
    a.bsl_16b(0, 2, 29)         # v0 = E = mask ? E_log : E_tay
    a.mov_16b(23, 31)
    a.bsl_16b(23, 3, 30)        # v23 = dE/db = mask ? dE_log : dE_tay

    # Save 1+z in v29 (v21 will become J_qi = g)
    a.mov_16b(29, 21)

    # g = exp_2d(E)
    a.bl("exp_2d")              # v0 = g = J_qi
    a.mov_16b(21, 0)            # v21 = J_qi
    a.fmul_2d(20, 16, 21)       # v20 = q_hat = q_i * g

    # J_Di = -(q_hat * t) / (1 + z)
    a.fmul_2d(22, 20, 27)
    a.fdiv_2d(22, 22, 29)
    a.fneg_2d(22, 22)

    # J_b = q_hat * dE/db
    a.fmul_2d(23, 20, 23)

    a.ldp_post(29, 30, SP, 16)
    a.ret()


def emit_eval_normals(a: Asm) -> None:
    """Evaluate SSE, gradient g[3], and symmetric normal matrix H[6] for 1 well.
    Args:
      x0 = t_ptr (double*), x1 = q_ptr (double*), x2 = n_obs (uint64), x3 = out_buf (double[10])
      d0 = q_i, d1 = D_i, d2 = b
    Output in out_buf[0..9]: sse, g0, g1, g2, h00, h01, h02, h11, h12, h22.
    Preserves callee-saved regs x19..x27, d8..d15.
    """
    a.label("eval_normals")
    a.stp_pre(29, 30, SP, -16)
    a.sub_imm(SP, SP, 144)      # save d8..d15 (8*16=128B) + x19, x20 (16B)
    for idx, vr in enumerate(range(8, 16)):
        a.str_q(vr, SP, idx * 16)
    a.stp_off(19, 20, SP, 128)

    # Broadcast parameters to v16, v17, v18
    a.dup_2d_lane0(16, 0)       # v_qi
    a.dup_2d_lane0(17, 1)       # v_Di
    a.dup_2d_lane0(18, 2)       # v_b

    # Zero all 10 .2d accumulators: v8..v15, v24, v25
    for vr in (8, 9, 10, 11, 12, 13, 14, 15, 24, 25):
        a.eor_16b(vr, vr, vr)

    # x19 = k = 0, x20 = n_obs - 1 (last index if odd)
    a.mov_imm64(19, 0)
    a.ldr_c(28, "ONE")          # full mask [1.0, 1.0]

    a.label("en_loop")
    a.add_imm(4, 19, 1)         # k + 1
    a.cmp_reg(4, 2)             # compare (k+1) vs n_obs
    a.b_cond("gt", "en_done")   # k >= n_obs -> done
    a.b_cond("eq", "en_odd")    # k + 1 == n_obs -> final single obs

    # Load 2 observations: byte offset = k << 3
    a.lsl_imm(5, 19, 3)
    a.ldr_q_reg(27, 0, 5)       # v27 = [t[k], t[k+1]]
    a.ldr_q_reg(26, 1, 5)       # v26 = [q[k], q[k+1]]
    a.b("en_eval")

    a.label("en_odd")
    a.lsl_imm(5, 19, 3)
    a.ldr_d_reg(27, 0, 5)
    a.dup_2d_lane0(27, 27)
    a.ldr_d_reg(26, 1, 5)
    a.dup_2d_lane0(26, 26)
    a.ldr_c(28, "LANE_MASK_10") # mask [1.0, 0.0]

    a.label("en_eval")
    a.bl("eval_arps_vec2")      # v20=q_hat, v21=J0, v22=J1, v23=J2
    a.fsub_2d(20, 20, 26)       # r = q_hat - q_obs
    # Apply lane mask (1.0, 1.0) or (1.0, 0.0)
    a.fmul_2d(20, 20, 28)       # r
    a.fmul_2d(21, 21, 28)       # J0
    a.fmul_2d(22, 22, 28)       # J1
    a.fmul_2d(23, 23, 28)       # J2

    # Accumulate all 10 quantities with NEON .2d FMLA
    a.fmla_2d(8, 20, 20)        # sse += r*r
    a.fmla_2d(9, 21, 20)        # g0  += J0*r
    a.fmla_2d(10, 22, 20)       # g1  += J1*r
    a.fmla_2d(11, 23, 20)       # g2  += J2*r
    a.fmla_2d(12, 21, 21)       # h00 += J0*J0
    a.fmla_2d(13, 21, 22)       # h01 += J0*J1
    a.fmla_2d(14, 21, 23)       # h02 += J0*J2
    a.fmla_2d(15, 22, 22)       # h11 += J1*J1
    a.fmla_2d(24, 22, 23)       # h12 += J1*J2
    a.fmla_2d(25, 23, 23)       # h22 += J2*J2

    a.add_imm(19, 19, 2)
    a.b("en_loop")

    a.label("en_done")
    # Horizontal pairwise reduction & store to [x3 + 0..72]
    for out_i, vr in enumerate((8, 9, 10, 11, 12, 13, 14, 15, 24, 25)):
        a.faddp_d(0, vr)
        a.str_d(0, 3, out_i * 8)

    a.ldp_off(19, 20, SP, 128)
    for idx, vr in enumerate(range(8, 16)):
        a.ldr_q(vr, SP, idx * 16)
    a.add_imm(SP, SP, 144)
    a.ldp_post(29, 30, SP, 16)
    a.ret()


def emit_eval_sse_only(a: Asm) -> None:
    """Fast NEON .2d SSE-only evaluator for LM trial step acceptance.
    Args: x0=t_ptr, x1=q_ptr, x2=n_obs, d0=q_i, d1=D_i, d2=b.
    Returns: d0 = sse.
    """
    a.label("eval_sse_only")
    a.stp_pre(29, 30, SP, -16)
    a.sub_imm(SP, SP, 32)
    a.str_q(8, SP, 0)
    a.stp_off(19, 20, SP, 16)

    a.dup_2d_lane0(16, 0)       # v_qi
    a.dup_2d_lane0(17, 1)       # v_Di
    a.dup_2d_lane0(18, 2)       # v_b
    a.eor_16b(8, 8, 8)          # sse accum
    a.mov_imm64(19, 0)
    a.ldr_c(28, "ONE")

    a.label("es_loop")
    a.add_imm(4, 19, 1)
    a.cmp_reg(4, 2)
    a.b_cond("gt", "es_done")
    a.b_cond("eq", "es_odd")

    a.lsl_imm(5, 19, 3)
    a.ldr_q_reg(27, 0, 5)
    a.ldr_q_reg(26, 1, 5)
    a.b("es_eval")

    a.label("es_odd")
    a.lsl_imm(5, 19, 3)
    a.ldr_d_reg(27, 0, 5)
    a.dup_2d_lane0(27, 27)
    a.ldr_d_reg(26, 1, 5)
    a.dup_2d_lane0(26, 26)
    a.ldr_c(28, "LANE_MASK_10")

    a.label("es_eval")
    # Compute only E -> exp_2d -> q_hat -> r^2
    a.fmul_2d(19, 17, 27)       # u = D_i * t
    a.fmul_2d(20, 18, 19)       # z = b * u
    a.ldr_c(1, "ONE")
    a.fadd_2d(21, 1, 20)        # 1 + z

    # Taylor E -> v29
    a.ldr_c(2, "E_C10")
    cur, nxt = 2, 3
    for k in range(9, 0, -1):
        a.ldr_c(nxt, f"E_C{k}")
        a.fmla_2d(nxt, cur, 20)
        cur, nxt = nxt, cur
    a.fmul_2d(29, 19, 3)
    a.fneg_2d(29, 29)

    # Log E -> v2
    a.mov_16b(0, 21)
    a.bl("ln_2d")
    a.ldr_c(1, "B_SAFE")
    a.fmaxnm_2d(1, 18, 1)
    a.fdiv_2d(2, 0, 1)
    a.fneg_2d(2, 2)

    a.ldr_c(4, "Z_THRESH")
    a.fcmgt_2d(0, 20, 4)
    a.bsl_16b(0, 2, 29)         # E
    a.bl("exp_2d")              # g
    a.fmul_2d(0, 16, 0)         # q_hat
    a.fsub_2d(0, 0, 26)         # r
    a.fmul_2d(0, 0, 28)         # mask
    a.fmla_2d(8, 0, 0)          # sse += r^2

    a.add_imm(19, 19, 2)
    a.b("es_loop")

    a.label("es_done")
    a.faddp_d(0, 8)
    a.ldp_off(19, 20, SP, 16)
    a.ldr_q(8, SP, 0)
    a.add_imm(SP, SP, 32)
    a.ldp_post(29, 30, SP, 16)
    a.ret()


def emit_chol_solve(a: Asm) -> None:
    """Solve damped (H + lam*diag(max(H_ii, 1e-12))) * delta = -g via Cholesky.
    Args:
      x0 = buf_ptr ([sse, g0, g1, g2, h00, h01, h02, h11, h12, h22])
      x1 = fix_b (0 => 3x3 solve; 1 => 2x2 solve with delta2=0)
      d0 = lambda
    Returns:
      x0 = 0 (ok) or 1 (singular)
      d0 = delta0, d1 = delta1, d2 = delta2
    """
    a.label("chol_solve")
    # Load H and g
    a.ldr_d(16, 0, 8)           # g0
    a.ldr_d(17, 0, 16)          # g1
    a.ldr_d(18, 0, 24)          # g2
    a.ldr_d(19, 0, 32)          # h00
    a.ldr_d(20, 0, 40)          # h01
    a.ldr_d(21, 0, 48)          # h02
    a.ldr_d(22, 0, 56)          # h11
    a.ldr_d(23, 0, 64)          # h12
    a.ldr_d(24, 0, 72)          # h22

    a.ldr_cd(25, "EPS_1E_12")
    a.ldr_cd(26, "EPS_1E_30")

    # Damp diagonals: aii = hii + lam * max(hii, 1e-12)
    a.fmaxnm_d(1, 19, 25)
    a.fmadd_d(19, 0, 1, 19)     # a00
    a.fmaxnm_d(1, 22, 25)
    a.fmadd_d(22, 0, 1, 22)     # a11
    a.fmaxnm_d(1, 24, 25)
    a.fmadd_d(24, 0, 1, 24)     # a22

    # L00 = sqrt(a00)
    a.fcmp_d(19, 26)
    a.b_cond("le", "cs_sing")
    a.fsqrt_d(3, 19)            # d3 = L00

    # L10 = a01 / L00
    a.fdiv_d(4, 20, 3)          # d4 = L10
    # pivot1 = a11 - L10^2
    a.fmsub_d(5, 4, 4, 22)
    a.fcmp_d(5, 26)
    a.b_cond("le", "cs_sing")
    a.fsqrt_d(5, 5)             # d5 = L11

    a.cbnz(1, "cs_2x2")

    # 3x3 Cholesky continuation
    a.fdiv_d(6, 21, 3)          # d6 = L20 = a02 / L00
    # L21 = (a12 - L20*L10) / L11
    a.fmsub_d(7, 6, 4, 23)
    a.fdiv_d(7, 7, 5)           # d7 = L21
    # pivot2 = a22 - L20^2 - L21^2
    a.fmsub_d(27, 6, 6, 24)
    a.fmsub_d(27, 7, 7, 27)
    a.fcmp_d(27, 26)
    a.b_cond("le", "cs_sing")
    a.fsqrt_d(27, 27)           # d27 = L22

    # Forward solve L y = -g
    a.fneg_d(16, 16)
    a.fdiv_d(16, 16, 3)         # y0 = -g0 / L00
    a.fneg_d(17, 17)
    a.fmsub_d(17, 4, 16, 17)
    a.fdiv_d(17, 17, 5)         # y1 = (-g1 - L10*y0) / L11
    a.fneg_d(18, 18)
    a.fmsub_d(18, 6, 16, 18)
    a.fmsub_d(18, 7, 17, 18)
    a.fdiv_d(18, 18, 27)        # y2 = (-g2 - L20*y0 - L21*y1) / L22

    # Back solve L^T delta = y
    a.fdiv_d(2, 18, 27)         # d2 = delta2 = y2 / L22
    a.fmsub_d(1, 7, 2, 17)
    a.fdiv_d(1, 1, 5)           # d1 = delta1 = (y1 - L21*delta2) / L11
    a.fmsub_d(0, 4, 1, 16)
    a.fmsub_d(0, 6, 2, 0)
    a.fdiv_d(0, 0, 3)           # d0 = delta0 = (y0 - L10*delta1 - L20*delta2) / L00
    a.mov_imm64(0, 0)
    a.ret()

    a.label("cs_2x2")
    a.fneg_d(16, 16)
    a.fdiv_d(16, 16, 3)         # y0
    a.fneg_d(17, 17)
    a.fmsub_d(17, 4, 16, 17)
    a.fdiv_d(17, 17, 5)         # y1
    a.fdiv_d(1, 17, 5)          # d1 = delta1 = y1 / L11
    a.fmsub_d(0, 4, 1, 16)
    a.fdiv_d(0, 0, 3)           # d0 = delta0 = (y0 - L10*delta1) / L00
    a.ldr_cd(2, "ZERO")         # d2 = 0.0
    a.mov_imm64(0, 0)
    a.ret()

    a.label("cs_sing")
    a.mov_imm64(0, 1)
    a.ret()


def emit_lm_solve(a: Asm) -> None:
    """Levenberg-Marquardt NLLS solver for 1 well (3-param or fixed-b 2-param).
    Args:
      x0 = t_ptr, x1 = q_ptr, x2 = n_obs, x3 = fix_b (0 or 1), x4 = max_iter
      d0 = init_qi, d1 = init_Di, d2 = init_b, d3 = q0 (for bounds), d4 = b_max, d5 = tol
    Returns:
      d0 = best_qi, d1 = best_Di, d2 = best_b, d3 = best_sse
      x0 = iters_used, x1 = converged (0 or 1)
    """
    a.label("lm_solve")
    a.stp_pre(29, 30, SP, -16)
    # Stack frame: 256 bytes
    # [0..79]   eval_normals buffer (10 doubles)
    # [80..159] saved x19..x27 (9*8=72, padded to 80)
    # [160..223] saved d8..d15 (8*8=64)
    # [224..255] locals: [224]=q_min, [232]=q_max, [240]=b_max, [248]=tol
    a.sub_imm(SP, SP, 256)
    a.stp_off(19, 20, SP, 80)
    a.stp_off(21, 22, SP, 96)
    a.stp_off(23, 24, SP, 112)
    a.stp_off(25, 26, SP, 128)
    a.str_uoff(27, SP, 144)
    for i, dr in enumerate(range(8, 16)):
        a.str_d(dr, SP, 160 + i * 8)

    # Save args
    a.mov(19, 0)                # t_ptr
    a.mov(20, 1)                # q_ptr
    a.mov(21, 2)                # n_obs
    a.mov(22, 3)                # fix_b
    a.mov(23, 4)                # max_iter
    a.mov_imm64(24, 0)          # iters = 0
    a.mov_imm64(25, 0)          # converged = 0

    # Bounds: q_min = max(1e-9, q0 * 1e-6), q_max = q0 * 100.0
    a.ldr_cd(6, "EPS_1E_6")
    a.fmul_d(6, 3, 6)
    a.ldr_cd(7, "EPS_1E_9")
    a.fmaxnm_d(6, 6, 7)
    a.str_d(6, SP, 224)         # q_min
    a.ldr_cd(6, "Q_MULT_MAX")
    a.fmul_d(6, 3, 6)
    a.str_d(6, SP, 232)         # q_max
    a.str_d(4, SP, 240)         # b_max
    a.str_d(5, SP, 248)         # tol

    # Current params in callee-saved d8=qi, d9=Di, d10=b, d11=sse, d12=lam, d13=sqrt_tol
    a.fmov_d(8, 0)
    a.fmov_d(9, 1)
    a.fmov_d(10, 2)
    a.ldr_cd(12, "LAM_INIT")
    a.fsqrt_d(13, 5)            # sqrt(tol)

    # Clamp initial params
    a.ldr_d(6, SP, 224)
    a.fmaxnm_d(8, 8, 6)
    a.ldr_d(6, SP, 232)
    a.fminnm_d(8, 8, 6)
    a.ldr_cd(6, "EPS_1E_5")
    a.fmaxnm_d(9, 9, 6)
    a.ldr_cd(6, "D_FIT_MAX")
    a.fminnm_d(9, 9, 6)
    a.cbnz(22, "lm_init_eval")
    a.ldr_cd(6, "ZERO")
    a.fmaxnm_d(10, 10, 6)
    a.ldr_d(6, SP, 240)
    a.fminnm_d(10, 10, 6)

    a.label("lm_init_eval")
    # Initial eval_normals -> [SP + 0..79]
    a.mov(0, 19); a.mov(1, 20); a.mov(2, 21); a.mov(3, SP)
    a.fmov_d(0, 8); a.fmov_d(1, 9); a.fmov_d(2, 10)
    a.bl("eval_normals")
    a.ldr_d(11, SP, 0)          # d11 = current sse

    # Main LM loop
    a.label("lm_loop")
    a.cmp_reg(24, 23)
    a.b_cond("ge", "lm_done")
    a.add_imm(24, 24, 1)        # iters++

    # Solve damped normal equations with exact KKT active-set projection on b-bounds:
    # If fix_b == 0 and ((b <= 0 and g2 > 0) or (b >= b_max and g2 < 0)), fix b for this step!
    a.mov(1, 22)                # fix_b_eff = fix_b
    a.cbnz(1, "lm_do_chol")
    a.ldr_d(2, SP, 24)          # d2 = g2
    a.fcmp_d_zero(10)           # b == 0?
    a.b_cond("gt", "lm_chk_bmax")
    a.fcmp_d_zero(2)            # g2 > 0 -> descent wants b < 0
    a.b_cond("le", "lm_do_chol")
    a.mov_imm64(1, 1)
    a.b("lm_do_chol")
    a.label("lm_chk_bmax")
    a.ldr_d(3, SP, 240)         # b_max
    a.fcmp_d(10, 3)             # b >= b_max?
    a.b_cond("lt", "lm_do_chol")
    a.fcmp_d_zero(2)            # g2 < 0 -> descent wants b > b_max
    a.b_cond("ge", "lm_do_chol")
    a.mov_imm64(1, 1)

    a.label("lm_do_chol")
    a.mov(0, SP)
    a.fmov_d(0, 12)             # lambda
    a.bl("chol_solve")
    a.cbnz(0, "lm_reject")

    # Candidate theta_new = clamp(theta + delta) in d14=qi_new, d15=Di_new, d26=b_new
    a.fadd_d(14, 8, 0)
    a.ldr_d(6, SP, 224)
    a.fmaxnm_d(14, 14, 6)
    a.ldr_d(6, SP, 232)
    a.fminnm_d(14, 14, 6)

    a.fadd_d(15, 9, 1)
    a.ldr_cd(6, "EPS_1E_5")
    a.fmaxnm_d(15, 15, 6)
    a.ldr_cd(6, "D_FIT_MAX")
    a.fminnm_d(15, 15, 6)

    a.fmov_d(26, 10)
    a.cbnz(22, "lm_eval_trial")
    a.fadd_d(26, 10, 2)
    a.ldr_cd(6, "ZERO")
    a.fmaxnm_d(26, 26, 6)
    a.ldr_d(6, SP, 240)
    a.fminnm_d(26, 26, 6)

    a.label("lm_eval_trial")
    # Save d26 across call? eval_sse_only clobbers v26! Store b_new at [SP + 216]? No, 160+64=224.
    # Let's use a scratch slot? Wait: we only need 8 bytes; let's check stack or stash in x26 via fmov_x_d!
    a.fmov_x_d(26, 26)          # x26 = bit-exact b_new (preserved across calls!)
    a.mov(0, 19); a.mov(1, 20); a.mov(2, 21)
    a.fmov_d(0, 14); a.fmov_d(1, 15); a.fmov_d_x(2, 26)
    a.bl("eval_sse_only")       # d0 = sse_new

    # Check if sse_new < sse
    a.fcmp_d(0, 11)
    a.b_cond("ge", "lm_reject")

    # Accepted! Compute rel_imp = (sse - sse_new) / max(sse, 1e-30)
    a.fsub_d(1, 11, 0)
    a.ldr_cd(2, "EPS_1E_30")
    a.fmaxnm_d(2, 11, 2)
    a.fdiv_d(1, 1, 2)           # d1 = rel_imp

    # Compute max relative param change
    a.fsub_d(2, 14, 8); a.fabs_d(2, 2)
    a.ldr_cd(6, "EPS_1E_12")
    a.fmaxnm_d(3, 8, 6); a.fdiv_d(2, 2, 3)      # |dq|/q
    a.fsub_d(3, 15, 9); a.fabs_d(3, 3)
    a.fmaxnm_d(4, 9, 6); a.fdiv_d(3, 3, 4)      # |dD|/D
    a.fmaxnm_d(2, 2, 3)
    a.fmov_d_x(4, 26)                           # b_new
    a.fsub_d(3, 4, 10); a.fabs_d(3, 3)          # |db|
    a.fmaxnm_d(2, 2, 3)                         # d2 = max_step

    # Commit theta <- theta_new, sse <- sse_new, lam = max(lam*0.3, 1e-12)
    a.fmov_d(8, 14)
    a.fmov_d(9, 15)
    a.fmov_d(10, 4)
    a.fmov_d(11, 0)
    a.ldr_cd(5, "LAM_DEC")
    a.fmul_d(12, 12, 5)
    a.ldr_cd(5, "EPS_1E_12")
    a.fmaxnm_d(12, 12, 5)

    # Check convergence: rel_imp < 1e-15 OR (rel_imp < tol AND max_step < 1e-9)
    a.ldr_cd(5, "EPS_1E_15")
    a.fcmp_d(1, 5)
    a.b_cond("lt", "lm_conv")
    a.ldr_d(5, SP, 248)         # tol
    a.fcmp_d(1, 5)
    a.b_cond("ge", "lm_recompute_J")
    a.ldr_cd(5, "EPS_1E_9")
    a.fcmp_d(2, 5)              # max_step < 1e-9
    a.b_cond("lt", "lm_conv")

    a.label("lm_recompute_J")
    a.mov(0, 19); a.mov(1, 20); a.mov(2, 21); a.mov(3, SP)
    a.fmov_d(0, 8); a.fmov_d(1, 9); a.fmov_d(2, 10)
    a.bl("eval_normals")
    a.ldr_d(11, SP, 0)
    a.b("lm_loop")

    a.label("lm_reject")
    a.ldr_cd(5, "LAM_INC")
    a.fmul_d(12, 12, 5)
    a.ldr_cd(5, "LAM_MAX")
    a.fcmp_d(12, 5)
    a.b_cond("le", "lm_loop")
    # Hit lam > 1e12 => stationary point / boundary
    a.label("lm_conv")
    a.mov_imm64(25, 1)

    a.label("lm_done")
    a.fmov_d(0, 8)
    a.fmov_d(1, 9)
    a.fmov_d(2, 10)
    a.fmov_d(3, 11)
    a.mov(0, 24)
    a.mov(1, 25)

    for i, dr in enumerate(range(8, 16)):
        a.ldr_d(dr, SP, 160 + i * 8)
    a.ldp_off(19, 20, SP, 80)
    a.ldp_off(21, 22, SP, 96)
    a.ldp_off(23, 24, SP, 112)
    a.ldp_off(25, 26, SP, 128)
    a.ldr_uoff(27, SP, 144)
    a.add_imm(SP, SP, 256)
    a.ldp_post(29, 30, SP, 16)
    a.ret()


def emit_compute_eur(a: Asm) -> None:
    """Modified-Hyperbolic EUR (30-yr & infinite-horizon) with D_min terminal guard.
    Args:
      d0 = q_i, d1 = D_i, d2 = b, d3 = d_min, d4 = horizon_yr, d5 = scale_days
    Returns:
      d0 = eur_horizon, d1 = eur_inf, d2 = t_switch_yr
    """
    a.label("compute_eur")
    a.stp_pre(29, 30, SP, -16)
    a.sub_imm(SP, SP, 96)
    for i, dr in enumerate(range(8, 16)):
        a.str_d(dr, SP, i * 8)
    # Save inputs: d8=q_i, d9=D_i, d10=b, d11=d_min, d12=horizon, d13=scale_days
    a.fmov_d(8, 0); a.fmov_d(9, 1); a.fmov_d(10, 2)
    a.fmov_d(11, 3); a.fmov_d(12, 4); a.fmov_d(13, 5)

    # Determine switch time t_s (d14), q_s (d15), D_term (saved at [SP+64])
    # Case A: b <= 1e-9 -> exponential all the way: t_s = 0, q_s = q_i, D_term = D_i
    a.ldr_cd(0, "EPS_1E_9")
    a.fcmp_d(10, 0)
    a.b_cond("le", "eur_exp_only")

    # Case B: d_min <= 0.0 -> pure hyperbolic (no switch): t_s = 1e30, q_s = 0, D_term = D_i
    a.fcmp_d_zero(11)
    a.b_cond("le", "eur_no_switch")

    # Case C: d_min > 0 and D_i <= d_min -> t_s = 0, q_s = q_i, D_term = D_i
    a.fcmp_d(9, 11)
    a.b_cond("le", "eur_exp_only")

    # Case D (standard Modified-Hyperbolic): D_i > d_min > 0, b > 1e-9
    # t_s = (D_i - d_min) / (b * D_i * d_min)
    a.fsub_d(0, 9, 11)
    a.fmul_d(1, 10, 9)
    a.fmul_d(1, 1, 11)
    a.fdiv_d(14, 0, 1)          # d14 = t_s
    # q_s = q_i * exp(-ln(D_i / d_min) / b)
    a.fdiv_d(0, 9, 11)
    a.dup_2d_lane0(0, 0)
    a.bl("ln_2d")
    a.fdiv_d(0, 0, 10)
    a.fneg_d(0, 0)
    a.dup_2d_lane0(0, 0)
    a.bl("exp_2d")
    a.fmul_d(15, 8, 0)          # d15 = q_s
    a.str_d(11, SP, 64)         # D_term = d_min
    a.b("eur_integrate")

    a.label("eur_exp_only")
    a.ldr_cd(14, "ZERO")        # t_s = 0
    a.fmov_d(15, 8)             # q_s = q_i
    a.fmaxnm_d(0, 9, 11)        # D_term = max(D_i, d_min) -> enforces terminal floor!
    a.str_d(0, SP, 64)
    a.b("eur_integrate")

    a.label("eur_no_switch")
    a.ldr_cd(14, "HUGE_T")      # t_s = 1e30
    a.ldr_cd(15, "ZERO")        # q_s = 0
    a.str_d(9, SP, 64)          # D_term = D_i

    a.label("eur_integrate")
    # Helper inline block: compute hyperbolic integral I_h(t_lim) using unified phi(w)
    # First for t_h = min(horizon, t_s), store I_h(t_h) at [SP+72]
    a.fminnm_d(0, 12, 14)       # t_h
    a.bl("eur_hyp_integral")    # uses d8=q_i, d9=D_i, d10=b, input d0=t_h -> output d0=I_h
    a.str_d(0, SP, 72)

    # Exponential tail for t_e = max(0, horizon - t_s)
    a.fsub_d(0, 12, 14)
    a.fcmp_d_zero(0)
    a.b_cond("le", "eur_tail_zero")
    a.ldr_d(1, SP, 64)          # D_term
    a.fmul_d(0, 0, 1)
    a.fneg_d(0, 0)
    a.dup_2d_lane0(0, 0)
    a.bl("exp_2d")
    a.ldr_cd(2, "ONE")
    a.fsub_d(0, 2, 0)
    a.fmul_d(0, 0, 15)
    a.ldr_d(1, SP, 64)
    a.fdiv_d(0, 0, 1)           # I_e
    a.b("eur_sum_h")

    a.label("eur_tail_zero")
    a.ldr_cd(0, "ZERO")

    a.label("eur_sum_h")
    a.ldr_d(1, SP, 72)
    a.fadd_d(0, 0, 1)
    a.fmul_d(0, 0, 13)          # eur_horizon = scale_days * (I_h + I_e)
    a.str_d(0, SP, 80)

    # Infinite-horizon EUR with D_min guard
    # If d_min > 0 OR b <= 1e-9: I_h(t_s) + q_s / D_term
    a.fcmp_d_zero(11)
    a.b_cond("gt", "eur_inf_guarded")
    a.ldr_cd(0, "EPS_1E_9")
    a.fcmp_d(10, 0)
    a.b_cond("le", "eur_inf_guarded")
    # Unbounded guard disabled (d_min == 0): if b < 1 -> q_i/(D_i*(1-b)), else 0/huge
    a.ldr_cd(0, "ONE")
    a.fcmp_d(10, 0)
    a.b_cond("ge", "eur_inf_diverge")
    a.fsub_d(0, 0, 10)
    a.fmul_d(0, 0, 9)
    a.fdiv_d(1, 8, 0)
    a.fmul_d(1, 1, 13)
    a.b("eur_ret")

    a.label("eur_inf_diverge")
    a.ldr_cd(1, "HUGE_T")
    a.b("eur_ret")

    a.label("eur_inf_guarded")
    a.fmov_d(0, 14)             # t_s
    a.bl("eur_hyp_integral")    # I_h(t_s)
    a.ldr_d(2, SP, 64)          # D_term
    a.fdiv_d(1, 15, 2)          # q_s / D_term
    a.fadd_d(1, 0, 1)
    a.fmul_d(1, 1, 13)          # eur_inf

    a.label("eur_ret")
    a.ldr_d(0, SP, 80)          # eur_horizon
    a.fmov_d(2, 14)             # t_switch_yr
    # If t_s >= 1e29 (no switch), report 0.0? Keep exact t_s (for d_min>0 it is finite)
    for i, dr in enumerate(range(8, 16)):
        a.ldr_d(dr, SP, i * 8)
    a.add_imm(SP, SP, 96)
    a.ldp_post(29, 30, SP, 16)
    a.ret()

    # Sub-helper: eur_hyp_integral(d0=t_h; reads d8=q_i, d9=D_i, d10=b) -> d0=I_h
    a.label("eur_hyp_integral")
    a.stp_pre(29, 30, SP, -16)
    a.fcmp_d_zero(0)
    a.b_cond("gt", "ehi_pos")
    a.ldr_cd(0, "ZERO")
    a.ldp_post(29, 30, SP, 16)
    a.ret()

    a.label("ehi_pos")
    # u = D_i * t_h -> d16; z = b * u -> d17
    a.fmul_d(16, 9, 0)
    a.fmul_d(17, 10, 16)
    a.ldr_cd(1, "Z_THRESH")
    a.fcmp_d(17, 1)
    a.b_cond("ge", "ehi_log")

    # Taylor L_b = u * (1 - z/2 + ... - z^9/10)
    a.ldr_cd(2, "E_C10")
    for k in range(9, 0, -1):
        a.ldr_cd(3, f"E_C{k}")
        a.fmadd_d(2, 2, 17, 3)
    a.fmul_d(18, 16, 2)         # d18 = L_b
    a.b("ehi_phi")

    a.label("ehi_log")
    a.ldr_cd(1, "ONE")
    a.fadd_d(0, 1, 17)
    a.dup_2d_lane0(0, 0)
    a.bl("ln_2d")
    a.fdiv_d(18, 0, 10)         # d18 = L_b = ln(1+z)/b

    a.label("ehi_phi")
    # w = (1 - b) * L_b -> d19
    a.ldr_cd(1, "ONE")
    a.fsub_d(1, 1, 10)
    a.fmul_d(19, 1, 18)         # d19 = w
    a.fabs_d(2, 19)
    a.ldr_cd(3, "Z_THRESH")
    a.fcmp_d(2, 3)
    a.b_cond("ge", "ehi_phi_exp")

    # Taylor phi(w) = 1 - w/2 + w^2/6 - ... - w^7/40320
    a.ldr_cd(2, "PHI_C7")
    for k in range(6, -1, -1):
        a.ldr_cd(3, f"PHI_C{k}")
        a.fmadd_d(2, 2, 19, 3)  # d2 = phi(w)
    a.b("ehi_fin")

    a.label("ehi_phi_exp")
    a.fneg_d(0, 19)
    a.dup_2d_lane0(0, 0)
    a.bl("exp_2d")
    a.ldr_cd(1, "ONE")
    a.fsub_d(0, 1, 0)
    a.fdiv_d(2, 0, 19)          # d2 = (1 - exp(-w)) / w

    a.label("ehi_fin")
    # I_h = (q_i * L_b / D_i) * phi(w)
    a.fmul_d(0, 8, 18)
    a.fdiv_d(0, 0, 9)
    a.fmul_d(0, 0, 2)
    a.ldp_post(29, 30, SP, 16)
    a.ret()


def emit_compute_se(a: Asm) -> None:
    """Analytical 3x3 Gauss-Newton covariance SEs from undamped H = J^T J.
    Args: x0 = buf_ptr (eval_normals output [sse, g0..g2, h00..h22]), x1 = n_obs
    Returns: d0 = se_qi, d1 = se_Di, d2 = se_b (0.0 if singular).
    """
    a.label("compute_se")
    # s2 = sse / max(n_obs - 3, 1)
    a.ldr_d(16, 0, 0)           # sse
    a.sub_imm(2, 1, 3)
    a.cmp_imm(2, 1)
    a.b_cond("ge", "cse_dof_ok")
    a.mov_imm64(2, 1)
    a.label("cse_dof_ok")
    a.ucvtf_d_x(17, 2)
    a.fdiv_d(16, 16, 17)        # d16 = s2

    a.ldr_d(19, 0, 32)          # h00
    a.ldr_d(20, 0, 40)          # h01
    a.ldr_d(21, 0, 48)          # h02
    a.ldr_d(22, 0, 56)          # h11
    a.ldr_d(23, 0, 64)          # h12
    a.ldr_d(24, 0, 72)          # h22

    # pivot_tol = 1e-18 * max(h00, h11, h22, 1e-12)
    a.fmaxnm_d(17, 19, 22)
    a.fmaxnm_d(17, 17, 24)
    a.ldr_cd(18, "EPS_1E_12")
    a.fmaxnm_d(17, 17, 18)
    a.ldr_cd(18, "EPS_1E_18")
    a.fmul_d(17, 17, 18)        # d17 = pivot_tol

    # Undamped Cholesky L
    a.fcmp_d(19, 17)
    a.b_cond("le", "cse_zero")
    a.fsqrt_d(3, 19)            # L00
    a.fdiv_d(4, 20, 3)          # L10
    a.fmsub_d(5, 4, 4, 22)
    a.fcmp_d(5, 17)
    a.b_cond("le", "cse_zero")
    a.fsqrt_d(5, 5)             # L11
    a.fdiv_d(6, 21, 3)          # L20
    a.fmsub_d(7, 6, 4, 23)
    a.fdiv_d(7, 7, 5)           # L21
    a.fmsub_d(25, 6, 6, 24)
    a.fmsub_d(25, 7, 7, 25)
    a.fcmp_d(25, 17)
    a.b_cond("le", "cse_zero")
    a.fsqrt_d(25, 25)           # L22

    # Invert lower-triangular L -> M
    a.ldr_cd(18, "ONE")
    a.fdiv_d(26, 18, 3)         # M00 = 1/L00
    a.fdiv_d(27, 18, 5)         # M11 = 1/L11
    a.fmul_d(28, 4, 26)
    a.fneg_d(28, 28)
    a.fdiv_d(28, 28, 5)         # M10 = -L10*M00/L11
    a.fdiv_d(29, 18, 25)        # M22 = 1/L22
    a.fmul_d(30, 7, 27)
    a.fneg_d(30, 30)
    a.fdiv_d(30, 30, 25)        # M21 = -L21*M11/L22
    a.fmul_d(31, 6, 26)
    a.fmadd_d(31, 7, 28, 31)
    a.fneg_d(31, 31)
    a.fdiv_d(31, 31, 25)        # M20 = -(L20*M00 + L21*M10)/L22

    # diag(H^-1) = col norms of M
    a.fmul_d(0, 26, 26)
    a.fmadd_d(0, 28, 28, 0)
    a.fmadd_d(0, 31, 31, 0)
    a.fmul_d(0, 0, 16)
    a.fsqrt_d(0, 0)             # se_qi

    a.fmul_d(1, 27, 27)
    a.fmadd_d(1, 30, 30, 1)
    a.fmul_d(1, 1, 16)
    a.fsqrt_d(1, 1)             # se_Di

    a.fmul_d(2, 29, 29)
    a.fmul_d(2, 2, 16)
    a.fsqrt_d(2, 2)             # se_b
    a.ret()

    a.label("cse_zero")
    a.ldr_cd(0, "ZERO")
    a.ldr_cd(1, "ZERO")
    a.ldr_cd(2, "ZERO")
    a.ret()


def emit_main_program(a: Asm) -> None:
    """Emit _start (CLI, fstat64/mmap, strict validation, TOCTOU-free aliasing guard,
    timing, mode dispatch, clean exit) plus all 4 operational modes."""
    a.label("_start")
    # macOS LC_MAIN entry (called by dyld): x0 = argc, x1 = argv
    a.cmp_imm(0, 3)
    a.b_cond("eq", "args_ok")
    a.mov_imm64(0, 1)
    a.b("sys_exit")

    a.label("args_ok")
    a.ldr_uoff(19, 1, 8)        # x19 = argv[1] (in_path)
    a.ldr_uoff(20, 1, 16)       # x20 = argv[2] (out_path)

    # Set up x28 = __const base pointer (preserved for entire program!)
    a.adr(28, "__const_base")

    # Allocate main stack frame (512 bytes, 16-byte aligned):
    # [0..143]   st_in (struct stat, 144 B)
    # [144..287] st_out (struct stat, 144 B)
    # [288..367] normals scratch buffer (80 B)
    # [368..511] header & loop locals:
    #   [368] fd_in, [376] in_ptr, [384] in_size, [392] fd_out, [400] out_ptr, [408] out_size
    #   [416] mode, [424] n_wells, [432] total_obs, [440] max_iter, [448] flags
    #   [456] cntfrq, [464] t_start, [472] total_iters, [480] n_conv, [488] n_b_ge_1, [496] n_switched
    a.sub_imm(SP, SP, 512)

    # open(argv[1], O_RDONLY=0, 0)
    a.mov(0, 19)
    a.mov_imm64(1, 0)
    a.mov_imm64(2, 0)
    a.mov_imm64(16, 5)          # SYS_open
    a.svc(0x80)
    a.b_cond("cs", "exit_2")
    a.str_uoff(0, SP, 368)      # fd_in
    a.mov(21, 0)                # x21 = fd_in

    # fstat64(fd_in, &st_in) -> syscall 339
    a.mov(0, 21)
    a.mov(1, SP)
    a.mov_imm64(16, 339)        # SYS_fstat64
    a.svc(0x80)
    a.b_cond("cs", "exit_2")

    # Check in_size >= 64
    a.ldr_uoff(22, SP, 96)      # st_in.st_size
    a.cmp_imm(22, 64)
    a.b_cond("lt", "exit_2")
    a.str_uoff(22, SP, 384)     # in_size

    # mmap(0, in_size, PROT_READ=1, MAP_PRIVATE=2, fd_in, 0) -> syscall 197
    a.mov_imm64(0, 0)
    a.mov(1, 22)
    a.mov_imm64(2, 1)
    a.mov_imm64(3, 2)
    a.mov(4, 21)
    a.mov_imm64(5, 0)
    a.mov_imm64(16, 197)        # SYS_mmap
    a.svc(0x80)
    a.b_cond("cs", "exit_2")
    a.str_uoff(0, SP, 376)      # in_ptr
    a.mov(23, 0)                # x23 = in_ptr

    # ---- Validate 64-byte header ----
    a.ldr_uoff(0, 23, 0)
    a.mov_imm64(1, struct.unpack("<Q", b"ARPSIN01")[0])
    a.cmp_reg(0, 1)
    a.b_cond("ne", "exit_3")

    a.ldr_uoff(0, 23, 8, size=4)    # version
    a.cmp_imm(0, 1)
    a.b_cond("ne", "exit_3")

    a.ldr_uoff(0, 23, 12, size=4)   # mode
    a.cmp_imm(0, 3)
    a.b_cond("hi", "exit_3")
    a.str_uoff(0, SP, 416)          # mode

    a.ldr_uoff(1, 23, 16, size=4)   # n_wells
    a.cbz(1, "exit_4")
    a.str_uoff(1, SP, 424)

    a.ldr_uoff(2, 23, 20, size=4)   # total_obs
    a.str_uoff(2, SP, 432)

    a.ldr_uoff(3, 23, 24, size=4)   # max_iter
    a.str_uoff(3, SP, 440)

    a.ldr_uoff(4, 23, 28, size=4)   # flags
    a.str_uoff(4, SP, 448)

    # Exponent mask 0x7FF0000000000000 in x27 for strict finiteness checks
    a.mov_imm64(27, 0x7FF0000000000000)

    # Branch by mode for exact overflow-safe size check & input validation
    a.cmp_imm(0, 0)
    a.b_cond("eq", "val_mode0")
    a.cmp_imm(0, 1)
    a.b_cond("eq", "val_mode1")
    # mode 2 (ULP_EXP) or mode 3 (ULP_LN)
    a.mov_imm64(5, 10_000_000)
    a.cmp_reg(1, 5)
    a.b_cond("hi", "exit_4")
    a.lsl_imm(6, 1, 3)              # n_wells * 8
    a.add_imm(6, 6, 64)             # expected_in_size
    a.cmp_reg(6, 22)
    a.b_cond("ne", "exit_4")
    a.str_uoff(6, SP, 408)          # out_size = 64 + n*8

    # Validate every input double x[i] (finite; and > 0 for mode 3)
    a.add_imm(7, 23, 64)            # ptr
    a.mov_imm64(8, 0)               # i
    a.ldr_uoff(9, SP, 416)          # mode
    a.label("val_ulp_loop")
    a.cmp_reg(8, 1)
    a.b_cond("ge", "val_done")
    a.lsl_imm(10, 8, 3)
    a.add_reg(11, 7, 10)
    a.ldr_uoff(12, 11, 0)
    a.and_reg(13, 12, 27)
    a.cmp_reg(13, 27)
    a.b_cond("eq", "exit_5")        # NaN or +-Inf!
    a.cmp_imm(9, 3)
    a.b_cond("ne", "val_ulp_next")
    a.fmov_d_x(0, 12)
    a.fcmp_d_zero(0)
    a.b_cond("le", "exit_5")        # ln requires x > 0
    a.label("val_ulp_next")
    a.add_imm(8, 8, 1)
    a.b("val_ulp_loop")

    # ---- Validate MODE 0 (FIT) ----
    a.label("val_mode0")
    a.mov_imm64(5, 1_000_000)
    a.cmp_reg(1, 5)
    a.b_cond("hi", "exit_4")
    a.mov_imm64(5, 50_000_000)
    a.cmp_reg(2, 5)
    a.b_cond("hi", "exit_4")
    a.cbz(2, "exit_4")
    a.cbz(3, "exit_4")              # max_iter >= 1
    a.cmp_imm(3, 500)
    a.b_cond("hi", "exit_4")

    # expected_in = 64 + n_wells*16 + total_obs*16
    a.lsl_imm(6, 1, 4)
    a.lsl_imm(7, 2, 4)
    a.add_reg(6, 6, 7)
    a.add_imm(6, 6, 64)
    a.cmp_reg(6, 22)
    a.b_cond("ne", "exit_4")

    # out_size = 64 + n_wells * 192
    a.mov_imm64(5, 192)
    a.mul(6, 1, 5)
    a.add_imm(6, 6, 64)
    a.str_uoff(6, SP, 408)

    # Validate 4 header doubles (d_min, horizon_yr, b_max, tol)
    a.bl("validate_header_doubles")

    # Validate n_wells descriptors (16 B each: u32 off, u32 n_obs, f64 scale_days)
    a.add_imm(7, 23, 64)            # desc_ptr
    a.mov_imm64(8, 0)               # w = 0
    a.label("val_m0_desc")
    a.cmp_reg(8, 1)
    a.b_cond("ge", "val_m0_obs")
    a.lsl_imm(9, 8, 4)
    a.add_reg(10, 7, 9)
    a.ldr_uoff(11, 10, 0, size=4)   # obs_off
    a.ldr_uoff(12, 10, 4, size=4)   # n_obs
    a.cmp_imm(12, 4)
    a.b_cond("lt", "exit_4")
    a.add_reg(13, 11, 12)           # 64-bit sum, cannot overflow u32+u32
    a.cmp_reg(13, 2)                # <= total_obs
    a.b_cond("hi", "exit_4")
    a.ldr_uoff(14, 10, 8)           # scale_days bits
    a.and_reg(15, 14, 27)
    a.cmp_reg(15, 27)
    a.b_cond("eq", "exit_5")
    a.fmov_d_x(0, 14)
    a.fcmp_d_zero(0)
    a.b_cond("le", "exit_5")
    a.add_imm(8, 8, 1)
    a.b("val_m0_desc")

    a.label("val_m0_obs")
    # t_base = in_ptr + 64 + n_wells*16; q_base = t_base + total_obs*8
    a.lsl_imm(9, 1, 4)
    a.add_imm(9, 9, 64)
    a.add_reg(7, 23, 9)             # t_base
    a.lsl_imm(10, 2, 3)
    a.add_reg(8, 7, 10)             # q_base
    a.bl("validate_tq_arrays")
    a.b("val_done")

    # ---- Validate MODE 1 (EVAL_JAC) ----
    a.label("val_mode1")
    a.mov_imm64(5, 1_000_000)
    a.cmp_reg(1, 5)
    a.b_cond("hi", "exit_4")
    a.mov_imm64(5, 50_000_000)
    a.cmp_reg(2, 5)
    a.b_cond("hi", "exit_4")
    a.cbz(2, "exit_4")

    # expected_in = 64 + n_wells*40 + total_obs*16
    a.mov_imm64(5, 40)
    a.mul(6, 1, 5)
    a.lsl_imm(7, 2, 4)
    a.add_reg(6, 6, 7)
    a.add_imm(6, 6, 64)
    a.cmp_reg(6, 22)
    a.b_cond("ne", "exit_4")

    # out_size = 64 + total_obs*40 + n_wells*24
    a.mov_imm64(5, 40)
    a.mul(6, 2, 5)
    a.mov_imm64(5, 24)
    a.mul(7, 1, 5)
    a.add_reg(6, 6, 7)
    a.add_imm(6, 6, 64)
    a.str_uoff(6, SP, 408)

    a.bl("validate_header_doubles")

    # Validate n_wells mode1 descriptors (40 B: u32 off, u32 n_obs, f64 qi, Di, b, scale)
    a.add_imm(7, 23, 64)
    a.mov_imm64(8, 0)
    a.mov_imm64(5, 40)
    a.label("val_m1_desc")
    a.cmp_reg(8, 1)
    a.b_cond("ge", "val_m1_obs")
    a.mul(9, 8, 5)
    a.add_reg(10, 7, 9)
    a.ldr_uoff(11, 10, 0, size=4)
    a.ldr_uoff(12, 10, 4, size=4)
    a.cbz(12, "exit_4")
    a.add_reg(13, 11, 12)
    a.cmp_reg(13, 2)
    a.b_cond("hi", "exit_4")
    # Check qi > 0, Di > 0, b >= 0, scale > 0 and all finite
    for off_f, strict_pos in ((8, True), (16, True), (24, False), (32, True)):
        a.ldr_uoff(14, 10, off_f)
        a.and_reg(15, 14, 27)
        a.cmp_reg(15, 27)
        a.b_cond("eq", "exit_5")
        a.fmov_d_x(0, 14)
        a.fcmp_d_zero(0)
        a.b_cond("le" if strict_pos else "lt", "exit_5")
    a.add_imm(8, 8, 1)
    a.b("val_m1_desc")

    a.label("val_m1_obs")
    a.mov_imm64(5, 40)
    a.mul(9, 1, 5)
    a.add_imm(9, 9, 64)
    a.add_reg(7, 23, 9)             # t_base
    a.lsl_imm(10, 2, 3)
    a.add_reg(8, 7, 10)             # q_base
    a.bl("validate_tq_arrays")

    # ---- Validation passed! Open output WITHOUT O_TRUNC & check aliasing ----
    a.label("val_done")
    a.mov(0, 20)                    # argv[2]
    a.mov_imm64(1, 0x0202)          # O_RDWR | O_CREAT (NO O_TRUNC!)
    a.mov_imm64(2, 0o644)
    a.mov_imm64(16, 5)              # SYS_open
    a.svc(0x80)
    a.b_cond("cs", "exit_7")
    a.str_uoff(0, SP, 392)          # fd_out
    a.mov(24, 0)                    # x24 = fd_out

    # fstat64(fd_out, &st_out) BEFORE ftruncate -> zero TOCTOU race!
    a.mov(0, 24)
    a.add_imm(1, SP, 144)           # &st_out
    a.mov_imm64(16, 339)            # SYS_fstat64
    a.svc(0x80)
    a.b_cond("cs", "exit_7")

    # Compare st_dev (4B at +0) and st_ino (8B at +8)
    a.ldr_uoff(0, SP, 0, size=4)
    a.ldr_uoff(1, SP, 144, size=4)
    a.cmp_reg(0, 1, is64=False)
    a.b_cond("ne", "alias_ok")
    a.ldr_uoff(0, SP, 8, size=8)
    a.ldr_uoff(1, SP, 152, size=8)
    a.cmp_reg(0, 1, is64=True)
    a.b_cond("ne", "alias_ok")
    # Input == Output! Close both WITHOUT truncating and exit(6)
    a.mov(0, 24); a.mov_imm64(16, 6); a.svc(0x80)
    a.ldr_uoff(0, SP, 368); a.mov_imm64(16, 6); a.svc(0x80)
    a.mov_imm64(0, 6)
    a.b("sys_exit")

    a.label("alias_ok")
    # ftruncate(fd_out, out_size) -> syscall 201
    a.mov(0, 24)
    a.ldr_uoff(1, SP, 408)
    a.mov_imm64(16, 201)            # SYS_ftruncate
    a.svc(0x80)
    a.b_cond("cs", "exit_7")

    # mmap(0, out_size, PROT_READ|PROT_WRITE=3, MAP_SHARED=1, fd_out, 0)
    a.mov_imm64(0, 0)
    a.ldr_uoff(1, SP, 408)
    a.mov_imm64(2, 3)
    a.mov_imm64(3, 1)
    a.mov(4, 24)
    a.mov_imm64(5, 0)
    a.mov_imm64(16, 197)            # SYS_mmap
    a.svc(0x80)
    a.b_cond("cs", "exit_7")
    a.str_uoff(0, SP, 400)          # out_ptr
    a.mov(25, 0)                    # x25 = out_ptr

    # Zero summary counters
    a.str_uoff(XZR, SP, 472)        # total_iters
    a.str_uoff(XZR, SP, 480)        # n_conv
    a.str_uoff(XZR, SP, 488)        # n_b_ge_1
    a.str_uoff(XZR, SP, 496)        # n_switched

    # Record live CNTFRQ_EL0 and start timer CNTVCT_EL0 around compute ONLY
    a.mrs_cntfrq(0)
    a.str_uoff(0, SP, 456)
    a.isb()
    a.mrs_cntvct(0)
    a.str_uoff(0, SP, 464)

    # Dispatch mode
    a.ldr_uoff(0, SP, 416)
    a.cmp_imm(0, 0); a.b_cond("eq", "run_mode0")
    a.cmp_imm(0, 1); a.b_cond("eq", "run_mode1")
    a.cmp_imm(0, 2); a.b_cond("eq", "run_mode2")
    a.b("run_mode3")

    # =========================================================================
    # MODE 2 (ULP_EXP) & MODE 3 (ULP_LN)
    # =========================================================================
    a.label("run_mode2")
    a.ldr_uoff(19, SP, 424)         # n
    a.add_imm(20, 23, 64)           # in_x
    a.add_imm(21, 25, 64)           # out_y
    a.mov_imm64(22, 0)
    a.label("m2_loop")
    a.add_imm(0, 22, 1)
    a.cmp_reg(0, 19)
    a.b_cond("gt", "compute_done")
    a.b_cond("eq", "m2_odd")
    a.lsl_imm(1, 22, 3)
    a.ldr_q_reg(0, 20, 1)
    a.bl("exp_2d")
    a.lsl_imm(1, 22, 3)
    a.add_reg(2, 21, 1)
    a.str_q(0, 2, 0)
    a.add_imm(22, 22, 2)
    a.b("m2_loop")
    a.label("m2_odd")
    a.lsl_imm(1, 22, 3)
    a.ldr_d_reg(0, 20, 1)
    a.dup_2d_lane0(0, 0)
    a.bl("exp_2d")
    a.lsl_imm(1, 22, 3)
    a.add_reg(2, 21, 1)
    a.str_d(0, 2, 0)
    a.b("compute_done")

    a.label("run_mode3")
    a.ldr_uoff(19, SP, 424)
    a.add_imm(20, 23, 64)
    a.add_imm(21, 25, 64)
    a.mov_imm64(22, 0)
    a.label("m3_loop")
    a.add_imm(0, 22, 1)
    a.cmp_reg(0, 19)
    a.b_cond("gt", "compute_done")
    a.b_cond("eq", "m3_odd")
    a.lsl_imm(1, 22, 3)
    a.ldr_q_reg(0, 20, 1)
    a.bl("ln_2d")
    a.lsl_imm(1, 22, 3)
    a.add_reg(2, 21, 1)
    a.str_q(0, 2, 0)
    a.add_imm(22, 22, 2)
    a.b("m3_loop")
    a.label("m3_odd")
    a.lsl_imm(1, 22, 3)
    a.ldr_d_reg(0, 20, 1)
    a.dup_2d_lane0(0, 0)
    a.bl("ln_2d")
    a.lsl_imm(1, 22, 3)
    a.add_reg(2, 21, 1)
    a.str_d(0, 2, 0)
    a.b("compute_done")

    # =========================================================================
    # MODE 1 (EVAL_JAC): exact Class-A residual, Jacobian & EUR check
    # =========================================================================
    a.label("run_mode1")
    a.ldr_uoff(19, SP, 424)         # n_wells
    a.ldr_uoff(20, SP, 432)         # total_obs
    a.mov_imm64(0, 40)
    a.mul(1, 19, 0)
    a.add_imm(1, 1, 64)
    a.add_reg(21, 23, 1)            # t_base
    a.lsl_imm(2, 20, 3)
    a.add_reg(22, 21, 2)            # q_base
    # out_obs_base = out_ptr + 64; out_eur_base = out_ptr + 64 + total_obs*40
    a.mov_imm64(26, 0)              # w = 0
    a.label("m1_well_loop")
    a.cmp_reg(26, 19)
    a.b_cond("ge", "compute_done")
    a.mov_imm64(0, 40)
    a.mul(1, 26, 0)
    a.add_imm(1, 1, 64)
    a.add_reg(27, 23, 1)            # desc_w
    a.ldr_uoff(6, 27, 0, size=4)    # obs_off
    a.ldr_uoff(7, 27, 4, size=4)    # n_obs
    a.ldr_d(0, 27, 8); a.dup_2d_lane0(16, 0)    # v_qi
    a.ldr_d(1, 27, 16); a.dup_2d_lane0(17, 1)   # v_Di
    a.ldr_d(2, 27, 24); a.dup_2d_lane0(18, 2)   # v_b

    # Loop k = 0..n_obs-1 in pairs of 2 (using eval_arps_vec2!)
    a.mov_imm64(8, 0)               # k
    a.label("m1_obs_loop")
    a.cmp_reg(8, 7)
    a.b_cond("ge", "m1_well_eur")
    a.add_reg(9, 6, 8)              # global obs index
    a.lsl_imm(10, 9, 3)             # byte off in t/q
    a.add_imm(11, 8, 1)
    a.cmp_reg(11, 7)
    a.b_cond("eq", "m1_obs_odd")
    a.ldr_q_reg(27, 21, 10)
    a.ldr_q_reg(26, 22, 10)
    a.b("m1_obs_do")
    a.label("m1_obs_odd")
    a.ldr_d_reg(27, 21, 10); a.dup_2d_lane0(27, 27)
    a.ldr_d_reg(26, 22, 10); a.dup_2d_lane0(26, 26)
    a.label("m1_obs_do")
    # Save x6..x11 on stack across eval_arps_vec2? eval_arps_vec2 uses ZERO GPRs!
    # Wait: verify eval_arps_vec2 uses NO GPRs (only v0..v7, v16..v23, v27, v29..v31, x28, SP). YES!
    a.bl("eval_arps_vec2")          # v20=q_hat, v21=J0, v22=J1, v23=J2
    a.fsub_2d(24, 20, 26)           # v24 = r = q_hat - q_obs
    # Store lane 0 to out_ptr + 64 + global_idx*40
    a.mov_imm64(12, 40)
    a.mul(13, 9, 12)
    a.add_imm(13, 13, 64)
    a.add_reg(13, 25, 13)
    a.str_d(20, 13, 0)
    a.str_d(24, 13, 8)
    a.str_d(21, 13, 16)
    a.str_d(22, 13, 24)
    a.str_d(23, 13, 32)
    # If k+1 < n_obs, also store lane 1!
    a.add_imm(11, 8, 1)
    a.cmp_reg(11, 7)
    a.b_cond("ge", "m1_obs_inc")
    # Extract lane 1 by storing Q to scratch [SP+288] or ins; storing Q to [SP+288] is 2 insns!
    a.add_imm(13, 13, 40)
    for out_off, vr in ((0, 20), (8, 24), (16, 21), (24, 22), (32, 23)):
        a.str_q(vr, SP, 288)
        a.ldr_d(0, SP, 296)
        a.str_d(0, 13, out_off)
    a.label("m1_obs_inc")
    a.add_imm(8, 8, 2)
    a.b("m1_obs_loop")

    a.label("m1_well_eur")
    # Compute EUR for this well and write to out_ptr + 64 + total_obs*40 + w*24
    a.mov_imm64(0, 40)
    a.mul(1, 26, 0)
    a.add_imm(1, 1, 64)
    a.add_reg(27, 23, 1)
    a.ldr_d(0, 27, 8)               # qi
    a.ldr_d(1, 27, 16)              # Di
    a.ldr_d(2, 27, 24)              # b
    a.ldr_d(3, 23, 32)              # d_min
    a.ldr_d(4, 23, 40)              # horizon_yr
    a.ldr_d(5, 27, 32)              # scale_days
    a.bl("compute_eur")
    a.mov_imm64(6, 40)
    a.mul(7, 20, 6)                 # total_obs*40
    a.mov_imm64(6, 24)
    a.mul(8, 26, 6)                 # w*24
    a.add_reg(7, 7, 8)
    a.add_imm(7, 7, 64)
    a.add_reg(7, 25, 7)
    a.str_d(0, 7, 0)
    a.str_d(1, 7, 8)
    a.str_d(2, 7, 16)
    a.add_imm(26, 26, 1)
    a.b("m1_well_loop")

    # =========================================================================
    # MODE 0 (FIT): Full Batched Arps NLLS + Multi-Start + Exp/Harm + EUR + SE
    # =========================================================================
    a.label("run_mode0")
    # Allocate per-well scratch frame (160 bytes) on stack:
    # [0]=t_w, [8]=q_w, [16]=n_obs, [24]=scale_days, [32]=q0, [40]=D_est, [48]=sst
    # [56]=best_qi, [64]=best_Di, [72]=best_b, [80]=best_sse, [88]=best_iters, [96]=best_conv
    # [104]=ms_improved, [112]=sse_start1, [120]=out_rec_ptr
    a.sub_imm(SP, SP, 160)
    # Note: main stack frame is now at [SP + 160 + offset]!
    # Keep x19 = w, x20 = n_wells, x21 = t_base, x22 = q_base, x23 = in_ptr, x25 = out_ptr
    a.ldr_uoff(20, SP, 160 + 424)   # n_wells
    a.ldr_uoff(0, SP, 160 + 432)    # total_obs
    a.lsl_imm(1, 20, 4)
    a.add_imm(1, 1, 64)
    a.add_reg(21, 23, 1)            # t_base
    a.lsl_imm(2, 0, 3)
    a.add_reg(22, 21, 2)            # q_base
    a.mov_imm64(19, 0)              # w = 0

    a.label("m0_well_loop")
    a.cmp_reg(19, 20)
    a.b_cond("ge", "m0_done")

    # Descriptor at in_ptr + 64 + w*16
    a.lsl_imm(0, 19, 4)
    a.add_imm(0, 0, 64)
    a.add_reg(1, 23, 0)
    a.ldr_uoff(2, 1, 0, size=4)     # obs_off
    a.ldr_uoff(3, 1, 4, size=4)     # n_obs
    a.ldr_d(0, 1, 8)                # scale_days
    a.str_d(0, SP, 24)
    a.lsl_imm(2, 2, 3)
    a.add_reg(4, 21, 2)             # t_w
    a.add_reg(5, 22, 2)             # q_w
    a.str_uoff(4, SP, 0)
    a.str_uoff(5, SP, 8)
    a.str_uoff(3, SP, 16)           # n_obs

    # out_rec_ptr = out_ptr + 64 + w*192
    a.mov_imm64(6, 192)
    a.mul(7, 19, 6)
    a.add_imm(7, 7, 64)
    a.add_reg(7, 25, 7)
    a.str_uoff(7, SP, 120)

    # Compute q0 = q_w[0], q_mean, SST, and log-linear initial D_est
    a.ldr_d(0, 5, 0)
    a.str_d(0, SP, 32)              # q0

    # Pass 1: sum_t (d8), sum_tt (d9), sum_y=sum(ln(q)) (d10), sum_ty (d11), sum_q (d12)
    a.ldr_cd(8, "ZERO"); a.ldr_cd(9, "ZERO"); a.ldr_cd(10, "ZERO")
    a.ldr_cd(11, "ZERO"); a.ldr_cd(12, "ZERO")
    a.mov_imm64(6, 0)
    a.label("m0_stat1")
    a.cmp_reg(6, 3)
    a.b_cond("ge", "m0_stat1_done")
    a.lsl_imm(7, 6, 3)
    a.ldr_d_reg(13, 4, 7)           # t_k
    a.ldr_d_reg(14, 5, 7)           # q_k
    a.fadd_d(8, 8, 13)
    a.fmadd_d(9, 13, 13, 9)
    a.fadd_d(12, 12, 14)
    a.dup_2d_lane0(0, 14)
    a.bl("ln_2d")                   # d0 = ln(q_k) (preserves d8..d15, x0..x30!)
    a.fadd_d(10, 10, 0)
    a.fmadd_d(11, 13, 0, 11)
    a.add_imm(6, 6, 1)
    a.b("m0_stat1")

    a.label("m0_stat1_done")
    a.ucvtf_d_x(15, 3)              # N (FP64)
    a.fdiv_d(12, 12, 15)            # q_mean
    # D_est = -(N*sum_ty - sum_t*sum_y) / (N*sum_tt - sum_t^2), clamped [0.02, 5.0]
    a.fmul_d(0, 15, 9)
    a.fmsub_d(0, 8, 8, 0)           # denom
    a.ldr_cd(1, "EPS_1E_12")
    a.fcmp_d(0, 1)
    a.b_cond("le", "m0_d_default")
    a.fmul_d(2, 15, 11)
    a.fmsub_d(2, 8, 10, 2)
    a.fneg_d(2, 2)
    a.fdiv_d(2, 2, 0)
    a.ldr_cd(1, "D_INIT_MIN"); a.fmaxnm_d(2, 2, 1)
    a.ldr_cd(1, "D_INIT_MAX"); a.fminnm_d(2, 2, 1)
    a.b("m0_d_save")
    a.label("m0_d_default")
    a.ldr_cd(2, "HALF")
    a.label("m0_d_save")
    a.str_d(2, SP, 40)              # D_est

    # Pass 2: SST = sum((q_k - q_mean)^2)
    a.ldr_cd(8, "ZERO")
    a.mov_imm64(6, 0)
    a.label("m0_sst")
    a.cmp_reg(6, 3)
    a.b_cond("ge", "m0_sst_done")
    a.lsl_imm(7, 6, 3)
    a.ldr_d_reg(0, 5, 7)
    a.fsub_d(0, 0, 12)
    a.fmadd_d(8, 0, 0, 8)
    a.add_imm(6, 6, 1)
    a.b("m0_sst")
    a.label("m0_sst_done")
    a.str_d(8, SP, 48)              # SST

    # ---- Hyperbolic Start 1: (q0, D_est, min(0.5, b_max)) ----
    a.ldr_uoff(0, SP, 0); a.ldr_uoff(1, SP, 8); a.ldr_uoff(2, SP, 16)
    a.mov_imm64(3, 0)               # fix_b = 0
    a.ldr_uoff(4, SP, 160 + 440)    # max_iter
    a.ldr_d(0, SP, 32)              # q0
    a.ldr_d(1, SP, 40)              # D_est
    a.ldr_cd(2, "B_START1")
    a.ldr_d(3, SP, 32)              # q0 for bounds
    a.ldr_d(4, 23, 48)              # b_max
    a.fminnm_d(2, 2, 4)
    a.ldr_d(5, 23, 56)              # tol
    a.bl("lm_solve")
    a.str_d(0, SP, 56); a.str_d(1, SP, 64); a.str_d(2, SP, 72); a.str_d(3, SP, 80)
    a.str_d(3, SP, 112)             # sse_start1
    a.str_uoff(0, SP, 88)           # best_iters
    a.str_uoff(1, SP, 96)           # best_conv
    a.ldr_cd(6, "ZERO"); a.str_d(6, SP, 104)  # ms_improved = 0.0
    # Add to total_iters
    a.ldr_uoff(6, SP, 160 + 472); a.add_reg(6, 6, 0); a.str_uoff(6, SP, 160 + 472)

    # Check flags bit 0 (multi-start + exp + harm)
    a.ldr_uoff(6, SP, 160 + 448)
    a.mov_imm64(7, 1)
    a.and_reg(6, 6, 7)
    a.cbz(6, "m0_skip_sweep")

    # ---- Hyperbolic Start 2: (q0, min(5.0, 2*D_est), min(1.2, b_max)) ----
    a.ldr_uoff(0, SP, 0); a.ldr_uoff(1, SP, 8); a.ldr_uoff(2, SP, 16)
    a.mov_imm64(3, 0); a.ldr_uoff(4, SP, 160 + 440)
    a.ldr_d(0, SP, 32)
    a.ldr_d(1, SP, 40); a.ldr_cd(6, "TWO"); a.fmul_d(1, 1, 6)
    a.ldr_cd(6, "D_INIT_MAX"); a.fminnm_d(1, 1, 6)
    a.ldr_cd(2, "B_START2"); a.ldr_d(4, 23, 48); a.fminnm_d(2, 2, 4)
    a.ldr_d(3, SP, 32); a.ldr_d(5, 23, 56)
    a.bl("lm_solve")
    a.ldr_uoff(6, SP, 160 + 472); a.add_reg(6, 6, 0); a.str_uoff(6, SP, 160 + 472)
    a.ldr_d(6, SP, 80)              # best_sse
    a.fcmp_d(3, 6)
    a.b_cond("ge", "m0_start3")
    a.str_d(0, SP, 56); a.str_d(1, SP, 64); a.str_d(2, SP, 72); a.str_d(3, SP, 80)
    a.str_uoff(0, SP, 88); a.str_uoff(1, SP, 96)

    # ---- Hyperbolic Start 3: (q0, max(0.02, 0.5*D_est), min(0.05, b_max)) ----
    a.label("m0_start3")
    a.ldr_uoff(0, SP, 0); a.ldr_uoff(1, SP, 8); a.ldr_uoff(2, SP, 16)
    a.mov_imm64(3, 0); a.ldr_uoff(4, SP, 160 + 440)
    a.ldr_d(0, SP, 32)
    a.ldr_d(1, SP, 40); a.ldr_cd(6, "HALF"); a.fmul_d(1, 1, 6)
    a.ldr_cd(6, "D_INIT_MIN"); a.fmaxnm_d(1, 1, 6)
    a.ldr_cd(2, "B_START3"); a.ldr_d(4, 23, 48); a.fminnm_d(2, 2, 4)
    a.ldr_d(3, SP, 32); a.ldr_d(5, 23, 56)
    a.bl("lm_solve")
    a.ldr_uoff(6, SP, 160 + 472); a.add_reg(6, 6, 0); a.str_uoff(6, SP, 160 + 472)
    a.ldr_d(6, SP, 80)
    a.fcmp_d(3, 6)
    a.b_cond("ge", "m0_ms_chk")
    a.str_d(0, SP, 56); a.str_d(1, SP, 64); a.str_d(2, SP, 72); a.str_d(3, SP, 80)
    a.str_uoff(0, SP, 88); a.str_uoff(1, SP, 96)

    a.label("m0_ms_chk")
    # ms_improved = 1.0 if best_sse < sse_start1 * (1 - 1e-10)
    a.ldr_d(0, SP, 80)              # best_sse
    a.ldr_d(1, SP, 112)             # sse_start1
    a.fsub_d(2, 1, 0)
    a.ldr_cd(3, "EPS_1E_10")
    a.fmul_d(3, 3, 1)
    a.fcmp_d(2, 3)
    a.b_cond("le", "m0_fit_exp")
    a.ldr_cd(0, "ONE"); a.str_d(0, SP, 104)

    # ---- Fixed-b Exponential Fit (b = 0.0) ----
    a.label("m0_fit_exp")
    a.ldr_uoff(0, SP, 0); a.ldr_uoff(1, SP, 8); a.ldr_uoff(2, SP, 16)
    a.mov_imm64(3, 1); a.ldr_uoff(4, SP, 160 + 440)
    a.ldr_d(0, SP, 32); a.ldr_d(1, SP, 40); a.ldr_cd(2, "ZERO")
    a.ldr_d(3, SP, 32); a.ldr_d(4, 23, 48); a.ldr_d(5, 23, 56)
    a.bl("lm_solve")
    a.ldr_uoff(6, SP, 160 + 472); a.add_reg(6, 6, 0); a.str_uoff(6, SP, 160 + 472)
    a.ldr_uoff(7, SP, 120)          # out_rec_ptr
    a.str_d(0, 7, 12 * 8)           # exp_qi
    a.str_d(1, 7, 13 * 8)           # exp_Di
    a.ldr_uoff(6, SP, 16); a.ucvtf_d_x(6, 6); a.fdiv_d(4, 3, 6); a.fsqrt_d(4, 4)
    a.str_d(4, 7, 14 * 8)           # exp_rmse
    # exp EUR 30yr
    a.ldr_d(3, 23, 32); a.ldr_d(4, 23, 40); a.ldr_d(5, SP, 24)
    a.bl("compute_eur")
    a.ldr_uoff(7, SP, 120)
    a.str_d(0, 7, 15 * 8)           # exp_eur_30yr

    # ---- Fixed-b Harmonic Fit (b = 1.0) ----
    a.ldr_uoff(0, SP, 0); a.ldr_uoff(1, SP, 8); a.ldr_uoff(2, SP, 16)
    a.mov_imm64(3, 1); a.ldr_uoff(4, SP, 160 + 440)
    a.ldr_d(0, SP, 32); a.ldr_d(1, SP, 40); a.ldr_cd(2, "ONE")
    a.ldr_d(3, SP, 32); a.ldr_d(4, 23, 48); a.ldr_d(5, 23, 56)
    a.bl("lm_solve")
    a.ldr_uoff(6, SP, 160 + 472); a.add_reg(6, 6, 0); a.str_uoff(6, SP, 160 + 472)
    a.ldr_uoff(7, SP, 120)
    a.str_d(0, 7, 16 * 8)           # harm_qi
    a.str_d(1, 7, 17 * 8)           # harm_Di
    a.ldr_uoff(6, SP, 16); a.ucvtf_d_x(6, 6); a.fdiv_d(4, 3, 6); a.fsqrt_d(4, 4)
    a.str_d(4, 7, 18 * 8)           # harm_rmse
    a.ldr_d(3, 23, 32); a.ldr_d(4, 23, 40); a.ldr_d(5, SP, 24)
    a.bl("compute_eur")
    a.ldr_uoff(7, SP, 120)
    a.str_d(0, 7, 19 * 8)           # harm_eur_30yr
    a.b("m0_finalize_well")

    a.label("m0_skip_sweep")
    a.ldr_uoff(7, SP, 120)
    a.ldr_cd(0, "ZERO")
    for idx in range(12, 20):
        a.str_d(0, 7, idx * 8)

    # ---- Finalize well: RMSE, R2, EUR, SEs, flags, summary counters ----
    a.label("m0_finalize_well")
    a.ldr_uoff(7, SP, 120)
    a.ldr_d(8, SP, 56)              # qi
    a.ldr_d(9, SP, 64)              # Di
    a.ldr_d(10, SP, 72)             # b
    a.ldr_d(11, SP, 80)             # sse
    a.str_d(8, 7, 0)
    a.str_d(9, 7, 8)
    a.str_d(10, 7, 16)
    a.str_d(11, 7, 11 * 8)

    # rmse = sqrt(sse / N)
    a.ldr_uoff(6, SP, 16); a.ucvtf_d_x(12, 6)
    a.fdiv_d(0, 11, 12); a.fsqrt_d(0, 0)
    a.str_d(0, 7, 24)

    # r2 = 1 - sse / max(sst, 1e-30)
    a.ldr_d(1, SP, 48)              # sst
    a.ldr_cd(2, "EPS_1E_30"); a.fmaxnm_d(1, 1, 2)
    a.fdiv_d(1, 11, 1)
    a.ldr_cd(2, "ONE"); a.fsub_d(1, 2, 1)
    a.str_d(1, 7, 32)

    # EUR (Modified-Hyperbolic)
    a.fmov_d(0, 8); a.fmov_d(1, 9); a.fmov_d(2, 10)
    a.ldr_d(3, 23, 32); a.ldr_d(4, 23, 40); a.ldr_d(5, SP, 24)
    a.bl("compute_eur")
    a.ldr_uoff(7, SP, 120)
    a.str_d(0, 7, 40)               # eur_30yr
    a.str_d(1, 7, 48)               # eur_inf
    a.str_d(2, 7, 56)               # t_switch_yr

    # Track n_switched (t_s > 0 && t_s < horizon)
    a.fcmp_d_zero(2)
    a.b_cond("le", "m0_chk_b1")
    a.ldr_d(4, 23, 40)
    a.fcmp_d(2, 4)
    a.b_cond("ge", "m0_chk_b1")
    a.ldr_uoff(6, SP, 160 + 496); a.add_imm(6, 6, 1); a.str_uoff(6, SP, 160 + 496)

    a.label("m0_chk_b1")
    # eur_unbounded_flag = 1.0 if b >= 1.0 else 0.0
    a.ldr_cd(0, "ONE")
    a.fcmp_d(10, 0)
    a.b_cond("lt", "m0_b_lt_1")
    a.str_d(0, 7, 23 * 8)
    a.ldr_uoff(6, SP, 160 + 488); a.add_imm(6, 6, 1); a.str_uoff(6, SP, 160 + 488)
    a.b("m0_do_se")
    a.label("m0_b_lt_1")
    a.ldr_cd(0, "ZERO"); a.str_d(0, 7, 23 * 8)

    # Analytical 3x3 Gauss-Newton SEs at final (qi, Di, b)
    a.label("m0_do_se")
    a.ldr_uoff(0, SP, 0); a.ldr_uoff(1, SP, 8); a.ldr_uoff(2, SP, 16)
    a.add_imm(3, SP, 160 + 288)     # 80B scratch buf in main frame
    a.fmov_d(0, 8); a.fmov_d(1, 9); a.fmov_d(2, 10)
    a.bl("eval_normals")
    a.add_imm(0, SP, 160 + 288)
    a.ldr_uoff(1, SP, 16)
    a.bl("compute_se")
    a.ldr_uoff(7, SP, 120)
    a.str_d(0, 7, 64)               # se_qi
    a.str_d(1, 7, 72)               # se_Di
    a.str_d(2, 7, 80)               # se_b

    # iters, converged, ms_improved
    a.ldr_uoff(6, SP, 88); a.ucvtf_d_x(0, 6); a.str_d(0, 7, 20 * 8)
    a.ldr_uoff(6, SP, 96); a.ucvtf_d_x(0, 6); a.str_d(0, 7, 21 * 8)
    a.ldr_uoff(8, SP, 160 + 480); a.add_reg(8, 8, 6); a.str_uoff(8, SP, 160 + 480)
    a.ldr_d(0, SP, 104); a.str_d(0, 7, 22 * 8)

    a.add_imm(19, 19, 1)
    a.b("m0_well_loop")

    a.label("m0_done")
    a.add_imm(SP, SP, 160)

    # =========================================================================
    # End Timing, Write Output Header, Cleanup, Exit(0)
    # =========================================================================
    a.label("compute_done")
    a.isb()
    a.mrs_cntvct(0)
    a.ldr_uoff(1, SP, 464)
    a.sub_reg(0, 0, 1)              # elapsed ticks

    a.ldr_uoff(25, SP, 400)         # out_ptr
    a.mov_imm64(1, struct.unpack("<Q", b"ARPSOUT1")[0])
    a.str_uoff(1, 25, 0)            # magic
    a.mov_imm64(1, 1)
    a.str_uoff(1, 25, 8, size=4)    # version = 1
    a.ldr_uoff(1, SP, 416)
    a.str_uoff(1, 25, 12, size=4)   # mode
    a.ldr_uoff(2, SP, 424)
    a.str_uoff(2, 25, 16, size=4)   # n_wells
    # offset 20: n_converged for mode 0, total_obs otherwise
    a.cbnz(1, "hdr_tot_obs")
    a.ldr_uoff(2, SP, 480)
    a.b("hdr_w20")
    a.label("hdr_tot_obs")
    a.ldr_uoff(2, SP, 432)
    a.label("hdr_w20")
    a.str_uoff(2, 25, 20, size=4)
    a.str_uoff(0, 25, 24)           # ticks
    a.ldr_uoff(2, SP, 456)
    a.str_uoff(2, 25, 32)           # cntfrq
    a.ldr_uoff(2, SP, 472)
    a.str_uoff(2, 25, 40)           # total_iters
    a.ldr_uoff(2, SP, 488)
    a.str_uoff(2, 25, 48)           # n_b_ge_1
    a.ldr_uoff(2, SP, 496)
    a.str_uoff(2, 25, 56)           # n_switched

    # munmap(out_ptr, out_size)
    a.mov(0, 25); a.ldr_uoff(1, SP, 408); a.mov_imm64(16, 73); a.svc(0x80)
    # munmap(in_ptr, in_size)
    a.ldr_uoff(0, SP, 376); a.ldr_uoff(1, SP, 384); a.mov_imm64(16, 73); a.svc(0x80)
    # close(fd_out), close(fd_in)
    a.ldr_uoff(0, SP, 392); a.mov_imm64(16, 6); a.svc(0x80)
    a.ldr_uoff(0, SP, 368); a.mov_imm64(16, 6); a.svc(0x80)
    a.mov_imm64(0, 0)
    a.b("sys_exit")

    # ---- Validation Helpers ----
    a.label("validate_header_doubles")
    # Checks [x23+32]=d_min (>=0), [x23+40]=horizon (>0), [x23+48]=b_max (0<b<=5), [x23+56]=tol (>0)
    for off_h in (32, 40, 48, 56):
        a.ldr_uoff(14, 23, off_h)
        a.and_reg(15, 14, 27)
        a.cmp_reg(15, 27)
        a.b_cond("eq", "exit_5")
    a.ldr_d(0, 23, 32); a.fcmp_d_zero(0); a.b_cond("lt", "exit_4")      # d_min >= 0
    a.ldr_d(0, 23, 40); a.fcmp_d_zero(0); a.b_cond("le", "exit_4")      # horizon > 0
    a.ldr_d(0, 23, 48); a.fcmp_d_zero(0); a.b_cond("le", "exit_4")      # b_max > 0
    a.ldr_cd(1, "FIVE"); a.fcmp_d(0, 1); a.b_cond("gt", "exit_4")       # b_max <= 5
    a.ldr_d(0, 23, 56); a.fcmp_d_zero(0); a.b_cond("le", "exit_4")      # tol > 0
    a.ret()

    a.label("validate_tq_arrays")
    # x7=t_base, x8=q_base, x2=total_obs, x27=0x7FF0000000000000
    a.mov_imm64(9, 0)
    a.label("vtq_loop")
    a.cmp_reg(9, 2)
    a.b_cond("ge", "vtq_done")
    a.lsl_imm(10, 9, 3)
    # t[i] finite & >= 0
    a.add_reg(11, 7, 10)
    a.ldr_uoff(12, 11, 0)
    a.and_reg(13, 12, 27)
    a.cmp_reg(13, 27)
    a.b_cond("eq", "exit_5")
    a.fmov_d_x(0, 12); a.fcmp_d_zero(0); a.b_cond("lt", "exit_5")
    # q[i] finite & > 0
    a.add_reg(11, 8, 10)
    a.ldr_uoff(12, 11, 0)
    a.and_reg(13, 12, 27)
    a.cmp_reg(13, 27)
    a.b_cond("eq", "exit_5")
    a.fmov_d_x(0, 12); a.fcmp_d_zero(0); a.b_cond("le", "exit_5")
    a.add_imm(9, 9, 1)
    a.b("vtq_loop")
    a.label("vtq_done")
    a.ret()

    # ---- Deterministic Exit Handlers ----
    for code_num in (2, 3, 4, 5, 7):
        a.label(f"exit_{code_num}")
        a.mov_imm64(0, code_num)
        a.b("sys_exit")

    a.label("sys_exit")
    a.mov_imm64(16, 1)              # SYS_exit
    a.svc(0x80)


def build_macho() -> Path:
    a = Asm()
    build_constants(a)

    # Emit code (entry point at offset 0 of __text)
    emit_main_program(a)
    emit_exp_2d(a)
    emit_ln_2d(a)
    emit_eval_arps_vec2(a)
    emit_eval_normals(a)
    emit_eval_sse_only(a)
    emit_chol_solve(a)
    emit_lm_solve(a)
    emit_compute_eur(a)
    emit_compute_se(a)

    # Pad code to 16-byte boundary before __const
    while (len(a.code) * 4) % 16 != 0:
        a.emit(0xD503201F)          # nop
    a.label("__const_base")

    code_bytes = a.resolve()
    const_bytes = bytes(a.const_bytes)

    # Mach-O 64-bit layout (PAGEZERO + __TEXT(__text, __const) + LC_SYMTAB + LC_UNIXTHREAD)
    page_size = 0x4000              # 16 KB Apple Silicon page
    vm_base = 0x100000000

    # Header (32 B) + PAGEZERO (72 B) + __TEXT (72 B + 2*80 B = 232 B) + LC_SYMTAB (24 B) + LC_UNIXTHREAD (288 B)
    # Total headers = 32 + 72 + 232 + 24 + 288 = 648 B -> align __text to 0x400 (1024 B)
    text_fileoff = 0x400
    text_vmaddr = vm_base + text_fileoff
    const_fileoff = text_fileoff + len(code_bytes)
    assert const_fileoff % 16 == 0
    const_vmaddr = vm_base + const_fileoff

    total_used = const_fileoff + len(const_bytes)
    seg_size = ((total_used + page_size - 1) // page_size) * page_size
    if seg_size > 49152:
        raise RuntimeError(f"__TEXT segment too large: {seg_size} B")

    # LC_SEGMENT_64 __PAGEZERO
    lc_pagezero = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__PAGEZERO", 0, vm_base, 0, 0, 0, 0, 0, 0,
    )

    # Sections __text and __const
    sec_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT",
        text_vmaddr, len(code_bytes), text_fileoff,
        2, 0, 0,
        0x80000400,                 # S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
        0, 0, 0,
    )
    sec_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const", b"__TEXT",
        const_vmaddr, len(const_bytes), const_fileoff,
        4, 0, 0,                    # align 2^4 = 16
        0, 0, 0, 0,
    )

    lc_text = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72 + 160, b"__TEXT", vm_base, seg_size, 0, seg_size,
        5, 5, 2, 0,                 # VM_PROT_READ | VM_PROT_EXECUTE
    ) + sec_text + sec_const

    # LC_SEGMENT_64 __LINKEDIT (required by macOS strict codesign validation)
    linkedit_off = seg_size
    linkedit_vmaddr = vm_base + seg_size
    linkedit_data = b"\x00\x00\x00\x00\x00\x00\x00\x00"
    lc_linkedit = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT",
        linkedit_vmaddr, page_size,
        linkedit_off, len(linkedit_data),
        1, 1, 0, 0,                 # VM_PROT_READ
    )

    # LC_SYMTAB pointing into __LINKEDIT (0 symbols -> nm -u empty, rc=0)
    lc_symtab = struct.pack("<IIIIII", 0x2, 24, linkedit_off, 0, linkedit_off, 4)

    # LC_DYSYMTAB (0 dynamic symbols -> zero imports)
    lc_dysymtab = struct.pack("<20I", 0xB, 80, *([0] * 18))

    # LC_LOAD_DYLINKER ("/usr/lib/dyld", required by XNU on Apple Silicon)
    dyld_path = b"/usr/lib/dyld\x00"
    dyld_cmdsize = ((12 + len(dyld_path) + 7) // 8) * 8
    lc_dylinker = struct.pack("<III", 0xE, dyld_cmdsize, 12) + dyld_path.ljust(dyld_cmdsize - 12, b"\x00")

    # LC_BUILD_VERSION (platform=MACOS(1), minos=14.0.0, sdk=14.0.0, ntools=0)
    lc_build_ver = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)

    # LC_MAIN (entryoff = text_fileoff, stacksize = 0)
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_fileoff, 0)

    # LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib, required by Apple Silicon dyld; 0 symbols imported!)
    libsys_path = b"/usr/lib/libSystem.B.dylib\x00"
    libsys_cmdsize = ((24 + len(libsys_path) + 7) // 8) * 8
    lc_dylib = struct.pack(
        "<IIIIII", 0xC, libsys_cmdsize, 24, 2, 0x05280000, 0x00010000
    ) + libsys_path.ljust(libsys_cmdsize - 24, b"\x00")

    load_cmds = (
        lc_pagezero + lc_text + lc_linkedit + lc_symtab + lc_dysymtab
        + lc_dylinker + lc_build_ver + lc_main + lc_dylib
    )
    ncmds = 9
    mach_hdr = struct.pack(
        "<IIIIIIII",
        0xFEEDFACF,                 # MH_MAGIC_64
        0x0100000C,                 # CPU_TYPE_ARM64
        0,                          # CPU_SUBTYPE_ARM64_ALL
        2,                          # MH_EXECUTE
        ncmds,
        len(load_cmds),
        0x00200085,                 # MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        0,
    )
    assert len(mach_hdr) + len(load_cmds) <= text_fileoff

    buf = bytearray(seg_size + len(linkedit_data))
    buf[0 : len(mach_hdr)] = mach_hdr
    buf[len(mach_hdr) : len(mach_hdr) + len(load_cmds)] = load_cmds
    buf[text_fileoff : text_fileoff + len(code_bytes)] = code_bytes
    buf[const_fileoff : const_fileoff + len(const_bytes)] = const_bytes
    buf[linkedit_off : linkedit_off + len(linkedit_data)] = linkedit_data

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIN.write_bytes(buf)
    os.chmod(OUT_BIN, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    # Ad-hoc sign for macOS Apple Silicon execution
    subprocess.check_call(["codesign", "-s", "-", "--force", str(OUT_BIN)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    final_size = OUT_BIN.stat().st_size
    print(f"Built {OUT_BIN}: code={len(code_bytes)} B ({len(code_bytes)//4} insns), const={len(const_bytes)} B, signed binary={final_size:,} B")
    if final_size > 65536:
        raise RuntimeError(f"Binary exceeded 65,536 B gate: {final_size}")
    return OUT_BIN


if __name__ == "__main__":
    build_macho()
