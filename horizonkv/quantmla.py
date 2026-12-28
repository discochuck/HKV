"""QuantMLA-inspired Dual-Path INT4/INT8 MLA Latent Packing for HorizonKV.

Compresses absorbed-MLA ``(c_KV, k_pe)`` streams by ``~1.64x`` vs INT8
(``~3.25x`` vs FP16) while preserving RoPE phase fidelity:
  - Content latent path (``c_KV``): orthogonal Walsh-Hadamard rotation (offline-
    fusible into ``W_UK``/``W_UV``) + grouped symmetric INT4 (``[-7, 7]``,
    2 values/byte) with ``fp16`` per-group scales.
  - RoPE path (``k_pe``): per-token symmetric INT8 (``[-127, 127]``) with
    ``fp16`` scales to prevent RoPE phase-error amplification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = [
    "PackedQuantMLABlock",
    "hadamard_matrix",
    "pack_quantmla_block",
    "unpack_quantmla_block",
]


@dataclass(frozen=True)
class PackedQuantMLABlock:
    """Packed dual-path MLA block: WHT-INT4 ``c_KV`` + INT8 ``k_pe``."""

    c_packed: torch.Tensor   # [T, D_c // 2] uint8
    c_scale: torch.Tensor    # [T, D_c // group_size] float16
    pe_int8: torch.Tensor    # [T, D_pe] int8
    pe_scale: torch.Tensor   # [T] float16
    group_size: int

    @property
    def nbytes(self) -> int:
        return int(
            self.c_packed.nbytes
            + self.c_scale.nbytes
            + self.pe_int8.nbytes
            + self.pe_scale.nbytes
        )


def hadamard_matrix(n: int, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the normalized ``n x n`` orthogonal Walsh-Hadamard matrix (``n`` power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"hadamard_matrix requires a positive power of 2, got {n}")
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(n))).to(dtype=dtype)


def pack_quantmla_block(
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    *,
    group_size: int = 32,
    h_mat: torch.Tensor | None = None,
) -> PackedQuantMLABlock:
    """Pack ``(c_KV: [T, D_c], k_pe: [T, D_pe])`` into QuantMLA dual-path format."""
    if c_kv.ndim != 2 or k_pe.ndim != 2:
        raise ValueError(f"Expected 2D tensors [T, D], got {tuple(c_kv.shape)} and {tuple(k_pe.shape)}")
    t, d_c = c_kv.shape
    if k_pe.shape[0] != t:
        raise ValueError(f"Token count mismatch: c_kv={t} vs k_pe={k_pe.shape[0]}")
    if group_size <= 0 or (d_c % group_size) != 0 or (d_c % 2) != 0:
        raise ValueError(f"d_c ({d_c}) must be even and divisible by group_size ({group_size})")

    cf = c_kv.to(torch.float32)
    if h_mat is None:
        h_mat = hadamard_matrix(d_c, device=cf.device, dtype=torch.float32)
    c_rot = cf @ h_mat.to(device=cf.device, dtype=torch.float32)

    xg = c_rot.view(t, d_c // group_size, group_size)
    c_amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    c_sc = (c_amax / 7.0).to(torch.float16)
    c_q = torch.round(xg / c_sc.to(torch.float32)).clamp(-7, 7).to(torch.int8).view(t, d_c)
    u = (c_q + 8).to(torch.uint8)
    c_packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)

    pf = k_pe.to(torch.float32)
    pe_amax = pf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    pe_sc = (pe_amax / 127.0).to(torch.float16)
    pe_q = torch.round(pf / pe_sc.to(torch.float32)).clamp(-127, 127).to(torch.int8)

    return PackedQuantMLABlock(
        c_packed=c_packed.contiguous(),
        c_scale=c_sc.squeeze(-1).contiguous(),
        pe_int8=pe_q.contiguous(),
        pe_scale=pe_sc.squeeze(-1).contiguous(),
        group_size=group_size,
    )


def unpack_quantmla_block(
    block: PackedQuantMLABlock,
    *,
    unrotate: bool = False,
    h_mat: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ``PackedQuantMLABlock`` back to float32 ``(c_KV_rot_or_orig, k_pe)``."""
    t, half_d = block.c_packed.shape
    d_c = half_d * 2
    g = block.group_size
    lo = (block.c_packed & 0x0F).to(torch.int8) - 8
    hi = ((block.c_packed >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.empty((t, d_c), device=block.c_packed.device, dtype=torch.int8)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    c_rec = (
        q.view(t, d_c // g, g).to(torch.float32) * block.c_scale.to(torch.float32).unsqueeze(-1)
    ).view(t, d_c)
    if unrotate:
        if h_mat is None:
            h_mat = hadamard_matrix(d_c, device=c_rec.device, dtype=torch.float32)
        c_rec = c_rec @ h_mat.to(device=c_rec.device, dtype=torch.float32).T

    pe_rec = block.pe_int8.to(torch.float32) * block.pe_scale.to(torch.float32).unsqueeze(-1)
    return c_rec, pe_rec
