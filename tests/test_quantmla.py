"""Unit tests for QuantMLA Dual-Path INT4/INT8 MLA latent packing."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from horizonkv.quantmla import (  # noqa: E402
    hadamard_matrix,
    pack_quantmla_block,
    unpack_quantmla_block,
)


def test_quantmla_compression_and_needle_recall() -> None:
    g = torch.Generator().manual_seed(2026)
    t, d_c, d_pe = 2048, 512, 64
    c_kv = torch.randn((t, d_c), generator=g)
    c_kv[:, ::25] *= 6.0  # outlier channels
    k_pe = torch.randn((t, d_pe), generator=g)

    needle_pos = 1337
    nc = F.normalize(torch.randn((d_c,), generator=g), dim=-1) * math.sqrt(d_c) * 1.4
    np_ = F.normalize(torch.randn((d_pe,), generator=g), dim=-1) * math.sqrt(d_pe) * 1.4
    c_kv[needle_pos] = nc
    k_pe[needle_pos] = np_

    h_mat = hadamard_matrix(d_c)
    blk = pack_quantmla_block(c_kv, k_pe, group_size=32, h_mat=h_mat)
    fp16_bytes = t * (d_c + d_pe) * 2
    assert fp16_bytes / blk.nbytes > 3.2

    c_rot_rec, pe_rec = unpack_quantmla_block(blk, unrotate=False)
    q_rot = nc.unsqueeze(0) @ h_mat
    scores = (q_rot @ c_rot_rec.T + np_.unsqueeze(0) @ pe_rec.T) / math.sqrt(float(d_c + d_pe))
    assert int(scores.argmax(dim=-1).item()) == needle_pos

    c_orig_rec, _ = unpack_quantmla_block(blk, unrotate=True, h_mat=h_mat)
    cos = float(F.cosine_similarity(c_kv[needle_pos : needle_pos + 1], c_orig_rec[needle_pos : needle_pos + 1]).item())
    assert cos > 0.99
