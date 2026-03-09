import pytest
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernels.fused_attention import fused_attention


@pytest.mark.parametrize(
    "Z, H, N_CTX, D_HEAD",
    [
        (1, 1, 1024, 64),
        (2, 4, 2048, 64),
    ],
)
def test_attention_correctness(Z, H, N_CTX, D_HEAD):
    torch.manual_seed(2026)
    q = torch.randn((Z, H, N_CTX, D_HEAD), dtype=torch.float16, device="cuda")
    k = torch.randn((Z, H, N_CTX, D_HEAD), dtype=torch.float16, device="cuda")
    v = torch.randn((Z, H, N_CTX, D_HEAD), dtype=torch.float16, device="cuda")
    sm_scale = D_HEAD**-0.5

    # PyTorch 原生实现 (自动融合或者逐个算子)
    out_torch = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, scale=sm_scale
    )

    # Triton 实现
    out_triton = fused_attention(q, k, v, sm_scale)

    # atol 设为 1e-2 是因为计算顺序改变导致的浮点截断误差
    torch.testing.assert_close(out_triton, out_torch, rtol=1e-2, atol=1e-2)
    print(f"Attention (Z={Z}, H={H}, SEQ={N_CTX}, D={D_HEAD}) Correctness verified!")


if __name__ == "__main__":
    test_attention_correctness(1, 1, 1024, 64)
    print("All attention tests passed!")
