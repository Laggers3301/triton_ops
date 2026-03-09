import pytest
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernels.matmul import triton_matmul


@pytest.mark.parametrize(
    "M, N, K",
    [
        (128, 128, 128),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
    ],
)
def test_matmul_correctness(M, N, K):
    torch.manual_seed(42)
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)

    # torch 实现
    c_torch = torch.matmul(a, b)

    # triton 实现
    c_triton = triton_matmul(a, b)

    # 验证正确性（fp16 在累加很多次时误差较大）
    torch.testing.assert_close(c_triton, c_torch, atol=1e-2, rtol=1e-2)
    print(f"Matmul M={M}, N={N}, K={K} Correctness verified!")


if __name__ == "__main__":
    test_matmul_correctness(1024, 1024, 1024)
    print("All matmul tests passed!")
