import torch
import pytest
import sys
import os

# 将项目根目录加入sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kernels.fused_softmax import fused_softmax


@pytest.mark.parametrize(
    "M, N",
    [
        (1823, 781),
        (2048, 2048),
        (4096, 8192),
    ],
)
def test_softmax_correctness(M, N):
    torch.manual_seed(0)
    x = torch.randn(M, N, device="cuda")

    # Run PyTorch Softmax
    y_torch = torch.softmax(x, axis=-1)

    # Run Triton Softmax
    y_triton = fused_softmax(x)

    # Compare
    torch.testing.assert_close(y_triton, y_torch, rtol=1e-5, atol=1e-5)
    print(f"Softmax M={M}, N={N} Correctness verified!")


if __name__ == "__main__":
    test_softmax_correctness(2048, 2048)
    print("All softmax tests passed!")
