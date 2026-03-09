import torch
import triton
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernels.fused_attention import fused_attention


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N_CTX"],  # 沿 seq_len 方向绘制性能曲线
        x_vals=[2**i for i in range(10, 15)],  # seq_len: 1024 to 16384
        line_arg="provider",
        line_vals=["torch", "triton"],
        line_names=["PyTorch", "Triton (FlashAttention)"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="TFLOPS",
        plot_name="fused-attention-performance",
        args={
            "H": 16,
            "BATCH": 1,
            "D_HEAD": 64,
        },  # 固定 1个 batch，16个 head，head_dim 为 64
    )
)
def benchmark(BATCH, H, N_CTX, D_HEAD, provider):
    q = torch.randn(
        (BATCH, H, N_CTX, D_HEAD),
        dtype=torch.float16,
        device="cuda",
        requires_grad=True,
    )
    k = torch.randn(
        (BATCH, H, N_CTX, D_HEAD),
        dtype=torch.float16,
        device="cuda",
        requires_grad=True,
    )
    v = torch.randn(
        (BATCH, H, N_CTX, D_HEAD),
        dtype=torch.float16,
        device="cuda",
        requires_grad=True,
    )
    sm_scale = D_HEAD**-0.5

    quantiles = [0.5, 0.2, 0.8]
    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.nn.functional.scaled_dot_product_attention(
                q, k, v, scale=sm_scale
            ),
            quantiles=quantiles,
        )
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: fused_attention(q, k, v, sm_scale), quantiles=quantiles
        )

    # 简化的注意力的浮点计算次数（由于是 causal mask 模型的话有所不同，这里假设没有 mask）
    # FWD TFLOPS: (4 * seq_len^2 * head_dim * batch * num_heads)
    flops_per_matmul = 2.0 * BATCH * H * N_CTX * N_CTX * D_HEAD
    total_flops = 2 * flops_per_matmul

    def tflops(ms):
        return total_flops / (ms * 1e-3) / 1e12

    return tflops(ms), tflops(max_ms), tflops(min_ms)


if __name__ == "__main__":
    print("Running Fused Attention Benchmark...")
    benchmark.run(print_data=True, show_plots=False, save_path=".")
