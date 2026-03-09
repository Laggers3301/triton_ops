import torch
import triton
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernels.fused_softmax import fused_softmax


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N"],  # x 轴名字（列数）
        x_vals=[128 * i for i in range(2, 32)],  # x 轴的变化范围
        line_arg="provider",  # 这个参数用于区分不同的曲线
        line_vals=["torch", "triton"],  # 用来比较的对象
        line_names=["PyTorch", "Triton"],  # 名字
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",  # y轴的含义
        plot_name="softmax-performance",  # 标题
        args={"M": 4096},  # 常量，固定矩阵有 4096 行
    )
)
def benchmark(M, N, provider):
    x = torch.randn(M, N, device="cuda", dtype=torch.float32)
    # quantiles 用来指定返回的中位数以及特定分位数的耗时
    quantiles = [0.5, 0.2, 0.8]
    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.softmax(x, axis=-1), quantiles=quantiles
        )
    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: fused_softmax(x), quantiles=quantiles
        )

    # 计算吞吐量 GB/s
    gbps = lambda ms: 2 * x.nelement() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    print("Running Softmax Benchmark...")
    benchmark.run(print_data=True, show_plots=False, save_path=".")
