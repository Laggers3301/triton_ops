# Triton-Custom-Ops: 高性能 GPU 自定义算子库

针对大模型推理阶段的 Memory-Bound (访存瓶颈) 与 Kernel Launch Overhead (内核启动开销)，本项目基于 OpenAI Triton 从零实现了核心 Transformer 计算原语，深度对标 cuBLAS 和 PyTorch 原生算子表现。

## 🌟 核心成果

- **Fused Softmax**: 实现 Online Softmax 优化，将多次内存读写降为单次。在 4K 序列下内存带宽利用率达 **338 GB/s** (PyTorch 原生 ~230 GB/s)。
- **Fused Attention (FlashAttention)**: 实现了全融合前向内核。在本地 RTX 5060 上取得 **33.1 TFLOPS** 吞吐，较原生 SDPA 性能翻倍。
- **Optimized GEMM**: 引入 L2 Cache Grouping (Swizzling) 策略，有效抑制 TLB Miss，fp16 算力稳定在 **34.3 TFLOPS**。

## 🏗️ 项目结构

```text
triton_ops/
├── README.md               # 本文件
├── requirements.txt        # 依赖配置 (triton, torch等)
├── kernels/                # Triton Kernel 核心代码
│   ├── __init__.py
│   ├── fused_softmax.py    # Fused Softmax: Online Softmax 实现
│   ├── fused_attention.py  # Fused Attention: FlashAttention 前向内核
│   └── matmul.py           # Block-wise GEMM: 带 L2 Cache 优化的矩阵乘
├── benchmarks/             # 性能基准测试脚本
│   ├── bench_softmax.py    # Softmax 吞吐量对比测试
│   ├── bench_attention.py  # Attention TFLOPS 对比测试
│   └── bench_matmul.py     # GEMM 性能对比测试
└── tests/                  # 数值正确性验证
    └── test_correctness.py # 算子精度对比 (vs PyTorch)
```

## 🛠️ 底层优化技术

- **Tiling (分块)**: 显式管理 SRAM 与 HBM 的数据分块，适配 GPU 显存层次结构。
- **Kernel Fusion (内核融合)**: 深度融合算子路径，减少中间变量在 HBM 中的写回开销。
- **Online Softmax**: 实时维护 Running Max 和 Running Sum，实现单趟访存下的数值稳定。
- **Cache Swizzling**: 在矩阵乘法中重新排列 Block 执行顺序，提升 L2 Cache 命中率。

## 📊 性能验证

运行基准测试查看性能曲线：
```bash
python benchmarks/bench_attention.py
```

## 🚀 硬件要求
- NVIDIA GPU (建议 RTX 30 系列及以上)
- CUDA 12.x
- Triton-Windows (针对 Windows 环境已做适配)
