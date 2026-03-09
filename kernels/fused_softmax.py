import triton
import triton.language as tl
import torch


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    # 行索引
    row_idx = tl.program_id(0)
    # 计算当前行的数据指针的起始位置
    row_start_ptr = input_ptr + row_idx * input_row_stride

    # 块索引
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets

    # 掩码以防止越界加载
    mask = col_offsets < n_cols

    # 将整行数据加载进SRAM
    row = tl.load(input_ptrs, mask=mask, other=-float("inf"))

    # Online Softmax / Safe Softmax:
    # 1. 减去最大值以保证数值稳定性
    row_minus_max = row - tl.max(row, axis=0)

    # 2. 计算分子 (exp)
    numerator = tl.exp(row_minus_max)

    # 3. 计算分母 (sum)
    denominator = tl.sum(numerator, axis=0)

    # 4. 得到softmax输出
    softmax_output = numerator / denominator

    # 存回显存 (HBM)
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)


def fused_softmax(x):
    n_rows, n_cols = x.shape
    # 确保 BLOCK_SIZE 是大于 n_cols 的下一个 2 的幂次
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Triton 限制当前算子的 block 数量上限（这主要是因为SRAM限制）
    # 对于简单的 Softmax，通常我们在 1D layout 上操作，BLOCK_SIZE 不应当过大。
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    # 分配输出内存
    y = torch.empty_like(x)

    # 配置 grid，每行交给一个程序的 instance 独立运算
    # 这里的 grid 函数接收一个字典，返回一个 tuple
    grid = lambda meta: (n_rows,)

    # 启动 Kernel
    softmax_kernel[grid](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_cols,
        num_warps=num_warps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y
