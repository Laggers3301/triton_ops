import torch
import triton
import triton.language as tl


@triton.jit
def _fused_attention_kernel(
    Q,
    K,
    V,
    sm_scale,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,
    stride_oz,
    stride_oh,
    stride_om,
    stride_ok,
    Z,
    H,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    # 初始化输出累加器为 0
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    # Q 的块指针
    q_offset = off_hz * stride_qh
    Q_block_ptr = tl.make_block_ptr(
        base=Q + q_offset,
        shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_qm, stride_qk),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_DMODEL),
        order=(1, 0),
    )

    # 块级别的最大值和分母累加器 (Online Softmax 的精髓)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    # 加载当前行的 Q 块
    q = tl.load(Q_block_ptr)

    # 循环遍历 K 和 V 的所有块
    for start_n in range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)

        # 加载 K 块
        k_offset = off_hz * stride_kh
        K_block_ptr = tl.make_block_ptr(
            base=K + k_offset,
            shape=(BLOCK_DMODEL, N_CTX),
            strides=(stride_kk, stride_kn),
            offsets=(0, start_n),
            block_shape=(BLOCK_DMODEL, BLOCK_N),
            order=(0, 1),
        )
        k = tl.load(K_block_ptr)

        # 加载 V 块
        v_offset = off_hz * stride_vh
        V_block_ptr = tl.make_block_ptr(
            base=V + v_offset,
            shape=(N_CTX, BLOCK_DMODEL),
            strides=(stride_vn, stride_vk),
            offsets=(start_n, 0),
            block_shape=(BLOCK_N, BLOCK_DMODEL),
            order=(1, 0),
        )
        v = tl.load(V_block_ptr)

        # 计算 QK^T
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, k)
        qk *= sm_scale

        # --- Online Softmax 逻辑 ---
        m_ij = tl.max(qk, 1)
        # 数值稳定的更新
        m_i_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])

        # 更新累加器和归一化项
        l_i_new = alpha * l_i + tl.sum(p, 1)

        # 必须先将 acc 缩放，再加上这一个 block 的结果
        # 注意: p 的 float32 被显式转换为与 v 相同的 dtype
        p_f16 = p.to(tl.float16)

        acc = acc * alpha[:, None]
        acc += tl.dot(p_f16, v)

        # 更新 m_i 和 l_i 供下一轮迭代使用
        l_i = l_i_new
        m_i = m_i_new

    # 将累加好的 acc 除以最终的归一化项（单 Pass 完成）
    acc = acc / l_i[:, None]

    # 将输出写回 HBM
    out_offset = off_hz * stride_oh
    O_block_ptr = tl.make_block_ptr(
        base=Out + out_offset,
        shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_om, stride_ok),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_DMODEL),
        order=(1, 0),
    )
    tl.store(O_block_ptr, acc.to(tl.float16))


def fused_attention(q, k, v, sm_scale):
    # q, k, v 的形状是 (batch, n_heads, seq_len, head_dim)
    Z, H, N_CTX, D_HEAD = q.shape
    out = torch.empty_like(q)

    BLOCK_M = 128
    BLOCK_N = 64

    grid = (triton.cdiv(N_CTX, BLOCK_M), Z * H, 1)

    _fused_attention_kernel[grid](
        q,
        k,
        v,
        sm_scale,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        Z,
        H,
        N_CTX,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_DMODEL=D_HEAD,
        num_warps=4,
        num_stages=2,
    )
    return out
