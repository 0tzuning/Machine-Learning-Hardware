import os
import tvm
from tvm import te
from tvm.contrib import nvcc


##### Baseline - 1D convolution on CPU #####
# def make_conv1d_cpu_scheduler(M, N):
#     A = te.placeholder((M,), name="A")
#     W = te.placeholder((N,), name="W")

#     k = te.reduce_axis((0, M + N - 1), "k")
#     B = te.compute(
#         (M + N - 1,),
#         lambda n: te.sum(tvm.tir.if_then_else(
#             tvm.tir.any(k < 0, k >= M, n - k < 0, n - k >= N),
#             tvm.tir.const(0.0, "float32"),
#             A[k] * W[n - k]), axis=k),
#         name="B",
#     )

#     s = te.create_schedule(B.op)

#     return s, A, W, B





##### Optimized - 1D convolution on CPU #####
def make_conv1d_gpu_scheduler(M, N):
    A = te.placeholder((M,), name="A")
    W = te.placeholder((N,), name="W")

    k = te.reduce_axis((0, M + N - 1), "k")
    B = te.compute(
        (M + N - 1,),
        lambda n: te.sum(tvm.tir.if_then_else(
            tvm.tir.any(k < 0, k >= M, n - k < 0, n - k >= N),
            tvm.tir.const(0.0, "float32"),
            A[k] * W[n - k]), axis=k),
        name="B",
    )

    s = te.create_schedule(B.op)

    # Tiling
    bx, tx = s[B].split(B.op.axis[0], factor=512)
    tx, vx = s[B].split(tx, factor=16)

    # Loop unrolling and vectorization
    s[B].unroll(vx)
    s[B].vectorize(tx)

    # Thread mapping
    s[B].bind(bx, te.thread_axis("blockIdx.x"))
    s[B].bind(tx, te.thread_axis("threadIdx.x"))

    return s, A, W, B




##### Baseline - 1D convolution on GPU #####

# def make_conv1d_gpu_scheduler(M, N):
#     A = te.placeholder((M,), name="A")
#     W = te.placeholder((N,), name="W")

#     k = te.reduce_axis((0, M + N - 1), "k")
#     B = te.compute(
#         (M + N - 1,),
#         lambda n: te.sum(tvm.tir.if_then_else(
#             tvm.tir.any(k < 0, k >= M, n - k < 0, n - k >= N),
#             tvm.tir.const(0.0, "float32"),
#             A[k] * W[n - k]), axis=k),
#         name="B",
#     )

#     s = te.create_schedule(B.op)
#     bx, tx = s[B].split(B.op.axis[0], factor=512)
#     s[B].bind(bx, te.thread_axis("blockIdx.x"))
#     s[B].bind(tx, te.thread_axis("threadIdx.x"))

#     return s, A, W, B




##### Optimized - 1D convolution on GPU #####
def make_conv1d_gpu_scheduler(M, N):
    A = te.placeholder((M,), name="A")
    W = te.placeholder((N,), name="W")

    k = te.reduce_axis((0, M + N - 1), "k")
    B = te.compute(
        (M + N - 1,),
        lambda n: te.sum(tvm.tir.if_then_else(
            tvm.tir.any(k < 0, k >= M, n - k < 0, n - k >= N),
            tvm.tir.const(0.0, "float32"),
            A[k] * W[n - k]), axis=k),
        name="B",
    )

    s = te.create_schedule(B.op)
    # Tile the computation to improve cache locality
    bx, tx = s[B].split(B.op.axis[0], factor=32)
    vx, tx = s[B].split(tx, factor=4)
    # Bind the tiling to GPU blocks and threads
    s[B].bind(bx, te.thread_axis("blockIdx.x"))
    s[B].bind(vx, te.thread_axis("vthread"))
    s[B].bind(tx, te.thread_axis("threadIdx.x"))
    # Unroll small loops and vectorize
    s[B].unroll(vx)
    s[B].vectorize(tx)

    return s, A, W, B





##### Baseline Gemm GPU #####
# def make_gemm_gpu_scheduler(M, K, N):
#     A = te.placeholder((M, K), name="A")
#     B = te.placeholder((K, N), name="B")

#     # TVM Matrix Multiplication using TE
#     k = te.reduce_axis((0, K), "k")
#     A = te.placeholder((M, K), name="A")
#     B = te.placeholder((K, N), name="B")
#     C = te.compute((M, N), lambda x, y: te.sum(A[x, k] * B[k, y], axis=k), name="C")
#     # Default schedule
#     s = te.create_schedule(C.op)

#     # the i-th block is indexed by blockIdx.x.
#     # the number of threads in each block is blockDim.x
#     # and the i-th thread within a block is indexed by threadIdx.x
#     # overall index of a thread can be calculated as
#     # 𝑖=blockIdx.x×blockDim.x+threadIdx.x
#     block_x = te.thread_axis("blockIdx.y")
#     block_y = te.thread_axis("blockIdx.x")

#     x, y = s[C].op.axis
#     (k,) = s[C].op.reduce_axis
#     s[C].bind(y, block_y)
#     s[C].bind(x, block_x)

#     return s, A, B, C




##### Optimized Gemm GPU  #####
def make_gemm_gpu_scheduler(M, K, N):
    A = te.placeholder((M, K), name="A")
    B = te.placeholder((K, N), name="B")
    k = te.reduce_axis((0, K), "k")
    C = te.compute((M, N), lambda x, y: te.sum(A[x, k] * B[k, y], axis=k), name="C")

    s = te.create_schedule(C.op)
    x, y = s[C].op.axis
    bx, tx = s[C].split(x, factor=32)
    by, ty = s[C].split(y, factor=32)
    s[C].reorder(bx, by, tx, ty, k)
    s[C].bind(bx, te.thread_axis("blockIdx.x"))
    s[C].bind(by, te.thread_axis("blockIdx.y"))
    s[C].bind(tx, te.thread_axis("threadIdx.x"))
    s[C].bind(ty, te.thread_axis("threadIdx.y"))
    s[C].vectorize(ty)
    s[C].unroll(k)

    return s, A, B, C





##### Baseline 2D Depthwise Separable Convolution on GPU #####
# def make_dwsp_conv2d_gpu_scheduler(B, C, H, W, K):
#     assert K % 2 == 1
#     pad = K // 2 

#     inp = te.placeholder((B, C, H, W), name="input")
#     ker = te.placeholder((C, 1, K, K), name="kernel")

#     rc = te.reduce_axis((0, C), name="rc")
#     ry = te.reduce_axis((0, K), name="ry")
#     rx = te.reduce_axis((0, K), name="rx")

#     output = te.compute(
#         (B, C, H, W),
#         lambda b, c, h, w: te.sum(
#             inp[b, c, h + ry - pad, w + rx - pad] * ker[c, 0, ry, rx],
#             axis=[ry, rx]
#         ),
#         name="output"
#     )

#     s = te.create_schedule(output.op)
#     block_x = te.thread_axis("blockIdx.x")
#     thread_x = te.thread_axis("threadIdx.x")

#     b, c, h, w = s[output].op.axis
#     s[output].bind(b, block_x)
#     s[output].bind(w, thread_x)

#     return s, inp, ker, output


##### Optimized 2D Depthwise Separable Convolution on GPU #####

def make_dwsp_conv2d_gpu_scheduler(B, C, H, W, K):
    assert K % 2 == 1 
    pad = K // 2 

    inp = te.placeholder((B, C, H, W), name="input")
    ker = te.placeholder((C, 1, K, K), name="kernel")

    rc = te.reduce_axis((0, C), name="rc")
    ry = te.reduce_axis((0, K), name="ry")
    rx = te.reduce_axis((0, K), name="rx")

    output = te.compute(
        (B, C, H, W),
        lambda b, c, h, w: te.sum(
            inp[b, c, h + ry - pad, w + rx - pad] * ker[c, 0, ry, rx],
            axis=[rc, ry, rx]
        ),
        name="output"
    )

    s = te.create_schedule(output.op)
    tile_x, tile_y = 8, 8
    b, c, h, w = s[output].op.axis
    ho, wo, hi, wi = s[output].tile(h, w, tile_y, tile_x)
    block_x = te.thread_axis("blockIdx.x")
    block_y = te.thread_axis("blockIdx.y")
    thread_x = te.thread_axis("threadIdx.x")
    thread_y = te.thread_axis("threadIdx.y")

    s[output].bind(ho, block_y)
    s[output].bind(wo, block_x)
    s[output].bind(hi, thread_y)
    s[output].bind(wi, thread_x)

    shared_inp = s.cache_read(inp, "shared", [output])
    shared_ker = s.cache_read(ker, "shared", [output])

    s[output].reorder(b, c, ho, wo, hi, wi, ry, rx)
    s[shared_inp].compute_at(s[output], wo)
    s[shared_ker].compute_at(s[output], wo)

    return s, inp, ker, output

