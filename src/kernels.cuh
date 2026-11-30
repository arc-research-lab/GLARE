#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

// ===========================================================================
// 1. Frame & Launch Configuration (Override via -DIMG_WIDTH=... if needed)
// ===========================================================================
#ifndef IMG_WIDTH
#define IMG_WIDTH 640
#endif

#ifndef IMG_HEIGHT
#define IMG_HEIGHT 480
#endif

constexpr int FRAME_SIZE    = IMG_WIDTH * IMG_HEIGHT;
constexpr int BLOCK         = 256;
constexpr int WARPS         = BLOCK / 32;
constexpr int PIXEL_BLOCKS  = (FRAME_SIZE + BLOCK - 1) / BLOCK;
constexpr int REDUCE_BLOCKS = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int OTSU_NBINS    = 256;

#define CUDA_CHECK_LAUNCH()                                                     \
    do {                                                                        \
        cudaError_t err__ = cudaGetLastError();                                 \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err__));                                 \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// ===========================================================================
// 2. Device Scratch Workspace (Allocated once per run_pipeline)
// ===========================================================================
struct Workspace {
    float*   pass_a      = nullptr;
    float*   pass_b      = nullptr;
    int*     labels      = nullptr;
    float*   part_lo     = nullptr;
    float*   part_hi     = nullptr;
    int*     part_cnt    = nullptr;
    float*   otsu_minmax = nullptr;
    int*     otsu_hist   = nullptr;

    void allocate() {
        cudaMalloc(&pass_a,      FRAME_SIZE * sizeof(float));
        cudaMalloc(&pass_b,      FRAME_SIZE * sizeof(float));
        cudaMalloc(&labels,      FRAME_SIZE * sizeof(int));
        cudaMalloc(&part_lo,     REDUCE_BLOCKS * sizeof(float));
        cudaMalloc(&part_hi,     REDUCE_BLOCKS * sizeof(float));
        cudaMalloc(&part_cnt,    REDUCE_BLOCKS * sizeof(int));
        cudaMalloc(&otsu_minmax, 2 * sizeof(float));
        cudaMalloc(&otsu_hist,   OTSU_NBINS * sizeof(int));
    }

    void free() {
        cudaFree(pass_a);
        cudaFree(pass_b);
        cudaFree(labels);
        cudaFree(part_lo);
        cudaFree(part_hi);
        cudaFree(part_cnt);
        cudaFree(otsu_minmax);
        cudaFree(otsu_hist);
    }
};

// ===========================================================================
// 3. Device Helpers (Must appear before __global__ kernels)
// ===========================================================================
__device__ __forceinline__ int pixel_index() { return blockIdx.x * BLOCK + threadIdx.x; }

__device__ __forceinline__ float pos_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ bool is_nan(float x) { return x != x; }

__device__ __forceinline__ float nan_min(float a, float b) {
    if (is_nan(a)) return a;
    if (is_nan(b)) return b;
    return b < a ? b : a;
}

__device__ __forceinline__ float nan_max(float a, float b) {
    if (is_nan(a)) return a;
    if (is_nan(b)) return b;
    return b > a ? b : a;
}

__device__ __forceinline__ float numpy_maximum(float a, float b) {
    return (a >= b || is_nan(a)) ? a : b;
}

__device__ __forceinline__ float warp_value(const float* frame, const int* src, int p) {
    const int s = src[p];
    return s >= 0 ? frame[s] : 0.0f;
}

__device__ __forceinline__ int reflect_index(int ix, int n) {
    if (ix < 0) ix = -1 - ix;
    ix %= 2 * n;
    const int m = 2 * n - 1 - ix;
    return ix < m ? ix : m;
}

__device__ __forceinline__ float correlate_axis0(const float* in, int r, int c, const float* w, int taps) {
    const int radius = taps / 2;
    float sum = 0.0f;
    for (int k = 0; k < taps; ++k) {
        const float wk = w[k];
        if (wk == 0.0f) continue;
        sum = __fmaf_rn(in[reflect_index(r - radius + k, IMG_HEIGHT) * IMG_WIDTH + c], wk, sum);
    }
    return sum;
}

__device__ __forceinline__ float correlate_axis1(const float* in, int r, int c, const float* w, int taps) {
    const int radius = taps / 2;
    const float* row = in + r * IMG_WIDTH;
    float sum = 0.0f;
    for (int k = 0; k < taps; ++k) {
        const float wk = w[k];
        if (wk == 0.0f) continue;
        sum = __fmaf_rn(row[reflect_index(c - radius + k, IMG_WIDTH)], wk, sum);
    }
    return sum;
}

__device__ __forceinline__ float hist_edge(int k, float first, float last) {
    const double start = static_cast<double>(first);
    const double stop = static_cast<double>(last);
    if (k == OTSU_NBINS) return static_cast<float>(stop);
    const double step = __ddiv_rn(__dsub_rn(stop, start), static_cast<double>(OTSU_NBINS));
    double v;
    if (step == 0.0) {
        v = __dadd_rn(__ddiv_rn(__dmul_rn(static_cast<double>(k), __dsub_rn(stop, start)),
                                static_cast<double>(OTSU_NBINS)),
                      start);
    } else {
        v = __fma_rn(static_cast<double>(k), step, start);
    }
    return static_cast<float>(v);
}

__device__ __forceinline__ int hist_bin(float x, const float* edges) {
    int high = OTSU_NBINS;
    int low = 0;
    while (high - low > 1) {
        const int mid = (high + low) / 2;
        if (edges[mid] <= x) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return low;
}

__device__ __forceinline__ bool argmax_prefers(const float* v, int a, int b) {
    if (b < 0) return false;
    if (a < 0) return true;
    const float va = v[a], vb = v[b];
    if (is_nan(va)) return is_nan(vb) && b < a;
    if (is_nan(vb)) return true;
    if (vb > va) return true;
    return vb == va && b < a;
}

__device__ __forceinline__ int uf_find(const volatile int* L, int x) {
    int parent = L[x];
    while (parent != x) {
        x = parent;
        parent = L[x];
    }
    return x;
}

__device__ __forceinline__ void uf_union(int* L, int a, int b) {
    bool done;
    do {
        a = uf_find(L, a);
        b = uf_find(L, b);
        if (a < b) {
            const int old = atomicMin(&L[b], a);
            done = (old == b);
            b = old;
        } else if (b < a) {
            const int old = atomicMin(&L[a], b);
            done = (old == a);
            a = old;
        } else {
            done = true;
        }
    } while (!done);
}

// ===========================================================================
// 4. Connected Components (label) Kernels
// ===========================================================================
__global__ void label_init_kernel(const int* fg, int* L, int* count) {
    const int p = pixel_index();
    if (p == 0) *count = 0;
    if (p < FRAME_SIZE) L[p] = fg[p] != 0 ? p : -1;
}

__global__ void label_merge_kernel(const int* fg, int* L) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE || fg[p] == 0) return;
    const int r = p / IMG_WIDTH, c = p - r * IMG_WIDTH;
    if (c > 0 && fg[p - 1] != 0) uf_union(L, p, p - 1);
    if (r > 0 && fg[p - IMG_WIDTH] != 0) uf_union(L, p, p - IMG_WIDTH);
}

__global__ void label_count_kernel(const int* fg, int* L, int* count) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE || fg[p] == 0) return;
    const int root = uf_find(L, p);
    L[p] = root;
    if (root == p) atomicAdd(count, 1);
}

// ===========================================================================
// 5. Per-Pixel & Filter Kernels
// ===========================================================================
__global__ void fill_kernel(float* a, float value) {
    const int p = pixel_index();
    if (p < FRAME_SIZE) a[p] = value;
}

__global__ void build_warp_kernel(const int64_t* y_trans, const int64_t* x_trans, int* src) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    const int64_t y = y_trans[p], x = x_trans[p];
    const bool valid = (y >= 0) && (y < IMG_HEIGHT) && (x >= 0) && (x < IMG_WIDTH);
    src[p] = valid ? static_cast<int>(y * IMG_WIDTH + x) : -1;
}

// Computes (y_trans, x_trans) pixel coordinates from a 3x3 inverse perspective matrix
__global__ void perspective_coords_kernel(const float* __restrict__ inv_m,
                                          int64_t* y_trans, int64_t* x_trans) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;

    const int i = p / IMG_WIDTH;
    const int j = p - i * IMG_WIDTH;

    const float x_num = inv_m[0] * j + inv_m[1] * i + inv_m[2];
    const float y_num = inv_m[3] * j + inv_m[4] * i + inv_m[5];
    const float z_num = inv_m[6] * j + inv_m[7] * i + inv_m[8];

    x_trans[p] = static_cast<int64_t>(floorf((x_num / z_num) + 0.5f));
    y_trans[p] = static_cast<int64_t>(floorf((y_num / z_num) + 0.5f));
}

__global__ void layer_roi_kernel(const float* warped, uint8_t* roi) {
    const int p = pixel_index();
    if (p < FRAME_SIZE) roi[p] = warped[p] > 1.0f ? 1 : 0;
}

__global__ void warp_kernel(const float* in, const int* src, float* out) {
    const int p = pixel_index();
    if (p < FRAME_SIZE) out[p] = warp_value(in, src, p);
}

__global__ void gaussian_axis0_kernel(const float* __restrict__ in, const float* wa, const float* wb, int taps,
                                      float* out_a, float* out_b) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    const int r = p / IMG_WIDTH, c = p - r * IMG_WIDTH;
    out_a[p] = correlate_axis0(in, r, c, wa, taps);
    out_b[p] = correlate_axis0(in, r, c, wb, taps);
}

__global__ void laplace_axis1_kernel(const float* __restrict__ v_o2, const float* __restrict__ v_o0,
                                     const float* w_o0, const float* w_o2, int taps, float* out) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    const int r = p / IMG_WIDTH, c = p - r * IMG_WIDTH;
    const float d2_axis0 = correlate_axis1(v_o2, r, c, w_o0, taps);
    const float d2_axis1 = correlate_axis1(v_o0, r, c, w_o2, taps);
    out[p] = __fadd_rn(d2_axis0, d2_axis1);
}

__global__ void gradient_magnitude_axis1_kernel(const float* __restrict__ v_o1, const float* __restrict__ v_o0,
                                                const float* w_o0, const float* w_o1, int taps, float* out) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    const int r = p / IMG_WIDTH, c = p - r * IMG_WIDTH;
    const float g0 = correlate_axis1(v_o1, r, c, w_o0, taps);
    const float g1 = correlate_axis1(v_o0, r, c, w_o1, taps);
    out[p] = __fsqrt_rn(__fadd_rn(__fmul_rn(g0, g0), __fmul_rn(g1, g1)));
}

// ===========================================================================
// 6. Generic DSL Pointwise, Compare, Where, and Digitize Kernels
// ===========================================================================
enum CompareOp   { CMP_GT, CMP_GE, CMP_LT, CMP_LE, CMP_EQ, CMP_NE };

enum PointwiseOp { OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MAX, OP_MIN, OP_OR, OP_AND, OP_XOR };

__global__ void pointwise_kernel(const float* a, int stride_a, const float* b, int stride_b,
                                 float* out, PointwiseOp op) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    const float va = a[p * stride_a];
    const float vb = b[p * stride_b];
    switch (op) {
        case OP_ADD: out[p] = __fadd_rn(va, vb); break;
        case OP_SUB: out[p] = __fsub_rn(va, vb); break;
        case OP_MUL: out[p] = __fmul_rn(va, vb); break;
        case OP_DIV: out[p] = __fdiv_rn(va, vb); break;
        case OP_MAX: out[p] = numpy_maximum(va, vb); break;
        case OP_MIN: out[p] = nan_min(va, vb); break;
        case OP_OR:  out[p] = (va != 0.0f || vb != 0.0f) ? 1.0f : 0.0f; break;
        case OP_AND: out[p] = (va != 0.0f && vb != 0.0f) ? 1.0f : 0.0f; break;
        case OP_XOR: out[p] = static_cast<float>(static_cast<int>(va) ^ static_cast<int>(vb)); break;
    }
}

__global__ void compare_kernel(const float* a, int stride_a, const float* b, int stride_b,
                               float* out, CompareOp op) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    const float va = a[p * stride_a];
    const float vb = b[p * stride_b];
    bool res = false;
    switch (op) {
        case CMP_GT: res = va >  vb; break;
        case CMP_GE: res = va >= vb; break;
        case CMP_LT: res = va <  vb; break;
        case CMP_LE: res = va <= vb; break;
        case CMP_EQ: res = va == vb; break;
        case CMP_NE: res = va != vb; break;
    }
    out[p] = res ? 1.0f : 0.0f;
}

__global__ void where_kernel(const float* cond, const float* x, int stride_x,
                             const float* y, int stride_y, float* out) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    out[p] = (cond[p] != 0.0f) ? x[p * stride_x] : y[p * stride_y];
}

__global__ void digitize_kernel(const float* src, const float* threshold, float* out) {
    const int p = pixel_index();
    if (p >= FRAME_SIZE) return;
    out[p] = (src[p] >= threshold[0]) ? 1.0f : 0.0f;
}

// ===========================================================================
// 7. Reductions & Otsu Threshold Kernels
// ===========================================================================
__device__ __forceinline__ void block_reduce_minmax(float& lo, float& hi, int& cnt) {
    __shared__ float s_lo[WARPS], s_hi[WARPS];
    __shared__ int s_cnt[WARPS];
    for (int off = 16; off > 0; off >>= 1) {
        lo = nan_min(lo, __shfl_down_sync(FULL_MASK, lo, off));
        hi = nan_max(hi, __shfl_down_sync(FULL_MASK, hi, off));
        cnt += __shfl_down_sync(FULL_MASK, cnt, off);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_lo[warp] = lo;
        s_hi[warp] = hi;
        s_cnt[warp] = cnt;
    }
    __syncthreads();
    if (warp == 0) {
        lo = lane < WARPS ? s_lo[lane] : pos_inf();
        hi = lane < WARPS ? s_hi[lane] : -pos_inf();
        cnt = lane < WARPS ? s_cnt[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            lo = nan_min(lo, __shfl_down_sync(FULL_MASK, lo, off));
            hi = nan_max(hi, __shfl_down_sync(FULL_MASK, hi, off));
            cnt += __shfl_down_sync(FULL_MASK, cnt, off);
        }
    }
}

__global__ void minmax_partial_kernel(const float* __restrict__ x, const uint8_t* __restrict__ mask, float* part_lo,
                                      float* part_hi, int* part_cnt) {
    float lo = pos_inf(), hi = -pos_inf();
    int cnt = 0;
    for (int p = blockIdx.x * BLOCK + threadIdx.x; p < FRAME_SIZE; p += gridDim.x * BLOCK) {
        if (mask != nullptr && mask[p] == 0) continue;
        const float v = x[p];
        lo = nan_min(lo, v);
        hi = nan_max(hi, v);
        ++cnt;
    }
    block_reduce_minmax(lo, hi, cnt);
    if (threadIdx.x == 0) {
        part_lo[blockIdx.x] = lo;
        part_hi[blockIdx.x] = hi;
        part_cnt[blockIdx.x] = cnt;
    }
}

__global__ void minmax_final_kernel(const float* part_lo, const float* part_hi, const int* part_cnt,
                                    float* minmax, int* count, int* hist_to_zero) {
    float lo = pos_inf(), hi = -pos_inf();
    int cnt = 0;
    for (int i = threadIdx.x; i < REDUCE_BLOCKS; i += BLOCK) {
        lo = nan_min(lo, part_lo[i]);
        hi = nan_max(hi, part_hi[i]);
        cnt += part_cnt[i];
    }
    block_reduce_minmax(lo, hi, cnt);
    if (threadIdx.x == 0) {
        minmax[0] = lo;
        minmax[1] = hi;
        if (count != nullptr) *count = cnt;
    }
    if (hist_to_zero != nullptr) hist_to_zero[threadIdx.x] = 0;
}

__global__ void histogram_kernel(const float* __restrict__ x, const float* minmax, int* hist) {
    __shared__ int s_hist[OTSU_NBINS];
    __shared__ float s_edges[OTSU_NBINS + 1];
    const float first = minmax[0], last = minmax[1];
    if (!(first < last)) return;
    const int t = threadIdx.x;
    s_hist[t] = 0;
    s_edges[t] = hist_edge(t, first, last);
    if (t == 0) s_edges[OTSU_NBINS] = hist_edge(OTSU_NBINS, first, last);
    __syncthreads();
    for (int p = blockIdx.x * BLOCK + t; p < FRAME_SIZE; p += gridDim.x * BLOCK) {
        const float v = x[p];
        if (v < s_edges[0] || s_edges[OTSU_NBINS] < v) continue;
        atomicAdd(&s_hist[hist_bin(v, s_edges)], 1);
    }
    __syncthreads();
    if (s_hist[t] != 0) atomicAdd(&hist[t], s_hist[t]);
}

__global__ void otsu_finalize_kernel(const int* hist, const float* minmax, const float* image, float* threshold) {
    __shared__ float s_edges[OTSU_NBINS + 1];
    __shared__ float s_centers[OTSU_NBINS], s_cb[OTSU_NBINS], s_cs1[OTSU_NBINS], s_cs2[OTSU_NBINS],
        s_var[OTSU_NBINS];
    __shared__ float s_counts[OTSU_NBINS], s_w1[OTSU_NBINS], s_w2[OTSU_NBINS];
    __shared__ int s_best[OTSU_NBINS];
    const int t = threadIdx.x;
    const float first = minmax[0], last = minmax[1];
    if (!(first < last)) {
        if (t == 0) *threshold = image[0];
        return;
    }
    s_edges[t] = hist_edge(t, first, last);
    if (t == 0) s_edges[OTSU_NBINS] = hist_edge(OTSU_NBINS, first, last);
    s_counts[t] = static_cast<float>(hist[t]);
    __syncthreads();
    s_centers[t] = __fdiv_rn(__fadd_rn(s_edges[t], s_edges[t + 1]), 2.0f);
    s_cb[t] = __fmul_rn(s_counts[t], s_centers[t]);
    __syncthreads();
    if (t == 0) {
        float w = s_counts[0], s = s_cb[0];
        s_w1[0] = w;
        s_cs1[0] = s;
        for (int k = 1; k < OTSU_NBINS; ++k) {
            w = __fadd_rn(w, s_counts[k]);
            s = __fadd_rn(s, s_cb[k]);
            s_w1[k] = w;
            s_cs1[k] = s;
        }
    } else if (t == 32) {
        float w = s_counts[OTSU_NBINS - 1], s = s_cb[OTSU_NBINS - 1];
        s_w2[OTSU_NBINS - 1] = w;
        s_cs2[OTSU_NBINS - 1] = s;
        for (int k = OTSU_NBINS - 2; k >= 0; --k) {
            w = __fadd_rn(w, s_counts[k]);
            s = __fadd_rn(s, s_cb[k]);
            s_w2[k] = w;
            s_cs2[k] = s;
        }
    }
    __syncthreads();
    if (t < OTSU_NBINS - 1) {
        const float mean1 = __fdiv_rn(s_cs1[t], s_w1[t]);
        const float mean2 = __fdiv_rn(s_cs2[t + 1], s_w2[t + 1]);
        const float d = __fsub_rn(mean1, mean2);
        s_var[t] = __fmul_rn(__fmul_rn(s_w1[t], s_w2[t + 1]), __fmul_rn(d, d));
    }
    s_best[t] = t < OTSU_NBINS - 1 ? t : -1;
    __syncthreads();
    for (int stride = OTSU_NBINS / 2; stride > 0; stride >>= 1) {
        if (t < stride && argmax_prefers(s_var, s_best[t], s_best[t + stride])) s_best[t] = s_best[t + stride];
        __syncthreads();
    }
    if (t == 0) *threshold = s_centers[s_best[0]];
}

// ===========================================================================
// 8. Host Inline Wrappers (Called by your DSL's generated run_pipeline)
// ===========================================================================

__global__ void float_to_int_mask_kernel(const float* src, int* dst) {
    const int p = pixel_index();
    if (p < FRAME_SIZE) dst[p] = (src[p] != 0.0f) ? 1 : 0;
}

__global__ void int_to_float_scalar_kernel(const int* src, float* dst) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = static_cast<float>(*src);
}

inline void label(const int* fg, Workspace& ws, int* count) {
    label_init_kernel<<<PIXEL_BLOCKS, BLOCK>>>(fg, ws.labels, count);
    label_merge_kernel<<<PIXEL_BLOCKS, BLOCK>>>(fg, ws.labels);
    label_count_kernel<<<PIXEL_BLOCKS, BLOCK>>>(fg, ws.labels, count);
    CUDA_CHECK_LAUNCH();
}

inline void fill(float* a, float value) {
    fill_kernel<<<PIXEL_BLOCKS, BLOCK>>>(a, value);
    CUDA_CHECK_LAUNCH();
}

inline void gaussian_laplace(const float* in, const float* w_o0, const float* w_o2, int taps,
                             Workspace& ws, float* out) {
    gaussian_axis0_kernel<<<PIXEL_BLOCKS, BLOCK>>>(in, w_o2, w_o0, taps, ws.pass_a, ws.pass_b);
    laplace_axis1_kernel<<<PIXEL_BLOCKS, BLOCK>>>(ws.pass_a, ws.pass_b, w_o0, w_o2, taps, out);
    CUDA_CHECK_LAUNCH();
}

inline void gaussian_gradient_magnitude(const float* in, const float* w_o0, const float* w_o1, int taps,
                                        Workspace& ws, float* out) {
    gaussian_axis0_kernel<<<PIXEL_BLOCKS, BLOCK>>>(in, w_o1, w_o0, taps, ws.pass_a, ws.pass_b);
    gradient_magnitude_axis1_kernel<<<PIXEL_BLOCKS, BLOCK>>>(ws.pass_a, ws.pass_b, w_o0, w_o1, taps, out);
    CUDA_CHECK_LAUNCH();
}

inline void minmax(const float* x, const uint8_t* mask, Workspace& ws, float* minmax_out, int* count_out) {
    minmax_partial_kernel<<<REDUCE_BLOCKS, BLOCK>>>(x, mask, ws.part_lo, ws.part_hi, ws.part_cnt);
    minmax_final_kernel<<<1, BLOCK>>>(ws.part_lo, ws.part_hi, ws.part_cnt, minmax_out, count_out, nullptr);
    CUDA_CHECK_LAUNCH();
}

inline void otsu_threshold(const float* image, Workspace& ws, float* threshold) {
    minmax_partial_kernel<<<REDUCE_BLOCKS, BLOCK>>>(image, nullptr, ws.part_lo, ws.part_hi, ws.part_cnt);
    minmax_final_kernel<<<1, BLOCK>>>(ws.part_lo, ws.part_hi, ws.part_cnt, ws.otsu_minmax, nullptr, ws.otsu_hist);
    histogram_kernel<<<REDUCE_BLOCKS, BLOCK>>>(image, ws.otsu_minmax, ws.otsu_hist);
    otsu_finalize_kernel<<<1, OTSU_NBINS>>>(ws.otsu_hist, ws.otsu_minmax, image, threshold);
    CUDA_CHECK_LAUNCH();
}