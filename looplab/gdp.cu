// One warp owns a single row of a 32 x 64 state. The low and high
// halves are paired before the same descending shuffle tree as ATen.
// Use separate round-to-nearest operations, including the update itself.
__device__ __forceinline__ float dot64(float2 s, float2 k) {
    float v = __fadd_rn(__fmul_rn(s.x, k.x), __fmul_rn(s.y, k.y));
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1)
        v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, i));
    // ATen's sum starts with +0, including for an all-negative-zero input.
    return __fadd_rn(0.f, __shfl_sync(0xffffffff, v, 0));
}

__device__ __forceinline__ float2 scale(float2 x, float a) {
    return make_float2(__fmul_rn(x.x, a), __fmul_rn(x.y, a));
}

__device__ __forceinline__ float2 add(float2 a, float2 b) {
    return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

__device__ __forceinline__ float2 load_pair(const float* a, int row) {
    const float* p = a + row * 64 + threadIdx.x;
    return make_float2(p[0], p[32]);
}

__device__ __forceinline__ void store_pair(float* a, int row, float2 z) {
    float* p = a + row * 64 + threadIdx.x;
    p[0] = z.x;
    p[32] = z.y;
}

extern "C" __global__ void gdp_forward(
    const float* q, const float* k, const float* v, const float* decay,
    const float* beta, const float* initial, float* out, float* history,
    int length, int save, int use_initial) {
    const int h = blockIdx.x, d = blockIdx.y * blockDim.y + threadIdx.y;
    const int heads = gridDim.x;
    // Inference can batch independent sequences. Training uses one sequence.
    const int offset = blockIdx.z * length * heads;
    q += offset * 64;
    k += offset * 3 * 64;
    v += offset * 3 * 32;
    decay += offset;
    beta += offset * 3;
    out += offset * 32;
    float2 state = use_initial ? load_pair(initial, h * 32 + d) : make_float2(0.f, 0.f);
    for (int t = 0; t < length; ++t) {
        const int i = t * heads + h;
        const int row = i * 32 + d;
        if (save) store_pair(history, row, state);
        state = scale(state, decay[i]);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int a = (3*t+j) * heads + h;
            float2 key = load_pair(k, a);
            float r = __fsub_rn(v[a*32+d], dot64(state, key));
            state = add(state, scale(key, __fmul_rn(r, beta[a])));
        }
        float y = dot64(state, load_pair(q, i));
        if (threadIdx.x == 0) out[row] = y;
    }
}

extern "C" __global__ void gdp_backward(
    const float* q, const float* k, const float* v, const float* decay,
    const float* beta, const float* history, const float* dy,
    float* dq, float* dk_write, float* dk_read, float* dv,
    float* ddecay, float* dbeta, float* carry, int length) {
    const int h = blockIdx.x, d = blockIdx.y * blockDim.y + threadIdx.y;
    const int heads = gridDim.x;
    // Continue the same reverse scan across scratch-buffer boundaries.
    float2 g = load_pair(carry, h * 32 + d);
    for (int t = length-1; t >= 0; --t) {
        const int i = t * heads + h;
        const int row = i * 32 + d;
        const float2 prev = load_pair(history, row);
        float2 state = scale(prev, decay[i]);
        float2 before[3], key[3];
        float r[3], change[3];
        // Recompute three small steps, keeping only one full state per token.
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int a = (3*t+j) * heads + h;
            before[j] = state;
            key[j] = load_pair(k, a);
            r[j] = __fsub_rn(v[a*32+d], dot64(state, key[j]));
            change[j] = __fmul_rn(r[j], beta[a]);
            state = add(state, scale(key[j], change[j]));
        }
        store_pair(dq, row, scale(state, dy[row]));
        g = add(g, scale(load_pair(q, i), dy[row]));
        #pragma unroll
        for (int j = 2; j >= 0; --j) {
            int a = (3*t+j) * heads + h;
            int b = a * 32 + d;
            float dc = dot64(g, key[j]);
            float dr = __fmul_rn(dc, beta[a]);
            // Autograd reduces these two terms independently before adding.
            store_pair(dk_write, b, scale(g, change[j]));
            store_pair(dk_read, b, scale(before[j], -dr));
            if (threadIdx.x == 0) {
                // The reference accumulates disjoint slice gradients into
                // zero-filled tensors. Preserve its sign of zero at beta=0.
                dv[b] = __fadd_rn(0.f, dr);
                dbeta[b] = __fmul_rn(dc, r[j]);
            }
            g = add(g, scale(key[j], -dr));
        }
        store_pair(ddecay, row, make_float2(__fmul_rn(g.x, prev.x), __fmul_rn(g.y, prev.y)));
        g = scale(g, decay[i]);
    }
    store_pair(carry, h * 32 + d, g);
}
