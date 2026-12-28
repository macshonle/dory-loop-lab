// Compile alongside gdp.cu for exactly the same FP32 primitives. Each row
// owns its own cache. Stop at the real prompt end, before right padding.
extern "C" __global__ void gdp_cached(
    const float* q, const float* k, const float* v, const float* decay,
    const float* beta, float* cache, float* out, const int* lengths,
    int width) {
    const int h = blockIdx.x, d = blockIdx.y * blockDim.y + threadIdx.y;
    const int heads = gridDim.x;
    const int batch = blockIdx.z;
    const int row = (batch * heads + h) * 32 + d;
    float2 state = load_pair(cache, row);
    const int n = width == 1 ? 1 : lengths[batch];
    for (int t = 0; t < n; ++t) {
        const int time = batch * width + t;
        const int i = time * heads + h;
        state = scale(state, decay[i]);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int a = (3*time+j) * heads + h;
            float2 key = load_pair(k, a);
            float r = __fsub_rn(v[a*32+d], dot64(state, key));
            state = add(state, scale(key, __fmul_rn(r, beta[a])));
        }
        float y = dot64(state, load_pair(q, i));
        if (threadIdx.x == 0) out[i*32+d] = y;
    }
    store_pair(cache, row, state);
}
