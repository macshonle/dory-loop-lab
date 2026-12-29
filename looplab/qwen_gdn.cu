// Single-update GatedDeltaNet. Each warp owns one value row, each lane
// four consecutive keys. Match the contiguous FP32 sum(128) tree on CUDA.
__device__ __forceinline__ float dot(float4 a, float4 b) {
    float s = ((a.x*b.x + a.y*b.y) + a.z*b.z) + a.w*b.w;
    #pragma unroll
    for (int i=16; i; i>>=1) s += __shfl_down_sync(0xffffffff, s, i);
    return 0.f + __shfl_sync(0xffffffff, s, 0);
}

__device__ __forceinline__ float4 mul(float4 x, float s) {
    return make_float4(x.x*s, x.y*s, x.z*s, x.w*s);
}

__device__ __forceinline__ float4 add(float4 x, float4 y) {
    return make_float4(x.x+y.x, x.y+y.y, x.z+y.z, x.w+y.w);
}

extern "C" __global__ void gdn_forward(
    const float4* Q, const float4* K, const float* V, const float* decay,
    const float* beta, const float4* initial, float* out, float4* history,
    float4* cache, const int* lengths, int T, int save, int mode) {
    int b=blockIdx.z, h=blockIdx.x, d=blockIdx.y*blockDim.y+threadIdx.y;
    int H=gridDim.x, lane=threadIdx.x;
    int row=(h*128+d)*32+lane, index=b*H*128*32+row;
    // 0: frozen, 1: shared S0, 2: cache prefill, 3: cache advance.
    float4 s=mode>=2 ? cache[index] :
        (mode==1 ? initial[row] : make_float4(0.f,0.f,0.f,0.f));
    int n=mode==2 && lengths[b]<T ? lengths[b] : T;
    for (int t=0; t<n; ++t) {
        int i=(b*T+t)*H+h, v=i*128+d;
        if (save) history[v*32+lane]=s;
        float4 k=K[i*32+lane];
        s=mul(s,decay[i]);
        float delta=(V[v]-dot(s,k))*beta[i];
        s=add(s,mul(k,delta));
        float y=dot(s,Q[i*32+lane]);
        if (!lane) out[v]=y;
    }
    if (mode>=2) cache[index]=s;
}

extern "C" __global__ void gdn_backward(
    const float4* Q, const float4* K, const float* V, const float* decay,
    const float* beta, const float4* history, const float* dy,
    float4* dq, float4* write, float4* read_key, float* dv,
    float4* dg, float* dbeta, float4* carry, int T) {
    int h=blockIdx.x, d=blockIdx.y*blockDim.y+threadIdx.y;
    int H=gridDim.x, lane=threadIdx.x, row=(h*128+d)*32+lane;
    float4 g=carry[row];
    for (int t=T-1; t>=0; --t) {
        int i=t*H+h, v=i*128+d, p=v*32+lane;
        float4 prev=history[p], s=mul(prev,decay[i]);
        float4 k=K[i*32+lane];
        float r=V[v]-dot(s,k);
        float delta=r*beta[i];
        dq[p]=mul(add(s,mul(k,delta)),dy[v]);
        g=add(g,mul(Q[i*32+lane],dy[v]));
        float dc=dot(g,k), dr=dc*beta[i];
        write[p]=mul(g,delta);
        read_key[p]=mul(s,-dr);
        if (!lane) {
            dv[v]=0.f+dr;
            dbeta[v]=dc*r;
        }
        g=add(g,mul(k,-dr));
        dg[p]=make_float4(g.x*prev.x,g.y*prev.y,g.z*prev.z,g.w*prev.w);
        g=mul(g,decay[i]);
    }
    carry[row]=g;
}
