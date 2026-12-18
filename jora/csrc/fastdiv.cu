// SM90 route-only implementation. No host reductions, device synchronization,
// deleted-expert evaluations, or online calibration. Sentinel E maps to -1.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// Per-phase counters; keep in sync with route_kernels.py.
enum { TOKENS, ASSIGNMENTS, ATTEMPTS, FALLBACK, NOOP, ZERO_ROUTE,
       NEGATIVE, INVALID_ROUTE, INVALID_SELECTOR, SOLVE_BAD, COEFF_BAD, NC };
using Count = unsigned long long;

// Each expert's reduction is deterministic for a given route tensor. Active
// membership is independent of weight (a zero-weight route still belongs to U).
__global__ void scores(const float* w, const int* ids, const int8_t* phase,
                       const float* norm, float* score, int* active,
                       int n, int E, int K) {
    int e = blockIdx.x, lane = threadIdx.x;
    float sum = 0; int seen = 0;
    for (int t = lane; t < n; t += blockDim.x) {
        if (phase[t] != 2) continue;
        for (int j = 0; j < K; ++j) if (ids[t*K+j] == e) {
            sum += w[t*K+j]; seen = 1;
        }
    }
    __shared__ float sums[128]; __shared__ int present[128];
    sums[lane] = sum; present[lane] = seen; __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (lane < step) { sums[lane] += sums[lane+step]; present[lane] |= present[lane+step]; }
        __syncthreads();
    }
    if (!lane) { score[e] = sums[0] * norm[e]; active[e] = present[0]; }
}

// Separate launch supplies a grid-wide dependency without a host readback.
// pool[E] = union size, pool[E+1] = invalid active norm/score indicator.
__global__ void choose_pool(const float* score, const int* active,
                            const float* norm, int* pool, int E, int D) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    int total = 0, bad = 0, rank = 0;
    for (int j = 0; j < E; ++j) {
        total += active[j];
        if (active[j]) {
            bad |= !(isfinite(norm[j]) && norm[j] > 0 && isfinite(score[j]));
            rank += (score[j] > score[e] || (score[j] == score[e] && j < e));
        }
    }
    pool[e] = active[e] && (total <= D || rank < D);
    if (!e) { pool[E] = total; pool[E+1] = total > D ? bad : 0; }
}

template<int M> __device__ void triangular(const float* L, const float* rhs,
                                           float* d, int r) {
    float z[M];
    for (int i = 0; i < r; ++i) {
        float v = rhs[i]; for (int j = 0; j < i; ++j) v -= L[i*M+j]*z[j];
        z[i] = v/L[i*M+i];
    }
    for (int i = r-1; i >= 0; --i) {
        float v = z[i]; for (int j = i+1; j < r; ++j) v -= L[j*M+i]*d[j];
        d[i] = v/L[i*M+i];
    }
}

// General R (including R outside A, and |R|=K with changed support). Same
// FP32 factorization + two FP64-residual refinements as jora_refined.cu.
template<int M> __device__ int joint(const float* g, int E, int K, int r,
    const int* A, const float* w, const int* R, double rho, float* out, float& residual) {
    float L[M*M] = {0}, rhs[M], d[M] = {0};
    double H[M*M], q[M] = {0}, dd[M], anchor[M] = {0};
    bool removed[M], needed = false, ok = true;
    for (int j = 0; j < K; ++j) {
        removed[j] = true;
        for (int i = 0; i < r; ++i) if (A[j] == R[i]) { anchor[i] += w[j]; removed[j] = false; }
        needed |= removed[j];
    }
    if (!needed) { for (int i = 0; i < r; ++i) out[i] = (float)anchor[i]; return 0; }
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            H[i*M+j] = (double)g[R[i]*E+R[j]] + (i == j ? rho : 0.);
            ok &= isfinite(H[i*M+j]);
        }
        for (int j = 0; j < K; ++j) if (removed[j]) q[i] += (double)g[R[i]*E+A[j]]*w[j];
        rhs[i] = (float)q[i]; ok &= isfinite(q[i]) && isfinite(rhs[i]);
    }
    for (int i = 0; i < r && ok; ++i) for (int j = 0; j <= i; ++j) {
        float v = (float)H[i*M+j];
        for (int u = 0; u < j; ++u) v -= L[i*M+u]*L[j*M+u];
        if (i == j) { if (!(v > 0 && isfinite(v))) { ok = false; break; } L[i*M+j] = sqrtf(v); }
        else L[i*M+j] = v/L[j*M+j];
    }
    if (!ok) return 2;
    triangular<M>(L, rhs, d, r); for (int i = 0; i < r; ++i) dd[i] = d[i];
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < r; ++i) {
            double v = q[i]; for (int j = 0; j < r; ++j) v -= H[i*M+j]*dd[j];
            rhs[i] = (float)v;
        }
        triangular<M>(L, rhs, d, r); for (int i = 0; i < r; ++i) dd[i] += d[i];
    }
    double rn=0, hn=0, dn=0, qn=0;
    for (int i = 0; i < r; ++i) {
        double v = -q[i];
        for (int j = 0; j < r; ++j) { v += H[i*M+j]*dd[j]; hn += H[i*M+j]*H[i*M+j]; }
        rn += v*v; dn += dd[i]*dd[i]; qn += q[i]*q[i]; ok &= isfinite(dd[i]);
    }
    double res = sqrt(rn)/(sqrt(hn)*sqrt(dn)+sqrt(qn)+1e-20);
    residual = (float)res;
    if (!ok || !isfinite(res) || res > 1e-4) return 2;
    for (int i = 0; i < r; ++i) if (!isfinite((float)(anchor[i]+dd[i]))) return 3;
    for (int i = 0; i < r; ++i) out[i] = (float)(anchor[i]+dd[i]);
    return 0;
}

// P mode: 0 native, 1 Drop-P, 2 JORA. D mode: 0 native, 1 Pool-Drop,
// 2 raw Pool-Reroute, 3 JORA. Flags 1/4 are fatal, not solver fallbacks.
template<int K> __global__ void route(const float* weights, const int* ids,
    const int8_t* phases, const float* gram, const float* loss, const float* coeff,
    const int* pool, float* out, int* rid, int* sizes, int* flags, float* residuals,
    Count* counters, int n, int E, int P, int D, int p_mode, int d_mode,
    double rho, int zero_pairs, int width) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    for (int j = 0; j < width; ++j) { out[t*width+j] = 0; rid[t*width+j] = E; }
    sizes[t] = 0; flags[t] = 0; residuals[t] = 0;
    int phase = phases[t]; if (!phase) return;
    if (phase != 1 && phase != 2) { flags[t] = 1; atomicAdd(counters+INVALID_ROUTE, (Count)1); return; }
    Count* stats = counters+(phase-1)*NC; atomicAdd(stats+TOKENS, (Count)1);
    float w[K], a[K] = {0}; int A[K], R[K], r=0, flag=0; bool valid=true, solve=false, noop=false;
    float mass=0;
    for (int j = 0; j < K; ++j) {
        w[j] = weights[t*K+j]; A[j] = ids[t*K+j];
        valid &= isfinite(w[j]) && w[j] >= 0 && A[j] >= 0 && A[j] < E; mass += w[j];
        for (int i = 0; i < j; ++i) valid &= A[i] != A[j];
    }
    valid &= isfinite(mass) && mass > 0;
    if (!valid) { flags[t] = 1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return; }
    bool native = phase == 1 ? (p_mode == 0 || P == K) : (d_mode == 0 || D >= E || pool[E] <= D);
    if (native) {
        r=K; noop=true; for (int j = 0; j < K; ++j) { R[j]=A[j]; a[j]=w[j]; }
    } else if (phase == 1) {
        // selector_math.rank: descending native weight, then ascending expert ID.
        int order[K]; for (int j = 0; j < K; ++j) order[j]=j;
        for (int j = 1; j < K; ++j) {
            int v=order[j], i=j-1;
            while (i>=0 && (w[order[i]]<w[v] || (w[order[i]]==w[v] && A[order[i]]>A[v]))) {
                order[i+1]=order[i]; --i;
            } order[i+1]=v;
        }
        r=P; for (int j=0; j<r; ++j) { R[j]=A[order[j]]; a[j]=w[order[j]]; }
        // selector_math top support is sorted by ID after selecting the set.
        for (int j=1; j<r; ++j) {
            int v=R[j], i=j-1; float z=a[j];
            while (i>=0 && R[i]>v) { R[i+1]=R[i]; a[i+1]=a[i]; --i; } R[i+1]=v; a[i+1]=z;
        }
        solve=p_mode==2;
    } else {
        if (pool[E+1]) flag=4;
        for (int j=0; j<K && !flag; ++j) {
            int dest=A[j]; float scale=1;
            if (!pool[dest]) {
                if (d_mode==1) continue;  // no forced survivor, including r=0
                float best=INFINITY; dest=-1;
                for (int e=0; e<E; ++e) if (pool[e]) {
                    float l=loss[A[j]*E+e], c=coeff[A[j]*E+e];
                    bool legal=isfinite(l) && isfinite(c) && (zero_pairs || l<1e30f);
                    if (legal && l<best) { best=l; dest=e; } // ascending-ID ties
                }
                if (dest<0) { flag=4; break; }
                scale=best<1e30f ? coeff[A[j]*E+dest] : 0;
            }
            int slot=0; while (slot<r && R[slot]!=dest) ++slot;
            if (slot==r) { R[r]=dest; ++r; }
            // Only JORA fallback uses ExFold's calibrated mapped scalar.
            a[slot] += w[j]*(d_mode==3 ? scale : 1.f);
        }
        solve=d_mode==3;
        if (flag) { flags[t]=flag; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return; }
    }
    if (r > width) { // defensive: a narrow workspace must contain only prefill
        flags[t]=1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return;
    }
    bool needed=false;
    if (solve) for (int j=0; j<K; ++j) {
        bool in=false; for (int i=0; i<r; ++i) in |= A[j]==R[i]; needed |= !in;
    }
    if (solve && needed) {
        atomicAdd(stats+ATTEMPTS, (Count)1);
        float result[K], res=0;
        flag=joint<K>(gram,E,K,r,A,w,R,rho,result,res);
        residuals[t]=res;
        if (!flag) for (int j=0; j<r; ++j) a[j]=result[j];
        else {
            atomicAdd(stats+FALLBACK, (Count)1);
            atomicAdd(stats+(flag==2 ? SOLVE_BAD : COEFF_BAD), (Count)1);
        }
    } else if (solve) {
        // T empty: exact native coefficients on R, no solve or folded anchor.
        for (int i=0; i<r; ++i) { a[i]=0; for (int j=0; j<K; ++j) if (A[j]==R[i]) a[i]+=w[j]; }
        noop=true;
    }
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }
}

extern "C" int jora_speed_routes(const float* w, const int* ids, const int8_t* phase,
    const float* gram, const float* h, const float* loss, const float* coeff,
    float* score, int* active, int* pool, float* out, int* rid, int* sizes,
    int* flags, float* residual, Count* counters,
    int n, int E, int K, int P, int D, int pm, int dm, int width,
    double rho, int zero_pairs, cudaStream_t stream) {
    if (n<0 || E<1 || K<1 || K>8 || K>E || P<1 || P>K || D<1 || D>E ||
        pm<0 || pm>2 || dm<0 || dm>3 || (width!=K && !(dm==0 && pm!=0 && width==P))) return -1;
    if (!n) return 0;
    if (dm && D<E) {
        scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
        choose_pool<<<(E+127)/128,128,0,stream>>>(score,active,h,pool,E,D);
    }
    #define CASE(k) case k: route<k><<<(n+63)/64,64,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,rho,zero_pairs,width); break
    switch(K) { CASE(1); CASE(2); CASE(3); CASE(4); CASE(5); CASE(6); CASE(7); CASE(8); }
    #undef CASE
    return (int)cudaGetLastError();
}

// S5 only: S/pi/R are immutable inputs. Both controls and JORA perform their
// coefficient estimation/writeback online, not a copy of precomputed a.
template<int K> __global__ void fixed_route(const float* weights, const int* ids,
    const float* gram, const int* retained, const int* sizes, const int* mapped,
    const float* scales, float* out, int* flags, float* residuals, Count* counters,
    int n, int E, int width, double rho, int solve, int phase) {
    int t=blockIdx.x*blockDim.x+threadIdx.x; if (t>=n) return;
    float w[K], a[K]={0}, corrected[K]; int A[K], R[K], r=sizes[t];
    flags[t]=0; residuals[t]=0;
    for (int i=0;i<width;++i) out[t*width+i]=0;
    Count* stats=counters+(phase-1)*NC;
    if (r<0 || r>width || r>K) { flags[t]=1; atomicAdd(stats+INVALID_ROUTE,(Count)1); return; }
    for (int i=0;i<r;++i) R[i]=retained[t*width+i];
    for (int j=0;j<K;++j) {
        w[j]=weights[t*K+j]; A[j]=ids[t*K+j];
        if (A[j]<0 || A[j]>=E || !isfinite(w[j])) {
            flags[t]=1; atomicAdd(stats+INVALID_ROUTE,(Count)1); return;
        }
        for (int i=0;i<r;++i) if (mapped[t*K+j]==R[i])
            a[i]+=w[j]*(solve ? scales[t*K+j] : 1.f);
    }
    bool needed=false;
    for (int i=0;i<r;++i) if (R[i]<0 || R[i]>=E) {
        flags[t]=1; atomicAdd(stats+INVALID_ROUTE,(Count)1); return;
    }
    for (int j=0;j<K;++j) {
        bool inside=false; for (int i=0;i<r;++i) inside |= R[i]==A[j]; needed |= !inside;
    }
    int flag=0;
    if (solve && needed && r) {
        atomicAdd(stats+ATTEMPTS,(Count)1); float res=0;
        flag=joint<K>(gram,E,K,r,A,w,R,rho,corrected,res); residuals[t]=res;
        if (!flag) for (int i=0;i<r;++i) a[i]=corrected[i];
        else { atomicAdd(stats+FALLBACK,(Count)1); atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1); }
    }
    for (int i=0;i<r;++i) if (!isfinite(a[i])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR,(Count)1); return;
    }
    flags[t]=flag; atomicAdd(stats+TOKENS,(Count)1); atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    if (!needed) atomicAdd(stats+NOOP,(Count)1);
    for (int i=0;i<r;++i) { out[t*width+i]=a[i]; if(a[i]<0) atomicAdd(stats+NEGATIVE,(Count)1); }
}

extern "C" int jora_speed_fixed(const float* w, const int* ids, const float* gram,
    const int* retained, const int* sizes, const int* mapped, const float* scales,
    float* out, int* flags, float* residuals, Count* counters,
    int n, int E, int K, int width, double rho, int solve, int phase, cudaStream_t stream) {
    if (n<0 || K<1 || K>8 || E<K || width<1 || width>K || (phase!=1 && phase!=2)) return -1;
    if (!n) return 0;
    #define FIXED(k) case k: fixed_route<k><<<(n+63)/64,64,0,stream>>>(w,ids,gram,retained,sizes,mapped,scales,out,flags,residuals,counters,n,E,width,rho,solve,phase); break
    switch(K) { FIXED(1); FIXED(2); FIXED(3); FIXED(4); FIXED(5); FIXED(6); FIXED(7); FIXED(8); }
    #undef FIXED
    return (int)cudaGetLastError();
}

template<int K> __device__ __forceinline__ void route_token(int t, const float* weights, const int* ids,
    const int8_t* phases, const float* gram, const float* loss, const float* coeff,
    const int* pool, float* out, int* rid, int* sizes, int* flags, float* residuals,
    Count* counters, int n, int E, int P, int D, int p_mode, int d_mode,
    double rho, int zero_pairs, int width) {
    if (t >= n) return;
    for (int j = 0; j < width; ++j) { out[t*width+j] = 0; rid[t*width+j] = E; }
    sizes[t] = 0; flags[t] = 0; residuals[t] = 0;
    int phase = phases[t]; if (!phase) return;
    if (phase != 1 && phase != 2) { flags[t] = 1; atomicAdd(counters+INVALID_ROUTE, (Count)1); return; }
    Count* stats = counters+(phase-1)*NC; atomicAdd(stats+TOKENS, (Count)1);
    float w[K], a[K] = {0}; int A[K], R[K], r=0, flag=0; bool valid=true, solve=false, noop=false;
    float mass=0;
    for (int j = 0; j < K; ++j) {
        w[j] = weights[t*K+j]; A[j] = ids[t*K+j];
        valid &= isfinite(w[j]) && w[j] >= 0 && A[j] >= 0 && A[j] < E; mass += w[j];
        for (int i = 0; i < j; ++i) valid &= A[i] != A[j];
    }
    valid &= isfinite(mass) && mass > 0;
    if (!valid) { flags[t] = 1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return; }
    bool native = phase == 1 ? (p_mode == 0 || P == K) : (d_mode == 0 || D >= E || pool[E] <= D);
    if (native) {
        r=K; noop=true; for (int j = 0; j < K; ++j) { R[j]=A[j]; a[j]=w[j]; }
    } else if (phase == 1) {
        // selector_math.rank: descending native weight, then ascending expert ID.
        int order[K]; for (int j = 0; j < K; ++j) order[j]=j;
        for (int j = 1; j < K; ++j) {
            int v=order[j], i=j-1;
            while (i>=0 && (w[order[i]]<w[v] || (w[order[i]]==w[v] && A[order[i]]>A[v]))) {
                order[i+1]=order[i]; --i;
            } order[i+1]=v;
        }
        r=P; for (int j=0; j<r; ++j) { R[j]=A[order[j]]; a[j]=w[order[j]]; }
        // selector_math top support is sorted by ID after selecting the set.
        for (int j=1; j<r; ++j) {
            int v=R[j], i=j-1; float z=a[j];
            while (i>=0 && R[i]>v) { R[i+1]=R[i]; a[i+1]=a[i]; --i; } R[i+1]=v; a[i+1]=z;
        }
        solve=p_mode==2;
    } else {
        if (pool[E+1]) flag=4;
        for (int j=0; j<K && !flag; ++j) {
            int dest=A[j]; float scale=1;
            if (!pool[dest]) {
                if (d_mode==1) continue;  // no forced survivor, including r=0
                float best=INFINITY; dest=-1;
                for (int e=0; e<E; ++e) if (pool[e]) {
                    float l=loss[A[j]*E+e], c=coeff[A[j]*E+e];
                    bool legal=isfinite(l) && isfinite(c) && (zero_pairs || l<1e30f);
                    if (legal && l<best) { best=l; dest=e; } // ascending-ID ties
                }
                if (dest<0) { flag=4; break; }
                scale=best<1e30f ? coeff[A[j]*E+dest] : 0;
            }
            int slot=0; while (slot<r && R[slot]!=dest) ++slot;
            if (slot==r) { R[r]=dest; ++r; }
            // Only JORA fallback uses ExFold's calibrated mapped scalar.
            a[slot] += w[j]*(d_mode==3 ? scale : 1.f);
        }
        solve=d_mode==3;
        if (flag) { flags[t]=flag; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return; }
    }
    if (r > width) { // defensive: a narrow workspace must contain only prefill
        flags[t]=1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return;
    }
    bool needed=false;
    if (solve) for (int j=0; j<K; ++j) {
        bool in=false; for (int i=0; i<r; ++i) in |= A[j]==R[i]; needed |= !in;
    }
    if (solve && needed) {
        atomicAdd(stats+ATTEMPTS, (Count)1);
        float result[K], res=0;
        flag=joint<K>(gram,E,K,r,A,w,R,rho,result,res);
        residuals[t]=res;
        if (!flag) for (int j=0; j<r; ++j) a[j]=result[j];
        else {
            atomicAdd(stats+FALLBACK, (Count)1);
            atomicAdd(stats+(flag==2 ? SOLVE_BAD : COEFF_BAD), (Count)1);
        }
    } else if (solve) {
        // T empty: exact native coefficients on R, no solve or folded anchor.
        for (int i=0; i<r; ++i) { a[i]=0; for (int j=0; j<K; ++j) if (A[j]==R[i]) a[i]+=w[j]; }
        noop=true;
    }
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }
}

template<int K> __global__ void fused_choose_route(
    const float* w, const int* ids, const int8_t* phase, const float* gram,
    const float* h, const float* loss, const float* coeff, const float* score,
    const int* active, int* pool_out, float* out, int* rid, int* sizes,
    int* flags, float* residual, Count* counters,
    int n, int E, int P, int D, int pm, int dm, int width, double rho, int zero_pairs) {
    __shared__ int pool[130];
    const int e = threadIdx.x;
    if (e < E) {
        int total=0, bad=0, rank=0;
        for (int j=0;j<E;++j) {
            total += active[j];
            if (active[j]) {
                bad |= !(isfinite(h[j]) && h[j]>0 && isfinite(score[j]));
                rank += (score[j]>score[e] || (score[j]==score[e] && j<e));
            }
        }
        pool[e] = active[e] && (total<=D || rank<D);
        pool_out[e] = pool[e];
        if (!e) { pool[E]=total; pool[E+1]=total>D?bad:0;
                  pool_out[E]=pool[E]; pool_out[E+1]=pool[E+1]; }
    }
    __syncthreads();
    route_token<K>(e,w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,
        residual,counters,n,E,P,D,pm,dm,rho,zero_pairs,width);
}

extern "C" int jora_speed_routes_candidate(const float* w, const int* ids, const int8_t* phase,
    const float* gram, const float* h, const float* loss, const float* coeff,
    float* score, int* active, int* pool, float* out, int* rid, int* sizes,
    int* flags, float* residual, Count* counters,
    int n, int E, int K, int P, int D, int pm, int dm, int width,
    double rho, int zero_pairs, cudaStream_t stream) {
    if (!(n>0 && n<=128 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
          P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    #define OPT_CASE(k) case k: fused_choose_route<k><<<1,128,0,stream>>>(w,ids,phase,gram,h,loss,coeff,score,active,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs); break
    switch(K) { OPT_CASE(1); OPT_CASE(2); OPT_CASE(3); OPT_CASE(4); OPT_CASE(5); OPT_CASE(6); OPT_CASE(7); OPT_CASE(8); }
    #undef OPT_CASE
    return (int)cudaGetLastError();
}

template<int M> __device__ int joint_remat(const float* g, int E, int K, int r,
    const int* A, const float* w, const int* R, double rho, float* out, float& residual) {
    float L[M*M] = {0}, rhs[M], d[M] = {0};
    double q[M] = {0}, dd[M], anchor[M] = {0};
    bool removed[M], needed = false, ok = true;
    for (int j = 0; j < K; ++j) {
        removed[j] = true;
        for (int i = 0; i < r; ++i) if (A[j] == R[i]) { anchor[i] += w[j]; removed[j] = false; }
        needed |= removed[j];
    }
    if (!needed) { for (int i = 0; i < r; ++i) out[i] = (float)anchor[i]; return 0; }
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            double hvalue = (double)g[R[i]*E+R[j]] + (i == j ? rho : 0.);
            ok &= isfinite(hvalue);
        }
        for (int j = 0; j < K; ++j) if (removed[j]) q[i] += (double)g[R[i]*E+A[j]]*w[j];
        rhs[i] = (float)q[i]; ok &= isfinite(q[i]) && isfinite(rhs[i]);
    }
    for (int i = 0; i < r && ok; ++i) for (int j = 0; j <= i; ++j) {
        float v = (float)((double)g[R[i]*E+R[j]] + (i == j ? rho : 0.));
        for (int u = 0; u < j; ++u) v -= L[i*M+u]*L[j*M+u];
        if (i == j) { if (!(v > 0 && isfinite(v))) { ok = false; break; } L[i*M+j] = sqrtf(v); }
        else L[i*M+j] = v/L[j*M+j];
    }
    if (!ok) return 2;
    triangular<M>(L, rhs, d, r); for (int i = 0; i < r; ++i) dd[i] = d[i];
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < r; ++i) {
            double v = q[i]; for (int j = 0; j < r; ++j) v -= ((double)g[R[i]*E+R[j]] + (i == j ? rho : 0.))*dd[j];
            rhs[i] = (float)v;
        }
        triangular<M>(L, rhs, d, r); for (int i = 0; i < r; ++i) dd[i] += d[i];
    }
    double rn=0, hn=0, dn=0, qn=0;
    for (int i = 0; i < r; ++i) {
        double v = -q[i];
        for (int j = 0; j < r; ++j) { v += ((double)g[R[i]*E+R[j]] + (i == j ? rho : 0.))*dd[j]; hn += ((double)g[R[i]*E+R[j]] + (i == j ? rho : 0.))*((double)g[R[i]*E+R[j]] + (i == j ? rho : 0.)); }
        rn += v*v; dn += dd[i]*dd[i]; qn += q[i]*q[i]; ok &= isfinite(dd[i]);
    }
    double res = sqrt(rn)/(sqrt(hn)*sqrt(dn)+sqrt(qn)+1e-20);
    residual = (float)res;
    if (!ok || !isfinite(res) || res > 1e-4) return 2;
    for (int i = 0; i < r; ++i) if (!isfinite((float)(anchor[i]+dd[i]))) return 3;
    for (int i = 0; i < r; ++i) out[i] = (float)(anchor[i]+dd[i]);
    return 0;
}

template<int K> __device__ __forceinline__ void mapped_route_token(int t, const float* weights, const int* ids,
    const int8_t* phases, const float* gram, const float* loss, const float* coeff,
    const int* pool, float* out, int* rid, int* sizes, int* flags, float* residuals,
    Count* counters, int n, int E, int P, int D, int p_mode, int d_mode,
    double rho, int zero_pairs, int width) {
    if (t >= n) return;
    for (int j = 0; j < width; ++j) { out[t*width+j] = 0; rid[t*width+j] = E; }
    sizes[t] = 0; flags[t] = 0; residuals[t] = 0;
    int phase = phases[t]; if (!phase) return;
    if (phase != 1 && phase != 2) { flags[t] = 1; atomicAdd(counters+INVALID_ROUTE, (Count)1); return; }
    Count* stats = counters+(phase-1)*NC; atomicAdd(stats+TOKENS, (Count)1);
    float w[K], a[K] = {0}; int A[K], R[K], r=0, flag=0; bool valid=true, solve=false, noop=false;
    float mass=0;
    for (int j = 0; j < K; ++j) {
        w[j] = weights[t*K+j]; A[j] = ids[t*K+j];
        valid &= isfinite(w[j]) && w[j] >= 0 && A[j] >= 0 && A[j] < E; mass += w[j];
        for (int i = 0; i < j; ++i) valid &= A[i] != A[j];
    }
    valid &= isfinite(mass) && mass > 0;
    if (!valid) { flags[t] = 1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return; }
    bool native = phase == 1 ? (p_mode == 0 || P == K) : (d_mode == 0 || D >= E || pool[E] <= D);
    if (native) {
        r=K; noop=true; for (int j = 0; j < K; ++j) { R[j]=A[j]; a[j]=w[j]; }
    } else if (phase == 1) {
        // selector_math.rank: descending native weight, then ascending expert ID.
        int order[K]; for (int j = 0; j < K; ++j) order[j]=j;
        for (int j = 1; j < K; ++j) {
            int v=order[j], i=j-1;
            while (i>=0 && (w[order[i]]<w[v] || (w[order[i]]==w[v] && A[order[i]]>A[v]))) {
                order[i+1]=order[i]; --i;
            } order[i+1]=v;
        }
        r=P; for (int j=0; j<r; ++j) { R[j]=A[order[j]]; a[j]=w[order[j]]; }
        // selector_math top support is sorted by ID after selecting the set.
        for (int j=1; j<r; ++j) {
            int v=R[j], i=j-1; float z=a[j];
            while (i>=0 && R[i]>v) { R[i+1]=R[i]; a[i+1]=a[i]; --i; } R[i+1]=v; a[i+1]=z;
        }
        solve=p_mode==2;
    } else {
        if (pool[E+1]) flag=4;
        for (int j=0; j<K && !flag; ++j) {
            int dest=A[j]; float scale=1;
            if (!pool[dest]) {
                if (d_mode==1) continue;  // no forced survivor, including r=0
                dest=pool[E+2+A[j]];
                if (dest<0) { flag=4; break; }
                scale=loss[A[j]*E+dest]<1e30f ? coeff[A[j]*E+dest] : 0;
            }
            int slot=0; while (slot<r && R[slot]!=dest) ++slot;
            if (slot==r) { R[r]=dest; ++r; }
            // Only JORA fallback uses ExFold's calibrated mapped scalar.
            a[slot] += w[j]*(d_mode==3 ? scale : 1.f);
        }
        solve=d_mode==3;
        if (flag) { flags[t]=flag; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return; }
    }
    if (r > width) { // defensive: a narrow workspace must contain only prefill
        flags[t]=1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return;
    }
    bool needed=false;
    if (solve) for (int j=0; j<K; ++j) {
        bool in=false; for (int i=0; i<r; ++i) in |= A[j]==R[i]; needed |= !in;
    }
    if (solve && needed) {
        atomicAdd(stats+ATTEMPTS, (Count)1);
        float result[K], res=0;
        flag=joint_remat<K>(gram,E,K,r,A,w,R,rho,result,res);
        residuals[t]=res;
        if (!flag) for (int j=0; j<r; ++j) a[j]=result[j];
        else {
            atomicAdd(stats+FALLBACK, (Count)1);
            atomicAdd(stats+(flag==2 ? SOLVE_BAD : COEFF_BAD), (Count)1);
        }
    } else if (solve) {
        // T empty: exact native coefficients on R, no solve or folded anchor.
        for (int i=0; i<r; ++i) { a[i]=0; for (int j=0; j<K; ++j) if (A[j]==R[i]) a[i]+=w[j]; }
        noop=true;
    }
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }
}

__device__ __forceinline__ void map_one(int e, const float* loss,
    const float* coeff, int* pool, int E, int zero_pairs) {
    int dest=e;
    if (!pool[e]) {
        float best=INFINITY; dest=-1;
        for (int j=0;j<E;++j) if (pool[j]) {
            float l=loss[e*E+j], c=coeff[e*E+j];
            bool legal=isfinite(l) && isfinite(c) && (zero_pairs || l<1e30f);
            if (legal && l<best) { best=l; dest=j; }
        }
    }
    pool[E+2+e]=dest;
}
__device__ __forceinline__ void choose_one(int e, const float* score,
    const int* active, const float* h, int* pool, int E, int D) {
    int total=0,bad=0,rank=0;
    for (int j=0;j<E;++j) {
        total+=active[j];
        if(active[j]) {
            bad |= !(isfinite(h[j]) && h[j]>0 && isfinite(score[j]));
            rank += (score[j]>score[e] || (score[j]==score[e] && j<e));
        }
    }
    pool[e]=active[e] && (total<=D || rank<D);
    if(!e) { pool[E]=total;pool[E+1]=total>D?bad:0; }
}
__global__ void choose_map(const float* score,const int* active,const float* h,
    const float* loss,const float* coeff,int* pool,int E,int D,int dm,int zero_pairs) {
    int e=threadIdx.x;
    if(e<E) choose_one(e,score,active,h,pool,E,D);
    __syncthreads();
    if(e<E && dm>=2) map_one(e,loss,coeff,pool,E,zero_pairs);
}
template<int K> __global__ void mapped_route_grid(
    const float* w,const int* ids,const int8_t* phase,const float* gram,
    const float* loss,const float* coeff,const int* pool,float* out,int* rid,
    int* sizes,int* flags,float* residual,Count* counters,
    int n,int E,int P,int D,int pm,int dm,int width,double rho,int zero_pairs) {
    mapped_route_token<K>(blockIdx.x*blockDim.x+threadIdx.x,w,ids,phase,gram,
        loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,rho,zero_pairs,width);
}
template<int K> __global__ void mapped_route_fused(
    const float* w,const int* ids,const int8_t* phase,const float* gram,
    const float* h,const float* loss,const float* coeff,const float* score,
    const int* active,int* pool_out,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int P,int D,int pm,int dm,int width,double rho,int zero_pairs) {
    __shared__ int pool[258];
    int e=threadIdx.x;
    if(e<E) choose_one(e,score,active,h,pool,E,D);
    __syncthreads();
    if(e<E && dm>=2) map_one(e,loss,coeff,pool,E,zero_pairs);
    __syncthreads();
    if(e<E) { pool_out[e]=pool[e]; if(dm>=2)pool_out[E+2+e]=pool[E+2+e]; }
    if(!e){pool_out[E]=pool[E];pool_out[E+1]=pool[E+1];}
    mapped_route_token<K>(e,w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,
        flags,residual,counters,n,E,P,D,pm,dm,rho,zero_pairs,width);
}

extern "C" int jora_speed_routes_mapped_fused(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream) {
    if(!(n>0 && n<=128 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_candidate(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    
    #define MAP_CASE(k) case k: mapped_route_fused<k><<<1,128,0,stream>>>(w,ids,phase,gram,h,loss,coeff,score,active,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs); break
    switch(K){MAP_CASE(1);MAP_CASE(2);MAP_CASE(3);MAP_CASE(4);MAP_CASE(5);MAP_CASE(6);MAP_CASE(7);MAP_CASE(8);}
    #undef MAP_CASE
    return (int)cudaGetLastError();
}


extern "C" int jora_speed_routes_mapped_split(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream) {
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_candidate(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map<<<1,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define MAP_CASE(k) case k: mapped_route_grid<k><<<(n+31)/32,32,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs); break
    switch(K){MAP_CASE(1);MAP_CASE(2);MAP_CASE(3);MAP_CASE(4);MAP_CASE(5);MAP_CASE(6);MAP_CASE(7);MAP_CASE(8);}
    #undef MAP_CASE
    return (int)cudaGetLastError();
}

#pragma once

#include <cuda_runtime.h>
#include <cmath>

// Candidate only. Scientific reference:
// jora_speed_3model_20260923/route_kernels.cu: triangular<M>, joint<M>.
// Compile with the reference flags, notably --fmad=false, without fast math
// or approximate division/square root. Operation order is intentional.
namespace jora_route_focus_detail {

// One row's rhs/z/d lives in each lane < r. Every lane calls this helper.
template<int M>
__device__ __forceinline__ float triangular_warp(
    const float* L, float rhs, int r, int lane) {
    const unsigned mask = 0xffffffffu;
    float v = rhs, z = 0.0f, d = 0.0f;

    // Forward substitution: each row subtracts j=0,...,i-1 in that order.
    // Updating independent rows earlier does not reassociate their arithmetic.
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= r) continue;  // Warp-uniform.
        if (lane == j) z = v / L[j*M+j];
        float zj = __shfl_sync(mask, z, j);
        if (lane > j && lane < r) v -= L[lane*M+j] * zj;
    }

    // Backward substitution MUST sum j=i+1,...,r-1 ascending, although rows
    // finish descending. Reverse elimination updates would change rounding.
    #pragma unroll
    for (int i = M-1; i >= 0; --i) {
        if (i >= r) continue;
        float value = z;
        #pragma unroll
        for (int j = i+1; j < M; ++j) {
            if (j >= r) continue;
            float dj = __shfl_sync(mask, d, j);
            if (lane == i) value -= L[j*M+i] * dj;
        }
        if (lane == i) d = value / L[i*M+i];
    }
    return d;
}

}  // namespace jora_route_focus_detail

// Contract:
// - ALL 32 lanes of one physical warp call with identical scalar arguments
//   and identical g/A/w/R/out/Lshared pointers. No lane exits independently.
// - 1 <= M <= 8, 0 <= K,r <= M; E and expert IDs are caller-validated, just
//   as for joint<M>. A/w/R are visible, immutable inputs shared by the warp.
// - Lshared is disjoint, warp-private shared storage of at least M*M floats
//   (64 floats for M=8). Caller synchronizes any prior input producers.
// - residual is the SAME warp-private SHARED scalar reference in every lane.
//   The caller initializes it before entry. Early exits leave it untouched,
//   as in the reference; when computed, lane 0 writes and the warp synchronizes.
// - out is shared by the warp and is untouched on failure. Successful writes
//   are warp-synchronized before return. Return flags agree across all lanes.
template<int M>
__device__ int joint_warp(const float* g, int E, int K, int r,
    const int* A, const float* w, const int* R, double rho,
    float* out, float& residual, float* Lshared) {
    static_assert(M >= 1 && M <= 8, "joint_warp supports M=1..8");
    const unsigned mask = 0xffffffffu;
    const int linear_thread = threadIdx.x + blockDim.x *
        (threadIdx.y + blockDim.y * threadIdx.z);
    const int lane = linear_thread & 31;
    const bool row = lane < r;

    double anchor = 0.0;
    unsigned removed = 0;
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= K) continue;
        bool retained = row && A[j] == R[lane];
        if (retained) anchor += w[j];
        // Membership is independent of weight, including zero-weight routes.
        if (__ballot_sync(mask, retained) == 0) removed |= 1u << j;
    }
    if (!removed) {  // Warp-uniform; no solve and no residual write.
        if (row) out[lane] = (float)anchor;
        __syncwarp(mask);
        return 0;
    }

    for (int index = lane; index < M*M; index += 32) Lshared[index] = 0.0f;
    __syncwarp(mask);

    // Distribute the double H matrix by row, rather than duplicate it in each
    // thread. Constant unrolled indices permit scalarized row registers.
    // Initialize inactive lanes too: every lane supplies shuffle operands.
    double Hrow[M] = {0};
    double q = 0.0;
    float rhs = 0.0f;
    bool ok = true;
    if (row) {
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j >= r) continue;
            Hrow[j] = (double)g[R[lane]*E+R[j]] + (lane == j ? rho : 0.);
            ok &= isfinite(Hrow[j]);
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j < K && (removed & (1u << j)))
                q += (double)g[R[lane]*E+A[j]] * w[j];
        }
        rhs = (float)q;
        ok &= isfinite(q) && isfinite(rhs);
    }
    if (__any_sync(mask, !ok)) return 2;

    // Column-sequential Cholesky: independent rows run in parallel, but each
    // L[i,j] uses exactly the reference's increasing-u FP32 subtraction chain.
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= r) continue;
        float value = 0.0f;
        if (row && lane >= j) {
            value = (float)Hrow[j];
            #pragma unroll
            for (int u = 0; u < M; ++u) {
                if (u < j) value -= Lshared[lane*M+u] * Lshared[j*M+u];
            }
        }
        bool bad_pivot = false;
        if (lane == j) {
            if (!(value > 0 && isfinite(value))) bad_pivot = true;
            else Lshared[j*M+j] = sqrtf(value);
        }
        if (__any_sync(mask, bad_pivot)) return 2;
        __syncwarp(mask);  // Publish the diagonal before division.
        if (row && lane > j) Lshared[lane*M+j] = value / Lshared[j*M+j];
        __syncwarp(mask);  // Publish the whole column before its next use.
    }

    float correction = jora_route_focus_detail::triangular_warp<M>(
        Lshared, rhs, r, lane);
    double dd = correction;
    for (int pass = 0; pass < 2; ++pass) {
        double value = q;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j >= r) continue;
            double ddj = __shfl_sync(mask, dd, j);
            if (row) value -= Hrow[j] * ddj;
        }
        rhs = (float)value;
        correction = jora_route_focus_detail::triangular_warp<M>(
            Lshared, rhs, r, lane);
        dd += correction;
    }

    // Keep ALL final sums on lane 0 in the reference's exact row-major order.
    // In particular, hn must not become a sum of row partial sums. The scalar
    // residual numerator also starts with -q and ADDS H*dd, unlike refinement.
    double rn = 0.0, hn = 0.0, dn = 0.0, qn = 0.0;
    #pragma unroll
    for (int i = 0; i < M; ++i) {
        if (i >= r) continue;
        double qi = __shfl_sync(mask, q, i);
        double ddi = __shfl_sync(mask, dd, i);
        double value = -qi;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j >= r) continue;
            double hij = __shfl_sync(mask, Hrow[j], i);
            double ddj = __shfl_sync(mask, dd, j);
            if (lane == 0) {
                value += hij * ddj;
                hn += hij * hij;
            }
        }
        if (lane == 0) {
            rn += value * value;
            dn += ddi * ddi;
            qn += qi * qi;
            ok &= isfinite(ddi);
        }
    }
    int flag = 0;
    float reported_residual = 0.0f;
    if (lane == 0) {
        double res = sqrt(rn) / (sqrt(hn)*sqrt(dn) + sqrt(qn) + 1e-20);
        reported_residual = (float)res;
        if (!ok || !isfinite(res) || res > 1e-4) flag = 2;
    }
    if (lane == 0) residual = reported_residual;
    __syncwarp(mask);  // Single-writer publication of the shared residual.
    flag = __shfl_sync(mask, flag, 0);
    if (flag) return flag;

    float result = (float)(anchor + dd);
    if (__any_sync(mask, row && !isfinite(result))) return 3;
    if (row) out[lane] = result;
    __syncwarp(mask);
    // With r=0 and K>0 the empty solve above writes residual=+0, returns 0,
    // and writes no coefficients; K=0 follows the earlier no-needed path.
    return 0;
}


template<int K> struct TokenState {
    float w[K],a[K],result[K],res;
    int A[K],R[K],r,flag,phase,ready;
    bool solve,noop,needed;
};
template<int K> __device__ __forceinline__ bool prepare_warp_token(int t, TokenState<K>& s, const float* weights, const int* ids,
    const int8_t* phases, const float* gram, const float* loss, const float* coeff,
    const int* pool, float* out, int* rid, int* sizes, int* flags, float* residuals,
    Count* counters, int n, int E, int P, int D, int p_mode, int d_mode,
    double rho, int zero_pairs, int width) {
    if (t >= n) return false;
    for (int j = 0; j < width; ++j) { out[t*width+j] = 0; rid[t*width+j] = E; }
    sizes[t] = 0; flags[t] = 0; residuals[t] = 0;
    int& phase=s.phase; phase = phases[t]; if (!phase) return false;
    if (phase != 1 && phase != 2) { flags[t] = 1; atomicAdd(counters+INVALID_ROUTE, (Count)1); return false; }
    Count* stats = counters+(phase-1)*NC; atomicAdd(stats+TOKENS, (Count)1);
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int &r=s.r, &flag=s.flag; bool &solve=s.solve, &noop=s.noop;
    r=0; flag=0; solve=false; noop=false; bool valid=true;
    for(int i=0;i<K;++i) a[i]=0;
    float mass=0;
    for (int j = 0; j < K; ++j) {
        w[j] = weights[t*K+j]; A[j] = ids[t*K+j];
        valid &= isfinite(w[j]) && w[j] >= 0 && A[j] >= 0 && A[j] < E; mass += w[j];
        for (int i = 0; i < j; ++i) valid &= A[i] != A[j];
    }
    valid &= isfinite(mass) && mass > 0;
    if (!valid) { flags[t] = 1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return false; }
    bool native = phase == 1 ? (p_mode == 0 || P == K) : (d_mode == 0 || D >= E || pool[E] <= D);
    if (native) {
        r=K; noop=true; for (int j = 0; j < K; ++j) { R[j]=A[j]; a[j]=w[j]; }
    } else if (phase == 1) {
        // selector_math.rank: descending native weight, then ascending expert ID.
        int order[K]; for (int j = 0; j < K; ++j) order[j]=j;
        for (int j = 1; j < K; ++j) {
            int v=order[j], i=j-1;
            while (i>=0 && (w[order[i]]<w[v] || (w[order[i]]==w[v] && A[order[i]]>A[v]))) {
                order[i+1]=order[i]; --i;
            } order[i+1]=v;
        }
        r=P; for (int j=0; j<r; ++j) { R[j]=A[order[j]]; a[j]=w[order[j]]; }
        // selector_math top support is sorted by ID after selecting the set.
        for (int j=1; j<r; ++j) {
            int v=R[j], i=j-1; float z=a[j];
            while (i>=0 && R[i]>v) { R[i+1]=R[i]; a[i+1]=a[i]; --i; } R[i+1]=v; a[i+1]=z;
        }
        solve=p_mode==2;
    } else {
        if (pool[E+1]) flag=4;
        for (int j=0; j<K && !flag; ++j) {
            int dest=A[j]; float scale=1;
            if (!pool[dest]) {
                if (d_mode==1) continue;  // no forced survivor, including r=0
                dest=pool[E+2+A[j]];
                if (dest<0) { flag=4; break; }
                scale=loss[A[j]*E+dest]<1e30f ? coeff[A[j]*E+dest] : 0;
            }
            int slot=0; while (slot<r && R[slot]!=dest) ++slot;
            if (slot==r) { R[r]=dest; ++r; }
            // Only JORA fallback uses ExFold's calibrated mapped scalar.
            a[slot] += w[j]*(d_mode==3 ? scale : 1.f);
        }
        solve=d_mode==3;
        if (flag) { flags[t]=flag; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return false; }
    }
    if (r > width) { // defensive: a narrow workspace must contain only prefill
        flags[t]=1; atomicAdd(stats+INVALID_ROUTE, (Count)1); return false;
    }
    bool& needed=s.needed; needed=false;
    if (solve) for (int j=0; j<K; ++j) {
        bool in=false; for (int i=0; i<r; ++i) in |= A[j]==R[i]; needed |= !in;
    }
    return true;
}

template<int K,int WARPS> __global__ void warp_route_grid(
    const float* weights,const int* ids,const int8_t* phases,const float* gram,
    const float* loss,const float* coeff,const int* pool,float* out,int* rid,
    int* sizes,int* flags,float* residuals,Count* counters,
    int n,int E,int P,int D,int p_mode,int d_mode,int width,double rho,int zero_pairs) {
    int lane=threadIdx.x&31, wi=threadIdx.x>>5;
    int t=blockIdx.x*WARPS+wi; if(t>=n)return;
    __shared__ TokenState<K> states[WARPS];
    __shared__ float factors[WARPS][K*K];
    TokenState<K>& s=states[wi];
    if(!lane) s.ready=prepare_warp_token<K>(t,s,weights,ids,phases,gram,loss,coeff,pool,
        out,rid,sizes,flags,residuals,counters,n,E,P,D,p_mode,d_mode,rho,zero_pairs,width);
    __syncwarp(); if(!s.ready)return;
    Count* stats=counters+(s.phase-1)*NC;
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int r=s.r; int& flag=s.flag; bool& noop=s.noop;
    if(s.solve && s.needed) {
        if(!lane){ atomicAdd(stats+ATTEMPTS,(Count)1); s.res=0; }
        __syncwarp();
        int f=joint_warp<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi]);
        if(!lane){
            flag=f; residuals[t]=s.res;
            if(!flag) for(int j=0;j<r;++j)a[j]=s.result[j];
            else {atomicAdd(stats+FALLBACK,(Count)1);atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1);}
        }
    } else if(s.solve && !lane) {
        for(int i=0;i<r;++i){a[i]=0;for(int j=0;j<K;++j)if(A[j]==R[i])a[i]+=w[j];}
        noop=true;
    }
    __syncwarp(); if(lane)return;
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }

}

extern "C" int jora_speed_routes_warp1(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map<<<1,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid<k,1><<<(n+1-1)/1,32*1,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}


extern "C" int jora_speed_routes_warp4(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map<<<1,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

// Loss-row reads are coalesced. Argmin is an exact (loss, expert-ID) pair;
// no floating-point arithmetic or approximate ranking replaces the reference.
__device__ __forceinline__ int map_one_warp(int e,const float* loss,
    const float* coeff,const int* pool,int E,int zero_pairs) {
    int lane=threadIdx.x&31;
    if(pool[e])return e;  // Warp-uniform, same early route as the reference.
    float best=INFINITY;int dest=-1;
    for(int j=lane;j<E;j+=32)if(pool[j]) {
        float l=loss[e*E+j],c=coeff[e*E+j];
        bool legal=isfinite(l)&&isfinite(c)&&(zero_pairs||l<1e30f);
        if(legal&&(l<best||(l==best&&(dest<0||j<dest)))) {best=l;dest=j;}
    }
    for(int step=16;step;step>>=1) {
        float l=__shfl_down_sync(0xffffffffu,best,step);
        int j=__shfl_down_sync(0xffffffffu,dest,step);
        if(lane+step<32 && j>=0 && (l<best||(l==best&&(dest<0||j<dest)))) {best=l;dest=j;}
    }
    return __shfl_sync(0xffffffffu,dest,0);
}

__global__ void map_grid_warp(const float* loss,const float* coeff,int* pool,
    int E,int dm,int zero_pairs) {
    int e=blockIdx.x*4+(threadIdx.x>>5);
    if(e>=E||dm<2)return;
    int dest=map_one_warp(e,loss,coeff,pool,E,zero_pairs);
    if(!(threadIdx.x&31))pool[E+2+e]=dest;
}

// One CTA: rank once; eight warps consume independent contiguous loss rows.
__global__ void choose_map_warpcta(const float* score,const int* active,
    const float* h,const float* loss,const float* coeff,int* pool,
    int E,int D,int dm,int zero_pairs) {
    __shared__ int local_pool[258];
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    if(t<E)choose_one(t,score,active,h,local_pool,E,D);
    __syncthreads();
    if(dm>=2)for(int e=warp;e<E;e+=8) {
        int dest=map_one_warp(e,loss,coeff,local_pool,E,zero_pairs);
        if(!lane)local_pool[E+2+e]=dest;
    }
    __syncthreads();
    for(int i=t;i<E+2;i+=256)pool[i]=local_pool[i];
    if(dm>=2)for(int e=t;e<E;e+=256)pool[E+2+e]=local_pool[E+2+e];
}

// Replicate only the small rank calculation to avoid an extra launch/global
// dependency. Each CTA maps four rows, using the same frozen score array.
__global__ void choose_map_warpdist(const float* score,const int* active,
    const float* h,const float* loss,const float* coeff,int* pool,
    int E,int D,int dm,int zero_pairs) {
    __shared__ int local_pool[258];
    int t=threadIdx.x,e=blockIdx.x*4+(t>>5);
    if(t<E)choose_one(t,score,active,h,local_pool,E,D);
    __syncthreads();
    if(!blockIdx.x) {
        if(t<E)pool[t]=local_pool[t];
        if(!t){pool[E]=local_pool[E];pool[E+1]=local_pool[E+1];}
    }
    if(e<E&&dm>=2) {
        int dest=map_one_warp(e,loss,coeff,local_pool,E,zero_pairs);
        if(!(t&31))pool[E+2+e]=dest;
    }
}

#pragma once

#include <cuda_runtime.h>
#include <cmath>

// Derived from jora_route_focus_20260925/warp_joint.cuh (v7).
// Only final residual/norm term production is parallelized; Cholesky,
// triangular solves, and both refinements retain the v7 operation order.
// Compile with --fmad=false, without fast math, approximate division/sqrt,
// or FP64 demotion. Do not replace the scalar norm sums with reductions.
namespace jora_route_focus2_detail {

// One row's rhs/z/d lives in each lane < r. Every lane calls this helper.
template<int M>
__device__ __forceinline__ float triangular_warp(
    const float* L, float rhs, int r, int lane) {
    const unsigned mask = 0xffffffffu;
    float v = rhs, z = 0.0f, d = 0.0f;

    // Forward substitution: each row subtracts j=0,...,i-1 in that order.
    // Updating independent rows earlier does not reassociate their arithmetic.
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= r) continue;  // Warp-uniform.
        if (lane == j) z = v / L[j*M+j];
        float zj = __shfl_sync(mask, z, j);
        if (lane > j && lane < r) v -= L[lane*M+j] * zj;
    }

    // Backward substitution MUST sum j=i+1,...,r-1 ascending, although rows
    // finish descending. Reverse elimination updates would change rounding.
    #pragma unroll
    for (int i = M-1; i >= 0; --i) {
        if (i >= r) continue;
        float value = z;
        #pragma unroll
        for (int j = i+1; j < M; ++j) {
            if (j >= r) continue;
            float dj = __shfl_sync(mask, d, j);
            if (lane == i) value -= L[j*M+i] * dj;
        }
        if (lane == i) d = value / L[i*M+i];
    }
    return d;
}

}  // namespace jora_route_focus2_detail

// Contract:
// - ALL 32 lanes of one physical warp call with identical scalar arguments
//   and identical g/A/w/R/out/Lshared/scratch pointers. No independent exits.
// - 1 <= M <= 8, 0 <= K,r <= M; E and expert IDs are caller-validated.
//   A/w/R are visible, immutable inputs shared by the warp.
// - Lshared is warp-private shared storage of at least M*M floats, disjoint
//   from every input/output and scratch. Synchronize prior input producers.
// - scratch is separately aligned, warp-private SHARED storage of at least
//   M*M+3*M doubles (88 doubles / 704 bytes for M=8), disjoint from inputs,
//   outputs and other warps. No initialization is needed. Layout:
//       [0, M*M)          H[i,j]^2 at j*M+i (NOT a row sum)
//       [M*M, M*M+M)     residual_i^2
//       [M*M+M, M*M+2*M) dd_i^2
//       [M*M+2*M, M*M+3*M) q_i^2
//   The transposed H-square layout gives adjacent row lanes adjacent stores;
//   lane 0 still accumulates in logical i/j row-major order. Only entries
//   i,j<r are written/read; r=0 never accesses scratch.
// - residual is the SAME warp-private SHARED scalar reference in every lane.
//   The caller initializes it before entry. Early exits leave it untouched;
//   when computed, lane 0 writes and the warp synchronizes.
// - out is shared by the warp and untouched on failure. Successful writes
//   are warp-synchronized before return. Return flags agree across all lanes.
template<int M>
__device__ int joint_warp_parallel_norm(const float* g, int E, int K, int r,
    const int* A, const float* w, const int* R, double rho,
    float* out, float& residual, float* Lshared, double* scratch) {
    static_assert(M >= 1 && M <= 8, "joint_warp supports M=1..8");
    const unsigned mask = 0xffffffffu;
    const int linear_thread = threadIdx.x + blockDim.x *
        (threadIdx.y + blockDim.y * threadIdx.z);
    const int lane = linear_thread & 31;
    const bool row = lane < r;

    double anchor = 0.0;
    unsigned removed = 0;
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= K) continue;
        bool retained = row && A[j] == R[lane];
        if (retained) anchor += w[j];
        // Membership is independent of weight, including zero-weight routes.
        if (__ballot_sync(mask, retained) == 0) removed |= 1u << j;
    }
    if (!removed) {  // Warp-uniform; no solve and no residual write.
        if (row) out[lane] = (float)anchor;
        __syncwarp(mask);
        return 0;
    }

    for (int index = lane; index < M*M; index += 32) Lshared[index] = 0.0f;
    __syncwarp(mask);

    // Distribute the double H matrix by row, rather than duplicate it in each
    // thread. Constant unrolled indices permit scalarized row registers.
    // Initialize inactive lanes too: every lane supplies shuffle operands.
    double Hrow[M] = {0};
    double q = 0.0;
    float rhs = 0.0f;
    bool ok = true;
    if (row) {
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j >= r) continue;
            Hrow[j] = (double)g[R[lane]*E+R[j]] + (lane == j ? rho : 0.);
            ok &= isfinite(Hrow[j]);
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j < K && (removed & (1u << j)))
                q += (double)g[R[lane]*E+A[j]] * w[j];
        }
        rhs = (float)q;
        ok &= isfinite(q) && isfinite(rhs);
    }
    if (__any_sync(mask, !ok)) return 2;

    // Column-sequential Cholesky: independent rows run in parallel, but each
    // L[i,j] uses exactly the reference's increasing-u FP32 subtraction chain.
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= r) continue;
        float value = 0.0f;
        if (row && lane >= j) {
            value = (float)Hrow[j];
            #pragma unroll
            for (int u = 0; u < M; ++u) {
                if (u < j) value -= Lshared[lane*M+u] * Lshared[j*M+u];
            }
        }
        bool bad_pivot = false;
        if (lane == j) {
            if (!(value > 0 && isfinite(value))) bad_pivot = true;
            else Lshared[j*M+j] = sqrtf(value);
        }
        if (__any_sync(mask, bad_pivot)) return 2;
        __syncwarp(mask);  // Publish the diagonal before division.
        if (row && lane > j) Lshared[lane*M+j] = value / Lshared[j*M+j];
        __syncwarp(mask);  // Publish the whole column before its next use.
    }

    float correction = jora_route_focus2_detail::triangular_warp<M>(
        Lshared, rhs, r, lane);
    double dd = correction;
    for (int pass = 0; pass < 2; ++pass) {
        double value = q;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j >= r) continue;
            double ddj = __shfl_sync(mask, dd, j);
            if (row) value -= Hrow[j] * ddj;
        }
        rhs = (float)value;
        correction = jora_route_focus2_detail::triangular_warp<M>(
            Lshared, rhs, r, lane);
        dd += correction;
    }

    // Each row forms exactly the reference's -q + H*dd chain, j ascending.
    // One dd shuffle per column serves all rows. Store INDIVIDUAL binary64
    // products, not row partial sums: shared double stores add no rounding.
    double value = -q;
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= r) continue;
        double ddj = __shfl_sync(mask, dd, j);
        if (row) {
            value += Hrow[j] * ddj;
            scratch[j*M+lane] = Hrow[j] * Hrow[j];
        }
    }
    if (row) {
        scratch[M*M+lane] = value * value;
        scratch[M*M+M+lane] = dd * dd;
        scratch[M*M+2*M+lane] = q * q;
    }
    // Keep dd's finiteness separate: a finite dd may have an infinite square.
    const unsigned finite_dd = __ballot_sync(mask, isfinite(dd));
    __syncwarp(mask);  // Publish every active row before lane 0 reads scratch.

    double rn = 0.0, hn = 0.0, dn = 0.0, qn = 0.0;
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < M; ++i) {
            if (i >= r) continue;
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                if (j >= r) continue;
                hn += scratch[j*M+i];
            }
            rn += scratch[M*M+i];
            dn += scratch[M*M+M+i];
            qn += scratch[M*M+2*M+i];
            ok &= (finite_dd & (1u << i)) != 0;
        }
    }
    int flag = 0;
    float reported_residual = 0.0f;
    if (lane == 0) {
        double res = sqrt(rn) / (sqrt(hn)*sqrt(dn) + sqrt(qn) + 1e-20);
        reported_residual = (float)res;
        if (!ok || !isfinite(res) || res > 1e-4) flag = 2;
    }
    if (lane == 0) residual = reported_residual;
    __syncwarp(mask);  // Single-writer publication of the shared residual.
    flag = __shfl_sync(mask, flag, 0);
    if (flag) return flag;

    float result = (float)(anchor + dd);
    if (__any_sync(mask, row && !isfinite(result))) return 3;
    if (row) out[lane] = result;
    __syncwarp(mask);
    // With r=0 and K>0 the empty solve above writes residual=+0, returns 0,
    // and writes no coefficients; K=0 follows the earlier no-needed path.
    return 0;
}

template<int K,int WARPS> __global__ void warp_route_grid_norm(
    const float* weights,const int* ids,const int8_t* phases,const float* gram,
    const float* loss,const float* coeff,const int* pool,float* out,int* rid,
    int* sizes,int* flags,float* residuals,Count* counters,
    int n,int E,int P,int D,int p_mode,int d_mode,int width,double rho,int zero_pairs) {
    int lane=threadIdx.x&31, wi=threadIdx.x>>5;
    int t=blockIdx.x*WARPS+wi; if(t>=n)return;
    __shared__ TokenState<K> states[WARPS];
    __shared__ float factors[WARPS][K*K];
    __shared__ double scratch[WARPS][K*K+3*K];
    TokenState<K>& s=states[wi];
    if(!lane) s.ready=prepare_warp_token<K>(t,s,weights,ids,phases,gram,loss,coeff,pool,
        out,rid,sizes,flags,residuals,counters,n,E,P,D,p_mode,d_mode,rho,zero_pairs,width);
    __syncwarp(); if(!s.ready)return;
    Count* stats=counters+(s.phase-1)*NC;
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int r=s.r; int& flag=s.flag; bool& noop=s.noop;
    if(s.solve && s.needed) {
        if(!lane){ atomicAdd(stats+ATTEMPTS,(Count)1); s.res=0; }
        __syncwarp();
        int f=joint_warp_parallel_norm<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]);
        if(!lane){
            flag=f; residuals[t]=s.res;
            if(!flag) for(int j=0;j<r;++j)a[j]=s.result[j];
            else {atomicAdd(stats+FALLBACK,(Count)1);atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1);}
        }
    } else if(s.solve && !lane) {
        for(int i=0;i<r;++i){a[i]=0;for(int j=0;j<K;++j)if(A[j]==R[i])a[i]+=w[j];}
        noop=true;
    }
    __syncwarp(); if(lane)return;
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }

}
extern "C" int jora_speed_routes_norm4(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map<<<1,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid_norm<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

extern "C" int jora_speed_routes_mapcta(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map_warpcta<<<1,256,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

extern "C" int jora_speed_routes_mapdist(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map_warpdist<<<(E+3)/4,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

extern "C" int jora_speed_routes_mapsplit(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_pool<<<1,128,0,stream>>>(score,active,h,pool,E,D);
    map_grid_warp<<<(E+3)/4,128,0,stream>>>(loss,coeff,pool,E,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

extern "C" int jora_speed_routes_norm_mapcta(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map_warpcta<<<1,256,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid_norm<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

extern "C" int jora_speed_routes_norm_mapdist(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map_warpdist<<<(E+3)/4,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    #define WARP_CASE(k) case k: warp_route_grid_norm<k,4><<<(n+4-1)/4,32*4,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);break
    switch(K){WARP_CASE(1);WARP_CASE(2);WARP_CASE(3);WARP_CASE(4);WARP_CASE(5);WARP_CASE(6);WARP_CASE(7);WARP_CASE(8);}
    #undef WARP_CASE
    return (int)cudaGetLastError();
}

#pragma once

// Frozen v8 arithmetic with the FP32 Cholesky factor row held in registers.
// Warp shuffles replace shared-memory publication; operation order per row is
// unchanged.  The two FP64 refinements and residual gate are unchanged.
namespace jora_decode_register_detail {

template<int M>
__device__ __forceinline__ float triangular_register(
    const float (&Lrow)[M], float rhs, int r, int lane) {
    const unsigned mask=0xffffffffu;
    float v=rhs,z=0.0f,d=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j){
        if(j>=r)continue;
        if(lane==j)z=v/Lrow[j];
        float zj=__shfl_sync(mask,z,j);
        if(lane>j&&lane<r)v-=Lrow[j]*zj;
    }
    #pragma unroll
    for(int i=M-1;i>=0;--i){
        if(i>=r)continue;
        float value=z;
        #pragma unroll
        for(int j=i+1;j<M;++j){
            if(j>=r)continue;
            float dj=__shfl_sync(mask,d,j);
            float lji=__shfl_sync(mask,Lrow[i],j);
            if(lane==i)value-=lji*dj;
        }
        if(lane==i)d=value/Lrow[i];
    }
    return d;
}

template<int M>
__device__ int joint_register_norm(const float* g,int E,int K,int r,
    const int* A,const float* w,const int* R,double rho,float* out,
    float& residual,double* scratch){
    static_assert(M>=1&&M<=8,"register solver supports M=1..8");
    const unsigned mask=0xffffffffu;
    int lane=threadIdx.x&31;bool row=lane<r;
    double anchor=0.0;unsigned removed=0;
    #pragma unroll
    for(int j=0;j<M;++j){
        if(j>=K)continue;
        bool retained=row&&A[j]==R[lane];
        if(retained)anchor+=w[j];
        if(__ballot_sync(mask,retained)==0)removed|=1u<<j;
    }
    if(!removed){if(row)out[lane]=(float)anchor;__syncwarp(mask);return 0;}
    double Hrow[M]={0};double q=0.0;float rhs=0.0f;bool ok=true;
    if(row){
        #pragma unroll
        for(int j=0;j<M;++j)if(j<r){Hrow[j]=(double)g[R[lane]*E+R[j]]+(lane==j?rho:0.);ok&=isfinite(Hrow[j]);}
        #pragma unroll
        for(int j=0;j<M;++j)if(j<K&&(removed&(1u<<j)))q+=(double)g[R[lane]*E+A[j]]*w[j];
        rhs=(float)q;ok&=isfinite(q)&&isfinite(rhs);
    }
    if(__any_sync(mask,!ok))return 2;
    float Lrow[M]={0};
    #pragma unroll
    for(int j=0;j<M;++j){
        if(j>=r)continue;
        float value=0.0f;
        if(row&&lane>=j)value=(float)Hrow[j];
        #pragma unroll
        for(int u=0;u<M;++u){
            // Every lane in mask must execute the shuffle.  Only the
            // arithmetic remains row-conditional.
            float lju=__shfl_sync(mask,Lrow[u],j);
            if(row&&lane>=j&&u<j)value-=Lrow[u]*lju;
        }
        bool bad=false;
        if(lane==j){if(!(value>0&&isfinite(value)))bad=true;else Lrow[j]=sqrtf(value);}
        if(__any_sync(mask,bad))return 2;
        float diagonal=__shfl_sync(mask,Lrow[j],j);
        if(row&&lane>j)Lrow[j]=value/diagonal;
    }
    float correction=triangular_register<M>(Lrow,rhs,r,lane);
    double dd=correction;
    for(int pass=0;pass<2;++pass){
        double value=q;
        #pragma unroll
        for(int j=0;j<M;++j)if(j<r){double ddj=__shfl_sync(mask,dd,j);if(row)value-=Hrow[j]*ddj;}
        rhs=(float)value;correction=triangular_register<M>(Lrow,rhs,r,lane);dd+=correction;
    }
    double value=-q;
    #pragma unroll
    for(int j=0;j<M;++j)if(j<r){
        double ddj=__shfl_sync(mask,dd,j);
        if(row){value+=Hrow[j]*ddj;scratch[j*M+lane]=Hrow[j]*Hrow[j];}
    }
    if(row){scratch[M*M+lane]=value*value;scratch[M*M+M+lane]=dd*dd;scratch[M*M+2*M+lane]=q*q;}
    unsigned finite_dd=__ballot_sync(mask,isfinite(dd));__syncwarp(mask);
    double rn=0.0,hn=0.0,dn=0.0,qn=0.0;
    if(lane==0){
        #pragma unroll
        for(int i=0;i<M;++i)if(i<r){
            #pragma unroll
            for(int j=0;j<M;++j)if(j<r)hn+=scratch[j*M+i];
            rn+=scratch[M*M+i];dn+=scratch[M*M+M+i];qn+=scratch[M*M+2*M+i];
            ok&=(finite_dd&(1u<<i))!=0;
        }
    }
    int flag=0;float reported=0.0f;
    if(lane==0){double res=sqrt(rn)/(sqrt(hn)*sqrt(dn)+sqrt(qn)+1e-20);reported=(float)res;if(!ok||!isfinite(res)||res>1e-4)flag=2;}
    if(lane==0)residual=reported;__syncwarp(mask);flag=__shfl_sync(mask,flag,0);if(flag)return flag;
    float result=(float)(anchor+dd);if(__any_sync(mask,row&&!isfinite(result)))return 3;
    if(row)out[lane]=result;__syncwarp(mask);return 0;
}

} // namespace jora_decode_register_detail

template<int K,int WARPS> __global__ void warp_route_grid_register(
    const float* weights,const int* ids,const int8_t* phases,const float* gram,
    const float* loss,const float* coeff,const int* pool,float* out,int* rid,
    int* sizes,int* flags,float* residuals,Count* counters,
    int n,int E,int P,int D,int p_mode,int d_mode,int width,double rho,int zero_pairs) {
    int lane=threadIdx.x&31, wi=threadIdx.x>>5;
    int t=blockIdx.x*WARPS+wi; if(t>=n)return;
    __shared__ TokenState<K> states[WARPS];
    __shared__ double scratch[WARPS][K*K+3*K];
    TokenState<K>& s=states[wi];
    if(!lane) s.ready=prepare_warp_token<K>(t,s,weights,ids,phases,gram,loss,coeff,pool,
        out,rid,sizes,flags,residuals,counters,n,E,P,D,p_mode,d_mode,rho,zero_pairs,width);
    __syncwarp(); if(!s.ready)return;
    Count* stats=counters+(s.phase-1)*NC;
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int r=s.r; int& flag=s.flag; bool& noop=s.noop;
    if(s.solve && s.needed) {
        if(!lane){ atomicAdd(stats+ATTEMPTS,(Count)1); s.res=0; }
        __syncwarp();
        int f=jora_decode_register_detail::joint_register_norm<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,scratch[wi]);
        if(!lane){
            flag=f; residuals[t]=s.res;
            if(!flag) for(int j=0;j<r;++j)a[j]=s.result[j];
            else {atomicAdd(stats+FALLBACK,(Count)1);atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1);}
        }
    } else if(s.solve && !lane) {
        for(int i=0;i<r;++i){a[i]=0;for(int j=0;j<K;++j)if(A[j]==R[i])a[i]+=w[j];}
        noop=true;
    }
    __syncwarp(); if(lane)return;
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }

}
extern "C" int jora_speed_routes_decode_d32_register(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    if(K!=8)
        return jora_speed_routes_norm_mapdist(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    choose_map_warpdist<<<(E+3)/4,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    warp_route_grid_register<8,4><<<(n+3)/4,128,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);
    return (int)cudaGetLastError();
}

#pragma once

// Same JORA system and support as the frozen v8 implementation.  The common
// path accepts the first FP32 Cholesky solution only when the *original FP64
// residual formula* already satisfies the frozen 1e-4 gate.  Otherwise it
// executes the frozen two-refinement solver verbatim.  This is an engineering
// fast path, not a different objective, selector, rho, or fallback policy.

namespace jora_decode_transpose_detail {
template<int M> __device__ __forceinline__ void transpose_factor(
    const float (&L)[M],float (&U)[M],int lane) {
    static_assert(M==8,"Only production K8 instantiated");
    #pragma unroll
    for(int c=0;c<M;++c)U[c]=L[c];
    // Register 8x8 transpose: swap row/column bits.  All warp lanes execute
    // the same shuffles; each 8-lane subgroup stays independent.
    #pragma unroll
    for(int bit=1;bit<M;bit<<=1) {
        #pragma unroll
        for(int c=0;c<M;++c)if(!(c&bit)) {
            float v=(lane&bit)?U[c]:U[c|bit];
            float other=__shfl_xor_sync(0xffffffffu,v,bit);
            if(lane&bit)U[c]=other;else U[c|bit]=other;
        }
    }
}
template<int M> __device__ __forceinline__ float backward(
    const float (&U)[M],float z,int r,int lane) {
    float d=0.0f,known[M]={0};
    #pragma unroll
    for(int i=M-1;i>=0;--i) {
        if(i>=r)continue;
        float value=z;
        // Keep frozen ascending-j subtraction order exactly.
        #pragma unroll
        for(int j=i+1;j<M;++j)if(j<r&&lane==i)
            value-=U[j]*known[j];
        if(lane==i)d=value/U[i];
        known[i]=__shfl_sync(0xffffffffu,d,i);
    }
    return d;
}
template<int M> __device__ __forceinline__ float triangular(
    const float (&L)[M],const float (&U)[M],float rhs,int r,int lane) {
    float v=rhs,z=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j) {
        if(j>=r)continue;
        if(lane==j)z=v/L[j];
        float zj=__shfl_sync(0xffffffffu,z,j);
        if(lane>j&&lane<r)v-=L[j]*zj;
    }
    return backward<M>(U,z,r,lane);
}
}

namespace jora_decode_fastaccept_detail {

template<int M>
__device__ int joint_fastaccept(const float* g,int E,int K,int r,
    const int* A,const float* w,const int* R,double rho,float* out,
    float& residual,float* Lshared,double* scratch) {
    static_assert(M>=1&&M<=8,"fast accept supports M=1..8");
    const unsigned mask=0xffffffffu;
    const int lane=threadIdx.x&31;
    const bool row=lane<r;

    double anchor=0.0;
    unsigned removed=0;
    #pragma unroll
    for(int j=0;j<M;++j) {
        if(j>=K)continue;
        bool retained=row&&A[j]==R[lane];
        if(retained)anchor+=w[j];
        if(__ballot_sync(mask,retained)==0)removed|=1u<<j;
    }
    if(!removed) {
        if(row)out[lane]=(float)anchor;
        __syncwarp(mask);
        return 0;
    }

    double Hrow[M]={0};
    double q=0.0;
    bool ok=true;
    if(row) {
        #pragma unroll
        for(int j=0;j<M;++j)if(j<r) {
            Hrow[j]=(double)g[R[lane]*E+R[j]]+(lane==j?rho:0.0);
            ok&=isfinite(Hrow[j]);
        }
        #pragma unroll
        for(int j=0;j<M;++j)if(j<K&&(removed&(1u<<j)))
            q+=(double)g[R[lane]*E+A[j]]*w[j];
        ok&=isfinite(q)&&isfinite((float)q);
    }
    if(__any_sync(mask,!ok))
        return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);


    float Lrow[M]={0};
    float rhs=(float)q,z=0.0f,d=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j) {
        if(j>=r)continue;
        float value=0.0f;
        if(row&&lane>=j)value=(float)Hrow[j];
        #pragma unroll
        for(int u=0;u<M;++u)if(u<j) {
            float lju=__shfl_sync(mask,Lrow[u],j);
            if(row&&lane>=j)value-=Lrow[u]*lju;
        }
        bool bad=false;
        if(lane==j) {
            if(!(value>0&&isfinite(value)))bad=true;
            else Lrow[j]=sqrtf(value);
        }
        if(__any_sync(mask,bad))
            return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);
        float diagonal=__shfl_sync(mask,Lrow[j],j);
        if(row&&lane>j)Lrow[j]=value/diagonal;
        // Each row consumes the completed column in the same ascending
        // subtraction order as the original later forward-substitution pass.
        if(lane==j)z=rhs/Lrow[j];
        float zj=__shfl_sync(mask,z,j);
        if(row&&lane>j)rhs-=Lrow[j]*zj;
    }
    float Urow[M];
    jora_decode_transpose_detail::transpose_factor<M>(Lrow,Urow,lane);
    d=jora_decode_transpose_detail::backward<M>(Urow,z,r,lane);

    // Retain high precision only for the error-cancelling correction.
    double dd=(double)d;
    double correction_rhs=q;
    #pragma unroll
    for(int j=0;j<M;++j)if(j<r) {
        double dj=__shfl_sync(mask,dd,j);
        if(row)correction_rhs-=Hrow[j]*dj;
    }
    float correction=jora_decode_transpose_detail::triangular<M>(
        Lrow,Urow,(float)correction_rhs,r,lane);
    dd+=(double)correction;
    // Conservative FP32 norm screening; exceptional cases still use the
    // untouched original double-residual/two-correction implementation.
    float value=-(float)q,hn=0.0f,rn=0.0f,dn=0.0f,qn=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j)if(j<r) {
        float dj=__shfl_sync(mask,(float)dd,j);
        if(row) { float hj=(float)Hrow[j];value+=hj*dj;hn+=hj*hj; }
    }
    if(row){rn=value*value;dn=(float)dd*(float)dd;qn=(float)q*(float)q;}
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1) {
        hn+=__shfl_down_sync(mask,hn,offset);rn+=__shfl_down_sync(mask,rn,offset);
        dn+=__shfl_down_sync(mask,dn,offset);qn+=__shfl_down_sync(mask,qn,offset);
    }
    bool finite_d=__all_sync(mask,!row||isfinite(dd));
    float res=0.0f;
    if(lane==0)res=sqrtf(rn)/(sqrtf(hn)*sqrtf(dn)+sqrtf(qn)+1e-20f);
    res=__shfl_sync(mask,res,0);
    bool accept=__all_sync(mask,ok&&finite_d&&isfinite(res)&&res<=1e-5f);
    if(!accept)
        return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);

    if(lane==0)residual=(float)res;
    float result=(float)(anchor+dd);
    if(__any_sync(mask,row&&!isfinite(result)))
        return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);
    if(row)out[lane]=result;
    __syncwarp(mask);
    return 0;
}

} // namespace jora_decode_fastaccept_detail


template<int K> __device__ __forceinline__ bool prepare_decode_parallel(
    int t,TokenState<K>& s,const float* weights,const int* ids,
    const int8_t* phases,const float* gram,const float* loss,const float* coeff,
    const int* pool,float* out,int* rid,int* sizes,int* flags,float* residuals,
    Count* counters,int n,int E,int P,int D,int pm,int dm,double rho,
    int zero_pairs,int width) {
    const unsigned mask=0xffffffffu;
    const int lane=threadIdx.x&31;
    // Only non-native Qwen3 JORA pure decode. Frozen path owns every other
    // phase, exceptional selector, native bypass and invalid-route receipt.
    bool eligible=K==8&&t<n&&E==128&&D==32&&dm==3&&width==8&&
                  phases[t]==2&&pool[E]>D&&!pool[E+1];
    if(eligible) {
        if(lane<K){s.w[lane]=weights[t*K+lane];s.A[lane]=ids[t*K+lane];}
        __syncwarp(mask);
        bool valid=true;
        if(lane<K) {
            valid=isfinite(s.w[lane])&&s.w[lane]>=0&&s.A[lane]>=0&&s.A[lane]<E;
            #pragma unroll
            for(int j=0;j<K;++j)if(j<lane)valid&=s.A[j]!=s.A[lane];
        }
        if(!lane) {
            float mass=0;
            #pragma unroll
            for(int j=0;j<K;++j)mass+=s.w[j];
            valid&=isfinite(mass)&&mass>0;
        }
        eligible=__all_sync(mask,valid);
    }
    int dest=-1;float scale=1.0f;
    if(eligible) {
        if(lane<K) {
            dest=s.A[lane];
            if(!pool[dest]) {
                dest=pool[E+2+s.A[lane]];
                if(dest>=0)scale=loss[s.A[lane]*E+dest]<1e30f?
                    coeff[s.A[lane]*E+dest]:0.0f;
            }
        }
        eligible=__all_sync(mask,lane>=K||dest>=0);
    }
    if(!eligible) {
        if(!lane)s.ready=prepare_warp_token<K>(t,s,weights,ids,phases,gram,loss,coeff,pool,
            out,rid,sizes,flags,residuals,counters,n,E,P,D,pm,dm,rho,zero_pairs,width);
        __syncwarp(mask);return s.ready;
    }
    bool first=lane<K;
    #pragma unroll
    for(int j=0;j<K;++j) {
        int dj=__shfl_sync(mask,dest,j);
        if(j<lane&&dj==dest)first=false;
    }
    unsigned firsts=__ballot_sync(mask,first);
    int r=__popc(firsts);
    int slot=__popc(firsts&((1u<<lane)-1u));
    float merged=0.0f;
    #pragma unroll
    for(int j=0;j<K;++j) {
        int dj=__shfl_sync(mask,dest,j);
        float sj=__shfl_sync(mask,scale,j);
        if(first&&dj==dest)merged+=s.w[j]*sj;
    }
    if(lane<K) {
        s.a[lane]=0.0f;
        out[t*width+lane]=0.0f;rid[t*width+lane]=E;
    }
    __syncwarp(mask);
    if(first){s.R[slot]=dest;s.a[slot]=merged;}
    __syncwarp(mask);
    bool absent=false;
    if(lane<K) {
        bool found=false;
        #pragma unroll
        for(int i=0;i<K;++i)if(i<r)found|=s.A[lane]==s.R[i];
        absent=!found;
    }
    bool needed=__any_sync(mask,absent);
    if(!lane) {
        s.r=r;s.phase=2;s.flag=0;s.solve=true;s.noop=false;s.needed=needed;s.ready=1;
        sizes[t]=0;flags[t]=0;residuals[t]=0;
        atomicAdd(counters+NC+TOKENS,(Count)1);
    }
    __syncwarp(mask);return true;
}

template<int K,int WARPS> __global__ void warp_route_grid_fastaccept(
    const float* weights,const int* ids,const int8_t* phases,const float* gram,
    const float* loss,const float* coeff,const int* pool,float* out,int* rid,
    int* sizes,int* flags,float* residuals,Count* counters,
    int n,int E,int P,int D,int p_mode,int d_mode,int width,double rho,int zero_pairs) {
    int lane=threadIdx.x&31, wi=threadIdx.x>>5;
    int t=blockIdx.x*WARPS+wi; if(t>=n)return;
    __shared__ TokenState<K> states[WARPS];
    __shared__ float factors[WARPS][K*K];
    __shared__ double scratch[WARPS][K*K+3*K];
    TokenState<K>& s=states[wi];
    bool ready=prepare_decode_parallel<K>(t,s,weights,ids,phases,gram,loss,coeff,pool,
        out,rid,sizes,flags,residuals,counters,n,E,P,D,p_mode,d_mode,rho,zero_pairs,width);
    if(!ready)return;
    Count* stats=counters+(s.phase-1)*NC;
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int r=s.r; int& flag=s.flag; bool& noop=s.noop;
    if(s.solve && s.needed) {
        if(!lane){ atomicAdd(stats+ATTEMPTS,(Count)1); s.res=0; }
        __syncwarp();
        int f=jora_decode_fastaccept_detail::joint_fastaccept<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]);
        if(!lane){
            flag=f; residuals[t]=s.res;
            if(!flag) for(int j=0;j<r;++j)a[j]=s.result[j];
            else {atomicAdd(stats+FALLBACK,(Count)1);atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1);}
        }
    } else if(s.solve && !lane) {
        for(int i=0;i<r;++i){a[i]=0;for(int j=0;j<K;++j)if(A[j]==R[i])a[i]+=w[j];}
        noop=true;
    }
    __syncwarp(); if(lane)return;
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }

}


__device__ __forceinline__ int map_selected_warp(int e,const float* loss,
    const float* coeff,const int* pool,const int* selected,int count,
    int E,int zero_pairs) {
    int lane=threadIdx.x&31;
    if(pool[e])return e;
    float best=INFINITY;int dest=-1;
    if(lane<count) {
        int j=selected[lane];
        float l=loss[e*E+j],c=coeff[e*E+j];
        if(isfinite(l)&&isfinite(c)&&(zero_pairs||l<1e30f)) {
            best=l;dest=j;
        }
    }
    #pragma unroll
    for(int step=16;step;step>>=1) {
        float l=__shfl_down_sync(0xffffffffu,best,step);
        int j=__shfl_down_sync(0xffffffffu,dest,step);
        if(lane+step<32&&j>=0&&(l<best||(l==best&&(dest<0||j<dest)))) {
            best=l;dest=j;
        }
    }
    return __shfl_sync(0xffffffffu,dest,0);
}

__global__ void choose_map_sort128(const float* score,const int* active,
    const float* h,const float* loss,const float* coeff,int* pool,
    int E,int D,int dm,int zero_pairs) {
    __shared__ int local_pool[258],selected_ids[32],warp_total[4],warp_bad[4],exchange_id[128];
    __shared__ float exchange_score[128];
    const int t=threadIdx.x,lane=t&31,warp=t>>5;
    int live=active[t];
    bool bad=live&&!(isfinite(h[t])&&h[t]>0&&isfinite(score[t]));
    unsigned lives=__ballot_sync(0xffffffffu,live!=0);
    unsigned bads=__ballot_sync(0xffffffffu,bad);
    if(!lane){warp_total[warp]=__popc(lives);warp_bad[warp]=bads!=0;}
    __syncthreads();
    int total=warp_total[0]+warp_total[1]+warp_total[2]+warp_total[3];
    int invalid=warp_bad[0]|warp_bad[1]|warp_bad[2]|warp_bad[3];
    if(invalid) {
        // Exact old error/NaN handling, no approximate ordering of bad keys.
        choose_one(t,score,active,h,local_pool,E,D);
    } else {
        float key=live?score[t]:-INFINITY;int id=t;
        #pragma unroll
        for(int size=2;size<=128;size<<=1) {
            #pragma unroll
            for(int stride=size>>1;stride>0;stride>>=1) {
                float other;int other_id;
                if(stride<32) {
                    other=__shfl_xor_sync(0xffffffffu,key,stride);
                    other_id=__shfl_xor_sync(0xffffffffu,id,stride);
                } else {
                    exchange_score[t]=key;exchange_id[t]=id;
                    __syncthreads();
                    other=exchange_score[t^stride];other_id=exchange_id[t^stride];
                    __syncthreads();
                }
                bool other_first=other>key||(other==key&&other_id<id);
                bool take_first=((t&stride)==0)==((t&size)==0);
                if(other_first==take_first){key=other;id=other_id;}
            }
        }
        local_pool[id]=active[id]&&(total<=D||t<D);
        if(t<32)selected_ids[t]=id;
        if(!t){local_pool[E]=total;local_pool[E+1]=0;}
    }
    __syncthreads();
    if(!blockIdx.x){
        pool[t]=local_pool[t];
        if(!t){pool[E]=local_pool[E];pool[E+1]=local_pool[E+1];}
    }
    int e=blockIdx.x*4+warp;
    if(dm>=2){
        int dest=(!invalid&&D==32)?
            map_selected_warp(e,loss,coeff,local_pool,selected_ids,
                              total<32?total:32,E,zero_pairs):
            map_one_warp(e,loss,coeff,local_pool,E,zero_pairs);
        if(!lane)pool[E+2+e]=dest;
    }
}

extern "C" int jora_speed_routes_decode_d32_fastaccept(const float* w,const int* ids,const int8_t* phase,
    const float* gram,const float* h,const float* loss,const float* coeff,
    float* score,int* active,int* pool,float* out,int* rid,int* sizes,
    int* flags,float* residual,Count* counters,
    int n,int E,int K,int P,int D,int pm,int dm,int width,double rho,int zero_pairs,cudaStream_t stream){
    if(!(n>0 && n<=256 && E>0 && E<=128 && K>0 && K<=8 && K<=E &&
         P>0 && P<=K && D>0 && D<E && pm>=0 && pm<=2 && dm>0 && dm<=3 && width==K))
        return jora_speed_routes_mapped_split(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    if(K!=8)
        return jora_speed_routes_norm_mapdist(w,ids,phase,gram,h,loss,coeff,score,active,pool,
            out,rid,sizes,flags,residual,counters,n,E,K,P,D,pm,dm,width,rho,zero_pairs,stream);
    scores<<<E,128,0,stream>>>(w,ids,phase,h,score,active,n,E,K);
    if(E==128)
        choose_map_sort128<<<32,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    else
        choose_map_warpdist<<<(E+3)/4,128,0,stream>>>(score,active,h,loss,coeff,pool,E,D,dm,zero_pairs);
    warp_route_grid_fastaccept<8,4><<<(n+3)/4,128,0,stream>>>(w,ids,phase,gram,loss,coeff,pool,out,rid,sizes,flags,residual,counters,n,E,P,D,pm,dm,width,rho,zero_pairs);
    return (int)cudaGetLastError();
}


template<int K> __device__ bool w1_prepare(int t,TokenState<K>& s,
 const float* w,const int* ids,const int* mapped,const float* folded,
 float* out,int* rid,int* sizes,int* flags,float* residuals,Count* counters,
 int E,int width,int phase,int solve) {
 const unsigned mask=0xffffffffu;int lane=threadIdx.x&31;
 if(lane<K){s.w[lane]=w[t*K+lane];s.A[lane]=ids[t*K+lane];}
 if(lane<width){out[t*width+lane]=0;rid[t*width+lane]=E;}
 __syncwarp(mask);
 bool valid=true;
 if(lane<K){valid=isfinite(s.w[lane])&&s.w[lane]>=0&&s.A[lane]>=0&&s.A[lane]<E;
  for(int j=0;j<lane;++j)valid&=s.A[j]!=s.A[lane];}
 if(!lane){float mass=0;for(int j=0;j<K;++j)mass+=s.w[j];valid&=mass>0&&isfinite(mass);}
 valid=__all_sync(mask,valid);Count* stats=counters+(phase-1)*NC;
 if(!valid){if(!lane){flags[t]=1;sizes[t]=0;atomicAdd(stats+INVALID_ROUTE,(Count)1);}return false;}
 int dest=-1;float initial=0;bool first=false;int slot=0;unsigned firsts=0;
 if(phase==1){
  bool keep=false;
  if(lane<K){
   if(solve){int rank=0;for(int j=0;j<K;++j)rank+=(s.w[j]>s.w[lane]||(s.w[j]==s.w[lane]&&s.A[j]<s.A[lane]));keep=rank<width;}
   else keep=lane<width;
  }
  unsigned selected=__ballot_sync(mask,keep);
  if(keep){slot=solve?0:lane;if(solve)for(int j=0;j<K;++j)slot+=bool(selected&(1u<<j))&&s.A[j]<s.A[lane];
   s.R[slot]=s.A[lane];s.a[slot]=solve?s.w[lane]:folded[t*width+lane];}
  if(!lane)s.r=width;
 }else{
  if(lane<K)dest=mapped[t*K+lane];
  valid=__all_sync(mask,lane>=K||(dest>=0&&dest<E));
  if(!valid){if(!lane){flags[t]=4;sizes[t]=0;atomicAdd(stats+INVALID_SELECTOR,(Count)1);}return false;}
  first=lane<K;
  for(int j=0;j<K;++j){int dj=__shfl_sync(mask,dest,j);if(j<lane&&dj==dest)first=false;}
  firsts=__ballot_sync(mask,first);slot=__popc(firsts&((1u<<lane)-1u));
  for(int j=0;j<K;++j){int dj=__shfl_sync(mask,dest,j);float fj=lane==j?folded[t*K+j]:0;fj=__shfl_sync(mask,fj,j);if(first&&dj==dest)initial+=fj;}
  if(first){s.R[slot]=dest;s.a[slot]=initial;}
  if(!lane)s.r=__popc(firsts);
 }
 __syncwarp(mask);
 bool absent=false;if(lane<K){bool found=false;for(int j=0;j<s.r;++j)found|=s.A[lane]==s.R[j];absent=!found;}
 bool needed=__any_sync(mask,absent);
 if(!lane){s.phase=phase;s.solve=solve;s.needed=needed;s.noop=false;s.flag=0;s.ready=1;
  sizes[t]=0;flags[t]=0;residuals[t]=0;atomicAdd(stats+TOKENS,(Count)1);}
 __syncwarp(mask);return true;
}

template<int K,int WARPS> __global__ void w1_fixed_grid(
 const float* weights,const int* ids,const float* gram,int* rid,int* sizes,
 const int* mapped,const float* folded,float* out,int* flags,float* residuals,
 Count* counters,int n,int E,int width,double rho,int solve,int phase,int D) {
    int lane=threadIdx.x&31, wi=threadIdx.x>>5;
    int t=blockIdx.x*WARPS+wi; if(t>=n)return;
    __shared__ TokenState<K> states[WARPS];
    __shared__ float factors[WARPS][K*K];
    __shared__ double scratch[WARPS][K*K+3*K];
    TokenState<K>& s=states[wi];
    bool ready=w1_prepare<K>(t,s,weights,ids,mapped,folded,out,rid,sizes,flags,residuals,counters,E,width,phase,solve);
    if(!ready)return;
    Count* stats=counters+(s.phase-1)*NC;
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int r=s.r; int& flag=s.flag; bool& noop=s.noop;
    if(s.solve && s.needed) {
        if(!lane){ atomicAdd(stats+ATTEMPTS,(Count)1); s.res=0; }
        __syncwarp();
        int f=((phase==2&&n==32&&D==32)?jora_decode_fastaccept_detail::joint_fastaccept<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]):joint_warp_parallel_norm<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]));
        if(!lane){
            flag=f; residuals[t]=s.res;
            if(!flag) for(int j=0;j<r;++j)a[j]=s.result[j];
            else {atomicAdd(stats+FALLBACK,(Count)1);atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1);}
        }
    } else if(s.solve && !lane) {
        for(int i=0;i<r;++i){a[i]=0;for(int j=0;j<K;++j)if(A[j]==R[i])a[i]+=w[j];}
        noop=true;
    }
    __syncwarp(); if(lane)return;
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }

}


namespace jora_fastdiv_candidate {
template<int M> __device__ __forceinline__ void transpose_factor(
    const float (&L)[M],float (&U)[M],int lane) {
    static_assert(M==8,"Only production K8 instantiated");
    #pragma unroll
    for(int c=0;c<M;++c)U[c]=L[c];
    // Register 8x8 transpose: swap row/column bits.  All warp lanes execute
    // the same shuffles; each 8-lane subgroup stays independent.
    #pragma unroll
    for(int bit=1;bit<M;bit<<=1) {
        #pragma unroll
        for(int c=0;c<M;++c)if(!(c&bit)) {
            float v=(lane&bit)?U[c]:U[c|bit];
            float other=__shfl_xor_sync(0xffffffffu,v,bit);
            if(lane&bit)U[c]=other;else U[c|bit]=other;
        }
    }
}
template<int M> __device__ __forceinline__ float backward(
    const float (&U)[M],float z,int r,int lane) {
    float d=0.0f,known[M]={0};
    #pragma unroll
    for(int i=M-1;i>=0;--i) {
        if(i>=r)continue;
        float value=z;
        // Keep frozen ascending-j subtraction order exactly.
        #pragma unroll
        for(int j=i+1;j<M;++j)if(j<r&&lane==i)
            value-=U[j]*known[j];
        if(lane==i)d=__fdividef(value,U[i]);
        known[i]=__shfl_sync(0xffffffffu,d,i);
    }
    return d;
}
template<int M> __device__ __forceinline__ float triangular(
    const float (&L)[M],const float (&U)[M],float rhs,int r,int lane) {
    float v=rhs,z=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j) {
        if(j>=r)continue;
        if(lane==j)z=__fdividef(v,L[j]);
        float zj=__shfl_sync(0xffffffffu,z,j);
        if(lane>j&&lane<r)v-=L[j]*zj;
    }
    return backward<M>(U,z,r,lane);
}
}
namespace jora_fastdiv_candidate {
template<int M>
__device__ int joint_fastaccept(const float* g,int E,int K,int r,
    const int* A,const float* w,const int* R,double rho,float* out,
    float& residual,float* Lshared,double* scratch) {
    static_assert(M>=1&&M<=8,"fast accept supports M=1..8");
    const unsigned mask=0xffffffffu;
    const int lane=threadIdx.x&31;
    const bool row=lane<r;

    double anchor=0.0;
    unsigned removed=0;
    #pragma unroll
    for(int j=0;j<M;++j) {
        if(j>=K)continue;
        bool retained=row&&A[j]==R[lane];
        if(retained)anchor+=w[j];
        if(__ballot_sync(mask,retained)==0)removed|=1u<<j;
    }
    if(!removed) {
        if(row)out[lane]=(float)anchor;
        __syncwarp(mask);
        return 0;
    }

    double Hrow[M]={0};
    double q=0.0;
    bool ok=true;
    if(row) {
        #pragma unroll
        for(int j=0;j<M;++j)if(j<r) {
            Hrow[j]=(double)g[R[lane]*E+R[j]]+(lane==j?rho:0.0);
            ok&=isfinite(Hrow[j]);
        }
        #pragma unroll
        for(int j=0;j<M;++j)if(j<K&&(removed&(1u<<j)))
            q+=(double)g[R[lane]*E+A[j]]*w[j];
        ok&=isfinite(q)&&isfinite((float)q);
    }
    if(__any_sync(mask,!ok))
        return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);


    float Lrow[M]={0};
    float rhs=(float)q,z=0.0f,d=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j) {
        if(j>=r)continue;
        float value=0.0f;
        if(row&&lane>=j)value=(float)Hrow[j];
        #pragma unroll
        for(int u=0;u<M;++u)if(u<j) {
            float lju=__shfl_sync(mask,Lrow[u],j);
            if(row&&lane>=j)value-=Lrow[u]*lju;
        }
        bool bad=false;
        if(lane==j) {
            if(!(value>0&&isfinite(value)))bad=true;
            else Lrow[j]=sqrtf(value);
        }
        if(__any_sync(mask,bad))
            return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);
        float diagonal=__shfl_sync(mask,Lrow[j],j);
        if(row&&lane>j)Lrow[j]=__fdividef(value,diagonal);
        // Each row consumes the completed column in the same ascending
        // subtraction order as the original later forward-substitution pass.
        if(lane==j)z=__fdividef(rhs,Lrow[j]);
        float zj=__shfl_sync(mask,z,j);
        if(row&&lane>j)rhs-=Lrow[j]*zj;
    }
    float Urow[M];
    jora_fastdiv_candidate::transpose_factor<M>(Lrow,Urow,lane);
    d=jora_fastdiv_candidate::backward<M>(Urow,z,r,lane);

    // Retain high precision only for the error-cancelling correction.
    double dd=(double)d;
    double correction_rhs=q;
    #pragma unroll
    for(int j=0;j<M;++j)if(j<r) {
        double dj=__shfl_sync(mask,dd,j);
        if(row)correction_rhs-=Hrow[j]*dj;
    }
    float correction=jora_fastdiv_candidate::triangular<M>(
        Lrow,Urow,(float)correction_rhs,r,lane);
    dd+=(double)correction;
    // Conservative FP32 norm screening; exceptional cases still use the
    // untouched original double-residual/two-correction implementation.
    float value=-(float)q,hn=0.0f,rn=0.0f,dn=0.0f,qn=0.0f;
    #pragma unroll
    for(int j=0;j<M;++j)if(j<r) {
        float dj=__shfl_sync(mask,(float)dd,j);
        if(row) { float hj=(float)Hrow[j];value+=hj*dj;hn+=hj*hj; }
    }
    if(row){rn=value*value;dn=(float)dd*(float)dd;qn=(float)q*(float)q;}
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1) {
        hn+=__shfl_down_sync(mask,hn,offset);rn+=__shfl_down_sync(mask,rn,offset);
        dn+=__shfl_down_sync(mask,dn,offset);qn+=__shfl_down_sync(mask,qn,offset);
    }
    bool finite_d=__all_sync(mask,!row||isfinite(dd));
    float res=0.0f;
    if(lane==0)res=sqrtf(rn)/(sqrtf(hn)*sqrtf(dn)+sqrtf(qn)+1e-20f);
    res=__shfl_sync(mask,res,0);
    bool accept=__all_sync(mask,ok&&finite_d&&isfinite(res)&&res<=1e-5f);
    if(!accept)
        return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);

    if(lane==0)residual=(float)res;
    float result=(float)(anchor+dd);
    if(__any_sync(mask,row&&!isfinite(result)))
        return joint_warp_parallel_norm<M>(g,E,K,r,A,w,R,rho,out,residual,Lshared,scratch);
    if(row)out[lane]=result;
    __syncwarp(mask);
    return 0;
}
}
template<int K,int WARPS> __global__ void w1_fixed_grid_fastdiv(
 const float* weights,const int* ids,const float* gram,int* rid,int* sizes,
 const int* mapped,const float* folded,float* out,int* flags,float* residuals,
 Count* counters,int n,int E,int width,double rho,int solve,int phase,int D) {
    int lane=threadIdx.x&31, wi=threadIdx.x>>5;
    int t=blockIdx.x*WARPS+wi; if(t>=n)return;
    __shared__ TokenState<K> states[WARPS];
    __shared__ float factors[WARPS][K*K];
    __shared__ double scratch[WARPS][K*K+3*K];
    TokenState<K>& s=states[wi];
    bool ready=w1_prepare<K>(t,s,weights,ids,mapped,folded,out,rid,sizes,flags,residuals,counters,E,width,phase,solve);
    if(!ready)return;
    Count* stats=counters+(s.phase-1)*NC;
    float (&w)[K]=s.w; float (&a)[K]=s.a; int (&A)[K]=s.A; int (&R)[K]=s.R;
    int r=s.r; int& flag=s.flag; bool& noop=s.noop;
    if(s.solve && s.needed) {
        if(!lane){ atomicAdd(stats+ATTEMPTS,(Count)1); s.res=0; }
        __syncwarp();
        int f=((phase==2&&n==32&&D==32)?jora_fastdiv_candidate::joint_fastaccept<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]):joint_warp_parallel_norm<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]));
        if(!lane){
            flag=f; residuals[t]=s.res;
            if(!flag) for(int j=0;j<r;++j)a[j]=s.result[j];
            else {atomicAdd(stats+FALLBACK,(Count)1);atomicAdd(stats+(flag==2?SOLVE_BAD:COEFF_BAD),(Count)1);}
        }
    } else if(s.solve && !lane) {
        for(int i=0;i<r;++i){a[i]=0;for(int j=0;j<K;++j)if(A[j]==R[i])a[i]+=w[j];}
        noop=true;
    }
    __syncwarp(); if(lane)return;
    // Reject an unusable selector fallback rather than emit nonfinite outputs.
    for (int j=0; j<r; ++j) if (!isfinite(a[j])) {
        flags[t]=4; atomicAdd(stats+INVALID_SELECTOR, (Count)1); return;
    }
    sizes[t]=r; flags[t]=flag;
    atomicAdd(stats+ASSIGNMENTS,(Count)r);
    if (noop) atomicAdd(stats+NOOP,(Count)1);
    if (!r) atomicAdd(stats+ZERO_ROUTE,(Count)1);
    for (int j=0; j<r; ++j) {
        out[t*width+j]=a[j]; rid[t*width+j]=R[j];
        if (a[j]<0) atomicAdd(stats+NEGATIVE,(Count)1);
    }

}
extern "C" int w1_fixed_final(const float* w,const int* ids,const float* gram,
 int* retained,int* sizes,const int* mapped,const float* folded,float* out,
 int* flags,float* residual,Count* counters,int n,int E,int K,int width,
 double rho,int solve,int phase,int D,cudaStream_t stream){
 if(n<=0||E!=128||K!=8||rho!=1e-5||!(phase==1||phase==2)||
    !(solve==0||solve==1)||!(width==4||width==8)||!(D==32||D==64))return -1;
 if(phase==2&&n==32&&D==32&&solve==1) {
 w1_fixed_grid_fastdiv<8,4><<<(n+3)/4,128,0,stream>>>(w,ids,gram,retained,sizes,mapped,folded,
 out,flags,residual,counters,n,E,width,rho,solve,phase,D);
 } else {
 w1_fixed_grid<8,4><<<(n+3)/4,128,0,stream>>>(w,ids,gram,retained,sizes,mapped,folded,
 out,flags,residual,counters,n,E,width,rho,solve,phase,D);
 }
 return (int)cudaGetLastError();
}
