// Independent exact-arithmetic-path specialization. Frozen source remains read-only.
#include "fastdiv.cu"

template<int M>
__device__ int joint_exact_row4(const float* g, int E, int K,
    const int* A, const float* w, const int* R, double rho,
    float* out, float& residual, float* Lshared, double* scratch) {
    static_assert(M == 4, "Exact row4 specialization");
    const int r = 4;
    const unsigned mask = 0xffffffffu;
    const int linear_thread = threadIdx.x + blockDim.x *
        (threadIdx.y + blockDim.y * threadIdx.z);
    const int lane = linear_thread & 31;
    const bool row = lane < r;

    double anchor = 0.0;
    unsigned removed = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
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
        for (int j = 0; j < 8; ++j) {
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


template<int K,int WARPS> __global__ void w1_fixed_grid_exact_row4(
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
        int f=((phase==2&&n==32&&D==32)?jora_decode_fastaccept_detail::joint_fastaccept<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]):(r==4?joint_exact_row4<4>(gram,E,K,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi]):joint_warp_parallel_norm<K>(gram,E,K,r,A,w,R,rho,s.result,s.res,factors[wi],scratch[wi])));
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

extern "C" int w1_fixed_exact_row4(const float* w,const int* ids,const float* gram,
 int* retained,int* sizes,const int* mapped,const float* folded,float* out,
 int* flags,float* residual,Count* counters,int n,int E,int K,int width,
 double rho,int solve,int phase,int D,cudaStream_t stream){
 if(n<=0||E!=128||K!=8||rho!=1e-5||!(phase==1||phase==2)||
    !(solve==0||solve==1)||!(width==4||width==8)||!(D==32||D==64))return -1;
 // Preserve the prior fastdiv domain VERBATIM, including its rounding behavior.
 // The new specialization is used only in original full-refinement domain.
 if(!solve||(phase==2&&n==32&&D==32))
  return w1_fixed_final(w,ids,gram,retained,sizes,mapped,folded,out,flags,
                       residual,counters,n,E,K,width,rho,solve,phase,D,stream);
 w1_fixed_grid_exact_row4<8,4><<<(n+3)/4,128,0,stream>>>(w,ids,gram,retained,sizes,
 mapped,folded,out,flags,residual,counters,n,E,width,rho,solve,phase,D);
 return (int)cudaGetLastError();
}


