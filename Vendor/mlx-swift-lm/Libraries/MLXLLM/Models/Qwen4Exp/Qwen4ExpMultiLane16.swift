// Copyright © 2026 Eigen Labs / Darkbloom.
// Wave 19 Clean QuadLane: W=12/16 Multi-Lane Decode Core (applegpu_g17s, 0 B spill, <= 16 KiB TGP, 0-ULP bit-exact).
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpMultiLane16 {
  static let multiLanePrecheckEnabled: Bool = {
    let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTILANE_PRECHECK"]?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return ["1", "true", "on", "yes"].contains(r ?? "")
  }()

  private static let lock = NSLock()
  private static let launchLock = NSLock()
  nonisolated(unsafe) private static var okDense = Set<Int>()
  nonisolated(unsafe) private static var okHC = Set<Int>()
  nonisolated(unsafe) private static var okMoE = Set<Int>()
  nonisolated(unsafe) private static var cache = [String: MLXFast.MLXFastKernel.Launch]()

  static func isMultiLaneReady(width: Int) -> Bool {
    lock.withLock {
      okDense.contains(width) && okHC.contains(width)
        && okMoE.contains(width) && Qwen4ExpGDNDeferred.isMultiStepVerified(width)
    }
  }

  private static func cached(_ k: String, _ b: () -> MLXFast.MLXFastKernel.Launch) -> MLXFast.MLXFastKernel.Launch {
    launchLock.withLock {
      if let h = cache[k] { return h }
      let l = b(); if cache.count < 128 { cache[k] = l }; return l
    }
  }
  private static func rndBF(_ sh: [Int], _ seed: UInt64) -> MLXArray {
    MLXRandom.normal(sh, key: MLXRandom.key(seed)).asType(.bfloat16)
  }
  private static func bitEq(_ a: [MLXArray], _ b: [MLXArray]) -> Bool {
    guard !a.isEmpty, a.count == b.count else { return false }
    return (try? withError { err -> Bool in
      var c = [MLXArray]()
      for i in 0 ..< a.count {
        guard a[i].shape == b[i].shape, a[i].dtype == b[i].dtype else { return false }
        let wt: DType = a[i].dtype.size == 4 ? .uint32 : .uint16
        c.append(arrayEqual(a[i].view(dtype: wt), b[i].view(dtype: wt)))
      }
      try err.check(); try checkedEval(c)
      return c.allSatisfy { $0.item(Bool.self) }
    }) ?? false
  }
  private static func isQ8Affine(_ l: Linear?) -> QuantizedLinear? {
    guard let q = l as? QuantizedLinear, q.bits == 8, q.groupSize == 64, q.mode == .affine, q.biases != nil else { return nil }
    return q
  }

  // MARK: HC Norm + Down/Inject Projection (`W = 12, 16`, 54 GPR, 0 B spill, <= 16 KiB TGP)

  private static let hcNPHeader: String = {
    var s = qwen4HCActHeader; s += "\n"
    s += """
using namespace metal;
#define QU _Pragma("clang loop unroll(full)")
#define QD _Pragma("clang loop unroll(disable)")
static_assert(alignof(packed_uint2)==4&&alignof(packed_ushort4)==2,"a");
template<typename T,int N>
inline void hc_lw(const device uint* w,const device T* sc,const device T* bs,
  uint r0,uint col,thread uchar4(&q)[N/4],thread float& s,thread float& b){
  uint p=r0*8192u+col;
  if constexpr (N==8){uint2 pw=uint2(*(const device packed_uint2*)(w+p/4u));q[0]=as_type<uchar4>(pw.x);q[1]=as_type<uchar4>(pw.y);}
  else q[0]=as_type<uchar4>(w[p/4u]);
  uint g=p/64u; s=float(sc[g]); b=float(bs[g]);
}
template<typename T,typename WT,int W,int N,bool H>
inline void hc_sub_ml(const device T* hy,const device T* br,const device T* ij,const device WT* wt,
  const device uint* w,const device T* sc,const device T* bs,device T* cb,device T* ac,
  threadgroup float* pt,uint r0,uint sg,uint lane,float rlo,float rhi,bool bf){
  constexpr int PB=8,BLK=8192/(32*N),PASS=BLK/PB,OWN=(W+7)/8;
  static_assert(PASS*PB==BLK&&W*PB<=128,"g");
  float acc[OWN]; QU for(int o=0;o<OWN;++o) acc[o]=0.0f;
  QD for(int p=0;p<PASS;++p){
    if(bf||p>0) threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lb=sg,col=((uint(p*PB)+lb)*32u+lane)*uint(N),st=col>>11,cs=col&2047u;
    uchar4 q[N/4]; float s,b; hc_lw<T,N>(w,sc,bs,r0,col,q,s,b);
    float wf[N]; QU for(int k=0;k<N;++k) wf[k]=1.0f+float(wt[col+uint(k)]);
    QD for(int t=0;t<W;++t){
      float rts=simd_broadcast(t<8?rlo:rhi,ushort((t&7)*4+int(st)));
      const device T* ht=hy+uint(t)*8192u,*bt=br+uint(t)*2048u;
      T gts=(ij+uint(t)*4u)[st];
      float4 xv[N/4]; float sum=0.0f;
      QU for(int j=0;j<N/4;++j){
        vec<T,4> h0=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(ht+col+uint(j*4))));
        vec<T,4> b0=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(bt+cs+uint(j*4))));
        QU for(int k=0;k<4;++k){T wv=b0[k]*gts;T hv=h0[k]+wv;float scv=float(hv)*rts;float out=scv*wf[j*4+k];float fv=float(T(out));xv[j][k]=fv;sum+=fv;}
      }
      float dot=0.0f; QU for(int j=0;j<N/4;++j) for(int k=0;k<4;++k) dot+=xv[j][k]*q[j][k];
      pt[(uint(t)*uint(PB)+lb)*32u+lane]=s*dot+sum*b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    QU for(int o=0;o<OWN;++o){uint oi=uint(o*8)+sg;if(oi<uint(W))QU for(int i=0;i<PB;++i)acc[o]+=pt[(oi*uint(PB)+uint(i))*32u+lane];}
  }
  QU for(int o=0;o<OWN;++o){
    uint oi=uint(o*8)+sg;
    if(oi<uint(W)){
      float red=simd_sum(acc[o]);
      if(lane==0u){
        T v=T(red);
        cb[oi*260u+(N==8?0u:256u)+r0]=v;
        if(N==8) ac[oi*256u+r0]=hca_activate(v);
      }
    }
  }
}
"""
    s += "\n"; return s
  }()

  private static let hcNPContig = MLXFast.metalKernel(
    name: "qwen4_hc_np_ml",
    inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
    outputNames: ["hidden", "normed", "combined", "act"],
    source: """
static_assert((W==12||W==16)&&(DOWN_TGS==32||DOWN_TGS==64),"p");
constexpr int PE=(W==12?12:16)*8*32;
constexpr uint CPT=64u/uint(DOWN_TGS),SGS=uint(DOWN_TGS)/4u;
uint tg=threadgroup_position_in_grid.y,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
float eps_v=eps[0],inv_v=inv[0]; threadgroup float pt[PE];
bool is_d=tg<uint(DOWN_TGS); uint my_s=is_d?(tg/SGS):4u,my_g0=is_d?((tg%SGS)*CPT):0u;
QD for(uint ts=sg;ts<uint(W*4);ts+=8u){
  uint tok=ts>>2,st=ts&3u;
  const device T* hp=hyper+tok*8192u,*bp=branch+tok*2048u,*ip=inject+tok*4u;
  device T* hd=hidden+tok*8192u,*nr=normed+tok*8192u;
  T g=ip[st]; bool sv=is_d&&(st==my_s); T hs[CPT][4]; float mp=0.0f;
  QD for(uint g16=0u;g16<16u;++g16){
    uint bo=(g16*32u+lane)*4u,ho=st*2048u+bo;
    vec<T,4> bv=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(bp+bo)));
    vec<T,4> hyv=as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(hp+ho)));
    vec<T,4> hv; float tot=0.0f;
    QU for(int i=0;i<4;++i){T wv=bv[i]*g;T h=hyv[i]+wv;hv[i]=h;float y=float(h);float sq=y*y;tot=sq+tot;}
    if(sv&&g16>=my_g0&&g16<my_g0+CPT){*(device packed_ushort4*)(hd+ho)=as_type<ushort4>(hv);uint ci=g16-my_g0;QU for(int i=0;i<4;++i)hs[ci][i]=hv[i];}
    float ps=simd_sum(tot); if(lane==g16)mp=ps;
  }
  float mean=simd_sum(mp)*inv_v; float shifted=mean+eps_v; float r=metal::precise::rsqrt(shifted); if(lane==0u)pt[ts]=r;
  if(sv){QU for(uint ci=0u;ci<CPT;++ci){uint ho=st*2048u+((my_g0+ci)*32u+lane)*4u;vec<T,4> nv;QU for(int i=0;i<4;++i){float sc=float(hs[ci][i])*r;float fc=1.0f+float(weight[ho+uint(i)]);nv[i]=T(sc*fc);}*(device packed_ushort4*)(nr+ho)=as_type<ushort4>(nv);}}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float r0=pt[lane],r1=(lane<uint((W-8)*4))?pt[32u+lane]:0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);
if(is_d){
  constexpr int RPT=256/DOWN_TGS;
  QD for(int sp=0;sp<RPT;++sp) hc_sub_ml<T,WT,W,8,HOIST>(hyper,branch,inject,weight,down_w,down_s,down_b,combined,act,pt,tg*uint(RPT)+uint(sp),sg,lane,r0,r1,sp>0);
}else{
  hc_sub_ml<T,WT,W,4,HOIST>(hyper,branch,inject,weight,inject_w,inject_s,inject_b,combined,act,pt,tg-uint(DOWN_TGS),sg,lane,r0,r1,false);
}
""",
    header: hcNPHeader, ensureRowContiguous: true)

  // MARK: HC Upmix 8-SG/TG + Fused `mixed_sums` (`W = 12, 16`)

  private static let hcUpHeader: String = {
    var s = upmixHeader; s += "\n"
    if Qwen4ExpLaneSums.on("quad") { s += Qwen4ExpLaneSums.header; s += "\n" }
    return s
  }()

  private static func makeHCUpKernel(sums: Bool) -> MLXFast.MLXFastKernel {
    let ins = ["combined", "w", "scales", "biases", "normed", "act"]
    var outs = ["mixed", "injection"]
    if sums { outs.append("mixed_sums") }
    let red = Qwen4ExpLaneSums.on("quad")
      ? "const T up=T(qwen4_lane_sum<16>(v,lane));"
      : "T up=T(0);_Pragma(\"clang loop unroll(full)\")for(int i=0;i<16;++i){T r=T(simd_sum(v[i]));up=lane==uint(i)?r:up;}"
    let td = sums ? "threadgroup T tg_m[4][8];" : "", ts = sums ? "tg_m[lt][sg]=mv;" : ""
    let et = sums ? "threadgroup_barrier(mem_flags::mem_threadgroup);if(sg==0u&&lane<4u){float s8=0.0f;_Pragma(\"clang loop unroll(full)\")for(int j=0;j<8;++j)s8+=float(tg_m[lane][j]);mixed_sums[(uint(ch)*4u+lane)*256u+tg]=s8;}if(ch+1<W/4)threadgroup_barrier(mem_flags::mem_threadgroup);" : ""
    let src = """
static_assert(W==12||W==16,"W");
uint tg=threadgroup_position_in_grid.y,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
if(tg==256u){if(sg==0u)for(uint idx=lane;idx<uint(W*4);idx+=32u){uint tok=idx>>2,st=idx&3u;T g=hcu_sigmoid(combined[tok*260u+256u+st]/T(4.0f));injection[idx]=T(2.0f)*g;}return;}
uint col=tg*8u+sg,lt=(lane>>2)&3u,ls=lane&3u; \(td)
uchar4 lo[4],hi[4]; float sc[4],bs[4];
_Pragma("clang loop unroll(full)")for(int s=0;s<4;++s){
  uint row=col+uint(s)*2048u; uint2 wd=uint2(*(const device packed_uint2*)(w+row*64u+lane*2u));
  lo[s]=as_type<uchar4>(wd.x);hi[s]=as_type<uchar4>(wd.y);sc[s]=float(scales[row*4u+(lane>>3)]);bs[s]=float(biases[row*4u+(lane>>3)]);
}
#pragma clang loop unroll(disable)
for(int ch=0;ch<W/4;++ch){
  const device T* ap=act+uint(ch)*1024u; T sv=T(0); if(lane<16u)sv=normed[(uint(ch)*4u+lt)*8192u+col+ls*2048u]; float v[16];
  _Pragma("clang loop unroll(full)")for(int t=0;t<4;++t){
    const device packed_ushort4* a=(const device packed_ushort4*)(ap+uint(t)*256u+lane*8u);
    vec<T,4> a0=as_type<vec<T,4>>(ushort4(a[0])),a1=as_type<vec<T,4>>(ushort4(a[1])); float xv[8],sum=0.0f;
    for(int i=0;i<4;++i){sum+=a0[i];xv[i]=a0[i];} for(int i=0;i<4;++i){sum+=a1[i];xv[4+i]=a1[i];}
    _Pragma("clang loop unroll(full)")for(int s=0;s<4;++s){float acc=0.0f;for(int i=0;i<4;++i)acc+=xv[i]*lo[s][i];for(int i=0;i<4;++i)acc+=xv[4+i]*hi[s][i];v[t*4+s]=sc[s]*acc+sum*bs[s];}
  }
  \(red)
  T lf=(hcu_sigmoid(up)*sv)+T(0);
  float l1=quad_broadcast(float(lf),ushort(1)),l2=quad_broadcast(float(lf),ushort(2)),l3=quad_broadcast(float(lf),ushort(3));
  if(ls==0u&&lane<16u){T tot=lf;tot=T(l1)+tot;tot=T(l2)+tot;tot=T(l3)+tot;T mv=tot*T(0.25f);mixed[(uint(ch)*4u+lt)*2048u+col]=mv;\(ts)}
  \(et)
}
"""
    return MLXFast.metalKernel(name: sums ? "qwen4_hc_up_ml_sum" : "qwen4_hc_up_ml",
      inputNames: ins, outputNames: outs, source: src, header: hcUpHeader, ensureRowContiguous: true)
  }

  private static let hcUpContigSums = makeHCUpKernel(sums: true)
  private static let hcUpContigNoSums = makeHCUpKernel(sums: false)

  // MARK: Dense Q8 Multi-Lane Tile (`TC = 12 / 16, R = 1`)

  private static let mlLaneSumsKernel = MLXFast.metalKernel(
    name: "qwen4_ml_lane_sums", inputNames: ["x"], outputNames: ["sums"],
    source: """
uint i=thread_position_in_grid.x; if(i>=uint(TC)*(K_SIZE/8u))return;
uint t=i/(K_SIZE/8u),c=i%(K_SIZE/8u);
const device packed_ushort4* a=(const device packed_ushort4*)(x+t*K_SIZE+c*8u);
float4 u=float4(as_type<vec<T,4>>(ushort4(a[0]))),v=float4(as_type<vec<T,4>>(ushort4(a[1])));
float s=0.0f;for(int j=0;j<4;++j)s+=u[j];for(int j=0;j<4;++j)s+=v[j];sums[i]=s;
""",
    header: "\n", ensureRowContiguous: true)

  private static func makeQ8Kernel(sums: Bool) -> MLXFast.MLXFastKernel {
    let ins = sums ? ["x", "sums", "w", "scales", "biases"] : ["x", "w", "scales", "biases"]
    let sE = sums ? "float sum=sums[uint(t)*(K_SIZE/8u)+(col>>3)];" : "float sum=0.0f;for(int j=0;j<4;++j)sum+=u[j];for(int j=0;j<4;++j)sum+=v[j];"
    var h = Qwen4ExpLaneSums.header; h += "\n"
    let src = """
static_assert(alignof(packed_uint2)==4&&alignof(packed_ushort4)==2&&K_SIZE%256==0&&N_SIZE%4==0&&(TC==12||TC==16),"s");
uint lane=thread_index_in_simdgroup,row=threadgroup_position_in_grid.z*4u+simdgroup_index_in_threadgroup;
float res[TC]={}; uint2 nw=uint2(*(const device packed_uint2*)(w+row*(K_SIZE/4u)+lane*2u));
T ns=scales[row*(K_SIZE/64u)+(lane>>3)],nb=biases[row*(K_SIZE/64u)+(lane>>3)];
#pragma clang loop unroll(disable)
for(uint k=0;k<uint(K_SIZE);k+=256u){
  uint col=k+lane*8u; half4 lo=half4(as_type<uchar4>(nw.x)),hi=half4(as_type<uchar4>(nw.y));
  float s=float(ns),b=float(nb);
  if(k+256u<uint(K_SIZE)){nw=uint2(*(const device packed_uint2*)(w+row*(K_SIZE/4u)+(col+256u)/4u));ns=scales[row*(K_SIZE/64u)+(col+256u)/64u];nb=biases[row*(K_SIZE/64u)+(col+256u)/64u];}
  #pragma clang loop unroll(disable)
  for(int t=0;t<TC;++t){
    const device packed_ushort4* a=(const device packed_ushort4*)(x+uint(t)*uint(K_SIZE)+col);
    float4 u=float4(as_type<vec<T,4>>(ushort4(a[0]))),v=float4(as_type<vec<T,4>>(ushort4(a[1]))); \(sE)
    float d8=0.0f;for(int j=0;j<4;++j)d8+=u[j]*float(lo[j]);for(int j=0;j<4;++j)d8+=v[j]*float(hi[j]);
    res[t]+=s*d8+sum*b;
  }
}
float fl[16];_Pragma("clang loop unroll(full)")for(int t=0;t<16;++t)fl[t]=(t<TC)?res[t]:0.0f;
float val=qwen4_lane_sum<16>(fl,lane); if(lane<uint(TC))y[lane*uint(N_SIZE)+row]=T(val);
"""
    return MLXFast.metalKernel(name: sums ? "qwen4_ml_q8_r1_s" : "qwen4_ml_q8_r1",
      inputNames: ins, outputNames: ["y"], source: src, header: h, ensureRowContiguous: true)
  }

  private static let q8Dense = makeQ8Kernel(sums: false)
  private static let q8Sums = makeQ8Kernel(sums: true)

  // MARK: MoE Multi-Lane Core (`W = 12 / 16`, 128 Unique Slots)

  private static let mlRouterKernel = MLXFast.metalKernel(
    name: "qwen4_ml_router_gemv", inputNames: ["x", "w"], outputNames: ["y"],
    source: """
static_assert(W==12||W==16,"W");
uint lane=thread_index_in_simdgroup,n=threadgroup_position_in_grid.y*4u+simdgroup_index_in_threadgroup;
if(n>=uint(N))return; const device T* mat=w+size_t(n)*uint(K); float res[W]={}; int bn=int(lane)*4;
#pragma clang loop unroll(disable)
for(int i=0;i<K/128;++i){
  metal::vec<T,4> wv=*(const device metal::vec<T,4>*)(mat+bn);
  #pragma clang loop unroll(disable)
  for(int r=0;r<W;++r){metal::vec<T,4> xv=*(const device metal::vec<T,4>*)(x+size_t(r)*uint(K)+bn);res[r]+=wv[0]*float(xv[0]);res[r]+=wv[1]*float(xv[1]);res[r]+=wv[2]*float(xv[2]);res[r]+=wv[3]*float(xv[3]);}
  bn+=128;
}
#pragma clang loop unroll(disable)
for(int r=0;r<W;++r){float a=res[r];for(ushort sn=16;sn>=1;sn>>=1)a+=simd_shuffle_down(a,sn);if(lane==0u)y[size_t(r)*uint(N)+n]=static_cast<T>(a);}
""",
    header: "\n", ensureRowContiguous: true)

  private static let mlRouteKernel = MLXFast.metalKernel(
    name: "qwen4_ml_dedup_route", inputNames: ["logits"],
    outputNames: ["ids_out", "scores_out", "u_info", "u_ranks", "u_count"],
    source: """
static_assert(W==12||W==16,"W");
uint sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup,tid=sg*32u+lane;
threadgroup uint tg_ids[128],sg_cnt[8][8]; threadgroup atomic_uint tg_m[256],tg_rl[256],tg_rh[256];
atomic_store_explicit(&tg_m[tid],0u,memory_order_relaxed);
atomic_store_explicit(&tg_rl[tid],0u,memory_order_relaxed);
atomic_store_explicit(&tg_rh[tid],0u,memory_order_relaxed);
#pragma clang loop unroll(disable)
for(uint tok=sg;tok<uint(W);tok+=8u){
  float v0[4],v1[4]; const device T* in=logits+size_t(tok)*256u;
  for(int i=0;i<4;++i){v0[i]=float(in[int(lane)*4+i]);v1[i]=float(in[(32+int(lane))*4+i]);}
  float m0=-metal::numeric_limits<float>::max(),m1=m0;
  for(int i=0;i<4;++i){m0=m0<v0[i]?v0[i]:m0;m1=m1<v1[i]?v1[i]:m1;}
  m0=simd_max(m0);m1=simd_max(m1);
  float mx=simd_max(lane==0u?m0:(lane==1u?m1:-metal::numeric_limits<float>::infinity())),n0=0.0f,n1=0.0f;
  for(int i=0;i<4;++i){v0[i]=metal::fast::exp(v0[i]-mx);n0+=v0[i];v1[i]=metal::fast::exp(v1[i]-mx);n1+=v1[i];}
  n0=simd_sum(n0);n1=simd_sum(n1); float inv=1.0f/simd_sum(lane==0u?n0:(lane==1u?n1:0.0f)); uint keys[8];
  for(int i=0;i<4;++i){keys[i]=(as_type<uint>(float(bfloat(v0[i]*inv)))|uint(int(lane)*4+i))+1u;keys[4+i]=(as_type<uint>(float(bfloat(v1[i]*inv)))|uint((32+int(lane))*4+i))+1u;}
  uint own=0u;
  for(int rk=0;rk<8;++rk){uint b=0u;for(int j=0;j<8;++j)b=max(b,keys[j]);uint w=simd_max(b);for(int j=0;j<8;++j)if(keys[j]==w)keys[j]=0u;if(int(lane)==7-rk)own=w-1u;}
  float pr=as_type<float>(own&0xFFFF0000u); bfloat dn=bfloat(0.0f);
  for(int o=0;o<8;++o)dn=bfloat(float(dn)+simd_shuffle(pr,ushort(o)));
  if(lane<8u){uint e=own&0xFFFFu;ids_out[tok*8u+lane]=e;scores_out[tok*8u+lane]=bfloat(pr/float(dn));tg_ids[tok*8u+lane]=e;}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(tid<uint(W*8)){
  uint tok=tid>>3,rk=tid&7u,e=tg_ids[tid]; atomic_fetch_or_explicit(&tg_m[e],1u<<tok,memory_order_relaxed);
  if(tok<8u)atomic_fetch_or_explicit(&tg_rl[e],rk<<(4u*tok),memory_order_relaxed);
  else atomic_fetch_or_explicit(&tg_rh[e],rk<<(4u*(tok-8u)),memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint m=atomic_load_explicit(&tg_m[tid],memory_order_relaxed),cnt=popcount(m),bk=(cnt>=8u)?0u:(8u-cnt),lo=0u,lm=(1u<<lane)-1u;
_Pragma("clang loop unroll(full)")for(uint b=0u;b<8u;++b){bool mt=(cnt!=0u)&&(bk==b);uint bt=uint(simd_vote::vote_t(simd_ballot(mt)));if(mt)lo=popcount(bt&lm);if(lane==0u)sg_cnt[b][sg]=popcount(bt);}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0u){
  uint c0=sg_cnt[lane>>3][lane&7u],p0=simd_prefix_exclusive_sum(c0);sg_cnt[lane>>3][lane&7u]=p0;uint s0=simd_broadcast(p0+c0,ushort(31));
  uint c1=sg_cnt[4u+(lane>>3)][lane&7u],p1=simd_prefix_exclusive_sum(c1);sg_cnt[4u+(lane>>3)][lane&7u]=s0+p1;if(lane==31u)u_count[0]=s0+p1+c1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(cnt!=0u){uint oi=sg_cnt[bk][sg]+lo;u_info[oi]=tid|(m<<8u);u_ranks[oi*2u]=atomic_load_explicit(&tg_rl[tid],memory_order_relaxed);u_ranks[oi*2u+1u]=atomic_load_explicit(&tg_rh[tid],memory_order_relaxed);}
""",
    header: "\n", ensureRowContiguous: true)

  private static let mlMoEHeader: String = {
    var s = Qwen4ExpMoEFrontDedup.frontDedupHeader
    s += "\n"; s += Qwen4ExpLaneSums.header
    s += "\n"; s += Qwen4ExpMagicDecode.define
    s += "\n"
    s += """
static_assert(alignof(packed_uint2)==4&&alignof(packed_ushort4)==2,"a");
template<typename T> inline void ml_sh8(const device T* xp,half4 gl,half4 gh,half4 ul,half4 uh,
  float gs,float gb,float us,float ub,thread float& ga,thread float& ua){
  const device packed_ushort4* xa=(const device packed_ushort4*)xp; float sum=0.0f,ag=0.0f,au=0.0f;
  {float4 vx=float4(as_type<vec<T,4>>(ushort4(xa[0])));sum+=vx[0];sum+=vx[1];sum+=vx[2];sum+=vx[3];
   _Pragma("clang loop unroll(full)")for(int i=0;i<4;++i){ag+=vx[i]*float(gl[i]);au+=vx[i]*float(ul[i]);}}
  {float4 vx=float4(as_type<vec<T,4>>(ushort4(xa[1])));sum+=vx[0];sum+=vx[1];sum+=vx[2];sum+=vx[3];
   _Pragma("clang loop unroll(full)")for(int i=0;i<4;++i){ag+=vx[i]*float(gh[i]);au+=vx[i]*float(uh[i]);}}
  ga+=gs*ag+sum*gb; ua+=us*au+sum*ub;
}
template<typename T> inline void ml_rt4(const device T* xp,uint2 gw,uint2 uw,T gs,T gb,T us,T ub,thread float& ga,thread float& ua){
  const device packed_ushort4* xa=(const device packed_ushort4*)xp; float sum=0.0f,ag=0.0f,au=0.0f;
  #pragma clang loop unroll(disable)
  for(int j=0;j<4;++j){
    float4 vx=float4(as_type<vec<T,4>>(ushort4(xa[j]))); sum+=vx[0]+vx[1]+vx[2]+vx[3];
    float x0=vx[0],x1=vx[1]/16.0f,x2=vx[2]/256.0f,x3=vx[3]/4096.0f;
    uint sh=uint(j&1)*16u,wg=((j<2)?gw.x:gw.y)>>sh,wu=((j<2)?uw.x:uw.y)>>sh;
#if QWEN4_MAGIC_DECODE
    ag+=(x0*qwen4_magic_u(wg&0xfu)+x1*qwen4_magic_u(wg&0xf0u)+x2*qwen4_magic_u(wg&0xf00u)+x3*qwen4_magic_u(wg&0xf000u));
    au+=(x0*qwen4_magic_u(wu&0xfu)+x1*qwen4_magic_u(wu&0xf0u)+x2*qwen4_magic_u(wu&0xf00u)+x3*qwen4_magic_u(wu&0xf000u));
#else
    ag+=(x0*(wg&0xfu)+x1*(wg&0xf0u)+x2*(wg&0xf00u)+x3*(wg&0xf000u));
    au+=(x0*(wu&0xfu)+x1*(wu&0xf0u)+x2*(wu&0xf00u)+x3*(wu&0xf000u));
#endif
  }
  ga+=float(gs)*ag+sum*float(gb); ua+=float(us)*au+sum*float(ub);
}
inline void ml_upk4(uint2 pk,thread half4* hw){
  ushort4 ws=as_type<ushort4>(pk);
  _Pragma("clang loop unroll(full)")for(int j=0;j<4;++j){
#if QWEN4_MAGIC_DECODE
    hw[j]=half4(half(qwen4_magic_u(uint(ws[j])&0xfu)),half(qwen4_magic_u(uint(ws[j])&0xf0u)),half(qwen4_magic_u(uint(ws[j])&0xf00u)),half(qwen4_magic_u(uint(ws[j])&0xf000u)));
#else
    hw[j]=half4(half(uint(ws[j])&0xfu),half(uint(ws[j])&0xf0u),half(uint(ws[j])&0xf00u),half(uint(ws[j])&0xf000u));
#endif
  }
}
template<typename T,int R> inline T ml_tdot(const device T* xp,const thread half4(*hw)[4],const thread float* sc,const thread float* bs,uint lane){
  const device packed_ushort4* xa=(const device packed_ushort4*)xp; float sum=0.0f,ag[R]={};
  #pragma clang loop unroll(disable)
  for(int j=0;j<4;++j){
    vec<T,4> vx=as_type<vec<T,4>>(ushort4(xa[j])); sum+=float(((vx[0]+vx[1])+vx[2])+vx[3]);
    float x0=float(vx[0]),x1=float(vx[1])/16.0f,x2=float(vx[2])/256.0f,x3=float(vx[3])/4096.0f;
    _Pragma("clang loop unroll(full)")for(int r=0;r<R;++r){half4 w=hw[r][j];ag[r]+=(x0*float(w[0])+x1*float(w[1])+x2*float(w[2])+x3*float(w[3]));}
  }
  float acc[R]={};_Pragma("clang loop unroll(full)")for(int r=0;r<R;++r)acc[r]+=sc[r]*ag[r]+sum*bs[r];
  return T(qwen4_lane_sum<R>(acc,lane));
}
template<typename T,int R,int W> inline void ml_tsh8(const device T* xs,const device uint* ws,const device T* ss,const device T* bs,uint r0,uint lane,threadgroup T* sv){
  half4 l0[R],h0[R],l1[R],h1[R]; T s0[R],b0[R],s1[R],b1[R];
  _Pragma("clang loop unroll(full)")for(int r=0;r<R;++r){
    uint row=r0+uint(r),p0=row*128u+lane*2u,g0=row*4u+(lane>>4);
    uint2 pw0=uint2(*(const device packed_uint2*)(ws+p0)),pw1=uint2(*(const device packed_uint2*)(ws+p0+64u));
    l0[r]=half4(as_type<uchar4>(pw0.x));h0[r]=half4(as_type<uchar4>(pw0.y));l1[r]=half4(as_type<uchar4>(pw1.x));h1[r]=half4(as_type<uchar4>(pw1.y));
    s0[r]=ss[g0];b0[r]=bs[g0];s1[r]=ss[g0+2u];b1[r]=bs[g0+2u];
  }
  #pragma clang loop unroll(disable)
  for(int t=0;t<W;++t){
    float acc[R]={}; const device T* xt=xs+uint(t)*512u+lane*8u;
    for(int blk=0;blk<2;++blk){
      const device packed_ushort4* xa=(const device packed_ushort4*)(xt+uint(blk)*256u);
      float4 v0=float4(as_type<vec<T,4>>(ushort4(xa[0]))),v1=float4(as_type<vec<T,4>>(ushort4(xa[1])));
      float sum=0.0f;sum+=v0[0];sum+=v0[1];sum+=v0[2];sum+=v0[3];sum+=v1[0];sum+=v1[1];sum+=v1[2];sum+=v1[3];
      _Pragma("clang loop unroll(full)")for(int r=0;r<R;++r){
        half4 lo=blk==0?l0[r]:l1[r],hi=blk==0?h0[r]:h1[r]; T sc=blk==0?s0[r]:s1[r],bb=blk==0?b0[r]:b1[r];
        float d=0.0f;for(int i=0;i<4;++i)d+=v0[i]*float(lo[i]);for(int i=0;i<4;++i)d+=v1[i]*float(hi[i]);
        acc[r]+=float(sc)*d+sum*float(bb);
      }
    }
    T val=T(qwen4_lane_sum<R>(acc,lane)); if(lane<uint(R))sv[uint(t)*uint(R)+lane]=val;
  }
}
"""
    s += "\n"; return s
  }()

  private static let mlFrontDense = MLXFast.metalKernel(
    name: "qwen4_ml_front",
    inputNames: ["x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r", "s_r", "b_r", "u_info", "u_ranks", "u_count"],
    outputNames: ["y", "yl", "yr"],
    source: """
static_assert(W==12||W==16,"W");
uint tile=threadgroup_position_in_grid.z,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
if(tile<128u){
  uint orow=tile*4u+sg; int gi=int(orow)*16+int(lane>>4);
  const device uint8_t* g8=(const device uint8_t*)w_g+size_t(orow)*2048u+size_t(lane)*8u,*u8=(const device uint8_t*)w_u+size_t(orow)*2048u+size_t(lane)*8u;
  #pragma clang loop unroll(disable)
  for(int t0=0;t0<W;t0+=4){
    float gt[4]={},up[4]={};
    #pragma clang loop unroll(disable)
    for(int k=0;k<2048;k+=256){
      int q=gi+(k>>7); uint2 gw=uint2(*(const device packed_uint2*)(g8+k)),uw=uint2(*(const device packed_uint2*)(u8+k));
      half4 gl=half4(as_type<uchar4>(gw.x)),gh=half4(as_type<uchar4>(gw.y)),ul=half4(as_type<uchar4>(uw.x)),uh=half4(as_type<uchar4>(uw.y));
      float gs=float(s_g[q]),gb=float(b_g[q]),us=float(s_u[q]),ub=float(b_u[q]);
      _Pragma("clang loop unroll(full)")for(int dt=0;dt<4;++dt)ml_sh8<T>(x+size_t(t0+dt)*2048u+size_t(k)+size_t(lane)*8u,gl,gh,ul,uh,gs,gb,us,ub,gt[dt],up[dt]);
    }
    float fl[8]={gt[0],gt[1],gt[2],gt[3],up[0],up[1],up[2],up[3]};
    float s=qwen4_lane_sum<8>(fl,lane),uv=simd_shuffle_down(s,ushort(4));
    if(lane<4u){T gv=T(s);T sgv=DedupSharedSigmoid()(gv);T av=gv*sgv;T uvt=T(uv);y[size_t(t0+int(lane))*512u+orow]=av*uvt;}
  }
  return;
}
if(tile==128u){
  if(sg!=0u)return;
  #pragma clang loop unroll(disable)
  for(int t0=0;t0<W;t0+=4){
    float acc[4]={};
    #pragma clang loop unroll(disable)
    for(int k=0;k<2048;k+=128){
      half4 w4=half4(as_type<uchar4>(w_l[(k>>2)+int(lane)])); int q=(k>>6)+int(lane>>4); float sc=float(s_l[q]),bs=float(b_l[q]);
      _Pragma("clang loop unroll(full)")for(int dt=0;dt<4;++dt){
        float4 vx=float4(as_type<vec<T,4>>(ushort4(*(const device packed_ushort4*)(x+size_t(t0+dt)*2048u+size_t(k)+size_t(lane)*4u))));
        float sum=0.0f,ac=0.0f;sum+=vx[0];sum+=vx[1];sum+=vx[2];sum+=vx[3];ac+=vx[0]*float(w4[0]);ac+=vx[1]*float(w4[1]);ac+=vx[2]*float(w4[2]);ac+=vx[3]*float(w4[3]);
        acc[dt]+=sc*ac+sum*bs;
      }
    }
    float v=qwen4_lane_sum<4>(acc,lane); if(lane<4u)yl[t0+int(lane)]=T(v);
  }
  return;
}
uint ti=tile-129u,u=ti>>7; if(u>=u_count[0])return;
uint orow=(ti&127u)*4u+sg,info=u_info[u],ridx=(info&0xFFu)*1024u+orow,rem=(info>>8u)&0xFFFFu,rlo=u_ranks[u*2u],rhi=u_ranks[u*2u+1u];
while(rem!=0u){
  uint pt=0u,cnt=0u; _Pragma("clang loop unroll(full)")for(uint i=0;i<4u;++i)if(rem!=0u){pt|=(ctz(rem)<<(i*4u));rem&=rem-1u;cnt+=1u;}
  float g0=0,u0=0,g1=0,u1=0,g2=0,u2=0,g3=0,u3=0;
  #pragma clang loop unroll(disable)
  for(int k=0;k<2048;k+=512){
    const device uint8_t* g8=(const device uint8_t*)w_r+size_t(ridx)*1024u+size_t(lane)*8u+size_t(k>>1);
    size_t q=size_t(ridx)*32u+size_t(lane>>2)+size_t(k>>6);
    uint2 gw=uint2(*(const device packed_uint2*)g8),uw=uint2(*(const device packed_uint2*)(g8+512u*1024u));
    T gs=s_r[q],gb=b_r[q],us=s_r[q+512u*32u],ub=b_r[q+512u*32u];
    size_t xl=size_t(k)+size_t(lane)*16u;
    ml_rt4<T>(x+size_t(pt&15u)*2048u+xl,gw,uw,gs,gb,us,ub,g0,u0);
    if(cnt>1u)ml_rt4<T>(x+size_t((pt>>4u)&15u)*2048u+xl,gw,uw,gs,gb,us,ub,g1,u1);
    if(cnt>2u)ml_rt4<T>(x+size_t((pt>>8u)&15u)*2048u+xl,gw,uw,gs,gb,us,ub,g2,u2);
    if(cnt>3u)ml_rt4<T>(x+size_t((pt>>12u)&15u)*2048u+xl,gw,uw,gs,gb,us,ub,g3,u3);
  }
  float fl[8]={g0,g1,g2,g3,u0,u1,u2,u3},s8=qwen4_lane_sum<8>(fl,lane),u8=simd_shuffle_down(s8,ushort(4));
  if(lane<cnt){uint t=(pt>>(lane*4u))&15u,rk=(t<8u)?((rlo>>(4u*t))&0xFu):((rhi>>(4u*(t-8u)))&0xFu);T gv=T(s8);T sgv=DedupSharedSigmoid()(gv);T av=gv*sgv;T uvt=T(u8);yr[size_t(t*8u+rk)*512u+orow]=av*uvt;}
}
""",
    header: mlMoEHeader, ensureRowContiguous: true)

  private static let mlTailDense = MLXFast.metalKernel(
    name: "qwen4_ml_tail",
    inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "w_r", "s_r", "b_r", "scores", "gate", "u_info", "u_ranks", "u_count"],
    outputNames: ["y"],
    source: """
static_assert(W==12||W==16,"W"); constexpr int R=2,S=4; constexpr uint N=2048u;
uint n=threadgroup_position_in_grid.z*uint(R),sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
threadgroup T slv[W*8*R],shv[W*R]; uint tot=u_count[0]+1u,base=0u,ph=0u;
#pragma clang loop unroll(disable)
while(base<tot){
  uint item=base+((ph&1u)==0u?sg:(uint(S)-1u-sg)); base+=uint(S); ph+=1u; if(item>=tot)break;
  if(item==0u) ml_tsh8<T,R,W>(xs,w_s,s_s,b_s,n,lane,shv);
  else{
    uint u=item-1u,info=u_info[u],eid=info&0xFFu,rem=(info>>8u)&0xFFFFu,rlo=u_ranks[u*2u],rhi=u_ranks[u*2u+1u],fst=eid*N+n;
    float sc[R],bs[R]; half4 hw[R][4];
    _Pragma("clang loop unroll(full)")for(int r=0;r<R;++r){uint p=(fst+uint(r))*64u+lane*2u,g=(fst+uint(r))*8u+(lane>>2);ml_upk4(uint2(*(const device packed_uint2*)(w_r+p)),hw[r]);sc[r]=float(s_r[g]);bs[r]=float(b_r[g]);}
    while(rem!=0u){
      uint tok=ctz(rem);rem&=rem-1u;uint rk=(tok<8u)?((rlo>>(4u*tok))&0xFu):((rhi>>(4u*(tok-8u)))&0xFu),sl=tok*8u+rk;
      T v=ml_tdot<T,R>(xr+sl*512u+lane*16u,hw,sc,bs,lane); if(lane<uint(R))slv[sl*uint(R)+lane]=T(float(v)*float(scores[sl]));
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0u&&lane<uint(W*R)){
  uint t=lane/uint(R),r=lane%uint(R); T acc=T(0.0f);
  _Pragma("clang loop unroll(full)")for(uint k=0u;k<8u;++k)acc=T(float(acc)+float(slv[(t*8u+k)*uint(R)+r]));
  const T sgv=DedupSharedSigmoid()(gate[t]); const T wt_sh=sgv*shv[t*uint(R)+r];
  y[t*N+n+r]=acc+wt_sh;
}
""",
    header: mlMoEHeader, ensureRowContiguous: true)

  // MARK: Runtime Entrypoints (`W = 12 / 16`)

  static func referenceLaneSums(_ x: MLXArray, tokens: Int, kSize: Int) -> MLXArray? {
    guard x.shape == [1, tokens, kSize], x.dtype == .bfloat16, kSize % 8 == 0 else { return nil }
    let tot = tokens * (kSize / 8), gx = ((tot + 255) / 256) * 256
    return cached("s_\(tokens)_\(kSize)") {
      mlLaneSumsKernel.prepare(template: [("T", DType.bfloat16), ("K_SIZE", kSize), ("TC", tokens)],
        grid: (gx, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[tot]], outputDTypes: [.float32])
    }([x]).first
  }

  static func applyDenseQ8(
    _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray,
    tokens: Int, precomputedSums: MLXArray? = nil
  ) -> MLXArray? {
    guard (tokens == 12 || tokens == 16), x.ndim == 3, x.dim(0) == 1, x.dim(1) == tokens, x.dtype == .bfloat16, weight.ndim == 2 else { return nil }
    let k = x.dim(2), n = weight.dim(0)
    guard k % 256 == 0, n % 4 == 0, weight.dim(1) == k / 4 else { return nil }
    let hs = precomputedSums != nil
    let l = cached("q8_\(tokens)_\(k)_\(n)_\(hs ? 1 : 0)") {
      (hs ? q8Sums : q8Dense).prepare(
        template: [("T", DType.bfloat16), ("K_SIZE", k), ("N_SIZE", n), ("TC", tokens)],
        grid: (32, 4, n / 4), threadGroup: (32, 4, 1), outputShapes: [[1, tokens, n]], outputDTypes: [.bfloat16])
    }
    var a = [x]; if let s = precomputedSums { a.append(s) }; a += [weight, scales, biases]
    return l(a).first
  }

  static func applyDenseQ8(_ x: MLXArray, linear: QuantizedLinear, tokens: Int, precomputedSums: MLXArray? = nil) -> MLXArray? {
    guard linear.bits == 8, linear.groupSize == 64, linear.mode == .affine, linear.bias == nil, let b = linear.biases else { return nil }
    return applyDenseQ8(x, weight: linear.weight, scales: linear.scales, biases: b, tokens: tokens, precomputedSums: precomputedSums)
  }

  static func applyNormProjectMultiLane(
    tokens: Int, hyper: MLXArray, branch: MLXArray, inject: MLXArray, mixer: Qwen4ExpGatedResidual, downTGs: Int = 64
  ) -> (hidden: MLXArray, normed: MLXArray, combined: MLXArray, act: MLXArray)? {
    guard (tokens == 12 || tokens == 16), mixer.useCombine,
      let d = isQ8Affine(mixer.inputMixWeightDown), let db = d.biases,
      let j = isQ8Affine(mixer.blockInjectWeight), let jb = j.biases,
      hyper.shape == [1, tokens, 8192], branch.shape == [1, tokens, 2048], inject.shape == [1, tokens, 4]
    else { return nil }
    let wt = mixer.hcNorm.weight.dtype
    let l = cached("np_\(tokens)_\(downTGs)_\(wt)") {
      hcNPContig.prepare(
        template: [("T", DType.bfloat16), ("WT", wt), ("W", tokens), ("DOWN_TGS", downTGs), ("HOIST", Qwen4ExpHCWindowHoist.enabled)],
        grid: (256, downTGs + 4, 1), threadGroup: (256, 1, 1),
        outputShapes: [[1, tokens, 8192], [1, tokens, 8192], [1, tokens, 260], [1, tokens, 256]],
        outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
    }
    let eps = ResidualRMSNorm.Constants.shared.epsilon(mixer.hcNorm.eps)
    let inv = MLXArray([Float(1.0 / 2048.0)])
    let o = l([hyper, branch, inject, mixer.hcNorm.weight, eps, inv, d.weight, d.scales, db, j.weight, j.scales, jb])
    guard o.count == 4 else { return nil }
    return (o[0], o[1], o[2], o[3])
  }

  static func applyUpmixMultiLane(
    tokens: Int, combined: MLXArray, normed: MLXArray, act: MLXArray, mixer: Qwen4ExpGatedResidual, emitSums: Bool = true
  ) -> (mixed: MLXArray, injection: MLXArray, mixedSums: MLXArray?)? {
    guard (tokens == 12 || tokens == 16), let u = isQ8Affine(mixer.inputMixWeightUp), let ub = u.biases,
      combined.shape == [1, tokens, 260], normed.shape == [1, tokens, 8192], act.shape == [1, tokens, 256]
    else { return nil }
    let l = cached("up_\(tokens)_\(emitSums ? 1 : 0)") {
      let oS = emitSums ? [[1, tokens, 2048], [1, tokens, 4], [tokens * 256]] : [[1, tokens, 2048], [1, tokens, 4]]
      let oD: [DType] = emitSums ? [.bfloat16, .bfloat16, .float32] : [.bfloat16, .bfloat16]
      return (emitSums ? hcUpContigSums : hcUpContigNoSums).prepare(
        template: [("T", DType.bfloat16), ("W", tokens)], grid: (256, 257, 1), threadGroup: (256, 1, 1), outputShapes: oS, outputDTypes: oD)
    }
    let o = l([combined, u.weight, u.scales, ub, normed, act])
    guard o.count == (emitSums ? 3 : 2) else { return nil }
    return (o[0], o[1], emitSums ? o[2] : nil)
  }

  static func applyRouterGEMV(_ x: MLXArray, weight: MLXArray, tokens: Int) -> MLXArray? {
    guard (tokens == 12 || tokens == 16), x.shape == [1, tokens, 2048], weight.shape == [256, 2048] else { return nil }
    return cached("rtr_\(tokens)") {
      mlRouterKernel.prepare(template: [("T", DType.bfloat16), ("K", 2048), ("N", 256), ("W", tokens)],
        grid: (32, 256, 1), threadGroup: (32, 4, 1), outputShapes: [[1, tokens, 256]], outputDTypes: [.bfloat16])
    }([x, weight]).first
  }

  static func applyDedupRoute(_ logits: MLXArray, tokens: Int)
    -> (ids: MLXArray, scores: MLXArray, uInfo: MLXArray, uRanks: MLXArray, uCount: MLXArray)?
  {
    guard (tokens == 12 || tokens == 16), logits.shape == [1, tokens, 256] else { return nil }
    let o = cached("rte_\(tokens)") {
      mlRouteKernel.prepare(template: [("T", DType.bfloat16), ("W", tokens)], grid: (256, 1, 1), threadGroup: (256, 1, 1),
        outputShapes: [[tokens, 8], [tokens, 8], [128], [256], [1]], outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32])
    }([logits])
    guard o.count == 5 else { return nil }
    return (o[0], o[1], o[2], o[3], o[4])
  }

  static func applyDedupFront(
    _ x: MLXArray, block: Qwen35SparseMoeBlock, tokens: Int, uInfo: MLXArray, uRanks: MLXArray, uCount: MLXArray
  ) -> (shared: MLXArray, sharedGate: MLXArray, routed: MLXArray)? {
    guard (tokens == 12 || tokens == 16), x.shape == [1, tokens, 2048],
      let g = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
      let u = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 4),
      let gl = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: 4),
      g.bits == 8, g.groupSize == 128, u.bits == 8, u.groupSize == 128, gl.bits == 8, gl.groupSize == 64,
      let bk = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([1, 8], dtype: .uint32)),
      bk.gateUp.bits == 4, bk.gateUp.groupSize == 64
    else { return nil }
    let l = cached("fr_\(tokens)") {
      mlFrontDense.prepare(
        template: [("T", DType.bfloat16), ("W", tokens)], grid: (32, 4, 129 + tokens * 8 * 128), threadGroup: (32, 4, 1),
        outputShapes: [[tokens, 512], [tokens], [tokens * 8, 512]], outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
    }
    let a: [MLXArray] = [
      x, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, gl.weight, gl.scales, gl.biases,
      bk.gateUp.weight, bk.gateUp.scales, bk.gateUp.biases, uInfo, uRanks, uCount,
    ]
    let o = l(a); guard o.count == 3 else { return nil }
    return (o[0], o[1], o[2])
  }

  static func applyDedupTail(
    shared: MLXArray, sharedGate: MLXArray, routed: MLXArray, scores: MLXArray,
    block: Qwen35SparseMoeBlock, tokens: Int, uInfo: MLXArray, uRanks: MLXArray, uCount: MLXArray
  ) -> MLXArray? {
    guard (tokens == 12 || tokens == 16),
      let sh = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.downProj, rows: 4),
      sh.bits == 8, sh.groupSize == 128,
      let bk = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([1, 8], dtype: .uint32)),
      bk.down.bits == 4, bk.down.groupSize == 64
    else { return nil }
    let l = cached("tl_\(tokens)") {
      mlTailDense.prepare(
        template: [("T", DType.bfloat16), ("W", tokens)], grid: (32, 4, 1024), threadGroup: (32, 4, 1),
        outputShapes: [[1, tokens, 2048]], outputDTypes: [.bfloat16])
    }
    let a: [MLXArray] = [
      shared, sh.weight, sh.scales, sh.biases, routed, bk.down.weight, bk.down.scales, bk.down.biases,
      scores, sharedGate, uInfo, uRanks, uCount,
    ]
    return l(a).first
  }

  // MARK: Load-Time 0-ULP Self-Checks (`W = 12, 16`)

  static func prepareMultiLane(model: Qwen4ExpTextModel, widths: [Int] = [12, 16]) {
    guard multiLanePrecheckEnabled || CBv2MTPCopyPrefixScope.multiLaneTargetLanes > 2 else { return }
    guard Device.defaultDevice().deviceType == .gpu,
      let gdn = model.model.layers.first(where: { $0.linearAttn != nil })?.linearAttn,
      let attn = model.model.layers.first(where: { $0.selfAttn != nil })?.selfAttn,
      let l0 = model.model.layers.first
    else { return }
    let gdnOK = Qwen4ExpGDNDeferred.multiStepSelfCheck(gdn, stepsList: widths)
    for w in widths where w == 12 || w == 16 {
      let dOK = (try? withError { err -> Bool in
        var bks: [(MLXArray, MLXArray, MLXArray, Int)] = []
        if let qkv = isQ8Affine(gdn.inProjQKV), let qkvb = qkv.biases,
          let z = isQ8Affine(gdn.inProjZ), let zb = z.biases,
          let bp = isQ8Affine(gdn.inProjB), let bpb = bp.biases,
          let ap = isQ8Affine(gdn.inProjA), let apb = ap.biases
        {
          let fw = concatenated([qkv.weight, z.weight, bp.weight, ap.weight], axis: 0)
          let fs = concatenated([qkv.scales, z.scales, bp.scales, ap.scales], axis: 0)
          let fb = concatenated([qkvb, zb, bpb, apb], axis: 0)
          try checkedEval([fw, fs, fb]); bks.append((fw, fs, fb, 2048))
        }
        if let o = isQ8Affine(gdn.outProj), let ob = o.biases { bks.append((o.weight, o.scales, ob, 4096)) }
        if let q = isQ8Affine(attn.qProj), let qb = q.biases, let k = isQ8Affine(attn.kProj), let kb = k.biases,
          let v = isQ8Affine(attn.vProj), let vb = v.biases, let ix = isQ8Affine(attn.indexer.indexQKProj), let ixb = ix.biases
        {
          let fw = concatenated([q.weight, k.weight, v.weight, ix.weight[0 ..< 128]], axis: 0)
          let fs = concatenated([q.scales, k.scales, v.scales, ix.scales[0 ..< 128]], axis: 0)
          let fb = concatenated([qb, kb, vb, ixb[0 ..< 128]], axis: 0)
          try checkedEval([fw, fs, fb]); bks.append((fw, fs, fb, 2048))
        }
        guard !bks.isEmpty else { return false }
        for (bi, bk) in bks.enumerated() {
          let x = rndBF([1, w, bk.3], UInt64(0x6300 + w * 16 + bi))
          try checkedEval([x])
          guard let sm = referenceLaneSums(x, tokens: w, kSize: bk.3),
            let g1 = applyDenseQ8(x, weight: bk.0, scales: bk.1, biases: bk.2, tokens: w),
            let g2 = applyDenseQ8(x, weight: bk.0, scales: bk.1, biases: bk.2, tokens: w, precomputedSums: sm)
          else { return false }
          let rl = QuantizedLinear(weight: bk.0, bias: nil, scales: bk.1, biases: bk.2, groupSize: 64, bits: 8, mode: .affine)
          var rr = [MLXArray](); for t in 0 ..< w { rr.append(Qwen4ExpAffineQMM.apply(rl, x[0..., t ..< (t + 1)], tile: true)) }
          let ref = concatenated(rr, axis: 1); try err.check()
          guard bitEq([ref, ref], [g1, g2]) else { return false }
        }
        return true
      }) ?? false
      if dOK { lock.withLock { _ = okDense.insert(w) } }

      let hOK = (try? withError { err -> Bool in
        let m = l0.attnHyperConnection; guard let ij = m.blockInjectWeight else { return false }
        let h = rndBF([1, w, 8192], UInt64(0x6400 + w * 4 + 1)), b = rndBF([1, w, 2048], UInt64(0x6400 + w * 4 + 2))
        let g = (sigmoid(rndBF([1, w, 4], UInt64(0x6400 + w * 4 + 3))) * 2).asType(.bfloat16)
        try checkedEval([h, b, g])
        guard let np = applyNormProjectMultiLane(tokens: w, hyper: h, branch: b, inject: g, mixer: m),
          let up = applyUpmixMultiLane(tokens: w, combined: np.combined, normed: np.normed, act: np.act, mixer: m),
          let gs = up.mixedSums, let rs = referenceLaneSums(up.mixed, tokens: w, kSize: 2048)
        else { return false }
        var rH = [MLXArray](), rN = [MLXArray](), rC = [MLXArray](), rA = [MLXArray](), rM = [MLXArray](), rI = [MLXArray]()
        let eps = ResidualRMSNorm.Constants.shared.epsilon(m.hcNorm.eps), inv = MLXArray([Float(1.0 / 2048.0)])
        for c in 0 ..< (w / 4) {
          let rg = c * 4 ..< (c * 4 + 4), hc = h[0..., rg], bc = b[0..., rg], gc = g[0..., rg]
          guard let pl = m.fusedPlan(hc),
            let nO = Qwen4ExpHCFused.normHybrid(pl, hyper: hc, branch: bc, inject: gc, residual: true, norm: m.hcNorm, eps: eps, inverse: inv, down: m.inputMixWeightDown, injection: ij, tokenGrouped: nil, act: true), let nA = nO.act,
            let fl = Qwen4ExpHCFused.apply(pl, hyper: hc, pending: (branch: bc, injection: gc), norm: m.hcNorm, down: m.inputMixWeightDown, injection: ij)
          else { return false }
          rH.append(nO.hidden); rN.append(nO.normed); rC.append(nO.combined); rA.append(nA); rM.append(fl.1); rI.append(fl.2)
        }
        try err.check()
        return bitEq([concatenated(rH, axis: 1), concatenated(rN, axis: 1), concatenated(rC, axis: 1), concatenated(rA, axis: 1), concatenated(rM, axis: 1), concatenated(rI, axis: 1), rs],
          [np.hidden, np.normed, np.combined, np.act, up.mixed, up.injection, gs])
      }) ?? false
      if hOK { lock.withLock { _ = okHC.insert(w) } }

      let mOK = (try? withError { err -> Bool in
        let blk = l0.mlp, x = rndBF([1, w, 2048], UInt64(0x6500 + w)); try checkedEval([x])
        guard let lg = applyRouterGEMV(x, weight: blk.gate.weight, tokens: w), let rt = applyDedupRoute(lg, tokens: w),
          let fr = applyDedupFront(x, block: blk, tokens: w, uInfo: rt.uInfo, uRanks: rt.uRanks, uCount: rt.uCount),
          let tl = applyDedupTail(shared: fr.shared, sharedGate: fr.sharedGate, routed: fr.routed, scores: rt.scores, block: blk, tokens: w, uInfo: rt.uInfo, uRanks: rt.uRanks, uCount: rt.uCount)
        else { return false }
        var rL = [MLXArray](), rO = [MLXArray]()
        for t in 0 ..< w {
          let xt = x[0..., t ..< (t + 1)]
          guard let lt = Qwen4ExpRouterGEMV.apply(blk.gate, xt) else { return false }
          rL.append(lt); rO.append(blk(xt))
        }
        try err.check()
        return bitEq([concatenated(rL, axis: 1), concatenated(rO, axis: 1)], [lg, tl])
      }) ?? false
      if mOK { lock.withLock { _ = okMoE.insert(w) } }
      FileHandle.standardError.write(Data("[qwen4-multilane16] W=\(w): gdn=\(gdnOK) dense=\(dOK) hc=\(hOK) moe=\(mOK)\n".utf8))
    }
  }
}
