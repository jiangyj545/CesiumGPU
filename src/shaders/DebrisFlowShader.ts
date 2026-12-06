/**
 * DebrisFlowShader — 二维深度平均浅水（局部惯性近似）+ 泥沙侵蚀/淤积的 WebGPU compute 着色器。
 *
 * 三个入口，每步依次各 dispatch 一次（同一个 compute pass 内，dispatch 之间存储缓冲读写有隐式屏障）：
 *   1. `cs_cfl`    `@workgroup_size(256, 1, 1)` 单个工作组扫全网格：求湿润格的最大特征速度 V 与最大坡度 S，
 *                  由 CFL 条解出本步步长 dt，累加模拟时间 / 步数，写 `ctrl = [dt, time, step, V]`。
 *   2. `cs_flux`   `@workgroup_size(8, 8, 1)`  逐格算东面 / 北面两个单元面的单宽流量（m²/s），
 *                  读 `flowCur`(h) + `flowPrev`(q^{t-dt}) + `bedCur`(z) + `ctrl`(dt) → 写 `flowMid = [h, qE, qN, C]`。
 *   3. `cs_update` `@workgroup_size(8, 8, 1)`  连续方程更新 h、上风输运 hC、Takahashi 型平衡浓度侵蚀/淤积、
 *                  更新床面 z，并把着色结果写进 `rgba8unorm` storage 纹理 → 写 `flowCur`、`bedNext`。
 *
 * 状态布局（每格一个 vec4<f32>，行 0 = 南，idx = y·nx + x）：
 *   flow = [h 流深 m, hu 东面单宽流量 m²/s, hv 北面单宽流量 m²/s, C 体积浓度]
 *          （hu/hv 存在本格的 +x / +y 面上，正号 = 向东 / 向北）
 *   bed  = [z 床面高程 m, dz 累计侵蚀深度 m（正=侵蚀，负=淤积）, slopeTan 床面最陡下降坡降, wet 是否湿润]
 *   三个 flow 缓冲轮转（cur = 当前时刻 t，prev = t−dt，mid = 本步中间量）；bed 双缓冲（z 只写进另一张，避免读写竞争）。
 *
 * 公式与量纲（出处）：
 *   - 通量：Bates, Horritt & Fewtrell (2010) J. Hydrol. 387:33–45 的局部惯性近似式 (11)
 *       q^{t+dt} = [q^t − g·h_f·dt·∂(h+z)/∂x] / [1 + g·dt·n²·q^t / h_f^{7/3}]，
 *     h_f = 两格较高水面 − 较高床面（m）。本文在其上采用 de Almeida, Bates & Freer (2012) WRR 48:W03511 的
 *     θ 加权分子 θ·q^t + (1−θ)·q^{t−dt}（θ 缺省 0.7，抑制低摩擦时的棋盘振荡）；摩擦项写成半隐式
 *     分母 1 + g·dt·n²·|q^t| / h_f^{4/3}（量纲：n² [s^{2/3}/m^{1/3}]·|q| [m²/s] / h^{4/3} [m^{4/3}] = s/m · m²/s / m^{4/3}·m^{1/3}… 无量纲）。
 *     注：Bates 2010 的 (11)(14) 两式已对照原文 PDF 核实；de Almeida 2012 的 θ 形式凭公开文献常识转录
 *     （本次该文 PDF 被网络策略拦截未能复核），已在交接文档标注。
 *   - 步长：Bates 2010 式 (14) Δt_max = α·Δx/√(g·h)，α ∈ [0.2, 0.7]；这里取 cfl = 0.5，并把流速与一步重力加速
 *     一并计入：dt·(V + g·dt·S) = cfl·dx（V = max(|u|,|v|) + √(g·h) 的全场最大值，S = 湿润格最大坡降）。
 *   - 侵蚀/淤积：Takahashi (1978, 1991) 平衡浓度（线性形式）C∞ = (tanθ − tanθ_w)/(tanθ_d − tanθ_w) 钳到 [0, Cmax]，
 *     松弛 d(hC)/dt = h·(|v|/L)·(C∞ − C)（|v|/L 单位 1/s，L = 侵蚀特征长度 m），床面变化 Δz = −Δ(hC)（泥沙质量守恒）。
 *
 * uniform 结构成员全部为 vec4<f32>（Chrome 157 起 vec2 自然对齐 8 B、旧版 16 B，全 vec4 免疫）。
 */

/** `DebrisFlowParams` 的字节数（11 个 vec4：7 个参数 + 4 个过程线折点包）。 */
export const DEBRIS_FLOW_UNIFORM_BYTES = 176;

/** 三个入口共用的 uniform 结构与绑定声明（各入口只绑定自己用得到的 storage，见下方常量）。 */
const DEBRIS_FLOW_COMMON = /* wgsl */ `
struct DebrisFlowParams {
  p0: vec4<f32>,   // x=nx, y=ny, z=dx (m), w=dy (m)
  p1: vec4<f32>,   // x=dtMax 缺省步长上限 (s), y=g (m/s^2), z=theta, w=Manning n (s/m^(1/3))
  p2: vec4<f32>,   // x=hDry (m), y=Cmax, z=tan(theta_w), w=tan(theta_d)
  p3: vec4<f32>,   // x=侵蚀系数 K, y=特征长度 L (m), z=流速上限 uMax (m/s), w=CFL 系数
  p4: vec4<f32>,   // x=开边界(0/1), y=源项类型(0 无/1 入流/2 降雨), z=过程线折点数, w=常数单宽流量 (m²/s)
  p5: vec4<f32>,   // x=入流窗 x0, y=x1, z=行 y, w=降雨强度 (m/s)
  p6: vec4<f32>,   // x=着色流深满量程 (m), y=本步步长上限 (s), zw=未用
  p7: vec4<f32>,   // 过程线折点 [t0, q0, t1, q1]（t 秒, q m²/s），p7..p10 共 ≤ 8 点
  p8: vec4<f32>,
  p9: vec4<f32>,
  p10: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: DebrisFlowParams;
`;

/** `DebrisFlowParams` 的 vec4 个数（11）与过程线最大折点数（8）。 */
export const DEBRIS_FLOW_UNIFORM_VECS = 11;
export const DEBRIS_FLOW_MAX_HYDRO_POINTS = 8;

/** 状态缓冲下标：flow.x=h, .y=hu, .z=hv, .w=C；bed.x=z, .y=dz, .z=slopeTan, .w=wet。 */

/**
 * 入口 1：CFL 归约。绑定 0 = uniform，1 = flowCur(read)，2 = bedCur(read)，3 = ctrl(read_write)。
 * `ctrl = [dt, time, step, V]`；只有 0 号调用读写 ctrl（同一线程先读后写，无竞争）。
 */
export const DEBRIS_FLOW_CFL_WGSL = /* wgsl */ `
${DEBRIS_FLOW_COMMON}
@group(0) @binding(1) var<storage, read> flowCur: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bedCur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ctrl: array<vec4<f32>>;

var<workgroup> redV: array<f32, 256>;
var<workgroup> redS: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_cfl(@builtin(local_invocation_index) li: u32) {
  let nx = u32(params.p0.x);
  let ny = u32(params.p0.y);
  let n = nx * ny;
  let hDry = params.p2.x;
  let g = params.p1.y;
  var vMax = 0.0;
  var sMax = 0.0;
  // 每线程跨步 256 扫全网格：V = max(|u|,|v|) + sqrt(g*h)，仅湿润格。
  // 载流深度下限 hEff = max(h, 2·dt_prev·Σ|q|/dx)：施主四分之一规则保证 |q| ≤ h·dx/(4·dt)，
  // 上一步排空变薄的格残留旧流量，直接用 q/h 会得到虚假大速度把 dt 压到下限（与 CPU 同式）。
  var dtPrev = ctrl[0].x;
  if (ctrl[0].z < 0.5) { dtPrev = 0.0; }
  let carry = 2.0 * dtPrev / params.p0.z;
  for (var i = li; i < n; i = i + 256u) {
    let h = flowCur[i].x;
    if (h >= hDry) {
      let x = i % nx;
      let y = i / nx;
      // 显式分支而非 select：select 两侧都求值，边界处会越界读
      var huW = 0.0;
      if (x > 0u) { huW = flowCur[i - 1u].y; }
      var hvS = 0.0;
      if (y > 0u) { hvS = flowCur[i - nx].z; }
      let huE = flowCur[i].y;
      let hvN = flowCur[i].z;
      let hU = max(h, carry * (abs(huW) + abs(huE)));
      let hV = max(h, carry * (abs(hvS) + abs(hvN)));
      let au = abs(huW + huE) * 0.5 / hU;
      let av = abs(hvS + hvN) * 0.5 / hV;
      let v = max(au, av) + sqrt(g * h);
      if (v > vMax) { vMax = v; }
      let s = bedCur[i].z;
      if (s > sMax) { sMax = s; }
    }
  }
  redV[li] = vMax;
  redS[li] = sMax;
  workgroupBarrier();
  if (li != 0u) { return; }
  for (var k = 1u; k < 256u; k = k + 1u) {
    if (redV[k] > vMax) { vMax = redV[k]; }
    if (redS[k] > sMax) { sMax = redS[k]; }
  }
  // CFL：dt·(V + g·dt·S) = cfl·dx → g·S·dt^2 + V·dt − cfl·dx = 0（取正根），再与本步步长上限取小
  let cflDx = params.p3.w * params.p0.z;
  let a = g * sMax;
  var dt = params.p6.y;
  if (a > 1e-9) {
    let root = (-vMax + sqrt(vMax * vMax + 4.0 * a * cflDx)) / (2.0 * a);
    dt = min(dt, root);
  } else if (vMax > 1e-9) {
    dt = min(dt, cflDx / vMax);
  }
  if (dt < 1e-4) { dt = 1e-4; }
  // ctrl = [dt, 本步起始时间 (s), 步序号, V]；起始时间 = 上一步起始时间 + 上一步 dt（首步为 0）
  let prev = ctrl[0];
  var tStart = 0.0;
  if (prev.z >= 0.5) { tStart = prev.y + prev.x; }
  ctrl[0] = vec4<f32>(dt, tStart, prev.z + 1.0, vMax);
}
`;

/**
 * 入口 2：通量。绑定 0 = uniform，1 = flowCur(read)，2 = flowPrev(read)，3 = bedCur(read)，
 * 4 = ctrl(read)，5 = flowMid(write)。
 */
export const DEBRIS_FLOW_FLUX_WGSL = /* wgsl */ `
${DEBRIS_FLOW_COMMON}
@group(0) @binding(1) var<storage, read> flowCur: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> flowPrev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bedCur: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ctrl: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> flowMid: array<vec4<f32>>;

// 单元面流量（Bates 2010 式 (11) + θ 加权分子）；dt / dx 由调用处传入
fn faceFlux(hL: f32, zL: f32, hR: f32, zR: f32, qt: f32, qtm1: f32, dt: f32, dx: f32) -> f32 {
  let hDry = params.p2.x;
  if (hL < hDry && hR < hDry) {
    return 0.0;
  }
  let etaL = zL + hL;
  let etaR = zR + hR;
  let hf = max(etaL, etaR) - max(zL, zR);
  if (hf <= 0.0) {
    return 0.0;
  }
  let g = params.p1.y;
  let theta = params.p1.z;
  let n = params.p1.w;
  let slope = (etaR - etaL) / dx;
  let fr = 1.0 + g * dt * n * n * abs(qt) / pow(hf, 1.3333333333333333);
  var q = (theta * qt + (1.0 - theta) * qtm1 - g * hf * dt * slope) / fr;
  // 流速上限 + 「施主四分之一规则」：一格四個面每步最多各排出施主 1/4 的水，保证 h ≥ 0
  let hOut = select(hR, hL, q >= 0.0);
  let lim = min(hf * params.p3.z, 0.25 * hOut * dx / dt);
  return clamp(q, -lim, lim);
}

@compute @workgroup_size(8, 8, 1)
fn cs_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.p0.x);
  let ny = u32(params.p0.y);
  if (gid.x >= nx || gid.y >= ny) {
    return;
  }
  let idx = gid.y * nx + gid.x;
  let dt = ctrl[0].x;
  let dx = params.p0.z;
  let dy = params.p0.w;
  let c = flowCur[idx];
  let p = flowPrev[idx];
  let z = bedCur[idx].x;
  let openB = params.p4.x > 0.5;
  // 东面：x = nx-1 处是域边界。固壁 = 0；开边界 = 透明边界：用同一公式重算紧邻内侧面的流量
  // （若用「同态幽灵格」，水面坡度为 0、边界面没有动量来源，流量恒 0 → 水在边界格堆积）
  var qE = 0.0;
  if (gid.x < nx - 1u) {
    qE = faceFlux(c.x, z, flowCur[idx + 1u].x, bedCur[idx + 1u].x, c.y, p.y, dt, dx);
  } else if (openB) {
    qE = faceFlux(flowCur[idx - 1u].x, bedCur[idx - 1u].x, c.x, z, flowCur[idx - 1u].y, flowPrev[idx - 1u].y, dt, dx);
  }
  // 北面同理
  var qN = 0.0;
  if (gid.y < ny - 1u) {
    qN = faceFlux(c.x, z, flowCur[idx + nx].x, bedCur[idx + nx].x, c.z, p.z, dt, dy);
  } else if (openB) {
    qN = faceFlux(flowCur[idx - nx].x, bedCur[idx - nx].x, c.x, z, flowCur[idx - nx].z, flowPrev[idx - nx].z, dt, dy);
  }
  flowMid[idx] = vec4<f32>(c.x, qE, qN, c.w);
}
`;

/**
 * 入口 3：更新 + 侵蚀/淤积 + 着色。绑定 0 = uniform，1 = flowMid(read)，2 = bedCur(read)，3 = ctrl(read)，
 * 4 = flowCur(write)，5 = bedNext(write)，6 = colorTex(storage texture, rgba8unorm, write)，7 = bed0(read，每格初始 z)。
 */
export const DEBRIS_FLOW_UPDATE_WGSL = /* wgsl */ `
${DEBRIS_FLOW_COMMON}
@group(0) @binding(1) var<storage, read> flowMid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bedCur: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ctrl: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> flowCur: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> bedNext: array<vec4<f32>>;
@group(0) @binding(6) var colorTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(7) var<storage, read> bed0: array<f32>;

// 过程线折点（p7..p10 = [t0, q0, t1, q1] …，共 ≤ 8 点）：取第 i 点的时间 / 单宽流量
fn ptT(i: u32) -> f32 {
  if (i < 2u) { return select(params.p7.x, params.p7.z, i == 1u); }
  if (i < 4u) { return select(params.p8.x, params.p8.z, i == 3u); }
  if (i < 6u) { return select(params.p9.x, params.p9.z, i == 5u); }
  return select(params.p10.x, params.p10.z, i == 7u);
}
fn ptQ(i: u32) -> f32 {
  if (i < 2u) { return select(params.p7.y, params.p7.w, i == 1u); }
  if (i < 4u) { return select(params.p8.y, params.p8.w, i == 3u); }
  if (i < 6u) { return select(params.p9.y, params.p9.w, i == 5u); }
  return select(params.p10.y, params.p10.w, i == 7u);
}
// 分段线性过程线 q(t)（m²/s）：两端之外取端值；折点数为 0 = 常数 p4.w（与 CPU 侧 hydrographValue 同式）
fn hydroQ(t: f32) -> f32 {
  let n = min(8u, u32(params.p4.z + 0.5));
  if (n == 0u) { return params.p4.w; }
  if (t <= ptT(0u)) { return ptQ(0u); }
  for (var k = 1u; k < n; k = k + 1u) {
    let a = ptT(k - 1u);
    let c = ptT(k);
    if (t <= c) {
      let b = ptQ(k - 1u);
      let d = ptQ(k);
      return select(d, b + (d - b) * (t - a) / (c - a), c > a);
    }
  }
  return ptQ(n - 1u);
}

// 着色：干床面 = 山体阴影（固定光自正西上方：南北向沟谷西翼暗 / 东翼亮）× 高程着色的土色，叠侵蚀红 / 淤积绿；
// 湿润格流深蓝→白（按 C 加一点土黄），< 15 cm 的薄膜水按深度混入床面色（降雨模式不致一片纯蓝盖住地形）
fn shade(h: f32, c: f32, dz: f32, gx: f32, gy: f32, z: f32) -> vec4<f32> {
  let hDry = params.p2.x;
  let nrm = normalize(vec3<f32>(-gx, -gy, 1.0));
  let lam = clamp(dot(nrm, normalize(vec3<f32>(-0.7, 0.0, 0.71))), 0.0, 1.0);
  let hi = clamp((z - 60.0) / 450.0, 0.0, 1.0);
  // 引擎的大气 / 灰雾会把屏幕色抬底（线性 0.05 → 屏幕 ~0.46），线性低对比会被压平；用立方响应在线性域拉开明暗
  let base = mix(vec3<f32>(0.55, 0.45, 0.33), vec3<f32>(0.72, 0.70, 0.66), hi) * (0.14 + 0.82 * lam * lam * lam);
  let ero = mix(base, vec3<f32>(1.0, 0.22, 0.12), clamp(dz / 0.5, 0.0, 1.0));
  let bed = mix(ero, vec3<f32>(0.25, 0.95, 0.35), clamp(-dz / 0.5, 0.0, 1.0));
  if (h < hDry) {
    return vec4<f32>(bed, 1.0);
  }
  let full = max(0.1, params.p6.x);
  let t = clamp(h / full, 0.0, 1.0);
  let water = mix(vec3<f32>(0.05, 0.28, 0.95), vec3<f32>(1.0, 1.0, 1.0), pow(t, 0.6));
  let muddy = mix(water, vec3<f32>(0.78, 0.62, 0.38), clamp(c / 0.6, 0.0, 1.0) * 0.55);
  let cover = sqrt(clamp(h / 0.15, 0.0, 1.0));
  return vec4<f32>(mix(bed, muddy, cover), 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.p0.x);
  let ny = u32(params.p0.y);
  if (gid.x >= nx || gid.y >= ny) {
    return;
  }
  let idx = gid.y * nx + gid.x;
  let x = gid.x;
  let y = gid.y;
  let dt = ctrl[0].x;
  let dx = params.p0.z;
  let dy = params.p0.w;
  let hDry = params.p2.x;
  let m = flowMid[idx];
  let b = bedCur[idx];

  // ── 连续方程：h^{n+1} = h + dt·(−∇·q + 源)；西 / 南面流量取邻居的 +x / +y 面（显式分支防越界读）。
  // 域的西 / 南边：固壁 = 0；开边界 = 本格东 / 北面流量（透明边界，与东 / 北边的重算法对称）──
  let openB = params.p4.x > 0.5;
  var qW = 0.0;
  if (x > 0u) { qW = flowMid[idx - 1u].y; } else if (openB) { qW = m.y; }
  var qS = 0.0;
  if (y > 0u) { qS = flowMid[idx - nx].z; } else if (openB) { qS = m.z; }
  let div = (qW - m.y) / dx + (qS - m.z) / dy;
  // 源：降雨 = 全域 p5.w (m/s)；入流 = 窗口格 + 过程线 q(t)/dx（t = 本步起始时间）
  let srcKind = u32(params.p4.y + 0.5);
  var src = 0.0;
  if (srcKind == 2u) {
    src = params.p5.w;
  } else if (srcKind == 1u) {
    if (x >= u32(params.p5.x + 0.5) && x <= u32(params.p5.y + 0.5) && y == u32(params.p5.z + 0.5)) {
      src = hydroQ(ctrl[0].y) / dx;
    }
  }
  var hNew = m.x + dt * (div + src);
  if (hNew < 0.0) { hNew = 0.0; }

  // ── 泥沙上风输运：面通量 = q·C_上风格（m²/s），(hC)^{adv} = hC + dt·(−∇·(q C_up)) ──
  // 域边界的邻居取本格（零梯度；边界面上固壁时 q 已为 0，不影响）
  var cE = m.w; var cN = m.w; var cW = m.w; var cS = m.w;
  if (x < nx - 1u) { cE = flowMid[idx + 1u].w; }
  if (y < ny - 1u) { cN = flowMid[idx + nx].w; }
  if (x > 0u) { cW = flowMid[idx - 1u].w; }
  if (y > 0u) { cS = flowMid[idx - nx].w; }
  let fsE = m.y * select(cE, m.w, m.y > 0.0);
  let fsW = qW * select(m.w, cW, qW > 0.0);
  let fsN = m.z * select(cN, m.w, m.z > 0.0);
  let fsS = qS * select(m.w, cS, qS > 0.0);
  var hcAdv = m.x * m.w + dt * ((fsW - fsE) / dx + (fsS - fsN) / dy);
  if (hcAdv < 0.0) { hcAdv = 0.0; }

  // ── 床面最陡下降坡降（中心差分，边界单侧）与平衡浓度 C∞ ──
  // ── 床面最陡下降坡降 max(0, max四邻 (z − z_邻)/d) 与平衡浓度 C∞（坑底为 0 → 只淤积，自愈）──
  var zW = b.x; var zE = b.x; var zS = b.x; var zN = b.x;
  if (x > 0u) { zW = bedCur[idx - 1u].x; }
  if (x < nx - 1u) { zE = bedCur[idx + 1u].x; }
  if (y > 0u) { zS = bedCur[idx - nx].x; }
  if (y < ny - 1u) { zN = bedCur[idx + nx].x; }
  // 中心差分梯度（着色用）与最陡下降坡降（平衡浓度用）
  var sxc = dx; var syc = dy;
  if (x > 0u && x < nx - 1u) { sxc = 2.0 * dx; }
  if (y > 0u && y < ny - 1u) { syc = 2.0 * dy; }
  let gx = (zE - zW) / sxc;
  let gy = (zN - zS) / syc;
  var drop = 0.0;
  drop = max(drop, (b.x - zW) / dx);
  drop = max(drop, (b.x - zE) / dx);
  drop = max(drop, (b.x - zS) / dy);
  drop = max(drop, (b.x - zN) / dy);
  let slopeTan = max(0.0, drop);
  let cStar = clamp((slopeTan - params.p2.z) / (params.p2.w - params.p2.z), 0.0, params.p2.y);

  // ── 侵蚀 / 淤积：d(hC) = K·dt·(|v|/L)·(C∞·h − hC)，Δz = −Δ(hC) ──
  let hMid = max(hNew, hDry);
  let u = 0.5 * (qW + m.y) / hMid;
  let v = 0.5 * (qS + m.z) / hMid;
  let speed = sqrt(u * u + v * v);
  var k = 0.0;
  if (hNew >= hDry) {
    k = min(1.0, params.p3.x * dt * speed / max(0.1, params.p3.y));
  }
  let dHc = k * (cStar * hNew - hcAdv);
  let hcNew = hcAdv + dHc;
  let cNew = select(0.0, hcNew / hNew, hNew > 0.0);

  // 床面：dz 精确累计（量级小、f32 不丢增量），z 每步由 z0 − dz 重算（不累加，免得 ~100 m 量级的 f32 舍入吞掉增量）
  let dzNew = b.y + dHc;
  flowCur[idx] = vec4<f32>(hNew, m.y, m.z, cNew);
  bedNext[idx] = vec4<f32>(bed0[idx] - dzNew, dzNew, slopeTan, select(0.0, 1.0, hNew >= hDry));
  textureStore(colorTex, vec2<i32>(i32(x), i32(y)), shade(hNew, cNew, b.y + dHc, gx, gy, bed0[idx] - dzNew));
}
`;
