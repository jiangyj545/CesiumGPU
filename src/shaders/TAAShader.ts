/**
 * TAAShader — 时域抗锯齿（TAA）resolve 全屏 pass 的 WGSL 与 UBO 布局常量。
 *
 * 设计稿：`.omc/plans/tier3/wave2-taa.md` §5.3（布局）与 §5.4（WGSL 要点）。
 *
 * 数据流（`TAAPass` 使用）：
 *   currTex（本帧抖动场景色） + histTex（上一帧 resolve 写的历史） + gDepth + gWorld
 *   → 3×3（或 cross）加权 gather → 三分支重投影（天空 / 近 / 远）→ YCoCg 盒裁剪
 *   → 与历史混合 → 同时写 `@location(0)` 显示输出与 `@location(1)` 历史。
 *
 * 坐标约定（§3.4 / §5.4）：
 *  - 片元里一切从 `@builtin(position)`（像素中心，y 向下）推；
 *  - 深度线性化 `D = P[14] / (depth + P[10])`（视轴深度，归一化 ECEF）；
 *  - 重投影全程相机相对：近处走「深度重建 + `curViewRotT`/`camDelta`」，
 *    远处只用 worldPos 的视轴深度、位置沿像素中心射线重建（同一条相机相对链），
 *    天空只按旋转。
 *
 * 着色器硬规矩：入口点每个参数 / 返回结构成员都带 `@location` 或 `@builtin`；
 * 只用 `textureLoad` / `textureSampleLevel`；`let` 不重赋值；标识符避开保留字
 *（`in` / `out` / `ref` / `target`）。
 */

/** TaaParams 成员的字节偏移（与下方 WGSL struct 逐字段一致，见设计稿 §5.3 表）。 */
export const TAA_PARAMS_OFFSETS = {
  prevViewRotProj: 0,
  curViewRotT: 64,
  camDelta: 128,
  prevCamHi: 144,
  prevCamLo: 160,
  projParams: 176,
  viewport: 192,
  jitter: 208,
  blend: 224,
  misc: 240,
  debugView: 256,
  movingLimits: 272,
} as const;

/** TaaParams uniform struct 大小；= TAAPass 参数 UBO 的 createBuffer 大小（全 vec4 / mat4x4）。 */
export const TAA_PARAMS_UBO_SIZE = 288;

/**
 * 参数 + 资源绑定。成员全部 vec4 / mat4x4——两种 vec2 对齐规则下布局一致
 *（`tests/shaders/uniformLayoutSweep.spec.ts` 的守卫口径）。
 */
const TAA_PARAMS_WGSL = /* wgsl */`
struct TaaParams {
  prevViewRotProj : mat4x4<f32>,   // @0   上一帧 未抖动投影 × 上一帧视图旋转（RTC 相对）
  curViewRotT     : mat4x4<f32>,   // @64  本帧视图旋转的转置（第 4 行 / 列为 0,0,0,1）
  camDelta        : vec4<f32>,     // @128 (C_cur − C_prev).xyz，w = 0
  prevCamHi       : vec4<f32>,     // @144 上一帧相机位置 f32 高位，w = 0
  prevCamLo       : vec4<f32>,     // @160 上一帧相机位置低位，w = 0
  projParams      : vec4<f32>,     // @176 (P00, P11, A = P[10], B = P[14]) 本帧、未抖动
  viewport        : vec4<f32>,     // @192 (W, H, 1/W, 1/H) 输出像素
  jitter          : vec4<f32>,     // @208 (jx, jy, 2·jx/W, −2·jy/H)，y 向下
  blend           : vec4<f32>,     // @224 (feedback, reset, boxStill, boxMove)；feedback 已不参与运动上限推导
  misc            : vec4<f32>,     // @240 (depthCross, sharpen, historyMaxWeight, isCross)
  debugView       : vec4<f32>,     // @256 (debug: 0 无 / 1 位移 / 2 历史 / 3 位移×40 / 4 累积权重；yzw 保留)
  movingLimits    : vec4<f32>,     // @272 (movingMaxWeight, contentAgeCap, 0, 0) 运动像素历史上限 / 内容年龄上限
}

@group(0) @binding(0) var<uniform> p : TaaParams;
@group(0) @binding(1) var currTex : texture_2d<f32>;   // 本帧场景色
@group(0) @binding(2) var histTex : texture_2d<f32>;   // 上一帧历史（ping-pong 另一张）
@group(0) @binding(3) var gDepth : texture_depth_2d;   // G-Buffer 深度
@group(0) @binding(4) var gWorld : texture_2d<f32>;    // G-Buffer worldPos（只 textureLoad）
@group(0) @binding(5) var linSamp : sampler;           // linear / clamp
`;

/** YCoCg 变换与 HDR 历史输入消毒。 */
const TAA_HELPERS_WGSL = /* wgsl */`
// 本帧逐像素重投影位移超过该值（像素）→ 历史内容已不可能对齐，整帧丢弃历史。
// 飞行 / 瞬间大位移期间每帧都超过它；停车后第一帧历史 ≈ 空，从干净状态重新累积。
const MOTION_RESET_PX = 8.0;

fn toYCoCg(c : vec3<f32>) -> vec3<f32> {
  return vec3<f32>(0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
                   0.5 * (c.r - c.b),
                   -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

fn toRGB(y : vec3<f32>) -> vec3<f32> {
  return vec3<f32>(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z);
}

// HDR 场景 RT（f16）的 inf / NaN 一旦进历史就永远洗不掉（NaN 经邻域统计扩散）：
// 先把非有限值与近溢出值归零 / 夹紧，再参与任何加权。
fn sanitize(c : vec3<f32>) -> vec3<f32> {
  let ok = all(c == c) && all(abs(c) < vec3<f32>(60000.0));
  return select(vec3<f32>(0.0), clamp(c, vec3<f32>(0.0), vec3<f32>(60000.0)), ok);
}
`;

/** 全屏三角形顶点着色器（uv(0,0) = 左上；uv → NDC 竖直翻转，仓库全屏 pass 约定）。 */
const TAA_VERTEX_WGSL = /* wgsl */`
struct TaaVsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0)       uv  : vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> TaaVsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  var o : TaaVsOut;
  // uv(0,0) = 屏幕左上 = NDC(−1, +1)：1 − 2·uv.y
  o.pos = vec4<f32>(uvs[vid].x * 2.0 - 1.0, 1.0 - uvs[vid].y * 2.0, 0.0, 1.0);
  o.uv = uvs[vid];
  return o;
}
`;

/** 片元前半：邻域 gather + 三分支重投影 + 历史读取。 */
const TAA_FRAGMENT_A_WGSL = /* wgsl */`
struct TaaOut {
  @location(0) color   : vec4<f32>,   // 显示输出（LDR = preferredFormat；HDR = rgba16float）
  @location(1) history : vec4<f32>,   // 历史（rgba16float），alpha = 累积权重
}

@fragment
fn fs_main(vin : TaaVsOut) -> TaaOut {
  let sizeI = vec2<i32>(p.viewport.xy);
  let px = vec2<i32>(clamp(vin.pos.xy, vec2<f32>(0.5), vec2<f32>(sizeI) - vec2<f32>(0.5)));
  let depth = textureLoad(gDepth, px, 0);
  let centerC4 = textureLoad(currTex, px, 0);
  let centerC = sanitize(centerC4.rgb);
  let isCross = p.misc.w > 0.5;
  let lo = vec2<i32>(0);
  let hi = sizeI - vec2<i32>(1);

  // ── 1. 邻域：本帧估计 cur（按样本到像素中心的距离加权）+ YCoCg 均值 / σ + RGB min/max ──
  var wSum = 0.0;
  var cSum = vec3<f32>(0.0);
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var n = 0.0;
  var rgbMin = centerC;
  var rgbMax = centerC;
  for (var j = -1; j <= 1; j = j + 1) {
    for (var i = -1; i <= 1; i = i + 1) {
      if (isCross && i != 0 && j != 0) { continue; }
      let q = clamp(px + vec2<i32>(i, j), lo, hi);
      // 第 (i,j) 个样本的真实位置 = 像素中心 + (i,j) + jitter（像素单位）
      let d = vec2<f32>(f32(i), f32(j)) + p.jitter.xy;
      let w = exp(-5.0 * dot(d, d));
      let c = sanitize(textureLoad(currTex, q, 0).rgb);
      let y = toYCoCg(c);
      wSum = wSum + w;
      cSum = cSum + c * w;
      m1 = m1 + y;
      m2 = m2 + y * y;
      n = n + 1.0;
      rgbMin = min(rgbMin, c);
      rgbMax = max(rgbMax, c);
    }
  }
  let cur = cSum / max(wSum, 1e-6);
  let mean = m1 / n;
  let sigma = sqrt(max(m2 / n - mean * mean, vec3<f32>(0.0)));

  // ── 2. 重投影（三分支，§3.4）：天空只按旋转；近处深度重建 + 相机相对链；远处 worldPos 只取视轴深度 ──
  // 注意：重投影用**像素中心**（不含抖动）。抖动是像素内的采样偏移（本像素的样本来自
  // 未抖动画面 p+j 的内容），历史纹理是屏幕网格上的累积估计、取同一屏幕位置才对得上——
  // 若这里再 +jitter，历史会被取在偏移最多 0.5 px 的位置，高频内容逐帧超出邻域盒、时间
  // 平均失效（2026-12-09 真机：静止画面 ±5/255 闪烁、42–70% 像素被判裁剪）。相机静止时
  // 重投影位移恒为 0（调试视图 1 全黑），这也是设计文档第 7 步的自检判据。
  let ndcS = vec2<f32>(vin.pos.x * p.viewport.z * 2.0 - 1.0,
                       1.0 - vin.pos.y * p.viewport.w * 2.0);
  let dir = vec3<f32>(ndcS.x / p.projParams.x, ndcS.y / p.projParams.y, -1.0);
  var prevClip = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  if (depth >= 1.0) {
    // 天空只按旋转：dir 是「当前相机空间」的方向，必须先经 curViewRotT 转回世界方向，
    // 再乘上一帧的 rotation-only view-proj（与近处分支同一链；漏了这一步，相机转动时
    // 天空/云的历史会错位、出现拖影——CPU 参考 taaReprojectReference 的 sky 分支同式）。
    let dirWorld = (p.curViewRotT * vec4<f32>(normalize(dir), 0.0)).xyz;
    prevClip = p.prevViewRotProj * vec4<f32>(dirWorld, 0.0);
  } else {
    let dist = p.projParams.w / (depth + p.projParams.z);
    if (dist > p.misc.x) {
      // 远处：worldPos 只提供「视轴深度」，位置落回像素中心射线。G-Buffer 是抖动渲染的：
      // 纹素里的 worldPos 是采样点 p + j 处的内容，直接投影得到 p + j 而不是像素中心——
      // 位移里混进本帧抖动（最多 0.7 px/帧），相机静止时这批像素全被判成运动、历史每帧
      // 取偏，等于没有 TAA（2026-12-10 真机：3991 km 机位 100% 像素假运动、残差
      // 0.66–1.5，关 TAA 仅 0.018）。取视轴深度后沿像素中心射线重建：旋转重投影精确
      //（方向 = 射线），平移的视差误差 = 深度误差 / 距离，worldPos ±0.5 m 可忽略。
      let wpos = textureLoad(gWorld, px, 0).xyz;
      // v = wpos − C_cur（Sterbenz：先减上一帧位置的高位、低位，再减帧间位移）
      let vWorld = (wpos - p.prevCamHi.xyz - p.prevCamLo.xyz) - p.camDelta.xyz;
      // 视轴深度 = v 在当前相机前向上的投影；相机空间前向是 (0,0,−1)，curViewRotT 把相机
      // 空间向量映到世界，所以世界前向 = −(curViewRotT 的第 3 列)。
      let distAxis = -dot(vWorld, p.curViewRotT[2].xyz);
      let relFar = (p.curViewRotT * vec4<f32>(dir * distAxis, 0.0)).xyz + p.camDelta.xyz;
      prevClip = p.prevViewRotProj * vec4<f32>(relFar, 1.0);
    } else {
      let rel = (p.curViewRotT * vec4<f32>(dir * dist, 0.0)).xyz + p.camDelta.xyz;
      prevClip = p.prevViewRotProj * vec4<f32>(rel, 1.0);
    }
  }
  let validW = prevClip.w > 1e-12;
  let prevNdc = prevClip.xy * select(0.0, 1.0 / prevClip.w, validW);
  let prevUvRaw = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - 0.5 * prevNdc.y);
  let onScreen = validW
    && prevUvRaw.x >= 0.0 && prevUvRaw.x <= 1.0
    && prevUvRaw.y >= 0.0 && prevUvRaw.y <= 1.0;
  let halfTexel = 0.5 * p.viewport.zw;
  let hist4 = textureSampleLevel(histTex, linSamp,
    clamp(prevUvRaw, halfTexel, vec2<f32>(1.0) - halfTexel), 0.0);
`;

/** 片元后半：YCoCg 盒裁剪 + 历史混合 + unsharp + 调试视图 + 双附件输出。 */
const TAA_FRAGMENT_B_WGSL = /* wgsl */`
  // ── 3. 盒裁剪（YCoCg，向均值裁剪而非逐轴 clamp：盒角不偏色）+ 混合 ──
  let uvCur = vin.pos.xy * p.viewport.zw;
  // motionPx = 未 clamp 的逐像素位移（像素单位）。motion 是它的 ×4 饱和版，只用于盒宽
  // 插值；大幅运动判定必须用原始值——飞行帧位移动辄上百像素，饱和成 1 后什么都看不出。
  let motionPx = length((prevUvRaw - uvCur) * p.viewport.xy);
  let motion = clamp(motionPx * 4.0, 0.0, 1.0);
  // 盒分两个口径：
  //  - 接受判定（boxOut → 削减 kept、调试视图 2 标红）用带下限的 boxHalf：σ≈0 的平坦区里，
  //    历史与邻域均值之差只来自量化噪声（f16 历史 / 8 bit 纹理，色度通道 σ 常常只有
  //    0.2 级），只靠 1e-4 的下限会让这些像素间歇出盒、权重被反复削减而攒不长
  //    （2026-12-10 真机：粒子页 3.6–5.8% 像素 kept<20）。下限取 1.5/255（绝对）与
  //    1%·|均值|（相对，HDR 亮区）的较大者——低于它的历史偏差不可见，不值得拒绝。
  //  - 裁剪位置仍用紧盒 extTight（max(盒宽系数·σ, 1e-4)）：出盒的历史被压到 ≈ 邻域均值，
  //    残色不可见。若裁剪位置也用 boxHalf，残色会被留在「均值 + 1.5 级」上，按长历史
  //    慢慢衰减（纯色背景上约 3 秒的淡影）。
  let extTight = max(mix(p.blend.z, p.blend.w, motion) * sigma, vec3<f32>(1e-4));
  let boxHalf = max(extTight, max(vec3<f32>(0.00588235294), vec3<f32>(0.01) * abs(mean)));
  let hy = toYCoCg(sanitize(hist4.rgb));
  let dY = hy - mean;
  let ratio = abs(dY) / boxHalf;
  let boxOut = max(ratio.x, max(ratio.y, ratio.z));
  let ratioTight = abs(dY) / extTight;
  let boxOutTight = max(ratioTight.x, max(ratioTight.y, ratioTight.z));
  // 判定在盒内（boxOut ≤ 1）→ 历史原样参与混合；判定出盒 → 裁到紧盒边（≈ 邻域均值）。
  // boxHalf ≥ extTight 恒成立 → boxOut ≤ boxOutTight：boxOut > 1 时 boxOutTight 必 > 1，公式安全。
  let histC = toRGB(select(hy, mean + dY / max(boxOutTight, 1.0), boxOut > 1.0));
  // 历史权重三档：
  //  - 静止（motion ≤ 0.01）：上限 p.misc.z（缺省 255，运行平均）。历史 alpha 存 kept + 1，
  //    越界 / 换视角靠 onScreen 与盒裁剪（下方 clamp(2 − boxOut, .5, 1)）自愈，不需要状态机。
  //  - 运动：上限 p.movingLimits.x（缺省 19）——不放宽：运动中历史每帧被重投影双线性
  //    重采样，稳态细节 ≈ 1/(W+1)，拉长历史等于糊掉运动清晰度（第 4 轮曾试过按「历史与
  //    邻域自洽」放宽到 255，已撤：纹理区运动中历史 ≈ 邻域均值，等于运动时糊掉细节）。
  //    相机运动由重投影逐像素补偿；场景自身动画没有速度信息，由大幅运动硬重置与
  //    YCoCg 盒裁剪兜底。
  //  - 新内容抑制（两条路径都生效）：历史贴在当前 3×3 邻域某一侧极值（= 该像素此前
  //    就是这片背景 / 前景的极端色），而本像素的中心样本明显偏离历史 → 新出现的细
  //    特征 / 被揭露的背景：两档都退回下限，按 1/(movingMax+1) 每帧显出（否则 256 帧
  //    静止历史要 2–4 秒才显出一条新线、物体移开后残色要拖数秒）。只在局部跨度 ≥ 1/16
  //    （≈16 级）时启用，极值容差 = max(1%, 10% 跨度)——见下方 rangeC / tol。
  //  - 本帧逐像素位移 > MOTION_RESET_PX（飞行 / 瞬间大位移）：历史内容已不可能对齐，
  //    kept = 0（本帧完全丢弃）。否则停车后约 10 帧的运动历史还会以 ~38% 权重留在
  //    历史里，拖出残影长尾。
  // 判定用裁剪后的历史 histC（残色被盒裁剪压到盒边后仍贴在极值上，照样命中）与裁剪前的
  // 历史 Y（hy.x）；容差 1%（相对 + 绝对）吸收 f16 历史的量化噪声。
  let movingMax = max(p.movingLimits.x, 1.0);
  // 新内容抑制只在局部有足够对比度时启用：跨度 < 1/16（≈16 级）不做——低对比纹理里
  // 1% 的绝对容差相当于跨度的三分之一，「贴极值」轻易命中，会把 2–5% 的静止像素长期
  // 钉在 movingMaxWeight（2026-12-10 真机：粒子页 kept<20 占比 4.7%）。容差改为
  // max(1%·(1+|hist|), 10%·跨度)：高对比新内容抑制到历史盖过跨度的 10% 为止（约 2 帧）。
  let rangeC = max(max(rgbMax.x - rgbMin.x, rgbMax.y - rgbMin.y), rgbMax.z - rgbMin.z);
  let tol = max(vec3<f32>(0.01) * (vec3<f32>(1.0) + abs(histC)), vec3<f32>(0.1) * rangeC);
  let atExtreme = all(histC <= rgbMin + tol) || all(histC >= rgbMax - tol);
  // curDiffY 用中心原始样本 centerC，不用 gather 估计 cur：cur 是含邻域泄漏的加权估计
  //（抖动指向哪边，那侧最近邻的权重可到约 20%），高对比线旁的静止纯背景像素会长期
  // 超过阈值而被钉在 movingMax；centerC 是本像素自己的样本，无泄漏。CPU 参考
  // taaClipBlendReference 的 cur 入参本来就是中心样本，两侧等价。
  let curDiffY = abs(toYCoCg(centerC).x - hy.x);
  let suppress = rangeC >= 0.0625 && atExtreme && curDiffY > max(0.02, 0.05 * hy.x);
  let cap0 = select(movingMax, p.misc.z, motion <= 0.01);
  let maxWeight = select(cap0, min(cap0, movingMax), suppress);
  // 内容年龄上限：p.movingLimits.y = 9 × 1.1^f（f = 距上次内容变化的帧数，CPU 算好）。
  // 影像 / 地形瓦片到位后全屏历史权重先压到 9（新内容按 1/10 每帧采纳，约 0.3 秒内变
  // 清晰）再逐帧放宽，37 帧回到上限。运动像素不低于 movingMax：相机运动时瓦片集合
  // 每帧都在变，不能因此把运动像素压到 9。
  let contentCap = max(p.movingLimits.y, select(0.0, movingMax, motion > 0.01));
  let capW = min(maxWeight, max(contentCap, 1.0));
  let histUsable = onScreen && p.blend.y < 0.5 && motionPx <= MOTION_RESET_PX;
  let keptRaw = select(0.0, min(hist4.a, capW), histUsable);
  let kept = keptRaw * clamp(2.0 - boxOut, 0.5, 1.0);
  var outC = (cur + kept * histC) / (1.0 + kept);

  // ── 4. 可选 unsharp（uniform 分支；结果钳在邻域 RGB 内，不出振铃）──
  if (p.misc.y > 0.0) {
    let n0 = sanitize(textureLoad(currTex, clamp(px + vec2<i32>(-1, 0), lo, hi), 0).rgb)
           + sanitize(textureLoad(currTex, clamp(px + vec2<i32>(1, 0), lo, hi), 0).rgb)
           + sanitize(textureLoad(currTex, clamp(px + vec2<i32>(0, -1), lo, hi), 0).rgb)
           + sanitize(textureLoad(currTex, clamp(px + vec2<i32>(0, 1), lo, hi), 0).rgb);
    outC = clamp(outC + p.misc.y * (outC - 0.25 * n0), rgbMin, rgbMax);
  }

  var color = vec4<f32>(outC, centerC4.a);   // 显示 alpha = 当前帧原样（下游无消费者）
  if (p.debugView.x > 0.5 && p.debugView.x < 1.5) {    // 调试 1：重投影位移（px × 0.1）
    color = vec4<f32>(
      clamp(abs(prevUvRaw - uvCur) * p.viewport.xy * 0.1, vec2<f32>(0.0), vec2<f32>(1.0)),
      0.0, 1.0);
  } else if (p.debugView.x >= 1.5 && p.debugView.x < 2.5) {    // 调试 2：历史无效 / 被裁剪 = 红
    color = vec4<f32>(select(vec3<f32>(0.5), vec3<f32>(1.0, 0.0, 0.0), !onScreen || boxOut > 1.0), 1.0);
  } else if (p.debugView.x >= 2.5 && p.debugView.x < 3.5) {   // 调试 3：位移 × 40（灰）+ 运动分类（蓝）
    // 调试 1 的增益 0.1 只能分辨 ≥ 0.02 px，而静止 / 运动分界是 0.0025 px——本视图用来
    // 检查「相机静止时到底有多少像素被判成运动」。
    let v3 = clamp(motionPx * 40.0, 0.0, 1.0);
    color = vec4<f32>(v3, v3, clamp(v3 + select(0.0, 0.35, motion > 0.01), 0.0, 1.0), 1.0);
  } else if (p.debugView.x >= 3.5) {                           // 调试 4：历史累积权重 log2(kept+1)/8
    let v4 = clamp(log2(kept + 1.0) * 0.125, 0.0, 1.0);        // 灰阶：255 → 1；19 → 0.54；0 → 黑
    color = vec4<f32>(select(0.0, 0.35, !histUsable) + v4 * 0.65, v4, v4, 1.0);
  }
  var o : TaaOut;
  o.color = color;
  o.history = vec4<f32>(outC, kept + 1.0);   // alpha = 累积权重，下一帧读
  return o;
}
`;

export const TAA_SHADER =
  TAA_PARAMS_WGSL + TAA_HELPERS_WGSL + TAA_VERTEX_WGSL +
  TAA_FRAGMENT_A_WGSL + TAA_FRAGMENT_B_WGSL;
