import { FULLSCREEN_VS } from './postprocess/Fullscreen';

/**
 * UnderwaterFogShader - 水下观感全屏叠加（tidewater "split underwater/above-water
 * view" 的水下侧简化版）。
 *
 * 相机处于海面之下时画一张全屏三角（draw(3)），以 premultiplied-alpha 混合
 * （one, one-minus-src-alpha）叠加到已合成场景之上。无场景深度纹理——深度感
 * 用两个近似表达：
 *   1. 视线俯仰渐变：相机 forward（viewMatrix 第三行取反）与"上"方向
 *      （归一化 ECEF 世界中 = normalize(cameraPosition)）点积，低头看海床
 *      时雾更浓、抬头看水面时透光更强；
 *   2. 屏幕径向暗角：边缘视线穿水路径更长 → 雾更厚、色调更暗。
 *
 * 四个视觉成分（全部程序生成，零纹理采样）：
 *   - 蓝绿深度雾：水体染色，透明度随俯仰/暗角渐变；
 *   - 浮动颗粒：两层屏幕空间 hash 点阵，慢速漂移 + 闪烁，密度由
 *     particleDensity 调制；
 *   - 焦散光斑：两层正弦波纹相乘调制亮度（呼应 OceanCaustics 的观感，
 *     但独立实现），抬头方向权重更大；
 *   - 水下太阳光柱（Track G 联动）：太阳方向投影到屏幕位，视线→太阳夹角
 *     用「像素到太阳屏幕位的距离」作代理，Henyey-Greenstein（g≈0.7）前向
 *     峰值 × 径向角条纹 × 已有 shimmer（波浪间隙漏光），sunShaftIntensity
 *     默认 0 = 完全关闭（零回归）。
 *
 * Uniform 布局：
 *   binding 0 : CameraUniforms（256 B，布局单一来源 src/renderer/CameraUniforms.ts）
 *   binding 1 : UWParams（80 B = 5 x vec4；第 5 vec4 = 双叶 HG 瓣参数，尾部追加）
 *
 * 输出为 premultiplied 颜色（rgb 已乘覆盖权重），配合
 * { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } 混合。
 * intensity = 0 时 rgb/alpha 全 0 → dst 逐像素原样保留（零贡献）。
 */
export const UNDERWATER_FOG_SHADER = FULLSCREEN_VS + /* wgsl */ `
// nearFar 显式 @align(16)：uniform 下 vec2 的对齐随浏览器版本漂移（本机 Chrome
// 157.0.8103.80 起 8B、此前 16B），钉住后恒 @224。
struct CameraUniforms {
  viewMatrix     : mat4x4<f32>,   // @0   (64 B)
  projMatrix     : mat4x4<f32>,   // @64  (64 B)
  viewProjMatrix : mat4x4<f32>,   // @128 (64 B)
  cameraPosition : vec4<f32>,     // @192 (16 B) w 未用
  viewportSize   : vec2<f32>,     // @208
  @align(16) nearFar : vec2<f32>, // @224
}

struct UWParams {
  params0    : vec4<f32>,   // @0   x = time (s), y = intensity, z = particleDensity, w = hasScenePos(0/1)
  viewport   : vec4<f32>,   // @16  xy = 画布尺寸 (px), z = 海面球半径（归一化 ECEF）, w = 参考海床深（米，0=关）
  waterColor : vec4<f32>,   // @32  rgb = 水体染色（旧路径）, w = UW1 clearWater 档（0=关旧路径 / 1=清透热带海底档）
  sunShaft   : vec4<f32>,   // @48  xyz = 太阳方向（归一化 ECEF，指向太阳）, w = sunShaftIntensity（默认 0 = 关）
  hgLobes    : vec4<f32>,   // @64  x = 双叶 HG 前向强瓣 g1（默认 0.85）, y = 宽瓣 g2（默认 0.25）, z/w = 预留 pad 0
}

@group(0) @binding(0) var<uniform> cam : CameraUniforms;
@group(0) @binding(1) var<uniform> uw  : UWParams;
// G-Buffer worldPos（rgba32float，归一化 ECEF；unfilterable → non-filtering
// 采样 + textureSampleLevel）。距离衰减雾的水下路径长来源。
@group(0) @binding(2) var scenePosTex : texture_2d<f32>;
@group(0) @binding(3) var posSmp      : sampler;

// VSOut 由 FULLSCREEN_VS 前置声明（重复声明会使模块解析失败——同 BrightShader）

fn hash21(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

// Henyey-Greenstein 相位（Saltline 技巧：双叶 HG——前向强瓣保光柱锐度，宽瓣补
// 弥散底，相位值钳 1.15 防过曝；单叶 g=0.7 正对峰值 ~1.42，双叶混出 ~0.83）。
// mu = cosθ，g = 非对称因子（g→1 前向尖峰，g→0 近各向同性）。
fn hg(mu: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

// 单层屏幕空间浮游颗粒：cells x cells 网格，每格一枚慢速漂移的亮点，
// 带独立相位的呼吸式闪烁。seed 让两层错开（同一 hash 域不重叠）。
fn particleLayer(p: vec2<f32>, cells: f32, t: f32, seed: f32) -> f32 {
  let g    = p * cells;
  let id   = floor(g);
  let h1   = hash21(id + seed);
  let h2   = hash21(id + seed + 41.7);
  let drift = vec2<f32>(
    sin(t * 0.13 + h1 * 6.2832) * 0.35,
    cos(t * 0.11 + h2 * 6.2832) * 0.35
  );
  let local = fract(g) - vec2<f32>(0.5) - drift;
  // 2026-09-30 颗粒实体收细：0.16 半径在 9 格层上 ≈14 px 白斑（视觉模型
  // 判"bokeh 雪片"非悬浮物）；0.05 → ~4 px 细屑，漂移同款。
  let spark = 1.0 - smoothstep(0.0, 0.05, length(local));
  let tw    = 0.55 + 0.45 * sin(t * (1.1 + h1 * 1.7) + h1 * 6.2832);
  return spark * tw;
}

// ── UW1 清透热带海底观感（waterColor.w > 0.5 新档；默认 0 走旧路径零回归）──
// 海雪层：每格一枚随机原点/大小/亮度的软颗粒（半数格为空 + 软边 → 不规则，
// 不再规则点阵），缓慢漂移 + 独立呼吸闪烁。
fn snowLayer(p: vec2<f32>, cells: f32, t: f32, seed: f32) -> f32 {
  let g  = p * cells;
  let id = floor(g);
  let h1 = hash21(id + seed + 1.3);
  let h2 = hash21(id + seed + 7.9);
  let h3 = hash21(id + seed + 13.1);
  let h4 = hash21(id + seed + 23.7);
  let center = vec2<f32>(0.28 + 0.44 * h1, 0.28 + 0.44 * h2)
    + vec2<f32>(sin(t * (0.10 + 0.08 * h3) + h4 * 6.2832),
                cos(t * (0.08 + 0.06 * h1) + h2 * 6.2832)) * 0.10;
  let d = fract(g) - center;
  let size = 0.022 + 0.060 * h3 * h3;
  let b = 1.0 - smoothstep(size * 0.15, size, length(d));
  let tw = 0.50 + 0.50 * sin(t * (0.8 + 1.2 * h4) + h1 * 6.2832);
  return b * tw * step(0.50, h4);
}

// 体积光柱片网（太阳方向正交平面坐标，米域）：经典折射光子网近似——
// 亮细线网 ↔ 暗格，t 缓慢推进产生光柱摇曳。返回 ~[0,1+]，pow 收细亮丝。
fn shaftNet(p: vec2<f32>, t: f32) -> f32 {
  let TAU = 6.2831853;
  var q = p * TAU;
  q = q - floor(q / TAU) * TAU - 250.0;
  var ip = q;
  var c = 1.0;
  let inten = 0.005;
  for (var n = 0; n < 3; n = n + 1) {
    let tt = t * (1.0 - (3.5 / f32(n + 1)));
    ip = q + vec2<f32>(cos(tt - ip.x) + sin(tt + ip.y), sin(tt - ip.y) + cos(tt + ip.x));
    c = c + 1.0 / length(vec2<f32>(q.x / (sin(ip.x + tt) / inten), q.y / (cos(ip.y + tt) / inten)));
  }
  c = c / 3.0;
  c = 1.17 - pow(c, 1.4);
  // pow11 收细亮丝 + ×2 抬峰（pow5 底面太高成均匀辉光，pow16 过稀）
  return pow(abs(c), 11.0) * 2.0;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
  let t         = uw.params0.x;
  let intensity = clamp(uw.params0.y, 0.0, 4.0);
  let dens      = clamp(uw.params0.z, 0.0, 4.0);
  let vp        = max(uw.viewport.xy, vec2<f32>(1.0));
  let aspect    = vp.x / vp.y;

  // ── 相机视线俯仰（归一化 ECEF：up = 径向向外）──────────────────────
  // 安全归一化：相机 UBO 兜底全零时 normalize(0) 会产 NaN，整屏坏帧
  let upRaw  = cam.cameraPosition.xyz;
  let up     = upRaw / max(length(upRaw), 1e-6);
  // viewMatrix 第三行 = 世界空间相机 forward 的取反（列主序取 [col][row=2]）
  let fwdRaw = -vec3<f32>(cam.viewMatrix[0][2], cam.viewMatrix[1][2], cam.viewMatrix[2][2]);
  let fwd    = fwdRaw / max(length(fwdRaw), 1e-6);
  let lookDown = clamp(-dot(fwd, up), 0.0, 1.0); // 1 = 低头看海床
  let lookUp   = clamp( dot(fwd, up), 0.0, 1.0); // 1 = 抬头看水面
  // 相机深度（米，海面下正；upRaw = cameraPosition）：深部上方亮度衰减
  //（检查差距3——同一条沙纹在 3m 与 10m 深不应同亮，0.10/m 指数，
  //  3m ≈ 0.74、6m ≈ 0.55）
  let camDepth = max( ( uw.viewport.z - length(upRaw) ) * 6378137.0, 0.0 );
  let depthDim = exp( - camDepth * 0.10 );

  // ── 屏幕径向（暗角；uv 翻转对称，径向距离不受影响）────────────────
  // 2026-11-17 残余2 根因修复：uv→NDC 重建竖直翻转——FULLSCREEN_VS 约定
  // uv.y=1 在屏幕底、NDC +y 在屏幕顶，从 uv 反推必须取 1-2·uv.y（大气 pass
  // 由 VS 直传 in.ndc 是正约定，本 pass 反推时写成了 uv·2-1）。逐像素射线
  // 与真实视线镜像：画底像素评的是仰射线 → 出射距 3/sin ε 发散 → 朝日/
  // 俯视构图底部出现饱和青带，且 dn=0 分支边界（俯视 dSeabed 50m 封顶 ↔
  // 仰视出射发散）落在画面内成 1px 硬线（-25° 俯角 + 60° vfov 时在 y=636，
  // 探针实测吻合）。翻正后画底评真实俯射线，近景沙面重新透出。
  let ndc  = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let r    = length(ndc);
  let vig  = smoothstep(0.55, 1.45, r);

  // ── 1、蓝绿深度雾 ─────────────────────────────────────────────────
  // 深度感知版（2026-09-29 用户"水下应该是透明的"）：G-Buffer worldPos 重建
  // 像素水下路径长（米）→ Beer 衰减 fogDist = 1-exp(-dist·σ)。2026-09-30
  // 三修历程：① 背景像素（GBuffer worldPos 清零 = 水下视角的水面本体 +
  // 掠过水面的天空）旧按 |wp-camPos|≈地球半径处理 → 全屏 ~0.83 青纱连
  // Snell 窗一起糊死，改射线-海面球出射距离（抬头 3m 即透、水平 6km 全
  // 雾、朝下被 GBuffer 几何优先接管）；② σ 0.06→0.035 矫枉过正（用户
  // "看不到水下效果"）——tint 随 alpha 同淡、潜水后无水下观感 → σ 回
  // 0.05、基底 0.30、cap 0.87，染色 ×1.25 与浓度解耦：Snell 窗（≤6m
  // 路径）仍透光，远景/环境保有明确青绿水色。未绑定场景位置
  // （params0.w=0）回退俯仰近似（零回归）。
  var pathFade = 0.0;  // Beer 路长因子（0 近 → 1 远），供红光吸收用
  let fogBase = mix(0.22, 0.45, lookDown);
  var fog     = 0.0;
  // UW1：像素水路长（米）透出分支（体积光柱积分用）；无场景位置时取 8 m
  let newMode = uw.waterColor.w > 0.5;
  var waterPath = 0.0;
  if ( uw.params0.w > 0.5 ) {
    // 世界射线（与 AtmosphereSky.fs_main 同式：view 行 = 相机基，proj 对角）
    let camR = vec3<f32>(cam.viewMatrix[0][0], cam.viewMatrix[1][0], cam.viewMatrix[2][0]);
    let camU = vec3<f32>(cam.viewMatrix[0][1], cam.viewMatrix[1][1], cam.viewMatrix[2][1]);
    let camF = vec3<f32>(-cam.viewMatrix[0][2], -cam.viewMatrix[1][2], -cam.viewMatrix[2][2]);
    let rd = normalize(camR * (ndc.x / cam.projMatrix[0][0])
                     + camU * (ndc.y / cam.projMatrix[1][1]) + camF);
    let wp = textureSampleLevel( scenePosTex, posSmp, in.uv, 0.0 ).xyz;
    var distPx : f32;
    let ro = cam.cameraPosition.xyz;
    let dn = dot( rd, up );
    let camDepthM = ( uw.viewport.z - length( ro ) ) * 6378137.0;
    let isBg = dot(wp, wp) < 0.25;
    if ( dn < -1e-3 && uw.viewport.w > 0.5 ) {
      // 俯视（2026-09-30 用户"想看水底效果"）：水下下半球射线穿不出海面球
      //（出射在地球另一端）——背景像素与远景像素都拿不到有效水路长：前者
      // 无几何，后者是四叉树瓦片弦高下垂到海面下的远景几何（公里级 wp）。
      // 两者一律按参考海床深取 (海床深-相机深)/|俯视分量|，近景真实几何
      //（船底 <100m）用 min 保真——浅水海床/焦散透出，掠射向水路自然拉长。
      // 2026-09-30 沙底可见性：CausticsFloor 是 gbuffer 之外的叠加 pass，
      // 沙面像素在此恒 isBg——掠射向 (|dn|<0.08) 平面参考水路按 1/|dn|
      // 发散到数百米，雾顶满 cap，前方 50-150 m 沙洲斜坡全灭。按浅水参考
      // 平面最大展幅 90 m 封顶：近/中距沙面雾随真实距离增长，开阔水与
      // 远景仍沉入深青。
      // 2026-10-06 检查差距3（焦散网对比被压）：封顶 90→60 m——真焦散网
      //（CausticsFloor）在 30-60 m 沙面被 Beer 项压成均匀青罩（最终画面
      // p90/p10 仅 1.5:1 实锤），收顶让网纹带透出、开阔水与远景仍沉青。
      let dSeabed = min( max( uw.viewport.w - camDepthM, 0.5 ) / ( - dn ), 50.0 );
      let dGeom = select( 1e9, length( wp - ro ) * 6378137.0, !isBg );
      distPx = min( dGeom, dSeabed );
    } else if ( isBg ) {
      // 仰视背景：相机在海面球内，出射根 t = -b+√(b²-c)，有理化避免相消；
      // c<0（水下）保证分母恒正。tExit 命名避开外层时间 t。
      let b  = dot(ro, rd);
      let cc = dot(ro, ro) - uw.viewport.z * uw.viewport.z;
      let tExit = -cc / ( b + sqrt(max(b * b - cc, 0.0)) );
      // 残余2 连续性配套（2026-11-17）：出射距在掠射向（ε→0⁺）按 1/sin ε
      // 发散，与俯视分支 dSeabed 的 50m 封顶在 dn=0 处错配（0.53↔0.97 雾差
      // =1px 硬线）。出射距同样封顶 50m：掠射带雾与俯视侧等值 C0 连续，
      // 地平带成宽软平台（雾 ~0.63），沙洲辉光上缘软溶解；陡仰角（>6°，
      // 出射 <50m）不受影响，抬头 3m 即透的既定观感不变。
      // UW1：新档仰视背景（掠射水面 TIR）路程封顶 50→200 m——掠射看的是
      // 深处暗水（深蓝水墙），不再透出浅蓝水面本色，衬出暖沙与光柱对比。
      let bgCap = select(50.0, 200.0, newMode);
      distPx = min( max(tExit, 0.0) * 6378137.0, bgCap );
    } else {
      distPx = length( wp - ro ) * 6378137.0;
    }
    // σ 0.011→0.015（检查差距3 四调 2026-11-01：能见度衰减不足——远处沙纹
    // 仍清晰）。0.015 下 10m Beer 0.14、30m 0.36、50m 封顶 0.53——近清远浊
    // 曲线明显化；配合焦散网增益上调（OceanCausticsShader 同轮），中近景
    // 网纹对比不回吐。封顶 60→50 m 同步收（开阔水更早沉入青绿）。
    var fogDist = 1.0 - exp( - distPx * 0.015 );
    // 残余3（2026-11-17 中水层次）：Beer 曲线中段（8-30m，fogDist 0.11-0.36）
    // 向 smoothstep 弯 35%——中景雾量让 12-25%（8m 0.113→0.086、15m
    // 0.202→0.168、25m 0.313→0.285），近/远端点不动（≤4m 与 ≥50m 处差 <2%），
    // 近清→远浊的转折更陡：中水区（相机距 8-25m）层次感增强，能见度既定
    // 观感（σ=0.015 本体密度）不变。
    fogDist = mix( fogDist, fogDist * fogDist * ( 3.0 - 2.0 * fogDist ), 0.35 );
    pathFade = fogDist;
    waterPath = distPx;
    if ( newMode ) {
      // UW1 清透水色：无均匀基底薄纱（旧 fogBase×0.22×intensity 把近景暖沙
      // 也罩上一层青纱）——纯 Beer 路长曲线，近清远浊（3 m≈0.11、10 m≈0.33、
      // 20 m≈0.55、50 m≈0.86，强度倍率走 intensity）。
      let fdNew = 1.0 - exp( - distPx * 0.024 );
      pathFade = fdNew;
      fog = clamp( fdNew * intensity, 0.0, 0.92 );
    } else {
      fog = clamp( ( fogBase * 0.22 + fogDist * 1.0 ) * intensity, 0.0, 0.92 );
    }
  } else {
    waterPath = 8.0;
    fog = clamp( fogBase * ( 0.6 + 0.4 * vig ) * intensity, 0.0, 0.85 );
  }

  // 轻微色偏青（绿/蓝通道略抬、红压暗）+ 边缘暗化。染色浓度 ×1.25 与
  // alpha 解耦（2026-09-30 用户"看不到水下效果"：α 降透明时水色也跟着
  // 变淡水下感消失——浓度独立保底）。
  // 检查差距3（2026-11-01 灰白→青绿）：通道重权 R 0.85→0.66 / G 1.06→1.12
  // / B 1.04→1.08（红光先被水吸收，色相从灰青压向青绿）；远路像素再乘
  // 路长红吸收（pathFade 0.55 下限），近清远浊带色相渐变；深部乘 depthDim
  //（相机越深上方亮度越低，0.10/m）。页面侧 waterColor 同步青绿化（96 页
  // [0.05,0.33,0.30]）。
  var tint = uw.waterColor.rgb * vec3<f32>(0.66, 1.12, 1.08) * 1.30;
  tint.r = tint.r * mix(1.0, 0.55, pathFade);
  tint = min(tint, vec3<f32>(1.0));
  tint = mix(tint, tint * 0.55, vig * 0.6);
  tint = mix(tint, tint * depthDim, 0.35);
  if (newMode) {
    // UW1 水体色阶：近处水体散射 = 透光青绿（暖沙能透出来），随路长沉入
    // 深蓝（青绿→深蓝）；抬头/朝光方向略提亮（前向散射），边缘轻暗角。
    let nearC = vec3<f32>(0.022, 0.11, 0.15);
    let deepC = vec3<f32>(0.002, 0.012, 0.062);
    let kFar  = smoothstep(0.08, 0.80, pathFade);
    tint = mix(nearC, deepC, kFar);
    tint = tint * (0.88 + 0.32 * lookUp);
    tint = tint * mix(1.0, depthDim, 0.30);
    tint = tint * (1.0 - 0.30 * vig);
    // 边缘暗角叠加到雾浓度：四角更深的水色（纵深暗角），压暗边缘提层次
    fog = clamp(fog + vig * 0.20, 0.0, 0.92);
  }

  // ── 2、浮动颗粒：两层 hash 点阵，密度受 particleDensity 调制 ───────
  let sp = vec2<f32>(in.uv.x * aspect, in.uv.y);
  let p1 = particleLayer(sp,  9.0, t, 0.0);
  let p2 = particleLayer(sp, 17.0, t * 1.35 + 3.7, 19.19);
  var particles = clamp(p1 + p2 * 0.6, 0.0, 1.0) * dens * intensity;
  if (newMode) {
    // UW1 海雪：三层随机软颗粒（大稀 / 中 / 细密），迎光暖白闪点
    let sA = snowLayer(sp,  7.0, t, 0.0);
    let sB = snowLayer(sp, 15.0, t * 1.2 + 4.3, 19.19);
    let sC = snowLayer(sp, 33.0, t * 0.8 + 9.1, 37.7);
    particles = clamp(sA + sB * 0.75 + sC * 0.50, 0.0, 1.6) * dens * intensity;
  }

  // ── 3、焦散光斑：两层正弦波纹相乘缓动（抬头方向权重更大）──────────
  // 2026-09-30 假波纹收敛：真焦散网（CausticsFloor）已是水下主体后，此
  // 屏幕空间正弦"焦散"与真网叠成双重软斑（视觉模型判 bokeh 弥散）——
  // 俯视基底 0.16→0.04（只留水面漏光残迹），仰视权重保留（抬头看水面
  // 的光斑语义不变），pow 2.6→3.2 收窄。
  let w1 = sin(sp.x * 9.0 + sp.y * 4.0 + t * 1.70);
  let w2 = sin(sp.x * 3.5 - sp.y * 7.5 - t * 1.15);
  var shimmer = pow(clamp(w1 * w2, 0.0, 1.0), 3.2);
  var shafts  = shimmer * (0.04 + 0.66 * lookUp) * intensity;
  if (newMode) {
    // UW1：旧 w1·w2 大格点在仰视被 ×0.66·intensity 放大成「bokeh 雪片」——
    // 改高频细碎水面亮斑，只作光柱的微闪调制、不单独成斑
    let sw1 = sin(sp.x * 31.0 + sp.y * 9.0 + t * 1.9);
    let sw2 = sin(sp.x * 11.0 - sp.y * 27.0 - t * 1.3);
    shimmer = pow(clamp(sw1 * sw2 * 0.5 + 0.5, 0.0, 1.0), 3.0);
    shafts  = shimmer * 0.10 * intensity * (0.25 + 0.75 * lookUp);
  }

  // ── 4、水下太阳光柱（Track G 联动，god rays 的水下侧近似）───────────
  // 检查差距1（2026-11-01 重写）：旧版只有屏幕空间 HG 中心亮斑（hg 随屏幕
  // 距离 d 二阶即衰），无可见光束。改分析式双成分：
  //   ① 屏幕空间 HG 眩光（原路径保留）：太阳亮斑透过 Snell 窗的中心 glare；
  //   ② 世界射线分析瓣：视线 rdB 逐像素重建（in.uv→ndc→相机基×proj 对角，
  //     与上方雾分支的 rd 同式同源），cosA = dot(rdB, sunDir)。三瓣结构
  //     （2026-11-01 检查二轮：潜水机位低平 + 太阳高角 → 全帧 cosA≈0.35-0.55，
  //     旧 pow5.5 瓣全帧塌到 <0.007，差分只剩 shimmer 正弦格点（规则椭圆
  //     斑点网格的来源），故加宽照度穹顶瓣 pow2.2——太阳侧半屏平滑辐射梯度）：
  //       锐日盘 glare pow36 ×1.15 + 光束体 pow7 ×0.55 + 照度穹顶 pow2.2 ×0.30；
  //   ③ 波纹条纹调制：太阳轴正交基上的世界方位角/角距两层正弦（时间动画，
  //     幂指数收窄到 2.4/2.8 提均值）× shimmer（波浪间隙漏光，降权升底
  //     0.60+0.40·——格点只作闪不作主体）；浅水路径归一化 shallowK（3m 处
  //     ×1.35，浅水不额外吃光柱，远水才让雾衰减）。
  // sunShaftIntensity = 0 整块短路（零回归语义不变）。
  var sunBeam = vec3<f32>(0.0);
  let sInt = clamp(uw.sunShaft.w, 0.0, 4.0);
  if (sInt > 0.0) {
    // 太阳须在水面上方才进光（sunDir·up > 0；安全归一化防零向量）
    let sunDir = uw.sunShaft.xyz / max(length(uw.sunShaft.xyz), 1e-6);
    let above  = clamp(dot(sunDir, up) * 3.0, 0.0, 1.0);
    if (above > 0.0) {
      // sunPt 而非 target：target 是 WGSL 保留关键字（守卫捕获，同 SwashComputeShader）
      let sunPt  = cam.cameraPosition.xyz + sunDir * 10000.0;
      let clip   = cam.viewProjMatrix * vec4<f32>(sunPt, 1.0);
      if (clip.w > 0.0) {
        let sunUv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        let toSun = (sunUv - in.uv) * vec2<f32>(aspect, 1.0);
        let d     = length(toSun);
        // HG 眩光相位（Saltline 双叶，替代旧单叶 g=0.7）：cosθ 用 1-d² 近似（小
        // 屏幕角 → 前向峰值）。双叶 = 前向强瓣（g1 默认 0.85，UBO hgLobes.x）保
        // 光柱锐度 + 宽瓣（g2 默认 0.25，UBO hgLobes.y）补弥散底；混合权重
        // 0.55/0.45 是 shader 常量（瓣形固定不占 UBO；g1/g2 可调值走 UBO）。
        let ct = max(1.0 - d * d, 0.0);
        // 能量归一（检查二轮根因：照搬 Saltline 的 min 1.15 钳丢 42% 能量——
        // 1.15 是它 raymarch 积分尺度的参数，我们解析路径强度管线按旧瓣峰值
        // 1.5 调，见下方 godRay 合成的「P1 全帧 0.34/255」强度事故史）。
        // 2026-11-23 更正（原注释把旧混出误算为 0.104×1.7≈0.177，声称「锚定
        // 不变」）：hg(mu,g)=(1−g²)/(4π(1+g²−2g·mu)^1.5)，mu=0.8 处
        // hg=0.1440/0.1012/0.1384（g=0.78/0.85/0.25）——
        //   旧版（g1=0.78，×1.7）：0.55·0.1440+0.45·0.1384=0.1415 → 0.2405
        //   新版（g1=0.85，×1.53）：0.55·0.1012+0.45·0.1384=0.1179 → 0.1804
        // 即相位项为旧版的 0.750 倍（典型朝日视角 −25%，mu∈[0,0.99] 均值 −17%），
        // 并非能量不变。A/B 渲染实测（同机位同时刻只切这组参数）最终画面亮度差
        // <2%——该项在合成链路权重小且经 tone mapping 压缩，故参数保持现状。
        // mu=1 处 1.53×(0.55·6.543+0.45·0.177)≈5.63 → 钳 1.5（旧实现无钳峰值，
        // 旧参数同点 2.87 亦钳）。乘子/钳均为 shader 常量，与权重 0.55/0.45
        // 同等地位（不动 UBO）。残余1（2026-11-17）：g1 0.78→0.85 瓣更窄，
        // 强瓣光柱束更锐；宽瓣 g2=0.25 与权重不变——宽晕已验收成分保形。
        let ph = min((hg(ct, uw.hgLobes.x) * 0.55 + hg(ct, uw.hgLobes.y) * 0.45) * 1.53, 1.5);
        // 条纹：径向角 + 距离的正弦条纹，随时间缓动；抬头方向权重更大
        let ang    = atan2(toSun.y, toSun.x);
        let streak = 0.55 + 0.45 * sin(ang * 9.0 + d * 14.0 - t * 0.7);
        // ── ② 世界射线分析瓣（逐像素：ndc 每片元由 in.uv 重建）──
        // 视线重建（与上方雾分支 rd 同式）：view 行 = 相机基，proj 对角
        let camRB = vec3<f32>(cam.viewMatrix[0][0], cam.viewMatrix[1][0], cam.viewMatrix[2][0]);
        let camUB = vec3<f32>(cam.viewMatrix[0][1], cam.viewMatrix[1][1], cam.viewMatrix[2][1]);
        let camFB = vec3<f32>(-cam.viewMatrix[0][2], -cam.viewMatrix[1][2], -cam.viewMatrix[2][2]);
        let rdB  = normalize(camRB * (ndc.x / cam.projMatrix[0][0])
                           + camUB * (ndc.y / cam.projMatrix[1][1]) + camFB);
        let cosA = clamp(dot(rdB, sunDir), 0.0, 1.0);
        // 三瓣（量级标定 @cosA=0.45/0.65：0.054/0.143——检查二轮要求差分
        // ≥8-15/255，链尾 ×sInt0.9×lookUp 权×0.85×lift0.5×色 0.85 后落位）
        // 残余1/3（2026-11-17 第二轮）：照度穹顶权重 0.30→0.36（@0.45/0.65
        // 重标定 0.054→0.064、0.143→0.166，+17% 中角度束/穹能量）；锐日盘
        // pow36×1.15 与束体 pow7×0.55 不变——离散光柱束更可辨、中水区光束
        // 调制幅度加大增层次。
        let lobe = pow(cosA, 36.0) * 1.15 + pow(cosA, 7.0) * 0.55 + pow(cosA, 2.2) * 0.36;
        // ── ③ 波纹条纹：太阳轴正交基（cross 防简并）→ 方位角/角距 ──
        let sRv  = cross(sunDir, up);
        let sRn  = sRv / max(length(sRv), 1e-4);
        let sUv  = cross(sRn, sunDir);
        let perp = rdB - sunDir * cosA;
        let angW = atan2(dot(perp, sUv), dot(perp, sRn));
        let dAng = length(perp);
        // 两层不同频率正弦条纹（空间 × 时间动画）；幂 2.4/2.8 均值 ~0.59，
        // beamMod 均值 ~0.75（旧 3.0/3.5 均值 0.40 白费峰值增益）
        let st1 = pow(0.5 + 0.5 * sin(angW * 11.0 + dAng * 8.0 + t * 0.55), 2.4);
        let st2 = pow(0.5 + 0.5 * sin(angW * 23.0 - dAng * 19.0 - t * 0.85), 2.8);
        // 残余1/3（2026-11-17 第二轮）：底 0.32→0.28、内标 0.80→0.95——
        // 束/晕对比比再升（峰 1.23/谷 0.28 ≈ 4.4:1，首轮 3.5:1、原版 2.5:1），
        // 均值 0.28+0.95·0.35≈0.61 能量中性。
        let beamMod = 0.28 + 0.95 * (0.60 * st1 + 0.40 * st2);
        // 浅水路径归一化（检查二轮差距2）：水柱越浅光柱衰减越少——
        // 0m ×1.5 线性降到 10m ×1.0，3m 机位 ×1.35
        let shallowK = 1.0 + 0.5 * (1.0 - clamp(camDepth * 0.1, 0.0, 1.0));
        var godRay = lobe * beamMod * (0.60 + 0.40 * shimmer) * shallowK;
        godRay = min(godRay, 2.2);  // 软顶：近太阳不进 bloom 爆区
        // 检查三轮差距1：godRay 与 lookUp 解耦——光柱是水体中的悬浮散射，
        // 朝任何方向看都存在（太阳侧强），潜水构图看水柱/沙面的像素
        // lookUp≈0 时旧权 (0.30+0.70·lookUp) 把瓣整项压到 0.3 系数以下
        //（实测 P1 全帧 0.34/255 的根因）。瓣项直接进合成，仅受软顶约束；
        // lookUp 权只保留给 HG 眩光项（「朝上看穿透水面被眩光」语义）。
        sunBeam = vec3<f32>(ph * streak * shimmer) * above * sInt * (0.35 + 0.65 * lookUp)
                + vec3<f32>(godRay) * above * sInt * 0.85;
        if (newMode) {
          // UW1 体积光柱：沿视线积分太阳正交平面上的光束片网（shaftNet）——
          // 亮片沿折射太阳方向延伸，视线穿过累积成斜射光柱；朝太阳侧更强
          // （前向散射），与上方 HG 眩光/瓣并存但压到 0.45 权重让光柱成主体。
          let LsU = refract(-sunDir, up, 1.0 / 1.333);
          let e1r = cross(LsU, up);
          let e1  = e1r / max(length(e1r), 1e-4);
          let e2  = cross(LsU, e1);
          let pathLen = clamp(waterPath, 0.6, 26.0);
          var acc = 0.0;
          // 片网：pow11 细亮丝；8 步积分（步长 ~pathLen/8 < 片胞 5 m，防 5 步
          // 4 m 步长与胞周期同量级的采样混叠 → 束状噪点/宽辉光）
          for (var k = 0; k < 8; k = k + 1) {
            let s = pathLen * (f32(k) + 0.5) * 0.125;
            let q = rdB * s;
            acc = acc + shaftNet(vec2<f32>(dot(q, e1), dot(q, e2)) * 0.20, t) * exp(-s * 0.07);
          }
          acc = acc * pathLen * 0.125;
          let fwd = 0.25 + 0.75 * pow(cosA, 2.5);
          let volBeam = min(acc * fwd * shallowK * above * sInt * 0.24, 1.15);
          // UW1：新档以体积光束为主体——旧平滑 godRay 穹顶/瓣（全帧均匀 +0.2）
          // 会把深蓝水体垫成平亮蓝墙，压成 0.12 只留一层暖雾底。
          sunBeam = sunBeam * 0.12 + vec3<f32>(1.0, 0.94, 0.84) * volBeam * 1.15;
        }
      }
    }
  }

  // ── 输出：premultiplied（rgb 已乘覆盖权重），高光在薄雾区
  //    自然呈加性提亮；intensity = 0 且 sInt = 0 → rgb/alpha 全 0 →
  //    dst 原样保留（零贡献/零回归）──
  var lift   = (particles * 0.35 + shafts * 0.30) * vec3<f32>(0.55, 0.85, 0.90)
             + sunBeam * 0.5 * vec3<f32>(0.55, 0.85, 0.90) * mix(1.0, depthDim, 0.5);
  var alpha  = clamp(fog + (particles + shafts) * 0.25 + dot(sunBeam, vec3<f32>(0.3333)) * 0.4, 0.0, 1.0);
  if (newMode) {
    // UW1：海雪偏暖白、光柱暖白金（水下散射的白日暖光），浓度随深度衰减
    lift  = (particles * 0.50 + shafts * 0.20) * vec3<f32>(0.86, 0.93, 0.82)
          + sunBeam * 0.55 * vec3<f32>(0.76, 0.94, 0.90) * mix(1.0, depthDim, 0.4);
    alpha = clamp(fog + (particles + shafts) * 0.22 + dot(sunBeam, vec3<f32>(0.3333)) * 0.35, 0.0, 1.0);
  }
  let rgb    = tint * fog + lift;
  return vec4<f32>(rgb, alpha);
}
`;
