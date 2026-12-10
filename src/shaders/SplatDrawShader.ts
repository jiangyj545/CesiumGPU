// 移植自 sparkjsdev/radix（`src/render/splatDraw.ts`、`src/render/projections.tsl.ts`、`src/render/projection.tsl.ts`），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.
// SplatDrawShader：3DGS 绘制阶段的顶点 / 片元着色器（波 1B Task 12）。
// 排序完成后由一次 drawIndexedIndirect 画出来：每个实例 1024 个四边形（6144 个索引），
// 顶点按 `order[i]` 取排序后的下标、解码 `words[index]` 摆出屏幕空间椭圆，片元按像素到
// 椭圆中心的 σ 距离（z² = dot(uv, uv)）算不透明度并预乘输出。
// 算式出处：.omc/plans/3dgs/wave1-3dgs-radix-port.md §4.7（每步在 WGSL 注释里注明 Radix /
// SplatWords 行号）；管线（无顶点缓冲、cullMode none、深度不写、预乘 over 混合）由波 2
// 的 SplatPass 建立（Task 15）。
// 绑定契约：绘制管线只用组 0（相机）与组 1（frame + 只读的 words / order / splatCount）。
// 本模块**自己声明**这些只读资源，不拼 SPLAT_WGSL_COMMON 的 compute 声明（组 1 在 compute
// 侧是读写、且带组 2/3）。

/**
 * 绘制管线的完整 WGSL：只读资源 + 投影字解码 + 角点摆放 + 片元 σ 整形。
 * 入口 `vs_main` / `fs_main`；顶点映射照 Radix `src/render/splatDraw.ts:179-226`。
 */
export const SPLAT_DRAW_WGSL = /* wgsl */`
// ═══ 3DGS 绘制着色器（Task 12）═══
// 移植自 sparkjsdev/radix（src/render/splatDraw.ts、src/render/projections.tsl.ts、
// src/render/projection.tsl.ts），MIT，Copyright © 2026 WORLD LABS TECHNOLOGIES, INC.

// ── 资源：组 0（相机）+ 组 1（frame + 排序产物），全部只读 ──
// 声明顺序照计划 §绑定契约的 Draw 行；组 1 的 words / order / splatCount 在绘制里
// 用 var<storage, read>（compute 侧是 read_write），且没有组 2 / 3。

// 相机 UBO —— 结构体逐字照抄 src/shaders/GBufferShader.ts（布局单一来源
// src/renderer/CameraUniforms.ts；nearFar 显式 @align(16) 钉住 → 两种 vec2 对齐规则下
// 同偏移，tests/shaders/cameraUniformLayout.spec.ts 与 uniformLayoutSweep 都会对账）。
// 绘制只用 projMatrix 的深度行；其余成员保留以维持 336 B 布局与全仓副本一致。
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B) world-space camera position (w = unused)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,          // @224 (8B) x = near, y = far
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零）
  camHi           : vec4<f32>,     // @304 (16B) RTC: 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) RTC: 低位
}

// 每帧参数（64 B uniform；与 SPLAT_WGSL_COMMON 逐字同构，CPU 侧来源 SplatParams）
struct SplatFrameParams {
  viewport: vec4<f32>,  // w, h, 2 / w, 2 / h（像素）
  params: vec4<f32>,    // blurAmount, maxStdDev, minAlpha, falloff
  params2: vec4<f32>,   // clipXY, minPixelRadius, maxPixelRadius, invEarthScale
  flags: vec4<u32>,     // x 的 bit0 = 线性输出（HDR + 有色调映射），y = 本帧可见总数 N
}

@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(1) @binding(0) var<uniform> frame : SplatFrameParams;      // 64 B
@group(1) @binding(1) var<storage, read> words : array<vec4<u32>>; // 每高斯 4 字投影字（SplatWords）
@group(1) @binding(3) var<storage, read> order : array<u32>;       // 排序后的高斯下标 × N
@group(1) @binding(4) var<storage, read> splatCount : array<u32>;  // [0] = 压缩后的可见数

// ── 投影字解码：与 src/splats/SplatWords.ts 逐位互逆（编码侧见 SplatProjectShader.ts）──
const NDC_RANGE = 2.0;          // SplatWords.ts:8：定点 NDC 范围 [-2, 2]
const LOG_SCALE_MIN = -4.0;     // SplatWords.ts:10
const LOG_SCALE_MAX = 12.0;     // SplatWords.ts:11
const LOG_SCALE_TOP = 4094.0;   // SplatWords.ts:18：2^12 - 2（12 位码域 1..4095）
const DEPTH_LO = 113u << 23u;   // SplatWords.ts:16：2^-14 的 float32 位模式
const PI = 3.141592653589793;   // SplatWords.ts:85 的 Math.PI
const E = 2.718281828459045;    // [radix] projection.tsl.ts:57：Math.E

// NDC 定点 16 位 → [-2, 2]（SplatWords.ts:44-46：code/65535 × 4 − 2）
fn decodeFixed16(code: u32) -> f32 {
  return f32(code) / 65535.0 * (2.0 * NDC_RANGE) - NDC_RANGE;
}

// 一个字 → ndc：低 16 位 x、高 16 位 y（SplatWords.ts:54-57）
fn decodeNdc(word: u32) -> vec2<f32> {
  return vec2<f32>(decodeFixed16(word & 0xffffu), decodeFixed16(word >> 16u));
}

// 20 位 → 正的米制视深度（SplatWords.ts:69-75：code << 8 加下限还原 float32 位模式）。
// Radix 的 TSL 版会再取负还原 viewZ（projection.tsl.ts:508-509）；本仓按契约返回正深度，
// 顶点里显式还原视空间 z（见 vs_main）。
fn decodeDepth20(code: u32) -> f32 {
  return bitcast<f32>((code << 8u) + DEPTH_LO);
}

// 12 位 → [0, π) 的包络角（SplatWords.ts:84-87：code/4096 × π）
fn decodeAngle12(code: u32) -> f32 {
  return f32(code) / 4096.0 * PI;
}

// 12 位 log2 尺度 → 像素（SplatWords.ts:102-105：2^((code−1)/4094 × 16 − 4)）
fn decodeLogScale12(code: u32) -> f32 {
  return exp2((f32(code) - 1.0) / LOG_SCALE_TOP * (LOG_SCALE_MAX - LOG_SCALE_MIN) + LOG_SCALE_MIN);
}

// 字节 → 不透明度（SplatWords.ts:114-117：code/128）
fn decodeOpacity8(code: u32) -> f32 {
  return f32(code) / 128.0;
}

// 共享指数 RGB → 三分量（SplatWords.ts:135-146）：指数位 27..31、符号位 24/25/26、
// 幅值字节 0/1/2；unit = 2^(指数−15)/255（与 encodeExtRgb 的位模式构造同式）。
fn decodeExtRgb(word: u32) -> vec3<f32> {
  let unit = exp2(f32((word >> 27u) & 0x1fu) - 15.0) / 255.0;
  return vec3<f32>(
    f32(word & 0xffu) * unit * select(1.0, -1.0, (word & 0x1000000u) != 0u),
    f32((word >> 8u) & 0xffu) * unit * select(1.0, -1.0, (word & 0x2000000u) != 0u),
    f32((word >> 16u) & 0xffu) * unit * select(1.0, -1.0, (word & 0x4000000u) != 0u));
}

// ── 片元辅助：α 整形与色域（[radix] projection.tsl.ts:739-754、795-835）──

// 边缘衰减（fragmentAlpha，projection.tsl.ts:739-754）：α ≤ 1 时 mix(α, α·e^(−z²/2), falloff)；
// α > 1 是 LoD 拉伸（projection.tsl.ts:756-760），按高斯积分的闭式混合。
fn splatAlpha(z2: f32, opacity: f32, falloff: f32) -> f32 {
  let g = exp(-0.5 * z2);
  var alpha = opacity;
  if (alpha <= 1.0) {
    alpha = mix(alpha, alpha * g, falloff);
  } else {
    let a = exp((alpha * alpha - 1.0) / E);
    alpha = mix(1.0, 1.0 - pow(1.0 - g, a), falloff);
  }
  return alpha;
}

// sRGB 显示色 → 线性（three.js sRGBTransferEOTF；Radix splatDraw.ts:234-273 的
// outputIsLinear 分支在「HDR + 有色调映射」时做这一步）。常量即 three.js ColorSpaceNode：
// 1/12.92 = 0.0773993808、1/1.055 = 0.9478672986、0.055/1.055 = 0.0521327014。
fn srgbToLinear(rgb: vec3<f32>) -> vec3<f32> {
  let lo = rgb * 0.0773993808;
  let hi = pow(rgb * 0.9478672986 + vec3<f32>(0.0521327014), vec3<f32>(2.4));
  return select(hi, lo, rgb <= vec3<f32>(0.04045));
}

// 顶点 → 片元的插值：屏幕位置（裁剪空间）+ σ 单位的四边形坐标 + 颜色 / 不透明度 + 截断半径
struct SplatVaryings {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,       // corner · cut（σ 单位；z² = dot(uv, uv)）
  @location(1) color: vec4<f32>,    // rgb（共享指数还原）+ a（不透明度）
  @location(2) cutoff: f32,         // cut（σ）：z² > cut² 即丢弃
}

const QUADS_PER_INSTANCE = 1024u;   // [radix] splatDraw.ts:30-39（= SplatParams.SPLAT_QUADS_PER_INSTANCE）

// ── 顶点：每个实例 1024 个高斯，四边形号 = vi >> 2 ──
// 映射与角点照 Radix splatDraw.ts:179-226 / :22-27（索引缓冲 6144 = 1024 × 6，
// 每个四边形 [0,1,2,2,1,3]）。
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SplatVaryings {
  var out: SplatVaryings;
  // 角点：bit0 → x、bit1 → y，{0,1} → {−1,1}（quadCorner，splatDraw.ts:22-27）
  let corner = vec2<f32>(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
  let i = ii * QUADS_PER_INSTANCE + (vi >> 2u);
  // 越界：输出被裁掉的退化位置（splatDraw.ts:180-190），其余输出清零
  if (i >= splatCount[0]) {
    out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.cutoff = 0.0;
    return out;
  }
  // 排序后的下标 → 投影字；解码照 projections.tsl.ts:441-479（decode / placeCorner）
  let index = order[i];
  let w0 = words[index].x;
  let w1 = words[index].y;
  let w2 = words[index].z;
  let w3 = words[index].w;
  let ndc = decodeNdc(w0);                          // 椭圆中心（NDC）
  let depth = decodeDepth20(w1 & 0xfffffu);         // 正的米制视深度（米）
  let angle = decodeAngle12(w1 >> 20u);             // 主轴角（[0, π)）
  let sx = decodeLogScale12((w3 >> 8u) & 0xfffu);   // 椭圆半轴（像素；已含 maxStdDev）
  let sy = decodeLogScale12(w3 >> 20u);
  let opacity = decodeOpacity8(w3 & 0xffu);
  let rgb = decodeExtRgb(w2);

  // ── 四边形截断半径（gaussianQuadSize，projection.tsl.ts:763-783 的 falloff ≥ 1 分支）──
  // 投影内核写的尺度以 maxStdDev 为界（boundStdDev = maxStdDev），四边形按 cut / maxStdDev 收缩。
  // Radix 的 α > 1（LoD 拉伸）分支不移植：本仓加载器的 α = sigmoid ≤ 1（编码值 ≤ 128）。
  let params = frame.params;   // blurAmount, maxStdDev, minAlpha, falloff
  var cut = params.y;
  if (params.w >= 1.0) {
    cut = min(cut, sqrt(2.0 * log(max(opacity, params.z) / params.z)));
  }

  // ── 摆角点（boundCorner，projection.tsl.ts:665-684；placeCorner，projections.tsl.ts:459-479）──
  let axis1 = vec2<f32>(cos(angle), sin(angle));
  let axis2 = vec2<f32>(axis1.y, -axis1.x);
  let cornerBound = corner * (cut / params.y);   // corner · cutoffStdDev / boundStdDev
  let pixelOffset = cornerBound.x * axis1 * sx + cornerBound.y * axis2 * sy;
  let ndcOut = ndc + frame.viewport.zw * pixelOffset;   // 2 / renderSize（viewport = w, h, 2/w, 2/h）

  // ── 裁剪坐标（plan §4.7；§2.2：clip.w = −z_view，视线前方 z < 0）──
  // decodeDepth20 返回正的米制视深度；照简报的式子（z 是视空间 z，视线前方为负）：
  //   w = −z · invEarthScale、clip.z = P[2][2] · z · invEarthScale + P[3][2]
  // P[2][2] = far/(near − far) < 0、P[3][2] = near·far/(near − far) < 0（Matrix4.perspective），
  // 代入负 z 后 clip.z ∈ [0, w]。抖动只改 viewRotProj、不碰深度行（§2.2），所以直接用 projMatrix。
  let z = -depth;                                       // 视空间 z（前方 < 0）
  let w = -z * frame.params2.w;                          // clip.w = depth / EARTH_SCALE > 0
  let clipZ = camera.projMatrix[2][2] * z * frame.params2.w + camera.projMatrix[3][2];

  out.position = vec4<f32>(ndcOut * w, clipZ, w);
  out.uv = corner * cut;                   // σ 单位（placeCorner，projections.tsl.ts:478）
  out.color = vec4<f32>(rgb, opacity);
  out.cutoff = cut;
  return out;
}

// ── 片元：σ 距离 → 不透明度 → 预乘输出（[radix] projection.tsl.ts:795-835）──
@fragment
fn fs_main(v: SplatVaryings) -> @location(0) vec4<f32> {
  let z2 = dot(v.uv, v.uv);             // distanceSquared（projections.tsl.ts:482）
  if (z2 > v.cutoff * v.cutoff) {       // gaussianAlpha 的截断（projection.tsl.ts:806-808）
    discard;
  }
  let alpha = min(splatAlpha(z2, v.color.a, frame.params.w), 1.0);   // drawnAlpha（:815-818）
  if (alpha < frame.params.z) {         // minAlpha 丢弃（premultiplied，:822-824）
    discard;
  }
  // 线性输出开关（frame.flags.x bit0；CPU 侧对应 splatDraw.ts:234-273 的 outputIsLinear）
  var rgb = v.color.rgb;
  if ((frame.flags.x & 1u) == 1u) {
    rgb = srgbToLinear(rgb);
  }
  return vec4<f32>(rgb * alpha, alpha);   // 预乘 over（:830）
}
`;
