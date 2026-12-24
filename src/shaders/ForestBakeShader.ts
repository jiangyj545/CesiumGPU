/**
 * ForestBakeShader - 替身图集烘焙 + mip 链生成的 WGSL 字符串（纯字符串模块，不 import 任何内部模块）。
 *
 * 大白话：把一棵 3D 树模型从 144 个方向「拍照」压平到一张大图上（12×12 格，每格 256×256），
 * 每个像素记三样东西——颜色、法线（朝哪边）、沿视线方向有多深 / 有没有东西；之后再逐级
 * 把 2×2 像素平均成更小的图（mip 链），远处的树就采样小图。
 *
 * 约定（与 `ForestMarchShader` / `ForestAtlas` 逐项对齐）：
 * - 帧 `(i, j)` 的观察方向 `f = hemi_oct_decode((i, j) / (grid − 1))`（从树指向观察者）；
 *   帧右轴 `r`、帧上轴 `u` 来自 `frame_basis(f)`；
 * - 画幅坐标 `x = dot(q, r) / frameHalf`、`y = dot(q, u) / frameHalf`（q = 顶点 − 包围盒中心），
 *   沿视线高度 `d = dot(q, f) / radius ∈ [−1, 1]`（1 = 离观察者最近）；
 * - **纹理 v 轴**：WebGPU 纹理 v = 0 是图像最上一行 = NDC y = +1，所以 NDC y 要写成
 *   `1 − 2·uvA.y`——这样帧「上」（大 y）落在更大的 v 上，运行时才能按
 *   `atlasUv = (cell + s) / grid`、`s.y = dot(q, u) / frameHalf + 0.5` 直接采样；
 * - 输出（预乘覆盖率：base level 每个被光栅化的样本覆盖率恒为 1，空纹素由清屏写 0）：
 *   · @location(0) albedoAO rgba8unorm：rgb = 线性反照率，a = ao；
 *   · @location(1) normal   rgba8unorm：rg = oct_encode(n)·0.5 + 0.5（植物空间法线），ba = 0；
 *   · @location(2) depthCov rg16float：r = d·0.5 + 0.5，g = 覆盖率（base level = 1）；两通道半精度浮点，
 *     比 rgba16float 省一半显存；
 * - base level 深度附件 `depth32float` + `less`：同一像素多片叶子时最近者胜出。
 * - mip：上一级 2×2 盒式平均（所有通道都已预乘，可直接平均），写入下一级 mip 视图。
 */

/** 烘焙 uniform 字节数：2 个 vec4<f32> = 32 B。 */
export const FOREST_BAKE_UNIFORM_BYTES = 32;

/** 烘焙（144 视角 → 三张图集 base level）的 WGSL。 */
export const FOREST_BAKE_WGSL = /* wgsl */`
struct BakeU {
  params : vec4<f32>,   // x = grid（每边帧数）, y = frameHalf（米）, z = radius（米）, w 未用
  center : vec4<f32>,   // xyz = 树包围盒中心（植物空间，米）
}
@group(0) @binding(0) var<uniform> bu : BakeU;

fn sign_nz(v : f32) -> f32 { return select(-1.0, 1.0, v >= 0.0); }

// 全空间八面体编码（y 为极轴），结果在 [-1, 1]^2——与运行时 oct_decode 成对
fn oct_encode(n_in : vec3<f32>) -> vec2<f32> {
  let n = n_in / (abs(n_in.x) + abs(n_in.y) + abs(n_in.z));
  var p = n.xz;
  if (n.y < 0.0) { p = (1.0 - abs(p.yx)) * vec2<f32>(sign_nz(p.x), sign_nz(p.y)); }
  return p;
}

// 上半球八面体映射的逆：方块四边 = 地平线、中心 = 正上方
fn hemi_oct_decode(uv : vec2<f32>) -> vec3<f32> {
  let o = uv * 2.0 - 1.0;
  let p = vec2<f32>(o.x + o.y, o.x - o.y) * 0.5;
  return normalize(vec3<f32>(p.x, 1.0 - abs(p.x) - abs(p.y), p.y));
}

struct Basis { r : vec3<f32>, u : vec3<f32> }

// 帧 (i,j) 的正交相机基：f 从植物指向观察者；r 帧右轴、u 帧上轴
fn frame_basis(f : vec3<f32>) -> Basis {
  let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), abs(f.y) > 0.999);
  let r = normalize(cross(up, f));
  return Basis(r, cross(f, r));
}

struct TreeVertex {
  @location(0) pos    : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) color  : vec3<f32>,
  @location(3) ao     : f32,
}

struct BakeVsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) normal : vec3<f32>,
  @location(1) color  : vec3<f32>,
  @location(2) @interpolate(flat) ao : f32,
  @location(3) d : f32,
}

struct BakeOut {
  @location(0) albedoAO : vec4<f32>,   // rgba8unorm
  @location(1) normal   : vec4<f32>,   // rgba8unorm
  @location(2) depthCov : vec2<f32>,   // rg16float（分量数须 ≤ 目标格式的分量数）
}

@vertex
fn vs_bake(v : TreeVertex, @builtin(instance_index) inst : u32) -> BakeVsOut {
  let n = bu.params.x;
  let ni = u32(n);
  let cell = vec2<f32>(f32(inst % ni), f32(inst / ni));
  let f = hemi_oct_decode(cell / (n - 1.0));
  let b = frame_basis(f);
  let q = v.pos - bu.center.xyz;
  let x = dot(q, b.r) / bu.params.y;
  let y = dot(q, b.u) / bu.params.y;
  let d = dot(q, f) / bu.params.z;
  let uvT = vec2<f32>((x + 1.0) * 0.5, (y + 1.0) * 0.5);
  let uvA = (cell + clamp(uvT, vec2<f32>(0.0), vec2<f32>(1.0))) / n;
  var out : BakeVsOut;
  // NDC y 取 1 − 2·uvA.y：图集里 v 增大 = 帧向上（见文件头「纹理 v 轴」）
  out.pos = vec4<f32>(uvA.x * 2.0 - 1.0, 1.0 - uvA.y * 2.0, (1.0 - d) * 0.5, 1.0);
  out.normal = v.normal;
  out.color = v.color;
  out.ao = v.ao;
  out.d = d;
  return out;
}

@fragment
fn fs_bake(in : BakeVsOut) -> BakeOut {
  let nn = normalize(in.normal);
  let oc = oct_encode(nn) * 0.5 + 0.5;
  var out : BakeOut;
  out.albedoAO = vec4<f32>(in.color, in.ao);
  out.normal = vec4<f32>(oc, 0.0, 0.0);
  out.depthCov = vec2<f32>(clamp(in.d, -1.0, 1.0) * 0.5 + 0.5, 1.0);
  return out;
}
`;

/**
 * mip 降采样 WGSL：全屏三角形，对上一级的 2×2 纹素做盒式平均，写进下一级的三个颜色附件。
 * 调用方对每个 mip 级各开一个 render pass（附件 = 该级的三张视图）、各建一个绑定组
 * （三张上一级视图）；`textureLoad` 的 level 恒为 0（视图已限定在上一级）。
 */
export const FOREST_MIP_WGSL = /* wgsl */`
@group(0) @binding(0) var srcAlbedo : texture_2d<f32>;
@group(0) @binding(1) var srcNormal : texture_2d<f32>;
@group(0) @binding(2) var srcDepth  : texture_2d<f32>;

struct MipOut {
  @location(0) albedoAO : vec4<f32>,
  @location(1) normal   : vec4<f32>,
  @location(2) depthCov : vec2<f32>,
}

@vertex
fn vs_mip(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
  // 覆盖全屏的大三角形：(−1,−1)、(3,−1)、(−1,3)
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_mip(@builtin(position) pos : vec4<f32>) -> MipOut {
  let c = vec2<i32>(pos.xy) * 2;
  let e10 = vec2<i32>(1, 0);
  let e01 = vec2<i32>(0, 1);
  let a = textureLoad(srcAlbedo, c, 0) + textureLoad(srcAlbedo, c + e10, 0)
        + textureLoad(srcAlbedo, c + e01, 0) + textureLoad(srcAlbedo, c + e10 + e01, 0);
  let b = textureLoad(srcNormal, c, 0) + textureLoad(srcNormal, c + e10, 0)
        + textureLoad(srcNormal, c + e01, 0) + textureLoad(srcNormal, c + e10 + e01, 0);
  let d = textureLoad(srcDepth, c, 0) + textureLoad(srcDepth, c + e10, 0)
        + textureLoad(srcDepth, c + e01, 0) + textureLoad(srcDepth, c + e10 + e01, 0);
  var out : MipOut;
  out.albedoAO = a * 0.25;
  out.normal = b * 0.25;
  out.depthCov = d.rg * 0.25;
  return out;
}
`;
