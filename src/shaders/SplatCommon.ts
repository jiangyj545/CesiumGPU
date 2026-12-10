// SplatCommon：3DGS compute 管线的公共 WGSL 段（波 1B Task 8）。
// 投影与排序着色器模块（Task 10–12）都在自己的 WGSL 前拼上它；Draw 管线的声明组合不同
//（组 1 的 words/order/splatCount 在 draw 里只读，且无组 2/3——见计划 §绑定契约）。
// 布局守卫：三个 uniform 结构体纳入 tests/shaders/ 下的全仓 uniform 布局通扫与相机副本对账。
// 2026-12-10 裁定 R26：compute 侧压到 4 组（组 0–3）——本机适配器 maxBindGroups = 4 且 requestDevice
// 提不上去（与 LightingPass 合并组 3/4 同因），原 5 槽布局 [0,1,2,3,4] 建不出管线布局（真机实测）。

/**
 * compute 侧公共 WGSL 段：三个 struct 与 compute 侧全部 19 条 var 声明（组 0–3）。
 * 顺序照计划 §绑定契约表；由 tests/splats/splatWgslContract.spec.ts 逐项对账。
 */
export const SPLAT_WGSL_COMMON = /* wgsl */`
// ═══ 3DGS compute 公共段：投影与排序着色器模块都拼上它 ═══

// ── 相机 UBO —— 结构体逐字照抄 src/shaders/GBufferShader.ts（布局单一来源
// src/renderer/CameraUniforms.ts；nearFar 显式 @align(16) 钉住——uniform 里 vec2 的
// 对齐规则随浏览器版本漂移，不钉则 RTC 尾段错位、flag=1/2 图元整片消失。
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

// ── 每帧参数（64 B uniform；CPU 侧来源 SplatParams，波 2 SplatPass 写入）──
struct SplatFrameParams {
  viewport: vec4<f32>,  // w, h, 2 / w, 2 / h（像素）
  params: vec4<f32>,    // blurAmount, maxStdDev, minAlpha, falloff
  params2: vec4<f32>,   // clipXY, minPixelRadius, maxPixelRadius, invEarthScale
  flags: vec4<u32>,     // x 的 bit0 = 线性输出（HDR + 有色调映射）；y = 本帧可见总数 N（R34）；z / w 保留
}

// ── 每分块参数（128 B uniform，动态偏移步长 = SPLAT_CHUNK_PARAM_BYTES 256 B）──
struct SplatChunkParams {
  aRow0: vec4<f32>, aRow1: vec4<f32>, aRow2: vec4<f32>,   // A：数据单位 → 米，三行
  nRow0: vec4<f32>, nRow1: vec4<f32>, nRow2: vec4<f32>,   // A⁻¹ 的行：世界方向 → 数据坐标系
  offsetM: vec4<f32>,                                     // 相机到模型重定心原点的偏移（米）
  info: vec4<u32>,                                        // base, count, shDegree, 0（计划名 meta 是 WGSL 保留字，改名 info）
}

// ── 绑定契约：compute 侧 19 条 var 声明（组 0–3），顺序照契约表 ──

// 组 0：相机（与渲染管线同一块相机 UBO；此处自建含 COMPUTE 可见性的布局）
@group(0) @binding(0) var<uniform> camera : CameraUniforms;

// 组 1：每帧参数与投影产物
@group(1) @binding(0) var<uniform> frame : SplatFrameParams;              // 64 B
@group(1) @binding(1) var<storage, read_write> words : array<vec4<u32>>;  // 每高斯 4 字位域（SplatWords）
@group(1) @binding(2) var<storage, read_write> keysRaw : array<u32>;      // 排序键原始字 × N
@group(1) @binding(3) var<storage, read_write> order : array<u32>;        // 排序后的高斯下标 × N
@group(1) @binding(4) var<storage, read_write> splatCount : array<u32>;   // [0] = 压缩后的可见数

// 组 2：排序草稿——三趟基数排序的 src / dst（四个绑定组轮换绑这些槽位；passShift[0] = 本趟移位 0 / 8 / 16）
@group(2) @binding(0) var<storage, read_write> srcKeys : array<u32>;      // 第 1 趟 = cKeys
@group(2) @binding(1) var<storage, read_write> srcValues : array<u32>;    // 第 1 趟 = cValues
@group(2) @binding(2) var<storage, read_write> dstKeys : array<u32>;      // 第 2 趟 = cKeys
@group(2) @binding(3) var<storage, read_write> dstValues : array<u32>;    // 第 2 趟 = cValues
@group(2) @binding(4) var<storage, read_write> blockHistograms : array<u32>; // 256 × 块数
@group(2) @binding(5) var<storage, read_write> digitTotals : array<u32>;  // 256
@group(2) @binding(6) var<storage, read_write> blockOffsets : array<u32>; // 块数
@group(2) @binding(7) var<storage, read> passShift : array<u32>;          // [0] = 本趟移位 0 / 8 / 16

// 组 2 尾部：间接派发 / 绘制参数（缓冲另带 INDIRECT usage；裁定 R26 并入组 2，原组 3 编号作废）
@group(2) @binding(8) var<storage, read_write> dispatchArgs : array<u32>; // → dispatchWorkgroupsIndirect
@group(2) @binding(9) var<storage, read_write> drawArgs : array<u32>;     // → drawIndexedIndirect

// 组 3：每分块数据（三个绑定都带动态偏移，步长 256 B；裁定 R26：原组 4 改为组 3）
@group(3) @binding(0) var<storage, read> chunkStatics : array<vec4<f32>>; // 每 16 f32 一个高斯
@group(3) @binding(1) var<storage, read> chunkSh : array<u32>;            // f16 打包的球谐字流
@group(3) @binding(2) var<uniform> chunk : SplatChunkParams;              // 128 B；步长 256 B
`;
