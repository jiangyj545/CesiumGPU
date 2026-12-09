import { GROUND_DEPTH_BIAS_WGSL } from '../scene/groundDepthBias';

/**
 * Pick shader — id-encoding fragment for GPU picking (spike).
 *
 * Reuses the G-Buffer uniform layout so existing Primitive bind groups remain
 * bind-group compatible (group 0 camera UBO, group 1 model UBO + texture +
 * sampler). The per-primitive id is supplied via an extra group 2 uniform.
 *
 * id encoding (24-bit):
 *   r = (id      ) & 0xFF / 255
 *   g = (id >>  8) & 0xFF / 255
 *   b = (id >> 16) & 0xFF / 255
 *   a = 255
 * id = 0 renders as (0,0,0,0) — the clear value means "background / no hit".
 */
export const PICK_SHADER = /* wgsl */`
// 336B camera UBO — layout single source of truth: src/renderer/CameraUniforms.ts
// nearFar 必须显式 @align(16)（本机 Chrome 157.0.8103.80 实测 uniform vec2 按
// 8B 自然对齐，此前版本 16B；不钉住则 RTC 尾段前移 16B 读到错位数据，RTC 图元
// pick 视图整片消失/乱飞）——与 GBufferShader 同款钉法，保证 pick id 平面与
// 深度平面逐像素同面。
// 2026-11-27 起 flag=0 世界坐标图元（影像 / 地形瓦片、实体线面）的裁剪同样走
// 尾段——三条裁剪路径全读它，相机缓冲（Scene / PickPass）必须写全尾段。
struct CameraUniforms {
  viewMatrix      : mat4x4<f32>,   // @0   (64B)
  projMatrix      : mat4x4<f32>,   // @64  (64B)
  viewProjMatrix  : mat4x4<f32>,   // @128 (64B)
  cameraPosition  : vec4<f32>,     // @192 (16B)
  viewportSize    : vec2<f32>,     // @208 (8B)
  @align(16) nearFar : vec2<f32>,          // @224 (8B) x = near, y = far
  viewRotProj     : mat4x4<f32>,   // @240 (64B) RTC: proj·viewRot（view 平移置零）
  camHi           : vec4<f32>,     // @304 (16B) RTC: 相机位置 double-single 高位
  camLo           : vec4<f32>,     // @320 (16B) RTC: 低位
}

struct ModelUniforms {
  modelMatrix  : mat4x4<f32>,
  normalMatrix : mat4x4<f32>,
  originHi     : vec4<f32>,    // @128 RTC: 几何中心高位，w=flag(1=origin RTC, 2=矩阵 RTC)
  originLo     : vec4<f32>,    // @144 RTC: 中心低位；顶点 = 相对中心偏移（flag=1）/ 矩阵平移低位（flag=2）
}

struct PickIdUniform {
  id : u32,
}

@group(0) @binding(0) var<uniform> camera : CameraUniforms;
@group(1) @binding(0) var<uniform> model  : ModelUniforms;
@group(2) @binding(0) var<uniform> pickId : PickIdUniform;

${GROUND_DEPTH_BIAS_WGSL}
struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) uv       : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) clipPosition : vec4<f32>,
}

// RTC（相对相机渲染）裁剪位置：与 GBufferShader.vs_main 同款 hi/lo 差分，
// 保证 pick id 平面与深度平面逐像素同面（seg↔depth 配对不破）。
fn rtcClipPos(posRel: vec3<f32>) -> vec4<f32> {
  let dHi = model.originHi.xyz - camera.camHi.xyz;
  let dLo = model.originLo.xyz - camera.camLo.xyz;
  return camera.viewRotProj * vec4<f32>(posRel + dHi + dLo, 1.0);
}

// 矩阵 RTC（flag=2，Primitive transSplit / Model 图元）：顶点 = 模型局部坐标，
// 模型矩阵 3×3 线性部分 + 平移列 hi/lo 拆分，与 GBufferShader.vs_main flag=2
// 分支逐式相同。缺少此分支时 flag=2（2.0 > 0.5）会落进上式把 glTF 米制局部
// 坐标当作「相对几何中心的归一化偏移」——拾取代理被放大 6378137 倍、挪到
// 离相机 1-2 个地球半径处，画面里的模型拾取不到（2026-11-24 实测：35 页卡车
// 像素 4 个采样点仅 1 个命中）。
fn transSplitClipPos(p3: vec3<f32>) -> vec4<f32> {
  let m3 = model.modelMatrix;
  let local = vec3<f32>(
    m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
    m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
    m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
  let pRelEye = local + model.originLo.xyz
              + (model.originHi.xyz - camera.camHi.xyz)
              - camera.camLo.xyz;
  return camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
}

// 按模型 RTC flag 分派裁剪位置（2.0 须先于 0.5 判别；flag=0 的世界坐标图元走相机
// 相对精度路径——与 GBufferShader.vs_main 的 else 分支同式，pick id 平面与深度
// 平面仍逐像素同面）。
fn clipPosFor(inPos: vec3<f32>, worldPos: vec4<f32>) -> vec4<f32> {
  if (model.originHi.w > 1.5) {
    return transSplitClipPos(inPos);
  } else if (model.originHi.w > 0.5) {
    return rtcClipPos(inPos);
  }
  // 世界坐标图元的相机相对精度路径：worldPos 与 camHi 同量级，f32 相减精确（Sterbenz），
  // 再减低位、乘去掉平移的投影矩阵——不再有「约 1 的大数相乘相消」带来的米级深度噪声。
  let pRelEye = worldPos.xyz - camera.camHi.xyz - camera.camLo.xyz;
  return camera.viewRotProj * vec4<f32>(pRelEye, 1.0);
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let worldPos = model.modelMatrix * vec4<f32>(in.position, 1.0);
  // 地表图元深度偏置：与 GBufferShader.vs_main 同款（裁剪坐标的最后一步），这些
  // 图元的 pick id 平面与深度平面仍然逐像素同面。
  out.clipPosition = groundDepthBiasClip(clipPosFor(in.position, worldPos), camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
  return out;
}

fn encodeId(id: u32) -> vec4<f32> {
  return vec4<f32>(
    f32( id        & 0xFFu) / 255.0,
    f32((id >>  8) & 0xFFu) / 255.0,
    f32((id >> 16) & 0xFFu) / 255.0,
    1.0
  );
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
  return encodeId(pickId.id);
}

// ── F12 实例级拾取（per-vertex instance id override）─────────────────────────
// 第二顶点缓冲（stride 4, format 'uint32'，shaderLocation 3）携带每顶点实例
// id（CityBlockBuilder 每建筑唯一序号，23-bit）。命中实例的像素输出
// "INSTANCE_FLAG | instanceId" —— bit23 置位把实例 id 与 primitive pickId
// 空间隔离（消费侧 SensorCam / bbox-from-seg 以 INSTANCE_FLAG 判别实例
// 像素；pickId 分配器为 24-bit 递增值，与 bit23 置位空间的碰撞仅在 >8M
// 图元的场景理论可达，实际不出现）。instanceId == 0（未赋值顶点）回退
// primitive pickId，保证部分顶点缺失 id 时拾取语义仍正确。

struct InstancedVertexInput {
  @location(0) position   : vec3<f32>,
  @location(1) normal     : vec3<f32>,
  @location(2) uv         : vec2<f32>,
  @location(3) instanceId : u32,
}

struct InstancedVertexOutput {
  @builtin(position) clipPosition : vec4<f32>,
  // WGSL 规则：整型 user-defined 顶点输出必须显式 @interpolate(flat)，
  // 否则整个 ShaderModule 解析失败（2026-09-22 headless 实测：缺此属性时
  // vs_main/vs_instanced 一并 invalid → pick id 平面全 0）。
  @location(0) @interpolate(flat) instanceId : u32,
}

@vertex
fn vs_instanced(in: InstancedVertexInput) -> InstancedVertexOutput {
  var out: InstancedVertexOutput;
  let worldPos = model.modelMatrix * vec4<f32>(in.position, 1.0);
  // 同 vs_main：实例级拾取与主拾取入口共用同一份 model UBO（含 originLo.w 开关）。
  out.clipPosition = groundDepthBiasClip(clipPosFor(in.position, worldPos), camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
  out.instanceId = in.instanceId;
  return out;
}

const INSTANCE_FLAG: u32 = 0x800000u;

@fragment
fn fs_instanced(in: InstancedVertexOutput) -> @location(0) vec4<f32> {
  let id = select(INSTANCE_FLAG | in.instanceId, pickId.id, in.instanceId == 0u);
  return encodeId(id);
}

// ── S3 拾取 MRT 变体：未抖动 worldPos 附件（TAA 开启时 PickPass 使用）────────
// TAA 开启时 G-Buffer 的 worldPos 是抖动采样，直接拷 1×1 会偏 ≤ 0.5 px；本变体
// 在拾取 pass 里同时写 id 与 worldPos（两张附件），第二段回读来自这里。
// 三个分支的 worldPos 表达式与 GBufferShader.vs_main 逐式相同（逐位一致的依据：
// 两个 pass 顶点相同、裁剪坐标相同 → 光栅化 / 重心坐标相同 → 插值出的 worldPos 相同）。
struct PickPosVSOut {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0)       worldPosition : vec3<f32>,
}

@vertex
fn vs_main_pos(in: VertexInput) -> PickPosVSOut {
  var out : PickPosVSOut;
  let worldPos4 = model.modelMatrix * vec4<f32>(in.position, 1.0);
  out.worldPosition = worldPos4.xyz;
  out.clipPosition = groundDepthBiasClip(clipPosFor(in.position, worldPos4), camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
  if (model.originHi.w > 1.5) {
    let p3 = vec3<f32>(in.position);
    let m3 = model.modelMatrix;
    let local = vec3<f32>(
      m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
      m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
      m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
    out.worldPosition = model.originHi.xyz + model.originLo.xyz + local;
  } else if (model.originHi.w > 0.5) {
    out.worldPosition = model.originHi.xyz + in.position;
  }
  return out;
}

struct PickPosInstancedVSOut {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0) @interpolate(flat) instanceId : u32,
  @location(1) worldPosition : vec3<f32>,
}

@vertex
fn vs_instanced_pos(in: InstancedVertexInput) -> PickPosInstancedVSOut {
  var out : PickPosInstancedVSOut;
  let worldPos4 = model.modelMatrix * vec4<f32>(in.position, 1.0);
  out.worldPosition = worldPos4.xyz;
  out.clipPosition = groundDepthBiasClip(clipPosFor(in.position, worldPos4), camera.nearFar.x, camera.nearFar.y, model.originLo.w > 0.5);
  if (model.originHi.w > 1.5) {
    let p3 = vec3<f32>(in.position);
    let m3 = model.modelMatrix;
    let local = vec3<f32>(
      m3[0][0] * p3.x + m3[1][0] * p3.y + m3[2][0] * p3.z,
      m3[0][1] * p3.x + m3[1][1] * p3.y + m3[2][1] * p3.z,
      m3[0][2] * p3.x + m3[1][2] * p3.y + m3[2][2] * p3.z);
    out.worldPosition = model.originHi.xyz + model.originLo.xyz + local;
  } else if (model.originHi.w > 0.5) {
    out.worldPosition = model.originHi.xyz + in.position;
  }
  out.instanceId = in.instanceId;
  return out;
}

struct PickPosOut {
  @location(0) id  : vec4<f32>,
  @location(1) pos : vec4<f32>,
}

@fragment
fn fs_main_pos(in: PickPosVSOut) -> PickPosOut {
  var out : PickPosOut;
  out.id = encodeId(pickId.id);
  out.pos = vec4<f32>(in.worldPosition, 1.0);
  return out;
}

@fragment
fn fs_instanced_pos(in: PickPosInstancedVSOut) -> PickPosOut {
  var out : PickPosOut;
  let id = select(INSTANCE_FLAG | in.instanceId, pickId.id, in.instanceId == 0u);
  out.id = encodeId(id);
  out.pos = vec4<f32>(in.worldPosition, 1.0);
  return out;
}
`;

/**
 * Id-encode precision test shader — draws a full-screen triangle that outputs
 * the encoded id of a uniform, used to verify a rgba8unorm round-trip is
 * lossless (fragment → render target → copyTextureToBuffer → decode).
 */
export const PICK_ID_TEST_SHADER = /* wgsl */`
struct PickIdUniform {
  id : u32,
}

@group(0) @binding(0) var<uniform> pickId : PickIdUniform;

struct VertexOutput {
  @builtin(position) clipPosition : vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  var corners = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  var out: VertexOutput;
  out.clipPosition = vec4<f32>(corners[vertexIndex], 0.0, 1.0);
  return out;
}

fn encodeId(id: u32) -> vec4<f32> {
  return vec4<f32>(
    f32( id        & 0xFFu) / 255.0,
    f32((id >>  8) & 0xFFu) / 255.0,
    f32((id >> 16) & 0xFFu) / 255.0,
    1.0
  );
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
  return encodeId(pickId.id);
}
`;
