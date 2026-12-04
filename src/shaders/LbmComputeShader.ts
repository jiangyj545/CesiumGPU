/**
 * LbmComputeShader - WebGPU Compute 实时二维/多层格子玻尔兹曼（LBM D2Q9）流体绕流着色器。
 *
 * 约定：
 * - 9 离散速度索引：0=(0,0), 1=(1,0), 2=(0,1), 3=(-1,0), 4=(0,-1), 5=(1,1), 6=(-1,1), 7=(-1,-1), 8=(1,-1)
 * - 权重：w0=4/9, w1..4=1/9, w5..8=1/36
 * - 所有 UBO 成员均为 vec4<f32>（严格 16B 对齐，免疫 Chrome 157+ vec2/vec3 对齐变化）。
 */

/**
 * `_bufMacro`（`array<vec4<f32>>`）的行距：WebGPU `copyBufferToTexture` 要求源
 * buffer 相邻行间距 = `bytesPerRow`（须 256 B 对齐），而紧密布局只在 `nx*16 % 256
 * == 0` 时才能直接拷。因此宏观场按「带行距」排布：每行 `macroStride`（单位 vec4，
 * = align256(nx·16)/16）个元素，格子 (x, y) 位于 `y * macroStride + x`，行尾
 * 填充不读。compute / 全屏切片 / 贴地切片三处都按同一 stride 索引。
 */
export function cfdMacroStride(nx: number): number {
  return Math.ceil((nx * 16) / 256) * 16;
}

/** 一行的字节数（= stride × 16，恒为 256 的倍数，可直接作 `bytesPerRow`）。 */
export function cfdMacroBytesPerRow(nx: number): number {
  return cfdMacroStride(nx) * 16;
}

export const LBM_D2Q9_STEP_WGSL = /* wgsl */ `
struct LbmParams {
  // x=nx, y=ny, z=omega (1/tau), w=inletUx
  p0: vec4<f32>,
  // x=inletUy, y=usePeriodic, z=macroStride（vec4 单位的行距）, w=0
  p1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: LbmParams;
@group(0) @binding(1) var<storage, read> fIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> fOut: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<u32>;
@group(0) @binding(4) var<storage, read_write> macroOut: array<vec4<f32>>;

const EX = array<i32, 9>(0, 1, 0, -1, 0, 1, -1, -1, 1);
const EY = array<i32, 9>(0, 0, 1, 0, -1, 1, 1, -1, -1);
const W = array<f32, 9>(
  4.0 / 9.0,
  1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
  1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
);
const OPP = array<u32, 9>(0u, 3u, 4u, 1u, 2u, 7u, 8u, 5u, 6u);

fn feq(q: u32, rho: f32, ux: f32, uy: f32) -> f32 {
  let cu = f32(EX[q]) * ux + f32(EY[q]) * uy;
  let u2 = ux * ux + uy * uy;
  return W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.p0.x);
  let ny = u32(params.p0.y);
  if (gid.x >= nx || gid.y >= ny) {
    return;
  }

  let rowStride = max(u32(params.p1.z), nx);
  let idx = gid.y * nx + gid.x;
  let macroIdx = gid.y * rowStride + gid.x;
  let base = idx * 9u;
  let omega = clamp(params.p0.z, 0.1, 1.92);

  // Pull-scheme streaming：从邻居拉取分布函数
  var f: array<f32, 9>;
  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    let sx = (i32(gid.x) - EX[q] + i32(nx)) % i32(nx);
    let sy = (i32(gid.y) - EY[q] + i32(ny)) % i32(ny);
    let srcIdx = u32(sy) * nx + u32(sx);
    if (solidMask[srcIdx] != 0u) {
      // 固壁反弹（half-way bounce-back）
      f[q] = fIn[base + OPP[q]];
    } else {
      f[q] = fIn[srcIdx * 9u + q];
    }
  }

  // 障碍物内部清零速度并保持静止平衡
  if (solidMask[idx] != 0u) {
    for (var q: u32 = 0u; q < 9u; q = q + 1u) {
      fOut[base + q] = f[OPP[q]];
    }
    macroOut[macroIdx] = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    return;
  }

  // 非周期模式下西侧入口施加平衡态入流、东侧采用零梯度出流
  if (params.p1.y < 0.5 && gid.x == 0u) {
    let uInX = clamp(params.p0.w, -0.15, 0.15);
    let uInY = clamp(params.p1.x, -0.15, 0.15);
    for (var q: u32 = 0u; q < 9u; q = q + 1u) {
      f[q] = feq(q, 1.0, uInX, uInY);
    }
  } else if (params.p1.y < 0.5 && gid.x == nx - 1u) {
    let leftBase = (gid.y * nx + (nx - 2u)) * 9u;
    for (var q: u32 = 0u; q < 9u; q = q + 1u) {
      f[q] = fIn[leftBase + q];
    }
  }

  var rho = 0.0;
  var ux = 0.0;
  var uy = 0.0;
  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    rho += f[q];
    ux += f32(EX[q]) * f[q];
    uy += f32(EY[q]) * f[q];
  }
  let safeRho = max(0.2, rho);
  ux = clamp(ux / safeRho, -0.25, 0.25);
  uy = clamp(uy / safeRho, -0.25, 0.25);

  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    fOut[base + q] = f[q] + omega * (feq(q, safeRho, ux, uy) - f[q]);
  }
  macroOut[macroIdx] = vec4<f32>(safeRho, ux, uy, 0.0);
}
`;

/** 将实时 LBM 速度/涡度场映射为彩虹色带的切片可视化着色器。 */
export const CFD_SLICE_RENDER_WGSL = /* wgsl */ `
struct CfdSliceUniforms {
  // x=nx, y=ny, z=speedScale, w=opacity
  cfg: vec4<f32>,
  // x=macroStride（vec4 单位的行距）, yzw=0
  rowStride: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cfg: CfdSliceUniforms;
@group(0) @binding(1) var<storage, read> macroField: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0),
  );
  let uv = uvs[vid];
  var out: VsOut;
  out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  out.uv = uv;
  return out;
}

fn jetColor(t: f32) -> vec3<f32> {
  let c = clamp(t, 0.0, 1.0);
  let r = clamp(1.5 - abs(4.0 * c - 3.0), 0.0, 1.0);
  let g = clamp(1.5 - abs(4.0 * c - 2.0), 0.0, 1.0);
  let b = clamp(1.5 - abs(4.0 * c - 1.0), 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let nx = u32(max(1.0, cfg.cfg.x));
  let ny = u32(max(1.0, cfg.cfg.y));
  let rowStride = max(u32(max(cfg.rowStride.x, 0.0)), nx);
  let ix = min(nx - 1u, u32(clamp(in.uv.x, 0.0, 0.9999) * f32(nx)));
  let iy = min(ny - 1u, u32(clamp(in.uv.y, 0.0, 0.9999) * f32(ny)));
  let m = macroField[iy * rowStride + ix];
  if (m.w > 0.5) {
    return vec4<f32>(0.22, 0.25, 0.30, cfg.cfg.w);
  }
  let spd = length(m.yz) * cfg.cfg.z;
  let col = jetColor(spd);
  return vec4<f32>(col, cfg.cfg.w * clamp(0.25 + spd * 0.75, 0.0, 1.0));
}
`;

/**
 * 贴地 CFD 切片着色器（`CfdGeoSlice`）：经纬度矩形网格逐顶点投到归一化 ECEF
 * 地表，`viewProj` 投影；片元按 uv 从 `macroTex`（rgba32float，`copyBufferToTexture`
 * 自 `_bufMacro` 拷来，纹素 16 B = vec4<f32>，内容 = 密度, ux, uy, 固壁标记）
 * **采样**宏观场（不读 storage），
 * 色带 / 透明度与全屏 `CFD_SLICE_RENDER_WGSL` 完全一致（同一 jet 色带、同一
 * 固壁灰、同一 alpha 公式），仅几何来源不同。
 *
 * Uniform 布局（96 B，仿 CircleScan）：
 *   offset  0 : viewProj mat4x4<f32>
 *   offset 64 : color    vec4<f32>  (rgb = 固壁格颜色, a = 1 占位)
 *   offset 80 : params   vec4<f32>  (x = speedScale, y = opacity, zw = 未用)
 *
 * 纹理坐标（CPU 侧按纹素中心烘焙进顶点属性）：u = (x + 0.5) / nx、v = (y + 0.5) / ny，
 * 顶点 (x, y) 恰好采到第 (x, y) 个格子，格间双线性插值；LBM 格子 (0, 0) 在南西角，
 * 与 `ecefFromLonLatHeight(west, south)` 对齐、纹理第 0 行 = 南边。
 */
export const CFD_GEO_SLICE_WGSL = /* wgsl */ `
struct CfdGeoUniforms {
  viewProj : mat4x4<f32>,
  color    : vec4<f32>,
  params   : vec4<f32>,   // x = speedScale, y = opacity, zw = unused
};

@group(0) @binding(0) var<uniform> geo : CfdGeoUniforms;
@group(0) @binding(1) var macroTex : texture_2d<f32>;
@group(0) @binding(2) var macroSampler : sampler;

struct VSOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0)       uv      : vec2<f32>,
};

@vertex
fn vs_main(
  @location(0) position : vec3<f32>,   // normalised ECEF surface point
  @location(1) uvIn     : vec2<f32>,   // 纹素中心坐标（x → 东, y → 北）
) -> VSOut {
  var out : VSOut;
  out.clipPos = geo.viewProj * vec4<f32>(position, 1.0);
  out.uv = uvIn;
  return out;
}

fn jetColor(t: f32) -> vec3<f32> {
  let c = clamp(t, 0.0, 1.0);
  let r = clamp(1.5 - abs(4.0 * c - 3.0), 0.0, 1.0);
  let g = clamp(1.5 - abs(4.0 * c - 2.0), 0.0, 1.0);
  let b = clamp(1.5 - abs(4.0 * c - 1.0), 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  let m = textureSampleLevel(macroTex, macroSampler, in.uv, 0.0);
  let opacity = geo.params.y;
  if (m.w > 0.5) {
    return vec4<f32>(geo.color.rgb, opacity);
  }
  let spd = length(m.yz) * geo.params.x;
  let col = jetColor(spd);
  return vec4<f32>(col, opacity * clamp(0.25 + spd * 0.75, 0.0, 1.0));
}
`;

export default LBM_D2Q9_STEP_WGSL;
