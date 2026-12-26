import { FULLSCREEN_VS } from './postprocess/Fullscreen';

/**
 * LensDropletsShader – W7 镜头雨滴全屏后处理（线性 HDR、TAA resolve 之后、色调映射之前）。
 *
 * 输入：binding 1 = 场景颜色历史（`scene.sceneColorHistory`，rgba16float、可线性过滤）；
 * 输出：预乘 alpha（one / one-minus-src-alpha）叠加到目标——只有水滴覆盖的像素写色，
 * 其余像素 `discard`（保留目标上已有的雾 / 闪白等 post 层结果）。
 *
 * 坐标：`p = vec2(uv.x * aspect, uv.y)`（单位 = 屏高，uv.y 向下）。两层程序化水滴：
 *   1. 珠滴层 `lensBeads`：每屏高 12×12 哈希网格，每格至多一颗圆顶水滴（半径 / 格内偏移 / 相位 /
 *      生命周期由格哈希决定；占格概率、尺寸随 intensity 增大）；生命周期内淡入 → 停留 → 受重力下滑 → 淡出；
 *   2. 流痕层 `lensStreaks`：7 列的竖直雨痕，圆滴头部 + 向上渐细蛇形尾巴，整体随时间向下滑过屏幕（周期环绕）。
 * 片元：半球圆顶法线（`LENS_DOME_SLOPE` 曲率）→ 折射 UV 偏移（像素量 = params.w × 屏高/1080，
 * 即 1080p 下最大 ≈ 6.8 px）→ 3 次采样（中心 + 对角两点）做滴内轻模糊 → 滴内边缘压暗 +
 * 左上受光方向的菲涅尔亮边与镜面高光点（线性 HDR 值，交给后续曝光 / 色调映射）。
 *
 * 常量与 `src/effect/LensDroplets.ts` 的 TS 镜像（`LENS_DROPLET_*`）逐值对应（规格守卫钉住）。
 * WGSL 约定：uniform 成员只用 vec4<f32>；无三元、无保留字、无导数内建、无递归；
 * `select(f, t, cond)` 参数序为（假值, 真值, 条件）。
 */
export const LENS_DROPLETS_SHADER = FULLSCREEN_VS + /* wgsl */ `
struct LensDropletsUniforms {
  // x = intensity(0..1), y = timeSec, z = aspect(w/h), w = refrPx(1080p 基准最大折射偏移像素)
  params : vec4<f32>,
  // x = widthPx, y = heightPx, z = streakAmount(0..1), w = 保留(0)
  viewport : vec4<f32>,
}

@group(0) @binding(0) var<uniform> u : LensDropletsUniforms;
@group(0) @binding(1) var srcTex : texture_2d<f32>;
@group(0) @binding(2) var srcSmp : sampler;

const LENS_GRID_CELLS : f32 = 12.0;
const LENS_BEAD_RMIN : f32 = 0.07;
const LENS_BEAD_RMAX : f32 = 0.22;
const LENS_BEAD_OFFSET : f32 = 0.14;
const LENS_BEAD_WOBBLE : f32 = 0.02;
const LENS_BEAD_SLIDE : f32 = 0.10;
const LENS_BEAD_DENS_LO : f32 = 0.20;
const LENS_BEAD_DENS_HI : f32 = 0.72;
const LENS_DOME_SLOPE : f32 = 0.85;
const LENS_STREAK_COLS : f32 = 7.0;
const LENS_STREAK_ROWS : f32 = 3.5;
const LENS_STREAK_DENS_LO : f32 = 0.10;
const LENS_STREAK_DENS_HI : f32 = 0.70;
const LENS_STREAK_RMIN : f32 = 0.0065;
const LENS_STREAK_RMAX : f32 = 0.012;
const LENS_STREAK_LEN_MIN : f32 = 0.055;
const LENS_STREAK_LEN_MAX : f32 = 0.13;
const LENS_BLUR_PX : f32 = 2.2;
const LENS_SHADE_FLOOR : f32 = 0.80;
const LENS_SPEC_POW : f32 = 20.0;
const LENS_SPEC_GAIN : f32 = 1.15;
const LENS_RIM_POW : f32 = 2.0;
const LENS_FRESNEL_GAIN : f32 = 0.55;

struct LensDome {
  cover : f32,
  nx : f32,
  ny : f32,
  nz : f32,
}

// 与 TS 镜像 lensHash21 同式（SandstormEffect 同款正弦哈希）。
fn lensHash21(p : vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn lensEmptyDome() -> LensDome {
  var dome : LensDome;
  dome.cover = 0.0;
  dome.nx = 0.0;
  dome.ny = 0.0;
  dome.nz = 1.0;
  return dome;
}

// 珠滴层：每格至多一颗圆顶水滴。偏移 + 抖动 + 下滑 + 半径 ≤ 0.48 格 < 0.5 格 → 永不跨格被裁。
fn lensBeads(p : vec2<f32>, t : f32, inten : f32) -> LensDome {
  var dome = lensEmptyDome();
  let g = p * LENS_GRID_CELLS;
  let id = floor(g);
  let f = fract(g) - vec2<f32>(0.5, 0.5);
  let h0 = lensHash21(id + vec2<f32>(0.13, 7.31));
  let density = mix(LENS_BEAD_DENS_LO, LENS_BEAD_DENS_HI, inten);
  if (h0 > density) { return dome; }
  let h1 = lensHash21(id + vec2<f32>(11.7, 1.93));
  let h2 = lensHash21(id + vec2<f32>(4.21, 19.3));
  let h3 = lensHash21(id + vec2<f32>(23.9, 5.11));
  let h4 = lensHash21(id + vec2<f32>(8.67, 31.7));
  // 生命周期 0..1：淡入 → 停留 → 后半受重力下滑 → 淡出（每格速率 / 相位不同）。
  let life = fract(t * (0.045 + 0.05 * h1) + h2);
  let env = smoothstep(0.0, 0.14, life) * (1.0 - smoothstep(0.80, 1.0, life));
  if (env <= 0.001) { return dome; }
  let size = 0.62 + 0.38 * inten;
  let rad = mix(LENS_BEAD_RMIN, LENS_BEAD_RMAX, h3 * h3) * size * (0.74 + 0.26 * env);
  let slide = smoothstep(0.55, 1.0, life) * LENS_BEAD_SLIDE * (0.35 + 0.65 * h4);
  let wob = vec2<f32>(sin(t * 0.7 + h3 * 6.2832), cos(t * 0.53 + h4 * 6.2832)) * LENS_BEAD_WOBBLE;
  let off = vec2<f32>((h1 - 0.5) * 2.0, (h2 - 0.5) * 2.0) * LENS_BEAD_OFFSET + wob + vec2<f32>(0.0, slide);
  let q = (f - off) / rad;
  let rr = dot(q, q);
  let shape = 1.0 - smoothstep(0.74, 1.0, rr);
  let cover = shape * env;
  if (cover <= 0.0005) { return dome; }
  dome.cover = cover;
  dome.nx = q.x * LENS_DOME_SLOPE;
  dome.ny = q.y * LENS_DOME_SLOPE;
  dome.nz = sqrt(max(1.0 - (dome.nx * dome.nx + dome.ny * dome.ny), 0.0));
  return dome;
}

// 流痕层：7 列竖直雨痕（列内横向位置固定），圆滴头部 + 向上变细的蛇形尾巴，随时间向下滑动（周期环绕）。
fn lensStreaks(p : vec2<f32>, t : f32, inten : f32, amount : f32) -> LensDome {
  var dome = lensEmptyDome();
  let colF = p.x * LENS_STREAK_COLS;
  let ix = floor(colF);
  let fx = colF - ix - 0.5;
  let r0 = lensHash21(vec2<f32>(ix + 3.7, 1.3));
  let density = mix(LENS_STREAK_DENS_LO, LENS_STREAK_DENS_HI, inten);
  if (r0 > density || amount <= 0.001) { return dome; }
  let r1 = lensHash21(vec2<f32>(ix + 17.1, 8.9));
  let r2 = lensHash21(vec2<f32>(ix + 5.3, 27.4));
  let r3 = lensHash21(vec2<f32>(ix + 29.6, 4.2));
  let xoff = (r1 - 0.5) * 0.56;
  let xr = (fx - xoff) / LENS_STREAK_COLS;
  let speed = 0.055 + 0.12 * r2;
  // 特征随 t 增大向 y 增大方向（屏幕下方）移动。
  let qy = p.y * LENS_STREAK_ROWS - t * speed + r3;
  let fy = fract(qy);
  var d = fy - 0.86;
  if (d < -0.5) { d = d + 1.0; }
  let dyH = d / LENS_STREAK_ROWS;
  let size = 0.65 + 0.35 * inten;
  let rHead = (LENS_STREAK_RMIN + (LENS_STREAK_RMAX - LENS_STREAK_RMIN) * r2) * size;
  // 头部：圆滴（d = 0 处）。
  let qh = vec2<f32>(xr, dyH) / rHead;
  let rh2 = dot(qh, qh);
  let cHead = 1.0 - smoothstep(0.74, 1.0, rh2);
  // 尾部：只在头部后方（d < 0）向上拖尾，渐细并蛇形摆动。
  let lenH = (LENS_STREAK_LEN_MIN + (LENS_STREAK_LEN_MAX - LENS_STREAK_LEN_MIN) * r3) * size;
  let lRows = lenH * LENS_STREAK_ROWS;
  var cTail = 0.0;
  var tx = 0.0;
  if (d < 0.0) {
    let sRaw = -d / lRows;
    if (sRaw < 1.0) {
      let s = clamp(sRaw, 0.0, 1.0);
      let hw = rHead * (0.58 - 0.42 * s) * (1.0 - smoothstep(0.70, 1.0, s));
      let wig = sin(s * 5.5 + r1 * 6.2832) * rHead * 0.45 * s;
      let xw = xr - wig;
      if (hw > 1e-6) {
        tx = clamp(xw / hw, -1.0, 1.0);
        let across = 1.0 - smoothstep(0.30, 1.0, abs(tx));
        let fade = smoothstep(0.0, 0.06, s) * (1.0 - smoothstep(0.82, 1.0, s));
        cTail = across * fade;
      }
    }
  }
  let cover = clamp(max(cHead, cTail), 0.0, 1.0) * amount;
  if (cover <= 0.0005) { return dome; }
  let wsum = cHead + cTail + 1e-5;
  let hx = clamp(qh.x, -1.0, 1.0) * LENS_DOME_SLOPE;
  let hy = clamp(qh.y, -1.0, 1.0) * LENS_DOME_SLOPE;
  let txS = tx * LENS_DOME_SLOPE;
  let nx = (hx * cHead + txS * cTail) / wsum;
  let ny = (hy * cHead) / wsum;
  dome.cover = cover;
  dome.nx = nx;
  dome.ny = ny;
  dome.nz = sqrt(max(1.0 - (nx * nx + ny * ny), 0.0));
  return dome;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
  let inten = clamp(u.params.x, 0.0, 1.0);
  if (inten <= 1e-4) { discard; }
  let t = u.params.y;
  let aspect = max(u.params.z, 1e-3);
  let hPx = max(u.viewport.y, 1.0);
  let resScale = hPx / 1080.0;
  let p = vec2<f32>(in.uv.x * aspect, in.uv.y);
  let bead = lensBeads(p, t, inten);
  let streak = lensStreaks(p, t, inten, clamp(u.viewport.z, 0.0, 1.0));
  // 珠滴在前、流痕补空：流痕只在珠滴未覆盖处生效；法线按覆盖度加权归一。
  let wB = bead.cover;
  let wS = streak.cover * (1.0 - bead.cover);
  let cov = wB + wS;
  if (cov <= 0.0005) { discard; }
  let nx = (bead.nx * wB + streak.nx * wS) / cov;
  let ny = (bead.ny * wB + streak.ny * wS) / cov;
  let nz = sqrt(max(1.0 - (nx * nx + ny * ny), 0.0));
  // 折射：UV 偏移（像素量随屏高缩放）——法线朝外的一侧采到对侧来的光（凸透镜倒像）。
  let refrPx = u.params.w * resScale * (0.55 + 0.45 * inten);
  let offUv = vec2<f32>(nx / aspect, ny) * (refrPx / hPx);
  let refrUv = clamp(in.uv - offUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
  // 滴内略模糊：3 次采样（中心 0.5 + 对角两点各 0.25），LOD 恒 0 显式采样（无需导数）。
  let blurPx = LENS_BLUR_PX * resScale;
  let bUv = vec2<f32>(blurPx / (aspect * hPx), blurPx / hPx) * 0.70710678;
  let col0 = textureSampleLevel(srcTex, srcSmp, refrUv, 0.0).rgb;
  let col1 = textureSampleLevel(srcTex, srcSmp, clamp(refrUv + bUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), 0.0).rgb;
  let col2 = textureSampleLevel(srcTex, srcSmp, clamp(refrUv - bUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), 0.0).rgb;
  let refr = col0 * 0.5 + (col1 + col2) * 0.25;
  // 滴内边缘略暗（全内反射 / 光程损失），中心保持直通。
  let shade = LENS_SHADE_FLOOR + (1.0 - LENS_SHADE_FLOOR) * smoothstep(0.0, 1.0, nz);
  // 边缘菲涅尔亮边（左上受光方向偏置）+ 镜面高光点（半程向量 = 视线 + 屏幕左上光）。
  let n3 = vec3<f32>(nx, ny, nz);
  let viewDir = vec3<f32>(0.0, 0.0, 1.0);
  let lightDir = normalize(vec3<f32>(-0.35, -0.45, 0.82));
  let refl = reflect(-viewDir, n3);
  let spec = pow(max(dot(refl, lightDir), 0.0), LENS_SPEC_POW);
  let rim = pow(1.0 - nz, LENS_RIM_POW);
  let lit = clamp(0.5 - 0.5 * (nx * 0.61 + ny * 0.79), 0.0, 1.0);
  let hlScale = (0.6 + 0.4 * inten) * cov;
  let hl = vec3<f32>(1.0, 0.97, 0.93) * ((spec * LENS_SPEC_GAIN + rim * lit * LENS_FRESNEL_GAIN) * hlScale);
  let alpha = cov * (0.78 + 0.22 * inten);
  // 预乘 alpha 输出（one / one-minus-src-alpha）：alpha=cov 让滴内由折射色接管，高光项加性叠加。
  return vec4<f32>(refr * shade * alpha + hl, alpha);
}
`;
/** UBO 布局：2 个 vec4<f32> = 8 floats = 32 B（全 vec4 → 两种 vec2 对齐规则下布局一致）。 */
export const LENS_DROPLETS_UNIFORM_FLOATS = 8;
export const LENS_DROPLETS_UNIFORM_BYTES = LENS_DROPLETS_UNIFORM_FLOATS * 4;
