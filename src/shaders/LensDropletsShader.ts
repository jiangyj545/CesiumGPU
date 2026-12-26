import { FULLSCREEN_VS } from './postprocess/Fullscreen';

/**
 * LensDropletsShader – W7 镜头雨滴全屏后处理（线性 HDR、TAA resolve 之后、色调映射之前）；
 * 波 F-C R4「同域差值叠加」：纯加色（dst 保留 100%、alpha 输出 0）+ delta 差值图案 + 轻微集光净提亮，
 * 去「蝌蚪拖尾」，全视角可用。
 *
 * 输入：binding 1 = 场景颜色历史（`scene.sceneColorHistory`，rgba16float、可线性过滤）；
 * 输出：同域差值纯加色（color one/one、alpha zero/one，alpha 输出 0）——目标像素 100% 保留（dst 的雾 / 闪白基线不丢），
 * 只给水滴覆盖的像素叠加 `deltaRefr + hl`，其余 `discard`。折射源不含雾/雨丝/闪白是已知坑（见 LensDroplets.ts 头注）。
 *
 * 坐标：`p = vec2(uv.x * aspect, uv.y)`（单位 = 屏高，uv.y 向下）。两层程序化水滴：
 *   1. 珠滴层 `lensBeads`：每屏高 12×12 哈希网格，每格至多一颗圆顶水滴（半径 / 格内偏移 / 相位 /
 *      生命周期由格哈希决定；占格概率、尺寸随 intensity 增大；半径 0.09–0.30 格、sqrt(h3) 偏中大珠）；
 *      生命周期内淡入 → 停留 → 受重力下滑 → 淡出；形状始终是圆（滑移只位移不变形 → 不拉尖尾）。
 *   2. 流痕层 `lensStreaks`：10 列细短水痕，头部一颗小圆珠 + 上方最多 2 颗渐小的短泪珠（椭圆纵径
 *      = LENS_STREAK_TAIL_ELONG × 横径，按列哈希随机缺席 → 断续珠串，不是连续长尾 / 墨滴）；随时间下移。
 * 片元（R4「同域差值叠加」）：dst 原样保留（纯加色 one/one、alpha 槽 zero/one、输出 alpha=0），out = dst + deltaRefr + hl：
 *   - delta = clamp(refr×(LENS_REFR_GAIN 1.55 × grad) − base, ≥ −base×LENS_DARK_CLAMP 0.30) × lensW × cov，
 *     lensW = smoothstep(0, LENS_CORE_SOFT 0.55, nz)（滴内主体全权重、外缘经 cov AA 归零）；
 *     refr/base 同属 src 历史域 → dst 的雾亮基线不丢（不再有烟色珠）；grad = GRAD_BASE 1.10 + ny×0.08（下缘亮/上缘收）。
 *   - 鱼眼缩小采样：`zoomUv = centerUv + rel × LENS_ZOOM_PULL(2.0)` 向滴心外围取材 → 把滴心周围约 2 倍半径的
 *     一大圈背景压缩进珠内；再叠半球圆顶法线弯曲 `−n_xy × refrPx`（基准 13 px @1080p，钳 ≤ LENS_REFR_MAX_PX 12 px）。
 *   - 色散：R/B 沿滴径向各偏 ±LENS_DISPERSION_PX（0.35 px @1080p），G 直通 → vec3(R.r, G.g, B.b)。
 *   - 高光：Fresnel 亮环（pow(1−nz, 2.2) × 0.85，上左受光偏置、环位于外侧约 20%）+ 柔主高光（pow 28 × 0.8，偏上 1/3）
 *     + 弱二次反射点（pow 42 × 0.32，右下）。
 * 常量与 `src/effect/LensDroplets.ts` 的 TS 镜像（`LENS_DROPLET_*`）逐值对应（规格守卫钉住）。
 * WGSL 约定：uniform 成员只用 vec4<f32>；无三元、无保留字、无导数内建、无递归。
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
const LENS_BEAD_RMIN : f32 = 0.09;
const LENS_BEAD_RMAX : f32 = 0.30;
const LENS_BEAD_OFFSET : f32 = 0.09;
const LENS_BEAD_WOBBLE : f32 = 0.02;
const LENS_BEAD_SLIDE : f32 = 0.08;
const LENS_BEAD_DENS_LO : f32 = 0.20;
const LENS_BEAD_DENS_HI : f32 = 0.80;
const LENS_DOME_SLOPE : f32 = 0.92;
const LENS_STREAK_COLS : f32 = 10.0;
const LENS_STREAK_ROWS : f32 = 3.5;
const LENS_STREAK_DENS_LO : f32 = 0.08;
const LENS_STREAK_DENS_HI : f32 = 0.55;
const LENS_STREAK_RMIN : f32 = 0.004;
const LENS_STREAK_RMAX : f32 = 0.0075;
const LENS_STREAK_TAIL_GAP : f32 = 2.2;
const LENS_STREAK_TAIL_RX1 : f32 = 0.55;
const LENS_STREAK_TAIL_RX2 : f32 = 0.38;
const LENS_STREAK_TAIL_ELONG : f32 = 1.25;
const LENS_STREAK_TAIL_GATE1 : f32 = 0.35;
const LENS_STREAK_TAIL_GATE2 : f32 = 0.65;
const LENS_BLUR_PX : f32 = 2.2;
const LENS_DISPERSION_PX : f32 = 0.35;
const LENS_REFR_GAIN : f32 = 1.55;
const LENS_GRAD_BASE : f32 = 1.10;
const LENS_GRAD_NY : f32 = 0.08;
const LENS_DARK_CLAMP : f32 = 0.30;
const LENS_CORE_SOFT : f32 = 0.55;
const LENS_ZOOM_PULL : f32 = 2.0;
const LENS_REFR_MAX_PX : f32 = 12.0;
const LENS_SPEC_POW : f32 = 28.0;
const LENS_SPEC_GAIN : f32 = 0.8;
const LENS_SPEC2_POW : f32 = 42.0;
const LENS_SPEC2_GAIN : f32 = 0.32;
const LENS_RIM_POW : f32 = 2.2;
const LENS_FRESNEL_GAIN : f32 = 0.85;

struct LensDome {
  cover : f32,
  nx : f32,
  ny : f32,
  nz : f32,
  cx : f32,
  cy : f32,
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
  dome.cx = 0.0;
  dome.cy = 0.0;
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
  let rad = mix(LENS_BEAD_RMIN, LENS_BEAD_RMAX, sqrt(h3)) * size * (0.74 + 0.26 * env);
  let slide = smoothstep(0.55, 1.0, life) * LENS_BEAD_SLIDE * (0.35 + 0.65 * h4);
  let wob = vec2<f32>(sin(t * 0.7 + h3 * 6.2832), cos(t * 0.53 + h4 * 6.2832)) * LENS_BEAD_WOBBLE;
  let off = vec2<f32>((h1 - 0.5) * 2.0, (h2 - 0.5) * 2.0) * LENS_BEAD_OFFSET + wob + vec2<f32>(0.0, slide);
  let q = (f - off) / rad;
  let rr = dot(q, q);
  let shape = 1.0 - smoothstep(0.74, 1.0, rr);
  let cover = shape * env;
  if (cover <= 0.0005) { return dome; }
  dome.cover = cover;
  // 滴水中心（p 坐标 = 屏高单位）：格心 + 格内偏移 → 供 fs 做放大映射（center + rel×ZOOM）。
  dome.cx = (id.x + 0.5 + off.x) / LENS_GRID_CELLS;
  dome.cy = (id.y + 0.5 + off.y) / LENS_GRID_CELLS;
  dome.nx = q.x * LENS_DOME_SLOPE;
  dome.ny = q.y * LENS_DOME_SLOPE;
  dome.nz = sqrt(max(1.0 - (dome.nx * dome.nx + dome.ny * dome.ny), 0.0));
  return dome;
}

// 流痕层：10 列细短水痕（列内横向位置固定）——头部小圆珠 + 上方最多 2 颗渐小的短泪珠（断续、随机缺席），
// 随时间向下滑动（周期环绕）。尾珠是独立椭圆小珠而非连续尖尾 → 读作挂在镜头上的水珠串，不是墨滴拖尾。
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
  let r4 = lensHash21(vec2<f32>(ix + 41.7, 11.9));
  let xoff = (r1 - 0.5) * 0.56;
  let xr = (fx - xoff) / LENS_STREAK_COLS;
  let speed = 0.07 + 0.09 * r2;
  // 特征随 t 增大向 y 增大方向（屏幕下方）移动。
  let qy = p.y * LENS_STREAK_ROWS - t * speed + r3;
  let fy = fract(qy);
  var d = fy - 0.86;
  if (d < -0.5) { d = d + 1.0; }
  let dyH = d / LENS_STREAK_ROWS;
  let size = 0.65 + 0.35 * inten;
  let rHead = (LENS_STREAK_RMIN + (LENS_STREAK_RMAX - LENS_STREAK_RMIN) * r2) * size;
  // 头部：圆滴（d = 0 处），覆盖最大者作为本像素法线来源。
  let qh = vec2<f32>(xr, dyH) / rHead;
  let rh2 = dot(qh, qh);
  var bestC = 1.0 - smoothstep(0.74, 1.0, rh2);
  var bestX = clamp(qh.x, -1.0, 1.0);
  var bestY = clamp(qh.y, -1.0, 1.0);
  // 滴水中心（p 坐标）：列中心 x + 头珠 y = (qy − d + t·speed − r3)/ROWS；尾珠分支改写成各自中心。
  var bestCx = (ix + 0.5 + xoff) / LENS_STREAK_COLS;
  let headPy = (qy - d + t * speed - r3) / LENS_STREAK_ROWS;
  var bestCy = headPy;
  // 尾珠 1：d < 0（头部上方）；横径 rHead×RX1、纵径 ×ELONG；r4 门控 → 有的列没有尾珠（随机中断）。
  if (d < 0.0 && r4 > LENS_STREAK_TAIL_GATE1) {
    let rx1 = rHead * LENS_STREAK_TAIL_RX1;
    let ry1 = rx1 * LENS_STREAK_TAIL_ELONG;
    let q1 = vec2<f32>(xr / rx1, (dyH + rHead * LENS_STREAK_TAIL_GAP) / ry1);
    let c1 = (1.0 - smoothstep(0.74, 1.0, dot(q1, q1))) * 0.85;
    if (c1 > bestC) { bestC = c1; bestX = clamp(q1.x, -1.0, 1.0); bestY = clamp(q1.y, -1.0, 1.0); bestCy = headPy - rHead * LENS_STREAK_TAIL_GAP; }
  }
  // 尾珠 2：再向上 1 个间距；更小更淡（RX2、覆盖 ×0.65），仅 r4 更大的列出现。
  if (d < 0.0 && r4 > LENS_STREAK_TAIL_GATE2) {
    let rx2 = rHead * LENS_STREAK_TAIL_RX2;
    let ry2 = rx2 * LENS_STREAK_TAIL_ELONG;
    let q2 = vec2<f32>(xr / rx2, (dyH + rHead * LENS_STREAK_TAIL_GAP * 2.0) / ry2);
    let c2 = (1.0 - smoothstep(0.74, 1.0, dot(q2, q2))) * 0.65;
    if (c2 > bestC) { bestC = c2; bestX = clamp(q2.x, -1.0, 1.0); bestY = clamp(q2.y, -1.0, 1.0); bestCy = headPy - rHead * LENS_STREAK_TAIL_GAP * 2.0; }
  }
  let cover = clamp(bestC, 0.0, 1.0) * amount;
  if (cover <= 0.0005) { return dome; }
  dome.cover = cover;
  dome.cx = bestCx;
  dome.cy = bestCy;
  dome.nx = bestX * LENS_DOME_SLOPE;
  dome.ny = bestY * LENS_DOME_SLOPE;
  dome.nz = sqrt(max(1.0 - (dome.nx * dome.nx + dome.ny * dome.ny), 0.0));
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
  // 滴水中心（uv）与相对滴心位移：鱼眼缩小采样 = 滴内按 rel×LENS_ZOOM_PULL（K≈2.0 > 1）向滴心外围取材，
  // 把周围一大圈背景压缩进珠内（珠心采滴心处、边缘收进外围环境色；末端 clamp 住 UV）。
  let centerUv = vec2<f32>(((bead.cx * wB + streak.cx * wS) / cov) / aspect, (bead.cy * wB + streak.cy * wS) / cov);
  let rel = in.uv - centerUv;
  let zoomUv = centerUv + rel * LENS_ZOOM_PULL;
  // 凸透镜法线弯曲：n_xy → UV 偏移（随屏高缩放），并钳到 LENS_REFR_MAX_PX 像素上限。
  let refrPx = u.params.w * resScale * (0.55 + 0.45 * inten);
  let offRaw = vec2<f32>(nx / aspect, ny) * (refrPx / hPx);
  let offPx = length(vec2<f32>(offRaw.x * aspect, offRaw.y)) * hPx;
  let maxOffPx = LENS_REFR_MAX_PX * resScale;
  let offClamped = select(offRaw, offRaw * (maxOffPx / max(offPx, 1e-5)), offPx > maxOffPx);
  // 色散：R/B 沿滴径向反向各偏 ±LENS_DISPERSION_PX @1080p（G 直通；珠心径向≈0 → 无色散）。
  let relP = vec2<f32>(rel.x * aspect, rel.y);
  let dispDir = relP / max(length(relP), 1e-6);
  let dispPx = LENS_DISPERSION_PX * resScale;
  let dispUv = vec2<f32>(dispDir.x / aspect, dispDir.y) * (dispPx / hPx);
  // 原景基色（滴边回原景用）：3-tap 对角轻模糊。
  let blurPx = LENS_BLUR_PX * resScale;
  let bUv = vec2<f32>(blurPx / (aspect * hPx), blurPx / hPx) * 0.70710678;
  let baseC = textureSampleLevel(srcTex, srcSmp, in.uv, 0.0).rgb;
  let baseD = textureSampleLevel(srcTex, srcSmp, clamp(in.uv + bUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), 0.0).rgb;
  let baseE = textureSampleLevel(srcTex, srcSmp, clamp(in.uv - bUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), 0.0).rgb;
  let base = (baseC + baseD + baseE) / 3.0;
  // 折射 + 色散三通道（显式 LOD 0，各 1 次采样）：G 直通、R/B 沿滴径向 ±dispUv。
  let refrUvG = clamp(zoomUv - offClamped, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
  let refrUvR = clamp(refrUvG - dispUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
  let refrUvB = clamp(refrUvG + dispUv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
  let colR = textureSampleLevel(srcTex, srcSmp, refrUvR, 0.0);
  let colG = textureSampleLevel(srcTex, srcSmp, refrUvG, 0.0);
  let colB = textureSampleLevel(srcTex, srcSmp, refrUvB, 0.0);
  let refr = vec3<f32>(colR.r, colG.g, colB.b);
  // 中心权重 lensW = smoothstep(0, LENS_CORE_SOFT 0.55, nz)：滴内主体全权重（折射差值最强）→ 外缘经 cov 形状 AA 平滑归零。
  let lensW = smoothstep(0.0, LENS_CORE_SOFT, nz);
  // R4 同域差值叠加：dst 原样保留（纯加色，alpha 输出 0）；refr 与 base 同属 src 历史域，
  // delta = refr×(GAIN×grad) − base —— dst 的雾亮基线不丢，珠内显示被压缩弯折后的差值图案。
  // grad 随 ny：下缘更亮（集光/焦散感）、上缘略收。
  let n3 = vec3<f32>(nx, ny, nz);
  let lightDir = normalize(vec3<f32>(-0.28, -0.55, 0.80));
  let lightDir2 = normalize(vec3<f32>(0.42, 0.30, 0.86));
  let refl = reflect(vec3<f32>(0.0, 0.0, -1.0), n3);
  let spec = pow(max(dot(refl, lightDir), 0.0), LENS_SPEC_POW) * LENS_SPEC_GAIN;
  let spec2 = pow(max(dot(refl, lightDir2), 0.0), LENS_SPEC2_POW) * LENS_SPEC2_GAIN;
  let rimRaw = pow(1.0 - nz, LENS_RIM_POW);
  let rim = rimRaw * LENS_FRESNEL_GAIN;
  let lit = clamp(0.5 - 0.5 * (nx * 0.61 + ny * 0.79), 0.0, 1.0);
  let hlScale = (0.6 + 0.4 * inten) * cov;
  let hl = vec3<f32>(1.0, 0.98, 0.94) * ((spec + spec2 + rim * (0.35 + 0.65 * lit)) * hlScale);
  // 负 delta 每通道钳 ≥ −base×DARK_CLAMP（最暗只扣原像素 src 值的三成 → 绝不整块变黑珠）；
  // 差值乘 lensW×cov（中心强、形状 AA 边缘平滑淡出），输出 = dst + deltaRefr + hl（alpha=0：不改 dst 的 alpha）。
  let grad = LENS_GRAD_BASE + ny * LENS_GRAD_NY;
  let deltaRaw = refr * (LENS_REFR_GAIN * grad) - base;
  let deltaFloor = -base * LENS_DARK_CLAMP;
  let deltaClamped = max(deltaRaw, deltaFloor);
  let deltaRefr = deltaClamped * (lensW * cov);
  return vec4<f32>(deltaRefr + hl, 0.0);
}
`;
/** UBO 布局：2 个 vec4<f32> = 8 floats = 32 B（全 vec4 → 两种 vec2 对齐规则下布局一致）。 */
export const LENS_DROPLETS_UNIFORM_FLOATS = 8;
export const LENS_DROPLETS_UNIFORM_BYTES = LENS_DROPLETS_UNIFORM_FLOATS * 4;
