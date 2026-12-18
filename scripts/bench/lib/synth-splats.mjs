// synth-splats.mjs – 确定性合成 3DGS 数据（纯 ESM、零依赖，Node 夹具与浏览器页面均可 import）。
//
// 用途：scripts/bench 的 `splats-1m` 场景（1,048,576 高斯）。同 seed 同输出，
// 不用 Math.random、不用 Date。数据坐标系约定为「y 向上」（x 东、y 上、z 南，单位米，
// 200 m × 200 m × 15 m 起伏地形片 + 10 个密集团块 + 外围稀疏环），与
// SplatModel/SplatLayer 的 `axis: 'y-up'` 配合（modelMatrix = ENU × rotX(+90°)）。
// 布局照 .omc/plans/perf-splat-lod-design.md §3：55% 地形片 / 25% 团块 / 20% 外围。

/** 基色系数（f_dc → rgb 线性直流项，与 SplatPlyLoader 同值）。 */
export const SH_C0 = 0.28209479177387814;

/** 确定性 PRNG（mulberry32，与 buildSampleCityTileset.mjs 同款）。 */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 标准正态（Box–Muller），输入 rng() ∈ [0,1)。 */
function gaussian(rng) {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/** 地形片高程（米）：低频起伏，范围约 [0.5, 14]。 */
function terrainHeight(x, z) {
  const h = 6 + 3 * Math.sin(x / 23) * Math.cos(z / 19) + 1.5 * Math.sin((x + z) / 11);
  return Math.min(14, Math.max(0.5, h));
}

/** 高度分三档的色带（低绿 / 中褐 / 高雪白）+ 小抖动 + 5–15 m 尺度的明暗斑块。 */
function colorForHeight(x, z, y, rng) {
  const j = () => (rng() - 0.5) * 0.06;
  // 明暗斑块：高斯云重叠会把逐点随机抖动平均掉，只有空间相关的中尺度明暗才能
  // 在合成画面里留下亮度方差（bench 探针 variance 判据依赖它；v1 纯色带方差仅 76）。
  const patch = 0.5 + 0.5 * Math.sin(x / 2.1 + 0.7 * Math.sin(z / 3.3)) * Math.cos(z / 2.7);
  const gain = 0.32 + 0.88 * patch; // [0.32, 1.20]
  let c;
  if (y < 4) c = [0.3 + j(), 0.55 + j(), 0.3 + j()];
  else if (y < 10) c = [0.62 + j(), 0.5 + j(), 0.36 + j()];
  else c = [0.84 + j(), 0.86 + j(), 0.92 + j()];
  return [c[0] * gain, c[1] * gain, c[2] * gain];
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/**
 * 生成 3DGS 原始输入（SplatRawInput 形状，见 src/splats/SplatData.ts）。
 * @param {{ count?: number, seed?: number, layout?: 'mixed' | 'grid' }} [options]
 */
export function makeSyntheticSplats(options = {}) {
  const count = options.count ?? 1_048_576;
  const seed = options.seed ?? 20261218;
  const layout = options.layout ?? 'mixed';
  if (!Number.isInteger(count) || count < 0) throw new Error(`makeSyntheticSplats: count 非负整数，收到 ${count}`);
  if (layout !== 'mixed' && layout !== 'grid') throw new Error(`makeSyntheticSplats: 未知 layout ${layout}`);

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const rgb = new Float32Array(count * 3);
  const opacity = new Float32Array(count);
  const rng = mulberry32(seed);

  // mixed 布局的三段配额：地形 55% / 团块 25% / 外围 20%
  const nTerrain = layout === 'grid' ? count : Math.floor(count * 0.55);
  const nCluster = layout === 'grid' ? 0 : Math.floor(count * 0.25);

  // 团块中心（固定数量 10，确定性）
  const CLUSTERS = 10;
  const centers = [];
  for (let c = 0; c < CLUSTERS; c++) {
    centers.push({
      x: (rng() * 2 - 1) * 85,
      y: 2 + rng() * 8,
      z: (rng() * 2 - 1) * 85,
      sigma: 4 + rng() * 5,
    });
  }
  // grid 布局的网格边长（使格数 ≈ count，格子近方形，铺满 200 m × 200 m）
  const gridSide = Math.max(1, Math.ceil(Math.sqrt(count)));
  const gridStep = 200 / gridSide;

  for (let i = 0; i < count; i++) {
    let x, y, z;
    if (i < nTerrain) {
      if (layout === 'grid') {
        // 规则网格 + 抖动（±0.35 格）
        const gx = i % gridSide;
        const gz = Math.floor(i / gridSide);
        x = clamp(-100 + (gx + 0.5 + (rng() - 0.5) * 0.7) * gridStep, -100, 100);
        z = clamp(-100 + (gz + 0.5 + (rng() - 0.5) * 0.7) * gridStep, -100, 100);
        y = terrainHeight(x, z) + 0.3 * gaussian(rng);
      } else {
        x = (rng() * 2 - 1) * 100;
        z = (rng() * 2 - 1) * 100;
        y = terrainHeight(x, z);
      }
      y = Math.max(0.05, y);
    } else if (i < nTerrain + nCluster) {
      const c = centers[Math.floor(rng() * CLUSTERS)];
      x = clamp(c.x + gaussian(rng) * c.sigma, -140, 140);
      z = clamp(c.z + gaussian(rng) * c.sigma, -140, 140);
      y = Math.max(0.05, c.y + gaussian(rng) * c.sigma * 0.45);
    } else {
      // 外围稀疏环：半径 100..145 m
      const ang = rng() * Math.PI * 2;
      const r = 100 + rng() * 45;
      x = Math.cos(ang) * r;
      z = Math.sin(ang) * r;
      y = 0.5 + rng() * 12;
    }

    const o3 = i * 3;
    positions[o3] = x;
    positions[o3 + 1] = y;
    positions[o3 + 2] = z;

    // 尺度：对数正态中位 5.48 cm、σ=0.5（2.5%~97.5% ≈ 2~15 cm），夹到 [0.02, 0.15]
    const base = 0.0548 * Math.exp(0.5 * gaussian(rng));
    const aniso = 1 + (rng() - 0.5) * 0.3;
    scales[o3] = clamp(base / aniso, 0.02, 0.15);
    scales[o3 + 1] = clamp(base * aniso, 0.02, 0.15);
    scales[o3 + 2] = clamp(base, 0.02, 0.15);

    // 随机单位四元数（四维高斯归一化；x,y,z,w）
    const o4 = i * 4;
    let qx = gaussian(rng), qy = gaussian(rng), qz = gaussian(rng), qw = gaussian(rng);
    let qlen = Math.hypot(qx, qy, qz, qw);
    if (!(qlen > 1e-12)) { qx = 0; qy = 0; qz = 0; qw = 1; qlen = 1; }
    rotations[o4] = qx / qlen;
    rotations[o4 + 1] = qy / qlen;
    rotations[o4 + 2] = qz / qlen;
    rotations[o4 + 3] = qw / qlen;

    const col = colorForHeight(x, z, y, rng);
    rgb[o3] = clamp(col[0], 0.05, 0.98);
    rgb[o3 + 1] = clamp(col[1], 0.05, 0.98);
    rgb[o3 + 2] = clamp(col[2], 0.05, 0.98);

    opacity[i] = 0.55 + rng() * 0.4; // [0.55, 0.95)
  }

  return { positions, scales, rotations, rgb, opacity, shDegree: 0, shRest: null };
}

/**
 * SplatRawInput → 标准 3DGS binary_little_endian PLY（SplatPlyLoader 可解码）。
 * 只写直流色（f_dc_0..2，阶 0）：scale 取 ln、opacity 取 logit、f_dc=(rgb−0.5)/SH_C0；
 * rot_0..3 写 w,x,y,z（与 SplatPlyLoader 的读序互逆）。
 * @param {import('../../../src/splats/SplatData').SplatRawInput | object} raw
 * @returns {Uint8Array}
 */
export function encodeSplatPly(raw) {
  const count = raw.positions.length / 3;
  if (!Number.isInteger(count) || raw.scales.length !== count * 3 || raw.rotations.length !== count * 4
    || raw.rgb.length !== count * 3 || raw.opacity.length !== count) {
    throw new Error('encodeSplatPly: raw 数组长度不自洽（positions/scales/rotations/rgb/opacity）');
  }
  const header = [
    'ply',
    'format binary_little_endian 1.0',
    `element vertex ${count}`,
    'property float x', 'property float y', 'property float z',
    'property float scale_0', 'property float scale_1', 'property float scale_2',
    'property float rot_0', 'property float rot_1', 'property float rot_2', 'property float rot_3',
    'property float opacity',
    'property float f_dc_0', 'property float f_dc_1', 'property float f_dc_2',
    'end_header',
    '',
  ].join('\n');
  const headerBytes = new TextEncoder().encode(header);
  const STRIDE = 14; // 14 个 float32 = 56 B / 高斯
  const data = new Float32Array(count * STRIDE);
  const LOGIT = (p) => {
    const c = clamp(p, 1e-6, 1 - 1e-6);
    return Math.log(c / (1 - c));
  };
  for (let i = 0; i < count; i++) {
    const o = i * STRIDE;
    const p3 = i * 3, p4 = i * 4;
    data[o] = raw.positions[p3];
    data[o + 1] = raw.positions[p3 + 1];
    data[o + 2] = raw.positions[p3 + 2];
    data[o + 3] = Math.log(Math.max(raw.scales[p3], 1e-6));
    data[o + 4] = Math.log(Math.max(raw.scales[p3 + 1], 1e-6));
    data[o + 5] = Math.log(Math.max(raw.scales[p3 + 2], 1e-6));
    data[o + 6] = raw.rotations[p4 + 3]; // rot_0 = w
    data[o + 7] = raw.rotations[p4];     // rot_1 = x
    data[o + 8] = raw.rotations[p4 + 1]; // rot_2 = y
    data[o + 9] = raw.rotations[p4 + 2]; // rot_3 = z
    data[o + 10] = LOGIT(raw.opacity[i]);
    data[o + 11] = (raw.rgb[p3] - 0.5) / SH_C0;
    data[o + 12] = (raw.rgb[p3 + 1] - 0.5) / SH_C0;
    data[o + 13] = (raw.rgb[p3 + 2] - 0.5) / SH_C0;
  }
  const out = new Uint8Array(headerBytes.length + data.byteLength);
  out.set(headerBytes, 0);
  out.set(new Uint8Array(data.buffer), headerBytes.length);
  return out;
}

/** 统计摘要（单测与 fixture manifest 用；全部有限值、范围自洽）。 */
export function summarizeSplatRaw(raw) {
  const count = raw.positions.length / 3;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let scaleMin = Infinity, scaleMax = -Infinity, scaleSum = 0;
  let opacityMin = Infinity, opacityMax = -Infinity, opacitySum = 0;
  let rgbMin = Infinity, rgbMax = -Infinity;
  let finite = true;
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) {
      const p = raw.positions[i * 3 + k];
      if (!Number.isFinite(p)) finite = false;
      if (p < min[k]) min[k] = p;
      if (p > max[k]) max[k] = p;
      const s = raw.scales[i * 3 + k];
      if (!Number.isFinite(s)) finite = false;
      if (s < scaleMin) scaleMin = s;
      if (s > scaleMax) scaleMax = s;
      scaleSum += s;
      const c = raw.rgb[i * 3 + k];
      if (!Number.isFinite(c)) finite = false;
      if (c < rgbMin) rgbMin = c;
      if (c > rgbMax) rgbMax = c;
    }
    const op = raw.opacity[i];
    if (!Number.isFinite(op)) finite = false;
    if (op < opacityMin) opacityMin = op;
    if (op > opacityMax) opacityMax = op;
    opacitySum += op;
    for (let k = 0; k < 4; k++) {
      if (!Number.isFinite(raw.rotations[i * 4 + k])) finite = false;
    }
  }
  return {
    count,
    finite,
    bounds: { min, max },
    scale: { min: scaleMin, max: scaleMax, mean: count > 0 ? scaleSum / (count * 3) : 0 },
    opacity: { min: opacityMin, max: opacityMax, mean: count > 0 ? opacitySum / count : 0 },
    rgb: { min: rgbMin, max: rgbMax },
  };
}
