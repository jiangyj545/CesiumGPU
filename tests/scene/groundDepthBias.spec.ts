/**
 * groundDepthBias.spec.ts – 引擎契约：地表图元的顶点着色器深度偏置
 * （事实来源 src/scene/groundDepthBias.ts）。四件事：
 *   ① CPU 参考实现 groundDepthBiasStd：远距离恰为 K 个深度刻度、近距离在世界里
 *      ≈ δ_min、对视空间深度单调不增、非法入参返回 0；并拿引擎自己的
 *      Matrix4.perspective 把推导依赖的深度约定钉住（near → 0、far → 1、
 *      depth = clip.z / clip.w、clip.w = 视空间深度）；
 *   ② 「贴着地表」判定 isNearGround / geodeticHeightMetres 的大地高口径；
 *   ③ WGSL 与 TS 常量同步；三个着色器各 import 一份、无手写副本、调用点实参一致；
 *      通扫器（含跨文件插值的静态求值）能解析，ModelUniforms 192 B、两种对齐规则下
 *      逐成员同偏移；
 *   ④ Primitive：开关落在模型 UBO 的闲置槽 data[39]，其余 47 个数逐位不变；访问器
 *      值没变不写 UBO。
 *
 * 着色器本身无法在 node 里执行（桩 device 不编译 WGSL）——③ 用源码文本 +
 * tests/shaders/wgslUniformLayout.ts 的解析器做静态守卫；真机编译由主会话回归。
 */
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  GROUND_DEPTH_BIAS_MIN_METRES,
  GROUND_DEPTH_BIAS_QUANTA,
  GROUND_DEPTH_BIAS_WGSL,
  GROUND_HEIGHT_LIMIT_METRES,
  STD_DEPTH_ULP,
  geodeticHeightMetres,
  groundDepthBiasStd,
  isNearGround,
} from '../../src/scene/groundDepthBias';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import { SHADOW_GROUND_BIAS_WGSL, gbufGroundBiasW } from '../../src/shadow/shadowGroundBias';
import { PICK_ID_TEST_SHADER, PICK_SHADER } from '../../src/shaders/PickShader';
import {
  TRANSPARENT_ACCUMULATION_SHADER,
  TRANSPARENT_COMPOSITE_SHADER,
} from '../../src/shaders/TransparentShader';
import { Measure } from '../../src/analysis/Measure';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';
import { Matrix4 } from '../../src/math/Matrix4';
import { Transforms } from '../../src/math/Transforms';
import { Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import {
  LAYOUT_RULES,
  blankWgslComments,
  collectWgslDefs,
  isRuleSensitive,
  layoutStruct,
  ruleSensitivity,
  scanUniformBindings,
  structDef,
} from '../shaders/wgslUniformLayout';

// node 环境无 WebGPU 全局枚举（Primitive 构造只读 usage 位标志；先例 modelRtcPrecision.spec）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUBufferUsage ??= { VERTEX: 1, INDEX: 2, UNIFORM: 4, COPY_DST: 8, COPY_SRC: 16 };
g.GPUTextureUsage ??= { TEXTURE_BINDING: 1, COPY_DST: 2, RENDER_ATTACHMENT: 4 };

const EARTH = Measure.EARTH_SCALE;
/** 近地机位（归一化单位）：near = 1 m、far = 187 km；far ≫ near → |B| ≈ near。 */
const NEAR = 1 / EARTH;
const FAR = 187_000 / EARTH;
/** |B| = near·far / |far − near|。 */
const B = (NEAR * FAR) / (FAR - NEAR);
/** 米 → 归一化视空间深度。 */
const metres = (m: number): number => m / EARTH;

// ── ① CPU 参考实现 ────────────────────────────────────────────────────────────

describe('① groundDepthBiasStd：偏置量 = max(K·ULP, δ_min·|B|/z²)', () => {
  it('远距离：恰等于 K × 2⁻²⁴（δ 项远低于下限）', () => {
    for (const zMetres of [10_000, 100_000]) {
      const z = metres(zMetres);
      expect((GROUND_DEPTH_BIAS_MIN_METRES / EARTH) * B / (z * z)).toBeLessThan(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP);
      expect(groundDepthBiasStd(NEAR, FAR, z)).toBe(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP);
    }
    expect(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP).toBe(2 ** -22);
  });

  it('近距离：换算回世界距离 ≈ δ_min（δ 项主导；容差 1e-3 相对）', () => {
    for (const zMetres of [2, 50, 300, 1000]) {
      const z = metres(zMetres);
      const bias = groundDepthBiasStd(NEAR, FAR, z);
      // δ 项是较大者——否则本用例对 δ 项没有判别力
      expect(bias).toBeGreaterThan(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP);
      // 世界偏移 = 深度偏移 · z² / |B|
      const worldMetres = ((bias * z * z) / B) * EARTH;
      expect(Math.abs(worldMetres / GROUND_DEPTH_BIAS_MIN_METRES - 1), `z = ${zMetres} m`).toBeLessThan(1e-3);
    }
  });

  it('两项交接：δ 项在近处主导，越过交叉点后落到 K·ULP 下限', () => {
    // 交叉点：(δ_min/R)·|B|/z² = K·ULP ⇔ z² = δ_min·|B| / (R·K·ULP)
    const crossMetres = Math.sqrt((GROUND_DEPTH_BIAS_MIN_METRES * B) / (EARTH * GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP)) * EARTH;
    // 手算：near = 1 m 时 |B| = 1.0000053 m，z = √(δ_min·|B| / (K·ULP)) =
    // √(1.5 × 1.0000053 / (4 × 2⁻²⁴)) m = √1.5 × 2¹¹ m ≈ 2508 m（δ_min = 1.0 时 ≈ 2048 m，
    // 0.6 时 ≈ 1587 m）
    expect(crossMetres).toBeGreaterThan(2500);
    expect(crossMetres).toBeLessThan(2600);
    expect(groundDepthBiasStd(NEAR, FAR, metres(crossMetres * 0.99))).toBeGreaterThan(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP);
    expect(groundDepthBiasStd(NEAR, FAR, metres(crossMetres * 1.01))).toBe(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP);
  });

  it('对视空间深度 z 单调不增（near → far 对数采样 400 段），且不低于 K·ULP', () => {
    const steps = 400;
    let previous = Infinity;
    for (let i = 0; i <= steps; i++) {
      const bias = groundDepthBiasStd(NEAR, FAR, NEAR * (FAR / NEAR) ** (i / steps));
      expect(bias).toBeLessThanOrEqual(previous);
      expect(bias).toBeGreaterThanOrEqual(GROUND_DEPTH_BIAS_QUANTA * STD_DEPTH_ULP);
      previous = bias;
    }
  });

  it('非法入参返回 0：非有限、z ≤ 0、near ≤ 0、near ≥ far、|B| 或结果溢出', () => {
    expect(groundDepthBiasStd(NaN, FAR, metres(300))).toBe(0);
    expect(groundDepthBiasStd(NEAR, NaN, metres(300))).toBe(0);
    expect(groundDepthBiasStd(NEAR, FAR, NaN)).toBe(0);
    expect(groundDepthBiasStd(Infinity, FAR, metres(300))).toBe(0);
    expect(groundDepthBiasStd(NEAR, Infinity, metres(300))).toBe(0);
    expect(groundDepthBiasStd(NEAR, FAR, Infinity)).toBe(0);
    expect(groundDepthBiasStd(NEAR, FAR, 0)).toBe(0);
    expect(groundDepthBiasStd(NEAR, FAR, -metres(300))).toBe(0);
    expect(groundDepthBiasStd(1, 1, 0.5)).toBe(0); // near = far
    expect(groundDepthBiasStd(2, 1, 0.5)).toBe(0); // near > far
    expect(groundDepthBiasStd(0, FAR, metres(300))).toBe(0);
    expect(groundDepthBiasStd(-1, FAR, metres(300))).toBe(0);
    expect(groundDepthBiasStd(1e200, 2e200, 1)).toBe(0); // near·far 溢出 → |B| 非有限
    expect(groundDepthBiasStd(1, 100, 1e-200)).toBe(0); // z² 下溢成 0 → 结果溢出
  });
});

describe('① 投影事实（Matrix4.perspective）：推导依赖的深度约定', () => {
  // 列主序：clip.z = values[10]·z_view + values[14]、clip.w = values[11]·z_view；
  // 右手视空间里相机前方 z_view < 0，所以视空间深度 z 对应 z_view = −z。
  const m = Matrix4.perspective(Math.PI / 3, 16 / 9, NEAR, FAR).values;
  const depthAt = (z: number): number => (-m[10] * z + m[14]) / z;

  it('系数：values[10] = far/(near−far)、values[11] = −1、values[14] = far·near/(near−far)、values[15] = 0', () => {
    expect(m[10]).toBe(Math.fround(FAR / (NEAR - FAR)));
    expect(m[11]).toBe(-1);
    expect(m[14]).toBe(Math.fround((FAR * NEAR) / (NEAR - FAR)));
    expect(m[15]).toBe(0);
  });

  it('near → 深度 0、far → 深度 1（clip.w = 视空间深度）；z 越小深度越小 = 越近', () => {
    expect(depthAt(NEAR)).toBeCloseTo(0, 6);
    expect(depthAt(FAR)).toBeCloseTo(1, 6);
    let previous = -Infinity;
    for (let i = 0; i <= 200; i++) {
      const depth = depthAt(NEAR * (FAR / NEAR) ** (i / 200));
      expect(depth).toBeGreaterThan(previous);
      previous = depth;
    }
  });

  it('一个深度刻度（2⁻²⁴）⇔ 世界里 z²·ULP/|B|；世界偏移 δ ⇔ 深度偏移 δ·|B|/z²', () => {
    const z = metres(1000);
    const oneQuantumMetres = (((z * z) * STD_DEPTH_ULP) / B) * EARTH;
    expect(oneQuantumMetres).toBeCloseTo(0.0596, 3); // 手算：1000² × 2⁻²⁴ / 1.0000053 m
    // 往远处挪一个刻度的世界距离，深度恰好深一个刻度（相对误差 ≈ 刻度/z ≈ 6e-5）
    expect(-((depthAt(z) - depthAt(z + oneQuantumMetres / EARTH)) / STD_DEPTH_ULP)).toBeCloseTo(1, 3);
    // 往近处挪 δ_min，深度浅 δ·|B|/z²（微分近似，相对误差 ≈ δ/z = 1.5/600 ≈ 2.5e-3，
    // 在 toBeCloseTo(…, 2) 的 5e-3 容差内；δ_min 改成 1.5 m 后若仍取 300 m 视距，误差
    // 5.03e-3 会压过容差，所以视距挪到 600 m）。标准 Z 里越近深度值越小，所以差值取负号再比。
    const d = metres(GROUND_DEPTH_BIAS_MIN_METRES);
    const z600 = metres(600);
    expect(-(depthAt(z600 - d) - depthAt(z600)) / ((d * B) / (z600 * z600))).toBeCloseTo(1, 2);
  });
});

// ── ② 「贴着地表」判定 ────────────────────────────────────────────────────────

describe('② isNearGround / geodeticHeightMetres：大地高口径（米，WGS84 椭球）', () => {
  const onSphere = (lonDeg: number, latDeg: number): Cartesian3 => {
    const lon = (lonDeg * Math.PI) / 180;
    const lat = (latDeg * Math.PI) / 180;
    return new Cartesian3(Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat));
  };

  it('真椭球面上的点：大地高 = 输入高度；|h| ≤ 100 m 判地表，101 m 不判', () => {
    for (const lat of [0, 2, 30, 60]) {
      const p = Cartesian3.fromDegreesNormalized(110, lat, 0);
      expect(Math.abs(geodeticHeightMetres(p.x, p.y, p.z)), `lat ${lat}`).toBeLessThan(1e-6);
      expect(isNearGround(p), `lat ${lat}`).toBe(true);
    }
    // 地心：极半径以下
    expect(geodeticHeightMetres(0, 0, 0)).toBeCloseTo(-6356752.3142, 4);
    expect(isNearGround(new Cartesian3(0, 0, 0))).toBe(false);
    // 临界点本身受数值噪声影响（算出来可能是 100.0000x m），边界用「上限 − 1 mm」与「上限 + 1 m」两侧各留余量。
    const atLimit = Cartesian3.fromDegreesNormalized(110, 30, GROUND_HEIGHT_LIMIT_METRES - 1e-3);
    expect(Math.abs(geodeticHeightMetres(atLimit.x, atLimit.y, atLimit.z) - (GROUND_HEIGHT_LIMIT_METRES - 1e-3))).toBeLessThan(1e-6);
    expect(isNearGround(atLimit)).toBe(true);
    const above = Cartesian3.fromDegreesNormalized(110, 30, GROUND_HEIGHT_LIMIT_METRES + 1);
    expect(isNearGround(above)).toBe(false);
    const air = Cartesian3.fromDegreesNormalized(110, 30, 10_000);
    expect(Math.abs(geodeticHeightMetres(air.x, air.y, air.z) - 10_000)).toBeLessThan(1e-6);
    expect(isNearGround(air)).toBe(false);
  });

  it('单位球面上的点：中纬度大地高约 +5.4 km（不判），2° 处约 +26 m（判）', () => {
    // 手算（复刻 Cartographic.fromCartesian 的算法）：单位球比椭球面高出
    // (e²/2)·sin²φ·R 量级——地心纬度 30° → 5366 m，2° → 26 m。
    const mid = onSphere(110, 30);
    expect(geodeticHeightMetres(mid.x, mid.y, mid.z)).toBeCloseTo(5366, 0);
    expect(isNearGround(mid)).toBe(false);
    const low = onSphere(110, 2);
    expect(geodeticHeightMetres(low.x, low.y, low.z)).toBeCloseTo(26, 0);
    expect(isNearGround(low)).toBe(true);
  });

  it('非有限坐标一律判「不是」；result 可复用（原地更新）', () => {
    expect(isNearGround(new Cartesian3(NaN, 0, 0))).toBe(false);
    expect(isNearGround(new Cartesian3(Infinity, 0, 0))).toBe(false);
    const result = new Cartographic(-1, -1, 123);
    const p = Cartesian3.fromDegreesNormalized(110, 30, 5000);
    const height = geodeticHeightMetres(p.x, p.y, p.z, result);
    expect(Math.abs(height - 5000)).toBeLessThan(1e-6);
    expect(Math.abs(result.height * EARTH - height)).toBeLessThan(1e-6);
  });
});

// ── ③ WGSL / 着色器源码 ───────────────────────────────────────────────────────

/** 三个拼入了偏置函数的着色器（源文件名 / 期望的调用处数 / 相机 UBO 大小）。 */
const SHADERS = [
  { label: 'GBUFFER_SHADER', file: 'GBufferShader.ts', wgsl: GBUFFER_SHADER, calls: 1, cameraSize: 336 },
  {
    label: 'TRANSPARENT_ACCUMULATION_SHADER',
    file: 'TransparentShader.ts',
    wgsl: TRANSPARENT_ACCUMULATION_SHADER,
    calls: 1,
    // 2026-11-27 起声明全部 9 个成员（240 → 336）：世界坐标图元的相机相对精度
    // 裁剪路径读 RTC 尾段，与 GBufferShader / PickShader 同款。
    cameraSize: 336,
  },
  // TAA 第 ② 波（PickShader 的 S3 MRT 变体）：新增 vs_main_pos / vs_instanced_pos
  // 两个顶点入口，裁剪坐标同样经 groundDepthBiasClip（bias 覆盖度不能因入口增加而漏），
  // 调用点 2 → 4。
  { label: 'PICK_SHADER', file: 'PickShader.ts', wgsl: PICK_SHADER, calls: 4, cameraSize: 336 },
] as const;
const SHADER_SRC = join(__dirname, '../../src/shaders');
/** 调用点实参：最终裁剪坐标 + camera.nearFar.x / .y + model.originLo.w > 0.5。 */
const CALL = /groundDepthBiasClip\([^;\n]*camera\.nearFar\.x, camera\.nearFar\.y, model\.originLo\.w > 0\.5\)/g;
const WGSL_CONSTS = [
  ['GROUND_DEPTH_BIAS_QUANTA', GROUND_DEPTH_BIAS_QUANTA],
  ['GROUND_DEPTH_BIAS_MIN_METRES', GROUND_DEPTH_BIAS_MIN_METRES],
  ['GROUND_DEPTH_BIAS_EARTH_SCALE', Measure.EARTH_SCALE],
  ['GROUND_DEPTH_BIAS_STD_DEPTH_ULP', STD_DEPTH_ULP],
] as const;

describe('③ WGSL 与 TS 常量同步；三个着色器各一份、无手写副本', () => {
  it('GROUND_DEPTH_BIAS_WGSL 的字面量与 TS 常量数值相等，算式结构 = max(K·ULP, (δ_min/R)·|B|/z²)', () => {
    for (const [name, expected] of WGSL_CONSTS) {
      const m = new RegExp(`const ${name}:\\s*f32\\s*=\\s*([^;]+);`).exec(GROUND_DEPTH_BIAS_WGSL);
      if (!m) throw new Error(`GROUND_DEPTH_BIAS_WGSL 里没有 const ${name}`);
      expect(Number(m[1]), name).toBe(expected);
    }
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('GROUND_DEPTH_BIAS_QUANTA * GROUND_DEPTH_BIAS_STD_DEPTH_ULP');
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('(GROUND_DEPTH_BIAS_MIN_METRES / GROUND_DEPTH_BIAS_EARTH_SCALE) * b / (viewZ * viewZ)');
    // 裁剪 z 减 bias·clip.w（因子 1：depth = clip.z / clip.w），z 变小 = 更近
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('c.z = c.z - bias * clip.w;');
  });

  it.each(SHADERS)(
    '$label：恰一处 fn groundDepthBiasClip、$calls 处调用、常量无重复定义；源文件 import 共享字符串',
    ({ label, file, wgsl, calls }) => {
      expect(wgsl.match(/fn groundDepthBiasClip\(/g), label).toHaveLength(1);
      expect(wgsl.match(CALL), label).toHaveLength(calls);
      for (const [name] of WGSL_CONSTS) {
        expect(wgsl.match(new RegExp(`const ${name}:`, 'g')), `${label} 的 ${name}`).toHaveLength(1);
      }
      const source = readFileSync(join(SHADER_SRC, file), 'utf8');
      expect(source, `${file} 须 import 共享的 WGSL`).toContain(
        `import { GROUND_DEPTH_BIAS_WGSL } from '../scene/groundDepthBias';`
      );
      expect(source, `${file} 不允许手写副本`).not.toContain('fn groundDepthBiasClip(');
    }
  );

  it('全屏 pass 不得偏置：合成 / 拾取 id 自测的着色器里没有拼入', () => {
    expect(TRANSPARENT_COMPOSITE_SHADER).not.toContain('groundDepthBiasClip');
    expect(PICK_ID_TEST_SHADER).not.toContain('groundDepthBiasClip');
  });

  it('WGSL 静态自检：不声明保留字 std、let 不被重赋值、三种原样返回的守卫在', () => {
    // `std` 是 WGSL 保留字（任务书示例里的变量名会解析失败；仓库
    // tests/shaders/wgslLetReassign.spec.ts 的保留字守卫同款规则）。
    expect(GROUND_DEPTH_BIAS_WGSL).not.toMatch(/\b(?:let|var|const|fn|struct)\s+std\b/);
    const code = GROUND_DEPTH_BIAS_WGSL.split('\n')
      .map((line) => line.replace(/\/\/.*$/, ''))
      .join('\n');
    for (const m of code.matchAll(/^\s*let\s+(\w+)\s*(?::[^=]+)?=/gm)) {
      expect(code, `let ${m[1]} 被重赋值`).not.toMatch(new RegExp(`^\\s*${m[1]}\\s*(?:[-+*/%]?=)(?!=)`, 'm'));
    }
    // 相机背后 / 退化相机 / 结果溢出：偏置量为 0 ⇒ groundDepthBiasClip 原样返回（与 CPU 侧「返回 0」同义）。
    // 第③波第 3 轮末版把偏置量拆成按顶点求值的 groundDepthBiasStdWgsl（G-Buffer 另外把它原样带出去）。
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('if (!(viewZ > 0.0) || !(near > 0.0) || !(far > near)) { return 0.0; }');
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('if (!(bias < 3.40282346638528859e38)) { return 0.0; }');
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('let bias = groundDepthBiasStdWgsl(clip.w, near, far);');
    expect(GROUND_DEPTH_BIAS_WGSL).toContain('if (bias == 0.0) { return clip; }');
    expect(GROUND_DEPTH_BIAS_WGSL.match(/fn groundDepthBiasStdWgsl\(/g), 'stdWgsl 恰一处').toHaveLength(1);
  });

  it('拆分逐分支等价：拆分前的内联实现 与「groundDepthBiasStdWgsl + groundDepthBiasClip」的 f32 逐步转写，在含退化入参的网格上逐位相同', () => {
    const F32_MAX = 3.4028234663852886e38;
    const fr = Math.fround;
    // WGSL 的 max：e1 < e2 取 e2，否则取 e1（NaN 不参与比较）
    const wgslMax = (e1: number, e2: number): number => (e1 < e2 ? e2 : e1);
    const kUlp = (): number => fr(fr(GROUND_DEPTH_BIAS_QUANTA) * fr(STD_DEPTH_ULP));
    const minOverR = (): number => fr(fr(GROUND_DEPTH_BIAS_MIN_METRES) / fr(Measure.EARTH_SCALE));
    interface Clip { z: number; w: number }
    /** 拆分前（第③波第 3 轮中间版）的 groundDepthBiasClip：三个早退 + 内联算式（原样返回同一个 clip）。 */
    function legacyClip(clip: Clip, near: number, far: number, enabled: boolean): Clip {
      if (!enabled) return clip;
      const n = fr(near);
      const f = fr(far);
      const z = fr(clip.w);
      const cz = fr(clip.z);
      if (!(z > 0)) return clip;
      if (!(n > 0) || !(f > n)) return clip;
      const b = fr(fr(n * f) / fr(f - n));
      const bias = fr(wgslMax(kUlp(), fr(fr(minOverR() * b) / fr(z * z))));
      if (!(bias < F32_MAX)) return clip;
      return { z: fr(cz - fr(bias * z)), w: z };
    }
    /** 拆分后的两个函数（与 GROUND_DEPTH_BIAS_WGSL 的文本逐式对应，上面的文本钉保证没有漂移）。 */
    function stdWgsl(viewZ: number, near: number, far: number): number {
      const n = fr(near);
      const f = fr(far);
      const z = fr(viewZ);
      if (!(z > 0) || !(n > 0) || !(f > n)) return 0;
      const b = fr(fr(n * f) / fr(f - n));
      const bias = fr(wgslMax(kUlp(), fr(fr(minOverR() * b) / fr(z * z))));
      if (!(bias < F32_MAX)) return 0;
      return bias;
    }
    function splitClip(clip: Clip, near: number, far: number, enabled: boolean): Clip {
      if (!enabled) return clip;
      const bias = stdWgsl(clip.w, near, far);
      if (bias === 0) return clip;
      return { z: fr(fr(clip.z) - fr(bias * fr(clip.w))), w: fr(clip.w) };
    }
    const clips: Clip[] = [
      { z: 0.5, w: 1e-3 }, { z: 0.999, w: 0.5 }, { z: 1, w: 1 }, { z: -1, w: 1 }, { z: 0, w: 0.25 },
      { z: NaN, w: 1e-3 }, { z: 0.9, w: 0 }, { z: 0.9, w: -1 }, { z: 0.9, w: NaN }, { z: 0.9, w: 1e-20 },
      { z: 0.9, w: 3.4e38 }, { z: 0.9, w: 1e30 },
    ];
    const planes: [number, number][] = [
      [3e-7, 0.0201], [1.57e-6, 0.0224], [0.15, 0.15 + 1], [0, 0.02], [-1, 0.02], [0.001, 0.001], [0.01, 0.005],
      [1e-6, Infinity], [NaN, 0.02], [1e-6, NaN],
    ];
    let cases = 0;
    let biased = 0;
    for (const clip of clips) {
      for (const [near, far] of planes) {
        for (const enabled of [true, false]) {
          // WGSL 里一切都是 f32：两份转写的输出都按 f32 比较
          const legacy = legacyClip(clip, near, far, enabled);
          const split = splitClip(clip, near, far, enabled);
          const label = `clip.z=${clip.z} clip.w=${clip.w} near=${near} far=${far} enabled=${enabled}`;
          expect(Object.is(fr(split.z), fr(legacy.z)), `${label}：z`).toBe(true);
          expect(Object.is(fr(split.w), fr(legacy.w)), `${label}：w`).toBe(true);
          // 开关关闭 / 退化入参 / 相机背后：原样返回；只有合法且打开的才动 z
          const untouched = !enabled || !(fr(clip.w) > 0) || Object.is(fr(split.z), fr(clip.z));
          if (untouched) expect(Object.is(fr(split.z), fr(clip.z)), `${label}：未偏置时 z 原样`).toBe(true);
          else {
            biased++;
            expect(split.z, `${label}：偏置后 z 朝相机变小`).toBeLessThan(fr(clip.z));
          }
          cases++;
        }
      }
    }
    expect(cases).toBe(12 * 10 * 2);
    expect(biased).toBeGreaterThan(20);     // 有效的相机平面 × 合法裁剪 w 都确实动了 z（不是空过）
  });
});

describe('③ uniform 布局：三个着色器的 ModelUniforms 同款（160 B 声明，落在 192 B 缓冲里），两种对齐规则下逐成员同偏移', () => {
  it.each(SHADERS)(
    '$label：ModelUniforms 0/64/128/144、声明 160 B（缓冲 192 B）；CameraUniforms.nearFar @224、大小 $cameraSize',
    ({ label, wgsl, cameraSize }) => {
      const defs = collectWgslDefs(blankWgslComments(wgsl));
      for (const rule of LAYOUT_RULES) {
        const model = layoutStruct(structDef(defs, 'ModelUniforms'), defs, rule);
        expect(model.offsets, `${label} ModelUniforms（${rule}）`)
          .toEqual({ modelMatrix: 0, normalMatrix: 64, originHi: 128, originLo: 144 });
        // 两个 mat4x4（128 B）+ 两个 vec4（32 B）= 160 B；CPU 侧缓冲是 192 B
        // （48 个 f32，尾部 data[40..47] 闲置），绑定大小 ≥ 结构大小即可。
        expect(model.size, `${label} ModelUniforms 大小（${rule}）`).toBe(160);
        const camera = layoutStruct(structDef(defs, 'CameraUniforms'), defs, rule);
        expect(camera.offsets.nearFar, `${label} nearFar（${rule}）`).toBe(224);
        expect(camera.size, `${label} CameraUniforms 大小（${rule}）`).toBe(cameraSize);
      }
      for (const name of ['ModelUniforms', 'CameraUniforms']) {
        expect(isRuleSensitive(ruleSensitivity(structDef(defs, name), defs)), `${label} ${name}`).toBe(false);
      }
    }
  );

  it('通扫器（含跨文件插值的静态求值）能解析改后的三个着色器：model 读到 originLo、camera 读到 nearFar', () => {
    const scan = scanUniformBindings(join(__dirname, '../../src'));
    for (const { file } of SHADERS) {
      const binding = (varName: string) => {
        const found = scan.bindings.find((b) => b.file === `shaders/${file}` && b.varName === varName);
        expect(found, `${file} 的 ${varName}`).toBeDefined();
        if (!found) throw new Error(`${file} 没有 ${varName} 绑定`);
        return found;
      };
      expect(binding('model').readMembers, `${file} model.originLo`).toContain('originLo');
      expect(binding('camera').readMembers, `${file} camera.nearFar`).toContain('nearFar');
    }
  });
});

// ── ④ Primitive：开关落到模型 UBO 槽 data[39] ─────────────────────────────────

/** buffer 对象 → writeBuffer 载荷快照 + 累计写入次数。 */
interface RecordedWrite {
  data: Float32Array | Uint32Array;
  count: number;
}
type Writes = Map<object, RecordedWrite>;

/** 记录型桩 Context：只含 Primitive 构造 / _updateModelUBO 需要的成员。 */
function recordingContext(): { context: Context; writes: Writes } {
  const writes: Writes = new Map();
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', destroy: () => undefined }),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    queue: { writeTexture: () => undefined },
  };
  const context = {
    device,
    writeBuffer: (buffer: object, _offset: number, data: Float32Array | Uint32Array) => {
      const previous = writes.get(buffer);
      writes.set(buffer, { data: data.slice(), count: (previous?.count ?? 0) + 1 });
    },
    createSampler: () => ({}),
  } as unknown as Context;
  return { context, writes };
}

interface PrimitiveInternals {
  _modelUniformBuffer: object;
  _updateModelUBO(): void;
}

/** 图元模型 UBO 的写入记录（没有就抛：桩没记到 = 测试写错）。 */
function modelUboWrite(primitive: Primitive, writes: Writes): RecordedWrite {
  const buffer = (primitive as unknown as PrimitiveInternals)._modelUniformBuffer;
  const write = writes.get(buffer);
  if (!write) throw new Error('Primitive 没有写模型 UBO（桩 Context 没记到 writeBuffer）');
  return write;
}

/** 让图元重传模型 UBO，取回 48 × f32 载荷。 */
function modelUbo(primitive: Primitive, writes: Writes): Float32Array {
  (primitive as unknown as PrimitiveInternals)._updateModelUBO();
  return modelUboWrite(primitive, writes).data as Float32Array;
}

describe('④ Primitive：开关经模型 UBO 闲置槽 data[39] 下发，其余 47 个数逐位不变', () => {
  const TRIANGLE = {
    // 交错 [position(3), normal(3), uv(2)]：一个直角三角形
    vertices: new Float32Array([
      0, 0, 0, 0, 0, 1, 0, 0,
      2, 0, 0, 0, 0, 1, 1, 0,
      0, 1, 0, 0, 0, 1, 0, 1,
    ]),
    indices: new Uint32Array([0, 1, 2]),
  };
  const GROUND = Cartesian3.fromDegrees(116.4, 39.9, 0);

  /** 模型 UBO 的三个分支（无 RTC / origin RTC / 矩阵 RTC）：构造选项与 flag 槽值。 */
  interface Mode {
    name: string;
    options: { origin?: [number, number, number]; transSplit?: boolean };
    flag: number;
    /** 矩阵 RTC 需要一份带位置的模型矩阵（f64 精确平移旁车）。 */
    place?: () => Matrix4;
  }
  const MODES: Mode[] = [
    { name: '无 RTC（flag=0）', options: {}, flag: 0 },
    {
      name: 'origin RTC（flag=1）',
      options: { origin: [GROUND.x / EARTH, GROUND.y / EARTH, GROUND.z / EARTH] },
      flag: 1,
    },
    { name: '矩阵 RTC（flag=2）', options: { transSplit: true }, flag: 2, place: () => Transforms.eastNorthUpToFixedFrame(GROUND) },
  ];

  function build(groundDepthBias: boolean, mode: Mode): { prim: Primitive; writes: Writes } {
    const { context, writes } = recordingContext();
    const prim = new Primitive(context, { ...TRIANGLE, ...mode.options, groundDepthBias });
    if (mode.place) prim.modelMatrix = mode.place();
    return { prim, writes };
  }

  it.each(MODES)('$name：缺省 data[39] = 0、开偏置 = 1，flag 槽 data[35] 不受影响', (mode) => {
    const off = build(false, mode);
    const on = build(true, mode);
    expect(off.prim.groundDepthBias).toBe(false);
    expect(on.prim.groundDepthBias).toBe(true);
    expect(modelUbo(off.prim, off.writes)[35]).toBe(mode.flag);
    expect(modelUbo(on.prim, on.writes)[35]).toBe(mode.flag);
    expect(modelUbo(off.prim, off.writes)[39]).toBe(0);
    expect(modelUbo(on.prim, on.writes)[39]).toBe(1);
  });

  it.each(MODES)('$name：除 data[39] 外其余 47 个数与不开偏置逐位相同；载荷 48 × f32 = 192 B', (mode) => {
    const off = build(false, mode);
    const on = build(true, mode);
    const offData = modelUbo(off.prim, off.writes);
    const onData = modelUbo(on.prim, on.writes);
    expect(offData.length).toBe(48);
    expect(offData.byteLength).toBe(192);
    for (let i = 0; i < 48; i++) {
      if (i === 39) continue;
      expect(onData[i], `data[${i}]`).toBe(offData[i]);
    }
    expect([offData[39], onData[39]]).toEqual([0, 1]);
  });

  it('访问器：值没变不写 UBO，变了才重传', () => {
    const { context, writes } = recordingContext();
    const prim = new Primitive(context, { ...TRIANGLE });
    const initial = modelUboWrite(prim, writes).count;
    expect(modelUboWrite(prim, writes).data[39]).toBe(0); // 构造时那一次下发

    prim.groundDepthBias = false; // 没变 → 不写
    expect(modelUboWrite(prim, writes).count).toBe(initial);

    prim.groundDepthBias = true; // 变了 → 重传
    expect(modelUboWrite(prim, writes).count).toBe(initial + 1);
    expect(modelUboWrite(prim, writes).data[39]).toBe(1);

    prim.groundDepthBias = true; // 没变
    expect(modelUboWrite(prim, writes).count).toBe(initial + 1);

    prim.groundDepthBias = false;
    expect(modelUboWrite(prim, writes).count).toBe(initial + 2);
    expect(modelUboWrite(prim, writes).data[39]).toBe(0);
  });
});

// ── ⑤ G-Buffer 位置纹理 w：本片元实际施加的地表深度偏置量（第③波第 3 轮末版）──────────────
// 阴影接收端按它闭式精确反解（不再按名义偏置量反推，也不拿 worldPos 当真值）。w 此前恒为 1.0，
// 按 0.5 分「有几何 / 背景」的消费者不受影响（偏置像素 ≥ 0.5000019）。偏置量是逐顶点算的，片元深度 =
// 屏幕线性插值的 depth − 屏幕线性插值的 δ，所以带出偏置量的 varying 必须 @interpolate(linear)，
// 且**五个片元入口都要写**——漏一个，那种图元上的影子就整体错位。
describe('⑤ G-Buffer 位置纹理 w：本片元实际施加的地表深度偏置量', () => {
  it('五个片元入口都写 gbufGroundBiasW(in.groundBiasDelta)；varying @interpolate(linear)；vs_main 带出偏置量；旧的写死 1.0 / 0.75 一处不剩', () => {
    const line = 'out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));';
    // 去掉整行注释再数出现次数（注释里也按名提到 groundBiasDelta）
    const code = GBUFFER_SHADER.split('\n').filter((l) => !l.trimStart().startsWith('//')).join('\n');
    expect(code.split(line).length - 1).toBe(5);
    expect(code).not.toContain('vec4<f32>(in.worldPosition, 1.0)');
    expect(code).not.toContain('select(1.0, 0.75');
    for (const entry of ['fs_main', 'fs_globe', 'fs_terrain', 'fs_terrain_unlit', 'fs_unlit']) {
      const at = code.indexOf(`fn ${entry}(`);
      expect(at, `${entry} 存在`).toBeGreaterThan(0);
      expect(code.slice(at, at + 1400), `${entry} 写偏置量编码`).toContain(line);
    }
    expect(code).toContain('@location(3) @interpolate(linear) groundBiasDelta : f32,');
    expect(code).toContain(
      'out.groundBiasDelta = select(0.0, groundDepthBiasStdWgsl(out.clipPosition.w, camera.nearFar.x, camera.nearFar.y), model.originLo.w > 0.5);');
    expect(GBUFFER_SHADER).toContain(SHADOW_GROUND_BIAS_WGSL);
    // 着色器里不许出现「w 等于 1.0」式的判定；拾取 / 透明着色器不写位置纹理
    expect(code).not.toMatch(/worldPos\s*\.w\s*[=!]=/);
    expect(PICK_SHADER).not.toContain('gbufGroundBiasW');
    expect(TRANSPARENT_ACCUMULATION_SHADER).not.toContain('gbufGroundBiasW');
    expect(TRANSPARENT_COMPOSITE_SHADER).not.toContain('gbufGroundBiasW');
    // 开关关闭 → varying 恒 0 → 写 1.0（与普通图元同）
    expect(gbufGroundBiasW(0)).toBe(1);
  });
});
