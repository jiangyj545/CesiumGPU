import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Matrix4 } from '../../src/math/Matrix4';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Camera } from '../../src/scene/Camera';
import { Measure } from '../../src/analysis/Measure';
import {
  GROUND_DEPTH_BIAS_MIN_METRES,
  GROUND_DEPTH_BIAS_QUANTA,
  GROUND_DEPTH_BIAS_WGSL,
  STD_DEPTH_ULP,
  groundDepthBiasStd,
} from '../../src/scene/groundDepthBias';
import {
  SHADOW_GROUND_BIAS_FLAG_THRESHOLD,
  SHADOW_GROUND_BIAS_FLAG_WRITTEN,
  SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES,
  SHADOW_GROUND_BIAS_WGSL,
  groundBiasResidualFallback,
  isGroundBiasFlagged,
  shadowGroundBiasStd,
  shadowUndoGroundBias,
} from '../../src/shadow/shadowGroundBias';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import { SHADOW_RECEIVER_MODULE } from '../../src/shaders/ShadowShader';
import { LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_CLOUD_HDR } from '../../src/shaders/LightingShader';

/**
 * shadowGroundBias.spec — 阴影接收端对「地表深度偏置」图元的识别 + 解析补偿（第③波第 3 轮，末版）。
 *
 * 大白话：贴着地面画的线 / 面、放在地面上的模型，画的时候深度被往相机方向挪了约 1.5 米（为了
 * 深度测试赢得过影像 / 地形）。阴影接收点是由深度重建的，于是这些图元上的影子错位约 1.5 米。
 * 「哪些像素被挪过」现在由 G-Buffer 直接写进位置纹理的 w 通道（0.75 = 偏置 / 1.0 = 普通）——
 * 首版靠「距离差 > 0.75 m」推断，真机上正常像素 2–7% 被误判（相机 f32 与 double-single 相机差
 * 0.1–0.34 m + 位置纹理量化把阈值打穿，证据在 `.omc/tmp/tier3/w3-check-final/`），所以改成精确标志位。
 *
 * 这里在 CPU 上钉住：偏置量算式（与引擎 groundDepthBiasStd 同式）、把它加回视深的两步迭代、
 * 标志位判定（写 0.75 / 读 0.875）、大深度跨比三角形的残余兜底阈值，以及 G-Buffer 五个片元入口
 * 与光照循环的文本（node 里编译不了 WGSL，改了 GPU 一侧而 CPU 镜像没跟，下面就会对不上）。
 *
 * 偏置位移（f32 逐步仿真，相机按引擎近平面规则取 5 / 20 / 50 / 100 / 300 / 1000 m 高）：
 * 60 m 处 1.463 m、1.5 km 处 1.499 m；4·ULP 项接管后只增不减（近地相机 4 km 约 2.0 m、10 km 约
 * 12.5 m）；更近按 δ/(1+δ/z) 递减（30 m 1.43、10 m 1.30、5 m 1.15、2.4 m 降到 0.9 以下）。
 * 叠加位置纹理量化 / 深度重建噪声后整体约 2–2.5 m。标志位本身零噪声——识别不再依赖任何距离比较。
 */

const ES = Camera.EARTH_SCALE;
const fr = Math.fround;
const count = (text: string, needle: string): number => text.split(needle).length - 1;
const sub = (a: readonly number[], b: readonly number[]): number[] => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len3 = (a: readonly number[]): number => Math.hypot(a[0], a[1], a[2]);

/** 引擎的近 / 远平面规则（src/scene/Camera.ts 的 _updateProjMatrix：near = min(0.15, max(0.1·海拔, 1.9 m))）。 */
function engineNearFar(altM: number): { near: number; far: number } {
  const alt = altM / ES;
  const near = Math.min(0.15, Math.max(alt * 0.1, 3e-7));
  const horizon = Math.sqrt((1 + alt) * (1 + alt) - 1);
  const far = Math.max(0.002, horizon * 1.4, Math.min(alt * 150 + 0.02, 0.05));
  return { near, far };
}

/**
 * 相机投影里 depth = A + B / z 的两个 f32 常数（Matrix4.perspective 的 values[10] / values[14]，
 * 即上传进相机 UBO 的 projMatrix[2][2] / projMatrix[3][2]）：G-Buffer 与接收端读的是同一份，
 * 这里生成深度与线性化也都用它们。
 */
function depthConstants(near: number, far: number): { a: number; b: number } {
  const proj = Matrix4.perspective(Math.PI / 3, 16 / 9, near, far);
  return { a: -proj.values[10], b: proj.values[14] };
}

/**
 * 真视深 z →（按引擎正向公式）被偏置的深度 depth − bias(z) →（可选 depth32float 量化）→
 * 接收端线性化 z' = proj[14] / (depth + proj[10])，取 f32。返回被偏置的视深（米）。
 */
function biasedViewDepthM(altM: number, zM: number, quantize: boolean): number {
  const { near, far } = engineNearFar(altM);
  const { a, b } = depthConstants(near, far);
  const z = zM / ES;
  const depth = a + b / z - groundDepthBiasStd(near, far, z);
  const stored = quantize ? fr(depth) : depth;
  return fr(b / (stored - a)) * ES;
}

describe('标志位：G-Buffer 写 0.75 / 光照 pass 读 0.875（背景 0 已在更早处剔除）', () => {
  it('常量：写 0.75、读 0.875、残余兜底 0.5 m；0.75 与 1.0 在 f32 里精确，且 0.75 ≥ 0.5（背景判定不变）', () => {
    expect(SHADOW_GROUND_BIAS_FLAG_WRITTEN).toBe(0.75);
    expect(SHADOW_GROUND_BIAS_FLAG_THRESHOLD).toBe(0.875);
    expect(SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES).toBe(0.5);
    expect(fr(SHADOW_GROUND_BIAS_FLAG_WRITTEN)).toBe(SHADOW_GROUND_BIAS_FLAG_WRITTEN);
    expect(fr(1)).toBe(1);
    // 背景像素（w = 0）与「y 轴另一侧」的值都不可混淆：阈值严格夹在两个标记值之间
    expect(SHADOW_GROUND_BIAS_FLAG_THRESHOLD).toBeGreaterThan(SHADOW_GROUND_BIAS_FLAG_WRITTEN);
    expect(SHADOW_GROUND_BIAS_FLAG_THRESHOLD).toBeLessThan(1);
    // 光照 pass 的背景判定是 worldPos4.w < 0.5：0.75 仍算「有几何」，语义不变
    expect(SHADOW_GROUND_BIAS_FLAG_WRITTEN).toBeGreaterThan(0.5);
  });

  it('isGroundBiasFlagged：0.75 判 true、1.0 判 false；严格小于阈值（0.875 本身不算）；NaN 不判；逐步 f32', () => {
    expect(isGroundBiasFlagged(SHADOW_GROUND_BIAS_FLAG_WRITTEN)).toBe(true);
    expect(isGroundBiasFlagged(1)).toBe(false);
    expect(isGroundBiasFlagged(SHADOW_GROUND_BIAS_FLAG_THRESHOLD)).toBe(false);
    expect(isGroundBiasFlagged(SHADOW_GROUND_BIAS_FLAG_THRESHOLD - 1e-4)).toBe(true);
    expect(isGroundBiasFlagged(0)).toBe(true);        // 背景：值上算「偏置」，但它在光照 pass 更早处已被丢弃
    expect(isGroundBiasFlagged(NaN)).toBe(false);
    expect(isGroundBiasFlagged(-1)).toBe(true);
  });

  it('G-Buffer 的 5 个片元入口都写同一个标志表达式（含顶点阶段之外的四个变体）；普通写出（w=1.0）一处不剩', () => {
    const want = 'out.worldPos = vec4<f32>(in.worldPosition, select(1.0, 0.75, model.originLo.w > 0.5));';
    expect(count(GBUFFER_SHADER, want)).toBe(5);
    expect(count(GBUFFER_SHADER, 'vec4<f32>(in.worldPosition, 1.0)')).toBe(0);
    for (const entry of ['fs_main', 'fs_globe', 'fs_terrain', 'fs_terrain_unlit', 'fs_unlit']) {
      const at = GBUFFER_SHADER.indexOf(`fn ${entry}(`);
      expect(at, `${entry} 存在`).toBeGreaterThan(0);
      const body = GBUFFER_SHADER.slice(at, at + 1400);
      expect(body, `${entry} 写标志位`).toContain(want);
    }
    expect(count(GBUFFER_SHADER, 'select(1.0, 0.75, model.originLo.w > 0.5)')).toBeGreaterThanOrEqual(5);
    // 源码不手抄数字：0.75 由 TS 常量插值
    const src = readFileSync(join(__dirname, '../../src/shaders/GBufferShader.ts'), 'utf8');
    expect(src).toContain('${SHADOW_GROUND_BIAS_FLAG_WRITTEN}, model.originLo.w > 0.5)');
    expect(src).toContain("from '../shadow/shadowGroundBias'");
  });

  it('两个光照循环（保持逐字相同）：读 w 判定 → 补偿 → 残余兜底；旧的「距离差阈值 / 采纳保险」不许回来', () => {
    const loopOf = (code: string): string => {
      const a = code.indexOf('  let worldS4    = textureLoad(gWorldPos');
      const end = code.indexOf('  let viewDist = length(relEye);', a);
      if (a < 0 || end < 0) throw new Error('光照循环里找不到标志位块');
      return code.slice(a, end);
    };
    const plain = loopOf(LIGHTING_SHADER_SHADOW);
    const cloud = loopOf(LIGHTING_SHADER_SHADOW_CLOUD_HDR);
    expect(plain).toBe(cloud);                       // 两段逐字相同
    expect(plain).toContain(
      'let worldS4    = textureLoad(gWorldPos, vec2<i32>(in.pos.xy), 0);\n'
      + '  var viewDepthS = distS;\n'
      + '  if (worldS4.w < ' + SHADOW_GROUND_BIAS_FLAG_THRESHOLD + ') {\n'
      + '    let fixed = cssmUndoGroundBias(camera.nearFar.x, camera.nearFar.y, distS);\n'
      + '    let viewDepthWp = -dot(rotCam[2], worldS4.xyz - camera.cameraPosition.xyz);\n'
      + '    viewDepthS = select(fixed, viewDepthWp, abs(fixed - viewDepthWp) > cssmGroundBiasResidualLimit);\n'
      + '  }');
    // 文本里的阈值字面量 = TS 常量（由 LightingShader 插值，不是手抄）
    const m = /worldS4\.w < ([\d.]+)\) \{/.exec(plain);
    expect(m).not.toBeNull();
    expect(Number((m as RegExpExecArray)[1])).toBe(SHADOW_GROUND_BIAS_FLAG_THRESHOLD);
    expect(plain).toContain('> cssmGroundBiasResidualLimit);');
    // 首版的距离统计量与采纳保险都不许回来
    for (const code of [LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_CLOUD_HDR]) {
      expect(code).not.toContain('viewDepthWp - distS');
      expect(code).not.toContain('cssmGroundBiasDetectDist');
      expect(code).not.toContain('acceptGroundBiasCorrection');
      expect(code).not.toContain('viewDistWp');
    }
  });

  it('接收模块：残余兜底阈值常量由 TS 常量插值；标志位阈值与残余阈值各只定义一次（残余在图元内）', () => {
    const literal = String(SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES / Measure.EARTH_SCALE);
    expect(SHADOW_GROUND_BIAS_WGSL).toContain(`const cssmGroundBiasResidualLimit: f32 = ${literal};`);
    expect(fr(Number(literal))).toBe(fr(SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES / Measure.EARTH_SCALE));
    expect(SHADOW_RECEIVER_MODULE).toContain(SHADOW_GROUND_BIAS_WGSL);
    expect(count(SHADOW_RECEIVER_MODULE, 'const cssmGroundBiasResidualLimit')).toBe(1);
    expect(SHADOW_RECEIVER_MODULE).not.toContain('cssmGroundBiasDetectDist');
    expect(SHADOW_RECEIVER_MODULE).not.toContain('cssmGroundBiasFlagThreshold');
  });
});

describe('groundBiasResidualFallback：残余兜底的边界（0.5 m，严格大于才退回 worldPos 视深）', () => {
  it('残差 0.4 m 采纳 fixed、0.6 m 退回 wp；恰好 0.5 m 仍采纳；反向残差同样按绝对值；NaN 不退回', () => {
    const z = 1500 / ES;
    expect(groundBiasResidualFallback((1500 + 0.4) / ES, z)).toBe(false);
    expect(groundBiasResidualFallback((1500 - 0.4) / ES, z)).toBe(false);
    expect(groundBiasResidualFallback((1500 + 0.6) / ES, z)).toBe(true);
    expect(groundBiasResidualFallback((1500 - 0.6) / ES, z)).toBe(true);
    // 恰好阈值：f32 下两边都折到同一个常量，严格大于不成立 → 采纳解析解
    expect(groundBiasResidualFallback((1500 + SHADOW_GROUND_BIAS_RESIDUAL_LIMIT_METRES) / ES, z)).toBe(false);
    expect(groundBiasResidualFallback(NaN, z)).toBe(false);
    expect(groundBiasResidualFallback(z, NaN)).toBe(false);
    // 0.4 m 残留 ≫ 正常补偿的毫米级残余，但远小于偏置量：正常情形永远走解析解
    expect(groundBiasResidualFallback(1500.001 / ES, z)).toBe(false);
  });
});

describe('shadowGroundBiasStd：与引擎 groundDepthBiasStd 逐点一致', () => {
  it('(near, far, z) 网格上逐点相对误差 ≤ 1e-6（本模块逐步 f32、引擎是 f64）', () => {
    let worst = 0;
    let points = 0;
    for (const altM of [5, 20, 50, 100, 300, 1000, 9600000]) {
      const { near, far } = engineNearFar(altM);
      for (const distM of [1, 2.4, 5, 10, 60, 250, 1500, 4000, 8000, 10000, 100000]) {
        for (const q of [1, 1.3, 1.7, 2.9]) {
          const z = q * distM / ES;
          const engine = groundDepthBiasStd(near, far, z);
          const mine = shadowGroundBiasStd(near, far, z);
          expect(engine, `alt ${altM} dist ${distM}`).toBeGreaterThan(0);
          worst = Math.max(worst, Math.abs(engine - mine) / engine);
          points++;
        }
      }
    }
    expect(points).toBeGreaterThan(300);
    expect(worst).toBeLessThanOrEqual(1e-6);
  });

  it('δ_min 项与 4·ULP 项的交接：近处偏置量 ∝ 1 / z²，远处落到 4 个深度刻度', () => {
    const { near, far } = engineNearFar(5);                    // near 1.9 m
    const nearBias = shadowGroundBiasStd(near, far, 60 / ES);
    expect(nearBias / shadowGroundBiasStd(near, far, 120 / ES)).toBeCloseTo(4, 4);  // 距离翻倍 → 1/4
    const floor = fr(fr(GROUND_DEPTH_BIAS_QUANTA) * fr(STD_DEPTH_ULP));
    expect(shadowGroundBiasStd(near, far, 8000 / ES)).toBe(floor);
    expect(shadowGroundBiasStd(near, far, 10000 / ES)).toBe(floor);
    expect(GROUND_DEPTH_BIAS_MIN_METRES).toBe(1.5);
  });

  it('退化入参返回 0（= 不偏置）：非有限、视深 ≤ 0、near ≤ 0、far ≤ near、b 或结果非有限', () => {
    const { near, far } = engineNearFar(5);
    const cases: [number, number, number][] = [
      [0, far, 60 / ES], [near, far, 0], [near, far, -1], [near, far, NaN],
      [NaN, far, 60 / ES], [near, NaN, 60 / ES], [-1, far, 60 / ES], [near, 0, 60 / ES],
      [near, near, 60 / ES], [near, near / 2, 60 / ES], [Infinity, far, 60 / ES],
      [near, Infinity, 60 / ES],                        // b = NaN：与引擎 CPU 版一致返回 0
      [near, far, 1e-23],                               // z·z 在 f32 下溢成 0 → 结果非有限 → 0（WGSL 同款守卫）
    ];
    for (const [n, f, z] of cases) {
      expect(shadowGroundBiasStd(n, f, z), `near=${n} far=${f} z=${z}`).toBe(0);
    }
    // 引擎 CPU 版（f64）在这些入参上同样返回 0（最后一项除外：f64 里 z² 不下溢，属 f32 / f64 口径差）
    expect(groundDepthBiasStd(near, Infinity, 60 / ES)).toBe(0);
    expect(groundDepthBiasStd(near, far, 0)).toBe(0);
    expect(groundDepthBiasStd(-1, far, 60 / ES)).toBe(0);
  });
});

describe('shadowUndoGroundBias：把偏置量加回视深的往返残差', () => {
  it.each([5, 20, 50, 100, 300, 1000])('相机 %s m 高：60 m–1.5 km ≤ 1 mm、4 km ≤ 1 cm、8–10 km ≤ 10 cm（只量算法：z\' 不带深度量化）', (altM) => {
    const { near, far } = engineNearFar(altM);
    const residual = (zM: number): number => Math.abs(shadowUndoGroundBias(near, far, biasedViewDepthM(altM, zM, false) / ES) * ES - zM);
    for (const zM of [60, 61.5, 100, 250, 500, 1000, 1500]) {
      expect(residual(zM), `${zM} m`).toBeLessThanOrEqual(1e-3);    // 60 m 处实测 0.9 mm（δ³ / z²）
    }
    for (const zM of [4000, 4500, 6000]) expect(residual(zM), `${zM} m`).toBeLessThanOrEqual(1e-2);
    for (const zM of [8000, 9000, 10000]) expect(residual(zM), `${zM} m`).toBeLessThanOrEqual(1e-1);
  });

  it('一步不够、两步才收敛：60 m 处只做第一步残差约 3.7 cm（δ² / z），两步约 0.9 mm（δ³ / z²）', () => {
    const { near, far } = engineNearFar(5);
    const zp = biasedViewDepthM(5, 60, false) / ES;
    const n = fr(near);
    const f = fr(far);
    const b = fr(fr(n * f) / fr(f - n));
    const z = fr(zp);
    const lift = (bias: number, x: number): number => fr(fr(fr(bias * x) * z) / b);
    const oneStep = fr(z + lift(shadowGroundBiasStd(n, f, z), z)) * ES;
    const twoStep = shadowUndoGroundBias(near, far, zp) * ES;
    expect(Math.abs(oneStep - 60)).toBeGreaterThan(0.03);
    expect(Math.abs(oneStep - 60)).toBeLessThan(0.045);
    expect(Math.abs(twoStep - 60)).toBeLessThan(1e-3);
    // 第一步高估（偏置量按偏短的 z' 代公式偏大），第二步落到真值的另一侧
    expect(oneStep).toBeGreaterThan(60);
    expect(twoStep).toBeLessThan(60);
  });

  it('深度纹素自己有量化时，残差就是那份量化（depth32float 半个刻度换算到视深，与正常像素同量级；补偿不放大它）', () => {
    for (const altM of [5, 20, 50, 100, 300, 1000]) {
      const { near, far } = engineNearFar(altM);
      for (const zM of [1500, 4000, 8000, 10000]) {
        // 半个刻度：Δdepth = 2⁻²⁵（深度落在 [0.5, 1)）→ Δz = z² · Δdepth / b，b ≈ near
        const halfStepM = zM * zM * 2 ** -25 / (near * ES);
        const got = shadowUndoGroundBias(near, far, biasedViewDepthM(altM, zM, true) / ES) * ES;
        expect(Math.abs(got - zM), `alt ${altM} @ ${zM} m`).toBeLessThanOrEqual(halfStepM * 1.25 + 1e-3);
      }
    }
  });

  it('退化入参原样返回', () => {
    const { near, far } = engineNearFar(5);
    const z = fr(60 / ES);                                  // 函数内先舍入到 f32，原样返回的就是这个值
    expect(shadowUndoGroundBias(near, far, 0)).toBe(0);
    expect(shadowUndoGroundBias(near, far, -1)).toBe(-1);
    expect(Number.isNaN(shadowUndoGroundBias(near, far, NaN))).toBe(true);
    expect(shadowUndoGroundBias(0, far, z)).toBe(z);
    expect(shadowUndoGroundBias(-1, far, z)).toBe(z);
    expect(shadowUndoGroundBias(near, near, z)).toBe(z);
    expect(shadowUndoGroundBias(near, Infinity, z)).toBe(z);
  });
});

describe('视深恒等（为残余兜底服务）：worldPos 一侧 = −dot(rotCam[2], worldPos − 相机位置)，rotCam[2] 是 back', () => {
  it('引擎视图矩阵按行是 right / up / back；对相机前方已知视深的点，−dot(back, 相机→点) = 视深（相对误差 ≤ 2e-6）', () => {
    // 引擎视图矩阵（Matrix4.lookAt，列主序存储）：行 0 / 1 / 2 的 xyz = 相机的 right / up / back
    //（行 r 的分量 = values[r] / values[4 + r] / values[8 + r]；lookAt 写的 v[2]/[6]/[10] = −fwd）
    const eye = [0.45, 0.62, 0.64];
    const view = Matrix4.lookAt(
      new Cartesian3(...eye),
      new Cartesian3(eye[0] + 0.3, eye[1] - 0.2, eye[2] - 0.4),
      new Cartesian3(...eye),
    );
    const v = view.values;
    const right = [v[0], v[4], v[8]];
    const up = [v[1], v[5], v[9]];
    const back = [v[2], v[6], v[10]];
    for (const depthM of [100, 1500, 10000]) {
      const d = depthM / ES;
      // 相机空间方向 (0.9, 0.5, −1)（视深 depthM）的世界点；视深 = −dot(back, 相机→点)
      const p = [0, 1, 2].map((i) => eye[i] + right[i] * 0.9 * d + up[i] * 0.5 * d - back[i] * d);
      const viewDepth = -dot3(back, sub(p, eye));
      expect(Math.abs(viewDepth - d) / d, `${depthM} m`).toBeLessThan(2e-6);
      // 射线长度比视深长（离轴）：兜底若误用射线长度口径，正常补偿也会被当成残余
      expect(len3(sub(p, eye))).toBeGreaterThan(d * 1.0001);
      // 同一份位置横移 1 m（像平面内）：视深不变，射线长度变（首版误判的另一个来源）
      const q = [0, 1, 2].map((i) => p[i] + (right[i] + up[i]) / ES);
      expect(Math.abs(dot3(back, sub(q, eye)) - dot3(back, sub(p, eye))) * ES).toBeLessThan(1e-5);
    }
  });
});
