import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Matrix4 } from '../../src/math/Matrix4';
import { Camera } from '../../src/scene/Camera';
import {
  GROUND_DEPTH_BIAS_MIN_METRES,
  GROUND_DEPTH_BIAS_QUANTA,
  STD_DEPTH_ULP,
  groundDepthBiasStd,
} from '../../src/scene/groundDepthBias';
import {
  SHADOW_GROUND_BIAS_FLAG_MAX,
  SHADOW_GROUND_BIAS_WGSL,
  SHADOW_GROUND_BIAS_W_BASE,
  SHADOW_GROUND_BIAS_W_CLAMP,
  SHADOW_GROUND_BIAS_W_CLAMP_MAX,
  SHADOW_GROUND_BIAS_W_SCALE,
  gbufGroundBiasW,
  shadowGroundBiasStd,
  shadowUndoGroundBiasExact,
  shadowUndoGroundBiasNominal,
} from '../../src/shadow/shadowGroundBias';
import { GBUFFER_SHADER } from '../../src/shaders/GBufferShader';
import { SHADOW_RECEIVER_MODULE } from '../../src/shaders/ShadowShader';
import { LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_CLOUD_HDR } from '../../src/shaders/LightingShader';

/**
 * shadowGroundBias.spec — 阴影接收端对「地表深度偏置」图元的闭式精确反解（第③波第 3 轮末版）。
 *
 * 大白话：贴着地面画的线 / 面、放在地面上的模型，画的时候深度被往相机方向挪了约 1.5 米（为了
 * 深度测试赢得过影像 / 地形）。阴影接收点是由深度重建的，于是这些图元上的影子错位约 1.5 米。
 * 现在让 G-Buffer 把「本片元实际挪了多少（δ）」编码进位置纹理的 w，光照端按公式精确减回去：
 * depth' = depth − δ ⇒ 1/z = 1/z' − δ/b。不读 worldPos 的 xyz、没有任何阈值。
 *
 * 为什么前两版都被真机证伪（证据在 `.omc/tmp/tier3/w3-check-final/`）：
 *  - 「距离差阈值」：相机 f32 与 double-single 相机差 + 位置纹理量化 → 正常像素 2–7% 误判；
 *  - 「标志位 + 名义偏置量 + 以 worldPos 为真值的兜底」：worldPos 的透视校正插值噪声是半米级
 *    （G-Buffer 回读 |补偿 − worldPos 视深| 中位 0.56 m），大三角形上偏置是逐顶点算的、屏幕线性
 *    插值到近处只剩约 0.17 m，按名义 1.46 m 加回 = 过补 1.29 m。
 *
 * 本文件的核心断言是「大三角形精确性」：顶点视深 8 / 400 / 600 m 的三角形上取 231 个片元，按
 * 屏幕线性插值前向算出被偏置的深度，再反解，与真值差 ≤ 1 mm；同一组片元上旧的名义偏置法差到
 * 米级——钉住修复本身。node 里编译不了 WGSL，写端 / 读端的文本另行钉住。
 *
 * 编码量程（线性，K = 8）：δ ∈ (0, 0.04625] 原样还原；下限 4·ULP = 2.38e-7 × 8 = 32 个 f32 刻度，
 * 恰好精确；更近的像素（δ·8 > 0.37）被钳位 → 欠补。
 */

const ES = Camera.EARTH_SCALE;
const fr = Math.fround;
const count = (text: string, needle: string): number => text.split(needle).length - 1;
const FLOOR_BIAS = fr(fr(GROUND_DEPTH_BIAS_QUANTA) * fr(STD_DEPTH_ULP));   // 4·ULP：远场偏置量的下限

/** 引擎的近 / 远平面规则（src/scene/Camera.ts 的 _updateProjMatrix：near = min(0.15, max(0.1·海拔, 1.9 m))）。 */
function engineNearFar(altM: number): { near: number; far: number } {
  const alt = altM / ES;
  const near = Math.min(0.15, Math.max(alt * 0.1, 3e-7));
  const horizon = Math.sqrt((1 + alt) * (1 + alt) - 1);
  const far = Math.max(0.002, horizon * 1.4, Math.min(alt * 150 + 0.02, 0.05));
  return { near, far };
}

/** 解码：w → δ（读端 WGSL 的 deltaOverB 去掉 1/b）。 */
function decodeDelta(w: number): number {
  return fr(fr(fr(w) - fr(SHADOW_GROUND_BIAS_W_BASE)) / fr(SHADOW_GROUND_BIAS_W_SCALE));
}

describe('编码常量与写端 gbufGroundBiasW', () => {
  it('常量：基准 0.5、缩放 8、钳位 0.37、判定上限 0.875；基准 + 钳位 < 判定上限；下限 4·ULP × 缩放恰好是整数个 f32 刻度', () => {
    expect(SHADOW_GROUND_BIAS_W_BASE).toBe(0.5);
    expect(SHADOW_GROUND_BIAS_W_SCALE).toBe(8);
    expect(SHADOW_GROUND_BIAS_W_CLAMP).toBe(0.37);
    // 钳位上限 = 基准 + 钳位（f32 舍入与写端一致）：w 恰为本值 = δ 在编码时被钳过
    expect(SHADOW_GROUND_BIAS_W_CLAMP_MAX).toBe(fr(0.5 + 0.37));
    expect(SHADOW_GROUND_BIAS_W_CLAMP_MAX).toBe(fr(0.87));
    expect(SHADOW_GROUND_BIAS_W_CLAMP_MAX).toBeLessThan(SHADOW_GROUND_BIAS_FLAG_MAX);
    expect(SHADOW_GROUND_BIAS_FLAG_MAX).toBe(0.875);
    expect(fr(SHADOW_GROUND_BIAS_W_BASE) + fr(SHADOW_GROUND_BIAS_W_CLAMP)).toBeLessThan(fr(SHADOW_GROUND_BIAS_FLAG_MAX));
    // 可原样还原的 δ 上限 = 钳位 / 缩放
    expect(SHADOW_GROUND_BIAS_W_CLAMP / SHADOW_GROUND_BIAS_W_SCALE).toBeCloseTo(0.04625, 10);
    // 远场（4·ULP 项主导）的偏置量编码后恰好落在 f32 格点上：[0.5, 1) 的刻度 2⁻²⁴ 的 32 倍
    expect(fr(FLOOR_BIAS * SHADOW_GROUND_BIAS_W_SCALE)).toBe(32 * 2 ** -24);
    expect(decodeDelta(gbufGroundBiasW(FLOOR_BIAS))).toBe(FLOOR_BIAS);
    // 最小的偏置像素 w 仍 > 0.5：按 0.5 分「有几何 / 背景」的消费者不受影响
    expect(gbufGroundBiasW(FLOOR_BIAS)).toBeGreaterThan(0.5);
    expect(gbufGroundBiasW(FLOOR_BIAS)).toBeLessThan(SHADOW_GROUND_BIAS_FLAG_MAX);
  });

  it('编码 / 解码往返：δ ∈ {4·ULP, 1e-6, 1e-4, 1e-3, 5e-3, 0.02, 0.04} 的相对误差 ≤ 5e-4（且 ≤ 1 个 w 刻度）；钳位处解出 0.37 / 8', () => {
    const ulpOfW = 2 ** -24;                                  // w ∈ [0.5, 1) 的 f32 刻度
    for (const delta of [FLOOR_BIAS, 1e-6, 1e-4, 1e-3, 5e-3, 0.02, 0.04]) {
      const w = gbufGroundBiasW(delta);
      expect(w, `δ = ${delta}`).toBeGreaterThan(SHADOW_GROUND_BIAS_W_BASE);
      expect(w, `δ = ${delta}`).toBeLessThan(SHADOW_GROUND_BIAS_FLAG_MAX);
      const back = decodeDelta(w);
      // 相对误差 ≤ max(5e-4, w 的半个刻度对应的 δ / δ)：小 δ（≈1e-6，约 1.7 km 处）受 f32 量化限制可到 0.4%，
      // 换算成位移（δ 项主导区位移恒约 1.5 m）≤ 6 mm
      const halfUlpRel = 0.5 * ulpOfW / (delta * SHADOW_GROUND_BIAS_W_SCALE);
      expect(Math.abs(back - delta) / delta, `δ = ${delta} 的相对误差`).toBeLessThanOrEqual(Math.max(5e-4, 1.01 * halfUlpRel));
      expect(Math.abs(back - delta), `δ = ${delta} 的绝对误差`).toBeLessThanOrEqual(1.01 * ulpOfW / SHADOW_GROUND_BIAS_W_SCALE);
      expect(w).toBe(fr(w));                                  // rgba32float 原样存取
    }
    // 钳位：δ·8 ≥ 0.37 一律解出钳位值
    for (const delta of [0.04625, 0.05, 0.5]) {
      const w = gbufGroundBiasW(delta);
      expect(w).toBe(fr(0.5 + 0.37));
      expect(decodeDelta(w)).toBeCloseTo(0.37 / 8, 7);
    }
  });

  it('δ ≤ 0 或 NaN（没偏置 / 开关开着但退化）→ 1.0，与普通图元同', () => {
    expect(gbufGroundBiasW(0)).toBe(1);
    expect(gbufGroundBiasW(-1e-4)).toBe(1);
    expect(gbufGroundBiasW(NaN)).toBe(1);
    expect(gbufGroundBiasW(-Infinity)).toBe(1);
  });
});

// ── 核心断言：大三角形上的精确性 ─────────────────────────────────────────────────

/** 旧的名义偏置法（第③波第 3 轮中间版的两步不动点，内联作对照）：按 z' 自己算偏置量加回。 */
function undoNominal(viewDepthBiased: number, near: number, far: number): number {
  const n = fr(near);
  const f = fr(far);
  const z = fr(viewDepthBiased);
  const b = fr(fr(n * f) / fr(f - n));
  const lift = (bias: number, x: number): number => fr(fr(fr(bias * x) * z) / b);
  const d1 = fr(z + lift(shadowGroundBiasStd(n, f, z), z));
  return fr(z + lift(shadowGroundBiasStd(n, f, d1), d1));
}

interface TriangleStats {
  fragments: number;
  /** 新法：算法 + w 的 f32 量化（深度不量化）的最大误差（米）。 */
  worstExact: number;
  /** 新法：再叠 depth32float 量化之后的最坏「误差 − 该片元一个深度刻度的误差」与最大误差（米）。 */
  worstOverQuantum: number;
  worstQuantized: number;
  /** 旧的名义偏置法的最大误差（米）：全部 / 60 m 以内。 */
  worstNominal: number;
  worstNominalNear: number;
  /** 这块三角形上偏置造成的视深位移范围（米）：最小 / 最大——大深度跨比时中段可达十几米。 */
  minShift: number;
  maxShift: number;
  saturated: number;
}

/**
 * 顶点视深 vertexDepthM 的三角形：按屏幕坐标重心坐标取 231 个片元（步长 1/20）。
 * 前向（与 G-Buffer 一致）：逐顶点 δ_i = 偏置量(z_i)；片元深度 = Σλ·(A − b/z_i) − Σλ·δ_i
 *（depth 与 δ 都是屏幕线性插值）；真值视深 = 1 / Σλ(1/z_i)（透视校正）。
 */
function runTriangle(altM: number, vertexDepthM: [number, number, number]): TriangleStats {
  const { near, far } = engineNearFar(altM);
  const proj = Matrix4.perspective(Math.PI / 3, 16 / 9, near, far);
  const p10 = proj.values[10];
  const p14 = proj.values[14];
  const A = -p10;                        // depth = A − b / z（proj[10] = −A、proj[14] = −b，f32）
  const b = -p14;
  const bM = b * ES;
  const Z = vertexDepthM.map((zM) => zM / ES);
  const D = Z.map((z) => fr(shadowGroundBiasStd(near, far, z)));
  const st: TriangleStats = {
    fragments: 0, worstExact: 0, worstOverQuantum: 0, worstQuantized: 0, worstNominal: 0, worstNominalNear: 0,
    minShift: Infinity, maxShift: 0, saturated: 0,
  };
  for (let i = 0; i <= 20; i++) {
    for (let j = 0; j <= 20 - i; j++) {
      const lam = [i / 20, j / 20, 1 - i / 20 - j / 20];
      const dF = fr(lam[0] * D[0] + lam[1] * D[1] + lam[2] * D[2]);
      const invZ = lam[0] / Z[0] + lam[1] / Z[1] + lam[2] / Z[2];
      const depthBiased = A - b * invZ - dF;
      const zTrue = 1 / invZ;
      const zq = fr(p14 / (fr(depthBiased) + p10));   // depth32float 之后按着色器同式线性化
      const zu = fr(p14 / (depthBiased + p10));       // 深度不量化
      const w = gbufGroundBiasW(dF);
      st.fragments++;
      if (fr(fr(dF) * fr(SHADOW_GROUND_BIAS_W_SCALE)) > fr(SHADOW_GROUND_BIAS_W_CLAMP)) st.saturated++;
      const zTrueM = zTrue * ES;
      const shift = (zTrueM - zu * ES);
      st.minShift = Math.min(st.minShift, shift);
      st.maxShift = Math.max(st.maxShift, shift);
      const eExact = Math.abs(shadowUndoGroundBiasExact(zu, w, near, far) - zTrue) * ES;
      const eQuant = Math.abs(shadowUndoGroundBiasExact(zq, w, near, far) - zTrue) * ES;
      const quantum = zTrueM * zTrueM * 2 ** -24 / bM;  // 深度一个 f32 刻度换算到视深
      st.worstExact = Math.max(st.worstExact, eExact);
      st.worstOverQuantum = Math.max(st.worstOverQuantum, eQuant - quantum);
      st.worstQuantized = Math.max(st.worstQuantized, eQuant);
      const eNom = Math.abs(undoNominal(zq, near, far) - zTrue) * ES;
      st.worstNominal = Math.max(st.worstNominal, eNom);
      if (zTrueM < 60) st.worstNominalNear = Math.max(st.worstNominalNear, eNom);
    }
  }
  return st;
}

describe('大三角形精确性（本轮的核心断言）：G-Buffer 带出片元实际偏置量，光照端闭式反解', () => {
  it('贴地相机、顶点视深 8 / 400 / 600 m：231 个片元反解误差 ≤ 1 mm（只量算法 + w 的 f32 量化）', () => {
    const st = runTriangle(5, [8, 400, 600]);
    expect(st.fragments).toBe(231);
    expect(st.saturated, '被钳位的片元数').toBe(0);
    expect(st.worstExact).toBeLessThanOrEqual(1e-3);
    // 这块三角形上偏置造成的视深位移：近顶点约 1.26 m，中段（近顶点的 δ 被屏幕线性插值摊开、z²/b 放大）十几米
    expect(st.minShift).toBeGreaterThan(1.0);
    expect(st.maxShift).toBeGreaterThan(10);
  });

  it('同一组片元：旧的名义偏置法（按被偏置的视深自己算偏置量加回）差到米级——修复本身', () => {
    const st = runTriangle(5, [8, 400, 600]);
    expect(st.worstNominal, '旧法最大误差').toBeGreaterThan(1);
    expect(st.worstNominalNear, '旧法在 60 m 以内的最大误差').toBeGreaterThan(1);
    expect(st.worstExact / st.worstNominal, '新法 / 旧法').toBeLessThan(1e-3);
  });

  it('再叠 depth32float 的量化：误差不超过该像素一个深度刻度 + 1 mm（深度缓冲自身的精度，与算法无关）', () => {
    const st = runTriangle(5, [8, 400, 600]);
    expect(st.worstOverQuantum).toBeLessThanOrEqual(1e-3);
    expect(st.worstQuantized).toBeLessThan(0.012);      // 600 m 处一个刻度 ≈ 11 mm（贴地相机 near 1.9 m）
  });

  it('海拔 60 m 的机位、顶点视深 20 / 400 / 600 m：同样 ≤ 1 mm，无钳位', () => {
    const st = runTriangle(60, [20, 400, 600]);
    expect(st.saturated).toBe(0);
    expect(st.worstExact).toBeLessThanOrEqual(1e-3);
    expect(st.worstNominal).toBeGreaterThan(0.5);
  });

  it('编码量程（钳位区）：顶点视深 2 / 4 / 6 m 的小偏置面，δ 全被钳位 → 读端走名义反解，残差 ≤ 0.45 m；不加这条是 1.1 m 级欠补', () => {
    // 贴地相机（near 1.913 m）。三角面顶点 δ = 0.718 / 0.179 / 0.080，δ·8 = 5.74 / 1.44 / 0.64 全 > 0.37
    const { near, far } = engineNearFar(5);
    const proj = Matrix4.perspective(Math.PI / 3, 16 / 9, near, far);
    const p10 = proj.values[10];
    const p14 = proj.values[14];
    const A = -p10;
    const b = -p14;
    const Z = [2, 4, 6].map((zM) => zM / ES);
    const D = Z.map((z) => fr(shadowGroundBiasStd(near, far, z)));
    expect(D.map((d) => fr(fr(d) * fr(SHADOW_GROUND_BIAS_W_SCALE))).every((v) => v > SHADOW_GROUND_BIAS_W_CLAMP)).toBe(true);
    let worstNew = 0;
    let worstClosedOnly = 0;
    let worstRaw = 0;
    let fragments = 0;
    for (let i = 0; i <= 20; i++) {
      for (let j = 0; j <= 20 - i; j++) {
        const lam = [i / 20, j / 20, 1 - i / 20 - j / 20];
        const dF = fr(lam[0] * D[0] + lam[1] * D[1] + lam[2] * D[2]);
        const invZ = lam[0] / Z[0] + lam[1] / Z[1] + lam[2] / Z[2];
        const zTrue = 1 / invZ;
        const depthBiased = A - b * invZ - dF;
        const zq = fr(p14 / (fr(depthBiased) + p10));
        const w = gbufGroundBiasW(dF);
        expect(w, '全部被钳位').toBe(fr(0.87));
        expect(w).toBeGreaterThanOrEqual(SHADOW_GROUND_BIAS_W_CLAMP_MAX);
        // 新：钳位像素走名义反解
        const eNew = Math.abs(shadowUndoGroundBiasExact(zq, w, near, far) - zTrue) * ES;
        // 不加这条：闭式反解 + 钳位值（δ 还原不全）
        const deltaOverB = fr(fr(fr(w - fr(SHADOW_GROUND_BIAS_W_BASE)) / fr(SHADOW_GROUND_BIAS_W_SCALE)) * fr(fr(far - near)) / fr(near * far));
        const inv = fr(fr(1 / zq) - deltaOverB);
        const closed = inv > 0 ? fr(1 / inv) : zq;
        const eClosed = Math.abs(closed - zTrue) * ES;
        const eRaw = Math.abs(zq - zTrue) * ES;                 // 完全不补
        worstNew = Math.max(worstNew, eNew);
        worstClosedOnly = Math.max(worstClosedOnly, eClosed);
        worstRaw = Math.max(worstRaw, eRaw);
        fragments++;
      }
    }
    expect(fragments).toBe(231);
    expect(worstNew, '新（钳位 → 名义反解）').toBeLessThanOrEqual(0.45);
    expect(worstClosedOnly, '不加这条（闭式 + 钳位值）').toBeGreaterThan(0.8);
    expect(worstRaw, '完全不补').toBeGreaterThan(1.2);
    expect(worstNew / worstClosedOnly).toBeLessThan(0.45);
    // 读端的钳位分支与名义镜像逐位一致
    const zProbe = 3 / ES;
    expect(shadowUndoGroundBiasExact(zProbe, fr(0.87), near, far)).toBe(shadowUndoGroundBiasNominal(zProbe, near, far));
  });
});

describe('读端 cssmUndoGroundBias：判定与退化入参', () => {
  const { near, far } = engineNearFar(5);

  it('w = 1.0（普通像素）/ 0（背景）/ NaN / 0.5 / 0.875 → 原样返回；下限编码（0.5000019）/ 0.87 → 反解', () => {
    const b = near * far / (far - near);
    const zBiased = 60 / ES - 1.463 / ES;                 // 60 m 处被偏置后的视深（近似）
    for (const w of [1, 0, NaN, SHADOW_GROUND_BIAS_W_BASE, SHADOW_GROUND_BIAS_FLAG_MAX, -1, Infinity]) {
      expect(shadowUndoGroundBiasExact(zBiased, w, near, far), `w = ${w}`).toBe(fr(zBiased));
    }
    // 下限编码（远场 4·ULP）：60 m 处位移只有约 0.45 mm，但确实动了
    const wFloor = gbufGroundBiasW(FLOOR_BIAS);
    expect(Math.abs(shadowUndoGroundBiasExact(zBiased, wFloor, near, far) - zBiased) * ES).toBeGreaterThan(1e-4);
    // 最大编码 0.87（δ = 0.04625，对应约 8 m 处的偏置）：8 m 附近的被偏置视深
    const zNear = 1 / (1 / (8 / ES) + (SHADOW_GROUND_BIAS_W_CLAMP / SHADOW_GROUND_BIAS_W_SCALE) / b);
    const restoredNear = shadowUndoGroundBiasExact(zNear, fr(0.87), near, far);
    expect(restoredNear).toBeGreaterThan(fr(zNear));
    // 名义反解在这个合成输入上按 z' 自己估偏置量（δ(6.45 m) ≈ 0.069 而非合成用的 0.046），落回 8 m 附近
    expect(Math.abs(restoredNear * ES - 8)).toBeLessThan(0.1);
  });

  it('精确性：真视深 z → 减 δ 线性化 → 反解 = z（残差 = w 的 f32 量化 + f32 算术）；退化相机 / z′ ≤ 0 / 还原结果非正 → 原样返回', () => {
    const b = near * far / (far - near);
    const bM = b * ES;
    for (const zM of [60, 250, 1500, 4000, 8000, 10000]) {
      const z = zM / ES;
      const delta = shadowGroundBiasStd(near, far, z);
      const zBiased = 1 / (1 / z + delta / b);
      const w = gbufGroundBiasW(fr(delta));
      const back = shadowUndoGroundBiasExact(zBiased, w, near, far);
      // 容差：1 mm + w 的一个 f32 刻度换算到位移（Δδ·z²/b）+ 视深的几个 f32 刻度
      const tol = 1e-3 + 1.01 * (2 ** -24 / SHADOW_GROUND_BIAS_W_SCALE) * zM * zM / bM + 8 * 2 ** -24 * zM;
      expect(Math.abs(back - z) * ES, `${zM} m`).toBeLessThanOrEqual(tol);
      expect(Math.abs(back - z) * ES, `${zM} m 的实际残差`).toBeLessThan(0.012);
    }
    const w = gbufGroundBiasW(1e-4);
    for (const bad of [[0, far], [-1, far], [near, near], [near, near / 2], [near, NaN], [NaN, far]] as const) {
      expect(shadowUndoGroundBiasExact(60 / ES, w, bad[0], bad[1]), `near=${bad[0]} far=${bad[1]}`).toBe(fr(60 / ES));
    }
    for (const zBad of [0, -1, NaN]) {
      expect(shadowUndoGroundBiasExact(zBad, w, near, far)).toBe(fr(zBad));
    }
    // 还原结果非正：1/z' ≤ δ/b（z' 大到不可能是被这份偏置挪过的）→ 原样返回
    const tooFar = 2 * b / decodeDelta(w);
    expect(shadowUndoGroundBiasExact(tooFar, w, near, far)).toBe(fr(tooFar));
  });
});

describe('shadowGroundBiasStd：与引擎 groundDepthBiasStd 逐点一致（顶点级偏置量的 CPU 参考）', () => {
  it('(near, far, z) 网格上逐点相对误差 ≤ 1e-6；退化入参返回 0', () => {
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
    const { near, far } = engineNearFar(5);
    for (const [n, f, z] of [[0, far, 60 / ES], [near, far, 0], [near, far, -1], [near, far, NaN], [NaN, far, 60 / ES], [near, NaN, 60 / ES], [near, near, 60 / ES], [Infinity, far, 60 / ES], [near, Infinity, 60 / ES]] as const) {
      expect(shadowGroundBiasStd(n, f, z)).toBe(0);
    }
    expect(GROUND_DEPTH_BIAS_MIN_METRES).toBe(1.5);
  });
});

// ── 文本钉：写端（G-Buffer）与读端（光照循环）─────────────────────────────────────

describe('WGSL 文本钉', () => {
  const wgl = SHADOW_GROUND_BIAS_WGSL;

  it('常量由 TS 常量插值（0.5 / 8.0 / 0.37 / 0.875）；gbufGroundBiasW 与 cssmUndoGroundBias 的关键行', () => {
    expect(wgl).toContain('const cssmGroundBiasWBase: f32 = 0.5;');
    expect(wgl).toContain(`const cssmGroundBiasWScale: f32 = ${SHADOW_GROUND_BIAS_W_SCALE}.0;`);
    expect(wgl).toContain(`const cssmGroundBiasWClamp: f32 = ${SHADOW_GROUND_BIAS_W_CLAMP};`);
    expect(wgl).toContain(`const cssmGroundBiasWClampMax: f32 = ${SHADOW_GROUND_BIAS_W_CLAMP_MAX};`);
    expect(wgl).toContain(`const cssmGroundBiasFlagMax: f32 = ${SHADOW_GROUND_BIAS_FLAG_MAX};`);
    expect(wgl).toContain('fn gbufGroundBiasW(delta: f32) -> f32 {');
    expect(wgl).toContain('return select(1.0, cssmGroundBiasWBase + min(delta * cssmGroundBiasWScale, cssmGroundBiasWClamp), delta > 0.0);');
    expect(wgl).toContain('fn cssmUndoGroundBias(viewDepthBiased: f32, w: f32, near: f32, far: f32) -> f32 {');
    expect(wgl).toContain('let deltaOverB = (w - cssmGroundBiasWBase) / cssmGroundBiasWScale * (far - near) / (near * far);');
    expect(wgl).toContain('let inv = 1.0 / viewDepthBiased - deltaOverB;');
    expect(wgl).toContain('return select(viewDepthBiased, 1.0 / inv, inv > 0.0);');
    // 判定是闭开区间 (基准, 判定上限)：普通 1.0 与背景 0 都被挡在外面
    expect(wgl).toContain('if (!(w > cssmGroundBiasWBase) || !(w < cssmGroundBiasFlagMax) ||');
    // 片段剥掉注释后没有全大写标识符 / WGSL 保留字（与接收模块的文本守卫同一口径）
    const blanked = wgl.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, (c) => c.replace(/[^\n]/g, ' '));
    expect(blanked).not.toMatch(/\b[A-Z][A-Z0-9_]{1,}\b/);
    const reserved = new Set(['in', 'out', 'ref', 'target', 'filter', 'self', 'set', 'type', 'match', 'patch', 'pass']);
    for (const m of blanked.matchAll(/\b(?:let|var|const|fn|struct)\s+([A-Za-z_]\w*)/g)) {
      expect(reserved.has(m[1]), `声明 "${m[1]}" 是 WGSL 保留字`).toBe(false);
    }
    // 前两版的东西都不在了：名义偏置量的两步迭代 / 距离差阈值 / 残余兜底
    // 钳位像素改走名义反解：名义偏置量与两步反解都在片段里（与图元着色器的 groundDepthBiasStdWgsl 同式）
    expect(wgl).toContain('fn cssmGroundBiasStd(near: f32, far: f32, viewDepth: f32) -> f32 {');
    expect(wgl).toContain('fn cssmUndoGroundBiasNominal(viewDepthBiased: f32, near: f32, far: f32) -> f32 {');
    expect(wgl).toContain('if (w >= cssmGroundBiasWClampMax) { return cssmUndoGroundBiasNominal(viewDepthBiased, near, far); }');
    for (const gone of ['cssmGroundBiasDetectDist', 'cssmGroundBiasResidual', 'smoothstep', 'viewDepthWp']) {
      expect(wgl, gone).not.toContain(gone);
    }
  });

  it('写端 G-Buffer：varying @interpolate(linear)、vs_main 按顶点带出偏置量、五个片元入口写 gbufGroundBiasW(in.groundBiasDelta)', () => {
    const write = 'out.worldPos = vec4<f32>(in.worldPosition, gbufGroundBiasW(in.groundBiasDelta));';
    // 去掉整行注释再数出现次数（注释里也按名提到 groundBiasDelta / @location(3)）
    const code = GBUFFER_SHADER.split('\n').filter((line) => !line.trimStart().startsWith('//')).join('\n');
    expect(GBUFFER_SHADER).toContain(SHADOW_GROUND_BIAS_WGSL);
    expect(count(code, '@location(3) @interpolate(linear) groundBiasDelta : f32,')).toBe(1);
    expect(count(code, 'groundBiasDelta')).toBe(1 + 1 + 5);        // 1 处声明 + 1 处顶点赋值 + 5 处片元读
    expect(count(code, 'out.groundBiasDelta = select(0.0, groundDepthBiasStdWgsl(out.clipPosition.w, camera.nearFar.x, camera.nearFar.y), model.originLo.w > 0.5);')).toBe(1);
    // 顶点赋值在施加偏置之前取裁剪 w（偏置不动 w，前后等价；这里钉住顺序免得被挪到 return 之后）
    const assignAt = code.indexOf('out.groundBiasDelta = ');
    const clipAt = code.indexOf('out.clipPosition = groundDepthBiasClip(');
    expect(assignAt).toBeGreaterThan(0);
    expect(assignAt).toBeLessThan(clipAt);
    expect(count(code, write)).toBe(5);
    expect(code).not.toContain('vec4<f32>(in.worldPosition, 1.0)');
    expect(code).not.toContain('select(1.0, 0.75');
    for (const entry of ['fs_main', 'fs_globe', 'fs_terrain', 'fs_terrain_unlit', 'fs_unlit']) {
      const at = code.indexOf(`fn ${entry}(`);
      expect(at, `${entry} 存在`).toBeGreaterThan(0);
      expect(code.slice(at, at + 1400), `${entry} 写偏置量编码`).toContain(write);
    }
    // @interpolate(linear) 的 varying：顶点输出与片元输入共用同一个 VertexOutput 结构（位置号一致，
    // 片元入口都拿 in.groundBiasDelta）；G-Buffer 只有一个顶点入口，五条管线共用
    expect(count(code, '@location(3)')).toBe(1);
    expect(count(code, '@vertex')).toBe(1);
    expect(code).toContain('fn vs_main(in: VertexInput) -> VertexOutput {');
    // 旧的标志位写法 / 源码不手抄
    const src = readFileSync(join(__dirname, '../../src/shaders/GBufferShader.ts'), 'utf8');
    expect(src).toContain("import { SHADOW_GROUND_BIAS_WGSL } from '../shadow/shadowGroundBias';");
    expect(src).toContain('${SHADOW_GROUND_BIAS_WGSL}');
  });

  it('读端光照循环（两段逐字相同）：只读 w、不读 worldPos 的 xyz；旧的距离统计量 / 点乘 / 兜底都不许回来', () => {
    const loopOf = (code: string): string => {
      const a = code.indexOf('  let worldS4    = textureLoad(gWorldPos');
      const end = code.indexOf('  let viewDist = length(relEye);', a);
      if (a < 0 || end < 0) throw new Error('光照循环里找不到偏置量解码块');
      return code.slice(a, end);
    };
    const plain = loopOf(LIGHTING_SHADER_SHADOW);
    expect(plain).toBe(loopOf(LIGHTING_SHADER_SHADOW_CLOUD_HDR));
    expect(plain).toContain(
      'let worldS4    = textureLoad(gWorldPos, vec2<i32>(in.pos.xy), 0);\n'
      + '  var viewDepthS = distS;\n'
      + '  if (worldS4.w < cssmGroundBiasFlagMax) {\n'
      + '    viewDepthS = cssmUndoGroundBias(distS, worldS4.w, camera.nearFar.x, camera.nearFar.y);\n'
      + '  }\n'
      + '  let relEye   = rotCam * (dirCam * viewDepthS);');
    for (const code of [LIGHTING_SHADER_SHADOW, LIGHTING_SHADER_SHADOW_CLOUD_HDR]) {
      const codeNoComments = code.split('\n').filter((line) => !line.trimStart().startsWith('//')).join('\n');
      expect(codeNoComments).not.toContain('worldS4.xyz');            // 不再拿 worldPos 的位置当真值
      expect(codeNoComments).not.toContain('viewDepthWp');
      expect(codeNoComments).not.toMatch(/rotCam\[2\]/);
      expect(codeNoComments).not.toContain('smoothstep(cssmGroundBias');
      expect(codeNoComments).not.toContain('select(fixed');
      expect(codeNoComments).not.toContain('cssmGroundBiasResidual');
      expect(codeNoComments).not.toContain('cssmGroundBiasDetectDist');
      expect(codeNoComments).not.toContain('worldS     =');
      expect(codeNoComments).not.toContain('viewDistWp');
      // 两个声明各一次；读端函数先于 fs_main 的调用
      expect(count(codeNoComments, 'fn cssmUndoGroundBias(')).toBe(1);
      expect(count(codeNoComments, 'const cssmGroundBiasFlagMax')).toBe(1);
      expect(code.indexOf('fn cssmUndoGroundBias(')).toBeLessThan(code.indexOf('viewDepthS = cssmUndoGroundBias(distS, worldS4.w,'));
    }
    // 接收模块原样并入片段
    expect(SHADOW_RECEIVER_MODULE).toContain(SHADOW_GROUND_BIAS_WGSL);
  });
});
