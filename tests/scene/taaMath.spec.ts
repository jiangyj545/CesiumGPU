import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { buildCameraRtcTail } from '../../src/renderer/CameraUniforms';
import type { CameraJitter } from '../../src/renderer/CameraUniforms';
import {
  TAA_BOX_MIN_HALF,
  TAA_CONTENT_AGE_FLOOR,
  TAA_CONTENT_AGE_GROWTH,
  TAA_JITTER_PHASES,
  halton,
  jitterProjection,
  taaClipBlendReference,
  taaContentAgeCap,
  taaDepthCross,
  taaJitter,
  taaMeanWeight,
  taaReprojectReference,
} from '../../src/scene/taaMath';
import type { TaaReprojectInput } from '../../src/scene/taaMath';
import { TaaController } from '../../src/scene/TaaController';
import { TAA_PARAMS_OFFSETS } from '../../src/shaders/TAAShader';

/**
 * taaMath.spec.ts — TAA 数学基建（设计文档第 ② 波 §7 的 T1-1..T1-6，外加两个 CPU 参考的
 * 恒等 / 不动点基础用例）。
 *
 * 本文件只 import 纯代码（taaMath / CameraUniforms / Camera / Matrix4），不需要 GPU 桩。
 * 所有「随机」量都用固定种子或固定机位，测试可复现；逐位断言用 Object.is 语义（`toBe`），
 * 因此 +0 / −0 的差别也会被抓住。
 *
 * 符号口径（最重要的一条）：抖动帧的像素 (i, j) 中心采的是未抖动帧上
 * (i + 0.5 + jx, j + 0.5 + jy) 那个点（单位像素、y 向下）——T1-4 与 T1-7a 从「投影矩阵」
 * 和「重投影」两端各钉一次，任一侧符号翻掉都会红。
 */

const W = 1280;
const H = 720;

interface Pose { name: string; lon: number; lat: number; height: number; pitchDeg: number }

/** 与 transparentCameraRtcTail.spec.ts 同款真实机位：正俯视 3 km、斜视 30 km、高空 2 万 km。 */
const POSES: Pose[] = [
  { name: '北京上空 3 km 正俯视', lon: 116.4, lat: 39.9, height: 3_000, pitchDeg: -90 },
  { name: '30°N 斜视 30 km', lon: 110, lat: 30, height: 30_000, pitchDeg: -35 },
  { name: '赤道 2 万 km', lon: 0, lat: 0, height: 20_000_000, pitchDeg: -90 },
];

function cameraAt(pose: Pose): Camera {
  const camera = new Camera();
  camera.setAspectRatio(W / H);
  camera.setView({
    destination: { lon: pose.lon, lat: pose.lat, height: pose.height },
    orientation: { heading: 0, pitch: (pose.pitchDeg * Math.PI) / 180, roll: 0 },
  });
  return camera;
}

/** 列主序 4×4 × vec4（f64）——测试自己的独立实现，不调用被测代码。 */
function mul4(m: ArrayLike<number>, v: readonly number[]): number[] {
  const out = [0, 0, 0, 0];
  for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let c = 0; c < 4; c++) s += m[c * 4 + r] * v[c];
    out[r] = s;
  }
  return out;
}

/** 列主序 4×4 × 4×4（f64；累加顺序与 buildCameraRtcTail 一致）。 */
function mul4x4(a: ArrayLike<number>, b: ArrayLike<number>): number[] {
  const out = new Array<number>(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}

/** view 矩阵的旋转部分转置（嵌入 4×4，列主序；第 4 行 / 列为 0,0,0,1）。 */
function rotTranspose4(view: ArrayLike<number>): number[] {
  const m = new Array<number>(16).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) m[c * 4 + r] = view[r * 4 + c];
  }
  m[15] = 1;
  return m;
}

/** 精确 radical inverse：把 i 拆成 base 的位（低位在前），再用 Horner 从高位收回（与实现反向累加独立）。 */
function exactHalton(index: number, base: number): number {
  const digits: number[] = [];
  let n = index;
  while (n > 0) {
    digits.push(n % base);
    n = Math.floor(n / base);
  }
  let acc = 0;
  for (let k = digits.length - 1; k >= 0; k--) acc = (acc + digits[k]) / base;
  return acc;
}

// ── T1-1 ─────────────────────────────────────────────────────────────────────

describe('T1-1 halton：与精确分数逐项相等（基数 2 / 3，index 1..16）', () => {
  for (const base of [2, 3]) {
    it(`base ${base}`, () => {
      for (let i = 1; i <= 16; i++) {
        const got = halton(i, base);
        expect(got, `halton(${i}, ${base})`).toBeCloseTo(exactHalton(i, base), 12);
        expect(got).toBeGreaterThanOrEqual(0);
        expect(got).toBeLessThan(1);
      }
      // index < 1 → 0（循环不执行，不产生 NaN）
      expect(halton(0, 2)).toBe(0);
      expect(halton(-3, 2)).toBe(0);
    });
  }

  it('已知值：halton(1,2)=1/2、halton(2,2)=1/4、halton(3,2)=3/4、halton(5,3)=7/9', () => {
    expect(halton(1, 2)).toBe(0.5);
    expect(halton(2, 2)).toBe(0.25);
    expect(halton(3, 2)).toBe(0.75);
    expect(halton(5, 3)).toBeCloseTo(7 / 9, 15);
  });
});

// ── T1-2 ─────────────────────────────────────────────────────────────────────

/** 附录 B 的 8 相表（spread = 1，单位像素、y 向下）。 */
const JITTER_TABLE: ReadonlyArray<readonly [number, number]> = [
  [0, -1 / 6],
  [-0.25, 1 / 6],
  [0.25, -7 / 18],
  [-0.375, -1 / 18],
  [0.125, 5 / 18],
  [-0.125, -5 / 18],
  [0.375, 1 / 18],
  [-0.4375, 7 / 18],
];

describe('T1-2 taaJitter：与附录 B 的 8 相表逐项相等', () => {
  it('8 相逐项 + 每个分量 ∈ (−0.5, 0.5)', () => {
    expect(TAA_JITTER_PHASES).toBe(8);
    for (let phase = 0; phase < 8; phase++) {
      const j = taaJitter(phase, 1);
      expect(j.x, `phase ${phase} jx`).toBeCloseTo(JITTER_TABLE[phase][0], 12);
      expect(j.y, `phase ${phase} jy`).toBeCloseTo(JITTER_TABLE[phase][1], 12);
      expect(j.x).toBeGreaterThan(-0.5);
      expect(j.x).toBeLessThan(0.5);
      expect(j.y).toBeGreaterThan(-0.5);
      expect(j.y).toBeLessThan(0.5);
    }
  });

  it('spread = 0 → 精确的 (0, 0)（不给 y 留 −0）；线性缩放；相位按 8 循环', () => {
    const zero = taaJitter(3, 0);
    expect(zero.x).toBe(0);
    expect(zero.y).toBe(0); // toBe 用 Object.is：−0 会红

    for (let phase = 0; phase < 8; phase++) {
      const one = taaJitter(phase, 1);
      const half = taaJitter(phase, 0.5);
      expect(half.x).toBeCloseTo(one.x * 0.5, 15);
      expect(half.y).toBeCloseTo(one.y * 0.5, 15);
      const wrapped: Array<[number, number]> = [
        [phase + 8, phase],
        [phase - 8, phase],
      ];
      for (const [from, to] of wrapped) {
        const a = taaJitter(from, 1);
        const b = taaJitter(to, 1);
        expect(a.x, `phase ${from} ≡ ${to} x`).toBe(b.x);
        expect(a.y, `phase ${from} ≡ ${to} y`).toBe(b.y);
      }
    }
  });
});

// ── T1-3 ─────────────────────────────────────────────────────────────────────

/** 确定性伪随机满秩矩阵（LCG 种子；对角占优保证满秩）。 */
function randomFullRank(seed: number): number[] {
  let s = seed >>> 0;
  const rnd = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const m: number[] = [];
  for (let k = 0; k < 16; k++) m.push((rnd() - 0.5) * 2);
  for (let d = 0; d < 4; d++) m[d * 4 + d] += 4;
  return m;
}

describe('T1-3 jitterProjection：四条元素式 + 其余元素原样', () => {
  const perspective = Array.from(Matrix4.perspective((60 * Math.PI) / 180, W / H, 0.001, 10).values);
  const cases: Array<[string, number[]]> = [
    ['Matrix4.perspective', perspective],
    ['随机满秩 #1', randomFullRank(0x12345678)],
    ['随机满秩 #2', randomFullRank(0x9e3779b9)],
  ];
  const jitters: CameraJitter[] = [
    { x: 0.3, y: -0.2, viewportWidth: W, viewportHeight: H },
    { x: -0.4375, y: 0.3889, viewportWidth: 1920, viewportHeight: 1080 },
  ];

  for (const [name, proj] of cases) {
    it(`${name}：P'[8]/[12] −= jxNdc·P[11]/P[15]、P'[9]/[13] += jyNdc·P[11]/P[15]，其余逐个原样`, () => {
      for (const j of jitters) {
        const out = jitterProjection(proj, j);
        const jxNdc = (2 * j.x) / j.viewportWidth;
        const jyNdc = (2 * j.y) / j.viewportHeight;
        expect(out).toHaveLength(16);
        for (let k = 0; k < 16; k++) {
          let want = proj[k];
          if (k === 8) want -= jxNdc * proj[11];
          if (k === 9) want += jyNdc * proj[11];
          if (k === 12) want -= jxNdc * proj[15];
          if (k === 13) want += jyNdc * proj[15];
          // 同式同序 → f64 精确相等；「其余元素原样」也由同一断言覆盖
          expect(out[k], `${name} out[${k}]`).toBe(want);
        }
      }
    });
  }

  it('零抖动 / 非有限分量 / 视口非正 → 对应轴原样（±0 的比特模式也不动）', () => {
    const dirty = [...perspective];
    dirty[8] = -0;
    // 零抖动：整矩阵逐位等于入参
    const zero = jitterProjection(dirty, { x: 0, y: 0, viewportWidth: W, viewportHeight: H });
    for (let k = 0; k < 16; k++) expect(zero[k], `zero out[${k}]`).toBe(dirty[k]);
    // x 非有限 → 只跳过 x 轴，y 轴照常
    const nanX = jitterProjection(dirty, { x: NaN, y: 0.25, viewportWidth: W, viewportHeight: H });
    expect(nanX[8]).toBe(dirty[8]);
    expect(nanX[12]).toBe(dirty[12]);
    const jyNdc = (2 * 0.25) / H;
    expect(nanX[9]).toBe(dirty[9] + jyNdc * dirty[11]);
    expect(nanX[13]).toBe(dirty[13] + jyNdc * dirty[15]);
    // y 非有限 → 只跳过 y 轴
    const infY = jitterProjection(dirty, { x: 0.25, y: Infinity, viewportWidth: W, viewportHeight: H });
    expect(infY[9]).toBe(dirty[9]);
    expect(infY[13]).toBe(dirty[13]);
    // 视口为 0 → 该轴跳过（不是 Infinity 污染矩阵）
    const zeroVp = jitterProjection(dirty, { x: 0.25, y: 0.25, viewportWidth: 0, viewportHeight: H });
    expect(zeroVp[8]).toBe(dirty[8]);
    expect(zeroVp[12]).toBe(dirty[12]);
  });
});

// ── T1-4 ─────────────────────────────────────────────────────────────────────

describe('T1-4 符号黄金性质：fb_jitter(X) = fb_unjitter(X) − (jx, jy)（f64，误差 < 1e-9 px）', () => {
  it('3 机位 × 8 相 × 3 个世界点', () => {
    for (const pose of POSES) {
      const camera = cameraAt(pose);
      const v = camera.viewMatrix.values;
      const pj = camera.projectionMatrix.values;
      const points = [
        Cartesian3.fromDegreesNormalized(pose.lon, pose.lat, 0),
        Cartesian3.fromDegreesNormalized(pose.lon + 0.05, pose.lat, 0),
        Cartesian3.fromDegreesNormalized(pose.lon, pose.lat + 0.05, 0),
      ];
      for (const p of points) {
        const view = mul4(v, [p.x, p.y, p.z, 1]);
        const clipU = mul4(pj, view);
        expect(clipU[3], `${pose.name} 相机前方`).toBeGreaterThan(0);
        const fbUx = ((clipU[0] / clipU[3]) * 0.5 + 0.5) * W;
        const fbUy = (0.5 - 0.5 * (clipU[1] / clipU[3])) * H;
        for (let phase = 0; phase < 8; phase++) {
          const j = taaJitter(phase, 1);
          const jittered = jitterProjection(pj, { ...j, viewportWidth: W, viewportHeight: H });
          const clipJ = mul4(jittered, view);
          const fbJx = ((clipJ[0] / clipJ[3]) * 0.5 + 0.5) * W;
          const fbJy = (0.5 - 0.5 * (clipJ[1] / clipJ[3])) * H;
          expect(Math.abs(fbJx - (fbUx - j.x)), `${pose.name} phase ${phase} fb x`).toBeLessThan(1e-9);
          expect(Math.abs(fbJy - (fbUy - j.y)), `${pose.name} phase ${phase} fb y`).toBeLessThan(1e-9);
        }
      }
    }
  });
});

// ── T1-5 ─────────────────────────────────────────────────────────────────────

interface RtcTailRef { viewRotProj: Float32Array; hi: number[]; lo: number[] }

/** 独立重抄 Scene._uploadCameraUBO 的原式（不调用 buildCameraRtcTail）——「无 jitter 逐位相同」的参考。 */
function sceneFormulaTail(camera: Camera): RtcTailRef {
  const v = camera.viewMatrix.values;
  const vr = [v[0], v[1], v[2], 0, v[4], v[5], v[6], 0, v[8], v[9], v[10], 0, 0, 0, 0, 1];
  const pj = camera.projectionMatrix.values;
  const m = new Array<number>(16).fill(0);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += pj[k * 4 + r] * vr[c * 4 + k];
      m[c * 4 + r] = s;
    }
  }
  const px = camera.position.x, py = camera.position.y, pz = camera.position.z;
  const hx = Math.fround(px), hy = Math.fround(py), hz = Math.fround(pz);
  return { viewRotProj: new Float32Array(m), hi: [hx, hy, hz], lo: [px - hx, py - hy, pz - hz] };
}

describe('T1-5 buildCameraRtcTail(camera, jitter)：尾段 ≡ J·(viewProj × p)，hi/lo 不抖', () => {
  it('3 机位 × 8 相 × 3 个地表点（容差 4e-6·max(1,|cam|)）', () => {
    for (const pose of POSES) {
      const camera = cameraAt(pose);
      const base = buildCameraRtcTail(camera);
      const scale = Math.max(1, Math.hypot(camera.position.x, camera.position.y, camera.position.z));
      const points = [
        Cartesian3.fromDegreesNormalized(pose.lon, pose.lat, 0),
        Cartesian3.fromDegreesNormalized(pose.lon + 0.05, pose.lat, 0),
        Cartesian3.fromDegreesNormalized(pose.lon, pose.lat + 0.05, 0),
      ];
      for (let phase = 0; phase < 8; phase++) {
        const j = taaJitter(phase, 1);
        const tail = buildCameraRtcTail(camera, { ...j, viewportWidth: W, viewportHeight: H });
        // hi / lo 与抖动无关（逐位）
        expect(tail.positionHi).toEqual(base.positionHi);
        expect(tail.positionLo).toEqual(base.positionLo);
        // 尾段确实变了（每个相位 jy ≠ 0 → P'[9] 必然动）
        expect(Array.from(tail.viewRotProjMatrix)).not.toEqual(Array.from(base.viewRotProjMatrix));
        const jxNdc = (2 * j.x) / W;
        const jyNdc = (2 * j.y) / H;
        for (const p of points) {
          const rel = [
            p.x - tail.positionHi.x - tail.positionLo.x,
            p.y - tail.positionHi.y - tail.positionLo.y,
            p.z - tail.positionHi.z - tail.positionLo.z,
          ];
          const viaRtc = mul4(tail.viewRotProjMatrix, [rel[0], rel[1], rel[2], 1]);
          const viaViewProj = mul4(camera.viewProjectionMatrix.values, [p.x, p.y, p.z, 1]);
          const want = [
            viaViewProj[0] - jxNdc * viaViewProj[3],
            viaViewProj[1] + jyNdc * viaViewProj[3],
            viaViewProj[2],
            viaViewProj[3],
          ];
          for (let i = 0; i < 4; i++) {
            expect(
              Math.abs(viaRtc[i] - want[i]),
              `${pose.name} phase ${phase} clip[${i}]`,
            ).toBeLessThan(4e-6 * scale);
          }
        }
      }
    }
  });

  it('无 jitter / null / 零抖动 → 与手抄原式逐位相同', () => {
    for (const pose of POSES) {
      const camera = cameraAt(pose);
      const ref = sceneFormulaTail(camera);
      const args: Array<CameraJitter | null | undefined> = [
        undefined,
        null,
        { x: 0, y: 0, viewportWidth: W, viewportHeight: H },
      ];
      for (const arg of args) {
        const tail = buildCameraRtcTail(camera, arg);
        for (let k = 0; k < 16; k++) {
          expect(tail.viewRotProjMatrix[k], `${pose.name} viewRotProj[${k}]`).toBe(ref.viewRotProj[k]);
        }
        expect(tail.positionHi).toEqual({ x: ref.hi[0], y: ref.hi[1], z: ref.hi[2] });
        expect(tail.positionLo).toEqual({ x: ref.lo[0], y: ref.lo[1], z: ref.lo[2] });
      }
    }
  });
});

// ── T1-6 ─────────────────────────────────────────────────────────────────────

describe('T1-6 taaDepthCross：贴地 ≈ 8.5 km，随 near 单调', () => {
  it('near = 3e-7（≈ 1.91 m）→ 8.5 km；near = 0 → 0；单调递增', () => {
    expect(taaDepthCross(0)).toBe(0);
    const meters = taaDepthCross(3e-7) * 6378137;
    expect(meters).toBeGreaterThan(8500);
    expect(meters).toBeLessThan(8550);
    let last = -1;
    for (const near of [3e-7, 1e-6, 1.568e-5, 1.5685e-4, 1.5685e-3]) {
      const d = taaDepthCross(near);
      expect(d, `near ${near}`).toBeGreaterThan(last);
      last = d;
    }
  });
});

// ── T1-7a（基础口径）────────────────────────────────────────────────────────

describe('T1-7a taaReprojectReference：恒等相机 → 上一帧位置 = 像素中心 / 视口（与采样点抖动无关）', () => {
  it.each(POSES)('$name：near / far / sky 三条路径', (pose) => {
    const camera = cameraAt(pose);
    const pj = Array.from(camera.projectionMatrix.values);
    const view = camera.viewMatrix.values;
    const viewRot = [view[0], view[1], view[2], 0, view[4], view[5], view[6], 0, view[8], view[9], view[10], 0, 0, 0, 0, 1];
    const prevViewRotProj = mul4x4(pj, viewRot);
    const curViewRotT = rotTranspose4(view);
    const projParams: [number, number, number, number] = [pj[0], pj[5], pj[10], pj[14]];
    const C: [number, number, number] = [camera.position.x, camera.position.y, camera.position.z];
    const prevCamHi: [number, number, number] = [Math.fround(C[0]), Math.fround(C[1]), Math.fround(C[2])];
    const prevCamLo: [number, number, number] = [C[0] - prevCamHi[0], C[1] - prevCamHi[1], C[2] - prevCamHi[2]];
    const px = 321.5;
    const py = 207.5;
    const depth = 0.5;
    const dist = projParams[3] / (depth + projParams[2]);
    expect(dist).toBeGreaterThan(0);
    for (let phase = 0; phase < 8; phase++) {
      // G-Buffer 是抖动渲染的：worldPos 纹素是采样点 p + j 处的内容。第 5 轮起远分支只取
      // 它的视轴深度、位置落回像素中心射线——期望值是像素中心本身，与相位无关（旧实现
      // 直接投影 worldPos，期望值是 (像素 + 抖动)/视口：静止相机也被判成运动）。
      const j = taaJitter(phase, 1);
      const ndcX = (px / W) * 2 - 1 + (2 * j.x) / W;
      const ndcY = 1 - (py / H) * 2 - (2 * j.y) / H;
      const dir = [ndcX / projParams[0], ndcY / projParams[1], -1];
      // far 分支拿到的 worldPos = 采样点 p + j 处内容的世界坐标（相机位置 + Rᵀ·(dir(p+j)·D)）
      const relW = mul4(curViewRotT, [dir[0] * dist, dir[1] * dist, dir[2] * dist, 0]);
      const worldPos: [number, number, number] = [C[0] + relW[0], C[1] + relW[1], C[2] + relW[2]];
      const base: TaaReprojectInput = {
        pixelX: px,
        pixelY: py,
        depth,
        worldPos,
        viewportWidth: W,
        viewportHeight: H,
        projParams,
        prevViewRotProj,
        curViewRotT,
        camDelta: [0, 0, 0],
        prevCamHi,
        prevCamLo,
        depthCross: 1,
      };
      const uv: [number, number] = [px / W, py / H];
      const variants: Array<[string, TaaReprojectInput, 'sky' | 'near' | 'far']> = [
        ['near（深度重建 + 相机相对链）', { ...base, depthCross: 1 }, 'near'],
        ['far（worldPos 视轴深度 + 像素中心射线）', { ...base, depthCross: 0 }, 'far'],
        ['sky（depth = 1，只按旋转）', { ...base, depth: 1 }, 'sky'],
      ];
      const results = new Map<string, [number, number]>();
      for (const [label, input, path] of variants) {
        const res = taaReprojectReference(input);
        expect(res.path, label).toBe(path);
        expect(res.onScreen, label).toBe(true);
        // 容差 1e-3 px（远小于文档 T1-7 的 0.05 px）：view 矩阵是 f32 存储，R·Rᵀ 与 I 差
        // ~1e-7，恒等重投影在 f64 链路上的残差 ~1e-4 px；而采样点抖动若漏进去至少偏 0.05 px。
        expect(Math.abs(res.uv[0] - uv[0]) * W, `${label} u`).toBeLessThan(1e-3);
        expect(Math.abs(res.uv[1] - uv[1]) * H, `${label} v`).toBeLessThan(1e-3);
        results.set(path, [res.uv[0] * W, res.uv[1] * H]);
      }
      // 远分支（worldPos 视轴深度 + 像素中心射线）与近分支（深度线性化 + 像素中心射线）一致
      const farPx = results.get('far')!;
      const nearPx = results.get('near')!;
      expect(Math.abs(farPx[0] - nearPx[0]), 'far ≡ near u').toBeLessThan(1e-3);
      expect(Math.abs(farPx[1] - nearPx[1]), 'far ≡ near v').toBeLessThan(1e-3);
    }
  });

  it('相机旋转 0.5°：天空的历史位置按「R_curᵀ 转到世界方向 → 上一帧相机投影」算（漏这一步偏 ~10 px）', () => {
    const prev = cameraAt(POSES[0]);
    const cur = new Camera();
    cur.setAspectRatio(W / H);
    cur.setView({
      destination: { lon: POSES[0].lon, lat: POSES[0].lat, height: POSES[0].height },
      orientation: {
        heading: (0.5 * Math.PI) / 180,
        pitch: ((POSES[0].pitchDeg + 0.5) * Math.PI) / 180,
        roll: 0,
      },
    });
    const prevPj = Array.from(prev.projectionMatrix.values);
    const prevView = prev.viewMatrix.values;
    const prevViewRot = [prevView[0], prevView[1], prevView[2], 0, prevView[4], prevView[5], prevView[6], 0, prevView[8], prevView[9], prevView[10], 0, 0, 0, 0, 1];
    const prevViewRotProj = mul4x4(prevPj, prevViewRot);
    const curViewRotT = rotTranspose4(cur.viewMatrix.values);
    const curPj = Array.from(cur.projectionMatrix.values);
    const C: [number, number, number] = [prev.position.x, prev.position.y, prev.position.z];
    const px = 600.5;
    const py = 300.5;
    // 像素中心（不含抖动）：重投影与抖动相位无关
    const ndcX = (px / W) * 2 - 1;
    const ndcY = 1 - (py / H) * 2;
    const dir = [ndcX / curPj[0], ndcY / curPj[5], -1];
    // 独立参考答案：沿当前视线方向的「无穷远点」用上一帧的 viewProjectionMatrix 投影
    const worldDir = mul4(curViewRotT, [dir[0], dir[1], dir[2], 0]);
    const inf = 1e12;
    const farPoint = [C[0] + worldDir[0] * inf, C[1] + worldDir[1] * inf, C[2] + worldDir[2] * inf];
    const clipRef = mul4(prev.viewProjectionMatrix.values, [farPoint[0], farPoint[1], farPoint[2], 1]);
    const uvRef = [(clipRef[0] / clipRef[3]) * 0.5 + 0.5, 0.5 - 0.5 * (clipRef[1] / clipRef[3])];
    const res = taaReprojectReference({
      pixelX: px,
      pixelY: py,
      depth: 1,
      worldPos: [0, 0, 0],
      viewportWidth: W,
      viewportHeight: H,
      projParams: [curPj[0], curPj[5], curPj[10], curPj[14]],
      prevViewRotProj,
      curViewRotT,
      camDelta: [0, 0, 0],
      prevCamHi: C,
      prevCamLo: [0, 0, 0],
      depthCross: 1,
    });
    expect(res.path).toBe('sky');
    expect(res.onScreen).toBe(true);
    expect(Math.abs(res.uv[0] - uvRef[0]) * W).toBeLessThan(0.01);
    expect(Math.abs(res.uv[1] - uvRef[1]) * H).toBeLessThan(0.01);
  });
});

// ── T1-7b（第 5 轮：远分支「视轴深度 + 像素中心射线」，采样点抖动不进位移）──────────

describe('T1-7b taaReprojectReference：远分支不把 G-Buffer 的采样点抖动当成运动', () => {
  /** 针孔相机（米）：沿 −z 看，f = 1000 px；视口取奇数 → 中心像素 (320.5, 240.5) 的 ndc 恰为 0。 */
  const FW = 641;
  const FH = 481;
  const F_PX = 1000;
  /** 正对平面到相机的视轴距离；1 px = DIST / F_PX = 600 m。 */
  const DIST = 6e5;
  const PX = 320.5;
  const PY = 240.5;
  const ZERO: [number, number, number] = [0, 0, 0];
  // WebGPU 0..1 深度约定：clip.z = P10·z + P14、clip.w = −z（near 100 m、far 1e7 m）
  const P00 = (2 * F_PX) / FW;
  const P11 = (2 * F_PX) / FH;
  const P10 = 1e7 / (100 - 1e7);
  const P14 = (1e7 * 100) / (100 - 1e7);
  /** 列主序投影矩阵与单位旋转。 */
  const PROJ = [P00, 0, 0, 0, 0, P11, 0, 0, 0, 0, P10, -1, 0, 0, P14, 0];
  const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

  /** 距相机视轴 d 的平面在深度缓冲里的值（与线性化 P14/(depth + P10) 互逆）。 */
  const depthAt = (d: number): number => P14 / d - P10;
  /** 绕 y 轴转 θ 的 view 旋转（列主序）：R_y(θ)·(0,0,−1) = (−sinθ, 0, −cosθ)。 */
  const yawView = (theta: number): number[] => {
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1];
  };

  /** 中心像素、正对平面上的 worldPos 走远分支（depthCross = 100 m）；opts 覆盖机位变化。 */
  function reproject(
    worldPos: [number, number, number],
    opts: {
      prevViewRotProj?: number[];
      camDelta?: [number, number, number];
      depthCross?: number;
      pixelX?: number;
    } = {},
  ): ReturnType<typeof taaReprojectReference> {
    const input: TaaReprojectInput = {
      pixelX: PX,
      pixelY: PY,
      depth: depthAt(DIST),
      worldPos,
      viewportWidth: FW,
      viewportHeight: FH,
      projParams: [P00, P11, P10, P14],
      prevViewRotProj: opts.prevViewRotProj ?? PROJ,
      curViewRotT: IDENTITY,
      camDelta: opts.camDelta ?? ZERO,
      prevCamHi: ZERO,
      prevCamLo: ZERO,
      depthCross: opts.depthCross ?? 100,
    };
    if (opts.pixelX !== undefined) input.pixelX = opts.pixelX;
    return taaReprojectReference(input);
  }

  it('① 远景正对平面（静止相机）：worldPos 的像素内采样偏移不进位移，相邻纹素各落回自己的像素中心', () => {
    const mpp = DIST / F_PX; // 600 m/px
    // 手算：v = worldPos − C_cur，视轴深度 = −v.z = DIST（与 x / y 无关）→ rel = (0,0,−DIST)
    // → ndc = (0,0) → uv = (320.5/641, 240.5/481) = (0.5, 0.5)。8 个抖动相位的采样点偏移
    //（±0.5 px = ±300 m）→ uv 全部相同。旧实现直接投影 worldPos：ndc.x = P00·x/DIST = 2·j.x/FW
    // → 像素偏 j.x（最多 0.5 px）= 静止相机也被判成运动。
    for (let phase = 0; phase < 8; phase++) {
      const j = taaJitter(phase, 1);
      const res = reproject([j.x * mpp, -j.y * mpp, -DIST]);
      expect(res.path, `phase ${phase}`).toBe('far');
      expect(res.uv[0] * FW, `phase ${phase} u`).toBeCloseTo(PX, 10);
      expect(res.uv[1] * FH, `phase ${phase} v`).toBeCloseTo(PY, 10);
    }
    // 同一行相邻纹素：worldPos 只沿 x 变化（相差 1 px = 600 m，另带 137 m 的像素内偏移）、
    // 视轴深度相同 → 各自落回自己的像素中心，位移都是 0
    for (const dx of [-2, -1, 0, 1, 2]) {
      const res = reproject([dx * mpp + 137, 0, -DIST], { pixelX: PX + dx });
      expect(res.path, `dx ${dx}`).toBe('far');
      expect(res.uv[0] * FW, `dx ${dx} u`).toBeCloseTo(PX + dx, 10);
      expect(res.uv[1] * FH, `dx ${dx} v`).toBeCloseTo(PY, 10);
    }
  });

  it('② 远景 + 纯旋转 0.001 rad：像素位移 = f_px·tanθ，且与近分支同一深度的结果一致到 1e-9', () => {
    const theta = 0.001;
    // 上一帧相机绕 y 比本帧多转 θ：prevViewRotProj = Proj × R_y(θ)；本帧 curViewRotT = I
    const prevViewRotProj = mul4x4(PROJ, yawView(theta));
    const far = reproject([0, 0, -DIST], { prevViewRotProj });
    expect(far.path).toBe('far');
    // 手算：中心像素射线方向 (0,0,−1)，在上一帧相机里是 (−DIST·sinθ, 0, −DIST·cosθ)
    // → ndc.x = −P00·tanθ → 像素位移 = (P00·tanθ/2)·FW = f_px·tanθ ≈ 1.0000003333 px（往左）
    const expected = F_PX * Math.tan(theta);
    const shift = far.uv[0] * FW - PX;
    expect(shift).toBeLessThan(0);
    expect(Math.abs(Math.abs(shift) / expected - 1)).toBeLessThan(1e-6);
    expect(Math.abs(far.uv[1] * FH - PY)).toBeLessThan(1e-9);
    // 近分支（depthCross 取极大 → 走深度线性化）：同一像素结果一致
    const near = reproject([0, 0, -DIST], { prevViewRotProj, depthCross: 1e12 });
    expect(near.path).toBe('near');
    expect(Math.abs(far.uv[0] - near.uv[0]) * FW).toBeLessThan(1e-9);
    expect(Math.abs(far.uv[1] - near.uv[1]) * FH).toBeLessThan(1e-9);
  });

  it('③ 远景 + 纯平移（沿 x 移 1000 m）：像素位移 = f_px·Δx/DIST（视差），与 worldPos 的像素内偏移无关', () => {
    // 上一帧相机在原点，本帧沿相机 x 轴移到 (1000, 0, 0)（世界系取上一帧相机系）；平面仍正对
    const camDelta: [number, number, number] = [1000, 0, 0];
    // 本帧中心像素看到的平面点在 (1000, 0, −DIST)；纹素里的 worldPos 还带着采样点偏移 (+170, −90 m)
    const res = reproject([1000 + 170, -90, -DIST], { camDelta });
    expect(res.path).toBe('far');
    // 手算：v = worldPos − C_prev − ΔC = (170, −90, −DIST) → 视轴深度 DIST；
    // rel = (0,0,−DIST) + ΔC = (1000, 0, −DIST) → ndc.x = P00·1000/DIST
    // → 位移 = f_px·1000/DIST ≈ 1.6666667 px（上一帧里该点偏右）。旧实现直接投影 worldPos：
    // rel.x = 1170 → 1.95 px（偏 17%），y 偏 −90 m = −0.15 px。
    const expected = (F_PX * 1000) / DIST;
    const shift = res.uv[0] * FW - PX;
    expect(shift).toBeGreaterThan(0);
    expect(Math.abs(shift / expected - 1)).toBeLessThan(1e-6);
    expect(Math.abs(res.uv[1] * FH - PY)).toBeLessThan(1e-9);
  });
});

// ── T1-8a（基础口径）────────────────────────────────────────────────────────

describe('T1-8a taaClipBlendReference：reset / 不动点 / 盒外裁剪 / 运动放宽盒', () => {
  const gray = (v: number): number[] => [v, v, v];
  const flat = (v: number): number[][] => Array.from({ length: 9 }, () => gray(v));
  const settings = {
    historyMaxWeight: 255, movingMaxWeight: 19, motionResetPx: 8,
    boxStill: 3, boxMove: 1.25, historyValid: true,
  };

  it('historyValid = false → out = cur、权重 1（逐位；与 reset 同路径）', () => {
    const cur = [0.31, 0.72, 0.07];
    const res = taaClipBlendReference(cur, flat(0.5), gray(0.9), 9, 0, { ...settings, historyValid: false });
    expect(res.out[0]).toBe(cur[0]);
    expect(res.out[1]).toBe(cur[1]);
    expect(res.out[2]).toBe(cur[2]);
    expect(res.weight).toBe(1);
  });

  it('常量输入不动点：out = 输入自身、权重 = 10（min(9, 255)·clamp(2, 0.5, 1) + 1）', () => {
    const res = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 9, 0, settings);
    expect(res.out[0]).toBe(0.5);
    expect(res.out[1]).toBe(0.5);
    expect(res.out[2]).toBe(0.5);
    expect(res.weight).toBe(10);
  });

  it('历史在盒外 → 裁回盒边：输出只被抬到盒边、权重按 out0 减半', () => {
    // 盒分两个口径（第 7 轮）：接受判定 boxOut = 0.8 / boxHalf（σ = 0 → 下限 1.5/255）≈ 136 →
    // kept = 9·clamp(2 − 136, 0.5, 1) = 4.5 → weight = 5.5；裁剪位置用紧盒 extTight = 1e-4 →
    // 历史裁到 ≈ 0.2001 → 输出只抬到紧盒边（≈ 0.2 + 1e-4·4.5/5.5），残色不可见。
    const res = taaClipBlendReference(gray(0.2), flat(0.2), gray(1), 9, 0, settings);
    expect(res.weight).toBeCloseTo(5.5, 12);
    expect(res.out[0]).toBeGreaterThanOrEqual(0.2);
    expect(res.out[0]).toBeLessThan(0.201); // 只抬到紧盒边
    expect(res.out[1]).toBe(res.out[0]);
    expect(res.out[2]).toBe(res.out[0]);
  });

  it('运动放宽盒：同一历史在静止盒外、运动盒内 → 运动时保留更多历史（权重更大）', () => {
    // 5 个 0.2 + 4 个 0.4 → mean ≈ 0.2889、σ ≈ 0.0994；hist 0.5 → dY ≈ 0.2111
    const samples = [...Array.from({ length: 5 }, () => gray(0.2)), ...Array.from({ length: 4 }, () => gray(0.4))];
    const still = taaClipBlendReference(gray(0.3), samples, gray(0.5), 9, 0, settings);
    const move = taaClipBlendReference(gray(0.3), samples, gray(0.5), 9, 1, settings);
    // 静止：3σ ≈ 0.298 > dY → 盒内（kept = 9，权重 10）；运动：1.25σ ≈ 0.124 < dY → kept 减半
    expect(still.weight).toBeGreaterThan(move.weight);
    expect(still.weight).toBeCloseTo(10, 12);
    expect(move.weight).toBeCloseTo(5.5, 12);
  });
});

// ── T1-8b（静止 / 运动两档上限 + 运动重置；运动上限固定不放宽）─────────────────

describe('T1-8b taaClipBlendReference：静止 / 运动两档上限 + 大幅位移整帧丢弃', () => {
  const gray = (v: number): number[] => [v, v, v];
  const flat = (v: number): number[][] => Array.from({ length: 9 }, () => gray(v));
  const settings = {
    historyMaxWeight: 255, movingMaxWeight: 19, motionResetPx: 8,
    boxStill: 3, boxMove: 1.25, historyValid: true,
  };

  it('运动像素上限 19：motionPx = 1 时 weight ≤ 20；静止 motionPx = 0 时可达 256', () => {
    // 常量输入 → 盒内（outside = 0）、亮度差 0（新内容抑制不触发）→ 权重 = min(histWeight, 上限) + 1。
    // 运动上限固定 19、不放宽（第 4 轮曾按「历史与邻域自洽」放宽到 255，已撤：运动中历史
    // 每帧被重投影重采样，稳态细节 ≈ 1/(W+1)，拉长历史 = 糊掉运动清晰度）。
    const move = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 1, settings);
    expect(move.weight).toBeCloseTo(20, 12);
    expect(move.out[0]).toBeCloseTo(0.5, 12);
    const still = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 0, settings);
    expect(still.weight).toBeCloseTo(256, 12);
  });

  it('motionPx = 9 > motionResetPx = 8 → 输出 = cur、weight = 1（历史整帧丢弃）', () => {
    const cur = [0.3, 0.3, 0.3];
    const res = taaClipBlendReference(cur, flat(0.5), gray(0.9), 255, 9, settings);
    expect(res.out[0]).toBe(cur[0]);
    expect(res.out[1]).toBe(cur[1]);
    expect(res.out[2]).toBe(cur[2]);
    expect(res.weight).toBe(1);
    // 边界：motionPx = 8 仍可用历史（判据是 ≤ 8）；常量输入不触发新内容抑制 → 运动上限 19
    const edge = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 100, 8, settings);
    expect(edge.weight).toBeCloseTo(20, 12);
  });

  it('motionPx = 0.002（≤ 0.0025）走静止档，0.003 走运动档（motionPx·4 ≤ 0.01）', () => {
    const still = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 0.002, settings);
    expect(still.weight).toBeCloseTo(256, 12);
    const move = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 0.003, settings);
    expect(move.weight).toBeCloseTo(20, 12);
  });
});

// ── T1-8c（第 4 轮定稿：新内容抑制 + 内容年龄上限——新线 / 新瓦片不再被长历史压住）────────

describe('T1-8c taaClipBlendReference：新内容抑制 + 内容年龄上限', () => {
  const gray = (v: number): number[] => [v, v, v];
  const flat = (v: number): number[][] => Array.from({ length: 9 }, () => gray(v));
  /** 一条 1 px 宽的线穿过 3×3 邻域：3 个线色 + 6 个背景。 */
  const line = (): number[][] => [gray(1), gray(1), gray(1), ...flat(0).slice(0, 6)];
  const settings = {
    historyMaxWeight: 255, movingMaxWeight: 19, motionResetPx: 8,
    boxStill: 3, boxMove: 1.5, historyValid: true,
  };

  it('① 新线出现（历史 = 背景 256 帧、cur = 线色、静止）→ 抑制：weight = 20 而不是 256', () => {
    // 手算：rgbMin = 0、rgbMax = 1 → rangeC = 1 ≥ 1/16（启用）；历史 (0,0,0) 盒内（mean Y = 1/3、
    // σ = √2/3 → out0 ≈ 0.236）→ histC = 0 ≤ 0 + max(1%, 10%·跨度 = 0.1) → atExtreme；
    // curDiffY = |1 − 0| = 1 > max(0.02, 0.05·0) → suppress → 上限 min(255, 19) = 19
    // → 权重 = 19·clamp(2 − 0.236) + 1 = 20；输出 = (1 + 19·0)/20 = 0.05。
    // 不抑制时是 min(256, 255) + 1 = 256、输出 1/256 ≈ 0.004——新线要好几秒才显出来。
    const res = taaClipBlendReference(gray(1), line(), gray(0), 256, 0, settings);
    expect(res.weight).toBeCloseTo(20, 12);
    expect(res.out[0]).toBeCloseTo(0.05, 12);
    expect(res.out[0]).toBeGreaterThan(0.04);
    // 运动像素本来就在 19：结果相同
    const move = taaClipBlendReference(gray(1), line(), gray(0), 256, 1, settings);
    expect(move.weight).toBeCloseTo(20, 12);
  });

  it('② 已建立的线（历史 = 半覆盖 0.5，静止）→ 不抑制：weight 可达 256（cur 是线色也不抑制）', () => {
    // 历史 0.5 落在 [0, 1] 中间 → atExtreme 为假：亮度差 0.5 再大也不算新内容。
    const still = taaClipBlendReference(gray(1), line(), gray(0.5), 256, 0, settings);
    expect(still.weight).toBe(256);
    const move = taaClipBlendReference(gray(1), line(), gray(0.5), 256, 1, settings);
    expect(move.weight).toBeCloseTo(20, 12); // 运动档仍是固定 19
  });

  it('②b 被揭露的背景（物体移开：历史 = 物体色，静止）：邻域有纹理 → 抑制；纯色邻域不启用（盒裁剪已压回背景）', () => {
    // 邻域 3×0.3 + 3×0.45 + 3×0.6：rangeC = 0.3 ≥ 1/16 → 启用。历史 0.9 被盒裁剪压到盒边
    //（mean 0.45、σ ≈ 0.1225、3σ ≈ 0.367 → out0 ≈ 1.225，histC ≈ 0.817）→ 贴亮侧极值
    //（≥ 0.6 − max(1.8%, 0.03)）；curDiffY = |0.45 − 0.9| → suppress → 上限 19，
    // 再按裁剪乘 clamp(2 − 1.225)：19·0.775 + 1 ≈ 15.73（不抑制是 255·0.775 + 1 ≈ 198.7）。
    const textured = [
      ...Array.from({ length: 3 }, () => gray(0.3)),
      ...Array.from({ length: 3 }, () => gray(0.45)),
      ...Array.from({ length: 3 }, () => gray(0.6)),
    ];
    const res = taaClipBlendReference(gray(0.45), textured, gray(0.9), 300, 0, settings);
    expect(res.weight).toBeLessThan(20);
    expect(res.weight).toBeCloseTo(15.73, 2);
    // 纯色邻域（rangeC = 0 < 1/16）不启用：盒裁剪已把历史压到紧盒边（≈ 背景色），输出
    // ≈ 0.20010，只是权重保留（min(300, 255)·0.5 + 1 = 128.5）——残色不可见，不需要抑制。
    const flatBg = taaClipBlendReference(gray(0.2), flat(0.2), gray(0.9), 300, 0, settings);
    expect(flatBg.weight).toBeCloseTo(128.5, 12);
    expect(flatBg.out[0]).toBeCloseTo(0.2001, 4);
  });

  it('⑤ 低对比纹理不抑制：邻域跨度 0.03 < 1/16，历史 = 逐通道最小值、cur 亮 0.03 → 走静止上限 256', () => {
    // 9 个样本在 0.40–0.43：rangeC = 0.03 < 0.0625 → 不启用（第 6 轮真机：这类像素曾占 4.7%、
    // 被钉在 ≤ 19）。旧判据会命中：历史 0.40 = rgbMin → atExtreme，curDiffY = 0.03 > 0.02
    // → 权重 20。手算：mean ≈ 0.4139、σ ≈ 0.011 → out0 ≈ 0.421（盒内）→ kept = min(300, 255)·1。
    const lowContrast = [0.40, 0.41, 0.42, 0.43, 0.40, 0.41, 0.42, 0.43, 0.405].map(gray);
    const res = taaClipBlendReference(gray(0.43), lowContrast, gray(0.40), 300, 0, settings);
    expect(res.weight).toBe(256);
    expect(res.out[0]).toBeCloseTo(0.4001, 4);
  });

  it('⑥ 容差随跨度：高对比邻域（跨度 1）历史离下沿 5% → 抑制、15% → 不抑制；新线显出只抑制前 3 帧', () => {
    // tol = max(1%·(1 + |hist|), 10%·1) = 0.1：历史 0.05 ≤ 0 + 0.1 → atExtreme → 权重 20；
    // 历史 0.15 > 0.1 → 不抑制 → 256。
    expect(taaClipBlendReference(gray(1), line(), gray(0.05), 256, 0, settings).weight).toBeCloseTo(20, 12);
    expect(taaClipBlendReference(gray(1), line(), gray(0.15), 256, 0, settings).weight).toBe(256);
    // 新线显出的逐帧模拟（历史 = 上一帧输出）：0 → 0.05 → 0.0975 → 0.1426（> 10% 跨度）
    // → 权重 20 / 20 / 20 / 256：抑制到历史盖过跨度的 10% 为止。
    let hist = gray(0);
    const weights: number[] = [];
    for (let frame = 0; frame < 4; frame++) {
      const res = taaClipBlendReference(gray(1), line(), hist, 256, 0, settings);
      weights.push(res.weight);
      hist = res.out;
    }
    expect(weights.map((w) => Math.round(w))).toEqual([20, 20, 20, 256]);
  });

  it('③ 内容年龄上限：contentCap = 9 → 静止 weight ≤ 10；运动像素不低于 movingMax；缺省不限制', () => {
    const still = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 0, { ...settings, contentCap: 9 });
    expect(still.weight).toBeLessThanOrEqual(10);
    expect(still.weight).toBeCloseTo(10, 12);
    const move = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 1, { ...settings, contentCap: 9 });
    expect(move.weight).toBeCloseTo(20, 12);
    // 上限随内容年龄增长：taaContentAgeCap(10) ≈ 23.34 → 权重 ≈ 24.34
    const older = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 0, {
      ...settings, contentCap: taaContentAgeCap(10, 255),
    });
    expect(older.weight).toBeCloseTo(24.34, 2);
    const unlimited = taaClipBlendReference(gray(0.5), flat(0.5), gray(0.5), 1000, 0, settings);
    expect(unlimited.weight).toBeCloseTo(256, 12);
  });

  it('④ taaContentAgeCap：f = 0 → 9、f = 10 → ≈ 23.3、f = 40 → historyMaxWeight；负数 / NaN / ∞ → 9', () => {
    expect(TAA_CONTENT_AGE_FLOOR).toBe(9);
    expect(TAA_CONTENT_AGE_GROWTH).toBeCloseTo(1.1, 15);
    expect(taaContentAgeCap(0, 255)).toBe(9);
    expect(taaContentAgeCap(10, 255)).toBeCloseTo(23.3, 1);
    expect(taaContentAgeCap(10, 255)).toBeCloseTo(9 * 1.1 ** 10, 12);
    expect(taaContentAgeCap(40, 255)).toBe(255);
    expect(taaContentAgeCap(35, 300)).toBeCloseTo(9 * 1.1 ** 35, 12); // ≈ 252.9 < 300：未封顶
    expect(taaContentAgeCap(36, 300)).toBeCloseTo(9 * 1.1 ** 36, 12); // ≈ 278.2 < 300
    expect(taaContentAgeCap(-3, 255)).toBe(9);
    expect(taaContentAgeCap(Number.NaN, 255)).toBe(9);
    expect(taaContentAgeCap(Number.POSITIVE_INFINITY, 255)).toBe(9);
  });
});

// ── T1-8d（第 7 轮：盒半宽下限——平坦区的量化噪声不再触发历史拒绝）────────────────

describe('T1-8d taaClipBlendReference：接受判定用带下限的盒（max(1.5/255, 1%·|均值|)），裁剪位置用紧盒', () => {
  const gray = (v: number): number[] => [v, v, v];
  const settings = {
    historyMaxWeight: 255, movingMaxWeight: 19, motionResetPx: 8,
    boxStill: 3, boxMove: 1.5, historyValid: true,
  };
  /** 平坦邻域：0.4000 / 0.4020 交替 → mean ≈ 0.40089、σ ≈ 0.00099、3σ ≈ 0.00298 < 下限。 */
  const flatNoise = (): number[][] => [0.4, 0.402, 0.4, 0.402, 0.4, 0.402, 0.4, 0.402, 0.4].map(gray);

  it('TAA_BOX_MIN_HALF = 1.5/255 ≈ 0.00588235294（与 WGSL 常量同值）', () => {
    expect(TAA_BOX_MIN_HALF).toBeCloseTo(0.00588235294, 11);
  });

  it('① 平坦邻域 + 历史 0.4030 / 0.4050（离均值 < 1.5/255）→ 不拒绝：weight = 256，out 介于 cur 与历史之间', () => {
    // 手算：判定半宽 boxHalf = max(3σ ≈ 0.00298, 1.5/255 ≈ 0.00588, 1%·0.40089 ≈ 0.00401) = 0.00588。
    // 历史 0.4030：boxOut = 0.00211 / 0.00588 = 0.359；历史 0.4050：boxOut = 0.00411 / 0.00588 = 0.699；
    // 都 ≤ 1 → 不拒绝 → kept = min(300, 255)·1 → weight 256。
    // 判定在盒内 → 历史原样参与混合（0.4050 虽超出紧盒 3σ：boxOutTight 1.379，但判定不拒绝就不裁）：
    // out = (0.402 + 255·hist)/256 → 0.402996 / 0.404988。旧判据（半宽只有 3σ）下历史 0.4050 →
    // 被拒绝、权重 159（真机 kept<20 的成因）。
    for (const [hist, want] of [[0.4030, 0.4029961], [0.4050, 0.4049883]] as const) {
      const res = taaClipBlendReference(gray(0.402), flatNoise(), gray(hist), 300, 0, settings);
      expect(res.weight, `hist ${hist}`).toBe(256);
      expect(res.out[0], `hist ${hist}`).toBeCloseTo(want, 6);
      expect(res.out[0], `hist ${hist} 介于 cur 与历史之间`).toBeGreaterThan(0.402);
      expect(res.out[0]).toBeLessThan(hist);
    }
  });

  it('② 平坦邻域 + 历史 0.46（离均值 ≈ 15/255，远超下限）→ 仍被拒绝：weight = 128.5，输出回到紧盒边', () => {
    // 判定 boxOut = 0.05911 / 0.00588 = 10.05 → kept = 255·clamp(2 − 10.05, 0.5, 1) = 127.5 → weight 128.5；
    // 裁剪 boxOutTight = 0.05911 / 0.00298 = 19.8 → 压到紧盒边 0.40089 + 0.00298 = 0.40387；
    // out = (0.402 + 127.5·0.40387)/128.5 ≈ 0.40386（若裁到带下限的盒边会是 0.4067：高 1.5 级的淡影）。
    const res = taaClipBlendReference(gray(0.402), flatNoise(), gray(0.46), 300, 0, settings);
    expect(res.weight).toBeCloseTo(128.5, 12);
    expect(res.out[0]).toBeCloseTo(0.403856, 6);
    expect(res.out[0]).toBeLessThan(3.608 / 9 + 3 * 0.0009938079899891976); // 不超过紧盒边（均值 + 3σ）
    expect(res.out[0]).toBeLessThan(0.46); // 明显低于历史
  });
});

// ── taaMeanWeight（S5 用；这里钉住两个可手算的锚点）──────────────────────────

describe('taaMeanWeight：ratio → 0 时 9 个样本权重全 1；随 ratio 严格下降', () => {
  it('ratio → 0 → 9；单调下降', () => {
    expect(taaMeanWeight(1e-9)).toBeCloseTo(9, 6);
    const w1 = taaMeanWeight(1);
    const w2 = taaMeanWeight(2);
    const w4 = taaMeanWeight(4);
    expect(w1).toBeGreaterThan(w2);
    expect(w2).toBeGreaterThan(w4);
    expect(w4).toBeGreaterThan(0);
  });
});

// ── T1-8 TaaController：状态机 / 快照 / 288 B 打包（施工顺序第 2 步）───────────

describe('T1-8 TaaController：缺省值、抖动相位、prev/cur 快照与 UBO 打包', () => {
  const f = (v: number): number => Math.fround(v);
  const at = (byteOffset: number): number => byteOffset >> 2;

  it('缺省设置：关闭、jitterSpread 1、盒宽 3 / 1.5、静止累积 255、运动累积 19、settleFrames 16', () => {
    const taa = new TaaController();
    expect(taa.enabled).toBe(false);
    expect(taa.jitterSpread).toBe(1);
    expect(taa.boxStill).toBe(3);
    expect(taa.boxMove).toBe(1.5);
    expect(taa.historyMaxWeight).toBe(255);
    expect(taa.movingMaxWeight).toBe(19);
    expect(taa.neighborhood).toBe('3x3');
    expect(taa.sharpen).toBe(0);
    expect(taa.settleFrames).toBe(16);
    expect(taa.debug).toBe(0);
    expect(taa.upscale).toBe(false);
    expect(taa.frame).toBe(0);
    expect(taa.needsMoreFrames()).toBe(false); // enabled = false
  });

  it('首帧：jitter = 相 0、ΔC = 0、prev = 当前相机、blend.y = 1', () => {
    const taa = new TaaController();
    taa.enabled = true;
    const cam = cameraAt(POSES[0]);
    const j = taa.beginFrame(cam, W, H);
    expect(j).toEqual({ x: taaJitter(0, 1).x, y: taaJitter(0, 1).y, viewportWidth: W, viewportHeight: H });
    const p = taa.packParams();
    expect(p[at(TAA_PARAMS_OFFSETS.blend) + 1]).toBe(1);
    // 首帧 prev = cur：相机位移为 0、prevViewRotProj = 本帧未抖动 Proj×R
    const ref = buildCameraRtcTail(cam);
    for (let i = 0; i < 16; i++) expect(p[at(TAA_PARAMS_OFFSETS.prevViewRotProj) + i]).toBe(ref.viewRotProjMatrix[i]);
    expect(p[at(TAA_PARAMS_OFFSETS.camDelta)]).toBe(0);
    expect(p[at(TAA_PARAMS_OFFSETS.prevCamHi)]).toBe(f(cam.position.x));
    expect(p[at(TAA_PARAMS_OFFSETS.prevCamLo)]).toBe(f(cam.position.x - f(cam.position.x)));
    expect(p[at(TAA_PARAMS_OFFSETS.viewport)]).toBe(W);
    expect(p[at(TAA_PARAMS_OFFSETS.viewport) + 1]).toBe(H);
    expect(p[at(TAA_PARAMS_OFFSETS.viewport) + 2]).toBe(f(1 / W));
    expect(p[at(TAA_PARAMS_OFFSETS.viewport) + 3]).toBe(f(1 / H));
    expect(taa.stats.resetCount).toBe(1);
    taa.endFrame();
    expect(taa.frame).toBe(1);
  });

  it('第 2 帧：prev = 上一帧相机、curViewRotT = R_curᵀ、camDelta = ΔC（f64 相减再 f32）', () => {
    const taa = new TaaController();
    taa.enabled = true;
    const a = cameraAt(POSES[0]);
    const viewA = Float32Array.from(a.viewMatrix.values);
    const projA = Float32Array.from(a.projectionMatrix.values);
    const posA = { x: a.position.x, y: a.position.y, z: a.position.z };
    taa.beginFrame(a, W, H);
    taa.packParams();
    taa.endFrame();

    const b = cameraAt(POSES[1]);
    taa.beginFrame(b, W, H);
    const p = taa.packParams();
    const refA = buildCameraRtcTail({
      viewMatrix: { values: viewA }, projectionMatrix: { values: projA }, position: posA,
    });
    for (let i = 0; i < 16; i++) expect(p[at(TAA_PARAMS_OFFSETS.prevViewRotProj) + i]).toBe(refA.viewRotProjMatrix[i]);
    // R_curᵀ（列主序 out[c*4+r] = view[r*4+c]），第 4 行 / 列 = 0,0,0,1
    const vb = b.viewMatrix.values;
    for (let c = 0; c < 3; c++) {
      for (let r = 0; r < 3; r++) {
        expect(p[at(TAA_PARAMS_OFFSETS.curViewRotT) + c * 4 + r]).toBe(vb[r * 4 + c]);
      }
      expect(p[at(TAA_PARAMS_OFFSETS.curViewRotT) + c * 4 + 3]).toBe(0);
      expect(p[at(TAA_PARAMS_OFFSETS.curViewRotT) + 12 + c]).toBe(0);
    }
    expect(p[at(TAA_PARAMS_OFFSETS.curViewRotT) + 15]).toBe(1);
    expect(p[at(TAA_PARAMS_OFFSETS.camDelta)]).toBe(f(b.position.x - a.position.x));
    expect(p[at(TAA_PARAMS_OFFSETS.camDelta) + 1]).toBe(f(b.position.y - a.position.y));
    expect(p[at(TAA_PARAMS_OFFSETS.camDelta) + 2]).toBe(f(b.position.z - a.position.z));
    expect(p[at(TAA_PARAMS_OFFSETS.projParams)]).toBe(b.projectionMatrix.values[0]);
    expect(p[at(TAA_PARAMS_OFFSETS.projParams) + 3]).toBe(b.projectionMatrix.values[14]);
    expect(p[at(TAA_PARAMS_OFFSETS.blend)]).toBe(0); // blend.x 保留槽位恒 0（原 feedback 已移除）
    expect(p[at(TAA_PARAMS_OFFSETS.blend) + 1]).toBe(0); // 第 2 帧不 reset
    expect(p[at(TAA_PARAMS_OFFSETS.blend) + 2]).toBe(f(3));
    expect(p[at(TAA_PARAMS_OFFSETS.blend) + 3]).toBe(f(1.5));
    const near = b.projectionMatrix.values[14] / b.projectionMatrix.values[10];
    expect(p[at(TAA_PARAMS_OFFSETS.misc)]).toBe(f(taaDepthCross(near)));
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 1]).toBe(0);
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(255)); // historyMaxWeight 缺省
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 3]).toBe(0);
    expect(p[at(TAA_PARAMS_OFFSETS.debugView)]).toBe(0);
    expect(taa.stats.framesSinceInvalidation).toBe(0); // 相机指纹变化
  });
});

// ── T1-9 参数夹取 / reset 触发 / needsMoreFrames ──────────────────────────────

describe('T1-9 TaaController：写 UBO 前夹取、reset 触发条件、收敛帧判据', () => {
  const f = (v: number): number => Math.fround(v);
  const at = (byteOffset: number): number => byteOffset >> 2;
  const fresh = (): TaaController => {
    const taa = new TaaController();
    taa.enabled = true;
    return taa;
  };

  it('非法 / 越界 / 未知枚举 → 缺省或边界（不抛）；jitterSpread 夹到 [0,1]', () => {
    const taa = fresh();
    taa.jitterSpread = -5;
    taa.boxStill = 99;
    taa.boxMove = 0;
    taa.sharpen = Number.NaN;
    taa.neighborhood = 'bogus' as never;
    taa.debug = 9 as never;
    taa.settleFrames = -3;
    taa.beginFrame(cameraAt(POSES[0]), W, H);
    const p = taa.packParams();
    expect(p[at(TAA_PARAMS_OFFSETS.blend)]).toBe(0); // blend.x 只保留槽位，恒 0（feedback 已移除）
    expect(p[at(TAA_PARAMS_OFFSETS.blend) + 2]).toBe(f(8));
    expect(p[at(TAA_PARAMS_OFFSETS.blend) + 3]).toBe(f(1));
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 1]).toBe(0);
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(255)); // historyMaxWeight 缺省
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 3]).toBe(0);
    expect(p[at(TAA_PARAMS_OFFSETS.debugView)]).toBe(0); // debug 9 非法 → 0
    // jitterSpread −5 夹到 0（不是回缺省 1）→ 抖动精确 (0, 0)
    expect(p[at(TAA_PARAMS_OFFSETS.jitter)]).toBe(0);
    expect(p[at(TAA_PARAMS_OFFSETS.jitter) + 1]).toBe(0);
    expect(taa.needsMoreFrames()).toBe(false); // settleFrames −3 → 0
  });

  it('边界值：jitterSpread 0.5 = 半幅；debug 1–4 透传（debugView.x），0 / 非法值归 0', () => {
    const taa = fresh();
    taa.jitterSpread = 0.5;
    taa.debug = 2;
    const cam = cameraAt(POSES[0]);
    const j = taa.beginFrame(cam, W, H);
    expect(j.x).toBe(taaJitter(0, 0.5).x);
    expect(j.y).toBe(taaJitter(0, 0.5).y);
    const p = taa.packParams();
    // debug 不再占 misc.z（该槽 = historyMaxWeight），改落 debugView.x
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(255));
    expect(p[at(TAA_PARAMS_OFFSETS.debugView)]).toBe(2);
    // 第 4 轮新增调试视图 3（位移 × 40 + 运动分类）/ 4（历史累积权重）：同样原样透传。
    const dbgAt = (): number => taa.packParams()[at(TAA_PARAMS_OFFSETS.debugView)];
    for (const d of [1, 2, 3, 4] as const) {
      taa.debug = d;
      expect(dbgAt(), `debug ${d}`).toBe(d);
    }
    taa.debug = 0;
    expect(dbgAt()).toBe(0);
    taa.debug = 7 as never; // 落在 0–4 之外 → 归 0（不是取模，也不是夹到 4）
    expect(dbgAt()).toBe(0);
  });

  it('historyMaxWeight：缺省 255、夹到 [9, 4096]、写 misc.z（历史权重上限）', () => {
    const taa = fresh();
    taa.beginFrame(cameraAt(POSES[0]), W, H);
    const p = taa.packParams();
    expect(p[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(255));
    taa.historyMaxWeight = 5; // 低于下限 → 9
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(9));
    taa.historyMaxWeight = 100000; // 高于上限 → 4096
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(4096));
    taa.historyMaxWeight = Number.NaN; // 非有限 → 缺省 255
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(255));
    taa.historyMaxWeight = 300;
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.misc) + 2]).toBe(f(300));
  });

  it('movingMaxWeight：缺省 19、夹到 [9, 64]、写 movingLimits.x（UBO @272）', () => {
    const taa = fresh();
    expect(TAA_PARAMS_OFFSETS.movingLimits).toBe(272); // 16 B 对齐追加在 debugView @256 之后
    taa.beginFrame(cameraAt(POSES[0]), W, H);
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits)]).toBe(f(19));
    taa.movingMaxWeight = 1; // 低于下限 → 9
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits)]).toBe(f(9));
    taa.movingMaxWeight = 1000; // 高于上限 → 64
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits)]).toBe(f(64));
    taa.movingMaxWeight = Number.NaN; // 非有限 → 缺省 19
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits)]).toBe(f(19));
    taa.movingMaxWeight = 40;
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits)]).toBe(f(40));
  });

  it('reset 触发：手动 reset / 关→开 / 尺寸变化 → 下一帧 blend.y = 1；否则 0', () => {
    const taa = fresh();
    const cam = cameraAt(POSES[0]);
    const resetBit = (): number => taa.packParams()[at(TAA_PARAMS_OFFSETS.blend) + 1];
    taa.beginFrame(cam, W, H);
    expect(resetBit()).toBe(1); // 首帧
    taa.endFrame();

    taa.beginFrame(cam, W, H);
    expect(resetBit()).toBe(0); // 稳定帧
    taa.endFrame();

    taa.reset();
    taa.beginFrame(cam, W, H);
    expect(resetBit()).toBe(1); // 手动 reset
    taa.endFrame();

    taa.enabled = false;
    taa.enabled = true;
    taa.beginFrame(cam, W, H);
    expect(resetBit()).toBe(1); // 关 → 开
    taa.endFrame();

    taa.beginFrame(cam, W + 2, H);
    expect(resetBit()).toBe(1); // RT 尺寸变化
  });

  it('needsMoreFrames：settleFrames 2 → 1 帧后 true、2 帧后 false；相机移动回 true；关闭恒 false', () => {
    const taa = fresh();
    taa.settleFrames = 2;
    const cam = cameraAt(POSES[0]);
    taa.beginFrame(cam, W, H);
    taa.endFrame();
    expect(taa.needsMoreFrames()).toBe(true); // framesSinceInvalidation = 1
    taa.beginFrame(cam, W, H);
    taa.endFrame();
    expect(taa.needsMoreFrames()).toBe(false); // = 2
    // 相机指纹变化 → 收敛计数清零（靠逐像素拒绝，不整幅 reset）
    cam.position.x += 1e-5;
    taa.beginFrame(cam, W, H);
    expect(taa.stats.framesSinceInvalidation).toBe(0);
    taa.endFrame();
    expect(taa.needsMoreFrames()).toBe(true);
    taa.enabled = false;
    expect(taa.needsMoreFrames()).toBe(false);
  });
});

// ── T1-10 内容年龄：notifyContentChange → movingLimits.y = 9 × 1.1^age ──────────

describe('T1-10 TaaController：内容年龄上限写 movingLimits.y（UBO 索引 69）', () => {
  const at = (byteOffset: number): number => byteOffset >> 2;
  const capAt = (taa: TaaController): number =>
    taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits) + 1];

  it('notifyContentChange() 后第一帧 = 9，之后每帧 ×1.1、夹到 historyMaxWeight；stats.contentAge 递增', () => {
    expect(at(TAA_PARAMS_OFFSETS.movingLimits) + 1).toBe(69);
    const taa = new TaaController();
    taa.enabled = true;
    const cam = cameraAt(POSES[0]);
    taa.beginFrame(cam, W, H);
    taa.notifyContentChange(); // Scene 的内容版本钩子：beginFrame 之后、packParams 之前
    expect(capAt(taa)).toBe(9);
    expect(taa.stats.contentAge).toBe(0);
    taa.endFrame();

    taa.beginFrame(cam, W, H);
    expect(capAt(taa)).toBeCloseTo(9.9, 5);
    expect(taa.stats.contentAge).toBe(1);
    taa.endFrame();

    let framesToMax = -1;
    for (let age = 2; age <= 40; age++) {
      taa.beginFrame(cam, W, H);
      expect(capAt(taa), `age ${age}`).toBe(Math.fround(Math.min(255, 9 * 1.1 ** age)));
      if (framesToMax < 0 && capAt(taa) === 255) framesToMax = age;
      taa.endFrame();
    }
    // 9 × 1.1^36 ≈ 278 ≥ 255；9 × 1.1^35 ≈ 252.9 < 255 → 第 36 帧回到上限（≈ 0.6 秒 @60fps）
    expect(framesToMax).toBe(36);
    expect(taa.stats.contentAge).toBe(40);

    // 再通知一次 → 回到 9
    taa.beginFrame(cam, W, H);
    taa.notifyContentChange();
    expect(capAt(taa)).toBe(9);
    expect(taa.stats.contentAge).toBe(0);
    taa.endFrame();
  });

  it('historyMaxWeight 封顶（设 100 → 上限最高 100）；movingLimits.x 不受内容年龄影响', () => {
    const taa = new TaaController();
    taa.enabled = true;
    taa.historyMaxWeight = 100;
    const cam = cameraAt(POSES[0]);
    for (let i = 0; i < 40; i++) {
      taa.beginFrame(cam, W, H);
      taa.endFrame();
    }
    taa.beginFrame(cam, W, H);
    expect(capAt(taa)).toBe(100);
    expect(taa.packParams()[at(TAA_PARAMS_OFFSETS.movingLimits)]).toBe(19);
    taa.endFrame();
  });

  it('TAA 刚开启的收敛不受内容年龄上限约束：盒内静止像素的历史权重逐帧 = min(帧号 + 1, 256)', () => {
    // Scene 的首个 TAA 帧通知一次（_taaContentVersion 初值 -1）；之后第 n 帧上限 = 9 × 1.1^n，
    // 而从零累积的第 n 帧权重 ≤ n + 1，且 9 × 1.1^n ≥ n + 1 对一切 n ≥ 0 成立
    //（n ≈ 1.6 处差最小 ≈ 7.9，之后单调扩大）→ 上限从不生效，收敛逐帧同「没有上限」。
    const taa = new TaaController();
    taa.enabled = true;
    const cam = cameraAt(POSES[0]);
    let weight = 1; // reset 帧：kept = 0 → 写进历史的 alpha = 1
    for (let n = 0; n <= 60; n++) {
      taa.beginFrame(cam, W, H);
      if (n === 0) taa.notifyContentChange();
      const cap = capAt(taa);
      if (n > 0) weight = Math.min(weight, cap) + 1; // 盒内（boxOut = 0）：kept = min(w, cap)
      expect(weight, `第 ${n} 帧`).toBe(Math.min(n + 1, 256));
      taa.endFrame();
    }
  });

  it('公开 API：src/index.ts 的 taaMath 导出清单含 TAA_CONTENT_AGE_FLOOR / TAA_CONTENT_AGE_GROWTH / taaContentAgeCap / TAA_BOX_MIN_HALF', () => {
    const src = readFileSync(new URL('../../src/index.ts', import.meta.url), 'utf8');
    const block = /export \{[^}]*taaClipBlendReference[^}]*\} from '\.\/scene\/taaMath';/.exec(src);
    expect(block, 'index.ts 应有 taaMath 的值导出块').not.toBeNull();
    for (const name of ['TAA_CONTENT_AGE_FLOOR', 'TAA_CONTENT_AGE_GROWTH', 'taaContentAgeCap', 'TAA_BOX_MIN_HALF']) {
      expect(block![0], `导出清单缺 ${name}`).toContain(name);
    }
  });
});

