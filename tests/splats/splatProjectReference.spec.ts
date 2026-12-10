import { describe, it, expect } from 'vitest';
import {
  projectSplatReference,
  type SplatProjectionInput,
} from '../../src/splats/SplatProjectReference';
import {
  decodeNdc,
  decodeDepth20,
  decodeExtRgb,
  decodeLogScale12,
} from '../../src/splats/SplatWords';
import { splatSortKey, splatInvalidKey } from '../../src/splats/SplatSortKeys';
import { SPLAT_DEFAULT_PARAMS } from '../../src/splats/SplatParams';
import type { SplatShDegree } from '../../src/splats/SplatData';

// 用例与期望值出自任务简报 task-9-brief.md。简报有四处笔误，按设计稿 §4.5 + Radix 参考实现
// 订正（逐条推导见 task-9-report.txt）：
// 1. 相机投影矩阵：简报写作「列主序 [1,0,0,0, 0,1,0,0, 0,0,1,0.1, 0,0,-1,0]」——按列主序
//    标准乘法（clip = M·v，M[r][c] = m[c*4+r]）算得 clip.w = 0.1·z，正前方 z<0 时 w<0，
//    clipXY 剔除判据 |clip.x| > clipXY·w 对一切点成立 → 全部剔除，与用例自相矛盾。它是
//    行主序写法（且 z 行符号偏移反了）的笔误。此处按引擎 WebGPU 深度约定（近面 → NDC z = 0）
//    取列主序 [1,0,0,0, 0,1,0,0, 0,0,-1,-1, 0,0,-0.1,0]，即 clip = (x, y, −z−0.1, −z)。
// 2. w3 低 8 位不透明度：简报期望 47，复核为正确——低通补偿 α' = α·√(det₀/det)
//    （Radix projections.tsl.ts:407-409、设计稿 §4.5 第 4 步）。本例 det₀ = 0.0625、
//    det = 0.3025，0.8·√(0.0625/0.3025) = 0.8·0.454545 = 0.363636 → ×128 = 46.55 → 47。
// 3. 球谐夹具 sh 数组：简报 [0,1,0,0,0,0,0,0,0] 把系数放在系数 0 的 g，配 basis[0] =
//    −0.4886025·y（在 ±z 方向恒为 0，期望值不可能成立）；测试标题与期望值要的是 z 依赖项
//    basis[1] = 0.4886025·z → 系数应放系数 1 的 g，即 [0,0,0, 0,1,0, 0,0,0]。
// 4. 镜像用例缺 offset：a = diag(1,1,−1) 同时变换位置（p_rel = A·p + offsetM），数据点
//    (0,0,−10) 落到 (0,0,+10) 相机背后被剔除。补 offsetM = [0,0,−20] 把 p_rel 送回
//    (0,0,−10)，方向 −normalize(p_rel) = (0,0,1) 不变，镜像变号的断言意图不变。
// 5. 球谐方向约定按裁定 R22/R23（2026-12-10）：dir = normalize(ainv·normalize(p_rel))，即
//    相机→高斯（Radix/INRIA 口径）；世界→数据坐标系用 A⁻¹（方向向量不用转置逆，那是法线的）。
//    输入字段随之由 ainvT 改名 ainv；旋转用例专门区分 ainv 与 (ainv)ᵀ（镜像矩阵区分不了）。
const ID4: readonly number[] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
// 列主序 WebGPU 无限远透视（near 0.1）：clip = (x, y, −z−0.1, −z)，fx = fy = 0.5·1000·1 = 500 px
const PROJ: readonly number[] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, -1, 0, 0, -0.1, 0];
const ID3: readonly number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const ORIGIN: readonly [number, number, number] = [0, 0, 0];

interface SplatFixture {
  pos: number[];
  scale: number[];
  opacity: number;
  rgb: number[];
}

interface Over {
  shRest?: ArrayLike<number> | null;
  shDegree?: SplatShDegree;
  a?: readonly number[];
  ainv?: readonly number[];
  offsetM?: readonly [number, number, number];
  blurAmount?: number;
}

const splat = (over: Partial<SplatFixture> = {}): SplatFixture => ({
  pos: [0, 0, -10],
  scale: [0.01, 0.01, 0.01],
  opacity: 0.8,
  rgb: [1, 0, 0],
  ...over,
});

// makeInput：把 pos / scale / opacity / rgb 写进 16 字段 statics（四元数取单位），其余取简报默认
const makeInput = (s: SplatFixture, over: Over = {}): SplatProjectionInput => {
  const statics = new Float32Array(16);
  statics[0] = s.pos[0];
  statics[1] = s.pos[1];
  statics[2] = s.pos[2];
  statics[3] = s.opacity;
  statics[4] = s.scale[0];
  statics[5] = s.scale[1];
  statics[6] = s.scale[2];
  statics[8] = 0;
  statics[9] = 0;
  statics[10] = 0;
  statics[11] = 1;
  statics[12] = s.rgb[0];
  statics[13] = s.rgb[1];
  statics[14] = s.rgb[2];
  return {
    statics,
    shRest: over.shRest ?? null,
    shDegree: over.shDegree ?? 0,
    a: over.a ?? ID3,
    ainv: over.ainv ?? ID3,
    offsetM: over.offsetM ?? ORIGIN,
    view: ID4,
    proj: PROJ,
    viewRotProj: PROJ,
    viewport: [1000, 1000],
    params: over.blurAmount === undefined
      ? SPLAT_DEFAULT_PARAMS
      : { ...SPLAT_DEFAULT_PARAMS, blurAmount: over.blurAmount },
  };
};

describe('投影参考实现', () => {
  it('正前方 10 米的各向同性高斯：中心在屏幕正中、深度精确、径向排序键、圆形椭圆', () => {
    const r = projectSplatReference(makeInput(splat()));
    expect(r.words).not.toBeNull();
    const { w0, w1, w2, w3 } = r.words!;
    expect(decodeNdc(w0).map((v) => Math.abs(v) < 6.2e-5)).toEqual([true, true]);
    expect(decodeDepth20(w1 & 0xfffff)).toBe(10);
    expect((w1 >>> 20) & 0xfff).toBe(0); // angle12 = 0
    expect(w2).toBe(0x780000ff); // encodeExtRgb(1, 0, 0)：幅值在低 24 位
    // 低通补偿后 0.8·√(0.0625/0.3025) = 0.363636 → 47/128（见文件头注 2）
    expect(w3 & 0xff).toBe(47);
    expect(decodeLogScale12((w3 >>> 8) & 0xfff)).toBeCloseTo(Math.sqrt(8 * 0.55), 2);
    expect([r.distance, r.key]).toEqual([10, splatSortKey(10, 24)]);
  });
  it('相机背后 / 不透明度低于 minAlpha / 远在屏幕外 → 无投影字、无效键', () => {
    for (const s of [splat({ pos: [0, 0, 10] }), splat({ opacity: 0.001 }), splat({ pos: [1000, 0, -10] })]) {
      const r = projectSplatReference(makeInput(s));
      expect(r.words).toBeNull();
      expect(r.key).toBe(splatInvalidKey(24));
    }
  });
  it('关闭低通（blurAmount = 0）时尺度翻倍 → 椭圆半径翻倍', () => {
    const sx = (s: number) => {
      const r = projectSplatReference(makeInput(splat({ scale: [s, s, s] }), { blurAmount: 0 }));
      return decodeLogScale12((r.words!.w3 >>> 8) & 0xfff);
    };
    expect(sx(0.02) / sx(0.01)).toBeCloseTo(2, 1);
  });
  it('球谐方向 = 相机→高斯 normalize(p_rel)，经 ainv 回数据系；镜像变号；旋转用例区分 ainv 与其转置', () => {
    const sh = [0, 0, 0, 0, 1, 0, 0, 0, 0]; // 系数 1 的 g（basis[1] = 0.4886025·z，见文件头注 3）
    // 正前方：dir_world = (0,0,−1)（相机→高斯），dir_obj 同号 → basis[1] = −0.4886025（R22 翻符号）
    const fwd = projectSplatReference(makeInput(splat({ rgb: [0.5, 0.5, 0.5] }), { shRest: sh, shDegree: 1 }));
    expect(decodeExtRgb(fwd.words!.w2)[1]).toBeCloseTo(0.5 - 0.4886025, 2);
    // 镜像（A = diag(1,1,−1)，对称）：dir_obj = ainv·(0,0,−1) = (0,0,+1) → basis[1] = +0.4886025
    const mirror = projectSplatReference(makeInput(splat({ rgb: [0.5, 0.5, 0.5] }), {
      shRest: sh,
      shDegree: 1,
      a: [1, 0, 0, 0, 1, 0, 0, 0, -1],
      ainv: [1, 0, 0, 0, 1, 0, 0, 0, -1],
      offsetM: [0, 0, -20], // 见文件头注 4：抵消 A 对位置的镜像，把 p_rel 送回 (0,0,−10)
    }));
    expect(decodeExtRgb(mirror.words!.w2)[1]).toBeCloseTo(0.5 + 0.4886025, 2);
    // 绕 z +90° 旋转（A 非对称）：镜像区分不了 ainv 与 (ainv)ᵀ，旋转可以。offsetM = [5,−5,0]
    // 抵消 A 对位置的旋转，使 p_rel = (5,0,−5) → dir_world = (1/√2, 0, −1/√2)
    // → dir_obj = ainv·dir_world = (0, −1/√2, −1/√2)：basis[0] = +0.34549、basis[1] = −0.34549。
    // 用错成 (ainv)ᵀ 则 dir_obj = (0, +1/√2, −1/√2)，r ≈ 0.1545（反向），故本断言能区分两者。
    const rot = projectSplatReference(makeInput(splat({ pos: [5, 0, -5], rgb: [0.5, 0.5, 0.5] }), {
      shRest: [1, 0, 0, 0, 1, 0, 0, 0, 0], // 系数 0 的 r = 1、系数 1 的 g = 1
      shDegree: 1,
      a: [0, -1, 0, 1, 0, 0, 0, 0, 1],
      ainv: [0, 1, 0, -1, 0, 0, 0, 0, 1],
      offsetM: [5, -5, 0],
    }));
    const rgb = decodeExtRgb(rot.words!.w2);
    expect(rgb[0]).toBeCloseTo(0.5 + 0.4886025 / Math.SQRT2, 2);
    expect(rgb[1]).toBeCloseTo(0.5 - 0.4886025 / Math.SQRT2, 2);
  });
  it('重定心偏移与局部位置等价：offsetM = [0,0,−10] 且局部位置为 0 ≡ 局部位置 (0,0,−10)', () => {
    const a = projectSplatReference(makeInput(splat({ pos: [0, 0, 0] }), { offsetM: [0, 0, -10] }));
    const b = projectSplatReference(makeInput(splat()));
    expect(a.words).toEqual(b.words);
  });
  it('非有限值（尺度 NaN / 不透明度 Inf / 零尺度）→ 剔除，键无效', () => {
    for (const s of [splat({ scale: [NaN, 0.01, 0.01] }), splat({ opacity: Infinity }), splat({ scale: [0, 0, 0] })]) {
      const r = projectSplatReference(makeInput(s));
      expect(r.key).toBe(splatInvalidKey(24));
      expect(r.words).toBeNull();
    }
  });
});
