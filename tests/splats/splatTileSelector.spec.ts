// SplatTileSelector（T2）：视锥裁剪 / 相机后剔除 / 亚像素剔除 / 预算前缀 / 滞后防抖。
//
// 相机夹具：归一化 ECEF 坐标（镜头在原点时用近/远覆盖 —— 50 m 近、2e8 m 远；近/远比须留在
// f32 可分辨范围（< ~8e6），否则 m10 舍入成 −1、远平面在 f32 里退化；「极端 near≪far」用例单独
// 验证退化时跳过远平面而不是整锥作废）。fovy = π/3 → proj[5] = √3；viewport 600×600 →
// focalPx = 0.5·600·√3 = 300√3 ≈ 519.615 px。
// 块描述在源数据坐标系（源单位 = 米，缺省 scale = 1 / EARTH_SCALE）。
//
// 红-proof：
//  ① 删掉 selectSplatTiles 里的 6 平面视锥循环 → 「视锥外块剔除」必红；
//  ② 预算循环去掉 `budgetClosed` 停止 → 「预算前缀」必红；
//  ③ 把 `boosted` 恒置 false → 「滞后防抖」必红；
//  ④ 亚像素判据改 `<=` 为恒 false → 「亚像素剔除」必红。
import { describe, expect, it } from 'vitest';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Camera } from '../../src/scene/Camera';
import { buildCameraRtcTail } from '../../src/renderer/CameraUniforms';
import {
  estimateProjectedRadiusPx,
  extractFrustumPlanes,
  selectSplatTiles,
} from '../../src/splats/SplatTileSelector';
import type { SplatTileDescriptor } from '../../src/splats/SplatTiles';

const EARTH = Camera.EARTH_SCALE;
const FOCAL = 300 * Math.sqrt(3); // 0.5 · 600 · √3
const VIEWPORT = { width: 600, height: 600 };

function makeCamera(
  position: [number, number, number] = [0, 0, 0],
  direction: [number, number, number] = [0, 0, -1],
): Camera {
  const cam = new Camera();
  cam.position = new Cartesian3(position[0], position[1], position[2]);
  cam.direction = new Cartesian3(direction[0], direction[1], direction[2]);
  cam.up = new Cartesian3(0, 1, 0);
  cam.right = new Cartesian3(1, 0, 0);
  cam.frustum.fov = Math.PI / 3;
  cam.frustum.aspectRatio = 1;
  cam.setNearOverrideM(50);
  cam.setFarOverrideM(2e8);
  return cam;
}

function tile(
  id: string,
  center: [number, number, number],
  radius: number,
  count = 1000,
): SplatTileDescriptor {
  return { id, center, radius, count, level: 0 };
}

function ids(r: { visible: { id: string }[] }): string[] {
  return r.visible.map((v) => v.id);
}

describe('estimateProjectedRadiusPx（纯函数）', () => {
  it('精确值：r / max(|d|, r) · focal', () => {
    expect(estimateProjectedRadiusPx(1000, 100, FOCAL)).toBeCloseTo(51.9615, 4);
    expect(estimateProjectedRadiusPx(100, 100, FOCAL)).toBeCloseTo(FOCAL, 10); // d ≤ r 时按 r 夹
    expect(estimateProjectedRadiusPx(-1000, 100, FOCAL)).toBeCloseTo(51.9615, 4); // 用 |d|
    expect(estimateProjectedRadiusPx(0, 0, FOCAL)).toBe(0);
    expect(estimateProjectedRadiusPx(1000, 0, FOCAL)).toBe(0);
    expect(estimateProjectedRadiusPx(1000, 100, 0)).toBe(0);
    expect(estimateProjectedRadiusPx(Number.NaN, 100, FOCAL)).toBe(0);
    expect(estimateProjectedRadiusPx(1000, Number.POSITIVE_INFINITY, FOCAL)).toBe(0);
  });
});

describe('extractFrustumPlanes（纯函数）', () => {
  it('单位矩阵 → WebGPU NDC 立方体 [-1,1]² × [0,1] 的 6 个归一化平面', () => {
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const f = extractFrustumPlanes(identity);
    expect(f.valid).toBe(true);
    expect(f.planes).toEqual([
      { a: 1, b: 0, c: 0, d: 1 }, // x ≥ -1
      { a: -1, b: 0, c: 0, d: 1 }, // x ≤ 1
      { a: 0, b: 1, c: 0, d: 1 }, // y ≥ -1
      { a: 0, b: -1, c: 0, d: 1 }, // y ≤ 1
      { a: 0, b: 0, c: 1, d: 0 }, // z ≥ 0（WebGPU near）
      { a: 0, b: 0, c: -1, d: 1 }, // z ≤ 1（far）
    ]);
    const dist = (p: { a: number; b: number; c: number; d: number }, x: number, y: number, z: number): number =>
      p.a * x + p.b * y + p.c * z + p.d;
    for (const p of f.planes) expect(dist(p, 0, 0, 0.5)).toBeGreaterThan(0);
    expect(dist(f.planes[4], 0, 0, -3)).toBeLessThan(0);
  });

  it('真实相机 viewRotProj：6 个平面有效、单位法线、块在视锥内全部 dist > 0、后方点被近面排除', () => {
    const cam = makeCamera();
    const tail = buildCameraRtcTail(cam);
    const f = extractFrustumPlanes(tail.viewRotProjMatrix);
    expect(f.valid).toBe(true);
    expect(f.planes.length).toBe(6);
    for (const p of f.planes) {
      expect(Math.hypot(p.a, p.b, p.c)).toBeCloseTo(1, 5);
    }
    // 源坐标 (0,0,-1000 m) 的归一化 RTC 偏移（相机在原点）
    const qz = -1000 / EARTH;
    for (const p of f.planes) {
      expect(p.a * 0 + p.b * 0 + p.c * qz + p.d).toBeGreaterThan(0);
    }
    // 相机身后 100 m：近面平面 dist < 0
    const near = f.planes[4];
    expect(near.a * 0 + near.b * 0 + near.c * (100 / EARTH) + near.d).toBeLessThan(0);
  });

  it('退化矩阵（NaN / 零矩阵）→ valid=false、planes=[]；短数组抛错', () => {
    const nanMat = new Float32Array(16).fill(0);
    nanMat[0] = Number.NaN;
    expect(extractFrustumPlanes(nanMat)).toEqual({ planes: [], valid: false });
    expect(extractFrustumPlanes(new Float32Array(16))).toEqual({ planes: [], valid: false });
    expect(() => extractFrustumPlanes([1, 2, 3])).toThrow(/^SplatTileSelector: /);
  });

  it('极端 near≪far：f32 下远平面退化（normal 归零）被跳过（5 个平面），不判整锥无效', () => {
    const cam = makeCamera();
    cam.setNearOverrideM(0.5);
    cam.setFarOverrideM(1e8);
    const f = extractFrustumPlanes(buildCameraRtcTail(cam).viewRotProjMatrix);
    expect(f.valid).toBe(true);
    expect(f.planes.length).toBe(5); // xLow/xHigh/yLow/yHigh/near；远平面被跳过
    for (const p of f.planes) expect(Math.hypot(p.a, p.b, p.c)).toBeCloseTo(1, 5);

    const t = tile('a', [0, 0, -1000], 100);
    const back = tile('back', [0, 0, 1000], 100);
    const r = selectSplatTiles([t, back], cam, VIEWPORT);
    expect(ids(r)).toEqual(['a']); // 前方块照常选中（不是全部被 frustum 判丢）
    expect(r.droppedByFrustum).toBe(1); // 后方块仍被近平面剔除
  });
});

describe('selectSplatTiles：视锥 / 相机后 / 亚像素', () => {
  it('视锥内块可见：投影半径、距离、屏占、score 与公式一致', () => {
    const cam = makeCamera();
    const t = tile('a', [0, 0, -1000], 100, 1000);
    const r = selectSplatTiles([t], cam, VIEWPORT);
    expect(r.visibleTiles).toBe(1);
    expect(r.visibleSplats).toBe(1000);
    expect(r.totalTiles).toBe(1);
    expect(r.totalSplats).toBe(1000);
    expect(r.dropped).toBe(0);
    expect(r.visible[0].tile).toBe(t);
    expect(r.visible[0].projectedRadiusPx).toBeCloseTo(51.9615, 3);
    expect(r.visible[0].distanceMeters).toBeCloseTo(1000, 3);
    const expectedArea = Math.PI * 51.9615 * 51.9615 / (600 * 600);
    expect(r.visible[0].areaFraction).toBeCloseTo(expectedArea, 6);
    expect(r.visible[0].score).toBeCloseTo(expectedArea / 1000, 9);
    expect(r.visible[0].effectiveScore).toBe(r.visible[0].score);
    expect(r.visible[0].hysteresisBoosted).toBe(false);
  });

  it('视锥外块（侧向 / 上方 / 远平面外）计入 droppedByFrustum；与视锥相交的球保守保留', () => {
    const cam = makeCamera();
    const inside = tile('in', [0, 0, -1000], 100);
    const side = tile('side', [5000, 0, -1000], 100);
    const up = tile('up', [0, 5000, -1000], 100);
    const beyond = tile('far', [0, 0, -4e8], 1000);
    const r = selectSplatTiles([inside, side, up, beyond], cam, VIEWPORT);
    expect(ids(r)).toEqual(['in']);
    expect(r.droppedByFrustum).toBe(3);
    expect(r.droppedByTiny).toBe(0);
    expect(r.visibleSplats).toBe(1000);

    // 深度 1000 m 处横向边界 = 1000·tan(30°) ≈ 577.35 m；球心 600、半径 100 与边界相交 → 保留
    const graze = tile('graze', [600, 0, -1000], 100);
    const out = tile('out', [800, 0, -1000], 100);
    const r2 = selectSplatTiles([graze, out], cam, VIEWPORT);
    expect(ids(r2)).toEqual(['graze']);
    expect(r2.droppedByFrustum).toBe(1);
  });

  it('相机后方块被剔除（视线反向）', () => {
    const cam = makeCamera([0, 0, 0], [0, 0, 1]); // 看向 +z
    const behind = tile('behind', [0, 0, -1000], 100);
    const front = tile('front', [0, 0, 1000], 100);
    const r = selectSplatTiles([behind, front], cam, VIEWPORT);
    expect(ids(r)).toEqual(['front']);
    expect(r.droppedByFrustum).toBe(1);
    expect(r.droppedByTiny).toBe(0);
  });

  it('亚像素阈值：远小块的投影半径 < 1 px 被剔；minProjectedRadiusPx=0 时保留', () => {
    const cam = makeCamera();
    const far = tile('tiny', [0, 0, -2e6], 10);
    const r = selectSplatTiles([far], cam, VIEWPORT);
    expect(r.visibleTiles).toBe(0);
    expect(r.droppedByTiny).toBe(1);
    expect(r.droppedByFrustum).toBe(0);

    const r0 = selectSplatTiles([far], cam, VIEWPORT, { minProjectedRadiusPx: 0 });
    expect(ids(r0)).toEqual(['tiny']);
    expect(r0.visible[0].projectedRadiusPx).toBeCloseTo(10 / 2e6 * FOCAL, 6);

    const rTight = selectSplatTiles([far], cam, VIEWPORT, { minProjectedRadiusPx: 0.01 });
    expect(rTight.droppedByTiny).toBe(1);

    const zeroRadius = tile('z', [0, 0, -1000], 0);
    expect(selectSplatTiles([zeroRadius], cam, VIEWPORT).droppedByTiny).toBe(1);
  });

  it('视口高度驱动焦距：矮视口使同一块落入亚像素阈值', () => {
    const cam = makeCamera();
    const t = tile('a', [0, 0, -1000], 100);
    const tall = selectSplatTiles([t], cam, { width: 600, height: 600 });
    expect(tall.visibleTiles).toBe(1);
    const flat = selectSplatTiles([t], cam, { width: 600, height: 10 });
    // focalPx = 0.5·10·√3 ≈ 8.66 → r_px = 0.866 < 1
    expect(flat.visibleTiles).toBe(0);
    expect(flat.droppedByTiny).toBe(1);
  });

  it('modelMatrix 平移（归一化单位）与 scale 覆盖改变距离 / 半径', () => {
    const cam = makeCamera();
    const t = tile('a', [0, 0, -1000], 100);
    const mm = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -2000 / EARTH, 1]; // 平移 −2000 m
    const r = selectSplatTiles([t], cam, VIEWPORT, { modelMatrix: mm });
    expect(r.visible[0].distanceMeters).toBeCloseTo(3000, 1);
    expect(r.visible[0].projectedRadiusPx).toBeCloseTo(100 / 3000 * FOCAL, 3);

    const rScale = selectSplatTiles([t], cam, VIEWPORT, { scale: 2 / EARTH });
    expect(rScale.visible[0].distanceMeters).toBeCloseTo(2000, 1); // 世界位置缩放 2×
    expect(rScale.visible[0].projectedRadiusPx).toBeCloseTo(200 / 2000 * FOCAL, 3); // 半径也 2×
  });

  it('空块列表 → 全零结果', () => {
    const r = selectSplatTiles([], makeCamera(), VIEWPORT);
    expect(r).toEqual({
      visible: [],
      visibleTiles: 0,
      visibleSplats: 0,
      totalTiles: 0,
      totalSplats: 0,
      dropped: 0,
      droppedByFrustum: 0,
      droppedByTiny: 0,
      droppedByBudget: 0,
    });
  });
});

describe('selectSplatTiles：预算前缀', () => {
  const cam = makeCamera();
  const three = (count: number): SplatTileDescriptor[] => [
    tile('b', [0, 0, -1000], 100, count),
    tile('a', [0, 0, -1000], 100, count),
    tile('c', [0, 0, -1000], 100, count),
  ];

  it('缺省预算 Infinity 全选；有限预算取高分前缀并在首个放不下处停止', () => {
    const rAll = selectSplatTiles(three(60_000), cam, VIEWPORT);
    expect(ids(rAll)).toEqual(['a', 'b', 'c']); // 同分 → id 升序
    expect(rAll.visibleSplats).toBe(180_000);

    const r = selectSplatTiles(three(60_000), cam, VIEWPORT, { maxVisibleSplats: 150_000 });
    expect(ids(r)).toEqual(['a', 'b']);
    expect(r.visibleSplats).toBe(120_000);
    expect(r.droppedByBudget).toBe(1);
    expect(r.droppedByFrustum).toBe(0);
    expect(r.droppedByTiny).toBe(0);
    expect(r.dropped).toBe(1);
  });

  it('首块超预算仍保留一个并停止后续', () => {
    const r = selectSplatTiles(three(60_000), cam, VIEWPORT, { maxVisibleSplats: 1 });
    expect(ids(r)).toEqual(['a']);
    expect(r.visibleSplats).toBe(60_000);
    expect(r.droppedByBudget).toBe(2);
    // 不变量：Σcount ≤ max(budget, 最大单块)
    expect(r.visibleSplats).toBeLessThanOrEqual(Math.max(1, 60_000));
  });

  it('按 score 排序（高分块优先），不是按 id', () => {
    const big = tile('z', [0, 0, -500], 100, 1000); // 近 → 屏占比大
    const small = tile('a', [0, 0, -5000], 10, 1000); // 远 → 屏占比小
    const r = selectSplatTiles([small, big], cam, VIEWPORT);
    expect(ids(r)).toEqual(['z', 'a']);
    expect(r.visible[0].score).toBeGreaterThan(r.visible[1].score);

    const rBudget = selectSplatTiles([small, big], cam, VIEWPORT, { maxVisibleSplats: 1000 });
    expect(ids(rBudget)).toEqual(['z']); // 只够第一块；a 因前缀停止被丢
    expect(rBudget.droppedByBudget).toBe(1);
  });

  it('不变量：任意预算下 visibleSplats = Σ visible count 且 ≤ max(预算, 最大单块)', () => {
    const tiles = [
      tile('t1', [0, 0, -800], 100, 500),
      tile('t2', [200, 0, -1500], 150, 900),
      tile('t3', [-100, -100, -2500], 200, 400),
      tile('t4', [0, 0, -4000], 300, 2000),
    ];
    const maxBlock = 2000;
    for (const budget of [1, 400, 1000, 2500, 10_000, Number.POSITIVE_INFINITY]) {
      const r = selectSplatTiles(tiles, cam, VIEWPORT, { maxVisibleSplats: budget });
      const sum = r.visible.reduce((a, v) => a + v.tile.count, 0);
      expect(r.visibleSplats).toBe(sum);
      expect(r.visibleSplats).toBeLessThanOrEqual(Math.max(budget === Number.POSITIVE_INFINITY ? sum : budget, maxBlock));
      expect(r.dropped).toBe(r.droppedByFrustum + r.droppedByTiny + r.droppedByBudget);
      expect(r.visibleTiles + r.dropped).toBe(r.totalTiles);
    }
  });
});

describe('selectSplatTiles：滞后防抖', () => {
  const cam = makeCamera();
  // A：z=-1000 r=100 c=1000；B：z=-1150 r=120.5 c=1000 → B 的 score 高约 9.8%（∈ (1, 1.25)）
  const A = tile('A', [0, 0, -1000], 100, 1000);
  const B = tile('B', [0, 0, -1150], 120.5, 1000);

  it('无滞后时 B 优先；previous 含 A 且 hysteresis=1.25 时 A 反超（防抖）', () => {
    const plain = selectSplatTiles([A, B], cam, VIEWPORT);
    expect(ids(plain)).toEqual(['B', 'A']);
    expect(plain.visible[0].score).toBeGreaterThan(plain.visible[1].score);

    const steady = selectSplatTiles([A, B], cam, VIEWPORT, { previous: ['A'], hysteresis: 1.25 });
    expect(ids(steady)).toEqual(['A', 'B']);
    expect(steady.visible[0].hysteresisBoosted).toBe(true);
    expect(steady.visible[0].effectiveScore).toBeCloseTo(steady.visible[0].score * 1.25, 12);
    expect(steady.visible[1].hysteresisBoosted).toBe(false);
    expect(steady.visible[1].effectiveScore).toBe(steady.visible[1].score);

    // hysteresis = 1 等价关闭滞后
    const off = selectSplatTiles([A, B], cam, VIEWPORT, { previous: ['A'], hysteresis: 1 });
    expect(ids(off)).toEqual(['B', 'A']);
    expect(off.visible[0].hysteresisBoosted).toBe(false);
  });

  it('previous 可直接传上一次选择结果对象；空数组等于无滞后', () => {
    const prev = selectSplatTiles([A], cam, VIEWPORT); // 上一帧只有 A 可见
    const r = selectSplatTiles([A, B], cam, VIEWPORT, { previous: prev, hysteresis: 1.25 });
    expect(ids(r)).toEqual(['A', 'B']);
    expect(r.visible[0].hysteresisBoosted).toBe(true);

    const empty = selectSplatTiles([A, B], cam, VIEWPORT, { previous: [], hysteresis: 1.25 });
    expect(ids(empty)).toEqual(['B', 'A']);
  });

  it('较小滞后系数不足以翻转时仍按 score 排序', () => {
    const r = selectSplatTiles([A, B], cam, VIEWPORT, { previous: ['A'], hysteresis: 1.05 });
    expect(ids(r)).toEqual(['B', 'A']);
  });
});

describe('selectSplatTiles：退化运行期 / 非法配置', () => {
  it('相机退化（方向零向量 / 位置 NaN）→ 全部计入 droppedByFrustum，不抛错', () => {
    const t = tile('a', [0, 0, -1000], 100);
    const zeroDir = selectSplatTiles([t], makeCamera([0, 0, 0], [0, 0, 0]), VIEWPORT);
    expect(zeroDir.visibleTiles).toBe(0);
    expect(zeroDir.droppedByFrustum).toBe(1);
    expect(zeroDir.dropped).toBe(1);

    const nanPos = makeCamera([Number.NaN, 0, 0], [0, 0, -1]);
    const r = selectSplatTiles([t], nanPos, VIEWPORT);
    expect(r.visibleTiles).toBe(0);
    expect(r.droppedByFrustum).toBe(1);
  });

  it('视口退化（0 / 负 / NaN）→ 全部计入 droppedByTiny，不抛错', () => {
    const t = tile('a', [0, 0, -1000], 100);
    for (const vp of [{ width: 0, height: 600 }, { width: 600, height: 0 }, { width: -1, height: 600 }, { width: Number.NaN, height: 600 }]) {
      const r = selectSplatTiles([t], makeCamera(), vp);
      expect(r.visibleTiles).toBe(0);
      expect(r.droppedByTiny).toBe(1);
      expect(r.droppedByFrustum).toBe(0);
    }
  });

  it('jitter 透传：居中块在亚像素抖动下仍可见', () => {
    const cam = makeCamera();
    const t = tile('a', [0, 0, -1000], 100);
    const r = selectSplatTiles([t], cam, VIEWPORT, {
      jitter: { x: 0.5, y: 0.5, viewportWidth: 600, viewportHeight: 600 },
    });
    expect(ids(r)).toEqual(['a']);
    expect(Number.isFinite(r.visible[0].projectedRadiusPx)).toBe(true);
  });

  it('块描述非法抛错（前缀 SplatTileSelector:）', () => {
    const cam = makeCamera();
    const cases: SplatTileDescriptor[] = [
      { ...tile('', [0, 0, -1000], 100) },
      { ...tile('bad', [0, 0, -1000], 100), count: 0 },
      { ...tile('bad2', [0, 0, -1000], 100), count: 1.5 },
      { ...tile('bad3', [0, 0, -1000], 100), radius: Number.NaN },
      { ...tile('bad4', [0, 0, -1000], 100), radius: -1 },
      { ...tile('bad5', [0, 0, -1000], 100), center: [0, 0] as unknown as [number, number, number] },
    ];
    for (const bad of cases) {
      expect(() => selectSplatTiles([bad], cam, VIEWPORT)).toThrow(/^SplatTileSelector: /);
    }
    expect(() => selectSplatTiles([tile('dup', [0, 0, -1000], 100), tile('dup', [0, 0, -900], 100)], cam, VIEWPORT)).toThrow(/重复/);
  });

  it('配置非法抛错（前缀 SplatTileSelector:）', () => {
    const cam = makeCamera();
    const t = tile('a', [0, 0, -1000], 100);
    const badOptions = [
      { maxVisibleSplats: 0 },
      { maxVisibleSplats: -10 },
      { maxVisibleSplats: 2.5 },
      { minProjectedRadiusPx: -0.1 },
      { minProjectedRadiusPx: Number.NaN },
      { hysteresis: -0.1 },
      { hysteresis: Number.NaN },
      { scale: 0 },
      { scale: Number.NaN },
      { axisFix: [1, 0, 0] },
      { axisFix: [1, 0, 0, 0, Number.NaN, 0, 0, 0, 1] },
      { modelMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0] },
      { modelMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, Number.NaN] },
    ];
    for (const opts of badOptions) {
      expect(() => selectSplatTiles([t], cam, VIEWPORT, opts)).toThrow(/^SplatTileSelector: /);
    }
  });
});
