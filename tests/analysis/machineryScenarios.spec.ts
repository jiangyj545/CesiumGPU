import { describe, expect, it } from 'vitest';
import {
  BELT_BACK_X,
  BELT_FRONT_X,
  BELT_FRONT_Z,
  BELT_HALF_WIDTH,
  BELT_TERRAIN,
  BUCKET_RADIUS,
  DECK_NODE_COUNT,
  EXCAVATOR_BOOM_LEN,
  EXCAVATOR_SHOULDER,
  EXCAVATOR_STICK_LEN,
  MACHINERY_SCENARIOS,
  TRUCK_HALF,
  applyRopeConstraint,
  basisFromAxis,
  basisRotY,
  basisRotZ,
  beltHeight,
  bucketPose,
  createCraneLiftScenario,
  createExcavatorDigScenario,
  createTbmAdvanceScenario,
  createVehicleConvoyScenario,
  cylinderBetween,
  tbmStateAt,
  twoLinkIk,
  type MachineryPart,
  type MachineryScenario,
  type EnuVec3,
} from '../../src/analysis/MachineryScenarios';

const G = 9.81;
const DT = 1 / 60;

function allBodiesFinite(sc: MachineryScenario): boolean {
  for (const b of sc.world.bodies) {
    for (const k of ['x', 'y', 'z', 'vx', 'vy', 'vz'] as const) if (!Number.isFinite(b[k])) return false;
    if (!Number.isFinite(b.mass) || !Number.isFinite(b.radius)) return false;
  }
  return true;
}

function snapshot(sc: MachineryScenario): number[] {
  return sc.world.bodies.map((b) => [b.x, b.y, b.z, b.vx, b.vy, b.vz, b.isStatic ? 1 : 0, b.sleeping ? 1 : 0]).flat();
}

const IDENTITY_BASIS: [EnuVec3, EnuVec3, EnuVec3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

function expectOrthonormalBasis(part: MachineryPart): void {
  const [u, w, a] = part.basis ?? IDENTITY_BASIS;
  const dot = (p: EnuVec3, q: EnuVec3): number => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const cross = (p: EnuVec3, q: EnuVec3): EnuVec3 => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  for (const axis of [u, w, a]) expect(Math.hypot(axis[0], axis[1], axis[2])).toBeCloseTo(1, 12);
  expect(dot(u, w)).toBeCloseTo(0, 12);
  expect(dot(u, a)).toBeCloseTo(0, 12);
  expect(dot(w, a)).toBeCloseTo(0, 12);
  const c = cross(u, w);
  expect(Math.hypot(c[0] - a[0], c[1] - a[1], c[2] - a[2])).toBeLessThan(1e-12);
}

function expectPartsWellFormed(sc: MachineryScenario, minCount: number): void {
  const parts = sc.parts();
  expect(parts.length).toBeGreaterThanOrEqual(minCount);
  const ids = new Set<string>();
  for (const p of parts) {
    expect(ids.has(p.id)).toBe(false);
    ids.add(p.id);
    expect(p.shape === 'box' || p.shape === 'cylinder').toBe(true);
    for (const c of p.center) expect(Number.isFinite(c)).toBe(true);
    for (const s of p.size) {
      expect(Number.isFinite(s)).toBe(true);
      expect(s).toBeGreaterThan(0);
    }
    if (p.basis) expectOrthonormalBasis(p);
  }
}

const factories: Record<string, () => MachineryScenario> = {
  crane: () => createCraneLiftScenario(),
  excavator: () => createExcavatorDigScenario(),
  tbm: () => createTbmAdvanceScenario(),
  convoy: () => createVehicleConvoyScenario(),
};

describe('四个场景的共性：确定性、无 NaN、时间步、统计', () => {
  it('300 步后所有刚体状态有限；getStats().bodyCount = bodies.length；timeSec = 300/60', () => {
    for (const [name, make] of Object.entries(factories)) {
      const sc = make();
      for (let i = 0; i < 300; i++) sc.step(DT);
      expect(allBodiesFinite(sc), name).toBe(true);
      expect(sc.world.getStats().bodyCount, name).toBe(sc.world.bodies.length);
      expect(sc.timeSec, name).toBeCloseTo(5, 9);
      expectPartsWellFormed(sc, 5);
    }
  });

  it('确定性：同参数两个实例各推 600 步，位置 / 速度 / 静态 / 休眠标志逐位相同', () => {
    for (const [name, make] of Object.entries(factories)) {
      const a = make();
      const b = make();
      for (let i = 0; i < 600; i++) {
        a.step(1 / 50);
        b.step(1 / 50);
      }
      const sa = snapshot(a);
      const sb = snapshot(b);
      expect(sa.length, name).toBe(sb.length);
      expect(sa.every((v, i) => v === sb[i]), name).toBe(true);
    }
  });

  it('step：非正 / 非有限 dt 被忽略（时间不变）；大 dt 被切成 ≤ 1/60 s 的子步', () => {
    const sc = createCraneLiftScenario();
    sc.step(0);
    sc.step(-1);
    sc.step(Number.NaN);
    expect(sc.timeSec).toBe(0);
    sc.step(0.5);
    expect(sc.timeSec).toBeCloseTo(0.5, 12);
    expect(sc.world.timeSec).toBeCloseTo(0.5, 12);
  });

  it('reset：时间归零、刚体数不变、全部回到初始位姿（与新建实例逐位相同）', () => {
    for (const [name, make] of Object.entries(factories)) {
      const sc = make();
      for (let i = 0; i < 900; i++) sc.step(DT);
      sc.reset();
      expect(sc.timeSec, name).toBe(0);
      expect(sc.world.bodies.length, name).toBe(make().world.bodies.length);
      const fresh = make();
      const s1 = snapshot(sc);
      const s2 = snapshot(fresh);
      expect(s1.every((v, i) => v === s2[i]), name).toBe(true);
    }
  });

  it('MACHINERY_SCENARIOS 登记了四个工厂，id 与键一致', () => {
    expect(Object.keys(MACHINERY_SCENARIOS).sort()).toEqual(['convoy', 'crane', 'excavator', 'tbm']);
    for (const [key, make] of Object.entries(MACHINERY_SCENARIOS)) expect(make().id).toBe(key);
  });

  it('参数校验：小车行程递减、盾构终点不在起点前方、颗粒抖动过大、零长圆柱 → RangeError', () => {
    expect(() => createCraneLiftScenario({ trolleyTravelM: [18, 6] })).toThrow(RangeError);
    expect(() => createCraneLiftScenario({ trolleyTravelM: [6, 29.9] })).toThrow(RangeError);
    expect(() => createCraneLiftScenario({ ropeLengthM: -1 })).toThrow(RangeError);
    expect(() => createTbmAdvanceScenario({ endX: -10, startX: 10 })).toThrow(RangeError);
    expect(() => createExcavatorDigScenario({ grainRadiusJitterM: 0.4 })).toThrow(RangeError);
    expect(() => createVehicleConvoyScenario({ speedMps: 0 })).toThrow(RangeError);
    expect(() => cylinderBetween('x', [1, 1, 1], [1, 1, 1], 0.1, [1, 1, 1])).toThrow(RangeError);
    // 相等行程 = 小车不动，合法
    expect(() => createCraneLiftScenario({ trolleyTravelM: [8, 8] })).not.toThrow();
  });
});

describe('塔吊吊装', () => {
  it('吊索长度约束：任何时刻吊物到吊点的距离 ≤ 绳长（1800 步，误差 < 1e-9 m）', () => {
    const sc = createCraneLiftScenario();
    let maxErr = -Infinity;
    for (let i = 0; i < 1800; i++) {
      sc.step(DT);
      const m = sc.world.bodies[0];
      const p = sc.mainPivot();
      const d = Math.hypot(m.x - p[0], m.y - p[1], m.z - p[2]);
      maxErr = Math.max(maxErr, d - 12);
      const aux = sc.world.bodies[1];
      const q = sc.auxPivot();
      expect(Math.hypot(aux.x - q[0], aux.y - q[1], aux.z - q[2])).toBeLessThanOrEqual(16 + 1e-9);
    }
    expect(maxErr).toBeLessThan(1e-9);
    expect(maxErr).toBeGreaterThan(-1e-3);                 // 绳一直是张紧的
  });

  it('吊点按轨迹运动时吊物摆振（10 s 内摆角 > 2°）；运动学是可手算的纯时间函数', () => {
    const sc = createCraneLiftScenario();
    expect(sc.kinematicsAt(0)).toEqual({ trolleyX: 6, slew: 0 });
    expect(sc.kinematicsAt(10).trolleyX).toBeCloseTo(18, 12);          // 半周期 = 行程最大
    expect(sc.kinematicsAt(5).trolleyX).toBeCloseTo(12, 12);           // 1/4 周期 = 中点
    expect(sc.kinematicsAt(45 / 4).slew).toBeCloseTo(0.6, 12);         // 回转幅值 0.6 rad
    expect(sc.kinematicsAt(20).trolleyX).toBeCloseTo(6, 12);           // 往复周期 20 s
    let maxSwing = 0;
    for (let i = 0; i < 600; i++) {
      sc.step(DT);
      maxSwing = Math.max(maxSwing, sc.metrics().swingMainDeg);
    }
    expect(maxSwing).toBeGreaterThan(2);
    expect(maxSwing).toBeLessThan(20);
  });

  it('吊点不动 + 侧向踢一脚：摆动周期 ≈ 2π√(L/g) = 6.949 s（误差 < 1 %），且随阻尼衰减', () => {
    const sc = createCraneLiftScenario({ slewAmplitudeRad: 0, trolleyTravelM: [8, 8] });
    sc.world.bodies[0].vx = 1.5;
    let prev = sc.world.bodies[0].vx;
    let tPrev = 0;
    const crossings: number[] = [];
    let peak = 0;
    for (let i = 0; i < 60 * 120; i++) {
      sc.step(DT);
      const cur = sc.world.bodies[0].vx;
      if (prev < 0 && cur >= 0) crossings.push(tPrev + (sc.timeSec - tPrev) * (-prev) / (cur - prev));
      prev = cur;
      tPrev = sc.timeSec;
      if (sc.timeSec < 30) peak = Math.max(peak, Math.hypot(sc.world.bodies[0].vx, sc.world.bodies[0].vz));
    }
    const periods = crossings.slice(1).map((c, i) => c - crossings[i]);
    const meanT = periods.reduce((s, x) => s + x, 0) / periods.length;
    expect(periods.length).toBeGreaterThan(10);
    expect(Math.abs(meanT - 2 * Math.PI * Math.sqrt(12 / G)) / (2 * Math.PI * Math.sqrt(12 / G))).toBeLessThan(0.01);
    // 120 s 后摆幅（切向速度峰值）不到初始的 5 %
    const endSpeed = Math.hypot(sc.world.bodies[0].vx, sc.world.bodies[0].vz);
    expect(endSpeed).toBeLessThan(peak * 0.05);
    expect(sc.metrics().naturalPeriodSec).toBeCloseTo(6.9492, 4);
  });

  it('吊点不动、无扰动：吊物静止（不自我激发）；吊物不接触地面所以永不休眠', () => {
    const sc = createCraneLiftScenario({ slewAmplitudeRad: 0, trolleyTravelM: [8, 8] });
    for (let i = 0; i < 600; i++) sc.step(DT);
    const m = sc.world.bodies[0];
    const p = sc.mainPivot();
    expect(Math.abs(m.x - p[0])).toBeLessThan(1e-12);
    expect(Math.abs(m.z - (p[2] - 12))).toBeLessThan(1e-9);
    expect(Math.abs(sc.metrics().swingMainDeg)).toBeLessThan(0.01);
    expect(sc.world.getStats().activeCount).toBe(2);
    expect(sc.world.getStats().sleepingCount).toBe(0);
  });

  it('applyRopeConstraint：绳松弛不约束、张紧时投影回球面并去掉向外径向速度、摆角口径', () => {
    type Body = import('../../src/physics/RigidBodyWorld').RigidBody;
    // 距离 = 13 > 12 → 投影回 12；摆角 = atan2(水平 5, 竖直 12)
    const body = { x: 3, y: 4, z: -12, vx: 0, vy: 0, vz: 0 } as unknown as Body;
    const swing = applyRopeConstraint(body, [0, 0, 0], 12, 0, DT);
    expect(Math.hypot(body.x, body.y, body.z)).toBeCloseTo(12, 12);
    expect(swing).toBeCloseTo(Math.atan2(5, 12), 12);
    // 张紧（距离 13 > 12）：向外径向速度被去掉、切向保留
    const b2 = { x: 13, y: 0, z: 0, vx: 3, vy: 2, vz: 0 } as unknown as Body;
    applyRopeConstraint(b2, [0, 0, 0], 12, 0, DT);
    expect(b2.x).toBeCloseTo(12, 12);
    expect(b2.vx).toBeCloseTo(0, 12);
    expect(b2.vy).toBeCloseTo(2, 12);
    // 松弛：距离 < 绳长 → 位置、速度都不动
    const b3 = { x: 5, y: 0, z: 0, vx: 1, vy: 0, vz: 0 } as unknown as Body;
    applyRopeConstraint(b3, [0, 0, 0], 12, 0, DT);
    expect(b3.x).toBe(5);
    expect(b3.vx).toBe(1);
  });

  it('结构部件：起重臂 / 小车随塔身回转（小车与主吊点同一回转角、同一水平位置），吊索长度 ≤ 绳长', () => {
    const sc = createCraneLiftScenario();
    for (let i = 0; i < 400; i++) sc.step(DT);
    const parts = sc.parts();
    const jib = parts.find((p) => p.id === 'crane-jib');
    const trolley = parts.find((p) => p.id === 'crane-trolley');
    expect(jib).toBeDefined();
    expect(trolley).toBeDefined();
    expectOrthonormalBasis(jib!);
    const pivot = sc.mainPivot();
    // 小车中心 = Rz(slew)·(trolleyX, 0, mastTop − 0.2)：与吊点（mastTop − 0.6）同一 x / y
    expect(trolley!.center[0]).toBeCloseTo(pivot[0], 12);
    expect(trolley!.center[1]).toBeCloseTo(pivot[1], 12);
    expect(trolley!.center[2] - pivot[2]).toBeCloseTo(0.4, 12);
    expect(Math.hypot(trolley!.center[0], trolley!.center[1])).toBeCloseTo(sc.metrics().trolleyX, 12);
    expect(sc.links().length).toBe(2);
    const [mainLink, auxLink] = sc.links();
    const linkLen = (l: { from: EnuVec3; to: EnuVec3 }): number => Math.hypot(l.to[0] - l.from[0], l.to[1] - l.from[1], l.to[2] - l.from[2]);
    expect(linkLen(mainLink)).toBeLessThanOrEqual(12.1);          // 主吊索 12 m
    expect(linkLen(auxLink)).toBeLessThanOrEqual(16.1);           // 副吊索 16 m
  });
});

describe('挖掘机铲斗—土堆', () => {
  it('不作业（digEnabled=false）300 步：土堆逐位不动、颗粒全部静态、活动刚体 0', () => {
    const sc = createExcavatorDigScenario({ digEnabled: false });
    const before = snapshot(sc);
    for (let i = 0; i < 300; i++) sc.step(DT);
    expect(snapshot(sc).every((v, i) => v === before[i])).toBe(true);
    expect(sc.world.bodies.filter((b) => b.tag === 'grain').every((b) => b.isStatic)).toBe(true);
    expect(sc.world.getStats().activeCount).toBe(0);
    expect(sc.metrics().displacedGrains).toBe(0);
    // 铲斗是运动学静态盒体（刚硬、不参与积分），包围半径与模块常量一致
    const bucket = sc.world.bodies.find((b) => b.tag === 'bucket');
    expect(bucket).toBeDefined();
    expect(bucket!.isStatic).toBe(true);
    expect(bucket!.radius).toBe(BUCKET_RADIUS);
  });

  it('土堆是初始几乎无重叠的密堆积：任意两球心距 ≥ 0.97 × 半径和；颗粒数 80–200、至少两层', () => {
    const sc = createExcavatorDigScenario();
    const g = sc.world.bodies.filter((b) => b.tag === 'grain');
    expect(g.length).toBeGreaterThanOrEqual(80);
    expect(g.length).toBeLessThanOrEqual(200);
    let minRatio = Number.POSITIVE_INFINITY;
    for (let i = 0; i < g.length; i++) {
      for (let j = i + 1; j < g.length; j++) {
        const d = Math.hypot(g[i].x - g[j].x, g[i].y - g[j].y, g[i].z - g[j].z);
        minRatio = Math.min(minRatio, d / (g[i].radius + g[j].radius));
      }
    }
    expect(minRatio).toBeGreaterThan(0.97);
    // 至少两层、最高颗粒在 2 m 以上
    const zs = g.map((b) => b.z);
    expect(Math.max(...zs)).toBeGreaterThan(2);
    expect(Math.min(...zs)).toBeLessThan(0.6);
  });

  it('作业一个周期（22 s）：铲斗扰动了一批颗粒（15–100 颗位移 > 0.25 m），其余不动；三个周期后土堆均高仍 ≥ 初始的 80 %', () => {
    const sc = createExcavatorDigScenario();
    const h0 = sc.metrics().pileMeanHeightM;
    // 22 s + 10 帧：周期边界（22.000 s）处相位刚回到 approach，多走几帧避开浮点边界
    for (let i = 0; i < 60 * 22 + 10; i++) sc.step(DT);
    const one = sc.metrics();
    expect(one.displacedGrains).toBeGreaterThanOrEqual(15);
    expect(one.displacedGrains).toBeLessThan(100);
    expect(one.bucketCycles).toBe(1);
    for (let i = 0; i < 60 * 44; i++) sc.step(DT);
    const three = sc.metrics();
    expect(three.bucketCycles).toBe(3);
    expect(three.pileMeanHeightM).toBeGreaterThanOrEqual(0.8 * h0);
    expect(three.displacedGrains).toBeLessThan(three.grainCount);          // 仍有没动过的颗粒
    expect(allBodiesFinite(sc)).toBe(true);
    // 颗粒没有散出土堆范围以外（x ∈ [2, 16]、|y| ≤ 7）
    for (const b of sc.world.bodies) {
      if (b.tag !== 'grain') continue;
      expect(b.x).toBeGreaterThan(2);
      expect(b.x).toBeLessThan(16);
      expect(Math.abs(b.y)).toBeLessThan(7);
    }
  });

  it('铲斗路径：周期闭合、翻角 0 → 100° → 0、x ∈ [1.5, 10.4]；动臂两连杆逆运动学全程够得着', () => {
    const period = 22;
    for (const t of [0, 1.3, 4.2, 7.7, 12, 16.5, 21.9]) {
      const a = bucketPose(t, period);
      const b = bucketPose(t + period, period);
      expect(a.center).toEqual(b.center);
      expect(a.curl).toBeCloseTo(b.curl, 12);
      expect(a.phase).toBe(b.phase);
      expect(a.center[0]).toBeGreaterThanOrEqual(1.5 - 1e-12);
      expect(a.center[0]).toBeLessThanOrEqual(10.4 + 1e-12);
      expect(a.curl).toBeGreaterThanOrEqual(0);
      expect(a.curl).toBeLessThanOrEqual(1.75);
      const ik = twoLinkIk(EXCAVATOR_SHOULDER, EXCAVATOR_BOOM_LEN, EXCAVATOR_STICK_LEN, [a.center[0], a.center[2] + 1.2]);
      expect(ik.reachRatio).toBeLessThanOrEqual(1);
      expect(ik.reachRatio).toBeLessThan(0.99);                            // 不伸直 = 末端落在铲斗铰点
      expect(ik.end[0]).toBeCloseTo(a.center[0], 12);
    }
    expect(bucketPose(15, period).phase).toBe('hold');
    expect(bucketPose(15, period).center).toEqual([10.4, 0, 4]);
    expect(bucketPose(0, period).center).toEqual([1.5, 0, 4.2]);
  });

  it('twoLinkIk：够得着 → 末端 = 目标且肘在上；够不着 → 伸直（reachRatio = 1）钳在肩→目标方向', () => {
    const near = twoLinkIk([0, 0], 3, 2, [4, 0]);
    expect(near.end).toEqual([4, 0]);
    expect(near.elbow[1]).toBeGreaterThan(0);                               // 肘在上
    expect(near.reachRatio).toBeCloseTo(0.8, 12);
    // 肘点到肩 / 末端距离 = 两杆长
    expect(Math.hypot(near.elbow[0], near.elbow[1])).toBeCloseTo(3, 12);
    expect(Math.hypot(near.end[0] - near.elbow[0], near.end[1] - near.elbow[1])).toBeCloseTo(2, 12);
    const far = twoLinkIk([0, 0], 3, 2, [10, 10]);
    expect(far.reachRatio).toBe(1);
    expect(Math.hypot(far.end[0], far.end[1])).toBeCloseTo(5, 12);
    expect(far.end[0]).toBeCloseTo(far.end[1], 12);
    expect(() => twoLinkIk([0, 0], 0, 2, [1, 1])).toThrow(RangeError);
  });

  it('结构部件随铲斗位形联动：斗杆末端 = 铲斗铰点、铲斗盒尺寸 = 翻转后的斗体', () => {
    const sc = createExcavatorDigScenario();
    for (let i = 0; i < 60 * 8; i++) sc.step(DT);
    const parts = sc.parts();
    expectPartsWellFormed(sc, 7);
    const bucket = parts.find((p) => p.id === 'exc-bucket');
    expect(bucket).toBeDefined();
    const pose = sc.bucketPose();
    expect(bucket!.center).toEqual(pose.center);
    expect(bucket!.size).toEqual([2.2, 2.0, 1.4]);
    expectOrthonormalBasis(bucket!);
    const boom = parts.find((p) => p.id === 'exc-boom');
    expect(boom!.shape).toBe('cylinder');
    expect(boom!.center[0]).toBeCloseTo((EXCAVATOR_SHOULDER[0] + twoLinkIk(EXCAVATOR_SHOULDER, EXCAVATOR_BOOM_LEN, EXCAVATOR_STICK_LEN, [pose.center[0], pose.center[2] + 1.2]).elbow[0]) / 2, 9);
  });
});

describe('盾构掘进 + 皮带出渣', () => {
  it('掘进位置 x(t) = x0 + v·t；10 s 生成渣土数 = ⌊10/0.22⌋ = 45；到终点停机 6 s 后开始下一程', () => {
    const o = { speed: 0.35, x0: -10, x1: 10, pause: 6 };
    expect(tbmStateAt(0, o).x).toBe(-10);
    expect(tbmStateAt(10, o).x).toBeCloseTo(-6.5, 12);
    expect(tbmStateAt(28.5, o).x).toBeCloseTo(-0.025, 12);
    expect(tbmStateAt(20 / 0.35, o)).toEqual({ x: 10, advancing: false, drives: 0 });
    expect(tbmStateAt(20 / 0.35 + 6.01, o).advancing).toBe(true);
    expect(tbmStateAt(20 / 0.35 + 6.01, o).drives).toBe(1);
    const sc = createTbmAdvanceScenario();
    for (let i = 0; i < 60 * 10; i++) sc.step(DT);
    expect(sc.metrics().muckSpawned).toBe(45);
    expect(sc.metrics().tbmX).toBeCloseTo(-10 + 0.35 * sc.timeSec, 12);
  });

  it('传送带地形：带面高程 0.7 → 2.2 m、带外平地、|y| 从 0.8 到 1.3 m 线性过渡成软侧壁', () => {
    expect(beltHeight(BELT_FRONT_X)).toBeCloseTo(BELT_FRONT_Z, 12);
    expect(beltHeight(0)).toBeCloseTo(1.4, 12);
    expect(BELT_TERRAIN(0, 0)).toBeCloseTo(beltHeight(0), 12);
    expect(BELT_TERRAIN(0, BELT_HALF_WIDTH)).toBeCloseTo(beltHeight(0), 12);
    expect(BELT_TERRAIN(0, BELT_HALF_WIDTH + 0.25)).toBeCloseTo(beltHeight(0) * 0.5, 12);
    expect(BELT_TERRAIN(0, BELT_HALF_WIDTH + 0.5)).toBe(0);
    expect(BELT_TERRAIN(BELT_BACK_X - 1, 0)).toBe(0);
    expect(BELT_TERRAIN(BELT_FRONT_X + 1, 0)).toBe(0);
    expect(beltHeight(BELT_BACK_X)).toBeCloseTo(2.2, 12);
  });

  it('出渣：30 s 后已有渣土送到带端（≥ 5）；带上的渣土向 −x 运动；总数不超过上限 140', () => {
    const sc = createTbmAdvanceScenario();
    let maxCount = 0;
    for (let i = 0; i < 60 * 30; i++) {
      sc.step(DT);
      maxCount = Math.max(maxCount, sc.world.bodies.length);
    }
    expect(sc.metrics().muckDelivered).toBeGreaterThanOrEqual(5);
    expect(maxCount).toBeLessThanOrEqual(140);
    // 带面接触的渣土向 −x 走：跟踪同一批渣土 1 s，每颗 x 减少 ≈ 带速 × 1 s = 1.6 m（仍在带上的那些）
    const onBelt = (b: { x: number; y: number; tag?: string; z: number; radius: number }): boolean =>
      b.tag === 'muck' && b.x > BELT_BACK_X + 2 && b.x < BELT_FRONT_X - 3
      && Math.abs(b.y) <= BELT_HALF_WIDTH + 0.2
      && Math.abs(b.z - b.radius - beltHeight(b.x)) < 0.08;       // 球顶正好在带面高度（不是落在带旁地面）
    for (let i = 0; i < 120; i++) sc.step(DT);
    const tracked = sc.world.bodies.filter((b) => onBelt(b));
    const x0 = tracked.map((b) => b.x);
    for (let i = 0; i < 60; i++) sc.step(DT);
    let moved = 0;
    for (let i = 0; i < tracked.length; i++) {
      const b = tracked[i];
      if (!onBelt(b)) continue;
      const dx = b.x - x0[i];
      expect(dx).toBeLessThan(-0.8);
      expect(dx).toBeGreaterThan(-2.4);
      moved++;
    }
    expect(moved).toBeGreaterThan(10);
    expect(allBodiesFinite(sc)).toBe(true);
  });

  it('90 s 后回收过最老的休眠渣土（recycled > 0）且送到的渣土 50 颗以上；部件含盾构 / 刀盘 / 皮带', () => {
    const sc = createTbmAdvanceScenario();
    for (let i = 0; i < 60 * 90; i++) sc.step(DT);
    const mt = sc.metrics();
    expect(mt.muckRecycled).toBeGreaterThan(0);
    expect(mt.muckDelivered).toBeGreaterThan(50);
    expect(mt.drives).toBe(1);
    const ids = sc.parts().map((p) => p.id);
    expect(ids).toContain('tbm-shield');
    expect(ids).toContain('tbm-cutterhead');
    expect(ids).toContain('tbm-belt');
    expect(ids).toContain('tbm-spoke-0');
    expectPartsWellFormed(sc, 15);
  });
});

describe('车队过桥', () => {
  it('一辆 30 t 车停在跨中 40 s：跨中挠度 = −m·g/(M·ω²) = −5.7521 mm（模态静力解，比值 −1 ± 1e-3）', () => {
    const sc = createVehicleConvoyScenario({ vehiclesPerDirection: 1, speedMps: 1e-6 });
    sc.solver.vehicles[0].positionM = 60;
    sc.solver.vehicles[1].positionM = -80;
    for (let i = 0; i < 60 * 40; i++) sc.step(DT);
    const mt = sc.metrics();
    expect(mt.staticEstimateMm).toBeCloseTo((30000 * G / (4.0e5 * (2 * Math.PI * 1.8) ** 2)) * 1000, 4);
    expect(mt.midspanDeflectionMm / mt.staticEstimateMm).toBeCloseTo(-1, 3);
  });

  it('两辆停在 55 m / 65 m：跨中挠度 = −2·静力值·sin(π·55/120) = −11.4058 mm（正弦模态叠加）', () => {
    const sc = createVehicleConvoyScenario({ vehiclesPerDirection: 2, speedMps: 1e-6 });
    sc.solver.vehicles[0].positionM = 55;
    sc.solver.vehicles[2].positionM = 65;
    sc.solver.vehicles[1].positionM = -80;
    sc.solver.vehicles[3].positionM = 200;
    for (let i = 0; i < 60 * 40; i++) sc.step(DT);
    const expected = -2 * sc.metrics().staticEstimateMm * Math.sin((Math.PI * 55) / 120);
    expect(sc.metrics().midspanDeflectionMm).toBeCloseTo(expected, 3);
  });

  it('缺省车队（双向各 3 辆 30 t）：有车上桥时跨中挠度向下；峰值在静力值的 2–8 倍之间；车辆贴着挠曲后的桥面', () => {
    const sc = createVehicleConvoyScenario();
    let peak = 0;
    let sawNegativeOnBridge = false;
    for (let i = 0; i < 60 * 70; i++) {
      sc.step(DT);
      const mt = sc.metrics();
      peak = Math.max(peak, Math.abs(mt.midspanDeflectionMm));
      if (mt.vehiclesOnBridge > 0 && mt.midspanDeflectionMm < -0.5) sawNegativeOnBridge = true;
      for (const b of sc.world.bodies) {
        // 车身半高 1.6：车底 = 路面高程（桥面含挠度），误差 < 2 cm
        expect(Math.abs(b.z - TRUCK_HALF[2] - sc.roadHeight(b.x))).toBeLessThan(0.02);
        // 车辆 x 与求解器位置同步
      }
    }
    expect(sawNegativeOnBridge).toBe(true);
    const staticMm = sc.metrics().staticEstimateMm;
    expect(peak).toBeGreaterThan(2 * staticMm);
    expect(peak).toBeLessThan(8 * staticMm);
    expect(sc.metrics().peakDeflectionMm).toBeCloseTo(peak, 6);
    expect(sc.metrics().naturalFreqHz).toBeCloseTo(1.8, 12);
    for (let i = 0; i < sc.solver.vehicles.length; i++) {
      expect(sc.world.bodies[i].x).toBeCloseTo(sc.solver.vehicles[i].positionM - 60, 12);
    }
  });

  it('车全部离开后挠度衰减：脉冲过桥 25 s 后跨中挠度 < 0.01 mm；活动刚体数 = 车辆数', () => {
    const sc = createVehicleConvoyScenario();
    for (const v of sc.solver.vehicles) v.speedMs = 0;
    sc.solver.vehicles[0].positionM = 20;
    sc.solver.vehicles[0].speedMs = 30;
    let peak = 0;
    for (let i = 0; i < 60 * 10; i++) {
      sc.step(DT);
      peak = Math.max(peak, Math.abs(sc.metrics().midspanDeflectionMm));
    }
    expect(peak).toBeGreaterThan(1);
    for (let i = 0; i < 60 * 25; i++) sc.step(DT);
    expect(Math.abs(sc.metrics().midspanDeflectionMm)).toBeLessThan(0.01);
    expect(sc.world.getStats().activeCount).toBe(sc.solver.vehicles.length);
    expect(sc.world.getStats().sleepingCount).toBe(0);
  });

  it('循环：车辆驶出区间一端后回到另一端，位置始终在循环区间内；桥面 40 段 + 引桥 + 桥台 + 路面 + 护栏', () => {
    const sc = createVehicleConvoyScenario();
    const [lo, hi] = sc.loopRangeM;
    expect(lo).toBe(-80 - 2 * 22 - 5);
    expect(hi).toBe(120 + 80 + 2 * 22 + 5);
    for (let i = 0; i < 60 * 40; i++) {
      sc.step(DT);
      for (const v of sc.solver.vehicles) {
        expect(v.positionM).toBeGreaterThanOrEqual(lo);
        expect(v.positionM).toBeLessThanOrEqual(hi);
      }
    }
    const ids = sc.parts().map((p) => p.id);
    expect(ids.filter((id) => /^deck-\d+$/.test(id)).length).toBe(DECK_NODE_COUNT - 1);
    for (const id of ['ramp--1', 'ramp-1', 'abutment--1', 'abutment-1', 'road--1', 'road-1']) expect(ids).toContain(id);
    expectPartsWellFormed(sc, 50);
    expect(sc.extent[2]).toBeGreaterThan(hi - 60);
    expect(sc.extent[0]).toBeLessThan(lo - 60);
  });
});

describe('几何小工具', () => {
  it('basisFromAxis：局部 Z = 给定轴、单位正交右手系；basisRotZ / basisRotY 把局部 X 转到预期方向', () => {
    for (const axis of [[3, 0, 0], [0, -2, 0], [1, 1, 1], [0, 0, 1], [0.2, -0.9, 0.1]] as EnuVec3[]) {
      const b = basisFromAxis(axis);
      const len = Math.hypot(axis[0], axis[1], axis[2]);
      expect(b[2]).toEqual([axis[0] / len, axis[1] / len, axis[2] / len]);
      expectOrthonormalBasis({ id: 'x', shape: 'cylinder', center: [0, 0, 0], size: [1, 1, 1], basis: b, color: [1, 1, 1] });
    }
    expect(() => basisFromAxis([0, 0, 0])).toThrow(RangeError);
    const rz = basisRotZ(Math.PI / 2);
    expect(rz[0][0]).toBeCloseTo(0, 12);
    expect(rz[0][1]).toBeCloseTo(1, 12);                         // 局部 X → 世界 +y
    expectOrthonormalBasis({ id: 'z', shape: 'box', center: [0, 0, 0], size: [1, 1, 1], basis: rz, color: [1, 1, 1] });
    expectOrthonormalBasis({ id: 'y', shape: 'box', center: [0, 0, 0], size: [1, 1, 1], basis: basisRotY(0.7), color: [1, 1, 1] });
  });

  it('cylinderBetween：中心 = 中点、长度 = 两点距、半径透传、轴向 = b − a', () => {
    const a: EnuVec3 = [1, 2, 3];
    const b: EnuVec3 = [4, 6, 3];
    const part = cylinderBetween('c', a, b, 0.3, [0.5, 0.5, 0.5]);
    expect(part.center).toEqual([2.5, 4, 3]);
    expect(part.size).toEqual([0.3, 0.3, 5]);
    expect(part.basis![2]).toEqual([0.6, 0.8, 0]);
  });
});
