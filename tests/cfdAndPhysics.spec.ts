import { describe, it, expect } from 'vitest';
import { LBM_D2Q9_STEP_WGSL, CFD_SLICE_RENDER_WGSL } from '../src/shaders/LbmComputeShader';
import { LbmCpuSolver, CfdWindField } from '../src/effect/CfdWindField';
import {
  RigidBodyWorld,
  createBuildingCollapseScenario,
  createLandslideScenario,
  BridgeLoadSolver,
} from '../src/physics/RigidBodyWorld';

describe('CfdWindField (LBM) & RigidBodyWorld', () => {
  it('LbmCpuSolver 全周期封闭盒运行 50 步保持严格质量守恒', () => {
    const solver = new LbmCpuSolver({ nx: 24, ny: 16, tau: 0.7, inletUx: 0.05, periodic: true });
    const m0 = solver.computeMacroscopic().totalMass;
    solver.step(50);
    const m1 = solver.computeMacroscopic().totalMass;
    expect(Math.abs(m1 - m0) / m0).toBeLessThan(1e-4);
    expect(LBM_D2Q9_STEP_WGSL).toContain('@compute @workgroup_size(8, 8, 1)');
    expect(CFD_SLICE_RENDER_WGSL).toContain('1.0 - uv.y * 2.0');
  });

  it('LbmCpuSolver 在建筑障碍物背风侧形成低速尾流区且全数值有限', () => {
    const solver = new LbmCpuSolver({ nx: 48, ny: 24, tau: 0.65, inletUx: 0.08, periodic: false });
    solver.addBoxObstacle(14, 9, 18, 15);
    solver.step(60);
    const field = solver.computeMacroscopic();

    for (let i = 0; i < field.speed.length; i++) {
      expect(Number.isFinite(field.speed[i])).toBe(true);
      expect(Number.isFinite(field.vorticity[i])).toBe(true);
    }
    // 障碍物正后方 (x=20..24, y=11..13) 尾流区流速显著低于入口流速 0.08
    let wakeSum = 0;
    let wakeCnt = 0;
    for (let y = 11; y <= 13; y++) {
      for (let x = 20; x <= 24; x++) {
        wakeSum += field.speed[y * field.nx + x];
        wakeCnt++;
      }
    }
    expect(wakeSum / wakeCnt).toBeLessThan(0.06);

    const cfd = new CfdWindField(null, { nx: 16, ny: 16 });
    expect(() => cfd.prepare()).not.toThrow();
    expect(() => cfd.destroy()).not.toThrow();
  });

  it('RigidBodyWorld 自由落体位移匹配解析解且落地反弹能量不增', () => {
    const world = new RigidBodyWorld({ gravity: 9.81, airDrag: 0, terrainHeightFn: () => 0 });
    const ball = world.addBody({ id: 'b1', x: 0, y: 0, z: 50, radius: 1, restitution: 0.6 });

    for (let i = 0; i < 100; i++) world.step(0.01); // t = 1.0 s
    // 理论下落 0.5 * 9.81 * 1^2 = 4.905 m → z ≈ 45.095 m
    expect(ball.z).toBeCloseTo(50 - 0.5 * 9.81, 0);

    // 继续下落撞地并反弹，记录总机械能不超过初始势能
    const initialEnergy = ball.mass * 9.81 * 49;
    for (let i = 0; i < 300; i++) world.step(0.01);
    const postEnergy = ball.mass * 9.81 * Math.max(0, ball.z - 1) + 0.5 * ball.mass * (ball.vz * ball.vz);
    expect(postEnergy).toBeLessThan(initialEnergy);
  });

  it('createBuildingCollapseScenario 与 createLandslideScenario 确定性可复现且无 NaN', () => {
    const c1 = createBuildingCollapseScenario({ floors: 4, colsX: 2, colsY: 2, seed: 99 });
    const c2 = createBuildingCollapseScenario({ floors: 4, colsX: 2, colsY: 2, seed: 99 });
    for (let i = 0; i < 60; i++) {
      c1.step(0.02);
      c2.step(0.02);
    }
    expect(c1.bodies.length).toBe(16);
    expect(c1.bodies[5].x).toBe(c2.bodies[5].x);
    expect(c1.bodies[5].z).toBe(c2.bodies[5].z);
    for (const b of c1.bodies) {
      expect(Number.isFinite(b.x) && Number.isFinite(b.z)).toBe(true);
    }

    const ls = createLandslideScenario({ rockCount: 16, barrierX: 35, seed: 123 });
    for (let i = 0; i < 200; i++) ls.step(0.02);
    const stats = ls.getStats();
    expect(stats.bodyCount).toBe(16);
    expect(Number.isFinite(stats.totalKineticEnergyJ)).toBe(true);
  });

  it('BridgeLoadSolver 车辆通过跨中产生最大向下挠度、驶离后阻尼衰减', () => {
    const bridge = new BridgeLoadSolver({ spanLengthM: 100, nodeCount: 21, dampingRatio: 0.12 });
    bridge.addVehicle({ id: 'truck-1', positionM: 0, speedMs: 20, massKg: 40_000 });

    let minDeflection = 0;
    // 5 秒通过 100 m 跨径
    for (let i = 0; i < 50; i++) {
      bridge.step(0.1);
      if (bridge.midspanDeflectionM < minDeflection) {
        minDeflection = bridge.midspanDeflectionM;
      }
    }
    expect(minDeflection).toBeLessThan(-0.005);
    // 简支梁两端支座挠度恒为 0
    expect(bridge.deflectionsM[0]).toBeCloseTo(0, 8);
    expect(bridge.deflectionsM[bridge.nodeCount - 1]).toBeCloseTo(0, 8);

    // 车辆驶离后 8 秒自由阻尼衰减
    for (let i = 0; i < 80; i++) bridge.step(0.1);
    expect(Math.abs(bridge.midspanDeflectionM)).toBeLessThan(Math.abs(minDeflection) * 0.25);
  });

  it('setObstacles 批量替换 solidMask 为矩形并集，reset 后总质量回到初值（< 0.5%）', () => {
    const solver = new LbmCpuSolver({ nx: 32, ny: 20, tau: 0.6, inletUx: 0.1 });
    solver.addBoxObstacle(2, 2, 5, 5);
    solver.step(80);
    const massInit = 32 * 20; // 构造时每格 ρ = 1
    solver.setObstacles([
      { x0: 10, y0: 8, x1: 14, y1: 12 },
      { x0: 20, y0: 3, x1: 22, y1: 16 },
    ]);
    solver.reset();
    const mass = (() => {
      let s = 0;
      const f = solver.getDistributionBuffer();
      for (let i = 0; i < f.length; i++) s += f[i];
      return s;
    })();
    expect(Math.abs(mass - massInit) / massInit).toBeLessThan(0.005);
    expect(solver.stepCount).toBe(0);
    for (let y = 0; y < 20; y++) {
      for (let x = 0; x < 32; x++) {
        const inA = x >= 10 && x <= 14 && y >= 8 && y <= 12;
        const inB = x >= 20 && x <= 22 && y >= 3 && y <= 16;
        expect(solver.solidMask[y * 32 + x]).toBe(inA || inB ? 1 : 0);
      }
    }
    // 再跑 60 步仍数值有限（新固壁不产生 NaN）
    solver.step(60);
    const field = solver.computeMacroscopic();
    expect(Number.isFinite(field.totalMass)).toBe(true);
    expect(Number.isFinite(field.maxSpeed)).toBe(true);

    // CfdWindField 包装：无 GPU 也不抛，CPU 侧 mask 同步
    const cfd = new CfdWindField(null, { nx: 32, ny: 20 });
    cfd.setObstacles([{ x0: 1, y0: 1, x1: 3, y1: 3 }]);
    expect(cfd.cpuSolver.solidMask[1 * 32 + 1]).toBe(1);
    expect(cfd.cpuSolver.solidMask[0]).toBe(0);
    expect(() => cfd.destroy()).not.toThrow();
  });
});
