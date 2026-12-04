/**
 * RigidBodyWorld - 100% 确定性、零外部 WASM 依赖的轻量地理空间工程物理底座。
 *
 * 在局部 ENU 米制坐标系（x=东，y=北，z=上）中运行，内置：
 * - 刚体动力学 + 地形高度场碰撞反弹/库仑摩擦 + 刚体球-球冲量碰撞；
 * - 建筑预破碎局部坍塌预设 (`createBuildingCollapseScenario`)；
 * - 山地滑坡滚石与防护坝拦截预设 (`createLandslideScenario`)；
 * - 桥梁移动车辆荷载一阶模态动力挠度求解器 (`BridgeLoadSolver`)。
 */

export type RigidBodyShape = 'sphere' | 'box';

export interface RigidBody {
  id: string;
  shape: RigidBodyShape;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  mass: number;
  radius: number;
  halfExtents?: [number, number, number];
  /** 弹性恢复系数 [0, 1]。 */
  restitution: number;
  /** 表面滑动摩擦系数 [0, 1]。 */
  friction: number;
  isStatic: boolean;
  sleeping: boolean;
  /** 可选业务标签（如楼层、是否被拦截）。 */
  tag?: string;
}

export interface PhysicsWorldStats {
  timeSec: number;
  bodyCount: number;
  activeCount: number;
  sleepingCount: number;
  totalKineticEnergyJ: number;
  maxSpeedMs: number;
}

export type LocalTerrainFn = (xMeters: number, yMeters: number) => number;

export interface RigidBodyWorldOptions {
  gravity?: number;
  airDrag?: number;
  terrainHeightFn?: LocalTerrainFn;
  /** 可选防护拦截墙（x = wallX, z <= wallTopZ）。 */
  barrierWall?: { x: number; topZ: number; yMin: number; yMax: number; restitution?: number };
}

/** 确定性 PRNG（Mulberry32），保证不同机器/运行完全可复现。 */
function seededRandom(seed: number): () => number {
  let a = (seed >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 确定性刚体物理世界。 */
export class RigidBodyWorld {
  gravity: number;
  airDrag: number;
  terrainHeightFn: LocalTerrainFn;
  barrierWall?: { x: number; topZ: number; yMin: number; yMax: number; restitution?: number };

  readonly bodies: RigidBody[] = [];
  private _timeSec = 0;

  constructor(options?: RigidBodyWorldOptions) {
    this.gravity = Number.isFinite(options?.gravity) ? options!.gravity! : 9.81;
    this.airDrag = Number.isFinite(options?.airDrag) ? Math.max(0, options!.airDrag!) : 0.02;
    this.terrainHeightFn = options?.terrainHeightFn ?? (() => 0);
    this.barrierWall = options?.barrierWall;
  }

  get timeSec(): number {
    return this._timeSec;
  }

  addBody(body: Partial<RigidBody> & { id: string; x: number; y: number; z: number }): RigidBody {
    const rb: RigidBody = {
      id: body.id,
      shape: body.shape ?? 'sphere',
      x: body.x,
      y: body.y,
      z: body.z,
      vx: body.vx ?? 0,
      vy: body.vy ?? 0,
      vz: body.vz ?? 0,
      mass: Math.max(1e-3, body.mass ?? 1),
      radius: Math.max(1e-3, body.radius ?? 0.5),
      halfExtents: body.halfExtents,
      restitution: Math.max(0, Math.min(1, body.restitution ?? 0.45)),
      friction: Math.max(0, Math.min(1, body.friction ?? 0.35)),
      isStatic: body.isStatic ?? false,
      sleeping: body.sleeping ?? false,
      tag: body.tag,
    };
    this.bodies.push(rb);
    return rb;
  }

  /** 推进一个固定时间步 `dt`（秒）。 */
  step(dt: number): void {
    if (!Number.isFinite(dt) || dt <= 0) return;
    const clampedDt = Math.min(0.05, dt);
    this._timeSec += clampedDt;
    const dragFactor = Math.max(0, 1 - this.airDrag * clampedDt);

    // 1) 重力与半隐式欧拉积分 + 地形与拦截墙碰撞
    for (const b of this.bodies) {
      if (b.isStatic || b.sleeping) continue;

      b.vz -= this.gravity * clampedDt;
      b.vx *= dragFactor;
      b.vy *= dragFactor;
      b.vz *= dragFactor;

      b.x += b.vx * clampedDt;
      b.y += b.vy * clampedDt;
      b.z += b.vz * clampedDt;

      // 地形高度与数值法线碰撞
      const groundZ = this.terrainHeightFn(b.x, b.y);
      const halfH = b.shape === 'box' && b.halfExtents ? b.halfExtents[2] : b.radius;
      if (b.z - halfH < groundZ) {
        const eps = 0.5;
        const dhdx = (this.terrainHeightFn(b.x + eps, b.y) - this.terrainHeightFn(b.x - eps, b.y)) / (2 * eps);
        const dhdy = (this.terrainHeightFn(b.x, b.y + eps) - this.terrainHeightFn(b.x, b.y - eps)) / (2 * eps);
        const invN = 1 / Math.hypot(-dhdx, -dhdy, 1);
        const nx = -dhdx * invN;
        const ny = -dhdy * invN;
        const nz = invN;

        b.z = groundZ + halfH;
        const vn = b.vx * nx + b.vy * ny + b.vz * nz;
        if (vn < 0) {
          const jn = -(1 + b.restitution) * vn;
          b.vx += jn * nx;
          b.vy += jn * ny;
          b.vz += jn * nz;

          // 切向摩擦衰减
          const newVn = b.vx * nx + b.vy * ny + b.vz * nz;
          const vtx = b.vx - newVn * nx;
          const vty = b.vy - newVn * ny;
          const vtz = b.vz - newVn * nz;
          const keep = Math.max(0, 1 - b.friction * 0.5);
          b.vx = newVn * nx + vtx * keep;
          b.vy = newVn * ny + vty * keep;
          b.vz = newVn * nz + vtz * keep;
        }

        // 近静止平地休眠判定
        const spd = Math.hypot(b.vx, b.vy, b.vz);
        if (spd < 0.08 && Math.hypot(dhdx, dhdy) < 0.05) {
          b.vx = 0;
          b.vy = 0;
          b.vz = 0;
          b.sleeping = true;
        }
      }

      // 防护拦截墙碰撞
      if (this.barrierWall) {
        const w = this.barrierWall;
        if (b.y >= w.yMin && b.y <= w.yMax && b.z - halfH <= w.topZ) {
          if (b.x + b.radius >= w.x && b.x - b.radius <= w.x + 1.5 && b.vx > 0) {
            b.x = w.x - b.radius;
            b.vx = -b.vx * (w.restitution ?? 0.25);
            b.vy *= 0.6;
            b.tag = 'intercepted';
          }
        }
      }
    }

    // 2) 刚体间球包围体碰撞解算
    const n = this.bodies.length;
    for (let i = 0; i < n; i++) {
      const a = this.bodies[i];
      for (let j = i + 1; j < n; j++) {
        const b = this.bodies[j];
        if ((a.isStatic || a.sleeping) && (b.isStatic || b.sleeping)) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const minDist = a.radius + b.radius;
        const distSq = dx * dx + dy * dy + dz * dz;
        if (distSq <= 1e-12 || distSq >= minDist * minDist) continue;

        const dist = Math.sqrt(distSq);
        const nx = dx / dist;
        const ny = dy / dist;
        const nz = dz / dist;
        const overlap = minDist - dist;

        const invA = a.isStatic ? 0 : 1 / a.mass;
        const invB = b.isStatic ? 0 : 1 / b.mass;
        const invSum = invA + invB;
        if (invSum <= 0) continue;

        a.x -= nx * overlap * (invA / invSum);
        a.y -= ny * overlap * (invA / invSum);
        a.z -= nz * overlap * (invA / invSum);
        b.x += nx * overlap * (invB / invSum);
        b.y += ny * overlap * (invB / invSum);
        b.z += nz * overlap * (invB / invSum);

        const rvx = b.vx - a.vx;
        const rvy = b.vy - a.vy;
        const rvz = b.vz - a.vz;
        const velAlongN = rvx * nx + rvy * ny + rvz * nz;
        if (velAlongN < 0) {
          const e = Math.min(a.restitution, b.restitution);
          const jImp = (-(1 + e) * velAlongN) / invSum;
          if (!a.isStatic) {
            a.vx -= jImp * invA * nx;
            a.vy -= jImp * invA * ny;
            a.vz -= jImp * invA * nz;
            a.sleeping = false;
          }
          if (!b.isStatic) {
            b.vx += jImp * invB * nx;
            b.vy += jImp * invB * ny;
            b.vz += jImp * invB * nz;
            b.sleeping = false;
          }
        }
      }
    }
  }

  getStats(): PhysicsWorldStats {
    let activeCount = 0;
    let sleepingCount = 0;
    let totalKE = 0;
    let maxSpeed = 0;
    for (const b of this.bodies) {
      if (b.isStatic) continue;
      if (b.sleeping) sleepingCount++;
      else activeCount++;
      const spd = Math.hypot(b.vx, b.vy, b.vz);
      totalKE += 0.5 * b.mass * spd * spd;
      if (spd > maxSpeed) maxSpeed = spd;
    }
    return {
      timeSec: this._timeSec,
      bodyCount: this.bodies.length,
      activeCount,
      sleepingCount,
      totalKineticEnergyJ: totalKE,
      maxSpeedMs: maxSpeed,
    };
  }
}

export interface BuildingCollapseOptions {
  floors?: number;
  colsX?: number;
  colsY?: number;
  blockSizeM?: number;
  blastImpulse?: number;
  seed?: number;
}

/** 建筑预破碎局部坍塌确定性场景构造器。 */
export function createBuildingCollapseScenario(options?: BuildingCollapseOptions): RigidBodyWorld {
  const floors = Math.max(2, Math.min(12, Math.floor(options?.floors ?? 5)));
  const colsX = Math.max(2, Math.min(6, Math.floor(options?.colsX ?? 3)));
  const colsY = Math.max(2, Math.min(6, Math.floor(options?.colsY ?? 3)));
  const size = Math.max(1, options?.blockSizeM ?? 3.0);
  const impulse = Math.max(0, options?.blastImpulse ?? 12.0);
  const rand = seededRandom(options?.seed ?? 2026);

  const world = new RigidBodyWorld({ gravity: 9.81, airDrag: 0.04, terrainHeightFn: () => 0 });
  const blastX = 0;
  const blastY = 0;
  const blastZ = size * 0.5;

  let id = 0;
  for (let f = 0; f < floors; f++) {
    for (let ix = 0; ix < colsX; ix++) {
      for (let iy = 0; iy < colsY; iy++) {
        const x = (ix - (colsX - 1) * 0.5) * size * 1.05;
        const y = (iy - (colsY - 1) * 0.5) * size * 1.05;
        const z = (f + 0.5) * size;
        const dx = x - blastX;
        const dy = y - blastY;
        const dz = z - blastZ;
        const dist = Math.max(1.0, Math.hypot(dx, dy, dz));
        const atten = impulse / (1 + 0.18 * dist * dist);

        world.addBody({
          id: `block-${id++}`,
          shape: 'box',
          x,
          y,
          z,
          vx: (dx / dist) * atten + (rand() - 0.5) * 1.2,
          vy: (dy / dist) * atten + (rand() - 0.5) * 1.2,
          vz: Math.max(0, (dz / dist) * atten * 0.5) + rand() * 0.8,
          mass: 2500,
          radius: size * 0.5,
          halfExtents: [size * 0.5, size * 0.5, size * 0.5],
          restitution: 0.25,
          friction: 0.55,
          tag: `floor-${f}`,
        });
      }
    }
  }
  return world;
}

export interface LandslideOptions {
  rockCount?: number;
  slopeAngleDeg?: number;
  barrierX?: number;
  barrierHeightM?: number;
  seed?: number;
}

/** 山地滑坡滚石与防护坝拦截确定性场景构造器。 */
export function createLandslideScenario(options?: LandslideOptions): RigidBodyWorld {
  const count = Math.max(4, Math.min(80, Math.floor(options?.rockCount ?? 24)));
  const slopeRad = (Math.max(10, Math.min(50, options?.slopeAngleDeg ?? 28)) * Math.PI) / 180;
  const tanSlope = Math.tan(slopeRad);
  const barrierX = options?.barrierX ?? 45;
  const barrierHeight = options?.barrierHeightM ?? 6;
  const rand = seededRandom(options?.seed ?? 777);

  // x 从 0 向 +x 下坡，超过 barrierX 后渐缓成平谷
  const terrainHeightFn: LocalTerrainFn = (x, y) => {
    const base = x < barrierX ? (barrierX - x) * tanSlope : 0;
    const undulation = 0.6 * Math.sin(y * 0.15) * Math.cos(x * 0.08);
    return Math.max(0, base + undulation);
  };

  const world = new RigidBodyWorld({
    gravity: 9.81,
    airDrag: 0.015,
    terrainHeightFn,
    barrierWall: { x: barrierX, topZ: barrierHeight, yMin: -25, yMax: 25, restitution: 0.2 },
  });

  for (let i = 0; i < count; i++) {
    const x = 2 + rand() * 14;
    const y = (rand() - 0.5) * 24;
    const radius = 0.6 + rand() * 0.9;
    const z = terrainHeightFn(x, y) + radius + 0.5 + rand() * 2.0;
    world.addBody({
      id: `rock-${i}`,
      shape: 'sphere',
      x,
      y,
      z,
      vx: 1.5 + rand() * 2.0,
      vy: (rand() - 0.5) * 1.0,
      vz: 0,
      mass: 800 * radius * radius * radius,
      radius,
      restitution: 0.35,
      friction: 0.25,
      tag: 'sliding',
    });
  }
  return world;
}

export interface BridgeVehicle {
  id: string;
  /** 沿桥跨纵向位置（米，0..spanLengthM）。 */
  positionM: number;
  speedMs: number;
  massKg: number;
}

export interface BridgeLoadOptions {
  /** 桥跨长度（米）。Default: 120 */
  spanLengthM?: number;
  /** 桥面离散采样节点数。Default: 41 */
  nodeCount?: number;
  /** 抗弯刚度 EI（N·m²）。Default: 4.5e10 */
  flexuralRigidityEI?: number;
  /** 一阶固有频率（Hz）。Default: 1.8 */
  naturalFreqHz?: number;
  /** 粘性阻尼比 ζ。Default: 0.05 */
  dampingRatio?: number;
  /** 桥跨等效广义质量（kg）。Default: 4.0e5 */
  modalMassKg?: number;
}

/**
 * 桥梁车辆移动荷载与一阶模态结构振动解析求解器：
 * 采用简支梁正弦模态 `φ(x) = sin(πx / L)` 与广义阻尼谐振方程精确求解实时跨面挠度。
 */
export class BridgeLoadSolver {
  readonly spanLengthM: number;
  readonly nodeCount: number;
  readonly flexuralRigidityEI: number;
  readonly omegaN: number;
  readonly dampingRatio: number;
  readonly modalMassKg: number;
  readonly vehicles: BridgeVehicle[] = [];
  readonly deflectionsM: Float32Array;

  /** 一阶模态广义坐标 q(t) 与速度 dq/dt（向下挠度为负）。 */
  private _q = 0;
  private _qd = 0;
  private _timeSec = 0;

  constructor(options?: BridgeLoadOptions) {
    this.spanLengthM = Math.max(10, options?.spanLengthM ?? 120);
    this.nodeCount = Math.max(5, Math.min(201, Math.floor(options?.nodeCount ?? 41)));
    this.flexuralRigidityEI = Math.max(1e6, options?.flexuralRigidityEI ?? 4.5e10);
    this.omegaN = 2 * Math.PI * Math.max(0.2, options?.naturalFreqHz ?? 1.8);
    this.dampingRatio = Math.max(0.005, Math.min(0.95, options?.dampingRatio ?? 0.05));
    this.modalMassKg = Math.max(1e4, options?.modalMassKg ?? 4.0e5);
    this.deflectionsM = new Float32Array(this.nodeCount);
  }

  get timeSec(): number {
    return this._timeSec;
  }

  get midspanDeflectionM(): number {
    return this._q;
  }

  addVehicle(v: BridgeVehicle): void {
    this.vehicles.push({ ...v });
  }

  step(dt: number): Float32Array {
    if (!Number.isFinite(dt) || dt <= 0) return this.deflectionsM;
    const substeps = Math.max(1, Math.ceil(dt / 0.005));
    const h = dt / substeps;
    const g = 9.81;

    for (let s = 0; s < substeps; s++) {
      this._timeSec += h;
      let modalForce = 0;
      for (const v of this.vehicles) {
        v.positionM += v.speedMs * h;
        if (v.positionM >= 0 && v.positionM <= this.spanLengthM) {
          const phi = Math.sin((Math.PI * v.positionM) / this.spanLengthM);
          // 车辆重力产生向下（负向）广义激振力
          modalForce -= v.massKg * g * phi;
        }
      }
      // 模态方程：q'' + 2ζω q' + ω² q = F_modal / M_modal
      const qdd =
        modalForce / this.modalMassKg -
        2 * this.dampingRatio * this.omegaN * this._qd -
        this.omegaN * this.omegaN * this._q;
      this._qd += qdd * h;
      this._q += this._qd * h;
    }

    for (let i = 0; i < this.nodeCount; i++) {
      const frac = i / (this.nodeCount - 1);
      this.deflectionsM[i] = this._q * Math.sin(Math.PI * frac);
    }
    return this.deflectionsM;
  }
}
