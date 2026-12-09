import { describe, expect, it } from 'vitest';
import { Camera } from '../../src/scene/Camera';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Matrix4 } from '../../src/math/Matrix4';
import { Frustum } from '../../src/renderer/Frustum';
import type { BoundingSphere, Primitive } from '../../src/scene/Primitive';
import type { Context } from '../../src/renderer/Context';
import {
  SHADOW_CASCADE_COUNT,
  SHADOW_CASTER_CULL_MARGIN,
  ShadowMap,
  cullShadowCaster,
} from '../../src/shadow/ShadowMap';
import type { ShadowCasterCull } from '../../src/shadow/ShadowMap';

/**
 * shadowCasterCulling.spec.ts – 级联阴影的 caster 视锥裁剪（ShadowMap.casterCulling）。
 *
 * 背景（2026-12-08）：ShadowMap.execute 对每个级联把全部 caster 画一遍（无视锥、无范围
 * 判断）。改法：每级联用本帧的光源正交 view-proj 提一次 Frustum，caster 包围球完全在
 * 盒外就不进该级联的深度 pass。宁可多画，不能漏画（漏画 = 阴影消失）：球半径加一个保守
 * 余量 SHADOW_CASTER_CULL_MARGIN（4 m），跨边界的球照画。
 *
 * 夹具：手搭轴对齐正交盒（光源沿 +z 看；世界盒 [c−h, c+h]，x/y → NDC [−1,1]，
 * z → [0,1]，与 fitLightOrtho 的深度约定一致）→ 盒面位置解析可知，不依赖 updateFrame 的
 * 拟合细节。注意仓库的 Frustum（Gribb-Hartmann，近平面取 row3 + row2）是 GL 的 [−1,1]
 * 约定：对 WebGPU 的 [0,1] 深度，近平面落在 z′ = −1——比真实盒面向太阳方向多放两个盒深
 * （保守，只会多画）；远平面 z′ ≤ 1 精确。
 *
 * 三件事：
 *   ① 纯函数 cullShadowCaster：球心在盒内 → draw；远在盒外（100 km）→ culled；球心在
 *      盒外但球搭进盒内 → draw；余量边界（4 m）两侧；近平面的保守外扩；show = false /
 *      半透明 → skip（不算 culled）；
 *   ② 记录型桩 device + 桩 caster 跑 ShadowMap.execute：每级联用自己的矩阵（drawShadow
 *      收到的是本级联的 bind group）、debugDrawCallCount 只计真正调用 drawShadow 的次数、
 *      debugCastersDrawn / debugCastersCulled 的数值、每帧清零、casterCulling = false 回到
 *      全画、隐藏 caster 不计「已裁」；
 *   ③ 真 updateFrame 拟合的级联矩阵：每个「会画」的 caster 在 3 个级联里要么画要么裁
 *      （drawn + culled = 会画数 × 3），视轴上的点落在对应级联，100 km 侧外的全裁。
 */

// node 环境无 WebGPU 全局枚举（ShadowMap.prepare 读 usage 位标志；范式照 tests/scene/backgroundColor.spec.ts）
const g = globalThis as unknown as Record<string, unknown>;
g.GPUTextureUsage ??= {
  TEXTURE_BINDING: 0x08, COPY_DST: 0x04, RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x02,
};
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= {
  MAP_READ: 0x01, VERTEX: 0x20, INDEX: 0x10, UNIFORM: 0x40,
  COPY_DST: 0x08, COPY_SRC: 0x04, STORAGE: 0x80,
};

const ES = Camera.EARTH_SCALE;
/** 米 → 归一化 ECEF。 */
const m = (metres: number): number => metres / ES;

/**
 * 轴对齐正交盒（列主序 view-proj）：世界盒 [c−h, c+h]³ → x/y ∈ [−1,1]、z ∈ [0,1]。
 * x′ = (x − cx)/h；z′ = (z − (cz − h)) / (2h)。Frustum 提出来的六个面：
 * x ≥ cx−h、x ≤ cx+h、y ≥ cy−h、y ≤ cy+h、z ≤ cz+h（精确）、z ≥ cz−3h（GL 近平面，保守）。
 */
function orthoBox(center: Cartesian3, halfMetres: number): Matrix4 {
  const h = m(halfMetres);
  const zNear = center.z - h;
  return Matrix4.fromArray(new Float32Array([
    1 / h, 0, 0, 0,
    0, 1 / h, 0, 0,
    0, 0, 1 / (2 * h), 0,
    -center.x / h, -center.y / h, -zNear / (2 * h), 1,
  ]));
}

/** cullShadowCaster 的入参形状（Primitive 的三个公开面：show / translucent / boundingSphere）。 */
type CasterLike = Pick<Primitive, 'show' | 'translucent' | 'boundingSphere'>;

/** 球心（米，世界轴）+ 半径（米）的 caster。 */
function sphereAt(xM: number, yM: number, zM: number, radiusM: number, state: Partial<Pick<CasterLike, 'show' | 'translucent'>> = {}): CasterLike {
  return {
    show: state.show ?? true,
    translucent: state.translucent ?? false,
    boundingSphere: { center: new Cartesian3(m(xM), m(yM), m(zM)), radius: m(radiusM) },
  };
}

// ── ① 纯函数 ─────────────────────────────────────────────────────────────────

describe('① cullShadowCaster：球测试保守（搭边就画），隐藏 / 半透明是 skip 不是 culled', () => {
  const ORIGIN = new Cartesian3(0, 0, 0);
  const frustum = Frustum.fromViewProjection(orthoBox(ORIGIN, 1000));
  const decide = (caster: CasterLike): ShadowCasterCull => cullShadowCaster(caster, frustum);

  it('余量常量 = 4 m / EARTH_SCALE（归一化），为正', () => {
    expect(SHADOW_CASTER_CULL_MARGIN).toBe(4 / ES);
    expect(SHADOW_CASTER_CULL_MARGIN).toBeGreaterThan(0);
  });

  it('球心在盒中心 → draw', () => {
    expect(decide(sphereAt(0, 0, 0, 10))).toBe('draw');
    expect(decide(sphereAt(0, 0, 0, 0))).toBe('draw');
    // 盒内四个象限 + 深度的两端
    expect(decide(sphereAt(900, -900, 900, 50))).toBe('draw');
    expect(decide(sphereAt(-900, 900, -900, 50))).toBe('draw');
  });

  it('球远在盒外（沿任一轴偏出 100 km，半径 10 m）→ culled', () => {
    expect(decide(sphereAt(100_000, 0, 0, 10))).toBe('culled');
    expect(decide(sphereAt(-100_000, 0, 0, 10))).toBe('culled');
    expect(decide(sphereAt(0, 100_000, 0, 10))).toBe('culled');
    expect(decide(sphereAt(0, -100_000, 0, 10))).toBe('culled');
    expect(decide(sphereAt(0, 0, 100_000, 10))).toBe('culled'); // 远平面之外
    expect(decide(sphereAt(0, 0, -100_000, 10))).toBe('culled'); // 太阳方向、保守近平面之外
  });

  it('球心在盒外但球搭进盒内（跨边界）→ draw（保守）', () => {
    expect(decide(sphereAt(1005, 0, 0, 10))).toBe('draw'); // +x 面外 5 m，半径 10 m
    expect(decide(sphereAt(-1005, 0, 0, 10))).toBe('draw');
    expect(decide(sphereAt(0, 1005, 0, 10))).toBe('draw');
    expect(decide(sphereAt(0, -1005, 0, 10))).toBe('draw');
    expect(decide(sphereAt(0, 0, 1005, 10))).toBe('draw'); // 远平面侧：中心在盒外 5 m
    // 只差一点点也要画：球面与盒面相切（中心外移恰一个半径）
    expect(decide(sphereAt(1010, 0, 0, 10))).toBe('draw');
  });

  it('余量：球面离盒面 4 m 以内仍画（半径 + 4 m），超过 4 m 才裁', () => {
    // 半径 0 的球落在盒面上 / 面外 3 m → 在余量内 → 画
    expect(decide(sphereAt(1000, 0, 0, 0))).toBe('draw');
    expect(decide(sphereAt(1003, 0, 0, 0))).toBe('draw');
    // 面外 5 m > 余量 4 m → 裁
    expect(decide(sphereAt(1005, 0, 0, 0))).toBe('culled');
    // 半径 10 m：中心外移 13 m（球面离盒面 3 m）→ 画；外移 15 m（离 5 m）→ 裁
    expect(decide(sphereAt(1013, 0, 0, 10))).toBe('draw');
    expect(decide(sphereAt(1015, 0, 0, 10))).toBe('culled');
  });

  it('近平面按 GL 约定提取：太阳方向多放两个盒深（z ≥ cz − 3h）——这一段里的照画，再远才裁；远平面精确', () => {
    const h = 1000;
    expect(decide(sphereAt(0, 0, -2990, 10))).toBe('draw'); // 真实盒面是 −1000 m，这里已经在外 1990 m
    expect(decide(sphereAt(0, 0, -(3 * h) + 10, 10))).toBe('draw'); // 保守近平面上
    expect(decide(sphereAt(0, 0, -(3 * h) - 20, 10))).toBe('culled'); // 保守近平面之外 20 m > 10 + 4
    // 远平面没有外扩：盒面 +1000 m，外侧 4 m 余量之外就裁
    expect(decide(sphereAt(0, 0, 1013, 10))).toBe('draw');
    expect(decide(sphereAt(0, 0, 1015, 10))).toBe('culled');
  });

  it('show = false / 半透明 → skip（在盒内、盒外都是），不计 culled；drawShadow 自己会早退', () => {
    expect(decide(sphereAt(0, 0, 0, 10, { show: false }))).toBe('skip');
    expect(decide(sphereAt(100_000, 0, 0, 10, { show: false }))).toBe('skip');
    expect(decide(sphereAt(0, 0, 0, 10, { translucent: true }))).toBe('skip');
    expect(decide(sphereAt(100_000, 0, 0, 10, { translucent: true }))).toBe('skip');
    // show = true 且不透明才是「会画」
    expect(decide(sphereAt(0, 0, 0, 10, { show: true, translucent: false }))).toBe('draw');
  });

  it('盒不在原点：判定跟着平移（盒心 10 km 处，±1 km）', () => {
    const shifted = Frustum.fromViewProjection(orthoBox(new Cartesian3(m(10_000), 0, 0), 1000));
    expect(cullShadowCaster(sphereAt(10_000, 0, 0, 10), shifted)).toBe('draw');
    expect(cullShadowCaster(sphereAt(11_005, 0, 0, 10), shifted)).toBe('draw'); // +x 面外 5 m，搭边
    expect(cullShadowCaster(sphereAt(0, 0, 0, 10), shifted)).toBe('culled'); // 原点离这个盒 9 km
    // 面外 25 m > 半径 10 m + 余量 4 m（留出余量：f32 平面系数在 11 km 处误差可到 ~1 m）
    expect(cullShadowCaster(sphereAt(11_025, 0, 0, 10), shifted)).toBe('culled');
  });

  it('退化矩阵（全零，updateFrame 从未跑过）：平面系数全 0 → 距离恒 0 ≥ −半径 → 一律 draw（只会多画）', () => {
    const degenerate = Frustum.fromViewProjection(new Matrix4());
    expect(cullShadowCaster(sphereAt(0, 0, 0, 0), degenerate)).toBe('draw');
    expect(cullShadowCaster(sphereAt(100_000, 0, 0, 0), degenerate)).toBe('draw');
  });
});

// ── ② ShadowMap.execute：计数与每级联的矩阵 ─────────────────────────────────

/** 带调用记录的桩 caster：drawShadow 记下收到的级联 bind group 标签。 */
interface CasterStub extends CasterLike {
  calls: string[];
  drawShadow(_pass: GPURenderPassEncoder, shadowCameraGroup: { label?: string }): void;
}
function stubCaster(xM: number, yM: number, zM: number, radiusM: number, state: Partial<Pick<CasterLike, 'show' | 'translucent'>> = {}): CasterStub {
  const stub: CasterStub = { ...sphereAt(xM, yM, zM, radiusM, state), calls: [], drawShadow: () => undefined };
  stub.drawShadow = (_pass, shadowCameraGroup) => { stub.calls.push(shadowCameraGroup.label ?? ''); };
  return stub;
}
const asPrimitive = (caster: CasterStub): Primitive => caster as unknown as Primitive;

interface ShadowHarness {
  context: Context;
  encoder: GPUCommandEncoder;
  /** encoder 上 beginRenderPass 的 label，按编码顺序。 */
  labels: string[];
}

/** 能跑通 ShadowMap.prepare + execute 的记录型桩（纹理 / 缓冲 / 管线全是轻量对象）。 */
function makeShadowHarness(): ShadowHarness {
  const labels: string[] = [];
  const device = {
    createBuffer: (d: GPUBufferDescriptor) => ({ label: d.label ?? '', destroy: () => undefined }),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: (d: GPUBindGroupDescriptor) => ({ label: d.label ?? '' }),
  };
  const passStub = { setPipeline: () => undefined, setBindGroup: () => undefined, end: () => undefined };
  const encoder = {
    beginRenderPass: (desc: GPURenderPassDescriptor) => { labels.push(desc.label ?? ''); return passStub; },
  } as unknown as GPUCommandEncoder;
  const context = {
    device,
    writeBuffer: () => undefined,
    createSampler: () => ({}),
  } as unknown as Context;
  return { context, encoder, labels };
}

const opaquePipeline = (): GPURenderPipeline =>
  ({ label: 'OpaquePipeline', getBindGroupLayout: () => ({}) }) as unknown as GPURenderPipeline;

/**
 * 按下标写入级联的光源 view-proj（绕开 updateFrame 的拟合，盒位置可知）。没给的级联保持
 * 初始的全零矩阵。
 */
function setCascadeBoxes(shadow: ShadowMap, boxes: Matrix4[]): void {
  const viewProjs = (shadow as unknown as { _viewProjs: Matrix4[] })._viewProjs;
  expect(viewProjs).toHaveLength(SHADOW_CASCADE_COUNT);
  boxes.forEach((box, i) => { viewProjs[i] = box; });
}

const CASCADE_PASSES = ['Shadow.CascadeDepth[0]', 'Shadow.CascadeDepth[1]', 'Shadow.CascadeDepth[2]'];

describe('② ShadowMap.execute：每级联按自己的矩阵裁剪，计数口径明确', () => {
  it('缺省 casterCulling = true；三个级联各用各的盒：drawShadow 只收到球所在级联的 bind group', () => {
    const h = makeShadowHarness();
    const shadow = new ShadowMap(h.context);
    expect(shadow.casterCulling).toBe(true);
    shadow.enabled = true;
    setCascadeBoxes(shadow, [
      orthoBox(new Cartesian3(0, 0, 0), 1000),
      orthoBox(new Cartesian3(m(10_000), 0, 0), 1000),
      orthoBox(new Cartesian3(m(20_000), 0, 0), 1000),
    ]);
    const inBox0 = stubCaster(0, 0, 0, 10);
    const inBox1 = stubCaster(10_000, 0, 0, 10);
    const straddleBox2 = stubCaster(21_005, 0, 0, 10); // 盒 2 的 +x 面外 5 m，半径 10 m → 搭边
    const farAway = stubCaster(100_000, 0, 0, 10);
    const hidden = stubCaster(0, 0, 0, 10, { show: false });
    const translucent = stubCaster(100_000, 0, 0, 10, { translucent: true });
    for (const c of [inBox0, inBox1, straddleBox2, farAway, hidden, translucent]) shadow.addCaster(asPrimitive(c));

    shadow.execute(h.encoder, opaquePipeline);

    expect(h.labels).toEqual(CASCADE_PASSES);
    expect(inBox0.calls).toEqual(['Shadow.CascadeBG0']);
    expect(inBox1.calls).toEqual(['Shadow.CascadeBG1']);
    expect(straddleBox2.calls).toEqual(['Shadow.CascadeBG2']);
    expect(farAway.calls).toEqual([]);
    // 隐藏 / 半透明：裁剪开着时不再交给 drawShadow（它自己也会早退）
    expect(hidden.calls).toEqual([]);
    expect(translucent.calls).toEqual([]);
    // 会画的 4 个 caster × 3 级联 = 12 次判定：画 3（各在自己的级联）、裁 9（inBox0 2 + inBox1 2
    // + straddleBox2 2 + farAway 3）；隐藏 / 半透明不计入任何一个
    expect(shadow.debugCastersDrawn).toBe(3);
    expect(shadow.debugCastersCulled).toBe(9);
    // debugDrawCallCount 仍是「真正调用 drawShadow 的次数」（累计）；深度 pass 3 个
    expect(shadow.debugDrawCallCount).toBe(3);
    expect(shadow.debugDepthPassCount).toBe(3);

    // 第二帧：本帧计数不累加，累计计数继续加
    shadow.execute(h.encoder, opaquePipeline);
    expect(shadow.debugCastersDrawn).toBe(3);
    expect(shadow.debugCastersCulled).toBe(9);
    expect(shadow.debugDrawCallCount).toBe(6);
    expect(shadow.debugDepthPassCount).toBe(6);
    expect(inBox0.calls).toEqual(['Shadow.CascadeBG0', 'Shadow.CascadeBG0']);
    expect(hidden.calls).toEqual([]);
  });

  it('casterCulling = false：旧行为——每个 caster 每级联都交给 drawShadow（含隐藏 / 半透明），culled = 0', () => {
    const h = makeShadowHarness();
    const shadow = new ShadowMap(h.context);
    shadow.enabled = true;
    shadow.casterCulling = false;
    setCascadeBoxes(shadow, [
      orthoBox(new Cartesian3(0, 0, 0), 1000),
      orthoBox(new Cartesian3(m(10_000), 0, 0), 1000),
      orthoBox(new Cartesian3(m(20_000), 0, 0), 1000),
    ]);
    const inBox0 = stubCaster(0, 0, 0, 10);
    const farAway = stubCaster(100_000, 0, 0, 10);
    const hidden = stubCaster(0, 0, 0, 10, { show: false });
    for (const c of [inBox0, farAway, hidden]) shadow.addCaster(asPrimitive(c));

    shadow.execute(h.encoder, opaquePipeline);

    expect(h.labels).toEqual(CASCADE_PASSES);
    const allCascades = ['Shadow.CascadeBG0', 'Shadow.CascadeBG1', 'Shadow.CascadeBG2'];
    expect(inBox0.calls).toEqual(allCascades);
    expect(farAway.calls).toEqual(allCascades); // 全画
    expect(hidden.calls).toEqual(allCascades); // 旧行为：交给 drawShadow 自己早退
    expect(shadow.debugCastersDrawn).toBe(9);
    expect(shadow.debugCastersCulled).toBe(0);
    expect(shadow.debugDrawCallCount).toBe(9);
  });

  it('开关关 / 无 caster / 失败：execute 早退并把本帧计数清零，不编码任何 pass', () => {
    const h = makeShadowHarness();
    const shadow = new ShadowMap(h.context);
    shadow.enabled = true;
    setCascadeBoxes(shadow, [orthoBox(new Cartesian3(0, 0, 0), 1000)]);
    const caster = stubCaster(0, 0, 0, 10);
    shadow.addCaster(asPrimitive(caster));
    shadow.execute(h.encoder, opaquePipeline);
    expect(shadow.debugCastersDrawn).toBe(SHADOW_CASCADE_COUNT);
    expect(shadow.debugCastersCulled).toBe(0);
    expect(h.labels).toEqual(CASCADE_PASSES);

    // 视锥取的是每级联自己的 _viewProjs：上面只换了级联 0，级联 1/2 仍是初始的全零矩阵（退化 → 全画）
    expect(caster.calls).toEqual(['Shadow.CascadeBG0', 'Shadow.CascadeBG1', 'Shadow.CascadeBG2']);

    shadow.enabled = false;
    shadow.execute(h.encoder, opaquePipeline);
    expect(h.labels).toEqual(CASCADE_PASSES); // 没有新 pass
    expect(shadow.debugCastersDrawn).toBe(0);
    expect(shadow.debugCastersCulled).toBe(0);
    expect(shadow.debugDrawCallCount).toBe(SHADOW_CASCADE_COUNT);

    shadow.enabled = true;
    shadow.removeCaster(asPrimitive(caster));
    shadow.execute(h.encoder, opaquePipeline);
    expect(h.labels).toEqual(CASCADE_PASSES);
    expect(shadow.debugCastersDrawn).toBe(0);
  });
});

// ── ③ 真 updateFrame 拟合的级联矩阵 ─────────────────────────────────────────

/** 合成相机：地表（z = 0）上方 1000 m 俯视 −z，60° 视场，near 1 m / far 8 km → 覆盖 200 m / 1.2 km / 8 km。 */
function makeCamera(): Camera {
  const cam = new Camera();
  cam.position = new Cartesian3(0, 0, m(1000));
  cam.direction = new Cartesian3(0, 0, -1);
  cam.up = new Cartesian3(0, 1, 0);
  cam.frustum.fov = Math.PI / 3;
  cam.frustum.aspectRatio = 1.0;
  cam.frustum.near = m(1);
  cam.frustum.far = m(8000);
  return cam;
}

describe('③ updateFrame 真实拟合的级联矩阵：每个会画的 caster 在每个级联里要么画要么裁', () => {
  it('视轴上 100 m / 1000 m / 5000 m 的 caster 落在级联 0 / 1 / 2；100 km 侧外的三个级联全裁；drawn + culled = 会画数 × 3', () => {
    const h = makeShadowHarness();
    const shadow = new ShadowMap(h.context);
    shadow.enabled = true;
    shadow.updateFrame(makeCamera(), [{ direction: [0.5, -0.3, -0.8] } as never]);
    expect(shadow.splitEndsMetres[2]).toBeCloseTo(8000, 0);

    const near = stubCaster(0, 0, 900, 10); // 相机前方 100 m：级联 0 的 [0, 200 m]
    const mid = stubCaster(0, 0, 0, 10); // 前方 1000 m：级联 1 的 [200 m, 1.2 km]
    const far = stubCaster(0, 0, -4000, 10); // 前方 5000 m：级联 2 的 [1.2 km, 8 km]
    const side = stubCaster(100_000, 0, 0, 10); // 侧向 100 km
    const hidden = stubCaster(0, 0, 0, 10, { show: false });
    const casters = [near, mid, far, side, hidden];
    for (const c of casters) shadow.addCaster(asPrimitive(c));

    shadow.execute(h.encoder, opaquePipeline);

    expect(h.labels).toEqual(CASCADE_PASSES);
    expect(near.calls).toContain('Shadow.CascadeBG0');
    expect(mid.calls).toContain('Shadow.CascadeBG1');
    expect(far.calls).toContain('Shadow.CascadeBG2');
    expect(side.calls).toEqual([]);
    expect(hidden.calls).toEqual([]);
    for (const c of [near, mid, far]) {
      expect(c.calls.length, '至少在包含它的那个级联画了').toBeGreaterThanOrEqual(1);
      expect(c.calls.every((l) => /^Shadow\.CascadeBG[0-2]$/.test(l))).toBe(true);
    }
    // 会画的 = near / mid / far / side（4 个）；隐藏的不参与判定
    expect(shadow.debugCastersDrawn + shadow.debugCastersCulled).toBe(4 * SHADOW_CASCADE_COUNT);
    expect(shadow.debugDrawCallCount).toBe(shadow.debugCastersDrawn);
  });
});
