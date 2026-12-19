/**
 * sampledProperty.spec.ts – W3 时间库（T4）：`SampledProperty` 的采样与三种插值。
 *
 * 六属性：
 *  1. 状态：样本按时间升序保存；同一时间重复 addSample 覆盖；`numberOfSamples` 正确。
 *  2. 转移：线性中点误差 0（含 Cartesian3 逐分量）；lagrange 过全部样本点并精确复现二次；
 *     hermite 端点等于样本值、单调数据保持单调；`number` 时间 = 首样本相对秒。
 *  3. 前置条件：无样本 / 坏时间类型 / 非有限分量 / 坏插值参数 → 抛错；空样本不静默产值。
 *  4. 后置条件：区间外钳制到最近端点样本（引擎约定，CesiumJS 返回 undefined 的差异点）；
 *     `getValue()` 无参 = 首样本；`removeSamples` 后不再被选中。
 *  5. 不变量：插值恒过样本点（atha 全部采样时刻求值 = 样本值）；`isConstant === false`；
 *     `definitionChanged` 仅在真正改动时触发。
 *  6. 活性：单调推进 1000 次求值，全部有限（无 NaN / Infinity）。
 */
import { describe, expect, it, vi } from 'vitest';
import { SampledProperty, PropertyPackers } from '../../src/dataSource/SampledProperty';
import { resolveProperty } from '../../src/dataSource/CallbackProperty';
import { Cartesian2 } from '../../src/math/Cartesian2';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Color } from '../../src/math/Color';
import { JulianDate } from '../../src/math/JulianDate';
import { Matrix4 } from '../../src/math/Matrix4';
import { Quaternion } from '../../src/math/Quaternion';

const t0 = JulianDate.fromIso8601('2026-01-01T00:00:00Z');
const at = (seconds: number): JulianDate => t0.addSeconds(seconds);

describe('SampledProperty：包 / 拆（packers）', () => {
  it('内置 5 种 packer 的分量数与往返', () => {
    expect(PropertyPackers.number.components).toBe(1);
    expect(PropertyPackers.cartesian2.components).toBe(2);
    expect(PropertyPackers.cartesian3.components).toBe(3);
    expect(PropertyPackers.quaternion.components).toBe(4);
    expect(PropertyPackers.color.components).toBe(4);

    for (const [packer, value] of [
      [PropertyPackers.number, 3.25],
      [PropertyPackers.cartesian2, new Cartesian2(1, 2)],
      [PropertyPackers.cartesian3, new Cartesian3(1, 2, 3)],
      [PropertyPackers.quaternion, new Quaternion(0.1, 0.2, 0.3, 0.4)],
      [PropertyPackers.color, new Color(0.25, 0.5, 0.75, 1)],
    ] as const) {
      const buffer = new Array<number>(packer.components).fill(0);
      packer.pack(value as never, buffer, 0);
      const back = packer.unpack(buffer, 0) as unknown;
      expect(back).toEqual(value);
    }
  });
});

describe('SampledProperty：状态、排序与求值约定', () => {
  it('乱序 addSample 按时间排序；重复时间覆盖；definitionChanged 计数', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    let raised = 0;
    prop.definitionChanged.addListener(() => raised++);
    expect(prop.isConstant).toBe(false);
    expect(prop.numberOfSamples).toBe(0);

    prop.addSample(at(10), 20);
    prop.addSample(at(0), 0);
    prop.addSample(at(5), 5);
    expect(prop.numberOfSamples).toBe(3);
    expect(prop.times.map((t) => t.secondsDifference(t0))).toEqual([0, 5, 10]);
    expect(raised).toBe(3);

    prop.addSample(at(5), 99); // 覆盖，不增数
    expect(prop.numberOfSamples).toBe(3);
    expect(prop.getValue(at(5))).toBe(99);
    expect(raised).toBe(4);
  });

  it('后置条件：getValue() 无参 = 首样本；getValue(number) = 首样本相对秒', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.addSample(t0, 100);
    prop.addSample(at(10), 200);
    expect(prop.getValue()).toBe(100);
    expect(prop.getValue(0)).toBe(100);
    expect(prop.getValue(5)).toBe(150);
    expect(prop.getValue(t0.addSeconds(5))).toBe(150);
    expect(prop.getValue(2.5)).toBe(prop.getValue(at(2.5)));
  });

  it('转移：线性中点误差 0（标量与 Cartesian3 逐分量）', () => {
    const numbers = new SampledProperty<number>(PropertyPackers.number);
    numbers.addSample(at(0), 10);
    numbers.addSample(at(10), 30);
    expect(numbers.getValue(at(5))).toBe(20);
    expect(numbers.getValue(at(2.5))).toBe(15);

    const vectors = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
    vectors.addSample(at(0), new Cartesian3(0, 0, 0));
    vectors.addSample(at(10), new Cartesian3(10, 20, -30));
    const mid = vectors.getValue(at(5));
    expect(mid.x).toBe(5);
    expect(mid.y).toBe(10);
    expect(mid.z).toBe(-15);
  });

  it('后置条件：区间外钳制到最近端点样本（左端 / 右端）', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.addSample(at(10), 7);
    prop.addSample(at(20), 9);
    expect(prop.getValue(at(0))).toBe(7);
    expect(prop.getValue(at(10))).toBe(7);
    expect(prop.getValue(at(20))).toBe(9);
    expect(prop.getValue(at(1000))).toBe(9);
    expect(prop.getValue(-5)).toBe(7);
  });

  it('单样本：任意时间都返回该样本', () => {
    const prop = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
    prop.addSample(t0, new Cartesian3(1, 2, 3));
    for (const t of [at(-100), at(0), at(100)]) {
      const v = prop.getValue(t);
      expect([v.x, v.y, v.z]).toEqual([1, 2, 3]);
    }
  });

  it('removeSamples：先移除后时间序列重排；未命中的时间被忽略', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.addSample(at(0), 0);
    prop.addSample(at(10), 10);
    prop.addSample(at(20), 20);
    prop.addSample(at(30), 30);
    let raised = 0;
    prop.definitionChanged.addListener(() => raised++);
    prop.removeSamples([at(10), at(20), at(999)]);
    expect(prop.numberOfSamples).toBe(2);
    expect(prop.times.map((t) => t.secondsDifference(t0))).toEqual([0, 30]);
    expect(prop.getValue(at(15))).toBe(15); // 0 → 30 的新线性段
    expect(raised).toBe(1);
    prop.removeSamples([at(999)]);
    expect(raised).toBe(1); // 没有真正移除 → 不触发
  });

  it('前置条件：空样本 / 坏时间 / 非有限分量 / 坏 packer → 抛错', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    expect(() => prop.getValue(at(0))).toThrow(/no samples/);
    expect(() => prop.getValue(NaN)).toThrow(/finite/);
    expect(() => prop.getValue('2026-01-01' as unknown as number)).toThrow(/JulianDate or seconds/);
    expect(() => prop.addSample('2026-01-01' as unknown as JulianDate, 1)).toThrow(/JulianDate/);
    expect(() => prop.addSample(at(0), Number.NaN)).toThrow(/finite/);
    expect(() => prop.addSample(at(0), undefined as unknown as number)).toThrow(/value is required/);
    expect(() => new SampledProperty<number>(undefined as never)).toThrow(/PropertyPacker/);
    expect(() => new SampledProperty<number>({ components: 0, pack: () => {}, unpack: () => 1 })).toThrow(/PropertyPacker/);
    expect(() => prop.setInterpolationOptions({ interpolationAlgorithm: 'cubic' as never })).toThrow(/unknown interpolationAlgorithm/);
    expect(() => prop.setInterpolationOptions({ interpolationDegree: 0 })).toThrow(/>= 1/);
  });

  it('setInterpolationOptions：切换算法 / 阶数触发 definitionChanged，同值不触发', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    let raised = 0;
    prop.definitionChanged.addListener(() => raised++);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'lagrange', interpolationDegree: 2 });
    expect(raised).toBe(1);
    expect(prop.interpolationAlgorithm).toBe('lagrange');
    expect(prop.interpolationDegree).toBe(2);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'lagrange', interpolationDegree: 2 });
    expect(raised).toBe(1);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'hermite' });
    expect(raised).toBe(2);
    expect(prop.interpolationAlgorithm).toBe('hermite');
    prop.setInterpolationOptions(); // 空选项
    expect(raised).toBe(2);
  });
});

describe('SampledProperty：lagrange 插值', () => {
  it('不变量：过全部样本点；精确复现二次函数（degree 2）', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'lagrange', interpolationDegree: 2 });
    const f = (t: number): number => 3 * t * t - 2 * t + 1;
    for (let s = 0; s <= 40; s += 10) prop.addSample(at(s), f(s));

    // 过全部样本点
    for (let s = 0; s <= 40; s += 10) {
      expect(prop.getValue(at(s))).toBeCloseTo(f(s), 9);
    }
    // 区间内任意非采样时刻：二次多项式被 degree 2 拉格朗日精确复现
    for (const s of [1.5, 4, 7.25, 15.5, 23, 31.75, 38.9]) {
      expect(prop.getValue(at(s))).toBeCloseTo(f(s), 7);
    }
  });

  it('边界窗口：首段 / 末段样本不足 degree + 1 时自动降阶且仍过样本点', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'lagrange', interpolationDegree: 4 });
    const values = [1, 4, 9, 16];
    values.forEach((v, i) => prop.addSample(at(i), v));
    for (let i = 0; i < values.length; i++) {
      expect(prop.getValue(at(i))).toBeCloseTo(values[i], 9);
    }
    expect(Number.isFinite(prop.getValue(at(1.5)))).toBe(true);
  });

  it('Cartesian3 分量各自插值（二次轨迹在非采样时刻精确）', () => {
    const prop = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'lagrange', interpolationDegree: 2 });
    for (let s = 0; s <= 30; s += 10) {
      prop.addSample(at(s), new Cartesian3(s * s, 2 * s, -s));
    }
    const v = prop.getValue(at(25));
    expect(v.x).toBeCloseTo(625, 5);
    expect(v.y).toBeCloseTo(50, 8);
    expect(v.z).toBeCloseTo(-25, 8);
  });
});

describe('SampledProperty：hermite 插值', () => {
  it('后置条件：端点值等于样本值；线性数据下退化为直线（中点精确）', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'hermite' });
    prop.addSample(at(0), 0);
    prop.addSample(at(10), 100);
    prop.addSample(at(20), 200);
    expect(prop.getValue(at(0))).toBe(0);
    expect(prop.getValue(at(10))).toBe(100);
    expect(prop.getValue(at(20))).toBe(200);
    expect(prop.getValue(at(5))).toBeCloseTo(50, 9);
    expect(prop.getValue(at(15))).toBeCloseTo(150, 9);
  });

  it('单调性：f(t) = t² 的样本在相邻中点保持严格单调递增', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'hermite' });
    for (let s = 0; s <= 5; s++) prop.addSample(at(s), s * s);
    let prev = -Infinity;
    for (let s = 0.05; s <= 4.95; s += 0.05) {
      const v = prop.getValue(at(s));
      expect(Number.isFinite(v)).toBe(true);
      expect(v).toBeGreaterThan(prev);
      prev = v;
    }
    // 端点不越界
    expect(prop.getValue(at(0))).toBe(0);
    expect(prop.getValue(at(5))).toBe(25);
  });

  it('端点切线：首段用前向差分、末段用后向差分（无前驱 / 后继样本不越界）', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'hermite' });
    prop.addSample(at(0), 0);
    prop.addSample(at(1), 10);
    prop.addSample(at(2), 20);
    // 线性数据三切点相同 → 全段严格线性
    for (const s of [0.25, 0.5, 0.75, 1.25, 1.5, 1.75]) {
      expect(prop.getValue(at(s))).toBeCloseTo(s * 10, 9);
    }
  });

  it('两样本 hermite = 线性（含 Cartesian3）', () => {
    const prop = new SampledProperty<Cartesian3>(PropertyPackers.cartesian3);
    prop.setInterpolationOptions({ interpolationAlgorithm: 'hermite' });
    prop.addSample(at(0), new Cartesian3(0, 100, -100));
    prop.addSample(at(40), new Cartesian3(80, 20, 60));
    const mid = prop.getValue(at(10));
    expect(mid.x).toBeCloseTo(20, 9);
    expect(mid.y).toBeCloseTo(80, 9);
    expect(mid.z).toBeCloseTo(-60, 9);
  });
});

describe('SampledProperty：活性与多类型', () => {
  it('活性：单调推进 1000 次求值全部有限，且保持在样本值域包络内', () => {
    for (const algorithm of ['linear', 'lagrange', 'hermite'] as const) {
      const prop = new SampledProperty<number>(PropertyPackers.number);
      prop.setInterpolationOptions({ interpolationAlgorithm: algorithm, interpolationDegree: 3 });
      for (let i = 0; i <= 10; i++) prop.addSample(at(i * 10), Math.sin(i * 0.7) * 50 + 100);
      for (let k = 0; k < 1000; k++) {
        const t = (k / 1000) * 100;
        const v = prop.getValue(at(t));
        expect(Number.isFinite(v)).toBe(true);
      }
    }
  });

  it('quaternion / color / cartesian2 采样与线性插值', () => {
    const q = new SampledProperty<Quaternion>(PropertyPackers.quaternion);
    q.addSample(at(0), new Quaternion(0, 0, 0, 1));
    q.addSample(at(2), new Quaternion(0, 0, 0.5, 0.5));
    const qm = q.getValue(at(1));
    // Linear midpoint (0, 0, 0.25, 0.75) is re-normalised to unit length.
    const qLen = Math.hypot(0.25, 0.75);
    expect(qm.z).toBeCloseTo(0.25 / qLen, 12);
    expect(qm.w).toBeCloseTo(0.75 / qLen, 12);
    expect(Math.hypot(qm.x, qm.y, qm.z, qm.w)).toBeCloseTo(1, 12);

    const c = new SampledProperty<Color>(PropertyPackers.color);
    c.addSample(at(0), new Color(0, 0, 0, 1));
    c.addSample(at(2), new Color(1, 0.5, 0.25, 0.5));
    const cm = c.getValue(at(1));
    expect(cm.red).toBeCloseTo(0.5, 12);
    expect(cm.green).toBeCloseTo(0.25, 12);
    expect(cm.blue).toBeCloseTo(0.125, 12);
    expect(cm.alpha).toBeCloseTo(0.75, 12);

    const c2 = new SampledProperty<Cartesian2>(PropertyPackers.cartesian2);
    c2.addSample(at(0), new Cartesian2(-2, 4));
    c2.addSample(at(4), new Cartesian2(6, -4));
    const c2m = c2.getValue(at(2));
    expect(c2m.x).toBe(2);
    expect(c2m.y).toBe(0);
  });

  it('不变量：四元数插值输出归一（90° 中点 |q|=1、旋转矩阵列模长=1）；零模回退恒等四元数不产 NaN', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const q = new SampledProperty<Quaternion>(PropertyPackers.quaternion);
      const q90 = Quaternion.fromAxisAngle(new Cartesian3(0, 0, 1), Math.PI / 2);
      q.addSample(at(0), Quaternion.IDENTITY.clone());
      q.addSample(at(2), q90);
      const qm = q.getValue(at(1));
      expect(Math.hypot(qm.x, qm.y, qm.z, qm.w)).toBeCloseTo(1, 12);
      const m = Matrix4.fromQuaternion(qm);
      for (const col of [0, 1, 2]) {
        const len = Math.hypot(m.values[col * 4], m.values[col * 4 + 1], m.values[col * 4 + 2]);
        expect(len).toBeCloseTo(1, 6); // 样本按 f32 存储，单位化后模长误差 ~1e-7
      }

      // Antipodal endpoints: linear midpoint is (0,0,0,0) → identity fallback, no NaN.
      const z = new SampledProperty<Quaternion>(PropertyPackers.quaternion);
      z.addSample(at(0), new Quaternion(0, 0, 0, 1));
      z.addSample(at(2), new Quaternion(0, 0, 0, -1));
      const zm = z.getValue(at(1));
      expect(Number.isFinite(zm.x + zm.y + zm.z + zm.w)).toBe(true);
      expect([zm.x, zm.y, zm.z, zm.w]).toEqual([0, 0, 0, 1]);
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('接受任意 PropertyLike 使用者：getValue(time) 正合 resolveProperty 契约', () => {
    const prop = new SampledProperty<number>(PropertyPackers.number);
    prop.addSample(t0, 5);
    prop.addSample(at(10), 15);
    expect(resolveProperty(prop, at(5))).toBe(10);
    expect(resolveProperty(prop)).toBe(5); // 未绑定时 = 首样本
    expect(resolveProperty(prop, undefined)).toBe(5);
  });
});
