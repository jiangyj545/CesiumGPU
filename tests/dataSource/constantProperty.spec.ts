/**
 * constantProperty.spec.ts – W3 时间库（T4）：`ConstantProperty`。
 *
 * 状态：包装固定值、`isConstant === true`；
 * 转移：`value` / `setValue` 替换值并触发 `definitionChanged`（同值不触发）；
 * 前置/后置：`getValue(time)` 忽略时间总是返回当前值；`equals` 按 `Object.is` 比较。
 */
import { describe, expect, it } from 'vitest';
import { ConstantProperty } from '../../src/dataSource/ConstantProperty';
import { CallbackProperty, resolveProperty, isProperty } from '../../src/dataSource/CallbackProperty';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { JulianDate } from '../../src/math/JulianDate';

describe('ConstantProperty', () => {
  it('状态与后置条件：isConstant=true，getValue 忽略任何时间参数', () => {
    const value = new Cartesian3(1, 2, 3);
    const prop = new ConstantProperty(value);
    expect(prop.isConstant).toBe(true);
    expect(prop.getValue()).toBe(value);
    expect(prop.getValue(42)).toBe(value);
    expect(prop.getValue(JulianDate.now())).toBe(value);
    expect(prop.value).toBe(value);
    expect(isProperty(prop)).toBe(true);
    expect(resolveProperty(prop, 'anything')).toBe(value);
  });

  it('转移：替换值触发 definitionChanged；同值不触发；setValue 是 value setter 的别名', () => {
    const prop = new ConstantProperty(1);
    let raised = 0;
    prop.definitionChanged.addListener(() => raised++);
    prop.value = 2;
    expect(prop.getValue()).toBe(2);
    expect(raised).toBe(1);
    prop.value = 2; // 同值
    expect(raised).toBe(1);
    prop.setValue(3);
    expect(prop.getValue()).toBe(3);
    expect(raised).toBe(2);
    prop.setValue(3);
    expect(raised).toBe(2);
  });

  it('equals：同类型且 Object.is 相等；换类型 / 换值不等', () => {
    expect(new ConstantProperty(5).equals(new ConstantProperty(5))).toBe(true);
    expect(new ConstantProperty(5).equals(new ConstantProperty(6))).toBe(false);
    expect(new ConstantProperty(5).equals(5)).toBe(false);
    expect(new ConstantProperty(NaN).equals(new ConstantProperty(NaN))).toBe(true); // Object.is
    expect(new ConstantProperty(0).equals(new ConstantProperty(-0))).toBe(false);
  });

  it('与 CallbackProperty 并列：都能作为 PropertyOrValue 被 resolveProperty 消费', () => {
    const cb = new CallbackProperty(() => 7, true);
    const cp = new ConstantProperty(7);
    expect(resolveProperty(cb)).toBe(7);
    expect(resolveProperty(cp)).toBe(7);
  });
});
