import { afterEach, describe, expect, it, vi } from 'vitest';
import { Scheduler } from '../../src/core/Scheduler';

/** 顺序吐出预设随机数的确定性 rng（用尽即抛错，暴露测试对随机数消耗的误估）。 */
function queueRng(...values: number[]): () => number {
  let i = 0;
  return () => {
    if (i < values.length) {
      return values[i++];
    }
    throw new Error('queueRng 用尽：测试消耗了预期之外的随机数');
  };
}

describe('Scheduler（随机环境事件调度器）', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('rng 恒 0：间隔永远=区间 min', () => {
    const s = new Scheduler(() => 0);
    const fired: string[] = [];
    s.schedule('e', [30, 60], (name) => fired.push(name));
    expect(s.pending).toEqual(['e']);
    // 首个间隔=30s：推进 29.9s 不触发，累计到 30s 触发。
    s.update(29.9);
    expect(fired).toEqual([]);
    s.update(0.1);
    expect(fired).toEqual(['e']);
    // 重排间隔仍=30（rng 恒 0），再推进 30s 第二次触发。
    s.update(30);
    expect(fired).toEqual(['e', 'e']);
  });

  it('rng 恒 0.999：间隔逼近区间 max（30+0.999*30=59.97s）', () => {
    const s = new Scheduler(() => 0.999);
    const fired: string[] = [];
    s.schedule('noise', [30, 60], (name) => fired.push(name));
    s.update(59.96); // 累计 59.96s 未到点
    expect(fired).toEqual([]);
    s.update(0.01); // 累计 59.97s 到点触发
    expect(fired).toEqual(['noise']);
  });

  it('触发后自动重排（新的随机间隔）', () => {
    // 首次抽中 min=10s；触发后第 2 次抽中 10+0.5*10=15s；
    // 第 3 次为第二次触发后的重排（测试尾部触发也消耗 rng）。
    const s = new Scheduler(queueRng(0, 0.5, 0));
    const fired: string[] = [];
    s.schedule('e', [10, 20], (name) => fired.push(name));
    s.update(10);   // 第 1 次触发（间隔=10s）
    expect(fired).toEqual(['e']);
    s.update(14.9); // 重排间隔=15s，推进 14.9s 不触发
    expect(fired).toEqual(['e']);
    s.update(0.1);  // 累计 15s → 第 2 次触发
    expect(fired).toEqual(['e', 'e']);
  });

  it('immediate: 首次 update 立即触发，之后按随机间隔重排', () => {
    // 第 1 个 rng=重排触发 1 的间隔；第 2 个=触发 2 后的重排（测试尾部触发也消耗）。
    const s = new Scheduler(queueRng(0.5, 0));
    const fired: string[] = [];
    s.schedule('e', [10, 20], (name) => fired.push(name), { immediate: true });
    s.update(0); // immediate 剩余时间=0，dt=0 也触发（设计如此）
    expect(fired).toEqual(['e']);
    // 触发后消耗 rng=0.5 → 重排间隔=15s
    s.update(15);
    expect(fired).toEqual(['e', 'e']);
  });

  it('update(0) 对普通事件不触发（未到点）', () => {
    const s = new Scheduler(() => 0);
    const fired: string[] = [];
    s.schedule('e', [5, 10], (name) => fired.push(name));
    s.update(0);
    expect(fired).toEqual([]);
    expect(s.pending).toEqual(['e']);
  });

  it('cancel 生效：取消后永不触发；不存在的事件名 cancel 无害', () => {
    const s = new Scheduler(queueRng(0));
    const fired: string[] = [];
    s.schedule('a', [30, 60], (name) => fired.push(name));
    s.cancel('a');
    expect(s.pending).toEqual([]);
    s.update(100);
    expect(fired).toEqual([]);
    expect(() => s.cancel('不存在')).not.toThrow();
  });

  it('clear 清空全部事件', () => {
    const s = new Scheduler(() => 0);
    const fired: string[] = [];
    s.schedule('a', [30, 60], (name) => fired.push(name));
    s.schedule('b', [30, 60], (name) => fired.push(name));
    s.clear();
    expect(s.pending).toEqual([]);
    s.update(1000);
    expect(fired).toEqual([]);
  });

  it('回调抛错：console.error (上报)、照常重排、不影响其他事件', () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const s = new Scheduler(() => 0);
    const fired: string[] = [];
    s.schedule('boom', [10, 20], () => {
      throw new Error('boom');
    });
    s.schedule('ok', [10, 20], (name) => fired.push(name));
    s.update(10);
    // boom 抛错被上报（1 次）且重排；ok 不受影响正常触发。
    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(fired).toEqual(['ok']);
    s.update(10);
    // boom 重排后再次触发再抛错（证明抛错后重排仍成立）；ok 第二次触发。
    expect(errorSpy).toHaveBeenCalledTimes(2);
    expect(fired).toEqual(['ok', 'ok']);
  });
});
