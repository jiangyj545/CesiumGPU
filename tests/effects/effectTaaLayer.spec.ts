import { describe, expect, it } from 'vitest';
import { EffectManager, type Effect, type TaaLayer } from '../../src/effect/EffectManager';
import { AtmosphereSky } from '../../src/effect/AtmosphereSky';
import { CloudLayer } from '../../src/effect/CloudLayer';
import { OutlineHaloPass } from '../../src/postprocessing/OutlineHaloPass';
import type { Context } from '../../src/renderer/Context';

/**
 * T6 特效分层（设计稿 `.omc/plans/tier3/wave2-taa.md` §7 T6）：
 *   - `executeLayer('scene')` 只执行声明为 scene 的特效；未声明 = post；
 *   - `execute` 仍执行全部（TAA 关闭时零行为变化）；
 *   - AtmosphereSky / CloudLayer / OutlineHaloPass 声明 `taaLayer === 'scene'`。
 */

interface FakeEffect extends Effect {
  executed: string[];
  formats: GPUTextureFormat[];
}

/** 造一个记录型特效；`withFormatSetter = false` 时不实现 setTargetFormat（协议可选）。 */
function makeEffect(name: string, taaLayer?: TaaLayer, withFormatSetter = true): FakeEffect {
  const executed: string[] = [];
  const formats: GPUTextureFormat[] = [];
  const effect = {
    label: name,
    show: true,
    prepare: () => undefined,
    execute: () => { executed.push(name); },
    destroy: () => undefined,
    executed,
    formats,
    ...(taaLayer ? { taaLayer } : {}),
    ...(withFormatSetter
      ? { setTargetFormat: (f: GPUTextureFormat) => { formats.push(f); } }
      : {}),
  };
  return effect as unknown as FakeEffect;
}

const stubContext = {} as Context;
const stubEncoder = {} as GPUCommandEncoder;
const stubTarget = {} as GPUTextureView;

describe('EffectManager 的 TAA 分层', () => {
  it("executeLayer('scene') 只执行声明为 scene 的；未声明按 post；格式照常下发", () => {
    const mgr = new EffectManager();
    const sky = makeEffect('sky', 'scene');
    const cloud = makeEffect('cloud', 'scene');
    const plain = makeEffect('plain');
    const later = makeEffect('later', 'post');
    mgr.add(sky);
    mgr.add(plain);
    mgr.add(cloud);
    mgr.add(later);

    mgr.executeLayer(stubEncoder, stubTarget, 1, 'rgba16float', 'scene');

    expect(sky.executed).toEqual(['sky']);
    expect(cloud.executed).toEqual(['cloud']);
    expect(plain.executed).toEqual([]);
    expect(later.executed).toEqual([]);
    expect(sky.formats).toEqual(['rgba16float']);
    expect(cloud.formats).toEqual(['rgba16float']);
  });

  it("executeLayer('post') 执行未声明与显式 post 的；scene 层不执行", () => {
    const mgr = new EffectManager();
    const sky = makeEffect('sky', 'scene');
    const plain = makeEffect('plain');
    const later = makeEffect('later', 'post');
    mgr.add(sky);
    mgr.add(plain);
    mgr.add(later);

    mgr.executeLayer(stubEncoder, stubTarget, 1, 'bgra8unorm', 'post');

    expect(sky.executed).toEqual([]);
    expect(plain.executed).toEqual(['plain']);
    expect(later.executed).toEqual(['later']);
    expect(plain.formats).toEqual(['bgra8unorm']);
  });

  it('execute 仍执行全部可见特效（含 scene 层），show=false 两层都跳过', () => {
    const mgr = new EffectManager();
    const sky = makeEffect('sky', 'scene');
    const plain = makeEffect('plain');
    const hidden = makeEffect('hidden', 'scene');
    hidden.show = false;
    mgr.add(sky);
    mgr.add(plain);
    mgr.add(hidden);

    mgr.execute(stubEncoder, stubTarget, 1);

    expect(sky.executed).toEqual(['sky']);
    expect(plain.executed).toEqual(['plain']);
    expect(hidden.executed).toEqual([]);

    mgr.executeLayer(stubEncoder, stubTarget, 1, 'bgra8unorm', 'post');
    expect(hidden.executed).toEqual([]);
  });

  it('不实现 setTargetFormat 的特效在 executeLayer 里也不报错（可选协议）', () => {
    const mgr = new EffectManager();
    const bare = makeEffect('bare', 'scene', false);
    mgr.add(bare);
    expect(() => mgr.executeLayer(stubEncoder, stubTarget, 1, 'rgba16float', 'scene')).not.toThrow();
    expect(bare.executed).toEqual(['bare']);
  });

  it('三个 G-Buffer 派生特效声明 taaLayer = scene', () => {
    const sky = new AtmosphereSky(stubContext);
    const cloud = new CloudLayer(stubContext, { center: [110, 30] });
    const outline = new OutlineHaloPass(null);
    expect(sky.taaLayer).toBe('scene');
    expect(cloud.taaLayer).toBe('scene');
    expect(outline.taaLayer).toBe('scene');
  });
});
