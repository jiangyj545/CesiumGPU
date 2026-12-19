import { afterEach, describe, expect, it, vi } from 'vitest';
import { GltfLoader } from '../../src/loader/GltfLoader';
import { buildGlb, buildMinimalGlb } from './helpers';

/**
 * W3 · R3：KHR_materials_unlit 解析（extensionsRequired 白名单 + ParsedMaterial.unlit）。
 *
 * 契约：
 *  1. `KHR_materials_unlit` 进入 SUPPORTED_EXTENSIONS：required / used 都不再抛错 / warn；
 *     material.extensions.KHR_materials_unlit 存在（哪怕空对象）→ ParsedMaterial.unlit = true；
 *  2. 未声明该扩展的材质（含旧无材质 glb）unlit 恒 false（旧 glb 行为不变）；
 *  3. 红-proof：其它 KHR_materials_* 仍不在白名单（KHR_texture_transform 等 required 仍抛错）；
 *     若从白名单删掉 'KHR_materials_unlit'，第 1 条用例的 required 夹具必抛错。
 */

function unlitGlb(opts: { unlit?: boolean; required?: boolean; used?: boolean }): ArrayBuffer {
  const json = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4, material: 0 }] }],
    materials: [
      {
        pbrMetallicRoughness: { baseColorFactor: [1, 0.5, 0.2, 1], metallicFactor: 0.2, roughnessFactor: 0.7 },
        ...(opts.unlit ? { extensions: { KHR_materials_unlit: {} } } : {}),
      },
    ],
    accessors: [{ bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }],
    buffers: [{ byteLength: 12 }],
    ...(opts.used ? { extensionsUsed: ['KHR_materials_unlit'] } : {}),
    ...(opts.required ? { extensionsRequired: ['KHR_materials_unlit'] } : {}),
  };
  return buildGlb(json, new Uint8Array(new Float32Array([0, 0, 0]).buffer));
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('R3 KHR_materials_unlit：白名单与解析', () => {
  it('extensionsRequired 含 KHR_materials_unlit → 解析成功、零 warn；材质 unlit = true', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const model = await GltfLoader.parseGlbBuffer(unlitGlb({ unlit: true, required: true, used: true }));
    expect(model.primitives).toHaveLength(1);
    expect(model.primitives[0].material.unlit).toBe(true);
    // 其余 PBR 字段照常解析（unlit 只改着色路径，不改材质参数）
    expect(model.primitives[0].material.baseColorFactor).toEqual([1, 0.5, 0.2, 1]);
    expect(model.primitives[0].material.metallicFactor).toBe(0.2);
    expect(model.primitives[0].material.roughnessFactor).toBe(0.7);
    expect(warn).not.toHaveBeenCalled();
  });

  it('extensionsUsed 仅声明（不 required）也解析为 unlit = true，且不 warn', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const model = await GltfLoader.parseGlbBuffer(unlitGlb({ unlit: true, used: true }));
    expect(model.primitives[0].material.unlit).toBe(true);
    expect(warn).not.toHaveBeenCalled();
  });

  it('未声明 KHR_materials_unlit 的材质 → unlit = false（即使 extensionsUsed 里提到）', async () => {
    const model = await GltfLoader.parseGlbBuffer(unlitGlb({ unlit: false, used: true }));
    expect(model.primitives[0].material.unlit).toBe(false);
  });

  it('回归：旧无材质最小 glb 解析成功、unlit = false、零 warn', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const model = await GltfLoader.parseGlbBuffer(buildMinimalGlb());
    expect(model.primitives).toHaveLength(1);
    expect(model.primitives[0].material.unlit).toBe(false);
    expect(warn).not.toHaveBeenCalled();
  });

  it('红-proof 反例：其它 KHR_materials_* 仍不支持（required 抛错列名）', async () => {
    const glb = buildGlb({
      asset: { version: '2.0' },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4, material: 0 }] }],
      materials: [{ extensions: { KHR_materials_unlit: {} } }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' }],
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }],
      buffers: [{ byteLength: 12 }],
      extensionsRequired: ['KHR_materials_unlit', 'KHR_materials_emissive_strength', 'KHR_materials_transmission'],
    }, new Uint8Array(new Float32Array([0, 0, 0]).buffer));
    await expect(GltfLoader.parseGlbBuffer(glb)).rejects.toThrow(
      /Unsupported glTF extensions: KHR_materials_emissive_strength, KHR_materials_transmission/
    );
  });
});
