import { describe, expect, it, vi } from 'vitest';
import {
  VolumeRenderer,
  buildTransferFunctionRGBA,
  buildVolumeBoxModelMatrix,
  generateOceanTsdVolume,
  generatePlumeVolume,
  generateRadarEchoVolume,
  generateVoxelCloudVolume,
  packVolumeToR8,
  sampleVolumeTrilinear,
  type VolumeBounds,
  type VolumeColorMapName,
  type VolumeData3D,
} from '../src/effect/VolumeRenderer';
import {
  VOLUME_SHADER,
  VOLUME_UBO_OFFSETS,
  VOLUME_UBO_SIZE,
} from '../src/shaders/VolumeShader';
import { ecefFromLonLatHeight } from '../src/terrain/TerrainProvider';
import type { Context } from '../src/renderer/Context';

const EARTH_SCALE = 6378137.0;

/** 构造轻量 mock WebGPU Context + CommandEncoder，追踪资源创建与销毁。 */
function createMockGpuEnv(preferredFormat: GPUTextureFormat = 'bgra8unorm') {
  const buffers: Array<{ label?: string; size: number; destroy: ReturnType<typeof vi.fn> }> = [];
  const textures: Array<{
    label?: string;
    size: unknown;
    format: string;
    dimension?: string;
    destroy: ReturnType<typeof vi.fn>;
    createView: ReturnType<typeof vi.fn>;
  }> = [];
  const pipelines: Array<{ label?: string; format: GPUTextureFormat }> = [];
  const bindGroups: unknown[] = [];
  const writeBufferCalls: Array<{ buffer: unknown; offset: number; byteLength: number }> = [];
  const writeTextureCalls: Array<{
    texture: unknown;
    bytesPerRow?: number;
    rowsPerImage?: number;
    size: unknown;
  }> = [];

  const queue = {
    writeBuffer: vi.fn((buffer: unknown, offset: number, data: ArrayBufferView) => {
      writeBufferCalls.push({ buffer, offset, byteLength: data.byteLength });
    }),
    writeTexture: vi.fn(
      (
        dest: { texture: unknown },
        _data: BufferSource,
        layout: { bytesPerRow?: number; rowsPerImage?: number },
        size: unknown,
      ) => {
        writeTextureCalls.push({
          texture: dest.texture,
          bytesPerRow: layout.bytesPerRow,
          rowsPerImage: layout.rowsPerImage,
          size,
        });
      },
    ),
  };

  const device = {
    queue,
    createBuffer: vi.fn((desc: GPUBufferDescriptor) => {
      const buf = {
        label: desc.label,
        size: desc.size,
        destroy: vi.fn(),
      };
      buffers.push(buf);
      return buf as unknown as GPUBuffer;
    }),
    createTexture: vi.fn((desc: GPUTextureDescriptor) => {
      const tex = {
        label: desc.label,
        size: desc.size,
        format: desc.format,
        dimension: desc.dimension,
        destroy: vi.fn(),
        createView: vi.fn(() => ({ label: `${desc.label}.view` })),
      };
      textures.push(tex);
      return tex as unknown as GPUTexture;
    }),
    createSampler: vi.fn((desc?: GPUSamplerDescriptor) => ({
      label: desc?.label,
    }) as unknown as GPUSampler),
    createBindGroupLayout: vi.fn((desc: GPUBindGroupLayoutDescriptor) => ({
      label: desc.label,
      entries: desc.entries,
    }) as unknown as GPUBindGroupLayout),
    createPipelineLayout: vi.fn((desc: GPUPipelineLayoutDescriptor) => ({
      bindGroupLayouts: desc.bindGroupLayouts,
    }) as unknown as GPUPipelineLayout),
    createShaderModule: vi.fn((desc: GPUShaderModuleDescriptor) => ({
      code: desc.code,
      label: desc.label,
    }) as unknown as GPUShaderModule),
    createRenderPipeline: vi.fn((desc: GPURenderPipelineDescriptor) => {
      const targets = Array.from(desc.fragment?.targets ?? []);
      const fmt = (targets[0]?.format ?? preferredFormat) as GPUTextureFormat;
      const pipe = { label: desc.label, format: fmt };
      pipelines.push(pipe);
      return pipe as unknown as GPURenderPipeline;
    }),
    createBindGroup: vi.fn((desc: GPUBindGroupDescriptor) => {
      const bg = { label: desc.label, entries: desc.entries };
      bindGroups.push(bg);
      return bg as unknown as GPUBindGroup;
    }),
  } as unknown as GPUDevice;

  const context = {
    device,
    preferredFormat,
    createShaderModule: vi.fn((code: string, label?: string) =>
      device.createShaderModule({ code, label }),
    ),
    writeBuffer: vi.fn((buffer: GPUBuffer, offset: number, data: BufferSource) => {
      const byteLength =
        'byteLength' in data ? data.byteLength : 0;
      writeBufferCalls.push({ buffer, offset, byteLength });
    }),
  } as unknown as Context;

  const passCalls = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    setVertexBuffer: vi.fn(),
    setIndexBuffer: vi.fn(),
    drawIndexed: vi.fn(),
    end: vi.fn(),
  };

  const encoder = {
    beginRenderPass: vi.fn(() => passCalls),
  } as unknown as GPUCommandEncoder;

  const target = { label: 'mock-swapchain-view' } as unknown as GPUTextureView;

  return {
    context,
    device,
    encoder,
    target,
    buffers,
    textures,
    pipelines,
    bindGroups,
    writeBufferCalls,
    writeTextureCalls,
    passCalls,
  };
}

describe('VolumeShader WGSL 契约与对齐校验', () => {
  it('导出合法 WGSL 源码与 16 字节对齐 UBO 布局', () => {
    expect(VOLUME_UBO_SIZE % 16).toBe(0);
    expect(VOLUME_UBO_SIZE).toBe(224);
    expect(VOLUME_UBO_OFFSETS.viewProj).toBe(0);
    expect(VOLUME_UBO_OFFSETS.modelMatrix).toBe(64);
    expect(VOLUME_UBO_OFFSETS.cameraLocalPos).toBe(128);
    expect(VOLUME_UBO_OFFSETS.boxAspect).toBe(208);

    expect(VOLUME_SHADER).toContain('fn vs_main');
    expect(VOLUME_SHADER).toContain('fn fs_main');
    expect(VOLUME_SHADER).toContain('texture_3d<f32>');
    expect(VOLUME_SHADER).toContain('texture_2d<f32>');
    expect(VOLUME_SHADER).toContain('textureSampleLevel');

    // 确认 VolumeUniforms 结构体中不含裸 vec2/vec3 成员（杜绝 Chrome 157 对齐漂移）
    const structMatch = VOLUME_SHADER.match(/struct\s+VolumeUniforms\s*\{([\s\S]*?)\};/);
    expect(structMatch).not.toBeNull();
    const structBody = structMatch![1];
    expect(structBody).not.toMatch(/:\s*vec[23]\s*</);
  });
});

describe('buildTransferFunctionRGBA 传递函数色带', () => {
  const allMaps: VolumeColorMapName[] = ['ocean', 'radar', 'plume', 'cloud', 'viridis'];

  it('5 种内置色带默认输出 256×4 RGBA 且全部值落在 [0, 255]', () => {
    for (const name of allMaps) {
      const lut = buildTransferFunctionRGBA(name);
      expect(lut).toBeInstanceOf(Uint8Array);
      expect(lut.length).toBe(256 * 4);
      for (let i = 0; i < lut.length; i++) {
        expect(lut[i]).toBeGreaterThanOrEqual(0);
        expect(lut[i]).toBeLessThanOrEqual(255);
      }
    }
  });

  it('支持自定义宽度并保持首尾色标物理语义', () => {
    const radar = buildTransferFunctionRGBA('radar', 64);
    expect(radar.length).toBe(64 * 4);
    // 雷达低端晴空透明、高端强回波核不透明
    expect(radar[3]).toBe(0);
    expect(radar[radar.length - 1]).toBe(255);

    const ocean = buildTransferFunctionRGBA('ocean', 128);
    // 海洋低温偏蓝（B > R）、高温偏红（R > B）
    expect(ocean[2]).toBeGreaterThan(ocean[0]);
    const last = ocean.length - 4;
    expect(ocean[last]).toBeGreaterThan(ocean[last + 2]);
  });
});

describe('packVolumeToR8 标量场打包与退化保护', () => {
  it('按范围线性归一化并钳制超出边界的值', () => {
    const data: VolumeData3D = {
      nx: 2,
      ny: 2,
      nz: 1,
      values: new Float32Array([0, 5, 10, 20]),
    };
    const auto = packVolumeToR8(data);
    expect(Array.from(auto)).toEqual([0, 64, 128, 255]);

    const clamped = packVolumeToR8(data, 5, 10);
    expect(Array.from(clamped)).toEqual([0, 0, 255, 255]);
  });

  it('退化输入（min == max / NaN / ±Infinity）安全归零不产生异常', () => {
    const constantField: VolumeData3D = {
      nx: 2,
      ny: 2,
      nz: 2,
      values: new Float32Array(8).fill(42.5),
    };
    expect(Array.from(packVolumeToR8(constantField))).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);

    const nanMixed: VolumeData3D = {
      nx: 4,
      ny: 1,
      nz: 1,
      values: new Float32Array([Number.NaN, 10, Number.POSITIVE_INFINITY, 20]),
    };
    const packed = packVolumeToR8(nanMixed);
    expect(Array.from(packed)).toEqual([0, 0, 0, 255]);

    const allNan: VolumeData3D = {
      nx: 2,
      ny: 1,
      nz: 1,
      values: new Float32Array([Number.NaN, Number.NEGATIVE_INFINITY]),
    };
    expect(Array.from(packVolumeToR8(allNan))).toEqual([0, 0]);
  });
});

describe('sampleVolumeTrilinear 三线性插值精度', () => {
  it('在线性标量场 f(x,y,z) = 2x + 3y + 5z + 1 上精确还原任意内点', () => {
    const nx = 5;
    const ny = 4;
    const nz = 3;
    const values = new Float32Array(nx * ny * nz);
    for (let iz = 0; iz < nz; iz++) {
      const w = iz / (nz - 1);
      for (let iy = 0; iy < ny; iy++) {
        const v = iy / (ny - 1);
        for (let ix = 0; ix < nx; ix++) {
          const u = ix / (nx - 1);
          values[(iz * ny + iy) * nx + ix] = 2 * u + 3 * v + 5 * w + 1;
        }
      }
    }
    const vol: VolumeData3D = { nx, ny, nz, values };

    const probes: Array<[number, number, number]> = [
      [0, 0, 0],
      [1, 1, 1],
      [0.25, 0.5, 0.75],
      [0.37, 0.81, 0.19],
      [0.625, 0.125, 0.5],
    ];
    for (const [u, v, w] of probes) {
      const expected = 2 * u + 3 * v + 5 * w + 1;
      expect(sampleVolumeTrilinear(vol, u, v, w)).toBeCloseTo(expected, 5);
    }

    // 越界与 NaN 安全钳制
    expect(sampleVolumeTrilinear(vol, -0.5, 2.0, Number.NaN)).toBeCloseTo(2 * 0 + 3 * 1 + 5 * 0 + 1, 5);
  });
});

describe('buildVolumeBoxModelMatrix 地理 ENU 包围盒矩阵', () => {
  it('精确映射盒心到归一化 ECEF，三轴正交右手且尺度匹配物理尺寸', () => {
    const bounds: VolumeBounds = {
      minLon: 120.0,
      maxLon: 121.0,
      minLat: 30.0,
      maxLat: 31.0,
      minHeight: 0,
      maxHeight: 10_000,
    };
    const m = buildVolumeBoxModelMatrix(bounds);
    expect(m).toBeInstanceOf(Float32Array);
    expect(m.length).toBe(16);
    for (let i = 0; i < 16; i++) {
      expect(Number.isFinite(m[i])).toBe(true);
    }
    expect([m[3], m[7], m[11], m[15]]).toEqual([0, 0, 0, 1]);

    // 盒心校验
    const expectedCenter: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(120.5, 30.5, 5_000, expectedCenter);
    expect(m[12]).toBeCloseTo(expectedCenter[0], 5);
    expect(m[13]).toBeCloseTo(expectedCenter[1], 5);
    expect(m[14]).toBeCloseTo(expectedCenter[2], 5);

    // 三轴正交与右手系校验
    const ex = m[0], ey = m[1], ez = m[2];
    const nx = m[4], ny = m[5], nz = m[6];
    const ux = m[8], uy = m[9], uz = m[10];
    const lenE = Math.hypot(ex, ey, ez);
    const lenN = Math.hypot(nx, ny, nz);
    const lenU = Math.hypot(ux, uy, uz);

    expect(Math.abs(ex * nx + ey * ny + ez * nz) / (lenE * lenN)).toBeLessThan(1e-5);
    expect(Math.abs(ex * ux + ey * uy + ez * uz) / (lenE * lenU)).toBeLessThan(1e-5);
    expect(Math.abs(nx * ux + ny * uy + nz * uz) / (lenN * lenU)).toBeLessThan(1e-5);

    // 右手系 det(E, N, U) > 0
    const cx = ey * nz - ez * ny;
    const cy = ez * nx - ex * nz;
    const cz = ex * ny - ey * nx;
    expect(cx * ux + cy * uy + cz * uz).toBeGreaterThan(0);

    // 物理尺度校验：垂直 10 km、纬向 1° @ 30.5°N ≈ 96 km、经向 1° ≈ 111 km
    expect(lenU * EARTH_SCALE).toBeCloseTo(10_000, 0);
    expect(lenE * EARTH_SCALE).toBeGreaterThan(94_000);
    expect(lenE * EARTH_SCALE).toBeLessThan(98_000);
    expect(lenN * EARTH_SCALE).toBeGreaterThan(109_000);
    expect(lenN * EARTH_SCALE).toBeLessThan(112_000);
  });
});

describe('确定性 3D 科学体场生成器', () => {
  it('generateOceanTsdVolume：温度表层高于深层、密度深层高于表层、结果确定性', () => {
    const tempA = generateOceanTsdVolume(16, 16, 12, 'temperature');
    const tempB = generateOceanTsdVolume(16, 16, 12, 'temperature');
    expect(tempA.values).toEqual(tempB.values);

    const layerMean = (vol: VolumeData3D, iz: number): number => {
      let sum = 0;
      const offset = iz * vol.nx * vol.ny;
      const count = vol.nx * vol.ny;
      for (let i = 0; i < count; i++) sum += vol.values[offset + i];
      return sum / count;
    };

    const surfaceTemp = layerMean(tempA, tempA.nz - 1);
    const deepTemp = layerMean(tempA, 0);
    expect(surfaceTemp).toBeGreaterThan(deepTemp + 15);
    expect(deepTemp).toBeGreaterThan(0);
    expect(surfaceTemp).toBeLessThan(35);

    const sal = generateOceanTsdVolume(16, 16, 12, 'salinity');
    expect(sal.minVal!).toBeGreaterThan(28);
    expect(sal.maxVal!).toBeLessThan(38);
    expect(sal.maxVal! - sal.minVal!).toBeGreaterThan(1.0);

    const dens = generateOceanTsdVolume(16, 16, 12, 'density');
    const surfaceDens = layerMean(dens, dens.nz - 1);
    const deepDens = layerMean(dens, 0);
    expect(deepDens).toBeGreaterThan(surfaceDens);
  });

  it('generateRadarEchoVolume：值域 [0, 70] dBZ 且强回波核 > 50 dBZ', () => {
    const radar = generateRadarEchoVolume(24, 24, 16);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < radar.values.length; i++) {
      const v = radar.values[i];
      expect(Number.isFinite(v)).toBe(true);
      if (v < min) min = v;
      if (v > max) max = v;
    }
    expect(min).toBeGreaterThanOrEqual(0);
    expect(max).toBeLessThanOrEqual(70);
    expect(max).toBeGreaterThan(50);
    // 盒角晴空近零
    expect(sampleVolumeTrilinear(radar, 0, 0, 0)).toBeLessThan(1);
  });

  it('generatePlumeVolume：沿下风向衰减且随风向旋转', () => {
    // 正东向风（90°）：源点位于 u ≈ 0.16, v = 0.50，下风向为 +u
    const eastPlume = generatePlumeVolume(32, 24, 16, 90);
    const sliceMaxAtU = (vol: VolumeData3D, u: number): number => {
      let best = 0;
      for (let w = 0; w <= 1; w += 0.1) {
        for (let v = 0; v <= 1; v += 0.05) {
          const val = sampleVolumeTrilinear(vol, u, v, w);
          if (val > best) best = val;
        }
      }
      return best;
    };

    const nearDownwind = sliceMaxAtU(eastPlume, 0.25);
    const midDownwind = sliceMaxAtU(eastPlume, 0.55);
    const farDownwind = sliceMaxAtU(eastPlume, 0.90);
    expect(nearDownwind).toBeGreaterThan(midDownwind);
    expect(midDownwind).toBeGreaterThan(farDownwind);
    expect(farDownwind).toBeGreaterThan(0);

    // 风向改为正北（0°）应明显改变空间分布
    const northPlume = generatePlumeVolume(32, 24, 16, 0);
    expect(northPlume.values).not.toEqual(eastPlume.values);
  });

  it('generateVoxelCloudVolume：值域 [0, 1]、同 seed 确定性、不同 seed 差异化', () => {
    const cloudA = generateVoxelCloudVolume(20, 20, 16, 2026);
    const cloudB = generateVoxelCloudVolume(20, 20, 16, 2026);
    const cloudC = generateVoxelCloudVolume(20, 20, 16, 9999);

    expect(cloudA.values).toEqual(cloudB.values);
    expect(cloudA.values).not.toEqual(cloudC.values);

    let max = 0;
    let nonZero = 0;
    for (let i = 0; i < cloudA.values.length; i++) {
      const v = cloudA.values[i];
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
      if (v > max) max = v;
      if (v > 0.05) nonZero++;
    }
    expect(max).toBeGreaterThan(0.4);
    expect(nonZero).toBeGreaterThan(20);
    expect(nonZero).toBeLessThan(cloudA.values.length);
  });
});

describe('VolumeRenderer 无 GPU 构造与 Mock GPUDevice 生命周期', () => {
  const sampleBounds: VolumeBounds = {
    minLon: 121.0,
    maxLon: 123.0,
    minLat: 30.0,
    maxLat: 31.5,
    minHeight: 0,
    maxHeight: 20_000,
  };

  it('无 WebGPU 环境（context = null）可纯配置构造并安全调用全部方法', () => {
    const renderer = new VolumeRenderer(null, {
      bounds: sampleBounds,
      mode: 'isosurface',
      colorMap: 'radar',
      steps: 128,
      isoThreshold: 0.45,
    });
    expect(renderer.mode).toBe('isosurface');
    expect(renderer.colorMap).toBe('radar');
    expect(renderer.params.steps).toBe(128);
    expect(renderer.params.isoThreshold).toBeCloseTo(0.45);

    renderer.setMode('slice');
    renderer.setColorMap('plume');
    renderer.setParams({ sliceX: 0.25, sliceY: 0.75, sliceZ: 0.6, steps: 500 });
    expect(renderer.mode).toBe('slice');
    expect(renderer.colorMap).toBe('plume');
    expect(renderer.params.steps).toBe(256); // 上限钳制
    expect(renderer.params.sliceX).toBeCloseTo(0.25);

    const mockEnv = createMockGpuEnv();
    expect(() => renderer.prepare()).not.toThrow();
    expect(() => renderer.execute(mockEnv.encoder, mockEnv.target, 1.0)).not.toThrow();
    expect(() => renderer.destroy()).not.toThrow();
    expect(renderer.destroyed).toBe(true);
  });

  it('Mock GPUDevice 完整生命周期：prepare / execute / setTargetFormat / setData / destroy', () => {
    const env = createMockGpuEnv('bgra8unorm');
    const data32 = generateRadarEchoVolume(32, 24, 16);
    const renderer = new VolumeRenderer(env.context, {
      bounds: sampleBounds,
      data: data32,
      mode: 'raymarch',
      colorMap: 'radar',
    });

    // 1. 构造阶段懒建，不提前碰 GPU
    expect(env.buffers.length).toBe(0);
    expect(env.textures.length).toBe(0);

    // 2. prepare 幂等性
    renderer.prepare();
    expect(env.buffers.length).toBe(3); // vertex, index, uniform
    expect(env.textures.length).toBe(2); // 2D TF, 3D volume
    expect(env.pipelines.length).toBe(1);
    expect(env.pipelines[0].format).toBe('bgra8unorm');
    expect(env.bindGroups.length).toBe(1);

    // 验证 3D 纹理上传满足 WebGPU 256 字节行对齐（nx = 32 → bytesPerRow = 256）
    const volUpload = env.writeTextureCalls.find(
      (c) => Array.isArray(c.size) && c.size[0] === 32 && c.size[2] === 16,
    );
    expect(volUpload).toBeDefined();
    expect(volUpload!.bytesPerRow! % 256).toBe(0);
    expect(volUpload!.bytesPerRow).toBe(256);

    renderer.prepare();
    expect(env.buffers.length).toBe(3);
    expect(env.pipelines.length).toBe(1);

    // 3. updateCamera + execute 绘制 36 个立方体索引
    const eye: [number, number, number] = [0, 0, 0];
    ecefFromLonLatHeight(122.0, 29.0, 150_000, eye);
    renderer.updateCamera({
      viewProjectionMatrix: { values: new Float32Array(16) },
      position: { x: eye[0], y: eye[1], z: eye[2] },
    });
    renderer.execute(env.encoder, env.target, 2.5);
    expect(env.encoder.beginRenderPass).toHaveBeenCalledTimes(1);
    expect(env.passCalls.drawIndexed).toHaveBeenCalledWith(36);
    expect(env.passCalls.end).toHaveBeenCalledTimes(1);

    // 4. show = false 跳过绘制
    renderer.show = false;
    renderer.execute(env.encoder, env.target, 3.0);
    expect(env.encoder.beginRenderPass).toHaveBeenCalledTimes(1);
    renderer.show = true;

    // 5. setTargetFormat（T5 真 HDR 协议）：格式变更重建管线，同格式幂等
    renderer.setTargetFormat('bgra8unorm');
    expect(env.pipelines.length).toBe(1);
    renderer.setTargetFormat('rgba16float');
    expect(env.pipelines.length).toBe(2);
    expect(env.pipelines[1].format).toBe('rgba16float');
    renderer.setTargetFormat('rgba16float');
    expect(env.pipelines.length).toBe(2);

    // 6. setData 更换维度：销毁旧 3D 纹理、重建并重新绑定
    const oldVolTex = env.textures.find((t) => t.dimension === '3d')!;
    renderer.setData(generateVoxelCloudVolume(16, 16, 12, 7));
    renderer.execute(env.encoder, env.target, 4.0);
    expect(oldVolTex.destroy).toHaveBeenCalledTimes(1);
    expect(env.bindGroups.length).toBe(2);

    // 7. destroy 释放所有缓冲与当前纹理，重复 destroy 幂等，销毁后 execute 静默跳过
    renderer.destroy();
    for (const buf of env.buffers) {
      expect(buf.destroy).toHaveBeenCalledTimes(1);
    }
    const latestVolTex = env.textures[env.textures.length - 1];
    expect(latestVolTex.destroy).toHaveBeenCalledTimes(1);
    renderer.destroy();
    expect(latestVolTex.destroy).toHaveBeenCalledTimes(1);

    renderer.execute(env.encoder, env.target, 5.0);
    expect(env.encoder.beginRenderPass).toHaveBeenCalledTimes(2);
  });
});
