// PLY 解析测试夹具（Task 3）：RawSplat / SAMPLE_SPLATS / buildSplatPly。
// 生成最小标准 3DGS PLY 字节流（全 float 属性、\n 行尾），供 spec 与评审复用。

export interface RawSplat {
  pos: [number, number, number];
  dc: [number, number, number];
  opacity: number;
  scale: [number, number, number]; // 文件里的 log 尺度
  rot: [number, number, number, number]; // w,x,y,z（PLY rot_0..3）
  fRest?: number[];
}

const BASE_PROPS = [
  'x', 'y', 'z',
  'scale_0', 'scale_1', 'scale_2',
  'rot_0', 'rot_1', 'rot_2', 'rot_3',
  'opacity',
  'f_dc_0', 'f_dc_1', 'f_dc_2',
] as const;

export const SAMPLE_SPLATS: RawSplat[] = [
  { pos: [1, 2, 3], dc: [0, 0, 0], opacity: 0, scale: [0, 0, 0], rot: [1, 0, 0, 0] },
  { pos: [3, 4, 5], dc: [0.5, -0.5, 0], opacity: 2, scale: [Math.LN2, 0, -Math.LN2], rot: [0, 1, 0, 0] },
];

export interface BuildSplatPlyOptions {
  format: 'ascii' | 'binary_little_endian' | 'binary_big_endian';
  splats: RawSplat[];
  fRestCount?: number;
  dropProps?: string[];
}

export function buildSplatPly({ format, splats, fRestCount = 0, dropProps }: BuildSplatPlyOptions): ArrayBuffer {
  const names = [
    ...BASE_PROPS,
    ...Array.from({ length: fRestCount }, (_, k) => `f_rest_${k}`),
  ].filter((n) => !dropProps?.includes(n));

  const value = (s: RawSplat, name: string): number => {
    switch (name) {
      case 'x': return s.pos[0];
      case 'y': return s.pos[1];
      case 'z': return s.pos[2];
      case 'scale_0': return s.scale[0];
      case 'scale_1': return s.scale[1];
      case 'scale_2': return s.scale[2];
      case 'rot_0': return s.rot[0]; // rot_0 = w
      case 'rot_1': return s.rot[1];
      case 'rot_2': return s.rot[2];
      case 'rot_3': return s.rot[3];
      case 'opacity': return s.opacity;
      case 'f_dc_0': return s.dc[0];
      case 'f_dc_1': return s.dc[1];
      case 'f_dc_2': return s.dc[2];
      default: {
        const m = /^f_rest_(\d+)$/.exec(name);
        if (m === null) throw new Error(`夹具不认识的属性 ${name}`);
        return s.fRest?.[Number(m[1])] ?? 0;
      }
    }
  };

  const head = [
    'ply',
    `format ${format} 1.0`,
    `element vertex ${splats.length}`,
    ...names.map((n) => `property float ${n}`),
    'end_header',
    '',
  ].join('\n');

  if (format === 'ascii') {
    const lines = splats.map((s) => names.map((n) => String(value(s, n))).join(' '));
    const text = head + lines.join('\n') + (splats.length > 0 ? '\n' : '');
    return new TextEncoder().encode(text).buffer as ArrayBuffer;
  }

  const headBytes = new TextEncoder().encode(head);
  const record = 4 * names.length;
  const bytes = new Uint8Array(headBytes.byteLength + splats.length * record);
  bytes.set(headBytes);
  const view = new DataView(bytes.buffer);
  let at = headBytes.byteLength;
  for (const s of splats) {
    for (const n of names) {
      view.setFloat32(at, value(s, n), true);
      at += 4;
    }
  }
  return bytes.buffer;
}

// —— SPZ 夹具（Task 4）：SAMPLE_SPZ / buildSplatSpz，全局 CompressionStream('gzip') 现压 ——

/** SPZ 扩展记录规格。 */
export interface SpzExtensionSpec {
  type: number;
  payload: number[];
}

/** 单个高斯的 SPZ 字节规格（值均为文件字节码值；仅 v1 的 center 是浮点值）。 */
export interface SpzSplatSpec {
  center: [number, number, number];
  alpha: number;
  color: [number, number, number];
  scale: [number, number, number];
  rot: [number, number, number]; // v1/v2 的三字节旋转
  sh: number[]; // SH_VECTORS[阶]×3 个系数字节，系数优先
}

/** buildSplatSpz 的文件规格（gzip 容器）。 */
export interface BuildSplatSpzSpec {
  version: number;
  shDegree: number;
  fractionalBits: number;
  flags: number;
  splats: SpzSplatSpec[];
  /** v3+ 每高斯 4 字节旋转（little-endian u32）；缺省由 rot 推导（encodeSmallestThree）。 */
  rotBytes?: Array<[number, number, number, number]>;
  /** 附加在 SH 段之后的扩展记录。 */
  extensions?: SpzExtensionSpec[];
}

/** 简报默认夹具：version 2、阶 1、fractionalBits 12、flags 0。 */
export const SAMPLE_SPZ: BuildSplatSpzSpec = {
  version: 2,
  shDegree: 1,
  fractionalBits: 12,
  flags: 0,
  splats: [
    { center: [4096, -4096, 0], alpha: 128, color: [255, 0, 128], scale: [128, 128, 128], rot: [128, 128, 128], sh: [128, 128, 128, 128, 128, 128, 128, 128, 128] },
    { center: [0, 2048, 8192], alpha: 255, color: [0, 0, 0], scale: [0, 160, 128], rot: [128, 128, 128], sh: [255, 0, 128, 128, 128, 128, 128, 128, 128] },
  ],
};

/** 夹具内部：三字节旋转 → smallest-three u32（照 Radix encodeSmallestThree，v3+ 缺省推导用）。 */
function fixtureEncodeSmallestThree(rot: [number, number, number]): number {
  const q = rot.map((b) => b / 127.5 - 1);
  const w = Math.sqrt(Math.max(0, 1 - q[0] * q[0] - q[1] * q[1] - q[2] * q[2]));
  const a = [q[0], q[1], q[2], w];
  let largest = 0;
  for (let i = 1; i < 4; i++) if (Math.abs(a[i]) > Math.abs(a[largest])) largest = i;
  const negate = a[largest] < 0 ? 1 : 0;
  let packed = largest;
  for (let i = 0; i < 4; i++) {
    if (i !== largest) {
      const sign = (a[i] < 0 ? 1 : 0) ^ negate;
      const mag = Math.max(0, Math.min(511, Math.round((511 * Math.abs(a[i])) / Math.SQRT1_2)));
      packed = (packed << 10) | (sign << 9) | mag;
    }
  }
  return packed >>> 0;
}

/** 由规格生成 SPZ（gzip 容器）字节流（Node 25 / 浏览器通用 CompressionStream 路径）。 */
export async function buildSplatSpz(spec: BuildSplatSpzSpec): Promise<ArrayBuffer> {
  const { version, shDegree, fractionalBits, flags, splats } = spec;
  const shVecs = ({ 0: 0, 1: 3, 2: 8, 3: 15, 4: 24 } as Readonly<Record<number, number>>)[shDegree] ?? 0;
  const count = splats.length;
  const size = 16
    + count * (version === 1 ? 6 : 9)
    + count * (1 + 3 + 3)
    + count * (version >= 3 ? 4 : 3)
    + count * shVecs * 3
    + (spec.extensions ?? []).reduce((sum, e) => sum + 8 + e.payload.length, 0);
  const bytes = new Uint8Array(size);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x5053474e, true);
  view.setUint32(4, version, true);
  view.setUint32(8, count, true);
  view.setUint8(12, shDegree);
  view.setUint8(13, fractionalBits);
  view.setUint8(14, flags);
  const cBase = 16;
  const aBase = cBase + count * (version === 1 ? 6 : 9);
  const colBase = aBase + count;
  const sBase = colBase + count * 3;
  const rBase = sBase + count * 3;
  const shBase = rBase + count * (version >= 3 ? 4 : 3);
  for (let i = 0; i < count; i++) {
    const s = splats[i];
    if (version === 1) {
      view.setUint16(cBase + i * 6, f32ToF16Bits(s.center[0]), true);
      view.setUint16(cBase + i * 6 + 2, f32ToF16Bits(s.center[1]), true);
      view.setUint16(cBase + i * 6 + 4, f32ToF16Bits(s.center[2]), true);
    } else {
      for (let k = 0; k < 3; k++) {
        const code = Math.max(-0x7fffff, Math.min(0x7fffff, Math.round(s.center[k])));
        bytes[cBase + i * 9 + k * 3] = code & 0xff;
        bytes[cBase + i * 9 + k * 3 + 1] = (code >> 8) & 0xff;
        bytes[cBase + i * 9 + k * 3 + 2] = (code >> 16) & 0xff;
      }
    }
    bytes[aBase + i] = s.alpha;
    for (let k = 0; k < 3; k++) bytes[colBase + i * 3 + k] = s.color[k];
    for (let k = 0; k < 3; k++) bytes[sBase + i * 3 + k] = s.scale[k];
    if (version >= 3) {
      const rb = spec.rotBytes?.[i];
      const packed = rb !== undefined
        ? (rb[0] | (rb[1] << 8) | (rb[2] << 16) | (rb[3] << 24)) >>> 0
        : fixtureEncodeSmallestThree(s.rot);
      view.setUint32(rBase + i * 4, packed, true);
    } else {
      bytes[rBase + i * 3] = s.rot[0];
      bytes[rBase + i * 3 + 1] = s.rot[1];
      bytes[rBase + i * 3 + 2] = s.rot[2];
    }
    for (let b = 0; b < s.sh.length; b++) bytes[shBase + i * shVecs * 3 + b] = s.sh[b];
  }
  let at = shBase + count * shVecs * 3;
  for (const e of spec.extensions ?? []) {
    view.setUint32(at, e.type, true);
    view.setUint32(at + 4, e.payload.length, true);
    at += 8;
    for (const b of e.payload) bytes[at++] = b;
  }
  const gz = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'));
  return await new Response(gz).arrayBuffer();
}

// v1 中心的 f16 编码复用引擎实现（ESM import 提升到模块顶部执行）。
import { f32ToF16Bits } from '../../src/splats/SplatData';

// —— SplatModel / SplatCollection 夹具（Task 13）：synthRaw / makeContext / makeHost ——
// node 环境无 WebGPU 全局枚举 —— 与 tests/effect/bowSpray.spec.ts 同款补桩。
// 放在模块体（而非 spec 顶层）：ESM import 先于导入方语句执行，本文件被 spec
// 导入时桩已就位，之后 spec 调用的 uploadSplatData 才读 GPUBufferUsage。
const fixtureGlobals = globalThis as unknown as Record<string, unknown>;
fixtureGlobals.GPUBufferUsage ??= { STORAGE: 128, UNIFORM: 64, COPY_DST: 8, COPY_SRC: 4, VERTEX: 32 };

import type { Context } from '../../src/renderer/Context';
import { SplatCollection } from '../../src/splats/SplatCollection';
import type { SplatRawInput, SplatShDegree } from '../../src/splats/SplatData';

/**
 * 合成 n 个高斯的原始数组：位置按 (i mod 周期) 铺开保证包围盒非退化，
 * 旋转取单位四元数，尺度 / 颜色 / 不透明度定值；阶 > 0 时给满额 shRest。
 */
export function synthRaw(n: number, degree: SplatShDegree): SplatRawInput {
  const positions = new Float32Array(n * 3);
  const scales = new Float32Array(n * 3);
  const rotations = new Float32Array(n * 4);
  const rgb = new Float32Array(n * 3);
  const opacity = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    positions[i * 3] = (i % 17) * 0.5;
    positions[i * 3 + 1] = ((i * 7) % 13) * 0.25;
    positions[i * 3 + 2] = ((i * 3) % 11) * 0.125;
    scales[i * 3] = 0.01;
    scales[i * 3 + 1] = 0.02;
    scales[i * 3 + 2] = 0.03;
    rotations[i * 4 + 3] = 1; // w = 1，其余 0
    rgb[i * 3] = 0.5;
    rgb[i * 3 + 1] = 0.5;
    rgb[i * 3 + 2] = 0.5;
    opacity[i] = 0.9;
  }
  let shRest: Float32Array | null = null;
  if (degree > 0) {
    const perSplat = 3 * ((degree + 1) * (degree + 1) - 1);
    shRest = new Float32Array(n * perSplat);
    for (let i = 0; i < shRest.length; i++) shRest[i] = ((i % 7) - 3) / 8;
  }
  return { positions, scales, rotations, rgb, opacity, shDegree: degree, shRest };
}

/** 记录型 mock 缓冲：只记 label / size / usage 与 destroy 调用。 */
export class SplatMockBuffer {
  destroyed = false;
  constructor(readonly label: string, readonly size: number, readonly usage: number) {}
  destroy(): void {
    this.destroyed = true;
  }
}

export interface SplatMockDevice {
  readonly limits: { maxStorageBufferBindingSize: number };
  readonly buffers: SplatMockBuffer[];
  readonly writes: Array<{ label: string; offset: number; byteLength: number }>;
  createBuffer(descriptor: { label?: string; size: number; usage: number }): SplatMockBuffer;
}

export interface SplatMockContext {
  readonly device: SplatMockDevice;
  writeBuffer(buffer: SplatMockBuffer, offset: number, data: ArrayBufferView | ArrayBuffer): void;
}

/**
 * 把 mock Context 收口成引擎 `Context` 类型：mock 只实现被调用的成员
 * （device / writeBuffer），传给要求真实 `Context` 的 API 时用本助手显式断言。
 */
export function asContext(mock: SplatMockContext): Context {
  return mock as unknown as Context;
}

/** 记录型 mock Context：createBuffer 只记账，writeBuffer 只记长度（不碰真 GPU）。 */
export function makeContext(options: { maxStorageBufferBindingSize?: number } = {}): SplatMockContext {
  const buffers: SplatMockBuffer[] = [];
  const writes: Array<{ label: string; offset: number; byteLength: number }> = [];
  const device: SplatMockDevice = {
    limits: { maxStorageBufferBindingSize: options.maxStorageBufferBindingSize ?? 134217728 },
    buffers,
    writes,
    createBuffer(descriptor) {
      const buffer = new SplatMockBuffer(descriptor.label ?? '', descriptor.size, descriptor.usage);
      buffers.push(buffer);
      return buffer;
    },
  };
  const context: SplatMockContext = {
    device,
    writeBuffer(buffer, offset, data) {
      writes.push({ label: buffer.label, offset, byteLength: data.byteLength });
    },
  };
  return context;
}

/** SplatSceneHost 的测试宿主：_context（mock）+ 空集合 + 计数版 TAA 通知。 */
export interface SplatTestHost {
  readonly _context: Context;
  readonly splats: SplatCollection;
  readonly device: SplatMockDevice;
  readonly taaCalls: number;
  taa: { notifyContentChange(): void };
}

export function makeHost(options: { maxStorageBufferBindingSize?: number } = {}): SplatTestHost {
  const ctx = makeContext(options);
  let taaCalls = 0;
  const host = {
    _context: asContext(ctx),
    splats: new SplatCollection(),
    device: ctx.device,
    taa: {
      notifyContentChange() {
        taaCalls++;
      },
    },
    get taaCalls() {
      return taaCalls;
    },
  };
  return host;
}
