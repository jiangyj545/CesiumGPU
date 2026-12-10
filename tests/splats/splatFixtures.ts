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
