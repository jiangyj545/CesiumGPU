/**
 * osgb.spec.ts – OSGB 二进制读写（OsgbBinary）、数据层（OsgbData）、样本写出器
 * （OsgbWriter）与调度器（OsgbTileset）单测。
 *
 * 全部走内存字节 / 假 device（记录型），不触网、不依赖 WebGPU 运行时；
 * WebGPU 位常量（GPUBufferUsage 等）用 vi.stubGlobal 补桩。
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  OsgbError,
  OSGB_DATA_TYPE,
  OSGB_PIXEL_FORMAT,
  OSGB_PRIMITIVE_MODE,
  isOsgbClassRegistered,
  osgbIsA,
  readNodePath,
  readOsgbObject,
  registerOsgbClass,
  writeNodePath,
  writeOsgbObject,
} from '../../src/loader/OsgbBinary';
import type { OsgbObject, OsgbValue, OsgbVec3 } from '../../src/loader/OsgbBinary';
import {
  buildInterleavedVertices,
  buildPrimitiveFromOsgb,
  computeOsgbMeshBounds,
  computeSmoothNormals,
  defaultOrigin,
  extractGeometry,
  extractOsgbScene,
  osgbFindAll,
  osgbGet,
  osgbGetList,
  osgbGetNumeric,
  osgbGetNumber,
  osgbGetObject,
  osgbGetString,
  osgbMatrixTransformPoint,
  parseOsgb,
  resolveOsgbTextureUrl,
} from '../../src/loader/OsgbData';
import type { OsgbMeshEntry } from '../../src/loader/OsgbData';
import {
  createGeometryObject,
  createGeode,
  createGroup,
  createMaterial,
  createMatrixTransform,
  createPagedLOD,
  createSampleOsgbTileset,
  createStateSet,
  createTexture2D,
  enuToEcefMatrix,
  geodeticToEcefMeters,
  osgbObject,
} from '../../src/loader/OsgbWriter';
import { OsgbTileset, resolveOsgbTileUrl } from '../../src/loader/OsgbTilesetProvider';
import type { OsgbTileNode } from '../../src/loader/OsgbTilesetProvider';
import { Camera } from '../../src/scene/Camera';
import { PrimitiveCollection } from '../../src/scene/Primitive';
import type { Primitive } from '../../src/scene/Primitive';
import type { Scene } from '../../src/scene/Scene';
import type { Context } from '../../src/renderer/Context';
import { TILESET_EARTH_SCALE } from '../../src/tileset/TilesetContentLoader';
import { Cartesian3 } from '../../src/math/Cartesian3';
import { Cartographic } from '../../src/math/Cartographic';

// ── 测试专用类：覆盖全部标量 / 复合类型 ─────────────────────────────────────

registerOsgbClass({
  className: 'test::Scalars',
  base: 'osg::Object',
  properties: [
    { name: 'B', type: 'bool' },
    { name: 'C', type: 'char' },
    { name: 'Uc', type: 'uchar' },
    { name: 'S', type: 'short' },
    { name: 'Us', type: 'ushort' },
    { name: 'I', type: 'int' },
    { name: 'Ui', type: 'uint' },
    { name: 'F', type: 'float' },
    { name: 'D', type: 'double' },
    { name: 'Ll', type: 'longlong' },
    { name: 'Str', type: 'string' },
    { name: 'V2', type: 'vec2' },
    { name: 'V3', type: 'vec3' },
    { name: 'V4', type: 'vec4' },
    { name: 'Q', type: 'quat' },
    { name: 'P', type: 'plane' },
    { name: 'M', type: 'matrixd' },
    { name: 'E', type: 'enum' },
    { name: 'List', type: 'list', of: 'uint' },
    { name: 'Map', type: 'map', key: 'uint', value: 'double' },
    { name: 'Sphere', type: 'sphere' },
    { name: 'Nested', type: 'object' },
  ],
});

// ── 工具 ─────────────────────────────────────────────────────────────────────

const LON = 114.30;
const LAT = 30.54;

function toBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

/** 去掉 UniqueID 后的结构化快照（id 由写出器分配，往返不比对）。 */
function snapshot(value: unknown): unknown {
  if (ArrayBuffer.isView(value)) return { typed: value.constructor.name, data: Array.from(value as unknown as ArrayLike<number>) };
  if (Array.isArray(value)) return value.map(snapshot);
  if (typeof value === 'object' && value !== null && 'className' in value && 'properties' in value) {
    const obj = value as OsgbObject;
    return {
      className: obj.className,
      properties: obj.properties.filter((p) => p.name !== 'UniqueID').map((p) => [p.name, snapshot(p.value)]),
    };
  }
  if (typeof value === 'object' && value !== null && 'width' in value && 'data' in value) {
    const img = value as { width: number; height: number; pixelFormat: number; dataType: number; compressed: boolean; data: Uint8Array };
    return { width: img.width, height: img.height, pixelFormat: img.pixelFormat, dataType: img.dataType, compressed: img.compressed, data: Array.from(img.data) };
  }
  return value;
}

function roundTrip(obj: OsgbObject, byteOrder?: 'little' | 'big'): OsgbObject {
  return readOsgbObject(toBuffer(writeOsgbObject(obj, { byteOrder })));
}

function withState(node: OsgbObject, stateSet: OsgbObject | null): OsgbObject {
  for (const p of node.properties) if (p.name === 'StateSet') p.value = stateSet;
  return node;
}

function getVec3(obj: OsgbObject, name: string): OsgbVec3 {
  const v = osgbGet(obj, name);
  return Array.isArray(v) ? (v as OsgbVec3) : [NaN, NaN, NaN];
}

/** 以城市中心为原点、边长 2 m 的水平四边形（局部 ENU 米制）。 */
function quadMesh(): OsgbGeometryInputLike {
  return {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  };
}
interface OsgbGeometryInputLike {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  indices: Uint16Array;
}

// ── 假 device / context（记录型）────────────────────────────────────────────

interface FakeBuffer { label: string; size: number; destroyed: boolean }
interface FakeTexture { label: string; width: number; height: number; destroyed: boolean }
interface FakeGpuLog {
  buffers: FakeBuffer[];
  textures: FakeTexture[];
  /** Primitive.VBO 写入（Float32Array 原样）。 */
  vboWrites: Float32Array[];
  textureWrites: Array<{ label: string; bytes: number }>;
}

function makeFakeContext(): { context: Context; log: FakeGpuLog } {
  const log: FakeGpuLog = { buffers: [], textures: [], vboWrites: [], textureWrites: [] };
  const device = {
    createBuffer: (desc: GPUBufferDescriptor): GPUBuffer => {
      const b: FakeBuffer = { label: desc.label ?? '', size: desc.size, destroyed: false };
      log.buffers.push(b);
      return { label: desc.label, destroy: () => { b.destroyed = true; } } as unknown as GPUBuffer;
    },
    createTexture: (desc: GPUTextureDescriptor): GPUTexture => {
      const size = desc.size as GPUExtent3DDict;
      const t: FakeTexture = { label: desc.label ?? '', width: size.width ?? 0, height: size.height ?? 0, destroyed: false };
      log.textures.push(t);
      return {
        label: desc.label,
        createView: () => ({ label: desc.label }) as unknown as GPUTextureView,
        destroy: () => { t.destroyed = true; },
      } as unknown as GPUTexture;
    },
    queue: {
      writeBuffer: (buffer: GPUBuffer, _offset: number, data: BufferSource): void => {
        if (buffer.label === 'Primitive.VBO') log.vboWrites.push(new Float32Array(data as Float32Array));
      },
      writeTexture: (dest: GPUTexelCopyTextureInfo, data: BufferSource): void => {
        log.textureWrites.push({ label: String(dest.texture.label), bytes: (data as Uint8Array).byteLength });
      },
      copyExternalImageToTexture: (): void => { throw new Error('copyExternalImageToTexture 不应在本测试出现'); },
    },
  };
  const context = {
    device,
    writeBuffer: (buffer: GPUBuffer, offset: number, data: BufferSource): void => { device.queue.writeBuffer(buffer, offset, data); },
    createSampler: (): GPUSampler => ({ label: 'sampler' }) as unknown as GPUSampler,
  };
  return { context: context as unknown as Context, log };
}

const GPU_CONSTS = {
  GPUBufferUsage: { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 },
  GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
};

beforeEach(() => {
  for (const [name, value] of Object.entries(GPU_CONSTS)) vi.stubGlobal(name, value);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ── OsgbBinary ───────────────────────────────────────────────────────────────

describe('OsgbBinary – 基础类型双向往返', () => {
  const matrix = new Float64Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16].map((x) => x * 0.5));
  const scalars = (): OsgbObject => osgbObject('test::Scalars', {
    Name: '中文 名字 with spaces', DataVariance: 2, UserDataContainer: null,
    B: true, C: -7, Uc: 200, S: -3000, Us: 60000, I: -123456789, Ui: 4000000000,
    F: 1.25, D: 3.141592653589793, Ll: 9007199254740991,
    Str: 'Tile_+000_+000_L0_0.osgb',
    V2: [0.25, -0.5], V3: [1.5, 2.5, -3.75], V4: [0.5, 0.25, 1.5, 1],
    Q: [0.1, 0.2, 0.3, 0.9], P: [1, 0, 0, -2.5], M: matrix, E: 4,
    List: new Uint32Array([3, 1, 4, 1, 5]),
    Map: [10, 1.5, 20, 2.5],
    Sphere: { center: [1, 2, 3], radius: 500.5 },
    Nested: osgbObject('osg::UserObject', { Name: 'nested', DataVariance: 1, UserDataContainer: null, Value: 'v' }),
  });

  it('小端：全部标量 / 向量 / 矩阵 / 列表 / 映射 / 球 / 嵌套对象逐位往返', () => {
    const back = roundTrip(scalars());
    expect(snapshot(back)).toEqual(snapshot(scalars()));
    expect(back.className).toBe('test::Scalars');
    expect(osgbGetNumber(back, 'Ui')).toBe(4000000000);
    expect(osgbGetNumber(back, 'Ll')).toBe(9007199254740991);
    expect(osgbGetString(back, 'Str')).toBe('Tile_+000_+000_L0_0.osgb');
    expect(Array.from(osgbGetNumeric(back, 'M') as Float64Array)).toEqual(Array.from(matrix));
    expect(Array.from(osgbGetNumeric(back, 'List') as Uint32Array)).toEqual([3, 1, 4, 1, 5]);
  });

  it('大端写出（byteOrder: big）同样往返；magic 固定大端 0x0DBDF7EE', () => {
    const bytes = writeOsgbObject(scalars(), { byteOrder: 'big' });
    expect([...bytes.slice(0, 4)]).toEqual([0x0d, 0xbd, 0xf7, 0xee]);
    expect(bytes[4]).toBe(1);
    expect(snapshot(readOsgbObject(toBuffer(bytes)))).toEqual(snapshot(scalars()));
  });

  it('小端文件头：byteOrder 标志 0、version 161、FIELDS 0、根前 BEGIN_BRACKET', () => {
    const bytes = writeOsgbObject(createGroup([], 'g'));
    const view = new DataView(toBuffer(bytes));
    expect(view.getUint8(4)).toBe(0);
    expect(view.getUint32(8, true)).toBe(161);
    expect(view.getUint32(12, true)).toBe(0);
    expect(view.getUint32(16, true)).toBe(0);
    expect(view.getUint32(bytes.byteLength - 4, true)).toBe(1); // 根后 END_BRACKET
  });

  it('类注册表：registerOsgbClass 扩展基类链；osgbIsA 沿 base 判定', () => {
    expect(isOsgbClassRegistered('test::Scalars')).toBe(true);
    expect(isOsgbClassRegistered('osg::PagedLOD')).toBe(true);
    const mt = roundTrip(createMatrixTransform(new Float64Array(16), []));
    expect(osgbIsA(mt, 'osg::MatrixTransform')).toBe(true);
    expect(osgbIsA(mt, 'osg::Group')).toBe(true);
    expect(osgbIsA(mt, 'osg::PagedLOD')).toBe(false);
  });

  it('模块顶层不依赖 TextEncoder / TextDecoder（懒初始化：加载零副作用，首次编解码才创建并复用）', async () => {
    const OrigTextEncoder = globalThis.TextEncoder;
    const OrigTextDecoder = globalThis.TextDecoder;
    vi.resetModules();
    vi.stubGlobal('TextEncoder', undefined);
    vi.stubGlobal('TextDecoder', undefined);
    try {
      const mod = await import('../../src/loader/OsgbBinary');

      let encCalls = 0;
      let decCalls = 0;
      class SpyTextEncoder extends OrigTextEncoder {
        constructor() {
          super();
          encCalls += 1;
        }
      }
      class SpyTextDecoder extends OrigTextDecoder {
        constructor(label?: string, options?: TextDecoderOptions) {
          super(label, options);
          decCalls += 1;
        }
      }
      vi.stubGlobal('TextEncoder', SpyTextEncoder);
      vi.stubGlobal('TextDecoder', SpyTextDecoder);

      const obj: OsgbObject = {
        className: 'osg::Group',
        properties: [{ name: 'Name', value: '懒加载组' }],
      };
      const bytes = mod.writeOsgbObject(obj);
      const back = mod.readOsgbObject(toBuffer(bytes));
      expect(back.className).toBe('osg::Group');
      expect(back.properties.find((p) => p.name === 'Name')?.value).toBe('懒加载组');
      // 触发 detectTextOrTruncated 分支，同样复用同一 TextDecoder
      const textBytes = new OrigTextEncoder().encode('osg::Group {}');
      expect(() => mod.readOsgbObject(toBuffer(textBytes))).toThrow(/文本 .osg \/ .osgt 变体/);
      expect(encCalls).toBe(1);
      expect(decCalls).toBe(1);
    } finally {
      vi.stubGlobal('TextEncoder', OrigTextEncoder);
      vi.stubGlobal('TextDecoder', OrigTextDecoder);
    }
  });
});

describe('OsgbBinary – 错误输入', () => {
  it('非法 magic 抛 OsgbError', () => {
    expect(() => readOsgbObject(new Uint8Array(64).buffer)).toThrow(OsgbError);
    expect(() => readOsgbObject(new Uint8Array(64).buffer)).toThrow(/magic/);
  });

  it('文本 .osg 变体被识别并给出转二进制的提示', () => {
    const text = new TextEncoder().encode('osg::Group {\n  Name "x"\n}\n');
    expect(() => readOsgbObject(text.buffer as ArrayBuffer)).toThrow(OsgbError);
    expect(() => readOsgbObject(text.buffer as ArrayBuffer)).toThrow(/文本 .osg \/ .osgt 变体/);
  });

  it('截断缓冲在任意切点都抛 OsgbError（不静默、不越界）', () => {
    const bytes = writeOsgbObject(createMatrixTransform(new Float64Array(16).fill(0.25), []));
    for (const cut of [0, 4, 9, 15, 16, 40, bytes.length - 7, bytes.length - 1]) {
      expect(() => readOsgbObject(toBuffer(bytes.slice(0, cut))), `切点 ${cut}`).toThrow(OsgbError);
    }
    expect(readOsgbObject(toBuffer(bytes)).className).toBe('osg::MatrixTransform');
  });

  it('未注册类（写出）、未知属性名（写出 / 读入）均抛 OsgbError', () => {
    expect(() => writeOsgbObject(osgbObject('osg::NoSuchClass', { Name: 'x' }))).toThrow(/未注册的类/);
    expect(() => writeOsgbObject(osgbObject('osg::Group', { Name: 'x', Bogus: 1 } as Record<string, OsgbValue>))).toThrow(/未在注册表中定义/);
    // 读入侧：把合法流里的属性名 "Name" 改成 "Namb"（同长度）→ 未知属性
    const bytes = writeOsgbObject(createGroup([], 'g'));
    const enc = new TextEncoder();
    const className = enc.encode('osg::Group');
    let at = -1;
    for (let i = 0; i + className.length <= bytes.length && at < 0; i++) {
      if (className.every((c, k) => bytes[i + k] === c)) at = i;
    }
    expect(at).toBeGreaterThan(0);
    const nameAt = bytes.findIndex((_b, i) => i > at && enc.encode('Name').every((c, k) => bytes[i + k] === c));
    expect(nameAt).toBeGreaterThan(at);
    const patched = bytes.slice();
    patched.set(enc.encode('Namb'), nameAt);
    expect(() => readOsgbObject(toBuffer(patched))).toThrow(/未在注册表中定义/);
  });
});

describe('OsgbBinary – 回引与 NodePath', () => {
  it('同一对象被引用两次：第二次按 UniqueID 回引（字节更少），读回为同一实例', () => {
    const shared = createMaterial({ diffuse: [0.5, 0.5, 0.5, 1] });
    const sharedBytes = writeOsgbObject(createGroup([createGeode([
      withState(createGeometryObject(quadMesh()), createStateSet(shared, null)),
      withState(createGeometryObject(quadMesh()), createStateSet(shared, null)),
    ])]));
    const distinctBytes = writeOsgbObject(createGroup([createGeode([
      withState(createGeometryObject(quadMesh()), createStateSet(createMaterial({ diffuse: [0.5, 0.5, 0.5, 1] }), null)),
      withState(createGeometryObject(quadMesh()), createStateSet(createMaterial({ diffuse: [0.5, 0.5, 0.5, 1] }), null)),
    ])]));
    expect(sharedBytes.byteLength).toBeLessThan(distinctBytes.byteLength - 100);

    const back = readOsgbObject(toBuffer(sharedBytes));
    const geode = osgbGetList(back, 'Children')?.[0] as OsgbObject;
    const drawables = osgbGetList(geode, 'Drawables') as OsgbObject[];
    const s1 = osgbGetObject(drawables[0], 'StateSet') as OsgbObject;
    const s2 = osgbGetObject(drawables[1], 'StateSet') as OsgbObject;
    expect(s1).not.toBe(s2); // 两个 StateSet 各自完整写出
    const m1 = (osgbGetList(s1, 'AttributeList') as OsgbObject[])[1];
    const m2 = (osgbGetList(s2, 'AttributeList') as OsgbObject[])[1];
    expect(m1).toBe(m2); // 回引 → 同一实例
    expect(osgbGet(m2 as OsgbObject, 'Diffuse')).toEqual([0.5, 0.5, 0.5, 1]);
  });

  it('osg::NodePath 写读往返（重复节点按回引写出）', () => {
    const a = createGroup([], 'a');
    const b = createGroup([a], 'b');
    const path = readNodePath(toBuffer(writeNodePath([b, a, b])));
    expect(path.length).toBe(3);
    expect(path[0]).toBe(path[2]);
    expect(osgbGetString(path[0], 'Name')).toBe('b');
    expect(osgbGetString(path[1], 'Name')).toBe('a');
  });
});

// ── 几何 / 纹理往返 ─────────────────────────────────────────────────────────

describe('OsgbBinary / OsgbData – 几何与纹理往返', () => {
  it('Geometry + DrawElementsUShort：顶点 / 法线 / 索引逐位一致，UV 翻转 v', () => {
    const q = quadMesh();
    const back = roundTrip(createGeometryObject(q));
    const g = extractGeometry(back);
    expect(Array.from(g.positions)).toEqual(Array.from(q.positions));
    expect(Array.from(g.normals)).toEqual(Array.from(q.normals));
    expect(Array.from(g.uvs)).toEqual([0, 1, 1, 1, 1, 0, 0, 0]); // GL → glTF v 约定
    expect(Array.from(g.indices)).toEqual([0, 1, 2, 0, 2, 3]);
    expect(g.vertexCount).toBe(4);
    const sets = osgbGetList(back, 'PrimitiveSetList') as OsgbObject[];
    expect(sets[0].className).toBe('osg::DrawElementsUShort');
    expect(Array.from(osgbGetNumeric(sets[0], 'Indices') as Uint16Array)).toEqual([0, 1, 2, 0, 2, 3]);
  });

  it('Geometry + DrawElementsUInt + Vec4ubArray 顶点色：索引 / 颜色逐位一致', () => {
    const q = quadMesh();
    const colors = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255]);
    const back = roundTrip(createGeometryObject({ ...q, indices: new Uint32Array([0, 1, 2, 0, 2, 3]), colors }));
    const g = extractGeometry(back);
    expect(Array.from(g.indices)).toEqual([0, 1, 2, 0, 2, 3]);
    expect(g.colors).not.toBeNull();
    expect(Array.from(g.colors as Float32Array).map((v) => Math.round(v * 255))).toEqual(Array.from(colors));
    const sets = osgbGetList(back, 'PrimitiveSetList') as OsgbObject[];
    expect(sets[0].className).toBe('osg::DrawElementsUInt');
  });

  it('内嵌 Image 像素往返：尺寸 / 格式 / 字节逐位一致，extractOsgbScene 取到 rgba', () => {
    const rgba = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 9, 9, 9, 255]);
    const tex = createTexture2D({ width: 2, height: 2, rgba }, 'inline');
    const back = roundTrip(createGroup([createGeode([withState(createGeometryObject(quadMesh()), createStateSet(null, tex))])]));
    const scene = extractOsgbScene(back);
    expect(scene.meshes.length).toBe(1);
    const ref = scene.meshes[0].texture;
    expect(ref).not.toBeNull();
    expect(ref?.fileName).toBe('');
    expect(ref?.image?.width).toBe(2);
    expect(ref?.image?.height).toBe(2);
    expect(ref?.image?.pixelFormat).toBe(OSGB_PIXEL_FORMAT.RGBA);
    expect(ref?.image?.dataType).toBe(OSGB_DATA_TYPE.UNSIGNED_BYTE);
    expect(Array.from(ref?.image?.data ?? new Uint8Array(0))).toEqual(Array.from(rgba));
  });

  it('外部纹理引用：只记录文件名，不内嵌像素；URL 相对 .osgb 所在目录', () => {
    const tex = createTexture2D({ fileName: 'facade.png', writeHint: 2 }, 'facade');
    const back = roundTrip(createGroup([createGeode([withState(createGeometryObject(quadMesh()), createStateSet(createMaterial(), tex))])]));
    const scene = extractOsgbScene(back);
    const ref = scene.meshes[0].texture;
    expect(ref?.fileName).toBe('facade.png');
    expect(ref?.image).toBeNull();
    expect(scene.meshes[0].material.diffuse[0]).toBeCloseTo(0.85, 6);
    expect(resolveOsgbTextureUrl('facade.png', '/data/osgb/sample/Tile_+000_+000/Tile_+000_+000.osgb'))
      .toBe('/data/osgb/sample/Tile_+000_+000/facade.png');
    expect(resolveOsgbTextureUrl('https://cdn.example.com/a.png', '/x/y.osgb')).toBe('https://cdn.example.com/a.png');
  });

  it('嵌套 Group / MatrixTransform / Geode / PagedLOD 往返：结构、矩阵（逐位）、RangeList、UserDataContainer', () => {
    const matrix = enuToEcefMatrix(LON, LAT, 20);
    const center = geodeticToEcefMeters(LON, LAT, 0);
    const lod = createPagedLOD({
      name: 'L0',
      center,
      radius: 500,
      ranges: [[0, 3000], [3000, 1e30]],
      fileNames: ['child.osgb', ''],
      children: [createMatrixTransform(matrix, [createGeode([createGeometryObject(quadMesh())], 'geode')], 'mt')],
      userData: [{ name: 'nodetype', value: osgbObject('osg::UserObject', { Name: '', DataVariance: 0, Value: 'osgb' }) }],
    });
    const back = roundTrip(lod);
    expect(back.className).toBe('osg::PagedLOD');
    const children = osgbGetList(back, 'Children') as OsgbObject[];
    expect(children.length).toBe(1);
    const mt = children[0];
    expect(osgbGetString(mt, 'Name')).toBe('mt');
    expect(Array.from(osgbGetNumeric(mt, 'Matrix') as Float64Array)).toEqual(Array.from(matrix));
    const geode = (osgbGetList(mt, 'Children') as OsgbObject[])[0];
    expect(geode.className).toBe('osg::Geode');
    expect((osgbGetList(geode, 'Drawables') as OsgbObject[]).length).toBe(1);
    expect(getVec3(back, 'Center')[0]).toBeCloseTo(center[0], 6);
    // RangeList 为 Vec2f（float32）：1e30 往返即 f32 舍入值（真实 OSG 文件同理）
    expect(Array.from(osgbGetNumeric(back, 'RangeList') as Float64Array)).toEqual([0, 3000, 3000, Math.fround(1e30)]);
    expect(osgbGetList(back, 'FileNameList')).toEqual(['child.osgb', '']);
    const udc = osgbGetObject(back, 'UserDataContainer') as OsgbObject;
    const values = osgbGet(udc, 'Values') as Array<{ name: string; value: OsgbObject | null }>;
    expect(values[0].name).toBe('nodetype');
    expect(osgbGetString(values[0].value, 'Value')).toBe('osgb');
    expect(osgbFindAll(back, 'osg::Geometry').length).toBe(1);
    expect(osgbFindAll(back, 'osg::PagedLOD').length).toBe(1);
    expect(osgbFindAll(back, 'osg::Node').length).toBe(4); // PagedLOD + MatrixTransform + Geode + Geometry
  });
});

describe('OsgbData – 几何三角化与法线', () => {
  it('TRIANGLE_STRIP / TRIANGLE_FAN / DrawArrays 展开为独立三角形；非三角形模式跳过并计数', () => {
    const positions = new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 2, 0, 0]);
    const strip = osgbObject('osg::DrawElementsUShort', { Name: '', DataVariance: 0, DrawMode: OSGB_PRIMITIVE_MODE.TRIANGLE_STRIP, Indices: new Uint16Array([0, 1, 2, 3, 4]) });
    const fan = osgbObject('osg::DrawElementsUInt', { Name: '', DataVariance: 0, DrawMode: OSGB_PRIMITIVE_MODE.TRIANGLE_FAN, Indices: new Uint32Array([0, 1, 2, 3]) });
    const arrays = osgbObject('osg::DrawArrays', { Name: '', DataVariance: 0, DrawMode: OSGB_PRIMITIVE_MODE.TRIANGLES, First: 1, Count: 3 });
    const lines = osgbObject('osg::DrawArrays', { Name: '', DataVariance: 0, DrawMode: OSGB_PRIMITIVE_MODE.LINES, First: 0, Count: 2 });
    const geometry = osgbObject('osg::Geometry', {
      Name: '', DataVariance: 0, InitialBound: null, CullingActive: true, NodeMask: 0xffffffff, StateSet: null, Descriptions: [],
      VertexArray: positions, NormalArray: new Float32Array(0), ColorArray: null, TexCoordArray: [],
      PrimitiveSetList: [strip, fan, arrays, lines],
    });
    const g = extractGeometry(geometry);
    expect(g.skippedPrimitiveSets).toBe(1);
    // strip 5 点 → 3 三角（奇数位交换前两索引保持绕序）；fan 4 点 → 2 三角；DrawArrays(first 1, count 3) → 1 三角
    expect(Array.from(g.indices.slice(0, 9))).toEqual([0, 1, 2, 2, 1, 3, 2, 3, 4]);
    expect(Array.from(g.indices.slice(9, 15))).toEqual([0, 1, 2, 0, 2, 3]);
    expect(Array.from(g.indices.slice(15))).toEqual([1, 2, 3]);
    expect(g.indices.length).toBe(18);
    // 无 NormalArray → 面法线累加生成，全部单位长度（z=0 平面 → (0,0,1)）
    for (let v = 0; v < g.vertexCount; v++) {
      expect(g.normals[v * 3 + 2]).toBeCloseTo(1, 5);
    }
  });

  it('computeSmoothNormals：单个三角形三顶点法线 = 单位面法线', () => {
    const n = computeSmoothNormals(new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0]), [0, 1, 2]);
    expect(Array.from(n)).toEqual([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  });
});

// ── buildPrimitiveFromOsgb ──────────────────────────────────────────────────

function makeMesh(): OsgbMeshEntry {
  const scene = extractOsgbScene(createGroup([createMatrixTransform(enuToEcefMatrix(LON, LAT, 0), [createGeode([createGeometryObject(quadMesh())])])]));
  return scene.meshes[0];
}

describe('buildPrimitiveFromOsgb – 顶点布局与 origin', () => {
  it('交错 8 float/顶点：pos = M·p/R − origin、normal = 天顶方向、uv 翻转 v', () => {
    const mesh = makeMesh();
    const origin = defaultOrigin(mesh);
    const vertices = buildInterleavedVertices(mesh, origin);
    expect(vertices.length).toBe(4 * 8);
    const p: OsgbVec3 = [0, 0, 0];
    const lat = (LAT * Math.PI) / 180;
    const lon = (LON * Math.PI) / 180;
    for (let v = 0; v < 4; v++) {
      osgbMatrixTransformPoint(mesh.matrix, mesh.geometry.positions[v * 3], mesh.geometry.positions[v * 3 + 1], mesh.geometry.positions[v * 3 + 2], p);
      expect(vertices[v * 8]).toBeCloseTo(p[0] / TILESET_EARTH_SCALE - origin[0], 9);
      expect(vertices[v * 8 + 1]).toBeCloseTo(p[1] / TILESET_EARTH_SCALE - origin[1], 9);
      expect(vertices[v * 8 + 2]).toBeCloseTo(p[2] / TILESET_EARTH_SCALE - origin[2], 9);
      // 局部 (0,0,1) = ENU 天顶 → ECEF 单位向量 (cosφcosλ, cosφsinλ, sinφ)
      expect(vertices[v * 8 + 3]).toBeCloseTo(Math.cos(lat) * Math.cos(lon), 6);
      expect(vertices[v * 8 + 4]).toBeCloseTo(Math.cos(lat) * Math.sin(lon), 6);
      expect(vertices[v * 8 + 5]).toBeCloseTo(Math.sin(lat), 6);
    }
    expect([vertices[6], vertices[7], vertices[14], vertices[15]]).toEqual([0, 1, 1, 1]);
    // origin = 世界包围球中心（归一化）→ 乘回米制后反算经纬度 ≈ 城市中心
    const cart = Cartographic.fromCartesian(new Cartesian3(origin[0] * TILESET_EARTH_SCALE, origin[1] * TILESET_EARTH_SCALE, origin[2] * TILESET_EARTH_SCALE));
    expect((cart.longitude * 180) / Math.PI).toBeCloseTo(LON, 4);
    expect((cart.latitude * 180) / Math.PI).toBeCloseTo(LAT, 4);
  });

  it('buildPrimitiveFromOsgb：VBO 写入即交错顶点，origin 传入，包围球以 origin 为中心', () => {
    const { context, log } = makeFakeContext();
    const mesh = makeMesh();
    const origin = defaultOrigin(mesh);
    const primitive = buildPrimitiveFromOsgb(context, mesh, { textureLoader: null });
    expect(log.vboWrites.length).toBe(1);
    expect(Array.from(log.vboWrites[0])).toEqual(Array.from(buildInterleavedVertices(mesh, origin)));
    const sphere = primitive.boundingSphere;
    expect(sphere.center.x).toBeCloseTo(origin[0], 12);
    expect(sphere.center.y).toBeCloseTo(origin[1], 12);
    expect(sphere.center.z).toBeCloseTo(origin[2], 12);
    // 局部包围盒 = 变换后（倾斜到 ECEF 的）四顶点 AABB，半径 = 半对角 × 1.05（归一化单位）
    const verts = buildInterleavedVertices(mesh, origin);
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < 4; v++) for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], verts[v * 8 + k]);
      hi[k] = Math.max(hi[k], verts[v * 8 + k]);
    }
    const halfDiagonal = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    expect(halfDiagonal * TILESET_EARTH_SCALE).toBeGreaterThan(1); // 倾斜平面 AABB 半对角 > 1 m（水平正方形为 √2）
    expect(sphere.radius).toBeCloseTo(halfDiagonal * 1.05, 6);
  });

  it('内嵌 rgba 纹理：createTexture 2×2 + writeTexture 16 字节并挂到 Primitive', () => {
    const { context, log } = makeFakeContext();
    const rgba = new Uint8Array(16).fill(200);
    const tex = createTexture2D({ width: 2, height: 2, rgba });
    const scene = extractOsgbScene(createGroup([createGeode([withState(createGeometryObject(quadMesh()), createStateSet(createMaterial(), tex))])]));
    const primitive = buildPrimitiveFromOsgb(context, scene.meshes[0], {});
    const created = log.textures.find((t) => t.label === 'Osgb.InlineTexture');
    expect(created).toBeDefined();
    expect(created?.width).toBe(2);
    expect(created?.height).toBe(2);
    expect(log.textureWrites.find((w) => w.label === 'Osgb.InlineTexture')?.bytes).toBe(16);
    expect(primitive.show).toBe(true);
  });

  it('纹理加载器异步返回 null / 拒绝：不抛、不挂纹理；拒绝记一条 warn', async () => {
    const { context, log } = makeFakeContext();
    const scene = extractOsgbScene(createGroup([createGeode([withState(createGeometryObject(quadMesh()), createStateSet(null, createTexture2D({ fileName: 'x.png' })))])]));
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const p1 = buildPrimitiveFromOsgb(context, scene.meshes[0], { textureLoader: () => Promise.resolve(null) });
    const p2 = buildPrimitiveFromOsgb(context, scene.meshes[0], { textureLoader: () => Promise.reject(new Error('boom')) });
    await new Promise((r) => setTimeout(r, 0));
    expect(p1.show).toBe(true);
    expect(p2.show).toBe(true);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(log.textures.some((t) => t.label === 'Osgb.InlineTexture')).toBe(false);
  });
});

// ── 合成样本 ────────────────────────────────────────────────────────────────

describe('createSampleOsgbTileset – 合成白模城市', () => {
  const sample = createSampleOsgbTileset();

  it('产出 6 个 .osgb（根 + L0 + 4×L1）+ 1 张外部纹理，总量 ≤ 2 MB，全部可解析', () => {
    expect(sample.files.size).toBe(6);
    expect(sample.textures.size).toBe(1);
    let total = 0;
    for (const [rel, bytes] of sample.files) {
      total += bytes.byteLength;
      expect(rel).toMatch(/^Tile_\+000_\+000\/Tile_\+000_\+000(_L[01]_[0-3])?\.osgb$/);
      expect(() => parseOsgb(toBuffer(bytes))).not.toThrow();
    }
    total += [...sample.textures.values()].reduce((s, t) => s + t.rgba.byteLength, 0);
    expect(total).toBeLessThan(2 * 1024 * 1024);
    expect(sample.buildingCount).toBe(256);
  });

  it('L0 全城 2560 三角、落球中心 ≈ 武汉 114.30E 30.54N；L1 四象限各 1408 三角并引用 facade.png', () => {
    const l0 = extractOsgbScene(parseOsgb(toBuffer(sample.files.get('Tile_+000_+000/Tile_+000_+000_L0_0.osgb') as Uint8Array)));
    expect(l0.meshes.length).toBe(1);
    expect(l0.meshes[0].geometry.indices.length / 3).toBe(2560);
    const cart = Cartographic.fromCartesian(new Cartesian3(...computeOsgbMeshBounds(l0.meshes[0]).center));
    expect((cart.longitude * 180) / Math.PI).toBeCloseTo(LON, 3);
    expect((cart.latitude * 180) / Math.PI).toBeCloseTo(LAT, 3);
    // LOD Center 为 Vec3d：ECEF 米制坐标双精度往返（f32 会有分米级误差）
    const center = l0.lods[0].center as unknown as number[];
    const expected = geodeticToEcefMeters(LON, LAT, 0);
    for (let k = 0; k < 3; k++) expect(Math.abs(center[k] - expected[k])).toBeLessThan(0.5);
    expect(l0.lods[0].fileNames.filter((f) => f).length).toBe(4);
    for (let i = 0; i < 4; i++) {
      const l1 = extractOsgbScene(parseOsgb(toBuffer(sample.files.get(`Tile_+000_+000/Tile_+000_+000_L1_${i}.osgb`) as Uint8Array)));
      expect(l1.meshes[0].geometry.indices.length / 3).toBe(1408);
      expect(l1.meshes[0].texture?.fileName).toBe('facade.png');
    }
  });
});

// ── 调度器 ──────────────────────────────────────────────────────────────────

const BASE = '/data/osgb/sample/';

interface Harness {
  tileset: OsgbTileset;
  collection: PrimitiveCollection;
  log: FakeGpuLog;
  requested: string[];
  pending: Map<string, (buffer: ArrayBuffer) => void>;
}

function makeCamera(height: number): Camera {
  const camera = new Camera();
  camera.setView({ destination: { lon: LON, lat: LAT, height }, orientation: { heading: 0, pitch: -Math.PI / 2 } });
  return camera;
}

async function settle(): Promise<void> {
  for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0));
}

function makeScene(): { scene: Scene; collection: PrimitiveCollection; log: FakeGpuLog } {
  const { context, log } = makeFakeContext();
  const collection = new PrimitiveCollection();
  const scene = { primitives: collection, addPrimitive: (p: Primitive) => { collection.add(p); }, _context: context } as unknown as Scene;
  return { scene, collection, log };
}

function makeFiles(): Map<string, Uint8Array> {
  return new Map([...createSampleOsgbTileset().files].map(([rel, bytes]) => [BASE + rel, bytes] as const));
}

async function makeHarness(options?: { cacheCapacity?: number; manual?: boolean }): Promise<Harness> {
  const files = makeFiles();
  const { scene, collection, log } = makeScene();
  const requested: string[] = [];
  const pending = new Map<string, (buffer: ArrayBuffer) => void>();
  const tileset = new OsgbTileset({
    url: BASE + 'Tile_+000_+000/Tile_+000_+000.osgb',
    scene,
    cacheCapacity: options?.cacheCapacity,
    textureLoader: () => null,
    _fetch: (url: string): Promise<ArrayBuffer> => {
      requested.push(url);
      const bytes = files.get(url);
      if (!bytes) return Promise.reject(new Error(`404 ${url}`));
      if (options?.manual && !url.endsWith('Tile_+000_+000/Tile_+000_+000.osgb')) {
        return new Promise<ArrayBuffer>((resolve) => { pending.set(url, resolve); });
      }
      return Promise.resolve(toBuffer(bytes));
    },
  });
  await tileset.ready();
  return { tileset, collection, log, requested, pending };
}

describe('OsgbTileset – L0/L1 调度', () => {
  it('近 1 km：根 → L0 → 细化到 4 个 L1，L1 就绪后 REPLACE 隐藏 L0', async () => {
    const h = await makeHarness();
    const root = h.tileset.rootNode as OsgbTileNode;
    expect(root.children.length).toBe(1);
    expect(root.children[0].level).toBe(0);
    expect(root.sphere.radius * TILESET_EARTH_SCALE).toBeCloseTo(542, 0);

    h.tileset.update(makeCamera(1000), 1080);
    expect(h.tileset.stats.selected).toBe(1);
    expect(h.requested.length).toBe(2); // 根 + L0
    await settle();
    h.tileset.update(makeCamera(1000), 1080);
    // L0 已加载且发现 4 个 L1 → 细化：4 个 L1 选中并在途，L0 作为回退可见
    expect(h.tileset.stats.selected).toBe(4);
    expect(h.tileset.stats.requested).toBe(4);
    expect(h.tileset.stats.drawn).toBe(1);
    expect(h.tileset.stats.maxVisibleLevel).toBe(0);
    await settle();
    h.tileset.update(makeCamera(1000), 1080);
    expect(h.tileset.stats.drawn).toBe(4);
    expect(h.tileset.stats.maxVisibleLevel).toBe(1);
    expect(h.tileset.stats.triangles).toBe(4 * 1408);
    expect([...h.collection].map((p) => p.show)).toEqual([false, true, true, true, true]);
    const l1 = root.children[0].children;
    expect(l1.map((c) => c.level)).toEqual([1, 1, 1, 1]);
    expect(l1[0].sphere.radius * TILESET_EARTH_SCALE).toBeCloseTo(322, 0);
    expect(h.requested.length).toBe(6);
  });

  it('远 20 km：只请求根 + L0 不细化；来回切换复用缓存零新请求', async () => {
    const h = await makeHarness();
    h.tileset.update(makeCamera(20000), 1080);
    await settle();
    h.tileset.update(makeCamera(20000), 1080);
    expect(h.tileset.stats.selected).toBe(1);
    expect(h.requested.length).toBe(2);
    expect(h.tileset.stats.drawn).toBe(1);
    expect(h.tileset.stats.triangles).toBe(2560);
    expect(h.tileset.stats.maxVisibleLevel).toBe(0);

    h.tileset.update(makeCamera(1000), 1080);
    await settle();
    h.tileset.update(makeCamera(1000), 1080);
    await settle();
    h.tileset.update(makeCamera(1000), 1080);
    expect(h.tileset.stats.drawn).toBe(4);
    h.tileset.update(makeCamera(20000), 1080);
    expect(h.tileset.stats.drawn).toBe(1);
    expect([...h.collection].map((p) => p.show)).toEqual([true, false, false, false, false]);
    expect(h.requested.length).toBe(6);
  });

  it('maximumLevel: 0 时近 1 km 也停在 L0（不请求 L1）', async () => {
    const files = makeFiles();
    const { scene } = makeScene();
    const requested: string[] = [];
    const tileset = new OsgbTileset({
      url: BASE + 'Tile_+000_+000/Tile_+000_+000.osgb', scene, maximumLevel: 0, textureLoader: () => null,
      _fetch: (url: string) => { requested.push(url); return Promise.resolve(toBuffer(files.get(url) as Uint8Array)); },
    });
    await tileset.ready();
    tileset.update(makeCamera(1000), 1080);
    await settle();
    tileset.update(makeCamera(1000), 1080);
    expect(requested.length).toBe(2);
    expect(tileset.stats.drawn).toBe(1);
    expect(tileset.stats.maxVisibleLevel).toBe(0);
  });

  it('LRU 两段式延迟销毁：容量 2 下离开后 L1 先隐藏（未销毁），下一帧才 remove/destroy；之后仍可重新细化', async () => {
    const h = await makeHarness({ cacheCapacity: 2 });
    h.tileset.update(makeCamera(1000), 1080);
    await settle();
    h.tileset.update(makeCamera(1000), 1080); // L0 加载完成、4 个 L1 在途
    const l0BufferCount = h.log.buffers.length;
    await settle();
    h.tileset.update(makeCamera(1000), 1080);
    expect(h.tileset.stats.cached).toBe(6); // 软上限：选中链上的 4 个 L1 暂时超容
    const l1Prims = [...h.collection].slice(1);
    const l1Buffers = h.log.buffers.slice(l0BufferCount);
    expect(l1Buffers.length).toBeGreaterThan(0);
    expect(l1Buffers.every((b) => !b.destroyed)).toBe(true);

    h.tileset.update(makeCamera(20000), 1080); // 离开 → L1 陈旧 → 退休（show=false），尚未销毁
    expect(h.tileset.stats.cached).toBe(2);
    expect(l1Prims.every((p) => !p.show)).toBe(true);
    expect(h.collection.length).toBe(5);
    expect(l1Buffers.every((b) => !b.destroyed)).toBe(true);
    // L1 节点留在树上、置回未加载态（父节点仍知道它们存在 → 以后还能细化）
    const root = h.tileset.rootNode as OsgbTileNode;
    const l1 = root.children[0].children;
    expect(l1.length).toBe(4);
    expect(l1.every((c) => !c.loaded && c.alive && c.children.length === 0)).toBe(true);

    h.tileset.update(makeCamera(20000), 1080); // 下一次 update 开头 flush → 真正销毁
    expect(h.collection.length).toBe(1);
    expect(l1Buffers.every((b) => b.destroyed)).toBe(true);
    expect(h.tileset.stats.drawn).toBe(1);

    // 回到 1 km：4 个 L1 重新请求并再次上屏（被驱逐过的分支不会"卡死"在粗模）
    h.tileset.update(makeCamera(1000), 1080);
    expect(h.tileset.stats.requested).toBe(4);
    await settle();
    h.tileset.update(makeCamera(1000), 1080);
    expect(h.tileset.stats.drawn).toBe(4);
    expect(h.requested.length).toBe(10);
  });

  it('destroy：卸载全部图元；在途请求完成后不得自注册；销毁后 update 为 no-op', async () => {
    const h = await makeHarness({ manual: true });
    h.tileset.update(makeCamera(20000), 1080);
    expect(h.pending.size).toBe(1);
    const l0Url = [...h.pending.keys()][0] as string;
    h.tileset.destroy();
    h.pending.get(l0Url)?.(toBuffer(makeFiles().get(l0Url) as Uint8Array));
    await settle();
    expect(h.collection.length).toBe(0);
    expect(h.tileset.stats.cached).toBe(0);
    expect(h.log.buffers.every((b) => b.destroyed)).toBe(true);
    h.tileset.update(makeCamera(1000), 1080);
    expect(h.requested.length).toBe(2);
  });

  it('纹理由调度器持有：加载器返回的 GPUTexture 挂到对应 Primitive，destroy 时一并销毁', async () => {
    const files = makeFiles();
    const { scene, collection } = makeScene();
    const fakeTextureState = { destroyed: false };
    const fakeTexture = { label: 'FakeFacade', destroy: () => { fakeTextureState.destroyed = true; } } as unknown as GPUTexture;
    const seen: string[] = [];
    const tileset = new OsgbTileset({
      url: BASE + 'Tile_+000_+000/Tile_+000_+000.osgb', scene,
      textureLoader: (ref, baseUrl) => { seen.push(ref.fileName + '@' + baseUrl.slice(-14)); return fakeTexture; },
      _fetch: (url: string) => Promise.resolve(toBuffer(files.get(url) as Uint8Array)),
    });
    await tileset.ready();
    tileset.update(makeCamera(1000), 1080);
    await settle();
    tileset.update(makeCamera(1000), 1080);
    await settle();
    tileset.update(makeCamera(1000), 1080);
    // L0 的内嵌纹理 + 4 个 L1 的外部 facade.png 各调用一次加载器；baseUrl 为各自 .osgb 的 URL
    expect(seen.length).toBe(5);
    expect(seen.filter((s) => s.startsWith('facade.png@')).length).toBe(4);
    expect(seen.every((s) => s.endsWith('.osgb'))).toBe(true);
    const l0 = collection.get(0) as unknown as { _texture: GPUTexture };
    expect(l0._texture).toBe(fakeTexture);
    expect(fakeTextureState.destroyed).toBe(false);
    tileset.destroy();
    expect(fakeTextureState.destroyed).toBe(true);
  });

  it('单瓦片损坏：计数 + console.error + 30s 内不重试，不炸整树，不挂接子块', async () => {
    const files = makeFiles();
    files.set(BASE + 'Tile_+000_+000/Tile_+000_+000_L0_0.osgb', new Uint8Array([1, 2, 3]));
    const { scene } = makeScene();
    const requested: string[] = [];
    const error = vi.spyOn(console, 'error').mockImplementation(() => {});
    const tileset = new OsgbTileset({
      url: BASE + 'Tile_+000_+000/Tile_+000_+000.osgb', scene, textureLoader: () => null,
      _fetch: (url: string) => { requested.push(url); return Promise.resolve(toBuffer(files.get(url) as Uint8Array)); },
    });
    await tileset.ready();
    tileset.update(makeCamera(20000), 1080);
    await settle();
    tileset.update(makeCamera(20000), 1080);
    tileset.update(makeCamera(20000), 1080);
    expect(tileset.stats.failed).toBe(1);
    expect(requested.filter((u) => u.endsWith('_L0_0.osgb')).length).toBe(1);
    expect(tileset.stats.drawn).toBe(0);
    expect((tileset.rootNode as OsgbTileNode).children[0].children.length).toBe(0);
    expect(error).toHaveBeenCalledTimes(1);
  });
});

describe('resolveOsgbTileUrl – 外部子块 URL 解析', () => {
  const parent = '/data/osgb/sample/Tile_+000_+000/Tile_+000_+000.osgb';
  it('相对父文件目录；databasePath 前缀；反斜杠 / 盘符绝对路径只取文件名', () => {
    expect(resolveOsgbTileUrl('Tile_+000_+000_L0_0.osgb', parent)).toBe('/data/osgb/sample/Tile_+000_+000/Tile_+000_+000_L0_0.osgb');
    expect(resolveOsgbTileUrl('Tile_+000_+000_L0_0.osgb', parent, 'sub/')).toBe('/data/osgb/sample/Tile_+000_+000/sub/Tile_+000_+000_L0_0.osgb');
    expect(resolveOsgbTileUrl('Tile_+000_+000_L0_0.osgb', parent, 'sub')).toBe('/data/osgb/sample/Tile_+000_+000/sub/Tile_+000_+000_L0_0.osgb');
    expect(resolveOsgbTileUrl('sub\\Tile_+000_+000_L0_0.osgb', parent)).toBe('/data/osgb/sample/Tile_+000_+000/sub/Tile_+000_+000_L0_0.osgb');
    expect(resolveOsgbTileUrl('D:\\data\\Tile_+000_+000_L0_0.osgb', parent)).toBe('/data/osgb/sample/Tile_+000_+000/Tile_+000_+000_L0_0.osgb');
    expect(resolveOsgbTileUrl('https://cdn.example.com/x.osgb', parent)).toBe('https://cdn.example.com/x.osgb');
    expect(() => resolveOsgbTileUrl('   ', parent)).toThrow(OsgbError);
  });
});

// ── 全局 SSE 缩放系数（自动画质第 ① 波第 1 步：SSE 系数通路；设计文档 §3 D4 / §4.4 / §6.4 E5）──
//
// 大白话：OSGB（倾斜摄影数据）也靠「够不够细」的标准决定要不要加载更细的子块。这里有个
// 坑：数据里的「细化范围」要先换算成屏幕误差再和阈值比，而换算公式里也带着同一个阈值
// ——如果图省事把阈值整体乘上系数，换算后的值和阈值同乘、正好抵消，系数改了选层却
// 纹丝不动。所以系数只能乘在最后「比较」的那一下。
//
// 专业版：记基准阈值 S0（maximumSseError）、全局系数 k（sseScale）：
//   像素尺寸模式  ge = 2r·S0 / rangeMin        → sse > S0·k ⇔ px > rangeMin·k（px = 球的屏幕像素尺寸）
//   距离模式      ge = refineMax·2tan·S0 / vh  → sse > S0·k ⇔ d_m < refineMax / k
// 换算（OsgbTileset._shouldRefine）只用 S0；错误写法「连换算一起乘 k」⇔ 仍按 px > rangeMin /
// d_m < refineMax 细分。下面两个机位特意取在两种写法结论相反的区间里，并在测试内独立复算
// 临界值（前提自检）——所以错误写法下本组必红，这就是设计文档要求的「自检」。

/** osg::LOD::RangeMode 的像素尺寸模式（= OSGB_RANGE_MODE.PIXEL_SIZE_ON_SCREEN；本文件顶部未导入该常量，按 OSG 枚举值写）。 */
const RANGE_MODE_PIXEL_SIZE = 1;
/** osg::LOD::RangeMode 的距离模式（= OSGB_RANGE_MODE.DISTANCE_FROM_EYE_POINT）。 */
const RANGE_MODE_DISTANCE = 0;
/** OSG 约定的「无限远」范围上界（与样本写出器同值）。 */
const OSGB_FAR_RANGE = 1e30;
/** 样本 tileset 的 L0 → L1 细化距离（米；createSampleOsgbTileset 的 refineDistanceM 缺省值）。 */
const SAMPLE_REFINE_DISTANCE_M = 3000;

/**
 * 像素尺寸模式的样本：根与两个 L1 沿用 createSampleOsgbTileset，只把 L0 文件换成
 * RangeMode = PIXEL_SIZE_ON_SCREEN、RangeList = [[rangeMinPx, +∞)] × 2 的 PagedLOD
 * （球半径 radiusM、中心 = 城市中心）。L0 自己带一块 2 m 见方的 quad（粗模）。
 */
function makePixelModeFiles(rangeMinPx: number, radiusM: number): Map<string, Uint8Array> {
  const files = makeFiles();
  const centerM = geodeticToEcefMeters(LON, LAT, 0);
  const mesh = withState(
    createGeometryObject(quadMesh(), 'L0px'),
    createStateSet(createMaterial({ diffuse: [0.9, 0.88, 0.84, 1] }), null),
  );
  const l0 = createPagedLOD({
    name: 'L0px',
    center: centerM,
    radius: radiusM,
    ranges: [[rangeMinPx, OSGB_FAR_RANGE], [rangeMinPx, OSGB_FAR_RANGE]],
    fileNames: ['Tile_+000_+000_L1_0.osgb', 'Tile_+000_+000_L1_1.osgb'],
    rangeMode: RANGE_MODE_PIXEL_SIZE,
    children: [createMatrixTransform(enuToEcefMatrix(LON, LAT, 0), [createGeode([mesh], 'L0px')], 'L0px')],
  });
  files.set(`${BASE}Tile_+000_+000/Tile_+000_+000_L0_0.osgb`, writeOsgbObject(l0));
  return files;
}

/** 用给定文件表搭调度器（纹理由调度器加载但加载器返回 null → 材质色）。 */
function makeHarnessWithFiles(files: Map<string, Uint8Array>): Harness {
  const { scene, collection, log } = makeScene();
  const requested: string[] = [];
  const pending = new Map<string, (buffer: ArrayBuffer) => void>();
  const tileset = new OsgbTileset({
    url: BASE + 'Tile_+000_+000/Tile_+000_+000.osgb',
    scene,
    textureLoader: () => null,
    _fetch: (url: string): Promise<ArrayBuffer> => {
      requested.push(url);
      const bytes = files.get(url);
      return bytes ? Promise.resolve(toBuffer(bytes)) : Promise.reject(new Error(`404 ${url}`));
    },
  });
  return { tileset, collection, log, requested, pending };
}

/** 根节点的 L0 子节点（ready + 一次 update + 落地之后才有子块范围）。 */
function l0Of(tileset: OsgbTileset): OsgbTileNode {
  const root = tileset.rootNode as OsgbTileNode;
  const l0 = root.children[0];
  if (!l0) throw new Error('根下应有 L0 子节点');
  return l0;
}

describe('OsgbTileset – 全局 SSE 缩放系数 sseScale（自动画质通路）', () => {
  it('缺省 1；setSseScale：0 / -1 / NaN / ±Infinity → RangeError 且值不变；同值幂等', async () => {
    const h = await makeHarness();
    expect(h.tileset.sseScale).toBe(1);
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => h.tileset.setSseScale(bad), `sseScale=${String(bad)}`).toThrow(RangeError);
      expect(h.tileset.sseScale, `非法值 ${String(bad)} 不得写入`).toBe(1);
    }
    h.tileset.setSseScale(2);
    h.tileset.setSseScale(2); // 幂等：同值再设不变
    expect(h.tileset.sseScale).toBe(2);
    h.tileset.setSseScale(1);
    expect(h.tileset.sseScale).toBe(1);
  });

  it('距离模式：d_m ∈ (refineMax / k, refineMax) → k = 1 细分到 4 个 L1，k = 2 停在 L0', async () => {
    const K = 2;
    const h = await makeHarness();
    const camera = makeCamera(2000);

    // 根文件恒细分（范围上界 1e30 = 无限远）；先让 L0 落地，才有它的子块范围
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(1);
    await settle();
    const l0 = l0Of(h.tileset);
    expect(l0.rangeMode).toBe(RANGE_MODE_DISTANCE);
    expect(l0.children.length).toBe(4);
    expect(l0.refineMin).toBe(0);
    expect(l0.refineMax).toBe(SAMPLE_REFINE_DISTANCE_M);

    // 前提自检（独立复算）：相机到 L0 球心的距离 ≈ 1998 m
    //   k = 1：1998 < 3000 → 细分；k = 2：阈值 3000 / 2 = 1500，1998 > 1500 → 不细分
    //   错误写法（连换算一起乘 k）等价于仍按 d_m < 3000 细分 → k = 2 时也会选中 4 块 → 必红
    const distanceM = Cartesian3.distance(camera.position, l0.sphere.center) * TILESET_EARTH_SCALE;
    expect(distanceM).toBeGreaterThan(l0.refineMax / K * 1.25);
    expect(distanceM).toBeLessThan(l0.refineMax * 0.75);

    h.tileset.setSseScale(1);
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(4);

    h.tileset.setSseScale(K);
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(1);

    h.tileset.setSseScale(1);
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(4);
  });

  it('像素尺寸模式：px ∈ (rangeMin, k·rangeMin) → k = 1 细分到 2 个 L1，k = 2 停在 L0', async () => {
    const K = 2;
    const RANGE_MIN_PX = 320;
    const RADIUS_M = 500;
    const h = makeHarnessWithFiles(makePixelModeFiles(RANGE_MIN_PX, RADIUS_M));
    await h.tileset.ready();
    const camera = makeCamera(2000);

    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(1);
    await settle();
    const l0 = l0Of(h.tileset);
    expect(l0.rangeMode).toBe(RANGE_MODE_PIXEL_SIZE);
    expect(l0.refineMin).toBe(RANGE_MIN_PX);
    expect(l0.children.length).toBe(2);
    // L0 自己的 PagedLOD 球：半径 500 m（中心 = 城市中心，矩阵为单位阵）
    expect(l0.sphere.radius * TILESET_EARTH_SCALE).toBeCloseTo(RADIUS_M, 6);

    // 前提自检（独立复算）：球的屏幕像素尺寸 px = 2r·vh / (d·2tan(fovy/2)) ≈ 468
    //   k = 1：468 > 320 → 细分；k = 2：阈值 320 × 2 = 640，468 < 640 → 不细分
    //   错误写法（连换算一起乘 k）等价于仍按 px > 320 细分 → k = 2 时也会选中 2 块 → 必红
    const distance = Math.max(Cartesian3.distance(camera.position, l0.sphere.center), 1e-9);
    const pixelSize = 2 * l0.sphere.radius * (1080 / (distance * 2 * Math.tan(camera.frustum.fovy / 2)));
    expect(pixelSize).toBeGreaterThan(RANGE_MIN_PX * 1.2);
    expect(pixelSize).toBeLessThan(RANGE_MIN_PX * K * 0.8);

    h.tileset.setSseScale(1);
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(2);

    h.tileset.setSseScale(K);
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(1);

    h.tileset.setSseScale(1);
    h.tileset.update(camera, 1080);
    expect(h.tileset.stats.selected).toBe(2);
  });
});
