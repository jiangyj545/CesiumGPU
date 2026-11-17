import { beforeAll, describe, expect, it } from 'vitest';
import { UNDERWATER_FOG_SHADER } from '../../src/shaders/UnderwaterFogShader';
import { UnderwaterFog } from '../../src/effect/UnderwaterFog';
import type { Context } from '../../src/renderer/Context';

/**
 * UnderwaterFog 参数 UBO 布局（Saltline 双叶 HG 扩容 64→80 B）验证（无 GPU
 * adapter，全 mock device；记录型 harness 复刻 oceanTropicalLook.spec 风格）：
 *   1. 总字节数 = 80 B（5 x vec4）：createBuffer / writeBuffer / minBindingSize
 *      三处一致（旧 64 B 布局既有 16 float 偏移不变，新字段尾部追加）
 */
const HG_G1 = 0.85;
const HG_G2 = 0.25;

/** GPUShaderStage / GPUBufferUsage 常量（mock 环境值，beforeAll 注入）。 */
const STAGE_VERTEX = 1;
const STAGE_FRAGMENT = 2;
const USAGE_UNIFORM = 64;
const USAGE_COPY_DST = 8;

interface BglEntry {
  binding: number;
  visibility?: number;
  texture?: { sampleType?: string };
  buffer?: { type?: string; minBindingSize?: number };
  sampler?: { type?: string };
}

/** 记录型 mock harness：createBuffer / BGL / writeBuffer 快照捕获。 */
function makeHarness() {
  const buffers: { label: string; size: number }[] = [];
  const uboWrites: { label: string; f32: Float32Array }[] = [];
  const layouts: { label: string; entries: BglEntry[] }[] = [];

  const device = {
    createBuffer: ( d: { label: string; size: number } ) => {
      buffers.push( { label: d.label, size: d.size } );
      return { label: d.label, size: d.size, destroy() {} };
    },
    createTexture: ( d: { label: string } ) => ( {
      label: d.label,
      createView: () => ( { label: `${ d.label }.View` } ),
      destroy() {},
    } ),
    createSampler: () => ( {} ),
    createShaderModule: ( code: string, label?: string ) => ( { label, codeChars: code.length } ),
    createBindGroupLayout: ( d: { label: string; entries: BglEntry[] } ) => {
      const layout = { label: d.label, entries: d.entries };
      layouts.push( layout );
      return layout;
    },
    createPipelineLayout: ( d: { bindGroupLayouts: unknown[] } ) => ( { bindGroupLayouts: d.bindGroupLayouts } ),
    createRenderPipeline: ( d: { label: string } ) => ( { label: d.label } ),
    createBindGroup: () => ( {} ),
  };

  const ctx = {
    initialized: true,
    device,
    preferredFormat: 'bgra8unorm',
    drawingBufferWidth: 800,
    drawingBufferHeight: 600,
    // _prepare 走 this._context.createShaderModule（ctx 层，非 device 层——
    // UnderwaterFog.ts:251），与 oceanShoreFoam/oceanSkyReflection 的 ctx 同款
    createShaderModule: ( code: string, label?: string ) => ( { label, codeChars: code.length } ),
    writeBuffer: (
      buffer: { label: string }, _offset: number,
      data: ArrayBufferView | ArrayBuffer,
    ) => {
      const buf = data instanceof ArrayBuffer ? data : ( data.buffer as ArrayBuffer );
      const off = data instanceof ArrayBuffer ? 0 : data.byteOffset;
      const len = data.byteLength;
      uboWrites.push( { label: buffer.label, f32: new Float32Array( buf.slice( 0 ), off, len / 4 ) } );
    },
  } as unknown as Context;

  return { ctx, buffers, uboWrites, layouts };
}

function makeUw( ctx: Context ): UnderwaterFog {
  const uw = new UnderwaterFog( ctx );
  uw.setUnderwater( true );
  return uw;
}

const renderPass = {
  setPipeline() {}, setBindGroup() {}, draw() {}, end() {},
};
const encoder = {
  beginRenderPass: () => renderPass,
} as unknown as GPUCommandEncoder;

function paramsWriteAt( h: ReturnType<typeof makeHarness> ): Float32Array {
  const writes = h.uboWrites.filter( ( w ) => w.label === 'UnderwaterFog.ParamsUBO' );
  expect( writes.length ).toBeGreaterThanOrEqual( 1 );
  return writes[ writes.length - 1 ].f32;
}

function paramsBgl( h: ReturnType<typeof makeHarness> ): BglEntry {
  const bgl = h.layouts.find( ( l ) => l.label === 'UnderwaterFog.BGL' )!;
  return bgl.entries.find( ( e ) => e.binding === 1 )!;
}

describe( 'UnderwaterFog 参数 UBO 布局（双叶 HG 扩容 64→80 B）', () => {
  beforeAll( () => {
    const g = globalThis as unknown as Record<string, unknown>;
    g.GPUBufferUsage ??= {
      MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32,
      UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
    };
    g.GPUTextureUsage ??= {
      COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16,
    };
    g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  } );

  it( '总字节数三处一致 = 80 B（createBuffer / writeBuffer / minBindingSize）', () => {
    const h = makeHarness();
    makeUw( h.ctx ).execute( encoder, {} as GPUTextureView, 0 );

    const ubo = h.buffers.find( ( b ) => b.label === 'UnderwaterFog.ParamsUBO' )!;
    expect( ubo.size ).toBe( 80 );

    const p = paramsWriteAt( h );
    expect( p.length ).toBe( 20 ); // 80 B / 4 = 20 f32（含尾部 pad）

    expect( paramsBgl( h ).buffer!.minBindingSize ).toBe( 80 );
  } );

  it( '新字段偏移：p[16]@64B=g1=0.85、p[17]@68B=g2=0.25、p[18]@72B=预留 0', () => {
    const h = makeHarness();
    makeUw( h.ctx ).execute( encoder, {} as GPUTextureView, 0 );

    const p = paramsWriteAt( h );
    expect( p[16] ).toBeCloseTo( HG_G1, 6 ); // hgLobes.x：前向强瓣
    expect( p[17] ).toBeCloseTo( HG_G2, 6 ); // hgLobes.y：宽瓣
    expect( p[18] ).toBe( 0 );               // 预留
  } );

  it( 'pad 字节存在且为零：p[19]@76B=0（既有 16 字段偏移零回归）', () => {
    const h = makeHarness();
    makeUw( h.ctx ).execute( encoder, {} as GPUTextureView, 0 );

    const p = paramsWriteAt( h );
    // 旧布局段（p[0..15]）零回归锚点：time/intensity/density/hasScenePos/sunShaft
    expect( p[0] ).toBe( 0 );  // time：首帧 _timeAccum=0
    expect( p[3] ).toBe( 0 );  // hasScenePos：未注入 getter
    expect( p[15] ).toBe( 0 ); // sunShaftIntensity 默认 0（零回归短路）
    // 尾部 pad float（76..79 B）保持零
    expect( p[19] ).toBe( 0 );
  } );

  it( 'shader 源串：hgLobes 字段 + 双叶混合式 + fn hg 钉串', () => {
    expect( UNDERWATER_FOG_SHADER ).toContain( 'hgLobes' );
    expect( UNDERWATER_FOG_SHADER ).toContain( 'uw.hgLobes.x' );
    expect( UNDERWATER_FOG_SHADER ).toContain( 'uw.hgLobes.y' );
    expect( UNDERWATER_FOG_SHADER ).toContain( 'fn hg(mu: f32, g: f32)' );
    expect( UNDERWATER_FOG_SHADER ).toContain(
      'min((hg(ct, uw.hgLobes.x) * 0.55 + hg(ct, uw.hgLobes.y) * 0.45) * 1.53, 1.5)',
    );
  } );
} );
