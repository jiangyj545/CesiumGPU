/**
 * ForestAtlas - 替身图集（Impostor Atlas）的 WebGPU 烘焙器（多变体：每个树变体一层）。
 *
 * 大白话：把每个 3D 树变体从上半球 144 个方向（12×12 格）各拍一张正交照片，三张「大相册」分别记
 * 颜色 + 环境光遮蔽、法线、沿视线的深度 + 覆盖率；先烘到 2× 超采样的 base level（每格 256²，
 * 整张 3072²），再逐级 2×2 平均出 5 级更小的 mip（128 / 64 / 32 / 16 / 8）——远处的树采样
 * 小图既省带宽又抗锯齿。第 2 轮起 3 个变体（阔叶 / 高窄阔叶 / 云杉）各占一层，
 * 三张图集都是 `texture_2d_array`；深度 + 覆盖率图改用两通道 `rg16float`（比 rgba16float 省一半）。
 *
 * 专业版：
 * - 帧 `(i, j)` 的观察方向 `f = hemi_oct_decode((i, j) / (grid − 1))`（上半球八面体映射：
 *   方块四边 = 地平线、中心 = 正上方），画幅 `[−frameHalf, +frameHalf]²` 以 `tree.center` 为心；
 * - 每层一次 `drawIndexed(索引数, 144)`：该变体的树网格实例化 144 份，顶点着色器把植物空间点
 *   投到对应 tile（视口不切，靠 NDC 偏移）；深度附件 `depth32float` + `less` 让最近的面胜出，不剔除背面；
 * - 三张图集（全部**预乘覆盖率**，空纹素清 0，所以所有 mip 都能用同一个 2×2 盒式平均生成）：
 *   · `albedoAO` rgba8unorm：rgb = 线性反照率 × 覆盖率，a = ao × 覆盖率；
 *   · `normal`   rgba8unorm：rg = (oct_encode(n)·0.5 + 0.5) × 覆盖率；
 *   · `depthCov` rg16float：r = (d·0.5 + 0.5) × 覆盖率，g = 覆盖率；
 * - 纹理 **v 轴朝帧向上**（见 `ForestBakeShader` 文件头）：运行时按
 *   `atlasUv = (cell + s) / grid`、`s.y = dot(q, u) / frameHalf + 0.5` 采样；
 * - mip：每层每级一个 render pass（附件 = 三张图该层该级的 2D 视图），全屏三角形对上一级做 2×2
 *   盒式平均（`textureLoad` 4 次）；全部编码进同一个 `device.createCommandEncoder()` 后一次提交；
 * - 显存：`atlas.gpuBytes` 给出三张纹理含 mip 链的字节数（res=128、2× 超采样、3 层 ≈ 453 MB）；
 *   `destroy()` 释放。页面可在多次 `ForestScene` 重建之间复用同一份图集。
 *
 * TargetFormatAware 协议豁免：烘焙与 mip 管线的渲染目标是**自持离屏目标**——本类自建的离屏图集纹理
 * （格式固定 `ATLAS_FORMATS`：rgba8unorm / rgba8unorm / rg16float，非 Scene 下发的场景 RT，也永不呈现到
 * swapchain；管线只画进这几张自持纹理的视图）——管线格式与场景 targetFormat 无关，不接 `setTargetFormat`
 * 是正确行为（OceanCaustics / ProceduralBaker 同款豁免；对应 tests/effect/targetFormatProtocol.spec.ts 的
 * SELF_OWNED_TARGET_EXEMPT）。
 */

import { TREE_VERTEX_BYTES, type TreeMesh } from './ProceduralTree';
import { FOREST_MAX_VARIANTS } from '../shaders/ForestMarchShader';
import { FOREST_BAKE_UNIFORM_BYTES, FOREST_BAKE_WGSL, FOREST_MIP_WGSL } from '../shaders/ForestBakeShader';

/** 每边帧数（12×12 = 144 个上半球方向）。 */
export const FOREST_ATLAS_GRID = 12;
/** 名义每帧分辨率（mip 1 级）；base level = res × supersample。 */
export const FOREST_ATLAS_RES = 128;
/** 超采样倍数（2 → base level 每帧 256²，2×2 盒式降采样后得到名义分辨率）。 */
export const FOREST_ATLAS_SUPERSAMPLE = 2;
/** mip 级数（256 → 128 → 64 → 32 → 16 → 8）。 */
export const FOREST_ATLAS_LEVELS = 6;
/** 最粗 mip 级每帧纹素数（levels 缺省按它反推：baseRes 逐级减半直到 8）。 */
const FINEST_PER_FRAME = 8;
/** 层数上限（= 运行时 uniform 的变体数组长度）。 */
export const FOREST_MAX_LAYERS = FOREST_MAX_VARIANTS;
/** 三张图集的格式：颜色 + AO、法线、深度 + 覆盖率（后者的分量数必须与着色器输出一致）。 */
const ATLAS_FORMATS: readonly GPUTextureFormat[] = ['rgba8unorm', 'rgba8unorm', 'rg16float'];
/** 每纹素字节数（与 `ATLAS_FORMATS` 同序）。 */
const ATLAS_BYTES_PER_TEXEL: readonly number[] = [4, 4, 4];

/** 烘焙选项（全部可选，缺省即生产配置）。 */
export interface ForestAtlasOptions {
  /** 每边帧数（整数 ≥ 2，缺省 12）。 */
  grid?: number;
  /** 名义每帧分辨率（整数 ≥ 8，缺省 128）。 */
  res?: number;
  /** 超采样倍数（整数 ≥ 1，缺省 2）。 */
  supersample?: number;
  /** mip 级数（整数 ∈ [1, log2(baseRes)+1]，缺省 6）。 */
  levels?: number;
}

/** 烘焙产物：三张图集纹理（层数 = 变体数）+ 采样器 + 元数据。 */
export interface ForestAtlas {
  /** 每边帧数（12）。 */
  readonly grid: number;
  /** 名义每帧分辨率（128）。 */
  readonly res: number;
  /** base level（mip 0）每帧纹素数（256 = res × supersample）。 */
  readonly baseRes: number;
  /** mip 级数（6）。 */
  readonly levels: number;
  /** 层数（= 变体数；层号 = 实例记录里的 variant）。 */
  readonly layers: number;
  /** 整张图集边长（纹素）= grid × baseRes。 */
  readonly size: number;
  /** 颜色 + AO 图集（rgb = 反照率·cov，a = ao·cov）。 */
  readonly albedoAO: GPUTexture;
  /** 法线图集（rg = oct·cov）。 */
  readonly normal: GPUTexture;
  /** 深度 + 覆盖率图集（r = 高度·cov，g = cov）。 */
  readonly depthCov: GPUTexture;
  /** 三张纹理的全层全 mip 视图（`2d-array`，运行时绑定）。 */
  readonly albedoAOView: GPUTextureView;
  readonly normalView: GPUTextureView;
  readonly depthCovView: GPUTextureView;
  /** 采样器：线性过滤 + clamp-to-edge（帧内半纹素内缩由着色器做）。 */
  readonly sampler: GPUSampler;
  /** 三张纹理含 mip 链、全部层的字节数（显存报告）。 */
  readonly gpuBytes: number;
  /** 释放三张图集纹理（幂等；采样器无需销毁）。 */
  destroy(): void;
}

/** 回读选项：`layer` = 变体层，`level` = mip 级。 */
export interface ForestAtlasReadOptions {
  layer?: number;
  level?: number;
}

function isPow2(n: number): boolean {
  return n >= 1 && (n & (n - 1)) === 0;
}

/** mip 链面积系数：Σ 4^-k（k = 0..levels−1）；6 级 ≈ 1.3330。 */
function mipFactor(levels: number): number {
  let sum = 0;
  for (let k = 0; k < levels; k++) sum += 4 ** -k;
  return sum;
}

/** 三张图集纹理（全部层 + mip 链）的字节数——显存报告用。 */
export function atlasGpuBytes(size: number, levels: number, layers: number): number {
  const perTexel = ATLAS_BYTES_PER_TEXEL.reduce((s, b) => s + b, 0);
  return Math.round(perTexel * size * size * mipFactor(levels) * layers);
}

/** 校验并补全烘焙选项（先校验后动手：任何一项非法都在创建 GPU 资源之前抛错）。 */
function resolveOptions(options: ForestAtlasOptions | undefined): { grid: number; res: number; supersample: number; levels: number } {
  const grid = options?.grid ?? FOREST_ATLAS_GRID;
  if (!Number.isInteger(grid) || grid < 2) {
    throw new RangeError(`bakeForestAtlas: grid 须为 ≥ 2 的整数，收到 ${grid}`);
  }
  const res = options?.res ?? FOREST_ATLAS_RES;
  if (!Number.isInteger(res) || res < FINEST_PER_FRAME) {
    throw new RangeError(`bakeForestAtlas: res 须为 ≥ ${FINEST_PER_FRAME} 的整数，收到 ${res}`);
  }
  const supersample = options?.supersample ?? FOREST_ATLAS_SUPERSAMPLE;
  if (!Number.isInteger(supersample) || supersample < 1) {
    throw new RangeError(`bakeForestAtlas: supersample 须为 ≥ 1 的整数，收到 ${supersample}`);
  }
  // base level 每帧纹素数必须是 2 的幂：逐级 2×2 降采样到最粗 8 纹素都不跨帧
  if (!isPow2(res * supersample)) {
    throw new RangeError(`bakeForestAtlas: res × supersample 须为 2 的幂，收到 ${res * supersample}`);
  }
  const levels = options?.levels ?? Math.log2(res * supersample) - Math.log2(FINEST_PER_FRAME) + 1;
  if (!Number.isInteger(levels) || levels < 1 || levels > Math.log2(res * supersample) + 1) {
    throw new RangeError(`bakeForestAtlas: levels 须为 [1, ${Math.log2(res * supersample) + 1}] 内的整数，收到 ${levels}`);
  }
  return { grid, res, supersample, levels };
}

function validateTree(tree: TreeMesh, index: number): void {
  if (!tree || !tree.vertices || !tree.indices) throw new TypeError(`bakeForestAtlas: trees[${index}] 缺少树网格`);
  if (tree.vertices.byteLength % TREE_VERTEX_BYTES !== 0 || tree.indices.length === 0 || tree.indices.length % 3 !== 0) {
    throw new RangeError(`bakeForestAtlas: trees[${index}] 顶点须按 40 B 交错、索引数须为 3 的正倍数`);
  }
  if (!(tree.frameHalf > 0) || !(tree.radius > 0) || ![...tree.center, tree.frameHalf, tree.radius].every(Number.isFinite)) {
    throw new RangeError(`bakeForestAtlas: trees[${index}] 的 center / radius / frameHalf 须为有限正数`);
  }
}

/** 某层某 mip 级的 2D 单层视图（附件 / mip 源都用它，纹素坐标落在被限定的那一层那一级）。 */
function layerView(tex: GPUTexture, layer: number, level: number, label: string): GPUTextureView {
  return tex.createView({ label, dimension: '2d', baseArrayLayer: layer, baseMipLevel: level, mipLevelCount: 1 });
}

const layerAttachment = (tex: GPUTexture, layer: number, level: number): GPURenderPassColorAttachment => ({
  view: layerView(tex, layer, level, `${tex.label}.layer${layer}.mip${level}`),
  clearValue: { r: 0, g: 0, b: 0, a: 0 },
  loadOp: 'clear',
  storeOp: 'store',
});

/**
 * 烘焙替身图集（同步：编码 + 一次 `queue.submit`；着色器编译 / GPU 执行异步完成，之后的采样
 * 命令按提交顺序排在后面）。`trees[v]` 烘进第 v 层（v = 实例记录里的 variant 位）；
 * 树是 CPU 网格，可随用随丢；返回的图集由调用方 `destroy()`。
 *
 * @throws RangeError 选项非法 / 变体数超限 / 图集边长超过 `maxTextureDimension2D`；TypeError 树网格非法
 */
export function bakeForestAtlas(device: GPUDevice, trees: readonly TreeMesh[], options?: ForestAtlasOptions): ForestAtlas {
  const { grid, res, supersample, levels } = resolveOptions(options);
  if (!Array.isArray(trees) || trees.length === 0) {
    throw new TypeError('bakeForestAtlas: trees 须为非空数组（每个树变体一层）');
  }
  if (trees.length > FOREST_MAX_LAYERS) {
    throw new RangeError(`bakeForestAtlas: 变体数 ${trees.length} 超过上限 ${FOREST_MAX_LAYERS}`);
  }
  trees.forEach(validateTree);
  const layers = trees.length;
  const baseRes = res * supersample;
  const size = grid * baseRes;
  if (size > device.limits.maxTextureDimension2D) {
    throw new RangeError(`bakeForestAtlas: 图集边长 ${size} 超过设备上限 ${device.limits.maxTextureDimension2D}`);
  }
  const textureUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  const makeAtlas = (index: number, label: string, extraUsage: GPUFlagsConstant = 0): GPUTexture =>
    device.createTexture({
      label,
      size: [size, size, layers],
      format: ATLAS_FORMATS[index],
      mipLevelCount: levels,
      usage: textureUsage | extraUsage,
    });
  // albedoAO 带 COPY_SRC：页面「显示图集」要回读（readForestAtlasAlbedo）
  const albedoAO = makeAtlas(0, 'ForestAtlas.albedoAO', GPUTextureUsage.COPY_SRC);
  const normal = makeAtlas(1, 'ForestAtlas.normal');
  const depthCov = makeAtlas(2, 'ForestAtlas.depthCov');
  try {
    bakeInto(device, trees, [albedoAO, normal, depthCov], grid, size, levels);
  } catch (err) {
    albedoAO.destroy();
    normal.destroy();
    depthCov.destroy();
    throw err;
  }
  let destroyed = false;
  return {
    grid,
    res,
    baseRes,
    levels,
    layers,
    size,
    albedoAO,
    normal,
    depthCov,
    albedoAOView: albedoAO.createView({ label: 'ForestAtlas.albedoAO.view' }),
    normalView: normal.createView({ label: 'ForestAtlas.normal.view' }),
    depthCovView: depthCov.createView({ label: 'ForestAtlas.depthCov.view' }),
    sampler: device.createSampler({
      label: 'ForestAtlas.sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    }),
    gpuBytes: atlasGpuBytes(size, levels, layers),
    destroy(): void {
      if (destroyed) return;
      destroyed = true;
      albedoAO.destroy();
      normal.destroy();
      depthCov.destroy();
    },
  };
}

/**
 * 把每个变体的树网格烘进三张图集对应层的 base level，再逐层逐级生成 mip（全部进同一个 encoder，
 * 一次提交）。临时资源（树顶点 / 索引 / uniform / 深度附件）提交后立即 `destroy()`——WebGPU 会等
 * GPU 用完再回收；烘焙深度附件各层共用（每次 draw 都清屏）。
 */
function bakeInto(
  device: GPUDevice,
  trees: readonly TreeMesh[],
  atlases: readonly GPUTexture[],
  grid: number,
  size: number,
  levels: number,
): void {
  const layers = trees.length;
  const bakeDepth = device.createTexture({
    label: 'ForestAtlas.bakeDepth',
    size: [size, size],
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const bakeModule = device.createShaderModule({ label: 'ForestAtlas.bakeModule', code: FOREST_BAKE_WGSL });
  const mipModule = device.createShaderModule({ label: 'ForestAtlas.mipModule', code: FOREST_MIP_WGSL });
  const bakeBGL = device.createBindGroupLayout({
    label: 'ForestAtlas.bakeBGL',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
  });
  const bakePipeline = device.createRenderPipeline({
    label: 'ForestAtlas.bakePipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bakeBGL] }),
    vertex: {
      module: bakeModule,
      entryPoint: 'vs_bake',
      buffers: [{
        // pos3 + normal3 + color3 + ao1（40 B）
        arrayStride: TREE_VERTEX_BYTES,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x3' },
          { shaderLocation: 3, offset: 36, format: 'float32' },
        ],
      }],
    },
    fragment: {
      module: bakeModule,
      entryPoint: 'fs_bake',
      targets: ATLAS_FORMATS.map((format): GPUColorTargetState => ({ format })),
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const mipBGL = device.createBindGroupLayout({
    label: 'ForestAtlas.mipBGL',
    entries: ATLAS_FORMATS.map((_format, binding): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.FRAGMENT,
      texture: { sampleType: 'float' },
    })),
  });
  const mipPipeline = device.createRenderPipeline({
    label: 'ForestAtlas.mipPipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [mipBGL] }),
    vertex: { module: mipModule, entryPoint: 'vs_mip' },
    fragment: {
      module: mipModule,
      entryPoint: 'fs_mip',
      targets: ATLAS_FORMATS.map((format): GPUColorTargetState => ({ format })),
    },
    primitive: { topology: 'triangle-list' },
  });

  const encoder = device.createCommandEncoder({ label: 'ForestAtlas.bake' });
  const depthView = bakeDepth.createView({ label: 'ForestAtlas.bakeDepth.view' });
  const temps: GPUBuffer[] = [];
  // ── base level：每层（变体）一次 144 视角实例化 draw ──
  for (let v = 0; v < layers; v++) {
    const tree = trees[v];
    const vertexBuffer = device.createBuffer({
      label: `ForestAtlas.treeVertices${v}`, size: tree.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(vertexBuffer, 0, tree.vertices);
    const indexBuffer = device.createBuffer({
      label: `ForestAtlas.treeIndices${v}`, size: tree.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(indexBuffer, 0, tree.indices);
    // BakeU：params = (grid, frameHalf, radius, 0)，center = (x, y, z, 0)
    const uniformData = new Float32Array(FOREST_BAKE_UNIFORM_BYTES / 4);
    uniformData[0] = grid;
    uniformData[1] = tree.frameHalf;
    uniformData[2] = tree.radius;
    uniformData[4] = tree.center[0];
    uniformData[5] = tree.center[1];
    uniformData[6] = tree.center[2];
    const uniformBuffer = device.createBuffer({
      label: `ForestAtlas.bakeUniforms${v}`, size: FOREST_BAKE_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(uniformBuffer, 0, uniformData);
    temps.push(vertexBuffer, indexBuffer, uniformBuffer);
    const bakePass = encoder.beginRenderPass({
      label: `ForestAtlas.bakePass${v}`,
      colorAttachments: atlases.map((tex) => layerAttachment(tex, v, 0)),
      depthStencilAttachment: { view: depthView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    bakePass.setPipeline(bakePipeline);
    bakePass.setBindGroup(0, device.createBindGroup({
      label: `ForestAtlas.bakeBindGroup${v}`, layout: bakeBGL, entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
    }));
    bakePass.setVertexBuffer(0, vertexBuffer);
    bakePass.setIndexBuffer(indexBuffer, 'uint32');
    bakePass.drawIndexed(tree.indices.length, grid * grid, 0, 0, 0);
    bakePass.end();
  }
  // ── mip 1..levels−1：每层每级一个 render pass，对上一级做 2×2 盒式平均 ──
  for (let v = 0; v < layers; v++) {
    for (let level = 1; level < levels; level++) {
      const mipPass = encoder.beginRenderPass({
        label: `ForestAtlas.mipPass${v}.${level}`,
        colorAttachments: atlases.map((tex) => layerAttachment(tex, v, level)),
      });
      mipPass.setPipeline(mipPipeline);
      mipPass.setBindGroup(0, device.createBindGroup({
        label: `ForestAtlas.mipBindGroup${v}.${level}`,
        layout: mipBGL,
        entries: atlases.map((tex, binding) => ({
          binding,
          resource: layerView(tex, v, level - 1, `${tex.label}.layer${v}.mip${level - 1}.src`),
        })),
      }));
      mipPass.draw(3);
      mipPass.end();
    }
  }
  device.queue.submit([encoder.finish()]);
  for (const b of temps) b.destroy();
  bakeDepth.destroy();
}

/**
 * 回读 `albedoAO` 图集某层某级的 RGBA8（供页面「显示图集」检查烘焙质量）。缺省 layer 0、level 1
 * （名义分辨率 128/帧，整张 1536²）；level 0 是 2× 超采样 base level（3072²，37 MB，较慢）。
 * 返回的行已去掉 256 B 对齐填充；图集 v 轴朝帧向上——逐帧竖直翻转后才是正立的树。
 */
export async function readForestAtlasAlbedo(
  device: GPUDevice,
  atlas: ForestAtlas,
  options?: ForestAtlasReadOptions,
): Promise<{ width: number; height: number; layer: number; level: number; rgba: Uint8Array<ArrayBuffer> }> {
  const layer = options?.layer ?? 0;
  const level = options?.level ?? 1;
  if (!Number.isInteger(layer) || layer < 0 || layer >= atlas.layers) {
    throw new RangeError(`readForestAtlasAlbedo: layer 须为 [0, ${atlas.layers - 1}] 内的整数，收到 ${layer}`);
  }
  if (!Number.isInteger(level) || level < 0 || level >= atlas.levels) {
    throw new RangeError(`readForestAtlasAlbedo: level 须为 [0, ${atlas.levels - 1}] 内的整数，收到 ${level}`);
  }
  const width = (atlas.grid * atlas.baseRes) / 2 ** level;
  const rowBytes = width * 4;
  const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const buffer = device.createBuffer({
    label: 'ForestAtlas.readback',
    size: bytesPerRow * width,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder({ label: 'ForestAtlas.readback' });
  encoder.copyTextureToBuffer(
    { texture: atlas.albedoAO, mipLevel: level, origin: { x: 0, y: 0, z: layer } },
    { buffer, bytesPerRow, rowsPerImage: width },
    [width, width, 1],
  );
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buffer.getMappedRange());
  const out = new Uint8Array(rowBytes * width);
  if (bytesPerRow === rowBytes) {
    out.set(src);
  } else {
    for (let y = 0; y < width; y++) out.set(src.subarray(y * bytesPerRow, y * bytesPerRow + rowBytes), y * rowBytes);
  }
  buffer.unmap();
  buffer.destroy();
  return { width, height: width, layer, level, rgba: out };
}
