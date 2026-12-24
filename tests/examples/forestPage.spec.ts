// 143 页（百万棵森林 · 替身图集步进）静态守卫：页面存在、已登记、驱动接口齐全，且默认机位 / 株数 /
// 烘焙约定与模块接口自洽。纯 CPU（只读文件 + 跑纯函数布点），不碰 GPU。
import { describe, expect, it } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）：
// node:fs / node:path / __dirname 由 vitest 的 node 环境在运行时提供，这里只放过类型解析。
import { readFileSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';
import {
  buildForestInstances,
  mergeForestData,
  readForestRecord,
  FOREST_RECORD_BYTES,
} from '../../src/effect/ForestInstances';
import {
  FOREST_ATLAS_GRID,
  FOREST_ATLAS_LEVELS,
  FOREST_ATLAS_RES,
  FOREST_ATLAS_SUPERSAMPLE,
} from '../../src/effect/ForestAtlas';
import {
  FOREST_AER_CAM_H0_M,
  FOREST_AER_CAM_H1_M,
  FOREST_AER_GAIN,
  FOREST_CROWN_LAT,
  FOREST_CROWN_LAT_LOW,
  FOREST_FAR_DIM,
  FOREST_FAR_W0_M,
  FOREST_FAR_W1_M,
  FOREST_FLOOR_EXPOSURE,
  FOREST_FLOOR_FAR,
  FOREST_FLOOR_FAR_MIX,
  FOREST_FLOOR_GRASS,
  FOREST_FLOOR_GRAZE_ANISO0,
  FOREST_FLOOR_GRAZE_ANISO1,
  FOREST_FLOOR_K_FAR,
  FOREST_FLOOR_K_FAR_PLANE,
  FOREST_FLOOR_K_GRASS,
  FOREST_FLOOR_K_NEAR,
  FOREST_FLOOR_LITTER,
  FOREST_FLOOR_LUM_REF_LINEAR,
  FOREST_FLOOR_MOSS,
  FOREST_FLOOR_PATH,
  FOREST_FLOOR_REACH0_M,
  FOREST_FLOOR_REACH1_M,
  FOREST_FLOOR_SOIL,
  FOREST_FOG_START_M,
  FOREST_GROUND_FINE_NEAR_M,
  FOREST_INSTANCE_BYTES,
  FOREST_LEAF_NEAR_BACK,
  FOREST_LEAF_NEAR_LIFT,
  FOREST_MARCH_WGSL,
  FOREST_MASK_STRENGTH,
  FOREST_MAX_CLEARINGS,
  FOREST_MAX_VARIANTS,
  FOREST_NEAR_MESH_BAND_M,
  FOREST_NEAR_MESH_M,
  FOREST_RIM_OCC,
  FOREST_RING_COV_MIN,
  FOREST_RING_DESAT,
  FOREST_RING_FOG,
  FOREST_RING_GAIN,
  FOREST_RING_GAIN_LOW,
  FOREST_SHADOW_FADE_END_M,
  FOREST_SHADOW_FADE_M,
  FOREST_SLOPE_GAIN,
  FOREST_SLOPE_GAIN_FAR,
  FOREST_SLOPE_GAIN_LOW,
  FOREST_SLOPE_MAX,
  FOREST_SLOPE_MAX_FAR,
  FOREST_SLOPE_MAX_LOW,
  FOREST_SLOPE_MIN,
  FOREST_SLOPE_MIN_FAR,
  FOREST_SLOPE_MIN_LOW,
  FOREST_UNIFORM_BYTES,
  FOREST_UNIFORM_OFFSETS,
} from '../../src/shaders/ForestMarchShader';
import { FOREST_BAKE_UNIFORM_BYTES } from '../../src/shaders/ForestBakeShader';
import { TREE_BARK_COLOR, TREE_VARIANT_COUNT } from '../../src/effect/ProceduralTree';
import { FOREST_NEAR_CAPACITY, FOREST_NEAR_MAX_SCALE, FOREST_SCALE_LIMIT, FOREST_SCALE_MAX, FOREST_SCALE_MIN } from '../../src/effect/ForestInstances';

declare const __dirname: string;

/** `TREE_BARK_COLOR` 写成 WGSL `vec3<f32>(…)` 字面量（着色器模块不许 import 内部模块，只能硬编码同值）。 */
const barkVec = `(${TREE_BARK_COLOR.map((v) => String(v)).join(', ')})`;

/**
 * 本文件守几件「画面看着没事、坏了却没人报错」的事：
 *  1. 目录登记：config.js 是普通脚本（不在 tsc 里），文件名写错 / 登错分类，门户里点不开；
 *  2. 驱动接口：`?view=` 与 `window.__forest`（total / farTotal / atlasDataURL / setView / hide / stats）+
 *     `window.__forestReady` + TAA 打开是验收脚本的入口，重构时漏掉或改名，人眼看页面发现不了；
 *  3. 默认运行规格：默认 120 万株（下拉含 10 万 / 50 万 / 120 万 / 200 万）+ 两圈远景 LOD 环、走
 *     `scene.setVegetation` 插槽（引擎已把 pass 插在 Background 之后）、地形关光照；
 *  4. 跨模块契约：记录 20 B、图集 12×12 帧 / 128 名义 / 2× 超采样 / 6 级 / 层数 = 变体数、uniform 与 WGSL
 *     （752 B：13 个标量 vec4 + 6 个 array<vec4, 4> + 第 5 轮追加的 mat4x4 与 vec4 + 第 6 轮追加的 groundParams 与
 *     clearings[4]）对得上——这些数字一旦单边改动，烘焙 / 步进 / 布点 / 遮罩就悄悄错位；
 *  5. 第 5 轮（近景真网格带 + 林下遮罩 + 大气天空）与第 6 轮（地表程序化林地着色 / 近景交接 / 林冠体积与色调）的
 *     着色约定常量与入口点名在两侧成对存在。
 */

const ROOT = join(__dirname, '../..');
const PAGE = '143_forestImpostor.html';
const ITEM_NAME = '百万棵森林 · 替身图集步进（Impostor March）';
const CATEGORY = '数据可视化';

interface CatalogItem {
  name: string;
  fileName: string;
}

interface CatalogCategory {
  name: string;
  items: CatalogItem[];
}

function readText(rel: string): string {
  return readFileSync(join(ROOT, rel), 'utf8');
}

function readPage(): string {
  return readText(`public/examples/${PAGE}`);
}

/** 把 config.js 当数据求值：它只做一件事——给 window.EXAMPLES_CONFIG 赋一棵分类树。 */
function loadCatalog(): CatalogCategory[] {
  const fakeWindow: { EXAMPLES_CONFIG?: { categories: CatalogCategory[] } } = {};
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是门户目录脚本本身
  new Function('window', readText('public/examples/config.js'))(fakeWindow);
  const config = fakeWindow.EXAMPLES_CONFIG;
  if (!config) throw new Error('config.js 没有给 window.EXAMPLES_CONFIG 赋值');
  return config.categories;
}

describe('143_forestImpostor 示例页', () => {
  it('示例页存在、已登记在「数据可视化」且全目录只登记一次', () => {
    const html = readPage();
    expect(html).toContain('__DEMO_OK');
    expect(html).toContain('DemoUtils.startup');
    expect(html).toContain('__forestReady');
    const categories = loadCatalog();
    const category = categories.find((c) => c.name === CATEGORY);
    expect(category, `config.js 里没有「${CATEGORY}」分类`).toBeDefined();
    if (!category) return;
    expect(category.items).toContainEqual({ name: ITEM_NAME, fileName: PAGE });
    const registrations = categories.flatMap((c) => c.items).filter((item) => item.fileName === PAGE);
    expect(registrations).toHaveLength(1);
    // 与 121（植被页）相邻登记，方便在门户里对照
    const names = category.items.map((it) => it.fileName);
    expect(Math.abs(names.indexOf(PAGE) - names.indexOf('121_vegetationClothCrowd.html'))).toBe(1);
  });

  it('验收脚本驱动接口齐全：?view= + window.__forest（total / farTotal / atlasDataURL / setView / hide / stats）', () => {
    const html = readPage();
    expect(html).toMatch(/params\.get\('view'\)/);
    expect(html).toContain('window.__forest = {');
    for (const key of ['get total()', 'get farTotal()', 'atlasDataURL', 'setView', 'hide', 'stats:']) {
      expect(html, `页面 __forest 缺少 ${key}`).toContain(key);
    }
    // stats() 的字段名与任务约定一致
    for (const key of ['drawnTrees', 'drawCalls', 'cpuMs', 'frameMs', 'fps', 'renderFps']) {
      expect(html, `stats() 缺少 ${key}`).toContain(key);
    }
    // 帧间隔取最近 60 个 rAF 间隔的中位数
    expect(html).toMatch(/new Float64Array\(60\)/);
    expect(html).toMatch(/\[arr\.length >> 1\]/);
  });

  it('默认规格：TAA 打开、默认 120 万株 + 两圈远景环、走 scene.setVegetation、三机位、地形关光照', () => {
    const html = readPage();
    expect(html).toMatch(/scene\.taa\.enabled\s*=\s*true/);
    expect(html).toMatch(/<option value="1200000" selected>120 万/);
    for (const v of ['100000', '500000', '1200000', '2000000']) {
      expect(html, `数量下拉缺少 ${v}`).toContain(`<option value="${v}"`);
    }
    expect(html).toContain('scene.setVegetation(forest)');
    expect(html).toContain('forest.sunDir = s');
    for (const v of ['hill', 'ground', 'aerial']) {
      expect(html, `机位按钮缺少 ${v}`).toContain(`data-view="${v}"`);
    }
    // 不用 requestRenderMode：缺省渲染循环持续出帧，TAA 才能收敛随机覆盖率
    expect(html).not.toContain('requestRenderMode');
    // 地形：合成源（盆地 + 环抱山脊 + 谷地）+ 锚点（福建武夷山一带）+ 近景 ±1950 m + 远景环铺到 ±5600 m（环 B 外沿，第 8 轮）
    expect(html).toContain('new engine.SyntheticTerrainProvider');
    expect(html).toMatch(/ANCHOR = \{ lon: numParam\('lon', 117\.66\), lat: numParam\('lat', 27\.70\) \}/);
    expect(html).toMatch(/const NEAR_HALF_M = 1950;/);
    expect(html).toContain('outerM: 5600');
    expect(html).toMatch(/ensureRegion\(/);
    // 地形关光照：原始影像直出（树自己用 ForestU 里同一盏太阳）
    expect(html).toContain('viewer.globe.enableLighting = false;');
    // 远景 LOD 环（第 8 轮）：径向尺度渐变（scaleRamp）+ 方形内孔 → 与近景合并成一份实例缓冲；坡向法线；指定位置的林间空地
    expect(html).toContain('mergeForestData(parts)');
    expect(html).toContain('innerSizeM: ring.innerM, densityThreshold: 0,');
    expect(html).toContain('scaleRamp: { fromM: ring.innerM, toM: ring.outerM, from: ring.ramp.from, to: ring.ramp.to },');
    expect(html).toContain('clearings: CLEARINGS');
    expect(html).toContain('seed: SEED, heightAt, normalAt };');
    expect(html).toContain('next.maxDistanceM = 9000;');
  });

  it('引擎插槽：Scene 有 setVegetation 公开方法、懒插槽字段与设备丢失清理；页面不直接 new pass', () => {
    const scene = readText('src/scene/Scene.ts');
    expect(scene).toContain('setVegetation(forest: ForestScene | null): void');
    expect(scene).toContain('private _vegetationPass: VegetationPass | null = null;');
    expect(scene).toContain('private _forest: ForestScene | null = null;');
    // 插在 Background 之后：用 indexOf 动态找，不写死下标
    expect(scene).toContain('this._renderPasses.indexOf(this._backgroundPass)');
    // 每帧下发目标格式 / 线性输出判据（同 PointCloud）
    expect(scene).toContain('this._vegetationPass?.setTargetFormat(effectTargetFormat);');
    // 设备丢失恢复：不自动重挂
    expect(scene).toMatch(/this\._vegetationPass = null;\s*\n\s*this\._forest = null;/);
    // 原 7 个 pass 的字面量数组原样保留、顺序不变（植被 pass 不写进这个字面量，只经插槽动态插入）
    const start = scene.indexOf('this._renderPasses = [');
    expect(start).toBeGreaterThan(0);
    const literal = scene.slice(start, scene.indexOf('];', start));
    const order = [...literal.matchAll(/this\.(_\w+Pass)\b/g)].map((m) => m[1]);
    expect(order).toEqual([
      '_gbufferPass', '_lightingPass', '_backgroundPass', '_splatPass', '_pointCloudPass', '_overlayPass', '_transparentPass',
    ]);
    expect(literal).not.toContain('_vegetationPass');
    const html = readPage();
    expect(html).not.toMatch(/new\s+(engine\.)?VegetationPass/);
  });

  it('跨模块契约：记录 20 B、图集 12×12 / 128 / 2× / 6 级、ForestU 672 B（13 个标量 + 6 个 array<vec4, 4> + mat4x4 + vec4）', () => {
    expect(FOREST_RECORD_BYTES).toBe(20);
    expect(FOREST_INSTANCE_BYTES).toBe(FOREST_RECORD_BYTES);
    expect(FOREST_ATLAS_GRID).toBe(12);
    expect(FOREST_ATLAS_RES).toBe(128);
    expect(FOREST_ATLAS_SUPERSAMPLE).toBe(2);
    expect(FOREST_ATLAS_LEVELS).toBe(6);
    expect(FOREST_MAX_VARIANTS).toBe(4);
    expect(TREE_VARIANT_COUNT).toBe(3);          // 图集 3 层 = 3 个树变体
    // 第 5 轮：592 B（13 标量 + 6 数组）末尾追加 mat4x4<f32>（64 B，16 B 对齐）+ vec4（16 B）= 672 B；旧偏移全部不变
    // 第 6 轮：再追加 groundParams(vec4, @672) + clearings(array<vec4, 4>, @688) = 752 B；旧偏移仍全部不变
    expect(FOREST_UNIFORM_BYTES).toBe(752);
    expect(FOREST_BAKE_UNIFORM_BYTES).toBe(32);
    const o = FOREST_UNIFORM_OFFSETS;
    expect(Object.keys(o)).toHaveLength(23);
    const scalars = [o.anchorHi, o.anchorLo, o.enuE, o.enuN, o.enuU, o.sunDir, o.sunColor, o.sky, o.ground, o.fog, o.atlas, o.params, o.shadow];
    scalars.forEach((off, i) => expect(off, `标量成员 #${i}`).toBe(i * 16));
    const arrays = [o.varCenterRadius, o.varBminFrame, o.varBmaxHeight, o.varCrown, o.varCrownSpan, o.varTrunk];
    arrays.forEach((off, k) => expect(off, `逐变体数组 #${k}`).toBe(208 + k * 16 * FOREST_MAX_VARIANTS));
    expect(208 + 6 * 16 * FOREST_MAX_VARIANTS).toBe(592);          // 第 4 轮及之前的区段末尾（旧值）
    expect(o.invViewRotProj).toBe(592);                            // 紧接在 varTrunk 之后
    expect(o.near).toBe(o.invViewRotProj + 64);
    expect(o.groundParams).toBe(o.near + 16);                      // 第 6 轮：紧接在 near 之后
    expect(o.clearings).toBe(o.groundParams + 16);                 // 空地圆数组紧接在 groundParams 之后
    expect(FOREST_MAX_CLEARINGS).toBe(4);
    expect(o.clearings + 16 * FOREST_MAX_CLEARINGS).toBe(FOREST_UNIFORM_BYTES);
    expect(Object.values(o).every((off) => off % 16 === 0)).toBe(true);   // 全部 16 B 对齐（WGSL uniform 布局）
    // WGSL 里声明的成员名与偏移表一致（CPU 打包与着色器单边改名即红；结构体成员名与冒号间有对齐空格）
    const wgsl = readText('src/shaders/ForestMarchShader.ts');
    const pass = readText('src/scene/passes/VegetationPass.ts');
    for (const key of Object.keys(FOREST_UNIFORM_OFFSETS)) {
      expect(wgsl, `WGSL ForestU 缺少成员 ${key}`).toMatch(new RegExp(`\\b${key}\\s*:`));
    }
    // struct ForestU 的类型里数组长度写字面量（6 个逐变体数组 + clearings = 上面两个常量 4），不写数字插值 ——
    // uniform 布局守卫（tests/shaders/uniformLayoutSweep / cameraUniformLayout、tests/scene/groundDepthBias）的静态求值
    // 只展开字符串常量与字符串拼接，数字常量的插值会被换成占位符而报「无法静态求值」
    const structSrc = wgsl.slice(wgsl.indexOf('struct ForestU {'), wgsl.indexOf('\n}', wgsl.indexOf('struct ForestU {')));
    expect(structSrc.length).toBeGreaterThan(400);
    expect(structSrc.match(/array<vec4<f32>, 4>/g)).toHaveLength(7);
    expect(structSrc).not.toContain('${');
    // 着色约定：坡向法线（记录位解码）、远景环不落影、雾 300 m 起（按最终命中距离 tHit）、远处阈值封顶
    expect(FOREST_FOG_START_M).toBe(1500);
    expect(wgsl).toContain('max(tHit - FOG_START_M, 0.0)');
    // 第 5 轮：命中后的着色抽成 shadeSurface（替身 fs_main 与近景真网格 fs_mesh 共用），地表法线八字节由调用方传入
    expect(wgsl).toContain('terrainNormal(s.oct2)');
    expect(wgsl).toContain('s.oct2 = v.ids.w;');
    expect(wgsl).toContain('fn shadeSurface(');
    expect(wgsl).toContain('scale > SHADOW_MAX_SCALE');
    expect(wgsl).toContain('let thrHi = mix(mix(0.97, 0.30, farLod), 0.65, skyBand);');
    // 第 3 轮（R1 树干 / R2 树冠）：近景解析圆台树干 + 径向法线 + 程序化纵纹；叶片包裹收窄到 0.15、
    // 树冠内深度衰减、近排叶团明暗细节；近景颜色 / 法线采样细一级；树皮基色与 ProceduralTree 同值
    expect(wgsl).toContain('fn trunkEntry(');
    expect(wgsl).toContain('let nBark = vec3<f32>(q2.x / rl, 0.0, q2.y / rl);');
    expect(wgsl).toContain('m.detail = 1.25 * (1.0 - smoothstep(8.0, 45.0, t0));');
    expect(wgsl).toContain('m.lod = clamp(lodBase - (1.0 - smoothstep(90.0, 260.0, t0)), 0.0, fu.atlas.z - 1.0);');
    expect(wgsl).toContain('let ndl = clamp((ndlRaw + 0.05) / 1.05, 0.0, 1.0);');   // 第 4 轮：包裹 0.15 → 0.08；第 6 轮 0.08 → 0.05
    expect(wgsl).toContain('clamp(depthInside / 0.6, 0.0, 1.0)');
    expect(wgsl).toContain('if (ab.g > ab.r) { cov = cov + (valueNoise3((o + d * hi) * 4.0) - 0.5) * m.detail; }');
    expect(wgsl).toContain(`const BARK_COLOR : vec3<f32> = vec3<f32>${barkVec};`);
    // 深度步进用的级与颜色采样级分开：marchLod 取未加近景偏置的 lodBase
    expect(wgsl).toContain('m.marchLod = floor(lodBase + 0.25);');
    // 代理角点（第 3 轮修的潜伏缺陷）：矩形 / 落影的角点读顶点槽 0，不再按顶点序号现算
    //（vi = 4 / 5 时 vi >> 1 = 2 → 第二个三角形跑到矩形外，160 m 外的树缺半个矩形、落影多一片鬼影）
    expect(wgsl).toContain('fn vs_rect(@location(0) corner : vec2<f32>, p : ForestInstance');
    expect(wgsl).toContain('fn vs_shadow(@location(0) corner : vec2<f32>, p : ForestInstance');
    expect(wgsl).not.toContain('vi >> 1u');
    // 顶点槽 0 的 6 个角点 = 两个三角形 (0,1,2) / (3,4,5) 拼成的单位方块
    expect(pass).toContain('[-1, -1], [1, -1], [-1, 1],');
    expect(pass).toContain('[1, -1], [1, 1], [-1, 1],');
    // 落影深度：解析树干命中时图集可能没命中（h.t = 0）→ 写回的深度必须用最终命中距离 tHit
    expect(wgsl).toContain('out.depth = clipDepth(dir * tHit);');
    // 片元写 frag_depth 的管线必须有 depthWriteEnabled（两条管线共用 fs_main）
    expect(pass).toMatch(/depthWriteEnabled:\s*true,\s*depthCompare:\s*'less-equal'/);
    expect(wgsl).toContain('@builtin(frag_depth)');
    // 采样只允许显式 level 的 textureSampleLevel（片元内）
    expect(wgsl).not.toMatch(/textureSample\(/);
    expect(wgsl).toContain('textureSampleLevel(');
    // 无 storage buffer（只用 uniform / texture / sampler，设备缺省上限即可）
    expect(wgsl).not.toContain('var<storage');
    expect(readText('src/shaders/ForestBakeShader.ts')).not.toContain('var<storage');
  });

  it('页面的布点参数能直接驱动 ForestInstances（近景 + 两圈远景环同规格小规模冒烟 + 默认记录字节数核对）', () => {
    // 与页面同一锚点 / 种子 / 近景半边长，只把株数降到 2000 跑纯函数
    const common = { lon0: 117.66, lat0: 27.7, seed: 20261223, heightAt: () => 100 };
    const near = buildForestInstances({ ...common, halfSizeM: 1950, count: 2000, treeRadiusM: 16 });
    expect(near.count).toBe(2000);
    expect(near.records.byteLength).toBe(2000 * FOREST_RECORD_BYTES);
    // 页面默认 120 万株 → 实例缓冲 24,000,000 B（约 22.9 MiB，远低于单次 writeBuffer 上限）
    expect(1200000 * FOREST_RECORD_BYTES).toBe(24_000_000);
    // 近景区域 = ±1950 m → 128 m 格每边 31 格；质心在区域内
    expect(near.anchor.halfSizeM).toBe(1950);
    expect(near.cells.length).toBeGreaterThan(0);
    expect(near.cells.length).toBeLessThanOrEqual(31 * 31);
    let farthest = 0;
    for (const cell of near.cells) {
      const mx = cell.center[0] - near.anchor.center[0];
      const my = cell.center[1] - near.anchor.center[1];
      const mz = cell.center[2] - near.anchor.center[2];
      farthest = Math.max(farthest, Math.hypot(mx, my, mz));
    }
    expect(farthest).toBeLessThan((1950 * 2.5) / 6378137);
    const v = readForestRecord(near, 0);
    expect(Math.hypot(v.posRel[0], v.posRel[1], v.posRel[2])).toBeLessThan((1950 * 2.5) / 6378137);
    expect(v.scale).toBeGreaterThanOrEqual(0.699);
    // 两圈远景环（沿用旧式固定 scaleRange 规格：放大 1.8~2.5× / 3.2~4×；页面第 8 轮起改用 scaleRamp 径向渐变，真规格由下面「第 8 轮接线」用例按页面 FAR_RINGS 实跑校验）
    const ringA = buildForestInstances({ ...common, halfSizeM: 3600, innerSizeM: 1900, scaleRange: [1.8, 2.5], densityThreshold: 0, candidateFactor: 2.6, count: 840, treeRadiusM: 20 });
    const ringB = buildForestInstances({ ...common, halfSizeM: 5400, innerSizeM: 3500, scaleRange: [3.2, 4.0], densityThreshold: 0, candidateFactor: 3.0, count: 640, treeRadiusM: 30 });
    expect(ringA.count).toBe(840);
    expect(ringB.count).toBe(640);
    const merged = mergeForestData([near, ringA, ringB]);
    expect(merged.count).toBe(2000 + 840 + 640);
    expect(merged.records.byteLength).toBe(merged.count * FOREST_RECORD_BYTES);
    expect(merged.anchor.halfSizeM).toBe(5400);
    // 默认规模：120 万 × (1 + 0.42 + 0.32) = 2,088,000 条 × 20 B = 41,760,000 B（约 39.8 MiB）
    expect(Math.round(1200000 * 0.42)).toBe(504000);
    expect(Math.round(1200000 * 0.32)).toBe(384000);
    expect((1200000 + 504000 + 384000) * FOREST_RECORD_BYTES).toBe(41_760_000);
  });

  it('第 5 轮着色约定：近景真网格带 / 林下遮罩 / 大气天空的常量、着色器入口与页面接线成对存在', () => {
    // 常量（ForestScene 缺省值引用的单一来源；WGSL 以 ${} 内插同一数值）
    expect(FOREST_NEAR_MESH_M).toBe(30);
    expect(FOREST_NEAR_MESH_BAND_M).toBe(14);          // 第 6 轮 8 → 14（26~40 m 逐树抖动交接）
    expect(FOREST_NEAR_CAPACITY).toBe(1024);
    expect(FOREST_NEAR_MAX_SCALE).toBe(1.6);
    expect(FOREST_MASK_STRENGTH).toBe(0.85);
    expect(FOREST_SHADOW_FADE_M).toBe(25);
    expect(FOREST_SHADOW_FADE_END_M).toBe(55);
    expect(FOREST_GROUND_FINE_NEAR_M).toBe(35);
    const wgsl = readText('src/shaders/ForestMarchShader.ts');
    const pass = readText('src/scene/passes/VegetationPass.ts');
    const scene = readText('src/effect/ForestScene.ts');
    const html = readPage();
    // WGSL：近景网格入口 + 遮罩三件套 + 根颈解析圆台
    for (const name of ['fn nearMeshGone(', 'fn vs_mesh(', 'fn fs_mesh(', 'fn shadeSurface(', 'fn trunkHitRoot(',
      'fn fs_shadow(', 'fn fs_groundMask(', 'fn fs_maskComposite(', 'fn vs_fullscreen(']) {
      expect(wgsl, `WGSL 缺少 ${name}`).toContain(name);
    }
    expect(wgsl).toContain('fn vs_mesh(v : MeshVertex, p : ForestInstance');
    expect(wgsl).toContain('@location(8) normal : vec3<f32>');        // 网格顶点属性 0/8/9/10 不与实例记录的 1/2/3 冲突
    expect(wgsl).toContain('const SHADOW_FADE0_M : f32 = ${FOREST_SHADOW_FADE_M};');
    expect(wgsl).toContain('const SHADOW_FADE1_M : f32 = ${FOREST_SHADOW_FADE_END_M};');
    // 旧的「相机进盒 → 贴近平面全屏矩形」分支已删除（只剩退化三角形）
    expect(wgsl).not.toContain('camera.nearFar.x * EARTH_RADIUS * 2.0');
    expect(wgsl).not.toContain('fwd * nearM + right * (corner.x * ext.x)');
    expect(wgsl).toContain('invViewRotProj  : mat4x4<f32>');
    expect(wgsl).toContain('near            : vec4<f32>');
    // 遮罩：max 混合写 r8unorm + 乘法合成；近景网格管线 + drawIndexed
    expect(pass).toContain("operation: 'max'");
    expect(pass).toContain("SHADE_MASK_FORMAT: GPUTextureFormat = 'r8unorm'");
    expect(pass).toContain("entryPoint: 'fs_groundMask'");
    expect(pass).toContain("entryPoint: 'fs_maskComposite'");
    expect(pass).toContain("entryPoint: 'fs_mesh'");
    expect(pass).toContain('drawIndexed(forest.indexCounts[v], count, 0, 0, first)');
    expect(pass).toContain('selectNearInstances(forest.data, camE, camN, radius, this._nearOut, this._nearSeg)');
    expect(pass).toContain("srcFactor: 'zero', dstFactor: 'src', operation: 'add'");
    expect(pass).toContain('invert4x4ColumnMajor');
    // 近景网格顶点布局：槽 0 = 40 B 交错（location 0/8/9/10）
    expect(pass).toContain('arrayStride: 40');
    for (const loc of ['shaderLocation: 8', 'shaderLocation: 9', 'shaderLocation: 10']) expect(pass).toContain(loc);
    // ForestScene：逐变体 VB / IB + 近景实例缓冲 + 新参数缺省值
    expect(scene).toContain('readonly vertexBuffers: readonly GPUBuffer[]');
    expect(scene).toContain('readonly indexBuffers: readonly GPUBuffer[]');
    expect(scene).toContain('readonly nearInstanceBuffer: GPUBuffer');
    expect(scene).toContain('nearMeshM = FOREST_NEAR_MESH_M');
    expect(scene).toContain('nearMeshBandM = FOREST_NEAR_MESH_BAND_M');
    expect(scene).toContain('maskStrength = FOREST_MASK_STRENGTH');
    expect(scene).toContain('this.nearInstanceBuffer.destroy()');
    // 页面：大气天空（与 forest.sunDir 同源）+ 调试钩子（ENU 米制机位 / 太阳高度角）
    expect(html).toContain('new engine.AtmosphereSky(viewer.context');
    expect(html).toContain('s.setDepthView(() => (scene.gbufferPass ? scene.gbufferPass.getDepthView() : null))');
    expect(html).toContain('scene.effects.add(s)');
    expect(html).toContain('if (sky) sky.setSunDirection(s);');
    expect(html).toContain('forest.sunColor = mix3([1.0, 0.96, 0.88], [1.0, 0.76, 0.50], warm);');
    for (const key of ['setCamera:', 'setSun:', 'sky: () => sky']) expect(html, `页面 __forest 缺少 ${key}`).toContain(key);
  });

  it('第 6 轮约定：地表程序化林地着色（色板 / 系数 / offscreen 合成 + 回写）/ 近景交接 / 林冠体积与色调 / 树皮苔藓 / 低位侧枝', () => {
    const wgsl = readText('src/shaders/ForestMarchShader.ts');
    const pass = readText('src/scene/passes/VegetationPass.ts');
    const scene = readText('src/effect/ForestScene.ts');
    const html = readPage();
    // ① 地表程序化着色的色板与系数（线性反照率；WGSL 以同一字面量内插 —— 单边改动即红）
    expect(FOREST_FLOOR_MOSS).toEqual([0.055, 0.085, 0.03]);
    expect(FOREST_FLOOR_LITTER).toEqual([0.085, 0.06, 0.032]);
    expect(FOREST_FLOOR_GRASS).toEqual([0.088, 0.146, 0.052]);          // 第 7 轮：略降红、略加绿（受光团簇高光不再偏黄发粉）
    expect(FOREST_FLOOR_EXPOSURE).toBe(1.5);
    expect(FOREST_FLOOR_LUM_REF_LINEAR).toBe(0.045);
    expect(FOREST_FLOOR_K_NEAR).toBe(0.85);
    expect(FOREST_FLOOR_K_FAR).toBe(0.45);
    expect(FOREST_FLOOR_K_FAR).toBeLessThan(FOREST_FLOOR_K_NEAR);
    // 源码里是 ${…} 内插模板；运行时 WGSL 字符串里必须是同一字面量（常量单边改动即红）
    const wgslOut = FOREST_MARCH_WGSL;
    expect(wgsl).toContain('const FLOOR_MOSS : vec3<f32> = vec3<f32>(${FOREST_FLOOR_MOSS.join(\', \')});');
    expect(wgslOut).toContain(`const FLOOR_MOSS : vec3<f32> = vec3<f32>(${FOREST_FLOOR_MOSS.join(', ')});`);
    expect(wgslOut).toContain(`const FLOOR_LITTER : vec3<f32> = vec3<f32>(${FOREST_FLOOR_LITTER.join(', ')});`);
    expect(wgslOut).toContain(`const FLOOR_GRASS : vec3<f32> = vec3<f32>(${FOREST_FLOOR_GRASS.join(', ')});`);
    expect(wgslOut).toContain(`const FLOOR_K_NEAR : f32 = ${FOREST_FLOOR_K_NEAR};`);
    expect(wgslOut).toContain(`const FLOOR_K_FAR : f32 = ${FOREST_FLOOR_K_FAR};`);
    expect(wgslOut).toContain(`const FLOOR_EXPOSURE : f32 = ${FOREST_FLOOR_EXPOSURE};`);
    // WGSL 入口与关键式：天空（深度 = 1.0）原样、亮度因子 clamp(0.55 + 0.9·l/lRef, 0.35, 1.35)、显示域 pow(1/2.2)
    for (const name of ['fn fs_floorComposite(', 'fn fs_floorBlit(', 'fn detailWeight(', 'fn microWeight(', 'fn clearingWeight(',
      'fn valueNoise2(', '@group(0) @binding(8) var sceneColorTex : texture_2d<f32>;']) {
      expect(wgsl, `WGSL 缺少 ${name}`).toContain(name);
    }
    expect(wgsl).toContain('if (depth >= 1.0) { return vec4<f32>(scene.rgb, scene.a); }');
    expect(wgsl).toContain('let lumF = clamp(0.55 + 0.9 * mix(1.0, l / max(fu.groundParams.x, 1e-4), lumW), 0.35, 1.35);');
    expect(wgsl).toContain('if ((u32(fu.params.w) & 1u) == 0u) { floorCol = pow(max(floorCol, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)); }');
    expect(wgsl).not.toContain('TEMP-DEBUG');
    // ② 近景交接：抖动带 14、交接带内替身 mip 封顶 ≤ 1.5、真网格侧对比 ×0.95、叶背环境光 ×1.3
    expect(wgsl).toContain('let cap = mix(fu.atlas.z - 1.0, 1.5, handoffW);');
    expect(wgsl).toContain('let handoffW = 1.0 - smoothstep(fu.near.x + fu.near.y, fu.near.x + fu.near.y + 8.0, t0);');
    expect(wgsl).toContain('const LEAF_BACK_AMBIENT : f32 = 0.30;');
    expect(wgsl).toContain('out.color = vec4<f32>(shadeSurface(s) * 0.95, 1.0);');
    // ③ 林冠体积与色调：坡向（第 6 轮 3.3 / 下限 0.12 → 第 7 轮按俯瞰调色档 s.aerK 在低机位 3.3/0.12/1.85 ↔ 高空 4.3/0.10/2.0；
    //    第 8 轮高空档再按距离 s.fw 收到 2.0/0.45/1.50）、林分斑块在顶点阶段算好传给片元（misc = (有效 scale, 距离, standLum, standHue)）、
    //    约 6% 秋色（seed % 17）
    expect(wgsl).toContain('let slope = clamp(1.0 + slopeGain * (slopeRaw - 1.0), slopeMin, slopeMax);');
    expect(wgsl).toContain('let slopeGain = mix(SLOPE_GAIN_LOW, mix(SLOPE_GAIN_AER, SLOPE_GAIN_FAR, s.fw), s.aerK);');
    expect(wgsl).toContain('var nCrown = normalize(latOff * vec3<f32>(latK, 1.0, latK) - dHat * faceK);');
    expect(wgsl).toContain('let latK = mix(CROWN_LAT_LOW, CROWN_LAT, s.aerK);');
    expect(wgsl).toContain('o.misc = vec4<f32>(scale, dist, standLum, standHue);');
    expect(wgsl).toContain('s.standLum = v.misc.z;');
    expect(wgsl).toContain('s.standLum = in.standLH.x;');
    expect(wgsl).toContain('if ((seed % 17u) == 0u) {');
    expect(wgsl).toContain('vec3<f32>(1.4, 1.05, 0.45)');
    expect(wgsl).toContain('let farBase = clamp(lodBase + 0.9 * farW, 0.0, fu.atlas.z - 1.0);');   // 第 8 轮：mip 偏置按远带权重 farW 平滑（0.9 → 0.9·farW）
    // ④ 树皮苔藓 + 实例非均匀缩放（只作用于真网格 vs_mesh）
    expect(wgsl).toContain('let mossN = valueNoise3(mossP);');
    expect(wgsl).toContain('let fat = 1.0 + (rnd01(pcg((p.data >> 24u) * 7919u + 13u)) - 0.5) * 0.30;');
    // ⑤ VegetationPass：离屏地表色 + 合成 / 回写管线；回写并入第一个深度分组 pass；近景实例 CPU 视锥 + 3D 距离剔除
    for (const s of ['_ensureFloorRT', '_getFloorLayout', '_ensureFloorBindGroups', '_getFloorCompositePipeline', '_getFloorBlitPipeline',
      "entryPoint: 'fs_floorComposite'", "entryPoint: 'fs_floorBlit'", 'this._floorRT?.destroy()', 'floorBlit = floorGroups.blit;',
      'pass.setBindGroup(0, floorBlit);', 'pass.setBindGroup(0, bindGroup);       // 回写用的是地表合成专用布局',
      'pcgU32', 'this._sphereIntersectsFrustum(sphX, sphY, sphZ, trad * sc * 1.05 + 1e-9)']) {
      expect(pass, `VegetationPass 缺少 ${s}`).toContain(s);
    }
    expect(pass).toContain("label: 'VegetationPass.BGL.floor'");
    expect(pass).toContain("{ binding: 8, visibility: F, texture: { sampleType, viewDimension: '2d' } },");
    // ⑥ ForestScene 新参数 + 页面接线
    expect(scene).toContain('groundShading = true;');
    expect(scene).toContain('clearings: readonly ForestClearing[] = [];');
    expect(scene).toContain('groundLumRef = FOREST_FLOOR_LUM_REF_LINEAR;');
    expect(html).toContain('next.clearings = CLEARINGS;');
    expect(html).toContain('next.groundShading = scene.taa.enabled === true;');
    expect(html).toContain('variantWeights: ring.variantWeights,');
    expect(html).toContain('variantWeights: [0.42, 0.23, 0.35]');
    expect(html).toContain('next.brightness = 1.38;');
    expect(html).toContain('forest.shadowStrength = 0.62 - 0.20 * warm;');
  });

  it('第 7 轮约定：俯瞰调色档（低机位零回归）/ 远景环增益与解码下限 / 林分反差与树高起伏 / 空地草地细节与远距林内色', () => {
    const wgsl = readText('src/shaders/ForestMarchShader.ts');
    const wgslOut = FOREST_MARCH_WGSL;
    // ① 俯瞰调色档门限：相机自身离地高度 < H0 完全不启用（山坡 52 m / 林内 1.7 m 机位），> H1 全量（空中 300 m / 700 m 俯瞰）。
    //    第 8 轮起按每帧 uniform fu.groundParams.y（相机 AGL）判定，不再按「高出各株树根多少」（山脊与相机同高时会被误判成低机位）
    expect(FOREST_AER_CAM_H0_M).toBe(170);
    expect(FOREST_AER_CAM_H1_M).toBe(250);
    expect(FOREST_AER_CAM_H0_M).toBeGreaterThan(55);                      // 山坡机位 52 m → 0
    expect(FOREST_AER_CAM_H1_M).toBeLessThan(300);                        // 空中机位 300 m → 1
    // ② 高空档各项只会比低机位「更硬」：横向权重 / 坡向增益更大、上下限更宽；远景环高机位增益 ≥ 低相机增益且都 < 1
    expect(FOREST_CROWN_LAT_LOW).toBe(3.3);
    expect(FOREST_CROWN_LAT).toBeGreaterThan(FOREST_CROWN_LAT_LOW);
    expect(FOREST_SLOPE_GAIN_LOW).toBe(3.3);
    expect(Math.abs(FOREST_SLOPE_GAIN - FOREST_SLOPE_GAIN_LOW * 1.3)).toBeLessThan(0.02);    // ×1.3（3.3 → 4.3，取一位小数）
    expect(FOREST_SLOPE_MIN).toBeLessThan(FOREST_SLOPE_MIN_LOW);
    expect(FOREST_SLOPE_MIN_LOW).toBe(0.12);
    expect(FOREST_SLOPE_MAX).toBeGreaterThan(FOREST_SLOPE_MAX_LOW);
    expect(FOREST_SLOPE_MAX_LOW).toBe(1.85);
    for (const k of [FOREST_RIM_OCC, FOREST_FAR_DIM, FOREST_RING_FOG]) expect(k).toBeGreaterThan(0);
    for (const k of [FOREST_RIM_OCC, FOREST_FAR_DIM, FOREST_RING_FOG, FOREST_RING_GAIN, FOREST_RING_GAIN_LOW]) expect(k).toBeLessThan(1);
    expect(FOREST_RING_GAIN).toBeGreaterThan(FOREST_RING_GAIN_LOW);
    expect(FOREST_RING_COV_MIN).toBeGreaterThan(0.2);
    expect(FOREST_RING_COV_MIN).toBeLessThan(0.5);
    expect(FOREST_AER_GAIN).toBeGreaterThan(1);
    expect(FOREST_LEAF_NEAR_BACK).toBeGreaterThan(0);
    expect(FOREST_LEAF_NEAR_LIFT).toBeGreaterThan(0);
    // ③ 地面：草地 / 裸土 / 小径色板与权重（空地与远距都以程序化地表为主）
    expect(FOREST_FLOOR_SOIL).toEqual([0.068, 0.058, 0.038]);
    expect(FOREST_FLOOR_PATH).toEqual([0.145, 0.14, 0.09]);
    expect(FOREST_FLOOR_FAR).toEqual([0.03, 0.054, 0.026]);
    expect(FOREST_FLOOR_K_GRASS).toBe(0.98);
    expect(FOREST_FLOOR_K_FAR_PLANE).toBe(0.97);
    expect(FOREST_FLOOR_FAR_MIX).toBeGreaterThan(0.5);
    expect(FOREST_FLOOR_FAR_MIX).toBeLessThan(1);
    expect(FOREST_FLOOR_FAR[1]).toBeGreaterThan(FOREST_FLOOR_FAR[0]);     // 林内暗绿：绿 > 红
    // ④ 源码里是 ${…} 内插模板；运行时 WGSL 字符串里是同一字面量（单边改动即红）
    const lit = (decl: string, name: string, v: number | string): [string, string] => [
      `const ${decl} = \${${name}};`, `const ${decl} = ${v};`];
    for (const [src, out] of [
      lit('AER_H0 : f32', 'FOREST_AER_CAM_H0_M', FOREST_AER_CAM_H0_M), lit('AER_H1 : f32', 'FOREST_AER_CAM_H1_M', FOREST_AER_CAM_H1_M),
      lit('CROWN_LAT : f32', 'FOREST_CROWN_LAT', FOREST_CROWN_LAT), lit('CROWN_LAT_LOW : f32', 'FOREST_CROWN_LAT_LOW', FOREST_CROWN_LAT_LOW),
      lit('SLOPE_GAIN_LOW : f32', 'FOREST_SLOPE_GAIN_LOW', FOREST_SLOPE_GAIN_LOW), lit('SLOPE_GAIN_AER : f32', 'FOREST_SLOPE_GAIN', FOREST_SLOPE_GAIN),
      lit('SLOPE_GAIN_FAR : f32', 'FOREST_SLOPE_GAIN_FAR', FOREST_SLOPE_GAIN_FAR), lit('SLOPE_MIN_FAR : f32', 'FOREST_SLOPE_MIN_FAR', FOREST_SLOPE_MIN_FAR),
      lit('SLOPE_MAX_FAR : f32', 'FOREST_SLOPE_MAX_FAR', FOREST_SLOPE_MAX_FAR), lit('RING_DESAT : f32', 'FOREST_RING_DESAT', FOREST_RING_DESAT),
      lit('FAR_W0 : f32', 'FOREST_FAR_W0_M', FOREST_FAR_W0_M), lit('FAR_W1 : f32', 'FOREST_FAR_W1_M', FOREST_FAR_W1_M),
      lit('FLOOR_REACH0 : f32', 'FOREST_FLOOR_REACH0_M', FOREST_FLOOR_REACH0_M), lit('FLOOR_REACH1 : f32', 'FOREST_FLOOR_REACH1_M', FOREST_FLOOR_REACH1_M),
      lit('GRAZE_A0 : f32', 'FOREST_FLOOR_GRAZE_ANISO0', FOREST_FLOOR_GRAZE_ANISO0), lit('GRAZE_A1 : f32', 'FOREST_FLOOR_GRAZE_ANISO1', FOREST_FLOOR_GRAZE_ANISO1),
      lit('RIM_OCC : f32', 'FOREST_RIM_OCC', FOREST_RIM_OCC), lit('FAR_DIM : f32', 'FOREST_FAR_DIM', FOREST_FAR_DIM),
      lit('RING_GAIN : f32', 'FOREST_RING_GAIN', FOREST_RING_GAIN), lit('RING_GAIN_LOW : f32', 'FOREST_RING_GAIN_LOW', FOREST_RING_GAIN_LOW),
      lit('RING_FOG : f32', 'FOREST_RING_FOG', FOREST_RING_FOG), lit('RING_COV_MIN : f32', 'FOREST_RING_COV_MIN', FOREST_RING_COV_MIN),
      lit('AER_GAIN : f32', 'FOREST_AER_GAIN', FOREST_AER_GAIN), lit('LEAF_NEAR_BACK : f32', 'FOREST_LEAF_NEAR_BACK', FOREST_LEAF_NEAR_BACK),
      lit('LEAF_NEAR_LIFT : f32', 'FOREST_LEAF_NEAR_LIFT', FOREST_LEAF_NEAR_LIFT), lit('FLOOR_K_GRASS : f32', 'FOREST_FLOOR_K_GRASS', FOREST_FLOOR_K_GRASS),
      lit('FLOOR_K_FARPLANE : f32', 'FOREST_FLOOR_K_FAR_PLANE', FOREST_FLOOR_K_FAR_PLANE), lit('FLOOR_FAR_MIX : f32', 'FOREST_FLOOR_FAR_MIX', FOREST_FLOOR_FAR_MIX),
      ['const FLOOR_SOIL : vec3<f32> = vec3<f32>(${FOREST_FLOOR_SOIL.join(\', \')});', `const FLOOR_SOIL : vec3<f32> = vec3<f32>(${FOREST_FLOOR_SOIL.join(', ')});`],
      ['const FLOOR_PATH : vec3<f32> = vec3<f32>(${FOREST_FLOOR_PATH.join(\', \')});', `const FLOOR_PATH : vec3<f32> = vec3<f32>(${FOREST_FLOOR_PATH.join(', ')});`],
      ['const FLOOR_FAR : vec3<f32> = vec3<f32>(${FOREST_FLOOR_FAR.join(\', \')});', `const FLOOR_FAR : vec3<f32> = vec3<f32>(${FOREST_FLOOR_FAR.join(', ')});`],
    ]) { expect(wgsl, `源码缺 ${src}`).toContain(src); expect(wgslOut, `运行时 WGSL 缺 ${out}`).toContain(out); }
    // ⑤ 关键式（第 8 轮改为「按距离连续」）：aerK 由每帧 uniform 的相机离地高度算出（plantBegin 每实例常量，flat 插值给片元）；
    //    远带权重 fw = smoothstep(FAR_W0, FAR_W1, 相机到树冠心距离 v.misc.y)；远带压暗 / 少雾 / 降饱和 / 解码下限 / AO 下限 /
    //    mip 偏置全部乘 fw（近景树与远景树同一把尺 → 交界处没有阶跃）；低机位 aerK = 0 时这些因子与坡向都退回第 6 轮
    for (const s of [
      'let aerK = smoothstep(AER_H0, AER_H1, fu.groundParams.y);',
      'o.flags = vec2<f32>(select(0.0, 1.0, pl.scale > SHADOW_MAX_SCALE), aerK);',
      'let aerK = v.flags.y;', 'let fw = smoothstep(FAR_W0, FAR_W1, v.misc.y);',
      'let farW = max(select(0.0, 1.0, isRing) * (1.0 - aerK), fw * aerK);',
      's.aerK = aerK;', 's.fw = fw;', 's.aerK = in.flags.y;', 's.fw = 0.0;',
      '@location(11) @interpolate(flat) flags : vec2<f32>,', 'o.flags = ctx.o.flags;',
      'let farW = max(ringW * (1.0 - s.aerK), s.fw * s.aerK);',
      'let rimOcc = 1.0 - RIM_OCC * s.aerK * smoothstep(0.62, 1.0, rLat);',
      'let aerF = s.aerK * s.fw;',
      'c = c * mix(1.0, ringG, aerF) * (1.0 - FAR_DIM * s.aerK * smoothstep(320.0, 900.0, tHit));',
      'let lumF8 = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));', 'c = mix(c, vec3<f32>(lumF8), RING_DESAT * aerF);',
      'c = mix(c, fu.fog.rgb, fogW * (1.0 - (1.0 - RING_FOG) * aerF));',
      'let covDec = max(cov, RING_COV_MIN * farW);',
      'let ao = max(aoBaked * aoH * depthAO, 0.30 * farW) * rimOcc;',
      'let farBase = clamp(lodBase + 0.9 * farW, 0.0, fu.atlas.z - 1.0);',
    ]) { expect(wgsl, `WGSL 缺 ${s}`).toContain(s); }
    // 第 8 轮：着色里不再有「只有远景环才吃」的阶跃（ringW 只用于低机位 aerK = 0 的旧路：farW 与 ringG 增益档）
    expect(wgsl).not.toContain('let rimDistK');
    expect(wgsl).not.toContain('select(0.0, 0.30, s.isRing)');
    expect(wgsl).not.toContain('select(cov, max(cov, RING_COV_MIN), isRing)');
    expect(wgsl).not.toContain('mix(1.0, mix(1.0, RING_FOG, s.aerK), ringW)');
    expect(wgsl).not.toContain('if (isRing) {\n    let farBase');
    expect(wgsl).not.toContain('TEMP-DEBUG');
    // 低机位不变量（与 WGSL 同式的 JS 复刻）：aerK = 0 → aerF = 0 → 增益 / 降饱和 / 雾比例 / 解码下限 / AO 下限的远带因子恒为中性
    const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
    const ss = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    for (const d of [5, 300, 900, 1700, 2400, 5000]) {
      const fw = ss(FOREST_FAR_W0_M, FOREST_FAR_W1_M, d);
      const aerF = 0 * fw;
      expect(mix(1, FOREST_RING_GAIN_LOW, aerF)).toBe(1);                 // 远带增益
      expect(mix(1, mix(FOREST_FLOOR_FAR_MIX, 1, 0), aerF)).toBe(1);      // 雾比例 (1 − (1 − RING_FOG)·aerF)
      expect(FOREST_RING_DESAT * aerF).toBe(0);                            // 降饱和
      expect(FOREST_RING_COV_MIN * Math.max(0 * (1 - 0), fw * 0)).toBe(0); // 解码下限 / AO 下限的 farW
    }
    // 远带权重：d ≤ W0 → 0（纯近景，逐位不变）；d ≥ W1 → 1；区间内单调连续（无阶跃）
    expect(FOREST_FAR_W0_M).toBeGreaterThan(900);
    expect(FOREST_FAR_W1_M).toBeGreaterThan(FOREST_FAR_W0_M);
    expect(FOREST_FAR_W1_M).toBeLessThanOrEqual(3600);                    // 环 A 外沿（3.6 km）前已满
    expect(ss(FOREST_FAR_W0_M, FOREST_FAR_W1_M, 0.9 * FOREST_FAR_W0_M)).toBe(0);
    expect(ss(FOREST_FAR_W0_M, FOREST_FAR_W1_M, FOREST_FAR_W1_M + 400)).toBe(1);
    let prev = 0;
    for (let d = FOREST_FAR_W0_M; d <= FOREST_FAR_W1_M; d += 25) { const v = ss(FOREST_FAR_W0_M, FOREST_FAR_W1_M, d); expect(v).toBeGreaterThanOrEqual(prev); expect(v - prev).toBeLessThan(0.06); prev = v; }
    // 门限单调：相机 AGL 52（山坡）→ 0；300（空中）→ 1
    expect(ss(FOREST_AER_CAM_H0_M, FOREST_AER_CAM_H1_M, 52)).toBe(0);
    expect(ss(FOREST_AER_CAM_H0_M, FOREST_AER_CAM_H1_M, 300)).toBe(1);
    // 坡向：低机位逐值等于第 6 轮；俯瞰档近 → 中景（fw = 0）幅度更大（受光坡更亮、背阴坡更暗）；远带（fw → 1）收到 2.0 / 0.45 / 1.50，
    // 且式子里没有 tHit（不随距离额外衰减，只有上面的 fw 过渡）
    expect(FOREST_SLOPE_GAIN_FAR).toBeLessThan(FOREST_SLOPE_GAIN);
    expect(FOREST_SLOPE_GAIN_FAR).toBeGreaterThan(1);
    expect(FOREST_SLOPE_MAX_FAR).toBeLessThan(FOREST_SLOPE_MAX);
    for (let i = 0; i <= 20; i++) {
      const raw = 0.2 + (i / 20) * 1.6;
      const low = Math.min(1.85, Math.max(0.12, 1 + 3.3 * (raw - 1)));
      const at = (k: number, fwv: number): number => {
        const g = mix(3.3, mix(4.3, FOREST_SLOPE_GAIN_FAR, fwv), k);
        const lo = mix(0.12, mix(0.1, FOREST_SLOPE_MIN_FAR, fwv), k);
        const hi = mix(1.85, mix(2.0, FOREST_SLOPE_MAX_FAR, fwv), k);
        return Math.min(hi, Math.max(lo, 1 + g * (raw - 1)));
      };
      expect(at(0, 0)).toBeCloseTo(low, 12);
      expect(at(0, 1)).toBeCloseTo(low, 12);                               // 低机位不受 fw 影响
      if (raw > 1) { expect(at(1, 0)).toBeGreaterThan(at(0, 0)); expect(at(1, 1)).toBeLessThan(at(1, 0)); }
      if (raw < 1) { expect(at(1, 0)).toBeLessThan(at(0, 0)); expect(at(1, 1)).toBeGreaterThan(at(1, 0)); }
    }
    const slopeBlock = wgsl.slice(wgsl.indexOf('let slopeGain = mix(SLOPE_GAIN_LOW'), wgsl.indexOf('\n', wgsl.indexOf('let slope = clamp(1.0 + slopeGain')));
    expect(slopeBlock).toContain('let slope = clamp(1.0 + slopeGain * (slopeRaw - 1.0), slopeMin, slopeMax);');
    expect(slopeBlock).not.toContain('tHit');
    // ⑥ 林分反差与树高起伏：噪声在顶点阶段按 aerK 加幅度；有效 scale = 原始 scale × hMod；远景环 / 近景带 / 画距剔除仍按原始 scale
    for (const s of [
      'let hMod = 1.0 + (valueNoise2(o.rootEN / 130.0 + vec2<f32>(211.0, 57.0)) - 0.5) * 0.50',
      'let standLum = 1.0 + (valueNoise2(o.rootEN / 190.0) - 0.5) * mix(1.00, 3.20, aerK)',
      '+ (hMod - 1.0) * 1.2 * aerK;',
      'let scale = pl.scale * hMod;',
      'let standLum = clamp(s.standLum, mix(0.60, 0.26, s.aerK), mix(1.45, 1.85, s.aerK));',
      'let scale = pl.scale * hMod;',
      'let near = nearMeshGone(seed, pl.scale, dist);',
    ]) { expect(wgsl, `WGSL 缺 ${s}`).toContain(s); }
    // ⑦ 地表：草铺到毛边后的林缘（1.08r~1.30r）、团簇 / 裸土 / 小径、远距换林内暗绿、权重下限；第 8 轮：程序化地表 5.8~6.4 km 外淡出、
    //    雾色权重（lumW）在掠射角压到 0.08；第 9 轮：掠射足迹改用屏幕导数量的真实足迹 footT（见下面「第 9 轮」用例）
    for (const s of [
      'w = max(w, 1.0 - smoothstep(c.z * 1.08, c.z * 1.30, length(en - c.xy)));',
      'let nSp = valueNoise2(en / max(0.42, footM * 3.0) + vec2<f32>(13.1, 47.3));',
      'let soilW = smoothstep(0.60, 0.82, nS4 * 0.6 + nSoil * 0.4) * wS4 * 0.80;',
      'gp = mix(gp, FLOOR_PATH * FLOOR_EXPOSURE * (1.0 + (nS2 - 0.5) * 0.36 * wS2), pathW);',
      'floorCol = mix(floorCol, farCol, farPlane * mix(FLOOR_FAR_MIX, 1.0 - FLOOR_FAR_MIX, grassW));',
      'let k = max(max(kBase, grassW * FLOOR_K_GRASS), farPlane * FLOOR_K_FARPLANE) * (1.0 - smoothstep(FLOOR_REACH0, FLOOR_REACH1, dist));',
      'let sinDep = abs(dot(normalize(pRel), fu.enuU.xyz));',
      'let footM = dist * fu.atlas.w / sinDep;',
      'let footFade = mix(footOld, footT, grazing);',
      'let lumW = (1.0 - 0.60 * grazing) * (1.0 - 0.80 * grazing);',
      'let backBoost = 1.0 + LEAF_BACK_AMBIENT * backW + LEAF_NEAR_BACK * nearW * backW + LEAF_NEAR_LIFT * nearW;',
    ]) { expect(wgsl, `WGSL 缺 ${s}`).toContain(s); }
    expect(FOREST_FLOOR_REACH0_M).toBeGreaterThan(5400);                  // 森林外沿（环 B 5.6 km）以内保持程序化地表
    expect(FOREST_FLOOR_REACH1_M).toBeGreaterThan(FOREST_FLOOR_REACH0_M);
    expect(FOREST_RING_DESAT).toBeGreaterThanOrEqual(0);
    expect(FOREST_RING_GAIN).toBeLessThan(1);
    expect(FOREST_RING_GAIN_LOW).toBeLessThan(FOREST_RING_GAIN);
  });

  it('第 7 轮页面接线：空中机位（300 m / fov 62°；第 8 轮俯角 −15.5°）含雾里山脊、空地毛边 + 林缘幼林（株数口径不变）、林内机位只数乔木', () => {
    const html = readPage();
    for (const s of [
      'const AERIAL_AGL_M = 300;', 'const AERIAL_PITCH_DEG = -15.5;', 'const AERIAL_FOV_DEG = 62;', 'const AERIAL_BACK_M = 700;',
      'const cN = tN - AERIAL_BACK_M;', 'orientation: { heading: 0, pitch: AERIAL_PITCH_DEG * DEG, roll: 0 }',
      "viewer.camera.frustum.fov = (name === 'aerial' ? AERIAL_FOV_DEG : 60) * DEG;",
      'viewer.camera.frustum.fov = (Number.isFinite(o.fov) ? Number(o.fov) : 60) * DEG;',
      'const CLEARING_JITTER = 0.2;', 'const SHRUB_HALF_M = 860;', 'count: count - SHRUB_COUNT, clearings: CLEARINGS, clearingJitter: CLEARING_JITTER,',
      'annuli: SHRUB_ANNULI, annulusThreshold: 0.42,', 'scaleRange: [0.26, 0.68], variantWeights: [0.5, 0.3, 0.2], candidateFactor: 1000,',
      'halfSizeM: SHRUB_HALF_M, count: SHRUB_COUNT, annuli: SHRUB_ANNULI,',
      'nearTotal = parts[0].count + parts[1].count;', 'mainNearTotal = parts[0].count;', 'for (let i = 0; i < mainNearTotal; i++) {',
    ]) { expect(html, `页面缺 ${s}`).toContain(s); }
    // 灌木环带必须同时带留空圆（否则环带咬进别的空地圆内部 → 空地里长满矮树）：同一处 buildForestInstances 调用里两项并列
    const shrubCall = html.slice(html.indexOf('annuli: SHRUB_ANNULI'), html.indexOf('annuli: SHRUB_ANNULI') + 400);
    expect(shrubCall).toContain('clearings: CLEARINGS, clearingJitter: CLEARING_JITTER,');
    // 页面常量（直接从页面文本取，测试与页面不会各写一份而漂移）
    const num = (re: RegExp): number => { const m = html.match(re); if (!m) throw new Error(`页面缺 ${re}`); return Number(m[1]); };
    const shrubCount = num(/const SHRUB_COUNT = (\d+);/);
    const rMin = num(/rMin: c\.radiusM \* ([\d.]+), rMax:/);
    const rMax = num(/rMin: c\.radiusM \* [\d.]+, rMax: c\.radiusM \* ([\d.]+) \}/);
    const jitter = num(/const CLEARING_JITTER = ([\d.]+);/);
    const clearings = [...html.matchAll(/\{ eM: (-?[\d.]+), nM: (-?[\d.]+), radiusM: ([\d.]+) \}/g)].map((m) => ({ eM: Number(m[1]), nM: Number(m[2]), radiusM: Number(m[3]) }));
    expect(clearings.length).toBeGreaterThanOrEqual(2);
    expect(clearings.length).toBeLessThanOrEqual(FOREST_MAX_CLEARINGS);
    expect(rMin).toBeGreaterThan(0.95);
    expect(rMin).toBeLessThanOrEqual(1.0);                              // 幼林贴着空地外缘（站到高林墙前面）
    expect(rMax).toBeLessThan(1.0 + 1.5 * jitter);                      // 不超过毛边最远处 → 不钻进密林深处
    expect(jitter).toBeGreaterThan(0);
    expect(jitter).toBeLessThanOrEqual(0.3);
    // 页面同款参数实跑灌木环带：株数凑满、全部落在环带内、空地内部（0.95r）不长灌木、尺度在 0.26~0.68
    // （第 8 轮：幼林段用 SHRUB_HALF_M = 860 的小方区 + candidateFactor 1000 → 候选数从 700 万降到 ~150 万，布点 4.8 s → ~0.2 s）
    const shrub = buildForestInstances({
      lon0: 117.66, lat0: 27.70, seed: 7, halfSizeM: 860, count: shrubCount, heightAt: () => 50, treeRadiusM: 2,
      annuli: clearings.map((c) => ({ eM: c.eM, nM: c.nM, rMin: c.radiusM * rMin, rMax: c.radiusM * rMax })), annulusThreshold: 0.42,
      clearings, clearingJitter: jitter, scaleRange: [0.26, 0.68], variantWeights: [0.5, 0.3, 0.2], candidateFactor: 1000,
    });
    expect(shrub.count).toBe(shrubCount);
    let inRing = 0, inMeadow = 0;
    const { east, north } = shrub.anchor.enu;
    for (let i = 0; i < shrub.count; i++) {
      const p = readForestRecord(shrub, i).posRel;
      const e = (p[0] * east[0] + p[1] * east[1] + p[2] * east[2]) * 6378137;
      const n = (p[0] * north[0] + p[1] * north[1] + p[2] * north[2]) * 6378137;
      const s = readForestRecord(shrub, i).scale;
      expect(s).toBeGreaterThanOrEqual(0.26 - 1e-3);
      expect(s).toBeLessThanOrEqual(0.68 + 1e-3);
      let ring = false;
      for (const c of clearings) {
        const d = Math.hypot(e - c.eM, n - c.nM);
        if (d < c.radiusM * 0.95) inMeadow++;
        if (d >= c.radiusM * rMin && d <= c.radiusM * rMax) ring = true;
      }
      if (ring) inRing++;
    }
    expect(inRing).toBe(shrub.count);
    expect(inMeadow).toBe(0);
    expect(shrubCount).toBeGreaterThan(1000);                           // 成带成丛，不是零星几棵
    expect(shrubCount).toBeLessThan(1200000 * 0.01);                    // 占近景株数 < 1%（株数口径：近景仍是下拉框的数）
  });

  it('第 8 轮接线：径向尺度渐变远景环（近景尺度起步 → 外沿放大、环间连续、株数口径不变）；俯瞰档门限改由每帧相机离地高度驱动', () => {
    const html = readPage();
    const scene = readText('src/effect/ForestScene.ts');
    const pass = readText('src/scene/passes/VegetationPass.ts');
    // ① 相机 AGL 通路：页面每帧 refreshCameraAgl()（preRender）→ forest.cameraAglM → VegetationPass 写 groundParams.y → WGSL aerK
    for (const s of [
      'function refreshCameraAgl() {', 'forest.cameraAglM = u - terrainHeight(e, n);', 'refreshCameraAgl();                         // 每帧：相机离地高度',
      'const anchorNorm = enuToEcefNormalized(ANCHOR.lon, ANCHOR.lat, 0, 0, 0);',
    ]) { expect(html, `页面缺 ${s}`).toContain(s); }
    expect(scene).toContain('cameraAglM = Number.NaN;');
    const camAglLine = 'const camAgl = Number.isFinite(forest.cameraAglM) ? Math.max(0, forest.cameraAglM) : 0;';
    expect(pass).toContain(camAglLine);
    expect(pass).toContain("put('groundParams', linear ? lRefLin : Math.pow(lRefLin, 1 / 2.2), camAgl, 0, 0);");
    expect(FOREST_UNIFORM_OFFSETS.groundParams % 16).toBe(0);            // groundParams 是 16 B 对齐的 vec4：y 分量在 +4 B
    expect(FOREST_UNIFORM_OFFSETS.groundParams + 16).toBeLessThanOrEqual(FOREST_UNIFORM_BYTES);
    expect(FOREST_UNIFORM_BYTES).toBe(752);                               // 布局不变（复用原本未用的 groundParams.y）
    // ② 页面远景环配置（直接从页面文本解析）：环 A 从近景量级尺度起步 → 环 B 接着放大到尺度上限；两环首尾相接；合计株数比不变
    type Ring = { name: string; innerM: number; outerM: number; from: number; to: number; ratio: number };
    const rings: Ring[] = [...html.matchAll(/\{ name: '([AB])', innerM: (\d+), outerM: (\d+), ramp: \{ from: ([\d.]+), to: ([\d.]+) \}, ratio: ([\d.]+)/g)]
      .map((m) => ({ name: m[1], innerM: Number(m[2]), outerM: Number(m[3]), from: Number(m[4]), to: Number(m[5]), ratio: Number(m[6]) }));
    expect(rings.map((r) => r.name)).toEqual(['A', 'B']);
    const [ra, rb] = rings;
    expect(ra.from).toBeGreaterThanOrEqual(FOREST_SCALE_MIN);
    expect(ra.from).toBeLessThanOrEqual(FOREST_SCALE_MAX);                // 内孔边缘的环树与近景同量级（0.65~1.5×）→ 交界无尺度台阶
    expect(ra.to).toBeGreaterThan(ra.from * 2);
    expect(rb.from).toBe(ra.to);                                          // A 外沿 = B 内沿：同一尺度接续
    expect(rb.to).toBeLessThanOrEqual(FOREST_SCALE_LIMIT);               // 记录里 16 位量化的尺度上限
    expect(ra.ratio + rb.ratio).toBeCloseTo(0.74, 10);                    // 远景环总株数仍是近景的 0.74×（888,000）
    expect(ra.innerM).toBeLessThan(1950);                                 // 内孔略小于近景方区 → 20 m 重叠防缝
    expect(rb.innerM).toBeLessThan(ra.outerM);
    expect(rb.outerM).toBe(5600);                                         // 盖过环抱山脊脊线（5.1 km）到背坡
    // ③ 用页面同款环 A 参数实跑（小规模）：尺度从 from 起步沿切比雪夫坐标渐增到 to，全部 ≤ 上限，内沿量级与近景衔接
    const ringA = buildForestInstances({
      lon0: 117.66, lat0: 27.70, seed: 7, halfSizeM: ra.outerM, innerSizeM: ra.innerM, densityThreshold: 0, treeRadiusM: 4, heightAt: () => 50,
      scaleRamp: { fromM: ra.innerM, toM: ra.outerM, from: ra.from, to: ra.to }, candidateFactor: 5.6, count: 3000,
    });
    expect(ringA.count).toBe(3000);
    let sIn = 0, nIn = 0, sOut = 0, nOut = 0, sMax = 0;
    {
      const { east, north } = ringA.anchor.enu;
      for (let i = 0; i < ringA.count; i++) {
        const v = readForestRecord(ringA, i);
        const e = (v.posRel[0] * east[0] + v.posRel[1] * east[1] + v.posRel[2] * east[2]) * 6378137;
        const n = (v.posRel[0] * north[0] + v.posRel[1] * north[1] + v.posRel[2] * north[2]) * 6378137;
        const c = Math.max(Math.abs(e), Math.abs(n));
        expect(c).toBeGreaterThanOrEqual(ra.innerM - 1e-6);
        expect(c).toBeLessThanOrEqual(ra.outerM + 1e-6);
        sMax = Math.max(sMax, v.scale);
        if (c < ra.innerM + 200) { sIn += v.scale; nIn++; }
        if (c > ra.outerM - 200) { sOut += v.scale; nOut++; }
      }
    }
    expect(nIn).toBeGreaterThan(30);
    expect(nOut).toBeGreaterThan(10);
    expect(sIn / nIn).toBeGreaterThan(ra.from * 0.95);
    expect(sIn / nIn).toBeLessThan(ra.from * 1.6);                        // 内沿均值 ≈ from（含 ±14% 抖动与渐变）
    expect(sOut / nOut).toBeGreaterThan(ra.to * 0.8);
    expect(sMax).toBeLessThanOrEqual(FOREST_SCALE_LIMIT + 1e-3);
    // ④ 着色连续性的另一半：环 A 起步尺度 < SHADOW_MAX_SCALE(1.6) → 靠近交界的环树落不落影 / 近景带判定与近景同口径；
    //    页面注释与源码都不再出现旧的固定尺度环配置
    expect(ra.from).toBeLessThan(FOREST_NEAR_MAX_SCALE);
    expect(html).not.toContain('scale: [1.8, 2.5]');
    expect(html).not.toContain('scaleRange: ring.scale');
  });

  it('第 9 轮约定：掠射角真实足迹（屏幕导数、一致控制流）驱动各层淡出；极坐标紧凑团块 + 世界大色斑；非掠射路径不变', () => {
    const src = readText('src/shaders/ForestMarchShader.ts');
    const out = FOREST_MARCH_WGSL;
    // ① 掠射判定门限：aniso = 沿视线足迹 / 横向足迹 = 1 / sin(视线与地面的夹角)。平地上与第 8 轮的 sinDep 0.10 / 0.045 等价
    //    （眼高 1.7 m 约 17 m 起算、38 m 算满 → 近处地面 grazing = 0，近处观感不变）
    expect(FOREST_FLOOR_GRAZE_ANISO0).toBe(10);
    expect(FOREST_FLOOR_GRAZE_ANISO1).toBe(22);
    const sm = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const graze = (aniso: number): number => sm(FOREST_FLOOR_GRAZE_ANISO0, FOREST_FLOOR_GRAZE_ANISO1, aniso);
    expect(graze(1 / 0.1)).toBe(0);                                         // 夹角 5.7° → 0（与第 8 轮 sinDep 0.10 同）
    expect(graze(1 / 0.045)).toBeCloseTo(1, 12);                            // 夹角 2.6° → 1（与 sinDep 0.045 同）
    expect(graze(1.0)).toBe(0);                                             // 正对地面看 → 不算掠射
    let prevG = 0;
    for (const a of [5, 8, 10, 12, 14, 16, 18, 20, 22, 30, 60]) { const g = graze(a); expect(g).toBeGreaterThanOrEqual(prevG); expect(g).toBeLessThanOrEqual(1); prevG = g; }
    // ② 源码内插 + 运行时 WGSL：只改一侧即红
    for (const s of ['const GRAZE_A0 : f32 = ${FOREST_FLOOR_GRAZE_ANISO0};', 'const GRAZE_A1 : f32 = ${FOREST_FLOOR_GRAZE_ANISO1};']) expect(src).toContain(s);
    for (const s of ['const GRAZE_A0 : f32 = 10;', 'const GRAZE_A1 : f32 = 22;']) expect(out).toContain(s);
    // ③ fs_floorComposite 体内：导数量出的真实足迹、掠射判定、各层淡出、极坐标团块、世界大色斑、色板；旧写法（enIso / 直角坐标 / footM 淡出）不得回归
    const body = out.slice(out.indexOf('fn fs_floorComposite('), out.indexOf('fn fs_floorBlit('));
    expect(body.length).toBeGreaterThan(2000);
    const at = (s: string): number => { const i = body.indexOf(s); expect(i, `fs_floorComposite 缺 ${s}`).toBeGreaterThanOrEqual(0); return i; };
    const dpdxAt = at('let stepX = dpdx(pRel * EARTH_RADIUS);');
    const dpdyAt = at('let stepY = dpdy(pRel * EARTH_RADIUS);');
    // 导数内建只能在一致控制流里调用 → 两个导数都必须排在函数体第一处提前返回（天空像素）之前
    const firstReturn = body.indexOf('return ');
    expect(firstReturn).toBeGreaterThan(dpdxAt);
    expect(firstReturn).toBeGreaterThan(dpdyAt);
    for (const s of [
      'let latPx = max(length(stepX), 1e-6);',
      'let footT = clamp(length(stepY), latPx, 1.0e4);',
      'let grazing = smoothstep(GRAZE_A0, GRAZE_A1, footT / latPx);',
      'let footFade = mix(footOld, footT, grazing);',
      'let wP48 = detailWeight(footT / 48.0);',
      'let wP24 = detailWeight(footT / 24.0);',
      'let wP9 = detailWeight(footT / 9.0);',
      'let rise = -dot(stepY, fu.enuU.xyz);',
      'let pc = vec2<f32>(atan2(dot(toPx, side), dot(toPx, fwd)), log(hq + sqrt(1.0 + hq * hq))) / fu.atlas.w;',
      '+ (valueNoise2(pc / 8.0 + vec2<f32>(7.1, 61.3)) - 0.5) * 0.24 * (1.0 - smoothstep(55.0, 125.0, dist))) * grazing;',
      '+ (valueNoise2(en / 9.0 + vec2<f32>(53.3, 21.9)) - 0.5) * 0.16 * wP9) * grazing;',
      'let palN = mix(valueNoise2(en / max(1.37, footFade * 3.0) + vec2<f32>(3.1, 9.7)), mix(0.5, valueNoise2(en / 9.0 + vec2<f32>(53.3, 21.9)), wP9), grazing);',
      'mul = 1.0 + (mul - 1.0) * (1.0 + 0.15 * grazing) + isoLf;',
      'gMul = 1.0 + (gMul - 1.0) * (1.0 + 0.25 * grazing) + isoLf;',
      'gp = mix(gp, FLOOR_PATH * FLOOR_EXPOSURE * (1.0 + (nS2 - 0.5) * 0.36 * wS2), pathW);',
    ]) at(s);
    const code = body.replace(/\/\/[^\n]*/g, '');                          // 去掉 WGSL 行注释：旧写法的名字只允许留在注释里
    for (const bad of ['enIso', 'hDir', 'mix(footOld, footM, grazing)', 'isoC = vec2<f32>(dot(toPx, side)', '1.0 - smoothstep(0.045, 0.10, cosA)']) {
      expect(code, `fs_floorComposite 不应再有旧写法 ${bad}`).not.toContain(bad);
    }
    // ④ 数值不变量（平视平地：眼高 H、焦距 f 像素）：极坐标足迹坐标 (az, asinh(Hc/sc)) 里，屏幕「向下一行」与「向右一像素」的
    //    步长之比 = r / √(r² + H²) → 掠射区（r ≥ 17 m）0.995~1：两个方向同一足迹 → 噪声在屏幕上各向同性、不会只剩一个方向的细节。
    //    对照第 8 轮的直角坐标 (ℓ = x, Q)：离轴 30° 的列上一行让 ℓ 走 sinψ·Δr（Δr = r²/(H·f)），是横向步长的 ≥ 5 倍（r ≥ 17 m）
    //    → 噪声坐标沿列斜穿格子，屏幕上成细密竖条（第 5 轮检查的竖纹回归）。
    const H = 1.7, f = 1108, psi = Math.PI / 6;
    for (const r of [17, 25, 40, 80, 150, 300]) {
      const rowOverPx = r / Math.hypot(r, H);
      expect(rowOverPx).toBeGreaterThan(0.99);
      expect(rowOverPx).toBeLessThan(1.001);
      const ratioCart = (Math.sin(psi) * (r * r) / (H * f)) / ((r * Math.cos(psi)) / f);   // Δℓ(行) / Δℓ(像素)
      expect(ratioCart).toBeGreaterThan(5);
    }
  });
});
