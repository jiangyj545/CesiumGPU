// 136 页（3D 高斯泼溅）静态守卫：页面存在、已登记、接口齐全，且写死的放大倍数与入库样例自洽。
import { describe, expect, it } from 'vitest';
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）：
// node:fs / node:path / __dirname 由 vitest 的 node 环境在运行时提供，这里只放过类型解析。
import { readFileSync, statSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';
import { decodeSplatBuffer } from '../../src/splats/SplatLoader';

declare const __dirname: string;

/**
 * 136 页是 3D 高斯泼溅（波 3）第一个用户可见的页面，也是行为验收脚本（Task 20）的驱动对象。
 * 本文件守三件「画面看着没事、坏了却没人报错」的事：
 *  1. 目录登记：config.js 是普通脚本（不在 tsc 里），文件名写错 / 登错分类，门户里点不开或找不到，
 *     页面本身照样能跑；
 *  2. 驱动接口：?taa=1 / ?hdr=1 / ?tm=none / ?hidden=1 四个 URL 参数与 window.__splat 是验收脚本的
 *     入口（A3 的基线就是 ?hidden=1 的抓帧），重构时漏掉或改名，人眼看页面发现不了；
 *  3. 摆放：样例 scarf_v3.spz 是 RUB（y 向上）坐标系，必须像 glTF 一样左乘 fromRotationX(90°) 接到
 *     ENU（z 向上）——少了它模型「趴着」，引擎测试管不到页面；scale 是按样例 boundsRadius 手算后
 *     写死的数（目标：包围球直径约 30 m），资产一旦更换而数没跟着改，画面尺寸就悄悄不对。
 */

const ROOT = join(__dirname, '../..');
const PAGE = '136_gaussianSplatting.html';
const ITEM_NAME = '3D 高斯泼溅（Radix 管线移植）';
const CATEGORY = '三维模型';
const ASSET_REL = 'public/data/splats/scarf_v3.spz';
const ASSET_BYTES = 5228213;

interface CatalogItem {
  name: string;
  fileName: string;
}

interface CatalogCategory {
  name: string;
  items: CatalogItem[];
}

function readPage(): string {
  return readFileSync(join(ROOT, 'public/examples', PAGE), 'utf8');
}

/** 把 config.js 当数据求值：它只做一件事——给 window.EXAMPLES_CONFIG 赋一棵分类树
 *  （脚本里的 `window` 就是这里传进去的对象）。 */
function loadCatalog(): CatalogCategory[] {
  const fakeWindow: { EXAMPLES_CONFIG?: { categories: CatalogCategory[] } } = {};
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是门户目录脚本本身
  new Function('window', readFileSync(join(ROOT, 'public/examples/config.js'), 'utf8'))(fakeWindow);
  const config = fakeWindow.EXAMPLES_CONFIG;
  if (!config) throw new Error('config.js 没有给 window.EXAMPLES_CONFIG 赋值');
  return config.categories;
}

describe('136_gaussianSplatting 示例页', () => {
  it('示例页存在、已登记、加载入库资产、置 __DEMO_OK', () => {
    const html = readPage();
    expect(html).toContain('SplatModel.fromUrlAsync');
    expect(html).toContain('/data/splats/scarf_v3.spz');
    expect(html).toContain('__DEMO_OK');
    expect(readFileSync(join(ROOT, 'public/examples/config.js'), 'utf8')).toContain(PAGE);
    expect(statSync(join(ROOT, 'public/data/splats/scarf_v3.spz')).size).toBe(ASSET_BYTES);
  });

  it(`config.js 里登记在「${CATEGORY}」分类中，且全目录只登记一次`, () => {
    const categories = loadCatalog();
    const category = categories.find((c) => c.name === CATEGORY);
    expect(category, `config.js 里没有「${CATEGORY}」分类`).toBeDefined();
    if (!category) return;
    // 2026-12-18 起分类末尾追加了 138_pbrMaterials.html，136 不再是最后一项：只要求在本分类内登记一次
    expect(category.items).toContainEqual({ name: ITEM_NAME, fileName: PAGE });
    const registrations = categories.flatMap((c) => c.items).filter((item) => item.fileName === PAGE);
    expect(registrations).toHaveLength(1);
  });

  it('验收脚本的驱动接口齐全：四个 URL 参数 + window.__splat', () => {
    const html = readPage();
    for (const key of ['taa', 'hdr', 'tm', 'hidden']) {
      expect(html, `页面没有读取 ?${key}= 参数`).toContain(`params.get('${key}')`);
    }
    expect(html).toMatch(/scene\.taa\.enabled\s*=\s*true/);
    expect(html).toMatch(/scene\.postProcess\.enabled\s*=\s*true/);
    expect(html).toMatch(/scene\.postProcess\.toneMapping\s*=\s*'none'/);
    // ?hidden=1：模型不可见。只认「构造时取反（show: !flags.hidden）」或「加载后赋 false」两种写法——
    // show: hidden 是把逻辑写反了，不收
    expect(html).toMatch(/show:\s*!(?:\w+\.)*hidden|\.show\s*=\s*false/);
    expect(html).toContain('window.__splat = model');
  });

  it('RUB（y 向上）样例做 y-up 修正：模型矩阵 = ENU × 局部修正（含 fromRotationX(90°)）', () => {
    const html = readPage();
    expect(html).toMatch(/Matrix4\.fromRotationX\(Math\.PI \/ 2\)/);
    // 局部修正必须乘在 ENU 的右侧（模型矩阵整体是「ENU × 局部」），否则朝向/位置全错
    expect(html).toMatch(/modelMatrix:\s*engine\.Matrix4\.multiply\(\s*enu,/);
    expect(html).toContain('engine.Transforms.eastNorthUpToFixedFrame');
  });

  it('写死的放大倍数与入库样例的包围球自洽：直径约 30 m', async () => {
    const html = readPage();
    const m = /scale:\s*([0-9.]+)\s*\/\s*engine\.Camera\.EARTH_SCALE/.exec(html);
    expect(m, '页面里找不到「scale: <米/数据单位> / engine.Camera.EARTH_SCALE」').not.toBeNull();
    if (!m) return;
    // scale 的单位是「归一化 ECEF / 数据单位」=（米 / 数据单位）÷ EARTH_SCALE：直径（米）= 包围球半径
    // （数据单位）× 括号前的「米 / 数据单位」× 2
    const bytes = new Uint8Array(readFileSync(join(ROOT, ASSET_REL)));
    const data = await decodeSplatBuffer(bytes.buffer, { url: ASSET_REL });
    const diameterM = 2 * data.boundsRadius * Number(m[1]);
    expect(diameterM).toBeGreaterThan(29);
    expect(diameterM).toBeLessThan(31);
  });
});
