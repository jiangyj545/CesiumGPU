import { describe, expect, it } from 'vitest';
import {
  MIN_SPLIT_MESH_VERTICES,
  shouldSplitTerrainSegments,
} from '../../src/scene/Globe';

/**
 * 18 页河弯三角撕裂回归闸门（2026-11-08 根因修复）。
 *
 * 症状：默认视角右下角河弯区 4-5 个大暗三角。根因链：GDAL 对平坦河面区
 * 的瓦片坍缩到 4~6 个角点（z12 湖北 6659/2749 等实测 vcount 4/6），这些
 * 瓦片恰跨 mercator 行界 → 第十案拆段激活 → 每段按段矩形 refMerc 归一
 * UV，跨全瓦片的巨型三角形远角 UV 越界被钳到 0/1 → 影像拖影成大暗楔。
 *
 * 修复：真顶点数（skirtVertexStart 之前，裙边副本除外）< 8 的坍缩瓦片不
 * 拆段、走整块路径（整块 refMerc 覆盖全瓦片，18 页复验撕裂消失）；密集
 * 瓦片拆段行为不变。
 */
describe('shouldSplitTerrainSegments（稀疏坍缩瓦片不拆段闸门）', () => {
  it('4 顶点坍缩瓦片（+裙边副本共 8）不拆段', () => {
    const mesh = {
      skirtVertexStart: 4,
      positions: new Float32Array(8 * 3),
    };
    expect(shouldSplitTerrainSegments(mesh)).toBe(false);
  });

  it('6 顶点坍缩瓦片（+裙边副本共 12）不拆段', () => {
    const mesh = {
      skirtVertexStart: 6,
      positions: new Float32Array(12 * 3),
    };
    expect(shouldSplitTerrainSegments(mesh)).toBe(false);
  });

  it('密集瓦片（≥8 真顶点）拆段', () => {
    const mesh = {
      skirtVertexStart: 19,
      positions: new Float32Array(30 * 3),
    };
    expect(shouldSplitTerrainSegments(mesh)).toBe(true);
  });

  it('阈值常量为 8（7 顶点排除、8 顶点通过）', () => {
    expect(MIN_SPLIT_MESH_VERTICES).toBe(8);
    expect(shouldSplitTerrainSegments({
      skirtVertexStart: 7,
      positions: new Float32Array(14 * 3),
    })).toBe(false);
    expect(shouldSplitTerrainSegments({
      skirtVertexStart: 8,
      positions: new Float32Array(16 * 3),
    })).toBe(true);
  });
});
