import { describe, expect, it } from 'vitest';
import {
  aggregateProfile, frameMetricSummary, mergeSegmentMeta, normalizeProfileUrl, percentileSummary,
  segmentTable, spikeBreakdown, splitSpikes,
} from '../../scripts/bench/lib/diag.mjs';
import { buildPagePath, parseDiagArgs } from '../../scripts/bench/diag.mjs';

/**
 * 逐帧归因工具纯函数单测：尖峰切分 / p95 / profile self·inclusive 聚合 / 缺字段容错 / CLI 与页面 URL。
 * 不启动浏览器与 vite（真机采集由主会话跑 scripts/bench/diag.mjs）。
 */
describe('bench/lib/diag：p95 与尖峰切分', () => {
  it('percentileSummary 用 nearest-rank（p50/p95/p99）并过滤坏样本；splitSpikes 按 ≥p95 切分', () => {
    // 20 帧 render=1..20 + 1 个 NaN 帧：finite 20 个 → p50=ceil(10)=10，p95=ceil(19)=19，p99=ceil(19.8)=20
    const frames = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20].map((v, i) => ({
      i, render: v, rafInterval: 8, preRender: 0.1, longTaskMs: 0, segments: {},
    }));
    frames.push({ i: 20, render: Number.NaN, segments: {} });
    const m = percentileSummary(frames.map((f) => f.render));
    expect(m.samples).toBe(20);
    expect(m.p50Ms).toBe(10);
    expect(m.p95Ms).toBe(19); // ceil(0.95 × 20) = 19 → 第 19 个 = 19
    expect(m.p99Ms).toBe(20);
    expect(m.maxMs).toBe(20);
    expect(percentileSummary([])).toEqual({ samples: 0, minMs: null, p50Ms: null, p95Ms: null, p99Ms: null, maxMs: null, meanMs: null });

    const split = splitSpikes(frames, { metric: 'render' });
    expect(split.ok).toBe(true);
    expect(split.thresholdMs).toBe(19);
    expect(split.spikeIndices).toEqual([18, 19]); // ≥19：值 19 与 20；NaN 帧不进任何组
    expect(split.normalIndices.length).toBe(18);
    expect(split.comparable).toBe(true);
    // 红-proof 变异点：把 `v >= threshold` 改成 `>` → spikeCount 2→1（19 被漏掉）变红；
    // 把 stats.mjs percentile 的 ceil 改成 floor → p95=18、spikeCount=3 变红。

    // 全等样本：p95 == 全部取值 → 全 spike、normal 空 → comparable=false（如实标注不可比）
    const flat = splitSpikes([{ render: 2 }, { render: 2 }, { render: 2 }]);
    expect(flat.thresholdMs).toBe(2);
    expect(flat.spikeCount).toBe(3);
    expect(flat.normalCount).toBe(0);
    expect(flat.comparable).toBe(false);
  });

  it('spikeBreakdown：放大段按 Δ 降序；缺段按 0、帧级缺失指标不参与中位', () => {
    const frames = [];
    for (let i = 1; i <= 20; i++) {
      const spike = i >= 19;
      frames.push({
        i: i - 1, render: i, preRender: 0.2, rafInterval: spike ? 9 : 8, longTaskMs: 0,
        segments: {
          'globe.update': spike ? 5 : 0.5,
          'pass.gbuffer.execute': 1,
          // 只在正常帧出现（spike 帧缺失 → 按 0 计，spikeMedian 应为 0 而不是 null）
          ...(spike ? {} : { 'imagery.renderLayer.update': 0.25 }),
        },
      });
    }
    const sp = spikeBreakdown(frames, { metric: 'render' });
    expect(sp.thresholdMs).toBe(19);
    expect(sp.spikeCount).toBe(2);
    // 帧级指标 render 也在行内：spike 中位 19.5 vs normal 中位 9.5 → Δ 10 排第一
    expect(sp.rows[0].name).toBe('render');
    expect(sp.rows[0].spikeMedianMs).toBe(19.5);
    expect(sp.rows[0].normalMedianMs).toBe(9.5);
    expect(sp.rows[0].deltaMs).toBe(10);
    // 分段中排第一的是 globe.update：spike 中位 5 vs 0.5 → Δ 4.5、10 倍
    const topSeg = sp.rows.find((r) => !r.isFrameMetric);
    expect(topSeg.name).toBe('globe.update');
    expect(topSeg.normalMedianMs).toBe(0.5);
    expect(topSeg.spikeMedianMs).toBe(5);
    expect(topSeg.deltaMs).toBe(4.5);
    expect(topSeg.ratio).toBe(10);
    expect(topSeg.deltaPct).toBe(900);
    const img = sp.rows.find((r) => r.name === 'imagery.renderLayer.update');
    expect(img.spikeMedianMs).toBe(0);
    expect(img.normalMedianMs).toBe(0.25);
    const raf = sp.rows.find((r) => r.name === 'rafInterval' && r.isFrameMetric === true);
    expect(raf.spikeMedianMs).toBe(9);
    expect(raf.normalMedianMs).toBe(8);
    // 红-proof 变异点：排序改为升序 → rows[0] 不再是 globe.update 变红；
    // segValue 缺失分支改成 NaN → img.spikeMedianMs 变 null 变红。
  });
});

describe('bench/lib/diag：CPU Profile 聚合', () => {
  const REPO_ROOT = 'D:/work/CesiumGPU';
  const SCENE_URL = 'http://127.0.0.1:5600/@fs/D:/work/CesiumGPU/src/scene/Scene.ts?t=1';
  const LIGHT_URL = 'http://127.0.0.1:5600/@fs/D:/work/CesiumGPU/src/scene/passes/LightingPass.ts?t=2';
  function makeProfile(renderFn = 'render') {
    // 树：root(1) → render(2) → [encode(3) → lighting(5), globe(4), GC(6)]
    const nodes = [
      { id: 1, callFrame: { functionName: '(root)', url: '', lineNumber: -1, columnNumber: -1 }, children: [2] },
      { id: 2, callFrame: { functionName: renderFn, url: SCENE_URL, lineNumber: 985, columnNumber: 2 }, children: [3, 4, 6] },
      { id: 3, callFrame: { functionName: '_encodeRenderPasses', url: SCENE_URL, lineNumber: 1566, columnNumber: 2 }, children: [5] },
      { id: 4, callFrame: { functionName: 'globeUpdate', url: SCENE_URL, lineNumber: 741, columnNumber: 2 }, children: [] },
      { id: 5, callFrame: { functionName: 'execute', url: LIGHT_URL, lineNumber: 711, columnNumber: 2 }, children: [] },
      { id: 6, callFrame: { functionName: '(garbage collector)', url: '', lineNumber: -1, columnNumber: -1 }, children: [] },
    ];
    // timeDeltas(µs) 依次归属 samples 指向的 node：1→50, 2→100, 3→200, 5→300, 4→400, 6→500
    return { startTime: 1000, endTime: 1155000, nodes, samples: [1, 2, 3, 5, 4, 6], timeDeltas: [50, 100, 200, 300, 400, 500] };
  }

  it('self = 采样 delta 之和；inclusive 沿 parent 链累加；Scene.render 子树与 GC 占比', () => {
    const agg = aggregateProfile(makeProfile(), { repoRoot: REPO_ROOT });
    expect(agg.ok).toBe(true);
    expect(agg.totalMs).toBe(1.55);
    expect(agg.durationMs).toBe(1154);
    // self：globeUpdate 0.4 > execute(lighting) 0.3 > _encodeRenderPasses 0.2 > render 0.1；(root)/(GC) 是伪帧不进 selfTop
    expect(agg.selfTop.map((e) => e.functionName)).toEqual(['globeUpdate', 'execute', '_encodeRenderPasses', 'render']);
    const globe = agg.selfTop.find((e) => e.functionName === 'globeUpdate');
    expect(globe.url).toBe('src/scene/Scene.ts');
    expect(globe.line).toBe(742); // 0-based 741 → 1-based 742
    expect(globe.selfMs).toBe(0.4);
    expect(globe.selfPct).toBeCloseTo((0.4 / 1.55) * 100, 1);
    // render 子树：render = self 0.1 + encode(0.2+0.3) + globe 0.4 + GC 0.5 = 1.5
    expect(agg.renderChain.found).toBe(true);
    expect(agg.renderChain.totalMs).toBe(1.5);
    const incl = Object.fromEntries(agg.renderChain.inclusiveTop.map((e) => [e.functionName, e]));
    expect(incl.render.inclusiveMs).toBe(1.5);
    expect(incl._encodeRenderPasses.inclusiveMs).toBe(0.5); // 自身 0.2 + 子 lighting 0.3
    expect(incl.execute.inclusiveMs).toBe(0.3);
    expect(incl.execute.pctOfRender).toBeCloseTo(20, 1);
    // (garbage collector) 是伪帧：进 special，不进 selfTop / renderChain
    expect(agg.gcMs).toBe(0.5);
    expect(agg.gcPct).toBeCloseTo(32.26, 1);
    expect(agg.renderChain.inclusiveTop.some((e) => e.functionName === '(garbage collector)')).toBe(false);
    // 页面把 scene.render bind 过：V8 报 `bound render` 也要认作调用链根
    const bound = aggregateProfile(makeProfile('bound render'), { repoRoot: REPO_ROOT });
    expect(bound.renderChain.found).toBe(true);
    expect(bound.renderChain.totalMs).toBe(1.5);
    // 红-proof 变异点：inclusive 父链累加只走一跳 → _encodeRenderPasses.inclusiveMs 变 0.2 变红；
    // isRenderRootNode 去掉 `bound render` 分支 → bound.renderChain.found 变 false 变红；
    // 把 GC 归入 agg（不去 special）→ gcPct 变 0 / inclusiveTop 混入 GC 变红。
  });

  it('normalizeProfileUrl 与缺字段容错（坏输入不抛）', () => {
    expect(normalizeProfileUrl('http://127.0.0.1:5600/@fs/D:/work/CesiumGPU/src/scene/Scene.ts?t=123', { repoRoot: 'D:\\work\\CesiumGPU' })).toBe('src/scene/Scene.ts');
    expect(normalizeProfileUrl('http://127.0.0.1:5600/src/core/Viewer.ts?v=abc')).toBe('src/core/Viewer.ts');
    expect(normalizeProfileUrl('http://127.0.0.1:5600/node_modules/.vite/deps/x.js?v=1')).toBe('node_modules/.vite/deps/x.js');
    expect(normalizeProfileUrl('')).toBe('');
    expect(normalizeProfileUrl('chrome-extension://abc/x.js')).toBe('chrome-extension://abc/x.js');
    // 红-proof 变异点：去掉 `?` 截断 → 第一条带 `?t=123` 的期望变红；去掉 /@fs/ 处理 → 第一条保留绝对路径变红。

    expect(aggregateProfile(null).ok).toBe(false);
    expect(aggregateProfile({}).error).toMatch(/nodes/);
    const empty = aggregateProfile({ nodes: [], samples: [], timeDeltas: [] });
    expect(empty.ok).toBe(true);
    expect(empty.totalMs).toBe(0);
    expect(empty.selfTop).toEqual([]);
    expect(empty.renderChain.found).toBe(false);
    // samples 长于 timeDeltas + 指向未知 node：不抛，按短的算并记 truncatedSamples
    const ragged = aggregateProfile({
      nodes: [{ id: 1, callFrame: { functionName: 'f', url: 'http://x/src/a.ts', lineNumber: 0 }, children: [] }],
      samples: [1, 1, 999], timeDeltas: [3000, 1000],
    });
    expect(ragged.ok).toBe(true);
    expect(ragged.truncatedSamples).toBe(1);
    expect(ragged.totalMs).toBe(4);
    expect(ragged.selfTop[0].selfMs).toBe(4);
    expect(splitSpikes([]).ok).toBe(false);
    expect(splitSpikes([], { metric: 'render' }).thresholdMs).toBeNull();
    expect(segmentTable([null, {}, { segments: null }])).toEqual([]);
    expect(spikeBreakdown([]).comparable).toBe(false);
    expect(frameMetricSummary([]).render.samples).toBe(0);
    // 红-proof 变异点：aggregateProfile 去掉 `!Array.isArray` 守卫 → `{}` 分支抛 TypeError 变红；
    // 去掉 Math.min(samples, timeDeltas) → ragged 测试越界读 NaN 或抛错变红。
  });
});

describe('bench/diag：CLI 参数、页面 URL 与分段元信息合并', () => {
  it('parseDiagArgs 缺省/覆写/非法值；buildPagePath 复刻场景参数；mergeSegmentMeta 合并 path/calls', () => {
    const d = parseDiagArgs([]);
    expect(d.scenes).toEqual(['points-1m', 'terrain-imagery']);
    expect(d.frames).toBe(600);
    expect(d.warmup).toBe(120);
    expect(d.repeat).toBe(1);
    expect(d.profile).toBe(false);
    expect(d.out).toBe('.omc/tmp/perf-diag');
    const c = parseDiagArgs(['--scene', 'points-1m', '--frames=30', '--warmup', '5', '--profile', '--gpu-stride', '1']);
    expect(c.scenes).toEqual(['points-1m']);
    expect(c.frames).toBe(30);
    expect(c.gpuStride).toBe(1);
    expect(c.profile).toBe(true);
    expect(c.gating).toBeNull();
    expect(() => parseDiagArgs(['--scene', 'nope'])).toThrow(/未知场景/);
    expect(() => parseDiagArgs(['--frames', '0'])).toThrow();
    expect(() => parseDiagArgs(['--bogus'])).toThrow();
    // --gating：只接受 0 / 1；缺省 null（不追加查询参数 = 页面缺省开启）
    expect(parseDiagArgs(['--gating', '0']).gating).toBe(false);
    expect(parseDiagArgs(['--gating=1']).gating).toBe(true);
    expect(() => parseDiagArgs(['--gating', '2'])).toThrow(/只接受 0 或 1/);
    expect(() => parseDiagArgs(['--gating', 'yes'])).toThrow(/只接受 0 或 1/);
    // 红-proof 变异点：--gating 不校验取值（'2' 被接受为 true）→ 上面两条 toThrow 变红；
    // 缺省项写成 true/false 而非 null → `c.gating` toBeNull 变红（会把默认 gating 参数写进 URL）。
    // 红-proof 变异点：把 --frames 的 min 改成 0 → `--frames 0` 不抛变红；去掉未知场景校验 → 'nope' 不抛变红。

    const pts = buildPagePath({ pageUrl: '/points-1m.html', camera: '1,2,3,0,-90', fixture: '/fixtures/points-1m/tileset.json', gpuStride: 4 }, { warmup: 120, frames: 600 }, {});
    const ptsQs = new URLSearchParams(pts.split('?')[1]);
    expect(ptsQs.get('gpuStride')).toBe('4');
    expect(ptsQs.get('fixture')).toBe('/fixtures/points-1m/tileset.json');
    expect(ptsQs.get('warmup')).toBe('120');
    expect(ptsQs.get('engineUrl')).toMatch(/^\/@fs\/.*\/src\/index\.ts$/);
    const terr = buildPagePath({ pageUrl: '/terrain-imagery.html', camera: '-107,24.1007,7500,0,-4.29', terrainLevel: 12, settleMs: 2000, image: '/images/world.jpg' }, { warmup: 120, frames: 600 }, {});
    const terrQs = new URLSearchParams(terr.split('?')[1]);
    expect(terrQs.get('terrainLevel')).toBe('12');
    expect(terrQs.get('settleMs')).toBe('2000');
    expect(terrQs.has('gpuStride')).toBe(false);
    // 红-proof 变异点：buildPagePath 漏写 gpuStride → ptsQs.get 为 null 变红；无条件写 gpuStride → terrain 的 has 变 true 变红。
    // --gating：缺省（null / 未给）不写进 URL；给了 0 / 1 才写，且与场景无关（两个场景都写）
    expect(ptsQs.has('gating')).toBe(false);
    expect(terrQs.has('gating')).toBe(false);
    const ptsNoG = new URLSearchParams(buildPagePath({ pageUrl: '/points-1m.html', camera: '1,2,3,0,-90', fixture: '/fixtures/points-1m/tileset.json', gpuStride: 4 }, { warmup: 120, frames: 600 }, { gating: false }).split('?')[1]);
    expect(ptsNoG.get('gating')).toBe('0');
    const terrOn = new URLSearchParams(buildPagePath({ pageUrl: '/terrain-imagery.html', camera: '-107,24.1007,7500,0,-4.29', terrainLevel: 12, settleMs: 2000, image: '/images/world.jpg' }, { warmup: 120, frames: 600 }, { gating: true }).split('?')[1]);
    expect(terrOn.get('gating')).toBe('1');
    // 红-proof 变异点：把 gating 的写入条件写成 `opts.gating ? '1' : '0'`（不判 null）→ 缺省 URL 多出 gating=0 变红；
    // 只对 points-1m（spec.gpuStride !== undefined）写 gating → terrOn 为 null 变红。

    const rows = mergeSegmentMeta(
      [{ name: 'render', presentIn: 3, medianMs: 1 }, { name: 'orphan', presentIn: 1, medianMs: 0.1 }],
      [{ name: 'render', path: 'scene.render', calls: 9 }],
    );
    expect(rows[0]).toMatchObject({ name: 'render', path: 'scene.render', calls: 9 });
    expect(rows[1]).toMatchObject({ name: 'orphan', path: null, calls: null });
    // 红-proof 变异点：mergeSegmentMeta 不按 name 匹配而按下标取 → rows[1] 拿到 render 的 path/calls 变红。
  });
});
