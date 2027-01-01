import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

/**
 * sensorcam-page-tile-signal.spec.ts – 90 页 status().tiles 契约（P2-18 瓦片加载信号）。
 *
 * 90 页没有页面级运行时测试（录制页靠 farm / 探针真机验收），但 P2-18 的完成门
 * 依赖页面 status().tiles 这一个字段：引擎 ImageryLayer.completeness（单测
 * imageryCompleteness.spec.ts 已覆盖）→ 90 页 tileLoadState() 聚合影像层 + 地形层
 * → status().tiles。本测试守中间这一环：
 *   a. 文本契约：status() 透传 tiles，且 tileLoadState 的计数取自引擎的
 *      completeness / stats（不是页内另拼一套）；
 *   b. 行为契约：把页面里 tileLoadState 的函数源码原样抽出执行（不复制粘贴，测的
 *      就是线上那一段），用假 viewer 走查 settled 的各分支与出错路径；
 *   c. 出错不吞：viewer 缺面时返回结构化 error；
 *   d. P2-18 主视角跟随（grid 模式）：对齐传感器视锥、录制期间用网格位姿
 *      （recorder.status().tSim），wall 缺省仍是墙钟巡航（文本契约）；
 *   e. P2-18 开录前预飞（grid + mock）：对齐视锥、放到起点、等 completeness.settled，
 *      可被 opts.startReady === false 关闭（文本契约）。
 */

const PAGE = readFileSync(join(__dirname, '../../public/examples/90_sensorCam.html'), 'utf8');

/** 从页面源码抽出一个顶层函数的完整源码（花括号计数；函数体内没有含花括号的字符串）。 */
function extractFunction(src: string, name: string): string {
  const start = src.indexOf(`function ${name}(`);
  if (start < 0) throw new Error(`页面里未找到 function ${name}(`);
  const bodyStart = src.indexOf('{', start);
  let depth = 0;
  for (let i = bodyStart; i < src.length; i++) {
    const ch = src[i];
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }
  }
  throw new Error(`function ${name} 未闭合`);
}

/** 从页面源码里截出 [startMarker, endMarker) 之间的一段（文本契约用；找不到即抛错）。 */
function extractBlock(src: string, startMarker: string, endMarker: string): string {
  const s = src.indexOf(startMarker);
  if (s < 0) throw new Error(`页面里未找到起始标记：${startMarker}`);
  const e = src.indexOf(endMarker, s + startMarker.length);
  if (e < 0) throw new Error(`页面里未找到结束标记：${endMarker}`);
  return src.slice(s, e + endMarker.length);
}

interface FakeImagery { settled: boolean; own: number; fallback: number; missing: number; inFlight: number; pendingUploads: number; failed: number; drapePending: number; fallbackLevels: number; selected: number }
interface FakeTerrainStats { selectedTiles: number; renderTiles: number; cachedMeshes: number; inFlightRequests: number; failedTiles: number }

function imagery(over: Partial<FakeImagery> = {}): FakeImagery {
  return { settled: true, own: 10, fallback: 0, missing: 0, inFlight: 0, pendingUploads: 0, failed: 0, drapePending: 0, fallbackLevels: 0, selected: 10, ...over };
}
function terrain(over: Partial<FakeTerrainStats> = {}): FakeTerrainStats {
  return { selectedTiles: 4, renderTiles: 4, cachedMeshes: 4, inFlightRequests: 0, failedTiles: 0, ...over };
}
/** 假 viewer：只提供 tileLoadState 会碰到的面（globe.layers.renderLayer / globe.terrainLayer）。 */
function viewerWith(opts: { layer: { completeness: FakeImagery } | null; terrain: { stats: FakeTerrainStats } | null }): unknown {
  return { globe: { layers: { renderLayer: opts.layer }, terrainLayer: opts.terrain } };
}

type TileState = {
  imagery: FakeImagery | null;
  terrain: FakeTerrainStats | null;
  settled: boolean;
  error?: string;
};

function makeTileLoadState(): (viewer: unknown) => TileState {
  const src = extractFunction(PAGE, 'tileLoadState');
  // eslint-disable-next-line @typescript-eslint/no-implied-eval -- 被测对象就是页面里的这段源码
  return new Function('viewer', `${src}; return tileLoadState();`) as (viewer: unknown) => TileState;
}

describe('90 页 status().tiles：瓦片加载完成度信号（P2-18）', () => {
  it('a. status() 透传 tiles: tileLoadState()，既有字段 running / done 不变', () => {
    expect(PAGE).toMatch(/status\(\) \{\s*const st = recorder\.status\(\);/);
    // running 在「首帧前预飞」期间保持 true（preparing），否则 farm / 探针会误判为已结束；
    // 2027-01-01 起 pose=sse「等 SSE 首帧」期间同样保持 true（awaitingSse，修 mock 兜底）
    expect(PAGE).toMatch(/return \{ \.\.\.st, running: \(recording && st\.recording\) \|\| preparing \|\| awaitingSse, done: window\.__POSE_DONE === true, tiles: tileLoadState\(\) \};/);
    // 定义先于 __SENSOR_RECORD，读者不用往后翻
    expect(PAGE.indexOf('function tileLoadState()')).toBeLessThan(PAGE.indexOf('window.__SENSOR_RECORD = {'));
  });

  it('d. P2-18 主视角跟随：grid 模式对齐传感器视锥 + 录制期间用网格位姿；wall 缺省仍是墙钟巡航', () => {
    const follow = extractBlock(PAGE, '// 主视角跟随（独立低频 setInterval', '}, 200);');
    // 1) 视锥对齐只在 grid 模式下做（缺省 wall 路径的相机视场角不变）
    expect(follow).toMatch(/if \(gridClock\(\)\) alignCameraToSensorFrustum\(\);/);
    expect(follow).toContain('engine.Camera.fovFromVerticalFov(engine.CesiumMath.toRadians(SENSOR_FOVY_DEG), w / h)');
    // 2) 录制期间用采集的网格位姿（status().tSim），且保留原墙钟巡航 / SSE 分支
    expect(follow).toMatch(/st\.recording && Number\.isFinite\(st\.tSim\)/);
    expect(follow).toContain('poseAt(st.tSim)');
    expect(follow).toContain('poseAt((performance.now() / 1000) % (TOTAL_LEN / SPEED_MS))');
    expect(follow).toContain('poseAtSse(performance.now() / 1000)');
    // 3) capture 在飞 / 预飞期间让路
    expect(follow).toContain('if (recorder.inFlight || preparing) return;');
    // 视场角常量与 SensorCam 构造共用同一个值
    expect(PAGE).toMatch(/const SENSOR_FOVY_DEG = 45;/);
    expect(PAGE).toMatch(/fovYDeg: SENSOR_FOVY_DEG,/);
  });

  it('e. P2-18 开录前预飞：仅 grid + mock，对齐视锥、放到起点、等 completeness.settled，可被 startReady=false 关闭', () => {
    const start = extractBlock(PAGE, 'start(opts = {}) {', 'async stop() {');
    expect(start).toMatch(/if \(gridClock\(\) && !POSE_SSE && opts\.startReady !== false\) \{/);
    expect(start).toContain('alignCameraToSensorFrustum();');
    expect(start).toContain('poseToView(poseAt(0).pose);');   // poseAt 返回包装对象，必须取 .pose（首版漏了 → 相机 NaN）
    expect(start).toMatch(/const c = layer \? layer\.completeness : null;/);
    expect(start).toMatch(/c && c\.settled && c\.failed === 0 && elapsed >= 500\) \|\| elapsed >= 120000/);
    expect(start).toMatch(/preparing = false;\s*beginRecording\(\);/);
    // 预飞定时器句柄在页面作用域，stop() 能取消（行为见 sensorcam-page-record-statemachine.spec.ts）
    expect(PAGE).toContain('let prepHandle = null;');
    expect(extractBlock(PAGE, 'async stop() {', 'if (recording || !finalizing)')).toContain('clearInterval(prepHandle);');
  });

  it("a′. 计数取自引擎：影像层 completeness、地形层 stats，不在页内另拼", () => {
    const src = extractFunction(PAGE, 'tileLoadState');
    expect(src).toContain('globe.layers.renderLayer');
    expect(src).toContain('layer.completeness');
    expect(src).toContain('terrain.stats');
    expect(src).toContain('ts.inFlightRequests');
    expect(src).not.toMatch(/_inflight|_selected|_cache/); // 不伸手进引擎私有字段
  });

  it('b. 影像全部到位且地形无在途 → settled = true，两层状态原样透传', () => {
    const f = makeTileLoadState();
    const im = imagery();
    const tr = terrain({ selectedTiles: 7, cachedMeshes: 5 });
    const r = f(viewerWith({ layer: { completeness: im }, terrain: { stats: tr } }));
    expect(r.settled).toBe(true);
    expect(r.imagery).toEqual(im);
    expect(r.terrain).toEqual(tr);
  });

  it('b′. 影像层未完成（有瓦片在凑数）→ settled = false', () => {
    const f = makeTileLoadState();
    const r = f(viewerWith({ layer: { completeness: imagery({ settled: false, fallback: 3, failed: 2 }) }, terrain: null }));
    expect(r.settled).toBe(false);
    expect(r.imagery).not.toBeNull();
    expect(r.imagery && r.imagery.fallback).toBe(3);
    expect(r.terrain).toBeNull();
  });

  it('b″. 影像已完成但地形网格在途 → settled = false（地形到位会改画面几何）', () => {
    const f = makeTileLoadState();
    const r = f(viewerWith({ layer: { completeness: imagery() }, terrain: { stats: terrain({ inFlightRequests: 2 }) } }));
    expect(r.settled).toBe(false);
    expect(r.terrain && r.terrain.inFlightRequests).toBe(2);
  });

  it("b″′. 影像已到位但有冷却窗口内的失败瓦片 → settled = false（它开录后进视野会凑数 30s）", () => {
    const f = makeTileLoadState();
    const r = f(viewerWith({ layer: { completeness: imagery({ failed: 3 }) }, terrain: null }));
    expect(r.imagery && r.imagery.settled).toBe(true); // 影像层自身「完成」
    expect(r.settled).toBe(false);                      // 页面级「可以开录」不成立
    const ok = f(viewerWith({ layer: { completeness: imagery({ failed: 0 }) }, terrain: null }));
    expect(ok.settled).toBe(true);
  });

  it('b‴. 没有可见影像层（renderLayer = null）→ imagery = null、settled = false', () => {
    const f = makeTileLoadState();
    const r = f(viewerWith({ layer: null, terrain: null }));
    expect(r.imagery).toBeNull();
    expect(r.settled).toBe(false);
  });

  it('c. 出错不吞：viewer 缺面时返回 { error, settled:false } 而不是抛出或给 undefined', () => {
    const f = makeTileLoadState();
    const r = f({} as unknown); // 没有 globe
    expect(typeof r.error).toBe('string');
    expect(r.error && r.error.length).toBeGreaterThan(0);
    expect(r.settled).toBe(false);
  });
});
