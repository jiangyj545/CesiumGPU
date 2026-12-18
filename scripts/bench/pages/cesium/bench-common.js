/**
 * bench-common.js — CesiumJS 1.148.1 compare pages, shared classic script.
 * Loaded by pages/cesium/cmp-*-cesium.html; drives the same `window.__bench`
 * page protocol as the engine-side compare pages (cmp-*-engine.html).
 *
 * Metrics (mirrors the engine side):
 *   loadMs  : `__benchStart` (set in <head> before Cesium.js) -> ready criterion.
 *   frameMs : independent rAF loop timestamp deltas (read-only instrumentation).
 *   cpuMs   : scene.preRender -> scene.postRender duration (per-frame engine CPU).
 *   probe   : after sampling, one postRender gl.readPixels of center 64x64.
 * Deterministic: no imagery / no terrain / sky+atmosphere+fog+sun+moon off /
 * no camera input; 1280x720 dpr1 forced via CDP by the orchestrator.
 */
/* eslint-env browser */
/* global Cesium */
(function () {
  'use strict';
  if (window.__bench) return; // idempotent

  const q = new URLSearchParams(location.search);
  const numParam = (name, dflt) => {
    const v = parseFloat(q.get(name));
    return Number.isFinite(v) ? v : dflt;
  };
  const WARMUP = Math.max(1, Math.floor(numParam('warmup', 240)));
  const FRAMES = Math.max(10, Math.floor(numParam('frames', 300)));
  const SCENE = q.get('scene') || 'city';
  const FIXTURE = q.get('fixture');
  // cam = "lon,lat,height,headingDeg,pitchDeg"
  const CAM = (function () {
    const parts = (q.get('cam') || '').split(',').map((s) => parseFloat(s));
    if (parts.length !== 5 || parts.some((n) => !Number.isFinite(n))) return null;
    return { lon: parts[0], lat: parts[1], height: parts[2], headingDeg: parts[3], pitchDeg: parts[4] };
  })();

  window.__errors = [];
  addEventListener('error', (e) => window.__errors.push(String((e && (e.message || e.error)) || 'error')));
  addEventListener('unhandledrejection', (e) => {
    const r = e && e.reason;
    window.__errors.push(String((r && (r.stack || r.message)) || r || 'unhandledrejection'));
  });
  window.__benchStart = window.__benchStart || performance.now();

  // ---------------------------------------------------------------------------
  // Page protocol
  // ---------------------------------------------------------------------------
  let resolveReady = null;
  let rejectReady = null;
  const readyPromise = new Promise((resolve, reject) => {
    resolveReady = resolve;
    rejectReady = reject;
  });
  let sampling = false;
  const cpuSamples = [];

  window.__bench = {
    get gpuSupported() { return false; },
    timingSource: 'raf',
    ready: readyPromise,
    sample: sample,
    done: false,
  };
  setTimeout(() => {
    if (!window.__bench.done) {
      const err = new Error('bench: ready timeout (120s)');
      window.__errors.push(err.message);
      rejectReady(err);
    }
  }, 120000);

  if (typeof Cesium === 'undefined') {
    window.__errors.push('bench: Cesium global missing (failed to load /cesium-build/Cesium.js)');
    rejectReady(new Error('Cesium global missing'));
    return;
  }

  let viewer = null;
  let scene = null;
  let tileset = null;
  let frameEvents = 0;
  let cpuT0 = 0;

  buildScene().catch((e) => {
    window.__errors.push('bench: init failed: ' + String((e && e.stack) || e));
    rejectReady(new Error('init failed: ' + String((e && e.message) || e)));
  });

  async function buildScene() {
    if (!CAM || !FIXTURE) throw new Error('missing cam/fixture query params');
    viewer = new Cesium.Viewer('cesiumContainer', {
      animation: false,
      timeline: false,
      baseLayerPicker: false,
      geocoder: false,
      homeButton: false,
      sceneModePicker: false,
      navigationHelpButton: false,
      fullscreenButton: false,
      infoBox: false,
      selectionIndicator: false,
      shadows: false,
      terrainShadows: Cesium.ShadowMode.DISABLED,
      baseLayer: false,
      requestRenderMode: false,
      contextOptions: { webgl: { antialias: false, powerPreference: 'high-performance' } },
    });
    scene = viewer.scene;
    scene.skyBox.show = false;
    scene.skyAtmosphere.show = false;
    scene.fog.enabled = false;
    scene.sun.show = false;
    scene.moon.show = false;
    scene.globe.showGroundAtmosphere = false;
    scene.globe.enableLighting = false;
    scene.globe.baseColor = Cesium.Color.BLACK.clone();
    scene.backgroundColor = Cesium.Color.BLACK.clone();
    scene.postProcessStages.fxaa.enabled = false;
    scene.screenSpaceCameraController.enableInputs = false;

    viewer.camera.setView({
      destination: Cesium.Cartesian3.fromDegrees(CAM.lon, CAM.lat, CAM.height),
      orientation: {
        heading: Cesium.Math.toRadians(CAM.headingDeg),
        pitch: Cesium.Math.toRadians(CAM.pitchDeg),
        roll: 0,
      },
    });

    let readyDone = false;
    let stableFrames = 0;
    let removePost = null;

    scene.preRender.addEventListener(() => { cpuT0 = performance.now(); });
    scene.postRender.addEventListener(() => {
      if (sampling && cpuT0 > 0) cpuSamples.push(performance.now() - cpuT0);
    });
    removePost = scene.postRender.addEventListener(() => {
      frameEvents++;
      if (!tileset || readyDone) return;
      if (tileset.tilesLoaded && frameEvents >= 2) stableFrames++;
      else stableFrames = 0;
      if (stableFrames >= 10) {
        readyDone = true;
        if (removePost) removePost();
        window.__bench.done = true;
        resolveReady({
          loadMs: performance.now() - window.__benchStart,
          readyInfo: {
            criterion: 'fromUrl resolved && tileset.tilesLoaded for 10 consecutive frames',
            tilesLoaded: tileset.tilesLoaded,
            statistics: snapshotStats(),
            framesSeen: frameEvents,
          },
        });
      }
    });

    const opts = { maximumScreenSpaceError: 16 };
    if (SCENE === 'points') opts.pointCloudShading = { attenuation: false };
    tileset = await Cesium.Cesium3DTileset.fromUrl(FIXTURE, opts);
    viewer.scene.primitives.add(tileset);
  }

  function rafDelay(n) {
    return new Promise((resolve) => {
      let left = n;
      requestAnimationFrame(function tick() {
        if (--left <= 0) resolve();
        else requestAnimationFrame(tick);
      });
    });
  }

  function rafIntervals(n, out) {
    return new Promise((resolve) => {
      let prevTs = null;
      let got = 0;
      requestAnimationFrame(function tick(ts) {
        if (prevTs !== null) {
          out.push(ts - prevTs);
          got++;
          if (got >= n) { resolve(); return; }
        }
        prevTs = ts;
        requestAnimationFrame(tick);
      });
    });
  }

  async function sample() {
    await rafDelay(WARMUP);
    const frameMs = [];
    sampling = true;
    await rafIntervals(FRAMES, frameMs);
    sampling = false;
    const probe = await runProbe();
    return {
      frameMs: frameMs,
      cpuMs: cpuSamples.slice(),
      cpuSource: 'preRender-postRender',
      gpuMs: null,
      gpuSource: null,
      workload: collectWorkload(),
      probes: probe,
      state: collectState(),
      pageErrors: window.__errors.slice(),
    };
  }

  // Center 64x64 readback from the WebGL default framebuffer in one postRender.
  function runProbe() {
    return new Promise((resolve) => {
      let finished = false;
      let remove = null;
      const finish = (val) => {
        if (finished) return;
        finished = true;
        if (remove) remove();
        resolve(val);
      };
      const W = 64;
      const H = 64;
      const onPost = () => {
        try {
          const canvas = viewer.canvas;
          const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
          if (!gl) { finish({ error: 'no webgl context from canvas.getContext' }); return; }
          const x = Math.max(0, Math.floor((gl.drawingBufferWidth - W) / 2));
          const y = Math.max(0, Math.floor((gl.drawingBufferHeight - H) / 2));
          const buf = new Uint8Array(W * H * 4);
          gl.readPixels(x, y, W, H, gl.RGBA, gl.UNSIGNED_BYTE, buf);
          finish(analyzePixels(buf, W, H, { x: x, y: y, w: W, h: H, source: 'webgl-readPixels' }));
        } catch (e) {
          finish({ error: String((e && e.message) || e) });
        }
      };
      remove = scene.postRender.addEventListener(onPost);
      setTimeout(() => finish({ error: 'probe timeout (5s)' }), 5000);
    });
  }

  // Mirror of the engine page formula: bg = region pixel 0; nonBg = manhattan diff > 30; var of luma.
  function analyzePixels(buf, W, H, region) {
    const bgR = buf[0];
    const bgG = buf[1];
    const bgB = buf[2];
    let nonBg = 0;
    let sumL = 0;
    let sumL2 = 0;
    let sr = 0;
    let sg = 0;
    let sb = 0;
    const n = W * H;
    for (let i = 0; i < n; i++) {
      const r = buf[i * 4];
      const g = buf[i * 4 + 1];
      const b = buf[i * 4 + 2];
      if (Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB) > 30) nonBg++;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumL += lum;
      sumL2 += lum * lum;
      sr += r;
      sg += g;
      sb += b;
    }
    const meanL = sumL / n;
    return {
      region: region,
      nonBgRatio: nonBg / n,
      variance: sumL2 / n - meanL * meanL,
      means: [sr / n, sg / n, sb / n],
      bg: [bgR, bgG, bgB],
    };
  }

  function snapshotStats() {
    if (!tileset || !tileset.statistics) return null;
    const s = tileset.statistics;
    const out = {};
    for (const k in s) {
      if (typeof s[k] === 'number' && Number.isFinite(s[k])) out[k] = s[k];
    }
    return out;
  }

  function collectWorkload() {
    const stats = snapshotStats();
    return {
      scene: SCENE,
      tilesLoaded: tileset ? tileset.tilesLoaded === true : null,
      primitiveCount: scene ? scene.primitives.length : null,
      statistics: stats,
      // 1.148.1 实际统计字段（扁平 camelCase）：selected / numberOfCommands / numberOfTrianglesSelected / numberOfPointsSelected。
      visibleTiles: stats && typeof stats.selected === 'number' ? stats.selected : null,
      triangles: stats && typeof stats.numberOfTrianglesSelected === 'number' ? stats.numberOfTrianglesSelected : null,
      points: stats && typeof stats.numberOfPointsSelected === 'number' ? stats.numberOfPointsSelected : null,
    };
  }

  function collectState() {
    return {
      width: window.innerWidth,
      height: window.innerHeight,
      canvasWidth: (viewer && viewer.canvas ? viewer.canvas : scene.canvas).width,
      canvasHeight: (viewer && viewer.canvas ? viewer.canvas : scene.canvas).height,
      dpr: window.devicePixelRatio,
      // 读实际状态而非写常量（与 buildScene 的显式关闭互证；对应引擎页 collectState）。
      skyBox: !!(scene && scene.skyBox && scene.skyBox.show),
      skyAtmosphere: !!(scene && scene.skyAtmosphere && scene.skyAtmosphere.show),
      fog: !!(scene && scene.fog && scene.fog.enabled),
      sun: !!(scene && scene.sun && scene.sun.show),
      moon: !!(scene && scene.moon && scene.moon.show),
      groundAtmosphere: !!(scene && scene.globe && scene.globe.showGroundAtmosphere),
      fxaa: !!(scene && scene.postProcessStages && scene.postProcessStages.fxaa && scene.postProcessStages.fxaa.enabled),
      globeLighting: !!(scene && scene.globe && scene.globe.enableLighting),
      globeShow: !!(scene && scene.globe && scene.globe.show),
      globeBaseColor: scene && scene.globe && scene.globe.baseColor
        ? [scene.globe.baseColor.red, scene.globe.baseColor.green, scene.globe.baseColor.blue]
        : null,
      // 默认太阳光仍照明 3D Tiles 内容（两侧口径一致：仅地表椭球无光照）。
      lightIntensity: scene && scene.light && typeof scene.light.intensity === 'number' ? scene.light.intensity : null,
      taa: false, // CesiumJS 1.148.1 参照页不启用 TAA（与引擎页 taa:false 对应）
      shadows: false,
      requestRenderMode: false,
      tilesetLoaded: tileset ? tileset.tilesLoaded === true : null,
    };
  }

  })();

