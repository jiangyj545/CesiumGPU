/**
 * CesiumGPU 示例公共工具（demo-utils.js）
 * ============================================================
 * 所有示例 HTML 的公共依赖（对齐 EV-Globe demo 公共脚本模式）。
 * 本文件为普通脚本（非 module），挂载 window.DemoUtils，
 * 自身【不 import 引擎】——由各示例 HTML 以 ES module 引入引擎后传入，
 * 因此本文件与引擎内部实现完全解耦，可放心作为稳定依赖。
 *
 * ── 示例 HTML 标准骨架 ────────────────────────────────────────
 * <!DOCTYPE html>
 * <html lang="zh-CN">
 * <head>
 *   <meta charset="UTF-8" />
 *   <meta name="viewport" content="width=device-width, initial-scale=1.0" />
 *   <title>示例：xxx</title>
 * </head>
 * <body>
 *   <div id="cesiumContainer"></div>
 *   <script src="./js/demo-utils.js"></script>
 *   <script type="module">
 *     import * as engine from '/src/index.ts';
 *
 *     async function demo(viewer, engine) {
 *       // ── 示例核心代码写在这里 ──
 *     }
 *
 *     const { viewer } = await DemoUtils.startup({
 *       engine,                                   // 必填: import * as engine
 *       view: [116.39, 39.9, 1_500_000],          // 可选: 初始视角 [经度, 纬度, 高度m]
 *       imagery: 'tianditu',                      // 可选: 'tianditu'|'gaode-sat'|'gaode-vec'|'osm'|'none'
 *       title: 'XYZ 瓦片图层',                     // 可选: 右下角示例名徽标
 *     });
 *     await demo(viewer, engine);
 *     DemoUtils.showCode(demo, '示例源码');         // 可选: 展示本函数源码（高亮）
 *   </script>
 * </body>
 * </html>
 *
 * ── API 一览 ─────────────────────────────────────────────────
 * DemoUtils.startup(options) -> Promise<{ viewer, engine }>
 * DemoUtils.showCode(fnOrString, title?)      代码面板（toString + 语法高亮）
 * DemoUtils.showError(message, err?)          错误面板（红框，可关闭）
 * DemoUtils.showBadge(text)                   右下角徽标（startup 的 title 用它实现）
 * DemoUtils.toast(text)                       顶部轻提示
 * DemoUtils.createFPS() -> { stop() }         FPS HUD（requestAnimationFrame 计数）
 * DemoUtils.whenSceneReady(viewer, opts?) -> Promise<result|null>
 *                                             等首屏就绪（viewer.scene.whenReady 薄封装）
 * DemoUtils.highlight(code) -> html           JS 语法高亮（门户与代码面板共用）
 * DemoUtils.probeUrl(url) -> Promise<boolean> URL 可用性探测（HEAD 不 ok/抛错且非 404 → GET 复核；两次都 no-store 绕过缓存）
 * DemoUtils.IMAGERY_PRESETS                   底图预设参数表（tianditu 预置带 detectPlaceholderTile
 *                                             开关，由 startup() 换成引擎的占位图判定 isPlaceholderTile）
 * DemoUtils.DEFAULT_VIEW                      默认初始视角 [105, 36, 12_000_000]
 * DemoUtils.resolveTiandituToken(env?)        解析天地图 token（纯函数；优先级 ?tdtToken= >
 *                                             window.CESIUMGPU_DEMO_CONFIG.tiandituToken >
 *                                             localStorage['cesiumgpu.tdtToken']）
 * DemoUtils.resolveImageryPreset(name?, env?) 选实际底图预设（纯函数；无 token 回退 gaode-sat + 提示文案）
 * DemoUtils.showNotice(text)                  左下角可关闭提示条（缺 token 回退高德卫星时使用）
 *
 * ── 底图 token 配置（不入库） ─────────────────────────────────
 * 天地图 token 不写进本文件，tianditu 预设的 url 只保留 `tk={tdtToken}` 占位符。
 * 本文件加载时会自动从同目录同步加载可选的 js/demo-config.js（本机私有、已 gitignore），
 * 其内容形如 `window.CESIUMGPU_DEMO_CONFIG = { tiandituToken: '…' }`；模板见
 * js/demo-config.example.js。三种配置方式的优先级与 startup() 的回退行为详见
 * resolveTiandituToken / resolveImageryPreset 注释与 docs/guides/quick-start.md。
 *
 * ── 自动化 harness 协议（__ready / __errors） ─────────────────
 * 供无头浏览器/自动化脚本判稳使用；与各示例页自设的 __DEMO_OK 并存，
 * 两套信号互不读写：
 *   window.__ready   进入 startup() 即置 false；Viewer 创建/底图挂载/初始视角
 *                    全部成功后置 true，任一步抛错早退则保持 false。
 *                    未调用 startup 的页面该值为 undefined。只反映「引擎初始化
 *                    成功」，不代表示例 demo 逻辑已完成——后者仍由页面自设
 *                    __DEMO_OK 表达。
 *   window.__errors  所有走 showError 错误面板的错误（window error、
 *                    unhandledrejection、GPU uncapturederror 兜底钩子均汇入），
 *                    按发生顺序 push { msg, stack, time }；GPU 级联作废噪声
 *                    不弹面板但也全量入列（首条即根因）；良性噪声
 *                    （ResizeObserver loop 等 BENIGN_ERROR_RE 命中项）既不弹
 *                    面板也不入列。
 *                    自动化判据：__ready === true 且 __errors.length === 0。
 */
(function (global) {
  'use strict';

  /** 默认初始视角：中国全境概览 [经度, 纬度, 高度(米)] */
  var DEFAULT_VIEW = [105, 36, 12000000];

  /** 影像图层预设（与 src/spikes/*.ts 中已验证的 provider 参数一致） */
  var IMAGERY_PRESETS = {
    // 天地图卫星影像（默认：官方服务、大陆网络稳定）。tk 不入库：url 里只保留
    // {tdtToken} 占位符，由 startup() 调 resolveImageryPreset() 用运行时 token 替换；
    // 没配置 token 时回退到 gaode-sat 预设并在左下角提示。
    tianditu: {
      url: 'https://t{s}.tianditu.gov.cn/DataServer?T=img_w&x={x}&y={y}&l={z}&tk={tdtToken}',
      subdomains: ['0', '1', '2', '3', '4', '5', '6', '7'],
      maximumLevel: 18,
      tileSize: 256,
      // 天地图从 L15 起在没有高清影像覆盖的区域（渤海湾等海域）返回同一张浅灰
      // 「此级别下无影像」占位图。true = startup() 构造 provider 时挂上引擎的
      // 占位图判定（engine.XyzImageryProvider.isUniformLightGreyTile）：命中即停在
      // 该级、保留上一层真实影像。判定函数在引擎里，本文件不 import 引擎，
      // 所以这里只放开关，由 startup() 换成函数。
      detectPlaceholderTile: true,
    },
    // 高德卫星影像
    'gaode-sat': {
      url: 'https://webst0{s}.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}',
      subdomains: ['1', '2', '3', '4'],
      maximumLevel: 18,
      tileSize: 256,
      // 80.7°N 以北是 (7,6,40) 黑填充（L2 顶行 43~104 行，L3 部分整张黑）——
      // 顶行从 78°N 行开始采样（北冰洋浮冰），黑带不再进入画面。
      polarSampleClampNorth: 78,
    },
    // 高德矢量地图
    'gaode-vec': {
      url: 'https://webst0{s}.is.autonavi.com/appmaptile?style=7&x={x}&y={y}&z={z}',
      subdomains: ['1', '2', '3', '4'],
      maximumLevel: 18,
      tileSize: 256,
      polarSampleClampNorth: 78,
    },
    // OpenStreetMap
    osm: {
      url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
      subdomains: ['a', 'b', 'c'],
      maximumLevel: 19,
      tileSize: 256,
    },
  };

  // ── 天地图 token 运行时解析（不入库） ──────────────────────────
  /** 缺 token 时的回退预设名与提示文案（与 docs/guides/quick-start.md 的说明一致） */
  var TOKEN_FALLBACK_PRESET = 'gaode-sat';
  var TOKEN_MISSING_NOTICE =
    '未配置天地图 token，已切换高德卫星底图；配置方法见 docs/guides/quick-start.md';

  /**
   * 从查询串读取一个 URL 参数（不依赖 URLSearchParams；百分号编码非法时按原样返回）。
   * @param {string} search location.search 或完整 URL
   * @param {string} name 参数名
   * @returns {string} 命中返回值（可能为空串），未命中返回 ''
   */
  function readQueryParam(search, name) {
    var query = String(search || '');
    var q = query.indexOf('?');
    if (q >= 0) query = query.slice(q + 1);
    var hash = query.indexOf('#');
    if (hash >= 0) query = query.slice(0, hash);
    var parts = query.split('&');
    for (var i = 0; i < parts.length; i++) {
      var eq = parts[i].indexOf('=');
      var key = eq >= 0 ? parts[i].slice(0, eq) : parts[i];
      if (key !== name) continue;
      var raw = eq >= 0 ? parts[i].slice(eq + 1) : '';
      try {
        return decodeURIComponent(raw.replace(/\+/g, ' '));
      } catch (err) {
        console.warn('[DemoUtils] URL 参数 ' + name + ' 百分号编码非法，按原样使用', err);
        return raw;
      }
    }
    return '';
  }

  /**
   * 解析天地图 token（纯函数；env 供单测注入，缺省读运行环境）。
   * 优先级（命中即用）：
   *   1) URL 参数 ?tdtToken=...
   *   2) window.CESIUMGPU_DEMO_CONFIG.tiandituToken（由可选 js/demo-config.js 设置）
   *   3) localStorage['cesiumgpu.tdtToken']
   * 全部为空/不可用返回 null（调用方按回退处理，不抛错）。
   * @param {object} [env] { search?: string, config?: object|null, storage?: Storage|null }
   * @returns {{ token: string, source: 'url'|'config'|'localStorage' } | null}
   */
  function resolveTiandituToken(env) {
    var e = env || {};
    var search = e.search !== undefined
      ? String(e.search || '')
      : (global.location && typeof global.location.search === 'string' ? global.location.search : '');
    var config = e.config !== undefined ? e.config : global.CESIUMGPU_DEMO_CONFIG;
    var storage = e.storage;
    if (storage === undefined) {
      try {
        storage = global.localStorage;
      } catch (err) {
        // Chrome/Safari「阻止所有 Cookie」或沙箱 iframe 下，访问 window.localStorage
        // 属性本身即抛 SecurityError：捕获 → 告警一次 → 视为无存储，继续回退（不白屏）。
        console.warn('[DemoUtils] 访问 localStorage 失败，已按无存储处理', err);
        storage = null;
      }
    }

    var fromUrl = readQueryParam(search, 'tdtToken').trim();
    if (fromUrl) return { token: fromUrl, source: 'url' };

    if (config && typeof config === 'object') {
      var fromConfig = typeof config.tiandituToken === 'string' ? config.tiandituToken.trim() : '';
      if (fromConfig) return { token: fromConfig, source: 'config' };
    }

    if (storage && typeof storage.getItem === 'function') {
      var fromStorage = '';
      try {
        var stored = storage.getItem('cesiumgpu.tdtToken');
        fromStorage = typeof stored === 'string' ? stored.trim() : '';
      } catch (err) {
        // 隐私模式 / 禁用存储时 getItem 可能抛 SecurityError：告警后按「无 token」继续回退
        console.warn('[DemoUtils] 读取 localStorage 天地图 token 失败', err);
      }
      if (fromStorage) return { token: fromStorage, source: 'localStorage' };
    }
    return null;
  }

  /**
   * 把 token 填进预设 url 的 {tdtToken} 占位符（返回副本，不改原预设）。
   * @param {object} preset
   * @param {string} token
   * @returns {object}
   */
  function withTiandituToken(preset, token) {
    return Object.assign({}, preset, {
      url: preset.url.replace('{tdtToken}', encodeURIComponent(token)),
    });
  }

  /**
   * 决定页面实际使用的底图预设（纯函数；env 同 resolveTiandituToken）。
   * imagery 为 undefined 或 'tianditu'（含未知预设名，沿用旧版回退到 tianditu 的语义）时：
   *   - 有 token → 天地图预设（url 写入真实 tk）
   *   - 无 token → 回退 gaode-sat 预设，并带 notice 提示文案（不报错、不白屏）
   * 其它已知预设（gaode-sat / gaode-vec / osm）原样返回，需要 token 时返回 null。
   * @param {string} [imagery]
   * @param {object} [env]
   * @returns {{ presetName: string, preset: object, token: string|null,
   *             tokenSource: string|null, notice: string|null }}
   */
  function resolveImageryPreset(imagery, env) {
    var requested = imagery === undefined ? 'tianditu' : imagery;
    var known = Object.prototype.hasOwnProperty.call(IMAGERY_PRESETS, requested);
    if (requested === 'tianditu' || !known) {
      var found = resolveTiandituToken(env);
      if (found) {
        return {
          presetName: 'tianditu',
          preset: withTiandituToken(IMAGERY_PRESETS.tianditu, found.token),
          token: found.token,
          tokenSource: found.source,
          notice: null,
        };
      }
      return {
        presetName: TOKEN_FALLBACK_PRESET,
        preset: IMAGERY_PRESETS[TOKEN_FALLBACK_PRESET],
        token: null,
        tokenSource: null,
        notice: TOKEN_MISSING_NOTICE,
      };
    }
    return {
      presetName: requested,
      preset: IMAGERY_PRESETS[requested],
      token: null,
      tokenSource: null,
      notice: null,
    };
  }

  // ── 内部：样式注入（幂等） ─────────────────────────────────────
  var CSS_TEXT = [
    // 页面骨架：示例可独立打开（不经门户 iframe），必须自持全屏布局，
    // 否则 #cesiumContainer 高度塌陷 → canvas 半屏、SSE 视口因子减半、LOD 细分不足。
    'html,body{width:100%;height:100%;margin:0;overflow:hidden;background:#05080d;}',
    '#cesiumContainer{width:100%;height:100%;position:relative;}',

    '.cg-fps{position:absolute;top:12px;right:12px;z-index:9000;',
    'color:#0f0;font:12px/1.4 Consolas,Monaco,monospace;background:rgba(0,0,0,.6);',
    'padding:6px 10px;border-radius:6px;pointer-events:none;}',

    '.cg-badge{position:absolute;bottom:12px;right:12px;z-index:9000;',
    'color:#8ecafc;font:12px/1.6 Consolas,Monaco,monospace;background:rgba(0,0,0,.7);',
    'border:1px solid rgba(255,255,255,.15);border-radius:6px;padding:6px 12px;',
    'pointer-events:none;text-align:right;white-space:pre;}',

    // 左下角可关闭提示条（如缺天地图 token 回退高德卫星底图时显示）
    '.cg-notice{position:fixed;bottom:12px;left:12px;z-index:9000;display:flex;align-items:center;',
    'gap:10px;max-width:min(520px,calc(100% - 24px));background:rgba(44,30,6,.94);',
    'border:1px solid rgba(255,196,84,.5);border-radius:6px;padding:8px 12px;',
    'color:#ffd27d;font:12px/1.5 system-ui,sans-serif;box-shadow:0 4px 16px rgba(0,0,0,.5);}',
    '.cg-notice button{flex-shrink:0;background:transparent;border:none;color:#ffd27d;',
    'font:14px/1 system-ui,sans-serif;cursor:pointer;padding:0 2px;}',
    '.cg-notice button:hover{color:#fff;}',

    '.cg-error{position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);',
    'z-index:9100;max-width:70%;max-height:70%;overflow:auto;background:rgba(30,4,8,.92);',
    'border:1px solid #e5484d;border-radius:8px;padding:16px 20px;',
    'color:#ffb4b6;font:13px/1.7 Consolas,Monaco,monospace;white-space:pre-wrap;}',
    '.cg-error h3{margin:0 0 8px;color:#ff6369;font-size:15px;}',
    '.cg-error button{margin-top:10px;background:rgba(255,255,255,.1);color:#fff;',
    'border:1px solid rgba(255,255,255,.3);border-radius:4px;padding:4px 14px;cursor:pointer;}',

    '.cg-code{position:fixed;top:12px;right:60px;z-index:9050;width:520px;max-width:calc(100% - 80px);',
    'max-height:calc(100% - 24px);display:flex;flex-direction:column;',
    'background:rgba(8,12,18,.94);border:1px solid rgba(92,207,255,.35);border-radius:8px;',
    'box-shadow:0 8px 32px rgba(0,0,0,.6);overflow:hidden;}',
    '.cg-code.hidden{display:none;}',
    '.cg-code-toggle{position:fixed;top:12px;right:12px;z-index:9051;padding:6px 12px;',
    'background:rgba(8,12,18,.9);border:1px solid rgba(92,207,255,.35);border-radius:6px;',
    'color:#8ee6ff;font:12px/1.4 system-ui,sans-serif;cursor:pointer;}',
    '.cg-code-toggle:hover{background:rgba(92,207,255,.18);}',
    '.cg-code-head{display:flex;align-items:center;gap:8px;padding:8px 12px;',
    'background:rgba(92,207,255,.12);border-bottom:1px solid rgba(92,207,255,.25);',
    'color:#8ee6ff;font:13px/1.4 system-ui,sans-serif;flex-shrink:0;}',
    '.cg-code-head .cg-code-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}',
    '.cg-code-head button{background:rgba(255,255,255,.08);color:#cde;',
    'border:1px solid rgba(255,255,255,.2);border-radius:4px;padding:3px 10px;',
    'font:12px/1.4 system-ui,sans-serif;cursor:pointer;flex-shrink:0;}',
    '.cg-code-head button:hover{background:rgba(255,255,255,.18);}',
    '.cg-code pre{margin:0;overflow:auto;padding:12px 14px;flex:1;}',
    '.cg-code code{font:12px/1.65 Consolas,Monaco,monospace;color:#d8e0e8;}',
    '.tok-kw{color:#5cd8ff;}.tok-str{color:#ffb86c;}',
    '.tok-num{color:#c792ea;}.tok-com{color:#5f7a5f;font-style:italic;}',

    '.cg-toast{position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:9200;',
    'background:rgba(8,12,18,.95);border:1px solid rgba(92,207,255,.4);color:#8ee6ff;',
    'font:13px/1.4 system-ui,sans-serif;padding:8px 18px;border-radius:6px;',
    'box-shadow:0 4px 16px rgba(0,0,0,.5);}',
    // 面板正文可读性（Q4）：全局覆盖各页 .cg-panel 12px 正文 → 13px
    '.cg-panel .desc{font-size:13px !important;}',
    '.cg-panel #result{font-size:13px !important;}',
  ].join('');

  var styleInjected = false;
  function injectStyleOnce() {
    if (styleInjected) return;
    styleInjected = true;
    var style = document.createElement('style');
    style.id = 'cg-demo-utils-style';
    style.textContent = CSS_TEXT;
    document.head.appendChild(style);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  // ── JS 语法高亮（单遍 tokenizer，门户页也使用同一套配色） ───────
  var KEYWORDS =
    'const|let|var|function|return|if|else|for|while|of|in|new|class|extends|super|' +
    'async|await|import|from|export|default|try|catch|finally|throw|typeof|instanceof|' +
    'this|null|undefined|true|false|break|continue|switch|case|do|delete|void|yield|static';
  var TOKEN_RE = new RegExp(
    '(\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/)' +                                        // 1 注释
      "|('(?:\\\\.|[^'\\\\\\n])*'|\"(?:\\\\.|[^\"\\\\\\n])*\"|`(?:\\\\.|[^`\\\\])*`)" + // 2 字符串
      '|(\\b\\d+(?:\\.\\d+)?(?:_\\d+)*(?:e[+-]?\\d+)?\\b)' +                          // 3 数字
      '|\\b(' + KEYWORDS + ')\\b',                                                    // 4 关键字
    'g'
  );

  /**
   * 高亮一段 JS 源码，返回 HTML 片段（输入先做 HTML 转义）。
   * @param {string} code
   * @returns {string} html
   */
  function highlight(code) {
    var out = '';
    var last = 0;
    var m;
    TOKEN_RE.lastIndex = 0;
    while ((m = TOKEN_RE.exec(code)) !== null) {
      out += escapeHtml(code.slice(last, m.index));
      if (m[1]) out += '<span class="tok-com">' + escapeHtml(m[1]) + '</span>';
      else if (m[2]) out += '<span class="tok-str">' + escapeHtml(m[2]) + '</span>';
      else if (m[3]) out += '<span class="tok-num">' + escapeHtml(m[3]) + '</span>';
      else out += '<span class="tok-kw">' + escapeHtml(m[4]) + '</span>';
      last = m.index + m[0].length;
    }
    out += escapeHtml(code.slice(last));
    return out;
  }

  // ── FPS HUD ────────────────────────────────────────────────────
  /**
   * 创建 FPS 统计悬浮块（top-right，requestAnimationFrame 独立计数，与渲染循环解耦）。
   * @returns {{ el: HTMLElement, stop: function(): void }}
   */
  function createFPS() {
    injectStyleOnce();
    var el = document.createElement('div');
    el.className = 'cg-fps';
    el.textContent = '-- FPS';
    document.body.appendChild(el);

    var frames = 0;
    var last = performance.now();
    var rafId = 0;
    function loop(now) {
      frames++;
      if (now - last >= 1000) {
        el.textContent = Math.round((frames * 1000) / (now - last)) + ' FPS';
        frames = 0;
        last = now;
      }
      rafId = global.requestAnimationFrame(loop);
    }
    rafId = global.requestAnimationFrame(loop);
    return {
      el: el,
      stop: function () {
        global.cancelAnimationFrame(rafId);
        el.remove();
      },
    };
  }

  // ── 自动化 harness 协议：错误收集（详见文件头协议说明） ─────────
  /**
   * 追加一条错误到 window.__errors（按发生顺序，供自动化脚本读取）。
   * @param {string} msg
   * @param {unknown} [err] 尽量取 stack；非 Error 对象退化为 String()
   */
  function recordHarnessError(msg, err) {
    var list = global.__errors || (global.__errors = []);
    list.push({
      msg: String(msg || ''),
      stack: err instanceof Error && err.stack
        ? String(err.stack)
        : (err === undefined || err === null ? '' : String(err)),
      time: Date.now(),
    });
  }

  // ── 错误面板 ───────────────────────────────────────────────────
  /**
   * 显示错误面板（居中，红框，可关闭）。任何初始化/运行期错误都应走这里；
   * startup 同时注册了 window error / unhandledrejection 兜底。
   * 同时作为 harness 协议收集口：面板每弹一次即向 window.__errors 追加一条。
   * @param {string} message
   * @param {unknown} [err]
   */
  function showError(message, err) {
    recordHarnessError(message, err);
    injectStyleOnce();
    var detail = err
      ? (err instanceof Error && err.stack ? String(err.stack) : String(err))
      : '';
    var box = document.createElement('div');
    box.className = 'cg-error';
    var h = document.createElement('h3');
    h.textContent = '示例运行出错';
    var pre = document.createElement('div');
    pre.textContent = String(message) + (detail ? '\n\n' + detail : '');
    var btn = document.createElement('button');
    btn.textContent = '关闭';
    btn.addEventListener('click', function () { box.remove(); });
    box.appendChild(h);
    box.appendChild(pre);
    box.appendChild(btn);
    document.body.appendChild(box);
    console.error('[DemoUtils] ' + message, err || '');
  }

  // ── 右下角示例名徽标 ───────────────────────────────────────────
  /**
   * 右下角显示示例名/说明徽标（同一时刻只保留一个）。
   * @param {string} text 支持多行（用 \n 分隔）
   * @returns {HTMLElement}
   */
  function showBadge(text) {
    injectStyleOnce();
    var old = document.querySelector('.cg-badge');
    if (old) old.remove();
    var el = document.createElement('div');
    el.className = 'cg-badge';
    el.textContent = String(text);
    document.body.appendChild(el);
    return el;
  }

  // ── 左下角可关闭提示条 ────────────────────────────────────────
  /**
   * 左下角显示一条可关闭的中文提示条（同一时刻只保留一条）。
   * 目前用于「未配置天地图 token，已切换高德卫星底图」的回退提示。
   * @param {string} text
   * @returns {HTMLElement|null} 非浏览器 / 尚无 body 时返回 null（不抛错）
   */
  function showNotice(text) {
    if (typeof document === 'undefined' || !document || !document.body) return null;
    injectStyleOnce();
    var old = document.querySelector('.cg-notice');
    if (old) old.remove();
    var el = document.createElement('div');
    el.className = 'cg-notice';
    var span = document.createElement('span');
    span.textContent = String(text);
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = '✕';
    btn.title = '关闭';
    btn.setAttribute('aria-label', '关闭提示');
    btn.addEventListener('click', function () { el.remove(); });
    el.appendChild(span);
    el.appendChild(btn);
    document.body.appendChild(el);
    return el;
  }

  // ── 轻量 toast ────────────────────────────────────────────────
  var toastTimer = 0;
  /**
   * 顶部居中轻提示，2.4s 自动消失。
   * @param {string} text
   */
  function toast(text) {
    injectStyleOnce();
    var old = document.querySelector('.cg-toast');
    if (old) old.remove();
    global.clearTimeout(toastTimer);
    var el = document.createElement('div');
    el.className = 'cg-toast';
    el.textContent = String(text);
    document.body.appendChild(el);
    toastTimer = global.setTimeout(function () { el.remove(); }, 2400);
  }

  // ── 代码面板 ───────────────────────────────────────────────────
  /**
   * 展示示例源码面板（语法高亮 + 复制按钮）。
   * 同一时刻只显示一个面板，再次调用会更新内容。
   * @param {Function|string} fnOrString 示例函数（toString 后展示）或源码字符串
   * @param {string} [title] 面板标题
   */
  function showCode(fnOrString, title) {
    injectStyleOnce();
    var source = typeof fnOrString === 'function'
      ? fnOrString.toString()
      : String(fnOrString);

    var panel = document.querySelector('.cg-code');
    if (!panel) {
      panel = document.createElement('div');
      panel.className = 'cg-code hidden';
      panel.innerHTML =
        '<div class="cg-code-head">' +
        '  <span class="cg-code-title"></span>' +
        '  <button data-act="copy">复制</button>' +
        '  <button data-act="close">&#10005;</button>' +
        '</div>' +
        '<pre><code></code></pre>';
      document.body.appendChild(panel);
      panel.querySelector('[data-act="close"]').addEventListener('click', function () {
        panel.classList.add('hidden');
      });
      panel.querySelector('[data-act="copy"]').addEventListener('click', function () {
        var code = panel.querySelector('code').textContent;
        navigator.clipboard.writeText(code).then(
          function () { toast('源码已复制到剪贴板'); },
          function (err) {
            toast('复制失败，请手动选择复制');
            console.error('[DemoUtils] copy failed', err);
          }
        );
      });
      // 面板默认收起（自动展开会盖住球面右侧、拦截 DrawHandler 等地图交互的
      // canvas 点击）；右上角把手按钮负责展开/收起。
      var toggle = document.querySelector('.cg-code-toggle');
      if (!toggle) {
        toggle = document.createElement('button');
        toggle.className = 'cg-code-toggle';
        toggle.type = 'button';
        toggle.textContent = '代码';
        document.body.appendChild(toggle);
        toggle.addEventListener('click', function () {
          panel.classList.toggle('hidden');
        });
      }
    }

    panel.querySelector('.cg-code-title').textContent = title || '示例源码';
    panel.querySelector('code').innerHTML = highlight(source);
    panel.querySelector('pre').scrollTop = 0;
  }

  // ── startup：示例标准初始化模板 ────────────────────────────────
  /**
   * 示例引擎初始化模板：创建 Viewer → 加载底图 → 设置初始视角 → FPS HUD →
   * 全局错误兜底。示例只需关心自己的核心逻辑。
   *
   * @param {object} [options]
   * @param {object} options.engine        必填：`import * as engine from '/src/index.ts'` 的命名空间
   * @param {string|HTMLElement} [options.container='#cesiumContainer'] viewer 容器
   * @param {'tianditu'|'gaode-sat'|'gaode-vec'|'osm'|'none'} [options.imagery='tianditu'] 底图预设
   * @param {number[]|null} [options.view=DEFAULT_VIEW] 初始视角 [经度,纬度,高度m]，传 null 跳过
   * @param {boolean} [options.fps=true] 是否注入 FPS HUD
   * @param {string} [options.title] 右下角示例名徽标
   * @param {boolean} [options.waitForScene=false] startup 返回前等首屏就绪（结果另置 window.__SCENE_READY；
   *        window.__ready 的语义与时机不变）
   * @param {number} [options.readyTimeoutMs=20000] waitForScene 的超时（毫秒）
   * @returns {Promise<{viewer: object, engine: object}>}
   * @throws 初始化失败时显示错误面板并向上抛出原始错误
   * 自动化协议：成功收尾置 window.__ready = true，失败早退保持 false（见文件头协议说明）。
   */
  async function startup(options) {
    global.__ready = false; // harness 协议：初始化未完成；任一步失败早退保持 false（见文件头协议说明）
    var opts = options || {};
    var engine = opts.engine;
    if (!engine || typeof engine.Viewer !== 'function') {
      throw new Error(
        'DemoUtils.startup: 缺少 engine 参数。请在示例 HTML 中使用 ' +
        "`import * as engine from '/src/index.ts'` 并传入 { engine }。"
      );
    }
    injectStyleOnce();
    if (!startup._errorHooksInstalled) {
      startup._errorHooksInstalled = true;
      // 已知良性浏览器噪声：ResizeObserver 回调改布局后 Chrome 在下一帧投递的
      // 提示性报错（引擎 resize canvas 时必然发生），不是示例故障，不弹错误面板。
      var BENIGN_ERROR_RE = /ResizeObserver loop|viewport size.*mismatch/i;
      global.addEventListener('error', function (ev) {
        if (BENIGN_ERROR_RE.test(ev.message || '')) return;
        showError(ev.message || '未知错误', ev.error);
      });
      global.addEventListener('unhandledrejection', function (ev) {
        var r = ev.reason;
        var msg = (r && (r.message || r.toString && r.toString())) || '';
        if (BENIGN_ERROR_RE.test(msg)) return;
        showError('未处理的 Promise 拒绝', r instanceof Error ? r : new Error(String(r)));
      });
    }

    var container = resolveContainer(opts.container);
    var viewer;
    try {
      viewer = new engine.Viewer(container);
      await viewer.initialize();
    } catch (err) {
      // adapter 拿不到 ≠ 浏览器太旧：Chrome 在 GPU 进程反复崩溃/驱动异常后会
      // 静默禁用硬件加速（WebGPU 随之失效），真机现象与旧浏览器一模一样。
      // 按错误内容分流给出一键可执行的指引（2026-10-20 真机排障一天的经验）。
      var msg = String(err && err.message || err);
      var hint = /adapter|适配器/i.test(msg)
        ? '引擎初始化失败：拿不到 WebGPU 适配器。\n' +
          '最常见原因：浏览器 GPU 加速被禁用（Chrome 在 GPU 崩溃/更新后会自动关闭）。\n' +
          '▸ 打开 chrome://settings/system → 开启「使用图形加速模式（如果可用）」→ 重启浏览器\n' +
          '▸ 仍无效则访问 chrome://gpu 查看 Graphics Feature Status，或更新显卡驱动'
        : '引擎初始化失败：需要支持 WebGPU 的浏览器（Chrome/Edge 113+）';
      showError(hint, err);
      throw err;
    }
    global.viewer = viewer; // console 调试钩子

    // GPU validation 错误可视化：第一条 uncaptured error 即为整帧级联作废
    //（"Frame Encoder invalid due to a previous error"）的根因——弹红框直读，
    // 后续条目全为级联噪声，只 console 计数不再弹（防刷屏）。
    try {
      var gpuDevice = viewer.context && viewer.context.device;
      if (gpuDevice && gpuDevice.addEventListener) {
        var gpuFirstErrShown = false;
        var gpuErrCount = 0;
        gpuDevice.addEventListener('uncapturederror', function (ev) {
          gpuErrCount++;
          var msg = (ev.error && ev.error.message) || String(ev);
          console.error('[DemoUtils] GPU uncaptured error #' + gpuErrCount, msg);
          if (!gpuFirstErrShown) {
            gpuFirstErrShown = true;
            showError('WebGPU 校验错误（第 1 条 = 根因，后续为级联作废）', new Error(msg));
          } else {
            // 级联作废噪声不弹面板，但 harness 协议仍全量入列（首条即根因）
            recordHarnessError('GPU uncaptured error #' + gpuErrCount + '（级联作废）', ev.error);
          }
        });
      }
    } catch (gpuHookErr) { /* device 访问失败不阻塞示例 */ }

    // 底图（默认天地图：官方服务在大陆网络最稳；高德/OSM 仍可显式指定）。
    // token 不入库：resolveImageryPreset 运行时把 token 写进 {tdtToken} 占位符；
    // 没配置 token 时回退 gaode-sat 预设，左下角提示 + console.warn 一次。
    var imagery = opts.imagery === undefined ? 'tianditu' : opts.imagery;
    if (imagery !== 'none') {
      var choice;
      try {
        choice = resolveImageryPreset(imagery);
      } catch (presetErr) {
        // 预设解析的任何异常都不让示例页白屏：回退 gaode-sat 预设 + console.error + 错误面板
        //（showError 同步进 window.__errors，自动化 harness 协议仍可判失败）。
        console.error('[DemoUtils] 底图预设解析失败，回退高德卫星', presetErr);
        showError('底图预设解析失败，已回退高德卫星底图', presetErr);
        choice = {
          presetName: TOKEN_FALLBACK_PRESET,
          preset: IMAGERY_PRESETS[TOKEN_FALLBACK_PRESET],
          token: null,
          tokenSource: null,
          notice: null,
        };
      }
      if (choice.notice) {
        if (!startup._tokenFallbackWarned) {
          startup._tokenFallbackWarned = true;
          console.warn('[DemoUtils] ' + choice.notice);
        }
        showNotice(choice.notice);
      }
      var preset = choice.preset;
      if (typeof engine.XyzImageryProvider !== 'function') {
        console.error('[DemoUtils] engine.XyzImageryProvider 缺失，跳过底图加载');
      } else if (!viewer.globe || !viewer.globe.layers) {
        console.error('[DemoUtils] viewer.globe.layers 缺失，跳过底图加载');
      } else {
        // 预置里的 detectPlaceholderTile 开关在这里换成引擎的判定函数（见预设表注）。
        // 引擎版本没有这个静态属性时原样构造，等于不判定——旧行为。
        var params = preset;
        if (preset.detectPlaceholderTile
            && engine.XyzImageryProvider
            && typeof engine.XyzImageryProvider.isUniformLightGreyTile === 'function') {
          params = Object.assign({}, preset, {
            isPlaceholderTile: engine.XyzImageryProvider.isUniformLightGreyTile,
          });
        }
        viewer.globe.layers.addImageryProvider(new engine.XyzImageryProvider(params));
      }
    }

    // 初始视角
    var view = opts.view === undefined ? DEFAULT_VIEW : opts.view;
    if (view && engine.Cartesian3 && typeof engine.Cartesian3.fromDegrees === 'function') {
      viewer.camera.setView({
        destination: engine.Cartesian3.fromDegrees(view[0], view[1], view[2]),
      });
    }

    if (opts.fps !== false) createFPS();
    if (opts.title) showBadge(opts.title);

    // ── 质量自动档 + bench 协议(Saltline 技巧 7/12)──────────────
    // 动态 import(经典 script 兼容);检测失败保持默认 dpr,不阻塞页面。
    try {
      import('/src/core/QualityTier.ts')
        .then(function (m) {
          return m.detectQualityPreset();
        })
        .then(function (preset) {
          global.__QUALITY = preset;
          if (viewer && typeof viewer.setQualityDprCap === 'function') {
            viewer.setQualityDprCap(preset.dprCap);
          }
        })
        .catch(function (err) {
          console.error('QualityTier 检测失败(保持默认 dpr)', err);
        });
    } catch (err) {
      console.error('QualityTier 动态导入不可用', err);
    }
    // bench 模式:?bench=1 → 30s 后 window.__BENCH = {fps, medianMs, p99Ms, sampleCount}
    if (new URLSearchParams(location.search).get('bench') === '1') {
      setTimeout(function () {
        global.__BENCH = viewer && typeof viewer.getFrameStats === 'function'
          ? viewer.getFrameStats()
          : null;
      }, 30000);
    }
    global.__ready = true; // harness 协议：引擎初始化全部成功（此后 demo 逻辑错误仍会进 __errors）
    // 可选：等首屏瓦片稳下来再返回（缺省关）。__ready 语义与时机不动，结果另置 __SCENE_READY。
    if (opts.waitForScene) {
      global.__SCENE_READY = await whenSceneReady(viewer, {
        timeoutMs: opts.readyTimeoutMs === undefined ? 20000 : opts.readyTimeoutMs,
      });
    }
    return { viewer: viewer, engine: engine };
  }

  /**
   * 等待场景就绪（`viewer.scene.whenReady` 的薄封装；老引擎 / 无 scene 时返回 null）。
   * Promise 永不 reject，超时 / 销毁 / 停滞见引擎 SceneReadyResult。
   * @param {object} viewer
   * @param {object} [options] 引擎 SceneReadyOptions
   * @returns {Promise<object|null>}
   */
  function whenSceneReady(viewer, options) {
    var scene = viewer && viewer.scene;
    if (!scene || typeof scene.whenReady !== 'function') return Promise.resolve(null);
    return scene.whenReady(options);
  }

  /**
   * 解析容器参数：元素 / id 字符串 / 选择器。
   * @param {string|HTMLElement} [sel]
   * @returns {HTMLElement}
   */
  function resolveContainer(sel) {
    var el = sel || '#cesiumContainer';
    if (typeof el === 'string') {
      el = document.getElementById(el) || document.querySelector(el);
    }
    if (!el || !el.appendChild) {
      throw new Error('DemoUtils.startup: 未找到容器元素 ' +
        (typeof sel === 'string' ? sel : '#cesiumContainer'));
    }
    return el;
  }

  // ── URL 可用性探测 ────────────────────────────────────────────
  /**
   * 探测 URL 是否可用（示例页据此判断内网地形等依赖服务在不在线）。
   * 先发 HEAD：ok 即 true。下面两种情况都不直接定罪，改用 GET 复核一次并以 GET
   * 为准——HEAD 与 GET 都失败才判不可达：
   *   1) HEAD 有响应但不 ok 且不是 404——实测内网地形服务（192.168.0.200:7777）对
   *      HEAD …/layer.json 时好时坏（有时 405，GET 恒 200）；
   *   2) HEAD 的 fetch 抛错——网络异常，或响应缺 CORS 头被浏览器拦截导致的
   *      TypeError: Failed to fetch（可能只是 HEAD 被差别对待，GET 未必不通）。
   * HEAD 明确答 404（资源不存在，复核不会翻案）直接 false、不发 GET。永不 reject。
   * 两次请求都带 cache: 'no-store' 绕过缓存——默认策略下热缓存会把 HEAD 直接以 200
   * 应答（同 URL 的 GET 条目带 Cache-Control: max-age=3600），新鲜期内服务掉线仍判
   * 「可用」；绕过缓存后探测反映的是服务的实时状态。
   * 日志：两次都失败 console.warn 一条（含 HEAD / GET 各自结果）；复核通过、404
   * 只记 console.debug（服务在线时不产生告警）。
   * @param {string} url
   * @returns {Promise<boolean>} true = 可用；false = 404 / HEAD 与 GET 都失败
   */
  async function probeUrl(url) {
    var head;
    var headErr;
    try {
      // 与下方 GET 复核一致：no-store 绕过缓存（原因见上方说明）
      head = await fetch(url, { method: 'HEAD', cache: 'no-store' });
    } catch (err) {
      headErr = err;
    }
    if (!headErr) {
      if (head.ok) return true;
      if (head.status === 404) {
        console.debug('[DemoUtils] probeUrl：HEAD 404 → 判不可达（不发 GET 复核）：' + url);
        return false;
      }
    }

    // 走到这里 = HEAD 不 ok（非 404）或 HEAD 抛错：补发 GET 复核，以 GET 为准
    var headDesc = headErr
      ? '抛错(' + ((headErr && headErr.message) || headErr) + ')'
      : String(head.status);
    var get;
    var getErr;
    try {
      get = await fetch(url, { cache: 'no-store' });
    } catch (err) {
      getErr = err;
    }
    var getOk = !getErr && get.ok;
    var getDesc = getErr
      ? '抛错(' + ((getErr && getErr.message) || getErr) + ')'
      : String(get.status);
    var line = '[DemoUtils] probeUrl ' + (getOk ? '复核通过→判可用' : '判不可达') +
      '：HEAD ' + headDesc + '，GET 复核 ' + getDesc + ' → ' + url;
    // 复核通过不是告警（在线服务 HEAD 被拒是常态），只记 debug；两次都失败才 warn
    if (getOk) console.debug(line);
    else console.warn(line);
    return getOk;
  }

  // ── 可选配置加载：同目录 demo-config.js（本机私有，gitignored）─────
  /**
   * 自动加载与 demo-utils.js 同目录的 demo-config.js（本机私有配置，不入库）。
   * 不改 139 个示例页：demo-utils.js 由各页以经典同步 <script> 引入，执行期用
   * document.currentScript 取自身绝对 URL 推断同目录，再 document.write 同步插入
   * <script>（解析期写入 → 解析器阻塞执行，保证先于页面 module 脚本里的 startup()
   * 执行完毕，配置必已就绪）。
   * 失败行为：文件不存在（404）只会触发脚本元素 error 事件，不抛 JS 错误、不弹错误
   * 面板；demo-config.js 缺失时 window.CESIUMGPU_DEMO_CONFIG 为 undefined，按无 token
   * 走回退。页面已手动引入 demo-config.js 时不重复加载；拿不到自身 URL（打包改名）时
   * 直接跳过；解析结束后（defer / 动态加载）不能 document.write（会清空文档），改为
   * async=false 动态插入。
   */
  function loadOptionalDemoConfig() {
    if (typeof document === 'undefined' || !document) return;
    if (typeof document.querySelectorAll !== 'function') return;
    var scripts = document.querySelectorAll('script[src]');
    var self = document.currentScript;
    for (var i = 0; i < scripts.length; i++) {
      var src = scripts[i].src || '';
      if (/\/demo-config\.js(?:[?#]|$)/.test(src)) return; // 页面已手动引入，不重复加载
      if (!self && /\/demo-utils\.js(?:[?#]|$)/.test(src)) self = scripts[i];
    }
    if (!self || !self.src) return;
    var selfSrc = String(self.src);
    var configUrl = selfSrc.replace(/\/demo-utils\.js(?:[?#].*)?$/, '/demo-config.js');
    if (configUrl === selfSrc) return; // 文件名不是 demo-utils.js，无法推断同目录
    if (document.readyState === 'loading' && typeof document.write === 'function') {
      // 解析中：document.write 插入的经典脚本由解析器同步执行，时序有保证
      document.write('<script src="' + configUrl.replace(/"/g, '%22') + '"><\/script>');
      return;
    }
    // 解析已结束：document.write 会清空文档，只能动态插入；
    // 读配置发生在各页的 startup()（module 脚本，晚于本脚本），实际仍先于读取。
    if (document.head && typeof document.createElement === 'function') {
      var el = document.createElement('script');
      el.src = configUrl;
      el.async = false;
      document.head.appendChild(el);
    }
  }
  loadOptionalDemoConfig();

  // ── 导出 ───────────────────────────────────────────────────────
  global.DemoUtils = {
    startup: startup,
    showCode: showCode,
    showError: showError,
    showBadge: showBadge,
    showNotice: showNotice,
    toast: toast,
    createFPS: createFPS,
    whenSceneReady: whenSceneReady,
    highlight: highlight,
    probeUrl: probeUrl,
    resolveTiandituToken: resolveTiandituToken,
    resolveImageryPreset: resolveImageryPreset,
    TOKEN_MISSING_NOTICE: TOKEN_MISSING_NOTICE,
    IMAGERY_PRESETS: IMAGERY_PRESETS,
    DEFAULT_VIEW: DEFAULT_VIEW,
  };
})(window);
