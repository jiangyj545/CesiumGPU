/**
 * 空间分析后台统一访问层（spatial-client.js）
 * ============================================================
 * 10 个空间分析示例页共用的离线地图服务后台访问层（FastAPI，
 * 基址 http://localhost:8892/api/v1/spatial）。统一解决三件事：
 *   1. 在线探测 + TTL 缓存：后台不在时交互请求立刻失败回退，
 *      不再每次交互吃满 30 s 超时；
 *   2. 统一超时 / 外部取消 / HTTP 状态码 / 响应信封校验，
 *      把 7 个 POST 端点（buffer/profile/viewshed/submerge/skyline/
 *      probing/route）的访问收敛成一个 post()；
 *   3. 统一「模式标签」着色与中文错误文案。
 *
 * 本文件为普通脚本（非 module），IIFE 挂载 window.SpatialClient，
 * 自身不 import 引擎、不做 DOM 自动渲染、不自动探测（probe 由页面
 * 显式调用）、不依赖 localStorage。
 *
 * ── 页面接入骨架 ─────────────────────────────────────────────
 * <script src="./js/demo-utils.js"></script>
 * <script src="./js/spatial-client.js"></script>  ← 放 demo-utils 之后、module 之前
 * <script type="module">
 *   const SC = window.SpatialClient;
 *   const modeEl = document.getElementById('mode');        // 页面自己的状态标签
 *   const up = await SC.probe();                           // 页面加载时显式探测一次
 *   SC.setMode(modeEl, up ? '后台在线' : '后台离线（本地回退）', up);
 *   try {
 *     const result = await SC.post('buffer', { center: [116.39, 39.9], radius: 1000 });
 *   } catch (err) {
 *     console.warn(SC.describeError(err), err);
 *   }
 * </script>
 *
 * ── API 一览 ─────────────────────────────────────────────────
 * SpatialClient.BASE                API 基址字符串（默认
 *                                   'http://localhost:8892/api/v1/spatial'；
 *                                   脚本加载时读一次 window.SPATIAL_API_BASE 覆盖）
 * SpatialClient.SpatialClientError  统一错误类（.reason / .status）
 * SpatialClient.DEFAULT_TIMEOUT_MS  请求默认超时 30000
 * SpatialClient.PROBE_TIMEOUT_MS    探测超时 1500
 * SpatialClient.UP_TTL_MS           探到在线后缓存有效期 60000
 * SpatialClient.DOWN_TTL_MS         探到离线后缓存有效期 15000
 * SpatialClient.probe(options?)     async 探测 -> Promise<boolean>
 *                                   ({force?:boolean}={})；并发合并；永不抛错
 * SpatialClient.isUp()              同步读缓存（过期/未知 -> true 乐观放行）
 * SpatialClient.status()            {up, ageMs, endpoints} 只读快照
 * SpatialClient.post(path, body, options?)  async -> result（只返回信封内 result）
 * SpatialClient.get(path, options?)         async -> result（options.params 拼 query）
 * SpatialClient.setMode(el, text, up)       标签文本 + 在线绿 #7CFC9A /
 *                                           离线橙 #FFB74D / null·undefined 不改色
 * SpatialClient.describeError(err)          错误 -> 中文短句
 *
 * options（post/get 通用）：{ timeoutMs?:number, signal?:AbortSignal,
 *                            params?:object（仅 get 生效） }
 *
 * ── 错误 reason 表（SpatialClientError.reason / .status） ────
 *   'down'     缓存判定后台离线，未发网络即失败   status=null（缓存不变）
 *   'timeout'  请求超时（自己的 AbortController）status=null（缓存记离线）
 *   'network'  fetch 网络层失败 / TypeError      status=null（缓存记离线）
 *   'http'     HTTP 状态非 2xx                   status=HTTP 状态码（缓存记在线）
 *   'envelope' 响应非 JSON / success!==true /
 *              缺 result 字段                    status=null（缓存记在线）
 *   'invalid'  参数非法：path 非字符串 /
 *              body 无法 JSON.stringify          status=null（缓存不变）
 *   外部 signal 取消：原样重新抛出 AbortError（DOMException），不改缓存。
 */
(function () {
  'use strict';

  var root = typeof window !== 'undefined' ? window : globalThis;

  /** 请求默认超时（毫秒） */
  var DEFAULT_TIMEOUT_MS = 30000;
  /** 探测请求超时（毫秒） */
  var PROBE_TIMEOUT_MS = 1500;
  /** 探到在线后的缓存有效期（毫秒） */
  var UP_TTL_MS = 60000;
  /** 探到离线后的缓存有效期（毫秒），期内请求直接回退、不发网络 */
  var DOWN_TTL_MS = 15000;

  var DEFAULT_BASE = 'http://localhost:8892/api/v1/spatial';
  /** API 基址：脚本加载时读一次 window.SPATIAL_API_BASE 覆盖，非空字符串才生效 */
  var BASE = typeof root.SPATIAL_API_BASE === 'string' && root.SPATIAL_API_BASE.length > 0
    ? root.SPATIAL_API_BASE
    : DEFAULT_BASE;

  /**
   * 统一错误类。
   * .name === 'SpatialClientError'；
   * .reason ∈ 'down'|'timeout'|'http'|'envelope'|'network'|'invalid'；
   * .status 仅 reason==='http' 时为 HTTP 状态码，其余为 null。
   */
  class SpatialClientError extends Error {
    constructor(message, reason, status) {
      super(message);
      this.name = 'SpatialClientError';
      this.reason = reason;
      this.status = typeof status === 'number' ? status : null;
    }
  }

  /** 在线状态缓存：up=null 表示尚未探到任何结果 */
  var cache = { up: null, at: 0, endpoints: null };
  /** 进行中的探测 Promise（并发合并用） */
  var probePromise = null;

  /** 缓存是否仍在有效期内（up 按 UP_TTL_MS / down 按 DOWN_TTL_MS） */
  function cacheFresh() {
    if (cache.up === null) return false;
    var ttl = cache.up ? UP_TTL_MS : DOWN_TTL_MS;
    return (Date.now() - cache.at) < ttl;
  }

  /** 写缓存的时间戳部分（up 值由调用方给定） */
  function mark(up) {
    cache.up = up;
    cache.at = Date.now();
  }

  /** 构造 AbortError（浏览器是 DOMException；无 DOMException 环境退化为 Error 改名） */
  function createAbortError(message) {
    if (typeof DOMException === 'function') {
      return new DOMException(message || 'The operation was aborted.', 'AbortError');
    }
    var err = new Error(message || 'The operation was aborted.');
    err.name = 'AbortError';
    return err;
  }

  /** 判断一个错误是否为 AbortError（按 name，跨 DOMException/Error 两种形态） */
  function isAbortError(err) {
    return Boolean(err) && err.name === 'AbortError';
  }

  /** 取错误的 message 文案（无 message 时退化为 String(err)） */
  function errorMessage(err) {
    return err && typeof err.message === 'string' && err.message ? err.message : String(err);
  }

  /** 拼最终请求 URL：BASE 去尾部斜杠 + path 去头部斜杠 */
  function buildUrl(path) {
    return BASE.replace(/\/+$/, '') + '/' + String(path).replace(/^\/+/, '');
  }

  /**
   * 把 params 对象拼成 query string（undefined/null 值跳过，键值均 encodeURIComponent）。
   * @param {object} params
   * @returns {string} 形如 'limit=20000&name=a%20b'；无有效参数返回 ''
   */
  function buildQuery(params) {
    var parts = [];
    for (var key in params) {
      if (!Object.prototype.hasOwnProperty.call(params, key)) continue;
      var value = params[key];
      if (value === undefined || value === null) continue;
      parts.push(encodeURIComponent(String(key)) + '=' + encodeURIComponent(String(value)));
    }
    return parts.join('&');
  }

  /** 参数校验：path 必须是非空字符串，否则抛 reason 'invalid' */
  function assertPath(path) {
    if (typeof path !== 'string' || path.length === 0) {
      throw new SpatialClientError('path 必须是非空字符串', 'invalid');
    }
  }

  /** body 序列化：无法 JSON.stringify 时抛 reason 'invalid' */
  function stringifyBody(body) {
    try {
      return JSON.stringify(body);
    } catch (err) {
      throw new SpatialClientError('请求体无法序列化为 JSON：' + errorMessage(err), 'invalid');
    }
  }

  /**
   * 真正发探测请求：GET `${BASE}/health`，超时 PROBE_TIMEOUT_MS。
   * 契约要求 probe 永不抛错——网络错误/超时/解析失败都落在返回值
   * false 与缓存 up=false 里（结构性结果，非吞错）。
   * @returns {Promise<boolean>}
   */
  async function doProbe() {
    var controller = new AbortController();
    var timer = setTimeout(function () { controller.abort(); }, PROBE_TIMEOUT_MS);
    try {
      // `_ts` 防服务端响应缓存：离线地图服务的 cache 中间件会按「路径+query」缓存 GET 响应并
      // 原样重放首次响应的头——若首个请求不带 Origin（curl/探测脚本），缓存里就没有 CORS 头，
      // 之后浏览器读响应被拦、探测恒为离线（2026-12-01 联调实证）。带时间戳即永不命中。
      var probeUrl = buildUrl('health') + '?_ts=' + Date.now();
      var resp = await fetch(probeUrl, { method: 'GET', signal: controller.signal });
      var json = null;
      try {
        json = await resp.json();
      } catch (err) {
        json = null; // 探测响应非 JSON → 按不可用处理（结果记入返回值与缓存，见函数 JSDoc）
      }
      var up = Boolean(resp && resp.ok && json && typeof json === 'object' && json.success === true);
      cache.up = up;
      cache.at = Date.now();
      cache.endpoints = up && json && Array.isArray(json.endpoints) ? json.endpoints : null;
      return up;
    } catch (err) {
      // 网络错误 / 探测超时：契约要求 probe 永不抛错 → 记离线并返回 false
      cache.up = false;
      cache.at = Date.now();
      cache.endpoints = null;
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * 探测后台在线状态。
   * @param {{force?:boolean}=} [options] force=true 跳过缓存强制发探测请求
   * @returns {Promise<boolean>} 在线为 true；失败/离线为 false；永不 reject
   *   - force=false 且缓存未过期（在线 UP_TTL_MS / 离线 DOWN_TTL_MS）→ 直接返回缓存，不发请求；
   *   - 探测进行中再次调用返回同一个 Promise（并发合并）；
   *   - 成功（resp.ok 且 success===true）记缓存 up=true 并记下 endpoints（数组或 null）。
   */
  function probe(options) {
    var opts = options || {};
    var force = opts.force === true;
    if (!force && cacheFresh()) {
      return Promise.resolve(cache.up === true);
    }
    if (probePromise) return probePromise; // 并发合并：进行中直接复用
    probePromise = doProbe().then(
      function (up) {
        probePromise = null;
        return up;
      },
      function (err) {
        // doProbe 内部已全量兜底，此分支理论不可达；防御性记离线并返回 false
        probePromise = null;
        cache.up = false;
        cache.at = Date.now();
        return false;
      }
    );
    return probePromise;
  }

  /**
   * 同步读在线缓存。
   * @returns {boolean} 缓存过期或尚未探测（up===null）→ true（乐观放行，
   *   让首次请求照常发出，由请求结果定夺）；缓存有效 → 缓存值。
   */
  function isUp() {
    if (cache.up === null) return true;
    var ttl = cache.up ? UP_TTL_MS : DOWN_TTL_MS;
    if (Date.now() - cache.at >= ttl) return true;
    return cache.up;
  }

  /**
   * 读在线状态只读快照。
   * @returns {{up:boolean|null, ageMs:number, endpoints:string[]|null}}
   *   up：null=未探测；ageMs：距上次状态刷新的毫秒数；endpoints：探到的端点表。
   */
  function status() {
    return { up: cache.up, ageMs: Date.now() - cache.at, endpoints: cache.endpoints };
  }

  /**
   * post/get 共用请求核心。语义：
   *   1. isUp()===false → 不发网络，立刻抛 reason 'down'；
   *   2. 自己的 AbortController + setTimeout(timeoutMs)；外部 signal 已取消或随后
   *      取消 → 跟随 abort；
   *   3. 网络层失败 → 'network'（缓存记离线）；自己的超时 → 'timeout'（缓存记离线）；
   *      外部取消 → 原样重新抛出 AbortError，不改缓存；
   *   4. !resp.ok → 'http'（status=HTTP 状态码，文案尽量取 json.error.message，
   *      缓存记在线）；
   *   5. 解析失败 / success!==true / 缺 result → 'envelope'（缓存记在线）；
   *   6. 成功 → 缓存记在线，返回信封内的 result；
   *   7. path 非字符串 / body 无法序列化 → 'invalid'（本地校验，零网络开销）。
   * @param {'GET'|'POST'} method
   * @param {string} path 端点名，如 'buffer'
   * @param {unknown} body POST 请求体（JSON.stringify 后发送）
   * @param {{timeoutMs?:number, signal?:AbortSignal, params?:object}=} [options]
   * @returns {Promise<object>} 信封内的 result 对象
   * @throws {SpatialClientError} reason 见上；外部取消时抛 AbortError
   */
  async function request(method, path, body, options) {
    // 7. 本地参数校验（先于一切，含先于离线快判）
    assertPath(path);
    var opts = options || {};
    var payload = null;
    if (method === 'POST') payload = stringifyBody(body);

    var timeoutMs = typeof opts.timeoutMs === 'number' && isFinite(opts.timeoutMs) && opts.timeoutMs > 0
      ? opts.timeoutMs
      : DEFAULT_TIMEOUT_MS;
    var external = opts.signal && typeof opts.signal.addEventListener === 'function' ? opts.signal : null;

    // 外部 signal 发起前已取消 → 直接抛 AbortError（不改缓存）
    if (external && external.aborted) {
      throw createAbortError('请求在发出前已被外部取消');
    }

    // 1. 缓存判定离线 → 不发网络，立刻失败回退
    if (!isUp()) {
      throw new SpatialClientError('后台离线（最近探测不可达）', 'down');
    }

    var url = buildUrl(path);
    if (method === 'GET' && opts.params && typeof opts.params === 'object') {
      var qs = buildQuery(opts.params);
      if (qs) url += (url.indexOf('?') === -1 ? '?' : '&') + qs;
    }

    var headers = { 'Accept': 'application/json' };
    var fetchInit = { method: method, headers: headers };
    if (method === 'POST') {
      headers['Content-Type'] = 'application/json';
      fetchInit.body = payload;
    }

    var controller = new AbortController();
    fetchInit.signal = controller.signal;
    var timedOut = false;
    var timer = setTimeout(function () {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
    var onExternalAbort = function () { controller.abort(); };
    if (external) external.addEventListener('abort', onExternalAbort);

    var resp;
    try {
      resp = await fetch(url, fetchInit);
    } catch (err) {
      if (isAbortError(err)) {
        if (external && external.aborted) {
          // 3. 外部取消：原样重新抛出 AbortError，不改缓存
          throw err;
        }
        if (timedOut) {
          // 3. 自己的超时 → 'timeout'，缓存记离线
          mark(false);
          throw new SpatialClientError('后台请求超时（' + timeoutMs + ' ms）', 'timeout');
        }
      }
      // 3. 网络层失败（TypeError / Failed to fetch 等）→ 'network'，缓存记离线
      mark(false);
      throw new SpatialClientError('网络请求失败：' + errorMessage(err), 'network');
    } finally {
      clearTimeout(timer);
      if (external) external.removeEventListener('abort', onExternalAbort);
    }

    // 4. HTTP 非 2xx → 'http'（后台在线，缓存记 up）
    if (!resp.ok) {
      var serverMessage = null;
      try {
        var errJson = await resp.json();
        if (errJson && errJson.error && typeof errJson.error.message === 'string' && errJson.error.message) {
          serverMessage = errJson.error.message;
        }
      } catch (ignored) {
        serverMessage = null; // 错误体非 JSON 属预期，退回 'HTTP <status>' 默认文案
      }
      mark(true);
      throw new SpatialClientError(serverMessage || ('HTTP ' + resp.status), 'http', resp.status);
    }

    // 5. 信封校验（解析失败 / success!==true / 缺 result）→ 'envelope'（后台在线）
    var json = null;
    try {
      json = await resp.json();
    } catch (err) {
      mark(true);
      throw new SpatialClientError('响应不是合法 JSON：' + errorMessage(err), 'envelope');
    }
    if (!json || typeof json !== 'object' || json.success !== true ||
        json.result === undefined || json.result === null) {
      mark(true);
      var envMessage = json && json.error && typeof json.error.message === 'string' && json.error.message
        ? json.error.message
        : '响应缺少 result 字段';
      throw new SpatialClientError(envMessage, 'envelope');
    }

    // 6. 成功 → 缓存记在线，只返回 result
    mark(true);
    return json.result;
  }

  /**
   * POST 一个分析端点。
   * @param {string} path 端点名（buffer/profile/viewshed/submerge/skyline/probing/route）
   * @param {unknown} body 请求体对象（JSON 序列化后发送）
   * @param {{timeoutMs?:number, signal?:AbortSignal}=} [options]
   * @returns {Promise<object>} 信封内的 result 对象
   * @throws {SpatialClientError} 见 request() 的语义说明
   */
  function post(path, body, options) {
    return request('POST', path, body, options);
  }

  /**
   * GET 一个端点。
   * @param {string} path 端点名
   * @param {{timeoutMs?:number, signal?:AbortSignal, params?:object}=} [options]
   *   params 对象拼 query string（键值均 encodeURIComponent，undefined/null 跳过）
   * @returns {Promise<object>} 信封内的 result 对象
   * @throws {SpatialClientError} 见 request() 的语义说明
   */
  function get(path, options) {
    return request('GET', path, undefined, options);
  }

  /**
   * 更新模式标签（页面自己的状态元素）。
   * @param {HTMLElement} el 目标元素
   * @param {string} text 写入 textContent 的文本
   * @param {boolean|null|undefined} up true→绿色 #7CFC9A；false→橙色 #FFB74D；
   *   null/undefined→不改变颜色（其余值清空着色）
   * @returns {undefined}
   */
  function setMode(el, text, up) {
    if (!el) return undefined;
    el.textContent = text;
    if (up === true) {
      el.style.color = '#7CFC9A';
    } else if (up === false) {
      el.style.color = '#FFB74D';
    } else if (up !== null && up !== undefined) {
      el.style.color = '';
    }
    return undefined;
  }

  /**
   * 把错误转成中文短句（给模式标签 / toast 用）。
   * @param {unknown} err 任意抛出值
   * @returns {string} SpatialClientError 按 reason：down→'后台离线'；
   *   timeout→'后台超时'；http→'HTTP <status>' +（有的话）' · ' + 服务端 message；
   *   envelope/network/invalid→err.message；其他 Error→err.message；非 Error→String(err)
   */
  function describeError(err) {
    if (err instanceof SpatialClientError) {
      if (err.reason === 'down') return '后台离线';
      if (err.reason === 'timeout') return '后台超时';
      if (err.reason === 'http') {
        var base = 'HTTP ' + err.status;
        return err.message ? base + ' · ' + err.message : base;
      }
      return err.message || String(err);
    }
    if (err instanceof Error) return err.message;
    return String(err);
  }

  root.SpatialClient = {
    BASE: BASE,
    SpatialClientError: SpatialClientError,
    DEFAULT_TIMEOUT_MS: DEFAULT_TIMEOUT_MS,
    PROBE_TIMEOUT_MS: PROBE_TIMEOUT_MS,
    UP_TTL_MS: UP_TTL_MS,
    DOWN_TTL_MS: DOWN_TTL_MS,
    probe: probe,
    isUp: isUp,
    status: status,
    post: post,
    get: get,
    setMode: setMode,
    describeError: describeError,
  };
})();
