// cdp.mjs — 裸 CDP（Chrome DevTools Protocol）封装，零第三方依赖（全局 WebSocket / fetch / node:child_process）。
// 语义移植自 .omc/tmp/sc-verify/verify.py 的 Tab + ensure_chrome。
// 关键点：recv 超时 4 ms —— 50 ms 会把快速甩动用例的按住时长推到 0.4 s 惯性门槛附近（README「已知怪癖」）。

import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';

export const CDP_PORT = Number.parseInt(process.env.SC_CDP_PORT || '9561', 10);
export const CDP_PROFILE = process.env.SC_CDP_PROFILE || 'E:\\Temp\\sc_verify_profile';
const CHROME = process.env.SC_CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

export function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function httpJson(path, method = 'GET', timeoutMs = 10000) {
  const res = await fetch(`http://127.0.0.1:${CDP_PORT}${path}`, { method, signal: AbortSignal.timeout(timeoutMs) });
  return res.json();
}

// 拉起（或复用）独立调试 Chrome。探测失败属预期控制流（浏览器未起），不是吞错误。
export async function ensureChrome() {
  try {
    await httpJson('/json/version');
    return;
  } catch {
    // 未在运行 → 下方拉起
  }
  spawn(CHROME, [
    `--remote-debugging-port=${CDP_PORT}`,
    `--user-data-dir=${CDP_PROFILE}`,
    '--enable-unsafe-webgpu',
    '--no-first-run',
    '--window-size=1600,1000',
    '--remote-allow-origins=*',
    'about:blank',
    'about:blank',
  ], { detached: true, stdio: 'ignore' }).unref();
  for (let i = 0; i < 25; i++) {
    await sleep(1000);
    try {
      await httpJson('/json/version');
      return;
    } catch {
      // 还没就绪，继续等
    }
  }
  throw new Error(`Chrome ${CDP_PORT} 起不来（${CHROME}）`);
}

function connectWs(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    const timer = setTimeout(() => {
      try { ws.close(); } catch { /* 已关闭 */ }
      reject(new Error('CDP WebSocket 连接超时'));
    }, 30000);
    ws.addEventListener('open', () => { clearTimeout(timer); resolve(ws); });
    ws.addEventListener('error', () => {
      clearTimeout(timer);
      reject(new Error(`CDP WebSocket 连接失败（端口 ${CDP_PORT}）`));
    });
  });
}

// 新开标签并导航到 url（PUT /json/new?about:blank + Page.navigate，GET /json/new 会 405）。
export async function openTab(url) {
  const meta = await httpJson('/json/new?about:blank', 'PUT');
  const ws = await connectWs(meta.webSocketDebuggerUrl);
  const tab = new Tab(ws);
  await tab.call('Page.enable');
  await tab.call('Runtime.enable');
  await tab.keepAlive();
  if (url) await tab.call('Page.navigate', { url });
  return tab;
}

export const RECV_TIMEOUT_MS = 4; // 关键：4 ms（见文件头）

export class Tab {
  constructor(ws) {
    this.ws = ws;
    this.mid = 0;
    this.events = []; // [kind, text]
    this._buf = [];   // 提前到达的消息
    this._waiters = [];
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      const w = this._waiters.shift();
      if (w) w(msg);
      else this._buf.push(msg);
    });
    ws.addEventListener('close', () => {
      this._closed = true;
      // 唤醒所有等待者（返回 null，调用方按超时/断连处理）
      const waiters = this._waiters.splice(0);
      for (const w of waiters) w(null);
    });
  }

  // 带超时的单条消息读取；无消息返回 null。模拟 Python ws.settimeout(0.004) 的语义。
  _recv(timeoutMs) {
    if (this._buf.length) return Promise.resolve(this._buf.shift());
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        const i = this._waiters.indexOf(fn);
        if (i >= 0) this._waiters.splice(i, 1);
        resolve(null);
      }, timeoutMs);
      const fn = (msg) => { clearTimeout(timer); resolve(msg); };
      this._waiters.push(fn);
    });
  }

  _collect(msg) {
    const m = msg.method;
    if (m === 'Runtime.exceptionThrown') {
      const d = (msg.params || {}).exceptionDetails || {};
      const desc = (d.exception && d.exception.description) || d.text || '';
      this.events.push(['exception', String(desc).slice(0, 300)]);
    } else if (m === 'Runtime.consoleAPICalled') {
      const p = msg.params || {};
      if (p.type === 'error' || p.type === 'warning' || p.type === 'assert') {
        const txt = (p.args || []).map((a) => String(a.value !== undefined ? a.value : a.description).slice(0, 160)).join(' ');
        this.events.push([p.type, txt]);
      }
    } else if (m === 'Log.entryAdded') {
      const e = (msg.params || {}).entry || {};
      if (e.level === 'error' || e.level === 'warning') {
        this.events.push([`log:${e.level}`, `${String(e.text || '').slice(0, 200)} ${String(e.url || '').slice(0, 120)}`]);
      }
    }
  }

  async call(method, params = {}) {
    this.mid += 1;
    const id = this.mid;
    this.ws.send(JSON.stringify({ id, method, params }));
    const deadline = Date.now() + 30000;
    while (Date.now() < deadline) {
      const msg = await this._recv(15);
      if (msg === null) {
        if (this._closed) throw new Error(`${method}: 连接已断开`);
        continue; // 窗口内无消息，继续等响应
      }
      if (msg.id === id) {
        if (msg.error) throw new Error(`${method}: ${JSON.stringify(msg.error)}`);
        return msg.result || {};
      }
      this._collect(msg);
    }
    throw new Error(`${method}: 30s 无响应`);
  }

  // 纯消耗 wall-clock 时间并收集事件（不判错误），语义同 Python pump。
  async pump(seconds) {
    const end = Date.now() + seconds * 1000;
    while (Date.now() < end) {
      const remain = Math.max(1, end - Date.now());
      const msg = await this._recv(Math.min(15, remain));
      if (msg) this._collect(msg);
    }
  }

  async js(expr, awaitPromise = false) {
    const r = await this.call('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise });
    if (r.exceptionDetails) return { __exception: r.exceptionDetails.text || '' };
    return r.result ? r.result.value : undefined;
  }

  // 后台标签 rAF 会被饿杀：每段等待前重打（Python keep_alive 同款三连）。
  async keepAlive() {
    try {
      await this.call('Page.bringToFront');
      await this.call('Emulation.setFocusEmulationEnabled', { enabled: true });
      await this.call('Emulation.setWebLifecycleState', { state: 'active' });
    } catch (e) {
      console.warn(`[warn] keepAlive: ${e.message}`);
    }
  }

  async waitJs(expr, timeoutS, step = 1.0) {
    const end = Date.now() + timeoutS * 1000;
    let lastKeep = Date.now();
    while (Date.now() < end) {
      const v = await this.js(expr);
      if (v === true) return true;
      await this.pump(step);
      if (Date.now() - lastKeep > 6000) {
        await this.keepAlive();
        lastKeep = Date.now();
      }
    }
    return false;
  }

  async screenshot(path) {
    const r = await this.call('Page.captureScreenshot', { format: 'png' });
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, Buffer.from(r.data, 'base64'));
    return path;
  }

  // 画布中心点一下左键（避开左上角面板），语义同 Python canvas_click_center。
  async canvasClick() {
    const vp = (await this.js('({w: innerWidth, h: innerHeight})')) || { w: 1600, h: 1000 };
    const x = Math.round(vp.w * 0.5);
    const y = Math.round(vp.h * 0.55);
    await this.call('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
    await this.call('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
    await this.call('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
    return { x, y };
  }
}

// 关闭调试 Chrome（Browser.close）。浏览器已不在运行时仅提示、不报错。
export async function closeBrowser() {
  let ver;
  try {
    ver = await httpJson('/json/version');
  } catch {
    console.log('[closeBrowser] 浏览器已不在运行');
    return;
  }
  await new Promise((resolve) => {
    const ws = new WebSocket(ver.webSocketDebuggerUrl);
    ws.addEventListener('open', () => {
      ws.send(JSON.stringify({ id: 1, method: 'Browser.close' }));
      setTimeout(() => {
        try { ws.close(); } catch { /* 已关闭 */ }
        resolve();
      }, 500);
    });
    ws.addEventListener('error', () => resolve());
  });
}
