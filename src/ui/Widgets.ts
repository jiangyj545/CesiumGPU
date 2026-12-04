/**
 * Widgets - 零外部框架依赖的纯 DOM/CSS 可复用三维 GIS 界面控件套件（Node/SSR 构造安全）。
 *
 * 包含 6 类高频控件：
 * 1. LayerTreeWidget     — 标准图层树（分组/显隐勾选/透明度滑杆）
 * 2. ViewCubeWidget      — 交互式视角立方体（前/后/左/右/顶/等轴测快捷切换）
 * 3. ContextMenuWidget   — 地图右键上下文菜单（自动防溢出定位）
 * 4. TimelineWidget      — 自定义演示时间轴（播放/暂停/进度条/步骤刻度）
 * 5. GeoPopupWidget      — 地理坐标锚定气泡弹窗
 * 6. RegionCaptureWidget — 鼠标拉框区域截图工具
 */

export interface LayerTreeNode {
  id: string;
  label: string;
  visible: boolean;
  opacity?: number;
  group?: string;
}

export class LayerTreeWidget {
  private readonly _nodes: LayerTreeNode[];
  private _el: HTMLElement | null = null;
  onToggle?: (id: string, visible: boolean) => void;
  onOpacity?: (id: string, opacity: number) => void;

  constructor(nodes: LayerTreeNode[]) {
    this._nodes = nodes.map((n) => ({ ...n, opacity: n.opacity ?? 1 }));
  }

  get nodes(): readonly LayerTreeNode[] {
    return this._nodes;
  }

  mount(container: HTMLElement): HTMLElement {
    const root = document.createElement('div');
    root.className = 'cg-widget-layer-tree';
    root.style.cssText =
      'background:rgba(10,18,30,.86);border:1px solid rgba(120,180,255,.3);border-radius:8px;padding:10px;color:#d8e8ff;font:12px/1.5 system-ui,sans-serif;min-width:210px;';
    const title = document.createElement('div');
    title.textContent = '图层树';
    title.style.cssText = 'font-weight:600;color:#8ee6ff;margin-bottom:6px;';
    root.appendChild(title);

    for (const node of this._nodes) {
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;align-items:center;gap:6px;margin:4px 0;';
      const chk = document.createElement('input');
      chk.type = 'checkbox';
      chk.checked = node.visible;
      chk.onchange = () => {
        node.visible = chk.checked;
        this.onToggle?.(node.id, node.visible);
      };
      const lbl = document.createElement('span');
      lbl.textContent = node.label;
      lbl.style.flex = '1';
      const slider = document.createElement('input');
      slider.type = 'range';
      slider.min = '0';
      slider.max = '1';
      slider.step = '0.05';
      slider.value = String(node.opacity ?? 1);
      slider.style.width = '64px';
      slider.oninput = () => {
        node.opacity = Number(slider.value);
        this.onOpacity?.(node.id, node.opacity);
      };
      row.append(chk, lbl, slider);
      root.appendChild(row);
    }

    container.appendChild(root);
    this._el = root;
    return root;
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
  }
}

export interface ViewCubePreset {
  id: 'top' | 'front' | 'back' | 'left' | 'right' | 'iso';
  label: string;
  headingDeg: number;
  pitchDeg: number;
}

export const VIEW_CUBE_PRESETS: readonly ViewCubePreset[] = [
  { id: 'top', label: '顶视', headingDeg: 0, pitchDeg: -89 },
  { id: 'front', label: '正北', headingDeg: 0, pitchDeg: -25 },
  { id: 'right', label: '正东', headingDeg: 90, pitchDeg: -25 },
  { id: 'back', label: '正南', headingDeg: 180, pitchDeg: -25 },
  { id: 'left', label: '正西', headingDeg: 270, pitchDeg: -25 },
  { id: 'iso', label: '等轴测', headingDeg: 45, pitchDeg: -35.264 },
];

export class ViewCubeWidget {
  private _el: HTMLElement | null = null;
  onViewSelect?: (preset: ViewCubePreset) => void;

  mount(container: HTMLElement): HTMLElement {
    const root = document.createElement('div');
    root.className = 'cg-widget-view-cube';
    root.style.cssText =
      'display:grid;grid-template-columns:repeat(3,46px);gap:4px;padding:8px;background:rgba(10,18,30,.86);border:1px solid rgba(120,180,255,.3);border-radius:8px;';
    for (const p of VIEW_CUBE_PRESETS) {
      const btn = document.createElement('button');
      btn.textContent = p.label;
      btn.style.cssText =
        'padding:5px 2px;font-size:11px;border-radius:4px;border:1px solid rgba(120,180,255,.35);background:rgba(30,65,110,.45);color:#dff0ff;cursor:pointer;';
      btn.onclick = () => this.onViewSelect?.(p);
      root.appendChild(btn);
    }
    container.appendChild(root);
    this._el = root;
    return root;
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
  }
}

export interface ContextMenuItem {
  id: string;
  label: string;
  onSelect: () => void;
}

export class ContextMenuWidget {
  private _el: HTMLElement | null = null;
  private readonly _items: ContextMenuItem[];

  constructor(items: ContextMenuItem[]) {
    this._items = [...items];
  }

  mount(container: HTMLElement): HTMLElement {
    const menu = document.createElement('div');
    menu.className = 'cg-widget-context-menu';
    menu.style.cssText =
      'position:absolute;display:none;z-index:9600;min-width:150px;background:rgba(10,18,30,.95);border:1px solid rgba(120,180,255,.35);border-radius:6px;padding:4px 0;color:#d8e8ff;font:12.5px/1.6 system-ui,sans-serif;box-shadow:0 6px 20px rgba(0,0,0,.55);';
    for (const item of this._items) {
      const row = document.createElement('div');
      row.textContent = item.label;
      row.style.cssText = 'padding:5px 12px;cursor:pointer;';
      row.onmouseenter = () => { row.style.background = 'rgba(92,207,255,.18)'; };
      row.onmouseleave = () => { row.style.background = 'transparent'; };
      row.onclick = () => {
        this.hide();
        item.onSelect();
      };
      menu.appendChild(row);
    }
    container.appendChild(menu);
    this._el = menu;
    return menu;
  }

  showAt(x: number, y: number, viewportW: number = 1280, viewportH: number = 720): void {
    if (!this._el) return;
    const left = Math.max(4, Math.min(viewportW - 170, x));
    const top = Math.max(4, Math.min(viewportH - this._items.length * 30 - 12, y));
    this._el.style.left = `${left}px`;
    this._el.style.top = `${top}px`;
    this._el.style.display = 'block';
  }

  hide(): void {
    if (this._el) this._el.style.display = 'none';
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
  }
}

export class TimelineWidget {
  private _el: HTMLElement | null = null;
  private _slider: HTMLInputElement | null = null;
  private _label: HTMLSpanElement | null = null;
  onPlayToggle?: () => void;
  onSeek?: (progress01: number) => void;

  mount(container: HTMLElement): HTMLElement {
    const bar = document.createElement('div');
    bar.className = 'cg-widget-timeline';
    bar.style.cssText =
      'display:flex;align-items:center;gap:10px;padding:8px 14px;background:rgba(10,18,30,.88);border:1px solid rgba(120,180,255,.3);border-radius:8px;color:#d8e8ff;font:12px/1.4 system-ui,sans-serif;';
    const btn = document.createElement('button');
    btn.textContent = '播放 / 暂停';
    btn.style.cssText =
      'padding:4px 10px;border-radius:5px;border:1px solid rgba(120,190,255,.4);background:rgba(40,100,180,.4);color:#fff;cursor:pointer;';
    btn.onclick = () => this.onPlayToggle?.();

    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = '0';
    slider.max = '1';
    slider.step = '0.002';
    slider.value = '0';
    slider.style.flex = '1';
    slider.oninput = () => this.onSeek?.(Number(slider.value));

    const lbl = document.createElement('span');
    lbl.textContent = '0.0s / 0.0s';
    lbl.style.minWidth = '88px';

    bar.append(btn, slider, lbl);
    container.appendChild(bar);
    this._el = bar;
    this._slider = slider;
    this._label = lbl;
    return bar;
  }

  update(timeSec: number, totalSec: number): void {
    if (this._slider && totalSec > 0) {
      this._slider.value = String(Math.max(0, Math.min(1, timeSec / totalSec)));
    }
    if (this._label) {
      this._label.textContent = `${timeSec.toFixed(1)}s / ${totalSec.toFixed(1)}s`;
    }
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
  }
}

export class GeoPopupWidget {
  private _el: HTMLElement | null = null;
  private _titleEl: HTMLElement | null = null;
  private _bodyEl: HTMLElement | null = null;

  mount(container: HTMLElement): HTMLElement {
    const box = document.createElement('div');
    box.className = 'cg-widget-geo-popup';
    box.style.cssText =
      'position:absolute;pointer-events:none;display:none;z-index:9200;transform:translate(-50%,-115%);min-width:160px;padding:8px 10px;background:rgba(8,16,28,.92);border:1px solid rgba(92,207,255,.55);border-radius:6px;color:#e6f4ff;font:12px/1.5 system-ui,sans-serif;box-shadow:0 4px 16px rgba(0,0,0,.5);';
    const title = document.createElement('div');
    title.style.cssText = 'font-weight:600;color:#8ee6ff;margin-bottom:2px;';
    const body = document.createElement('div');
    box.append(title, body);
    container.appendChild(box);
    this._el = box;
    this._titleEl = title;
    this._bodyEl = body;
    return box;
  }

  setContent(title: string, text: string): void {
    if (this._titleEl) this._titleEl.textContent = title;
    if (this._bodyEl) this._bodyEl.textContent = text;
  }

  updateScreenPosition(x: number, y: number, visible: boolean): void {
    if (!this._el) return;
    if (!visible || !Number.isFinite(x) || !Number.isFinite(y)) {
      this._el.style.display = 'none';
      return;
    }
    this._el.style.left = `${x}px`;
    this._el.style.top = `${y}px`;
    this._el.style.display = 'block';
  }

  destroy(): void {
    this._el?.remove();
    this._el = null;
  }
}

export interface CaptureRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** 裁切画布指定矩形区域并导出 PNG DataURL。 */
export function captureCanvasRegion(sourceCanvas: HTMLCanvasElement, rect: CaptureRect): string {
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  const off = document.createElement('canvas');
  off.width = w;
  off.height = h;
  const ctx = off.getContext('2d');
  if (!ctx) {
    throw new Error('captureCanvasRegion: failed to acquire 2D canvas context');
  }
  ctx.drawImage(sourceCanvas, rect.x, rect.y, w, h, 0, 0, w, h);
  return off.toDataURL('image/png');
}

/** 区域框选截图控件：校验并规范化用户拖拽的屏幕矩形。 */
export class RegionCaptureWidget {
  static normalizeRect(x0: number, y0: number, x1: number, y1: number): CaptureRect {
    return {
      x: Math.min(x0, x1),
      y: Math.min(y0, y1),
      width: Math.abs(x1 - x0),
      height: Math.abs(y1 - y0),
    };
  }
}
