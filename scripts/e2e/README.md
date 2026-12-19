# e2e — 真机端到端套件（Chrome + WebGPU）

把仓库里散落的真机检查收进统一入口：串行跑场景（同一时刻只有一个 vite、一个无头 Chrome），
统一结果格式与产物路径。CI 入口见 `.github/workflows/e2e.yml`（手动触发，self-hosted GPU runner）。

## 跑法

```bash
npm run e2e                                                        # 全部 7 个场景串行
npm run e2e -- --only scene-ready,diagnostics-zero-after-destroy   # 只跑指定场景
npm run e2e:list                                                   # 列出场景与 requires() 判定（不执行）
node scripts/e2e/run.mjs --json                                    # stdout 只输出最终 JSON（过程日志走 stderr）
```

退出码：0 = 全过（含 skipped）；1 = 任一场景失败；2 = 用法错误 / 内部异常；`--list` 恒 0。

## 统一结果

结果 JSON 落 `.omc/tmp/e2e/<时间戳>/result.json`：

```json
{
  "ok": true,
  "startedAt": "2026-12-15T00:00:00.000Z",
  "durationMs": 12345,
  "scenarios": [
    { "name": "scene-ready", "ok": true, "skipped": false, "durationMs": 4000, "details": {}, "error": null }
  ]
}
```

顶层 `ok` 为真要求所有场景 `ok` 为真（skipped 场景的 `ok` 也是 true，另带 `skipped: true` 与
`details.reason`）。每个场景文件统一实现 `{ name, requires(), run(ctx) }` 协议，
见 `scripts/e2e/scenarios/`。

## 场景

| 场景 | 验什么 | 前置 |
|---|---|---|
| `diag-roundtrip` | 薄封装 `scripts/diag-roundtrip.mjs`：真机 3 轮 Viewer 建毁 + 诊断归零（子脚本自带 vite/Chrome/清理；解析其 `.omc/tmp/diag-roundtrip/result.json`） | Chrome、GPU |
| `scene-ready` | 起 vite + 无头 Chrome 打开离线示例页 `public/examples/17_localImage.html`（`imagery:'none'`，影像层由页面自建本地单图 `/images/world.jpg`，仍覆盖影像层 settle 路径），等页面协议（`__DEMO_OK` / `__ready` / `__errors` / `window.viewer`），验本地图 HTTP 200，调 `window.viewer.scene.whenReady({ timeoutMs: 15000 })`，断言 `ready === true`、`waitedMs < 10000`、页面错误列表 `__errors` 为空（且清理干净） | Chrome、GPU |
| `diagnostics-zero-after-destroy` | 同页 `window.viewer.destroy()` 后 `viewer.getDiagnostics()`（本地单图影像，初始 1 个影像层）：`viewer.destroyed === true`、`scene.destroyed === true`、`initialized === false`、场景侧 9 个计数全 0、`primitives` 全 0、`taa/shadow` false、`leaks` 与 `errors` 为空 | Chrome |
| `lib-consumer` | spawn `scripts/smoke-lib-consumer.mjs`（dist-lib 消费者视角 9 项冒烟，含 esmNode）；解析 `.omc/tmp/consumer-smoke/result.json` 判 `pass === true` 与退出码 0 | `dist-lib/` 存在（否则 `skipped: true`，不算失败） |
| `no-webgpu-fallback` | 起 vite + 无头 Chrome 打开离线页 `public/examples/webgpu-support.html`，首次导航后（真起一次 Viewer）用 `Page.addScriptToEvaluateOnNewDocument` 删除 `navigator.gpu` 并二次导航：断言 `__SUPPORT.hasGpu === false`（反例自证，注入失效必红）、`supported === false`、`reason === 'no-navigator-gpu'`、`errorName === 'WebGPUInitError'`、`errorCode === 'no-navigator-gpu'`、`overlayText` 含「WebGPU」、`cdpErrors` 为空、`__CLEANUP.overlayGone === true`（destroy 清理提示层），且清理干净 | Chrome（无需真 WebGPU，注入后走降级分支） |
| `pbr-smoke` | 打开离线页 `public/examples/138_pbrMaterials.html`（程序化球阵 + 物理大气），等 `__pbr.ready === true`，断言 `__DEMO_OK`、`__errors` 为空，`__pbr.probe` 回读样件中心像素进 `details.probes` | Chrome、GPU |
| `device-lost-recover` | 打开离线页 `public/examples/device-lost.html`（首轮导航等就绪后注入 + 二次导航）：页面在丢失前已挂 **影像层 + 点实体 + 页面自挂 primitive + shadow caster**。包装 `GPUAdapter.requestDevice` 把 `device.lost` 换成可控 Promise（`defineProperty` 优先、`Proxy` 兜底），`__simulateDeviceLoss()` 触发丢失；断言注入自证 `__INJECTED === 1`（details 带 `injected`）、丢失前四类内容各 ≥1、`deviceLost===true` 且同时出现 `[data-gpu-lost]` 遮罩、停帧（0.8 s 后帧数不变）、页面延迟 2 s 自动 `viewer.recover()` 后 `__recovered === true` / 遮罩移除 / `deviceLost === false` / 帧数恢复增长、`__report.recovered` 含 `camera/lights/globe/imagery/entities`、`__report.needsRemount` 含 `primitives/shadowCasters`、恢复后影像层数不变且 `layers.renderLayer` 可渲染、实体仍在且可见、onRecover 重挂后 primitive 数与 caster 数恢复、重建的第二次 `requestDevice` 同被包装（`__lostCount >= 2`）、GPU 回读 3 像素非全黑、`__errors` 与 `cdpErrors` 为空 | Chrome、GPU（`device.lost` 由注入模拟；真驱动崩溃无法脚本触发，覆盖 lost 事件路径、设备重建、场景重挂） |

## 前置条件

- **Chrome / Edge**：`scene-ready` / `diagnostics-zero-after-destroy` 用 `E2E_BROWSER` 环境变量指定（缺省按
  Windows / macOS / Linux 常见路径探测）；子脚本 `diag-roundtrip` 认 `DIAG_BROWSER`、`smoke-lib-consumer` 认
  `SMOKE_LIB_BROWSER`。
- **Node >= 22**：需要全局 `WebSocket`（CDP 客户端走 `globalThis.WebSocket`；老 Node 会给出清晰报错）。
- **GPU + WebGPU**：无头 Chrome 以 `--headless=new --enable-unsafe-webgpu --no-sandbox --disable-gpu-sandbox`
  启动，独占 `--user-data-dir` profile。
- **离线可跑 / 本地资源**：`scene-ready` 与 `diagnostics-zero-after-destroy` 用 `public/examples/17_localImage.html`
  （本地单图影像），只依赖 `public/images/world.jpg` 与 `public/data/images/gugong.jpg` 两个本地静态资源——
  e2e 必须离线可跑，不依赖任何外网影像源；缺资源时 `requires()` 判 skip 并写明缺失路径。
- **dist-lib**：`lib-consumer` 需要先 `npm run build:lib`；`dist-lib/` 不存在时该场景 `skipped: true` 并写明原因。
- **WebGPU 降级分支**：`no-webgpu-fallback` 通过 `Page.addScriptToEvaluateOnNewDocument` 注入删除
  `navigator.gpu` 的脚本，验证无 WebGPU 时的能力检测、`WebGPUInitError` 与 `[data-gpu-error]` 提示层；
  不依赖真实 GPU 适配器（`no-adapter` 与 `device.lost` 只能由 fake-device 单测覆盖）。

## 产物与清理

- 场景的 workDir 为 `.omc/tmp/e2e/<时间戳>/<场景名>/`；**失败时保留**（`vite.log`、`chrome.log`、`error.txt`），
  成功且清理干净时删除；`profile-*` 目录无论成败都尽力删除。
- 清理只杀「CommandLine 含完整 `--user-data-dir=<绝对路径>`」的本套件 Chrome 进程（Windows 用 PowerShell
  `Win32_Process` 精确匹配），不碰用户自己的浏览器；非 Windows 平台跳过进程扫描（`processScanSkipped: true`）。
- 清理不干净（浏览器未退出 / 进程残留 / vite 未退出 / profile 未删除 / kill 报错）也判场景失败。
- 场景 `diag-roundtrip` 与 `lib-consumer` 的产物仍在各自子脚本的目录（`.omc/tmp/diag-roundtrip/`、
  `.omc/tmp/consumer-smoke/`）；e2e CI 只上传 `.omc/tmp/e2e/`，其中 `details` 已内嵌子脚本摘要。
