# docs-check 自检正确样例

链接：[引擎架构指南](../../../../docs/guides/architecture.md) 与 [README 锚点](../../../../README.md#功能矩阵)、[本文件锚点](#自检第一节)。

正文提到 `src/index.ts`、`scripts/docs-check.mjs`、`docs/guides/README.md` 均真实存在。

## 自检第一节

```bash
npm run typecheck
```

```ts
import { Viewer } from 'cesiumgpu';
```

内置子命令 `npm run stop` 不要求在 scripts 里声明。

## RTC_CENTER 说明

标题里的裸下划线（RTC_CENTER）按 GitHub 规则保留在 slug 里。

[跳到 RTC_CENTER](#rtc_center-说明)。
