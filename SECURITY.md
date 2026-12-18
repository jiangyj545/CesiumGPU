# 安全策略（Security Policy）

## 支持的版本

| 版本 | 是否接收安全修复 |
|---|---|
| 0.1.x（当前开发版本，尚未在 npm 发布） | 是 |
| 更早版本 | 否 |

## 报告漏洞

**请勿通过公开 issue 披露漏洞细节或 PoC。** 推荐渠道：

1. **GitHub 私有安全公告（首选）**：在 GitHub 镜像仓（`jiangyj545/CesiumGPU`）的 Security → Advisories → "Report a vulnerability" 提交私有报告。
2. **gitee issue 兜底**：若 GitHub 渠道不可用，可在 gitee 主仓（`jiangyunjie/cesium-gpu`）提 issue 只写漏洞概要（影响范围与复现条件），**不要粘贴 PoC 或利用细节**，维护者会跟进并转移至私密渠道。

**联系邮箱待补充**：维护者专用安全联系邮箱待所有者补充后更新本文件；在此之前请使用上述渠道。

以上流程要求所有者在 GitHub 镜像仓开启 **Private vulnerability reporting**（Settings → Security → Private vulnerability reporting）。

## 报告内容建议

- 受影响的版本 / 提交号与运行环境（浏览器、OS、GPU 后端）；
- 问题类型与影响（例如资源泄漏、越界读取、注入、依赖供应链）；
- 最小复现步骤或 PoC（私密渠道中提供）；
- 是否已公开披露，以及期望的致谢署名方式。

## 响应与披露

- 我们会在收到报告后尽快确认，并在修复发布后于公告中致谢（如报告者同意）；
- 在修复发布前请勿公开披露细节；
- 依赖项许可证与第三方归属见 `CREDITS.md` 与 `NOTICE`；第三方素材的权利人异议请按 [CREDITS.md](CREDITS.md) 所记渠道提出。
