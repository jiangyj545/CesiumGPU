import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // 纯 node 环境：数学库无 DOM / WebGPU 运行时依赖
    environment: "node",
    include: ["tests/**/*.spec.ts"],
    // 并行全量跑在外部 CPU/内存竞争下（同机浏览器视觉验证等）曾被 5s 默认
    // testTimeout 卡线：vitest 4.1.x 超时错误的 stack 被占位符覆盖为
    // "Error: STACK_TRACE_ERROR at task(...)"（GH#10872，makeTimeoutError
    // replace() 参数写反），报错无信息量且失败集随机。提到 60s（本仓最重
    // 用例 idle 473ms、28 核饱和负载实测拉伸仅 1.2x，60s ≈ 120x 余量；
    // stitchHysteresis 每用例 20-30s 覆写不受影响，按用例优先）。
    testTimeout: 60_000,
    hookTimeout: 30_000,
  },
});
