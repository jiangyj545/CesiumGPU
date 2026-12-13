# 导出面快照（api-surface）

出口 `src/index.ts` 是纯 re-export 桶，导出面（谁被导出、类型签名长什么样）容易被误删或悄悄改坏。
本工具用 TypeScript Compiler API 静态解析入口（不做运行时 import），每个导出记录 `name / kind / file / line /
fingerprint`，并与基线快照比对，打印新增 / 移除 / 变化三组。

## 指纹怎么算

`fingerprint` = 导出符号「结构摘要」的 sha256 前 16 位，由 `serialize.mjs` 以 **Merkle 式摘要组合**生成：

- 每个类型节点先递归算出自己的 16 位摘要，父节点的文本只嵌子摘要、不嵌子树全文；于是内存与类型数量线性相关，
  真实入口（1491 导出）在 1GB 堆内 2–4 秒跑完。
- 展开的内容：成员名/可选性/修饰符（readonly、abstract、static、private/protected）、成员类型、调用/构造/索引签名、
  类型参数的约束与缺省、类型别名实参、类的实例侧与静态侧、枚举成员名与常量值（从 AST 读取）、命名空间成员。
- 递归遇到环记 `cyc`，不设深度上限（第 7 层以上的成员改型同样检出）。
- `.d.ts` / 仓库外声明的外部类型不展开成员，记 `ext:名字` + 实参摘要——lib 与依赖在两次运行间不变，展开无检测增益。

## 检测边界

- **能检出**：导出增删、kind 变化、任何类型可见的签名变化（成员增删改型、参数/返回类型、泛型约束、枚举成员名/值、
  命名空间成员、别名目标）。
- **不检出**：只改函数体 / 常量初值 / 静态成员的值（类型不可见）；外部 `.d.ts` 类型内部的变化。
  拿不到声明的符号进 `unknown` 列表（带 reason），不会被静默丢弃。
- **已知盲区（审查实测，如实列出）**：
  1. 外部类型只记 `ext:名字` 不带来源模块——两个同名外部类型会折叠：入口把 `Opt` 的 import 从 `./d1` 换成同名的 `./d2`，报 0 变化。
  2. 环标记是常量 `cyc` 不带祖先下标——`Root→A→B→T` 里把 `T.back` 从 `A` 改到 `B`（A/B/T 均未导出），报 0 变化。
  3. 仓库内的 `.d.ts` 也按外部类型处理（不展开成员）。
  4. `--entry` 指到仓库外时类型会全部塌成 `ext` 标记（rootDir 之外的声明一律视作外部）。
  5. TypeScript 版本升级可能让个别字面量 / opaque 文本漂移——升级后应重新生成基线并人工过一眼 diff。

## 用法

```bash
# 生成 / 刷新基线（确认导出面变化无误后执行一次，并把 baseline.json 一并提交）
npm run api:snapshot

# 比对当前源码与基线（只报告，退出码恒 0）
npm run api:report

# 未来想接入拦截时：存在 removed 才退出 1
node scripts/api-surface/snapshot.mjs report --baseline scripts/api-surface/baseline.json --strict
```

可选参数：`--entry <ts文件>`（默认 `src/index.ts`）、`--tsconfig <路径>`（缺省从入口目录向上查找）。
JSON 形状：`{ schemaVersion, entry, tsVersion, generatedAt, exportCount, exports[], unknown[] }`，`exports` 按 name 排序。
`npm run gate` 已把 `report` 接成非阻断步骤（`--skip-api-surface` 可跳）。

## 何时刷新基线

**只在确认导出面变化是有意为之之后刷新**：新增公开 API、刻意重命名/移除导出、或类型签名重构。
刷新后把 `baseline.json` 与源码改动一起提交；日常 CI / 本地门禁只跑 `report`，看到非空报告时人工判断。
