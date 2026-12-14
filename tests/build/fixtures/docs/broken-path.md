# broken-path 反例

正文引用 `src/no/such/dir/NoSuchFile.ts` 与 `scripts/missing-script.mjs`。

对照（存在，不应报）：`src/index.ts`、`public/examples/01_imagery.html`。

通配与占位不算：`src/**/*.ts`、`src/<name>.ts`。
