# 多行导入样例

多行命名导入应整块匹配，MissingSymbolA 报在 import 起始行；注释掉的导入不检查。

```ts
import {
  Viewer,
  MissingSymbolA,
} from 'cesiumgpu';
```

```ts
// import { CommentGhost } from 'cesiumgpu';
```

```ts
/* import { BlockGhost } from 'cesiumgpu'; */
```
