# 嵌套围栏样例

外层 4 反引号围栏（markdown 语言）里演示的内层 3 反引号 ts 块不是真实代码块，不应报 import-symbol。

````markdown
```ts
import { FakeNested } from 'cesiumgpu';
```
````
