# broken-import 反例

```ts
import { NoSuchSymbol, Viewer } from 'cesiumgpu';
```

```javascript
import type { SeenButNotExported } from 'cesiumgpu';
```

```bash
import { NotCheckedHere } from 'cesiumgpu';
```
