// 夹具：import type 跨层——类型依赖同样算依赖，应被抓
import type { G } from '../scene/Globe';

export type Kind = typeof G;
