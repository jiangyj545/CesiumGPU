// 夹具：干净工程——只有 math 层内自依赖，CLI 应退出 0
import { B } from './b';

export const A = B;
