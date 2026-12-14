// 夹具：import 解析到 src/ 之外的真实文件——归虚拟层 @outside，必须被白名单拦截且可安全排序
import { Z } from '../../outside-dep';

export const O = Z;
