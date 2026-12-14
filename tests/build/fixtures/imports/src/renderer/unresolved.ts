// 夹具：解析不到的相对导入——必须报「无法解析」而不是忽略
import { X } from './missing-module';

export const U = X;
