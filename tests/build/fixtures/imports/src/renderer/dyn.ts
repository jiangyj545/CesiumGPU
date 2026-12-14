// 夹具：动态 import 跨层（renderer only:[math]）——应被抓
export async function loadWater() {
  return import('../scene/Water');
}
