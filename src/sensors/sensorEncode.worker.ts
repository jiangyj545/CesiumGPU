/**
 * sensorEncode.worker.ts —— SensorCam 异步编码 Web Worker。
 *
 * 接收以 transferable 零拷贝传入的原始帧缓冲（RGB RGBA、depth32float、normal rgba16float、
 * stereo 右目 RGB/depth），在后台线程执行 PNG 编码、深度线性化、法向 f16→f32 解码
 * 与 base64 编码，并将解码后的 Float32Array 底层 ArrayBuffer 以 transferable 零拷贝传回主线程。
 */

import { processEncodeJob } from './sensorEncodeCore';
import type { EncodeWorkerMessage, EncodeWorkerResponse } from './sensorEncodeCore';

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<EncodeWorkerMessage>) => void) | null;
  postMessage: (msg: EncodeWorkerResponse, transfer?: Transferable[]) => void;
};

workerScope.onmessage = (ev: MessageEvent<EncodeWorkerMessage>) => {
  const msg = ev.data;
  void (async () => {
    try {
      const { result, transfers } = await processEncodeJob(msg.job);
      workerScope.postMessage({ id: msg.id, ok: true, result }, transfers);
    } catch (err) {
      workerScope.postMessage({
        id: msg.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  })();
};
