// serve.mjs — 零依赖静态文件服务（node:http），供浏览器加载 scripts/cesium-parity/ 下的 cesium_input.html。
// 仅用于 harness；不设缓存头（浏览器每次重新校验），根目录锁定为本目录。
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve, sep } from 'node:path';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json',
  '.png': 'image/png',
  '.css': 'text/css; charset=utf-8',
};

// 监听随机空闲端口（:0），返回 { url, close }。
export function startStaticServer(dir) {
  const root = resolve(dir);
  const server = createServer((req, res) => {
    (async () => {
      try {
        let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
        if (p === '/') p = '/cesium_input.html';
        const file = normalize(join(root, p));
        if (file !== root && !file.startsWith(root + sep)) {
          res.writeHead(403);
          res.end('forbidden');
          return;
        }
        const data = await readFile(file);
        res.writeHead(200, { 'content-type': MIME[extname(file).toLowerCase()] || 'application/octet-stream' });
        res.end(data);
      } catch {
        // readFile 失败（不存在/是目录）→ 404，属请求级控制流
        res.writeHead(404);
        res.end('not found');
      }
    })();
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({
      url: `http://127.0.0.1:${server.address().port}`,
      close: () => new Promise((r) => server.close(r)),
    }));
  });
}
