// Finds whole people (also students looking down or turned away), off the main thread.
import { ObjectDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const ready = (async () => {
  // MediaPipe loads its wasm glue with importScripts(), which module workers lack: preload and run it ourselves
  const code = await (await fetch(WASM + "/vision_wasm_internal.js")).text();
  self.importScripts = () => (0, eval)(code);
  const vision = await FilesetResolver.forVisionTasks(WASM);
  return ObjectDetector.createFromOptions(vision, {
    baseOptions: {modelAssetPath: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite", delegate: "CPU"},
    runningMode: "IMAGE", scoreThreshold: 0.3, categoryAllowlist: ["person"], maxResults: 100,
  });
})();
ready.then(() => postMessage({ready: true}), e => postMessage({error: String(e?.message || e)}));

onmessage = async ({data: {id, bitmap, levels}}) => {
  try {
    const det = await ready;
    const W = bitmap.width, H = bitmap.height, out = [];
    for (const g of levels) {
      const cols = g, rows = Math.max(1, Math.round(g * H / W));
      const tw = W / cols, th = H / rows, pad = g === 1 ? 0 : 0.25;
      for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
        const x0 = Math.max(0, (i - pad) * tw), y0 = Math.max(0, (j - pad) * th);
        const x1 = Math.min(W, (i + 1 + pad) * tw), y1 = Math.min(H, (j + 1 + pad) * th);
        const cw = Math.round(x1 - x0), ch = Math.round(y1 - y0);
        const tile = new OffscreenCanvas(cw, ch);
        tile.getContext('2d').drawImage(bitmap, x0, y0, cw, ch, 0, 0, cw, ch);
        const img = tile.transferToImageBitmap();
        for (const d of det.detect(img).detections) {
          const b = d.boundingBox;
          out.push({x: b.originX + x0, y: b.originY + y0, w: b.width, h: b.height, score: d.categories[0].score});
        }
        img.close();
      }
    }
    bitmap.close();
    // the same person found in several tiles: keep the surest box
    out.sort((a, b) => b.score - a.score);
    const people = [];
    for (const b of out) if (!people.some(k => iou(k, b) > 0.4)) people.push(b);
    postMessage({id, people});
  } catch (e) { postMessage({id, error: String(e?.message || e)}); }
};

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const i = ix * iy;
  return i / (a.w * a.h + b.w * b.h - i);
}
