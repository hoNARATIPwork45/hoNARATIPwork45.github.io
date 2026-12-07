// Face detection off the main thread, so the camera picture never stutters.
import { FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const ready = (async () => {
  // MediaPipe loads its wasm glue with importScripts(), which module workers lack: preload and run it ourselves
  const code = await (await fetch(WASM + "/vision_wasm_internal.js")).text();
  self.importScripts = () => (0, eval)(code);
  const vision = await FilesetResolver.forVisionTasks(WASM);
  return FaceDetector.createFromOptions(vision, {
    baseOptions: {modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite", delegate: "CPU"},
    runningMode: "IMAGE", minDetectionConfidence: 0.3,
  });
})();
ready.then(() => postMessage({ready: true}), e => postMessage({error: String(e?.message || e)}));

onmessage = async ({data: {id, bitmap, levels, minConf}}) => {
  try {
    const det = await ready;
    const W = bitmap.width, H = bitmap.height, out = [];
    for (const g of levels) {
      const cols = g, rows = Math.max(1, Math.round(g * H / W));
      const tw = W / cols, th = H / rows, pad = g === 1 ? 0 : 0.2;
      for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
        const x0 = Math.max(0, (i - pad) * tw), y0 = Math.max(0, (j - pad) * th);
        const x1 = Math.min(W, (i + 1 + pad) * tw), y1 = Math.min(H, (j + 1 + pad) * th);
        const cw = Math.round(x1 - x0), ch = Math.round(y1 - y0);
        const tile = new OffscreenCanvas(cw, ch);
        tile.getContext('2d').drawImage(bitmap, x0, y0, cw, ch, 0, 0, cw, ch);
        const img = tile.transferToImageBitmap();
        for (const d of det.detect(img).detections) {
          const b = d.boundingBox, s = d.categories[0].score;
          if (s < minConf || b.width < 10) continue;
          out.push({x: b.originX + x0, y: b.originY + y0, w: b.width, h: b.height, score: s});
        }
        img.close();
      }
    }
    // second opinion: re-check each candidate in close-up crops at three zooms; all must agree.
    // One zoom alone still let through floor boards, posters and icons in busy classroom photos.
    const faces = [];
    for (const f of nms(out)) {
      const cx = f.x + f.w / 2, cy = f.y + f.h / 2;
      const ok = [2, 3, 5].every(k => {
        const size = Math.max(f.w, f.h) * k;
        const x0 = Math.max(0, cx - size / 2), y0 = Math.max(0, cy - size / 2);
        const cw = Math.round(Math.min(W, cx + size / 2) - x0), ch = Math.round(Math.min(H, cy + size / 2) - y0);
        const c = new OffscreenCanvas(cw, ch);
        c.getContext('2d').drawImage(bitmap, x0, y0, cw, ch, 0, 0, cw, ch);
        const img = c.transferToImageBitmap();
        const hit = det.detect(img).detections.some(d => {
          const bb = d.boundingBox, bx = bb.originX + x0 + bb.width / 2, by = bb.originY + y0 + bb.height / 2;
          return d.categories[0].score >= minConf && Math.abs(bx - cx) < f.w * 0.5 && Math.abs(by - cy) < f.h * 0.5;
        });
        img.close();
        return hit;
      });
      if (ok) faces.push(f);
    }
    bitmap.close();
    postMessage({id, faces});
  } catch (e) { postMessage({id, error: String(e?.message || e)}); }
};

function overlap(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return ix * iy / Math.min(a.w * a.h, b.w * b.h);
}
function nms(list) {
  list.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of list) if (!keep.some(k => overlap(k, b) > 0.45)) keep.push(b);
  return keep;
}
