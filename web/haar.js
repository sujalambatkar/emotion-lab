// haar.js - finds faces in a picture, using the SAME Haar cascade file as the
// course's Python code (OpenCV "haarcascade_frontalface_default.xml").
//
// How it works, in plain words:
//  1. Slide a small 24x24 window over the picture.
//  2. At each spot, run 25 quick yes/no tests ("stages"). Each test compares
//     the brightness of rectangles (eyes are darker than cheeks, and so on).
//  3. If a window fails a test, throw it away. Only face-like windows survive all 25.
//  4. Shrink the picture a bit (scale 1.3x) and repeat, so faces of any size are found.
//  5. Group the overlapping hits into one box per face.
(function (root) {
  let CASCADE = null;

  function setCascade(json) { CASCADE = json; }

  // Make a smaller copy of a grayscale picture (simple bilinear resize)
  function resize(gray, w, h, nw, nh) {
    const out = new Uint8ClampedArray(nw * nh);
    const sx = w / nw, sy = h / nh;
    for (let y = 0; y < nh; y++) {
      const fy = Math.min((y + 0.5) * sy - 0.5, h - 1), y0 = Math.max(0, Math.floor(fy)), y1 = Math.min(h - 1, y0 + 1), ty = Math.max(0, fy - y0);
      for (let x = 0; x < nw; x++) {
        const fx = Math.min((x + 0.5) * sx - 0.5, w - 1), x0 = Math.max(0, Math.floor(fx)), x1 = Math.min(w - 1, x0 + 1), tx = Math.max(0, fx - x0);
        const a = gray[y0 * w + x0] * (1 - tx) + gray[y0 * w + x1] * tx;
        const b = gray[y1 * w + x0] * (1 - tx) + gray[y1 * w + x1] * tx;
        out[y * nw + x] = a * (1 - ty) + b * ty;
      }
    }
    return out;
  }

  // Integral image: lets us add up any rectangle with just 4 lookups.
  function integral(gray, w, h) {
    const W = w + 1;
    const ii = new Float64Array(W * (h + 1)), sq = new Float64Array(W * (h + 1));
    for (let y = 0; y < h; y++) {
      let row = 0, rowSq = 0;
      for (let x = 0; x < w; x++) {
        const v = gray[y * w + x];
        row += v; rowSq += v * v;
        ii[(y + 1) * W + x + 1] = ii[y * W + x + 1] + row;
        sq[(y + 1) * W + x + 1] = sq[y * W + x + 1] + rowSq;
      }
    }
    return { ii, sq, W };
  }

  // Does the 24x24 window at (x, y) look like a face?
  function windowIsFace(I, x, y) {
    const { ii, sq, W } = I, N = 24, AREA = (N - 2) * (N - 2);
    const rect = (t, rx, ry, rw, rh) =>
      t[(ry + rh) * W + rx + rw] - t[ry * W + rx + rw] - t[(ry + rh) * W + rx] + t[ry * W + rx];
    // brightness spread of the window (so bright or dark photos are treated alike)
    const mean = rect(ii, x + 1, y + 1, N - 2, N - 2) / AREA;
    let variance = rect(sq, x + 1, y + 1, N - 2, N - 2) / AREA - mean * mean;
    const norm = variance > 0 ? Math.sqrt(variance) : 1;
    for (const stage of CASCADE.stages) {
      let total = 0;
      for (const [fi, thr, left, right] of stage.weak) {
        const f = CASCADE.features[fi];
        let value = 0;
        for (let k = 0; k < f.length; k += 5)
          value += f[k + 4] * rect(ii, x + f[k], y + f[k + 1], f[k + 2], f[k + 3]);
        total += (value / AREA < thr * norm) ? left : right;
      }
      if (total < stage.threshold) return false;   // failed this test: not a face
    }
    return true;
  }

  // Merge overlapping hits into one box per face (like OpenCV's groupRectangles)
  function group(rects, minNeighbors, eps) {
    const n = rects.length, parent = rects.map((_, i) => i);
    const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
    const similar = (a, b) => {
      const d = eps * (Math.min(a.w, b.w) + Math.min(a.h, b.h)) * 0.5;
      return Math.abs(a.x - b.x) <= d && Math.abs(a.y - b.y) <= d &&
             Math.abs(a.x + a.w - b.x - b.w) <= d && Math.abs(a.y + a.h - b.y - b.h) <= d;
    };
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++)
      if (similar(rects[i], rects[j])) parent[find(i)] = find(j);
    const clusters = {};
    rects.forEach((r, i) => { (clusters[find(i)] = clusters[find(i)] || []).push(r); });
    const out = [];
    for (const list of Object.values(clusters)) {
      if (list.length <= minNeighbors) continue;     // too few hits: probably not a real face
      const m = (k) => list.reduce((s, r) => s + r[k], 0) / list.length;
      out.push({ x: m('x'), y: m('y'), w: m('w'), h: m('h'), hits: list.length });
    }
    return out;
  }

  // gray: Uint8 array (w*h). Returns face boxes in the picture's own pixels.
  function detectFaces(gray, w, h, scaleFactor = 1.3, minNeighbors = 5) {
    if (!CASCADE) throw new Error('face finder not loaded');
    const hits = [];
    for (let scale = 1; 24 * scale <= Math.min(w, h); scale *= scaleFactor) {
      const sw = Math.round(w / scale), sh = Math.round(h / scale);
      const small = scale === 1 ? gray : resize(gray, w, h, sw, sh);
      const I = integral(small, sw, sh);
      // like OpenCV: slide 2 pixels at a time, but 1 pixel once the picture is shrunk a lot
      const step = scale > 2 ? 1 : 2;
      for (let y = 0; y + 24 <= sh; y += step)
        for (let x = 0; x + 24 <= sw; x += step)
          if (windowIsFace(I, x, y))
            hits.push({ x: x * scale, y: y * scale, w: 24 * scale, h: 24 * scale });
    }
    return group(hits, minNeighbors, 0.2);
  }

  root.Haar = { setCascade, detectFaces };
})(window);
