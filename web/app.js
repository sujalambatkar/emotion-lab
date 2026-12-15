// app.js - the web page's brain. Everything here runs in the student's browser.
// The numbers on screen come from real computation: either measured by the Python
// code (results.json) or computed right here with TensorFlow.js.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const EMOJI = { angry: '😠', disgusted: '🤢', fearful: '😨', happy: '😄', neutral: '😐', sad: '😢', surprised: '😮' };
  const COLORS = { train: '#1f4fc8', val: '#c2410c' };
  const PX = 48 * 48;
  let R, S, model, featModel, activeHead, heads = {}, emotions;
  const extras = [];                      // the "retrain set": faces the student corrected
  const state = { stream: null, live: false, last: null, recent: [] };

  // ---------------------------------------------------------------- loading --
  async function load() {
    try {
      const get = (u, t) => fetch(u).then((r) => { if (!r.ok) throw new Error(u); return r[t](); });
      const [res, wbuf, sbuf, casc] = await Promise.all([
        get('data/results.json', 'json'), get('data/weights.bin', 'arrayBuffer'),
        get('data/samples.bin', 'arrayBuffer'), get('data/face_cascade.json', 'json')]);
      R = res; emotions = R.emotions;
      Haar.setCascade(casc);
      S = unpackSamples(new Uint8Array(sbuf));
      await tf.ready();
      buildModel(new Float32Array(wbuf));
      $('loadmsg').hidden = true;
    } catch (e) {
      const m = $('loadmsg');
      m.className = 'notice err';
      m.textContent = 'The lesson files could not be loaded (' + e.message + '). ' +
        'If you opened index.html straight from a folder, start a tiny web server instead (see the README), ' +
        'or open the hosted copy on your LMS.';
      throw e;
    }
  }

  function unpackSamples(b) {
    const nt = R.n_train_samples, ne = R.n_test_samples;
    let at = 0;
    const take = (n) => { const s = b.subarray(at, at + n); at += n; return s; };
    return { train: { x: take(nt * PX), y: take(nt), n: nt }, test: { x: take(ne * PX), y: take(ne), n: ne } };
  }

  // Build the same CNN as Python's build_cnn() and copy the trained numbers in.
  function buildModel(all) {
    const L = tf.layers;
    model = tf.sequential({ layers: [
      L.conv2d({ filters: 32, kernelSize: 3, activation: 'relu', inputShape: [48, 48, 1] }),
      L.conv2d({ filters: 64, kernelSize: 3, activation: 'relu' }),
      L.maxPooling2d({ poolSize: 2 }), L.dropout({ rate: 0.25 }),
      L.conv2d({ filters: 128, kernelSize: 3, activation: 'relu' }), L.maxPooling2d({ poolSize: 2 }),
      L.conv2d({ filters: 128, kernelSize: 3, activation: 'relu' }), L.maxPooling2d({ poolSize: 2 }),
      L.dropout({ rate: 0.25 }), L.flatten(),
      L.dense({ units: 1024, activation: 'relu' }), L.dropout({ rate: 0.5 }),
      L.dense({ units: 7, activation: 'softmax' })] });
    let at = 0;
    const tensors = R.weight_shapes.map((shape) => {
      const n = shape.reduce((a, b) => a * b, 1);
      const t = tf.tensor(all.subarray(at, at + n), shape); at += n; return t;
    });
    if (at !== all.length) throw new Error('weights.bin has the wrong size');
    let k = 0;
    model.layers.forEach((l) => { if (l.getWeights().length) { l.setWeights([tensors[k], tensors[k + 1]]); k += 2; } });
    // "eyes" = everything up to the 1024-number layer; "head" = the last decision layer
    featModel = tf.model({ inputs: model.inputs, outputs: model.layers[10].output });
    heads.python = makeHead(tensors[k - 2], tensors[k - 1]);
    activeHead = heads.python;
  }

  function makeHead(kernel, bias) {
    const h = tf.sequential({ layers: [tf.layers.dense({ units: 7, activation: 'softmax', inputShape: [1024] })] });
    if (kernel) h.setWeights([kernel.clone(), bias.clone()]);
    return h;
  }

  // ------------------------------------------------------------- prediction --
  // faces: Float32Array of n*2304 numbers (0..1). Returns n x 7 probabilities.
  function features(faces, n) {
    return tf.tidy(() => {
      const out = [];
      for (let i = 0; i < n; i += 64) {
        const m = Math.min(64, n - i);
        out.push(featModel.predict(tf.tensor4d(faces.subarray(i * PX, (i + m) * PX), [m, 48, 48, 1])));
      }
      return out.length === 1 ? out[0] : tf.concat(out);
    });
  }
  function probsFor(faces, n) {
    return tf.tidy(() => Array.from(activeHead.predict(features(faces, n)).dataSync()));
  }
  const toFloat = (u8) => Float32Array.from(u8, (v) => v / 255);

  // ------------------------------------------------------------ small tools --
  function paintGray(canvas, gray /* 2304 numbers, 0..255 */) {
    const tmp = document.createElement('canvas'); tmp.width = tmp.height = 48;
    const t = tmp.getContext('2d'), img = t.createImageData(48, 48);
    for (let i = 0; i < PX; i++) { const v = gray[i]; img.data.set([v, v, v, 255], i * 4); }
    t.putImageData(img, 0, 0);
    const c = canvas.getContext('2d'); c.imageSmoothingEnabled = false;
    c.clearRect(0, 0, canvas.width, canvas.height);
    c.drawImage(tmp, 0, 0, canvas.width, canvas.height);
  }
  function el(tag, props, ...kids) {
    const e = Object.assign(document.createElement(tag), props || {});
    kids.forEach((k) => e.append(k)); return e;
  }
  const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
  const sampleOf = (set, i) => set.x.subarray(i * PX, (i + 1) * PX);
  const pickByLabel = (set, label) => { const idx = []; for (let i = 0; i < set.n; i++) if (set.y[i] === label) idx.push(i); return idx; };

  // ------------------------------------------------------------------ charts --
  function drawLines(cv, series, opt = {}) {
    const ctx = cv.getContext('2d'), W = cv.width, H = cv.height, p = { l: 46, r: 12, t: 14, b: 34 };
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    const xmax = Math.max(opt.xmax || 1, ...series.map((s) => s.data.length), 1);
    const all = series.flatMap((s) => s.data);
    const ymin = opt.ymin ?? 0, ymax = opt.ymax ?? Math.max(...all, 0.1) * 1.08;
    const X = (i) => p.l + (xmax <= 1 ? 0 : (i / (xmax - 1)) * (W - p.l - p.r));
    const Y = (v) => H - p.b - ((v - ymin) / (ymax - ymin)) * (H - p.t - p.b);
    ctx.font = '12px system-ui'; ctx.fillStyle = '#4a5472'; ctx.strokeStyle = '#e1e7f5'; ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const v = ymin + ((ymax - ymin) * g) / 4, y = Y(v);
      ctx.beginPath(); ctx.moveTo(p.l, y); ctx.lineTo(W - p.r, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(v.toFixed(2), p.l - 6, y + 4);
    }
    ctx.textAlign = 'center'; ctx.fillText('epoch', (W + p.l) / 2, H - 6);
    const step = Math.max(1, Math.ceil(xmax / 8));
    for (let i = 0; i < xmax; i += step) ctx.fillText(String(i + 1), X(i), H - p.b + 15);
    series.forEach((s, k) => {
      ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = 2.5; ctx.beginPath();
      s.data.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke();
      s.data.forEach((v, i) => { ctx.beginPath(); ctx.arc(X(i), Y(v), 3, 0, 7); ctx.fill(); });
      ctx.fillRect(W - 150, 16 + k * 18, 14, 4); ctx.fillStyle = '#1b2340'; ctx.textAlign = 'left';
      ctx.fillText(s.name, W - 130, 22 + k * 18);
    });
  }

  // ------------------------------------------------------------- navigation --
  const stepEls = [...document.querySelectorAll('.step')];
  let cur = 0, sub = 0;
  function buildStepper() {
    const ol = $('stepper');
    stepEls.forEach((s, i) => {
      const b = el('button', { type: 'button', textContent: s.dataset.title });
      b.onclick = () => go(i);
      ol.append(el('li', {}, b));
    });
  }
  function go(i) {
    if (i === 3 && state.live === false) { /* nothing */ }
    if (cur === 3 && i !== 3) stopLive();
    miniStops.forEach((f) => f());
    cur = Math.max(0, Math.min(stepEls.length - 1, i));
    stepEls.forEach((s, k) => { s.hidden = k !== cur; });
    [...$('stepper').querySelectorAll('button')].forEach((b, k) => {
      if (k === cur) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
      b.classList.toggle('done', k < cur);
    });
    // hide (not just grey out) buttons that have nowhere to go; visibility keeps the layout steady
    $('back').style.visibility = cur === 0 ? 'hidden' : 'visible';
    $('next').style.visibility = cur === stepEls.length - 1 ? 'hidden' : 'visible';
    $('pageInfo').textContent = 'Step ' + (cur + 1) + ' of ' + stepEls.length;
    if (cur === 2) showSub(sub);
    window.scrollTo({ top: 0 });
  }
  const subTitles = ['3a. Detect & preprocess', '3b. How a CNN sees', '3c. The model', '3d. Training'];
  function buildSubs() {
    const ol = $('substeps');
    subTitles.forEach((t, i) => { const b = el('button', { type: 'button', textContent: t }); b.onclick = () => showSub(i); ol.append(el('li', {}, b)); });
    $('subBack').onclick = () => showSub(sub - 1);
    $('subNext').onclick = () => showSub(sub + 1);
  }
  function showSub(i) {
    sub = Math.max(0, Math.min(3, i)); miniStops.forEach((f) => f());
    ['sub3a', 'sub3b', 'sub3c', 'sub3d'].forEach((id, k) => { $(id).hidden = k !== sub; });
    [...$('substeps').querySelectorAll('button')].forEach((b, k) => k === sub ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'));
    $('subBack').disabled = sub === 0; $('subNext').disabled = sub === 3;
    if (sub === 1) drawFeatureMaps();
  }

  // ----------------------------------------------------------------- step 2 --
  function initStep2() {
    const c = R.class_counts, cv = $('countChart'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    const max = Math.max(...emotions.map((e) => c.train[e])), bw = (W - 50) / emotions.length;
    ctx.font = '12px system-ui'; ctx.textAlign = 'center';
    emotions.forEach((e, i) => {
      const x = 40 + i * bw;
      [['train', COLORS.train, 0], ['test', COLORS.val, 1]].forEach(([split, col, k]) => {
        const h = (c[split][e] / max) * (H - 70);
        ctx.fillStyle = col; ctx.fillRect(x + 4 + k * (bw / 2 - 4), H - 36 - h, bw / 2 - 6, h);
        ctx.fillStyle = '#1b2340'; ctx.fillText(c[split][e], x + 4 + k * (bw / 2 - 4) + (bw / 2 - 6) / 2, H - 40 - h);
      });
      ctx.fillStyle = '#1b2340'; ctx.fillText(e, x + bw / 2, H - 18);
    });
    ctx.fillStyle = COLORS.train; ctx.fillRect(40, 8, 12, 12); ctx.fillStyle = '#1b2340'; ctx.textAlign = 'left'; ctx.fillText('training', 56, 18);
    ctx.fillStyle = COLORS.val; ctx.fillRect(130, 8, 12, 12); ctx.fillStyle = '#1b2340'; ctx.fillText('validation', 146, 18);
    const tr = Object.values(c.train).reduce((a, b) => a + b, 0), te = Object.values(c.test).reduce((a, b) => a + b, 0);
    $('splitText').textContent = 'Training: ' + tr.toLocaleString() + ' pictures · Validation: ' + te.toLocaleString() + ' pictures (' + pct(te / (tr + te), 0) + ' held back)';
    // 3 real pictures per emotion
    const grid = $('sampleGrid'); grid.textContent = '';
    for (let r = 0; r < 3; r++) emotions.forEach((e, k) => {
      const idx = pickByLabel(S.train, k)[r], cv2 = el('canvas', { width: 96, height: 96 });
      cv2.setAttribute('aria-label', e + ' face'); paintGray(cv2, sampleOf(S.train, idx));
      grid.append(el('figure', {}, cv2, r === 0 ? e : ''));
    });
  }

  // ---------------------------------------------------------------- step 3a --
  let ppIdx = 0;
  function showPre() {
    const i = Math.floor(Math.random() * S.train.n), g = sampleOf(S.train, i);
    paintGray($('pp1'), g);
    const fill = (id, f) => { const box = $(id); box.textContent = ''; for (let y = 16; y < 24; y++) for (let x = 16; x < 24; x++) box.append(el('span', { textContent: f(g[y * 48 + x]), style: 'background:rgb(' + g[y * 48 + x] + ',' + g[y * 48 + x] + ',' + g[y * 48 + x] + ');color:' + (g[y * 48 + x] > 128 ? '#000' : '#fff') })); };
    fill('pp2', (v) => v); fill('pp3', (v) => (v / 255).toFixed(2));
  }
  function initStep3a() {
    showPre(); $('nextSample').onclick = showPre;
    miniCam('ppCamBtn', 'ppVideo', 'ppSnapBtn', (c) => {
      const box = findFace(c), o = $('ppOrig');
      $('ppResult').hidden = false; o.width = c.width; o.height = c.height;
      const ctx = o.getContext('2d'); ctx.drawImage(c, 0, 0);
      if (!box) { $('ppMsg').textContent = 'No face found. Look straight at the camera with light on your face, then try again.'; $('ppCrop').getContext('2d').clearRect(0, 0, 96, 96); return; }
      ctx.strokeStyle = '#ff3b30'; ctx.lineWidth = 3; ctx.strokeRect(box.x, box.y, box.w, box.h);
      paintGray($('ppCrop'), cropFace(c, box).u8);
      $('ppMsg').textContent = 'Face found: ' + Math.round(box.w) + '×' + Math.round(box.h) + ' pixels, shrunk to 48×48.';
    });
  }

  // a small camera + "snapshot" helper used by step 2 and step 3a
  const miniStops = [];
  function miniCam(camBtn, videoId, snapBtn, onSnap, startLabel = 'Start camera') {
    let stream = null; const v = $(videoId);
    const stop = () => { if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; } v.srcObject = null; v.classList.remove('on'); $(camBtn).textContent = startLabel; $(snapBtn).disabled = true; };
    miniStops.push(stop);
    $(camBtn).onclick = async () => {
      if (stream) return stop();
      try { stream = await openCamera(v); v.classList.add('on'); $(camBtn).textContent = 'Stop camera'; $(snapBtn).disabled = false; }
      catch (e) { $(camBtn).textContent = 'Camera not available'; }
    };
    $(snapBtn).onclick = () => {
      work.width = 320; work.height = Math.round(320 * v.videoHeight / v.videoWidth);
      work.getContext('2d').drawImage(v, 0, 0, work.width, work.height);
      const copy = document.createElement('canvas'); copy.width = work.width; copy.height = work.height; copy.getContext('2d').drawImage(work, 0, 0);
      onSnap(copy);
    };
  }

  // image helpers
  function loadImage(file) { return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = URL.createObjectURL(file); }); }
  function scaledCanvas(src, maxW) {
    const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height, s = Math.min(1, maxW / w);
    const c = document.createElement('canvas'); c.width = Math.round(w * s); c.height = Math.round(h * s);
    c.getContext('2d').drawImage(src, 0, 0, c.width, c.height); return c;
  }
  function grayOf(canvas) {
    const { data } = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height), g = new Uint8ClampedArray(canvas.width * canvas.height);
    for (let i = 0; i < g.length; i++) g[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    return g;
  }
  function findFace(canvas) {
    const faces = Haar.detectFaces(grayOf(canvas), canvas.width, canvas.height);
    return faces.length ? faces.reduce((a, b) => (b.w * b.h > a.w * a.h ? b : a)) : null;
  }
  function cropFace(canvas, b) {
    const x = Math.max(0, Math.round(b.x)), y = Math.max(0, Math.round(b.y));
    const w = Math.min(Math.round(b.w), canvas.width - x), h = Math.min(Math.round(b.h), canvas.height - y);
    const t = document.createElement('canvas'); t.width = t.height = 48;
    const ctx = t.getContext('2d'); ctx.imageSmoothingQuality = 'high'; ctx.drawImage(canvas, x, y, w, h, 0, 0, 48, 48);
    const g = grayOf(t);
    return { u8: g, floats: Float32Array.from(g, (v) => v / 255) };
  }

  // ---------------------------------------------------------------- step 3b --
  let fmIdx = 0;
  function initStep3b() {
    const sel = $('fmEmotion'); emotions.forEach((e, i) => sel.append(el('option', { value: i, textContent: EMOJI[e] + ' ' + e })));
    sel.value = 3; sel.onchange = () => { fmIdx = 0; drawFeatureMaps(); };
    $('fmNext').onclick = () => { fmIdx++; drawFeatureMaps(); };
    $('fmLayer').onchange = drawFeatureMaps;
  }
  function drawFeatureMaps() {
    const idxs = pickByLabel(S.test, +$('fmEmotion').value), img = sampleOf(S.test, idxs[fmIdx % idxs.length]);
    paintGray($('fmInput'), img);
    const li = +$('fmLayer').value;
    const maps = tf.tidy(() => { const probe = tf.model({ inputs: model.inputs, outputs: model.layers[li].output }); return probe.predict(tf.tensor4d(toFloat(img), [1, 48, 48, 1])).squeeze(); });
    const [h, w, ch] = maps.shape, data = maps.dataSync(); maps.dispose();
    const grid = $('fmGrid'); grid.textContent = '';
    const show = Math.min(ch, 32);
    for (let c = 0; c < show; c++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < h * w; i++) { const v = data[i * ch + c]; lo = Math.min(lo, v); hi = Math.max(hi, v); }
      const cv = el('canvas', { width: w, height: h }), ctx = cv.getContext('2d'), im = ctx.createImageData(w, h);
      for (let i = 0; i < h * w; i++) { const v = hi > lo ? ((data[i * ch + c] - lo) / (hi - lo)) * 255 : 0; im.data.set([v, v, v, 255], i * 4); }
      ctx.putImageData(im, 0, 0); cv.setAttribute('aria-label', 'feature map ' + (c + 1)); grid.append(cv);
    }
    $('fmInfo').textContent = 'This layer makes ' + ch + ' maps, each ' + w + '×' + h + ' pixels. Showing the first ' + show + '. Brighter = the pattern was found there.';
  }

  // ---------------------------------------------------------------- step 3c --
  function initStep3c() {
    $('paramCount').textContent = R.total_params.toLocaleString();
    const friendly = { Conv2D: 'Look for details', MaxPooling2D: 'Shrink, keep the strongest', Dropout: 'Randomly forget (only while training)', Flatten: 'Line up all the clues', Dense: 'Compare and decide' };
    const d = $('diagram'); d.textContent = '';
    const box = (cls, a, b, c) => { const e = el('div', { className: 'layer ' + cls }, el('b', { textContent: a }), b, el('br'), c || ''); e.setAttribute('role', 'listitem'); return e; };
    d.append(box('Input', 'Face picture', '48×48×1', 'grayscale pixels'));
    R.layers.forEach((l, i) => {
      const last = i === R.layers.length - 1, name = last ? '7 emotion scores' : friendly[l.name];
      d.append(box(l.name, name, l.name + ' · ' + l.output.join('×'), l.params ? l.params.toLocaleString() + ' parameters' : ''));
    });
  }

  // ---------------------------------------------------------------- step 3d --
  function initStep3d() {
    const T = R.training;
    $('savedName').textContent = R.model_file.name; $('savedSize').textContent = (R.model_file.bytes / 1e6).toFixed(1) + ' MB';
    if (T && T.history) {
      const h = T.history, n = h.loss.length;
      drawLines($('fullLoss'), [{ name: 'training', color: COLORS.train, data: h.loss }, { name: 'validation', color: COLORS.val, data: h.val_loss }], { xmax: n });
      drawLines($('fullAcc'), [{ name: 'training', color: COLORS.train, data: h.accuracy }, { name: 'validation', color: COLORS.val, data: h.val_accuracy }], { xmax: n, ymin: 0, ymax: 1 });
      $('trainMinutes').textContent = Math.max(1, Math.round(T.seconds / 60));
      const best = Math.max(...h.val_accuracy), last = n - 1;
      $('fullNote').textContent = 'This run trained for ' + n + ' epochs. Training accuracy ended at ' + pct(h.accuracy[last]) + ' and the best validation accuracy was ' + pct(best) + '. ' +
        (h.accuracy[last] - h.val_accuracy[last] > 0.08 ? 'The gap between the two lines is overfitting: the model knows its training pictures better than new ones.' : 'The two lines stay close, so there is little overfitting.');
    } else {
      $('fullNote').textContent = 'No recorded training run was found. Run train_model.py and export_for_web.py to create one.';
    }
    drawLines($('liveLoss'), [], { xmax: 15 }); drawLines($('liveAcc'), [], { xmax: 15, ymin: 0, ymax: 1 });
    $('trainBtn').onclick = fastTrain;
    $('saveBtn').onclick = saveHead;
  }

  let trainedHead = null;
  async function fastTrain() {
    const btn = $('trainBtn'); btn.disabled = true;
    const epochs = Math.max(1, Math.min(40, +$('epochs').value || 15)), log = $('liveLog');
    log.textContent = 'Step 1: the CNN looks at ' + S.train.n + ' training pictures and turns each into 1,024 numbers…\n';
    await tf.nextFrame();
    const trF = features(toFloat(S.train.x), S.train.n), vaF = features(toFloat(S.test.x), S.test.n);
    const trY = tf.oneHot(Array.from(S.train.y), 7), vaY = tf.oneHot(Array.from(S.test.y), 7);
    log.textContent += 'Step 2: teaching the final layer (starts knowing nothing).\n';
    const head = makeHead(); head.compile({ optimizer: tf.train.adam(0.001), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    const H = { loss: [], acc: [], val_loss: [], val_acc: [] };
    const draw = () => {
      drawLines($('liveLoss'), [{ name: 'training', color: COLORS.train, data: H.loss }, { name: 'validation', color: COLORS.val, data: H.val_loss }], { xmax: epochs });
      drawLines($('liveAcc'), [{ name: 'training', color: COLORS.train, data: H.acc }, { name: 'validation', color: COLORS.val, data: H.val_acc }], { xmax: epochs, ymin: 0, ymax: 1 });
    };
    draw();
    await head.fit(trF, trY, { epochs, batchSize: 32, shuffle: true, validationData: [vaF, vaY], callbacks: { onEpochEnd: async (ep, l) => {
      H.loss.push(l.loss); H.acc.push(l.acc ?? l.accuracy); H.val_loss.push(l.val_loss); H.val_acc.push(l.val_acc ?? l.val_accuracy);
      $('trainState').textContent = 'Epoch ' + (ep + 1) + ' of ' + epochs;
      log.textContent += 'Epoch ' + (ep + 1) + ': loss ' + l.loss.toFixed(3) + ', accuracy ' + pct(H.acc[ep]) + ' | validation loss ' + l.val_loss.toFixed(3) + ', accuracy ' + pct(H.val_acc[ep]) + '\n';
      log.scrollTop = log.scrollHeight; draw(); await tf.nextFrame();
    } } });
    [trF, vaF, trY, vaY].forEach((t) => t.dispose());
    trainedHead = head; heads.fast = head;
    log.textContent += 'Done. Final validation accuracy on ' + S.test.n + ' sample pictures: ' + pct(H.val_acc[H.val_acc.length - 1]) + '.\n' +
      'This is lower than the full Python model because it learned from only ' + S.train.n + ' pictures, not ' + R.class_counts.train_total + '.\n';
    $('trainState').textContent = 'Training finished'; btn.disabled = false; $('saveBtn').disabled = false;
    addModelOption('fast', 'My fast-trained layer (browser)');
    window.__lastFast = { val_acc: H.val_acc };
  }
  async function saveHead() {
    await trainedHead.save('localstorage://emotion-fast-head');
    const info = (await tf.io.listModels())['localstorage://emotion-fast-head'];
    $('saveState').textContent = 'Saved in this browser (' + ((info.weightDataBytes + (info.modelTopologyBytes || 0)) / 1000).toFixed(0) + ' KB).';
  }

  // ---------------------------------------------------------------- step 4 --
  function addModelOption(key, label) {
    const sel = $('modelPick'); if (![...sel.options].some((o) => o.value === key)) sel.append(el('option', { value: key, textContent: label }));
    sel.value = key; activeHead = heads[key];
  }
  function initStep4() {
    const E = R.evaluation;
    $('accBig').textContent = pct(E.accuracy); $('accN').textContent = E.n_images.toLocaleString();
    $('accJsN').textContent = S.test.n;
    const diff = (E.accuracy - R.course_reference_accuracy) * 100;
    $('accCompare').textContent = 'Our measured accuracy is ' + pct(E.accuracy) + ' — ' + Math.abs(diff).toFixed(1) + ' points ' + (diff < 0 ? 'below' : 'above') +
      ' the course’s quoted 73.5%. We always show what we really measure. The course figure may come from a different training run or settings. With 7 emotions, guessing at random would score about 14%.';
    $('modelPick').onchange = (e) => { activeHead = heads[e.target.value]; };
    const pc = $('perClass'); pc.textContent = '';
    emotions.forEach((e) => {
      const v = E.per_class_accuracy[e];
      pc.append(el('div', { className: 'bar' }, EMOJI[e] + ' ' + e, el('div', { className: 'track' }, el('div', { className: 'fill', style: 'width:' + v * 100 + '%' })), pct(v, 0)));
    });
    const cf = $('confusion'); cf.style.gridTemplateColumns = 'auto repeat(7,1fr)'; cf.textContent = '';
    cf.append(el('div', { className: 'h' }));
    emotions.forEach((e) => cf.append(el('div', { className: 'h', textContent: EMOJI[e], title: 'model said ' + e })));
    E.confusion_matrix.forEach((row, i) => {
      cf.append(el('div', { className: 'h', textContent: EMOJI[emotions[i]], title: 'true ' + emotions[i] }));
      const tot = row.reduce((a, b) => a + b, 0) || 1;
      row.forEach((n, j) => { const a = n / tot; cf.append(el('div', { textContent: n, title: 'true ' + emotions[i] + ', model said ' + emotions[j], style: 'background:rgba(31,79,200,' + (0.06 + a * 0.94).toFixed(2) + ');color:' + (a > 0.4 ? '#fff' : '#1b2340') })); });
    });
    $('runJsEval').onclick = () => { const p = evalJs(); $('accJs').textContent = pct(p); };
    // emotion pickers
    ['fbLabel', 'ownLabel'].forEach((id) => emotions.forEach((e) => $(id).append(el('option', { value: e, textContent: EMOJI[e] + ' ' + e }))));
    $('camBtn').onclick = startLive; $('stopBtn').onclick = stopLive;
    $('fbAdd').onclick = addWrong; $('fbRecord').onclick = recordCustomer;
    $('retrainBtn').onclick = retrain; $('clearRetrain').onclick = () => { extras.length = 0; renderExtras(); };
    document.addEventListener('keydown', (e) => { if ((e.key === 'q' || e.key === 'Q') && state.live && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) stopLive(); });
    bars(null);
  }
  function evalJs(head) {
    const h = head || activeHead, saved = activeHead; activeHead = h;
    const probs = probsFor(toFloat(S.test.x), S.test.n); activeHead = saved;
    let ok = 0; for (let i = 0; i < S.test.n; i++) { const p = probs.slice(i * 7, i * 7 + 7); if (p.indexOf(Math.max(...p)) === S.test.y[i]) ok++; }
    return ok / S.test.n;
  }

  // live camera ------------------------------------------------------------
  const work = document.createElement('canvas');
  async function openCamera(video) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error('This browser has no camera support (or the page is not on https).');
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    video.srcObject = stream; await video.play(); return stream;
  }
  async function startLive() {
    try {
      state.stream = await openCamera($('video'));
    } catch (e) { $('verdict').textContent = 'Camera not available: ' + e.message + ' You can upload a photo instead.'; return; }
    $('bigLabel').textContent = 'Looking for a face…'; state.live = true; $('camBtn').disabled = true; $('stopBtn').disabled = false; $('stage').classList.add('mirror');
    state.recent = []; loop();
  }
  function stopLive() {
    state.live = false;
    if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
    $('video').srcObject = null; $('camBtn').disabled = false; $('stopBtn').disabled = true; $('stage').classList.remove('mirror');
    if ($('verdict').dataset.live) { $('verdict').textContent += ' (camera stopped)'; $('bigLabel').textContent = ''; }
  }
  function loop() {
    if (!state.live) return;
    const v = $('video');
    if (v.videoWidth) {
      work.width = 320; work.height = Math.round(320 * v.videoHeight / v.videoWidth);
      work.getContext('2d').drawImage(v, 0, 0, work.width, work.height);
      analyse(work, true);
    }
    setTimeout(loop, 90);
  }
  function analyse(canvas, smooth) {
    const ov = $('overlay'); ov.width = canvas.width; ov.height = canvas.height;
    const ctx = ov.getContext('2d'); ctx.clearRect(0, 0, ov.width, ov.height);
    const box = findFace(canvas), verdict = $('verdict');
    verdict.dataset.live = '1';
    if (!box) { verdict.textContent = 'No face found'; $('bigLabel').textContent = 'No face found'; bars(null); state.last = null; state.recent = []; return; }
    const face = cropFace(canvas, box);
    let probs = probsFor(face.floats, 1);
    if (smooth) { state.recent.push(probs); if (state.recent.length > 3) state.recent.shift(); probs = probs.map((_, i) => state.recent.reduce((s, p) => s + p[i], 0) / state.recent.length); }
    const k = probs.indexOf(Math.max(...probs));
    ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 3; ctx.strokeRect(box.x, box.y, box.w, box.h);
    verdict.textContent = EMOJI[emotions[k]] + ' ' + emotions[k] + ' (' + pct(probs[k], 0) + ' sure)';
    $('bigLabel').textContent = verdict.textContent;
    bars(probs);
    state.last = { face, probs, emotion: emotions[k] };
    showFeedback();
  }
  function bars(probs) {
    const b = $('bars'); b.textContent = '';
    const top = probs ? probs.indexOf(Math.max(...probs)) : -1;
    emotions.forEach((e, i) => { const v = probs ? probs[i] : 0; b.append(el('div', { className: 'bar' }, EMOJI[e] + ' ' + e, el('div', { className: 'track' }, el('div', { className: 'fill' + (i === top ? ' top' : ''), style: 'width:' + v * 100 + '%' })), pct(v, 0))); });
  }
  function showFeedback() {
    const L = state.last; $('feedbackBox').hidden = false;
    paintGray($('fbFace'), L.face.u8);
    $('fbText').textContent = 'The model said “' + L.emotion + '”. Tip: press Stop (or Q) to freeze the last face before you correct it.';
  }
  function recordCustomer() {
    if (!state.last) return;
    const happy = state.last.emotion === 'happy', h = $('cHappy'), o = $('cOther');
    (happy ? h : o).textContent = +(happy ? h : o).textContent + 1;
    const a = +h.textContent, b = +o.textContent; $('cMeter').style.width = (a / (a + b)) * 100 + '%';
  }

  // retrain set -------------------------------------------------------------
  function addExtra(face, label) { extras.push({ floats: face.floats, u8: face.u8, label: emotions.indexOf(label) }); renderExtras(); }
  function addWrong() { if (!state.last) return; addExtra(state.last.face, $('fbLabel').value); }
  function renderExtras() {
    ['ownThumbs', 'retrainThumbs'].forEach((id) => {
      const box = $(id); box.textContent = '';
      extras.forEach((x, i) => { const c = el('canvas', { width: 56, height: 56 }); paintGray(c, x.u8); c.setAttribute('aria-label', 'retrain face ' + emotions[x.label]); box.append(el('figure', {}, c, EMOJI[emotions[x.label]] + ' ' + emotions[x.label])); });
    });
    $('retrainCount').textContent = extras.length + ' picture' + (extras.length === 1 ? '' : 's') + ' in the retrain set';
    $('retrainBtn').disabled = !extras.length; $('clearRetrain').disabled = !extras.length;
  }
  async function retrain() {
    const btn = $('retrainBtn'); btn.disabled = true; const out = $('retrainResult'); out.className = 'result'; out.textContent = 'Retraining…';
    await tf.nextFrame();
    const before = evalJs(), exBefore = extras.filter((x) => argmax(probsFor(x.floats, 1)) === x.label).length;
    const REPEAT = 5, n = S.train.n + extras.length * REPEAT, X = new Float32Array(n * PX), Y = new Array(n);
    X.set(toFloat(S.train.x)); S.train.y.forEach((v, i) => { Y[i] = v; });
    extras.forEach((x, i) => { for (let r = 0; r < REPEAT; r++) { const at = S.train.n + i * REPEAT + r; X.set(x.floats, at * PX); Y[at] = x.label; } });
    const F = features(X, n), Yt = tf.oneHot(Y, 7);
    const head = makeHead(); head.setWeights(activeHead.getWeights().map((w) => w.clone()));
    head.compile({ optimizer: tf.train.adam(0.0005), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    await head.fit(F, Yt, { epochs: 8, batchSize: 32, shuffle: true });
    F.dispose(); Yt.dispose();
    heads.retrained = head;
    const after = evalJs(head), saved = activeHead; activeHead = head;
    const exAfter = extras.filter((x) => argmax(probsFor(x.floats, 1)) === x.label).length; activeHead = saved;
    addModelOption('retrained', 'Retrained with my corrections');
    const d = (after - before) * 100;
    out.className = 'result ' + (d > 0.05 ? 'good' : 'flat');
    out.textContent = 'Accuracy on ' + S.test.n + ' held-out sample pictures — before: ' + pct(before) + ', after: ' + pct(after) + ' (' + (d >= 0 ? '+' : '') + d.toFixed(1) + ' points). ' +
      'Your corrected faces were right ' + exBefore + '/' + extras.length + ' before and ' + exAfter + '/' + extras.length + ' after. ' +
      (d > 0.05 ? 'It improved.' : 'It did not improve overall. A few corrections are not enough to change a model trained on thousands of pictures. That is a real lesson: improvement needs lots of good data.');
    btn.disabled = false;
  }
  const argmax = (a) => a.indexOf(Math.max(...a));

  // optional: capture own photos (step 2)
  function initOwnCapture() {
    miniCam('ownCamBtn', 'ownVideo', 'ownSnapBtn', (c) => {
      const box = findFace(c);
      if (!box) { alert('No face found. Look at the camera and try again.'); return; }
      addExtra(cropFace(c, box), $('ownLabel').value);
    });
  }

  // test hooks (used by the automatic browser test) --------------------------
  window.__app = {
    get ready() { return !!model; },
    predictU8: (u8) => probsFor(toFloat(u8), 1),
    predictBatchSamples: () => probsFor(toFloat(S.test.x.subarray(0, 20 * PX)), 20),
    detect: (canvas) => findFace(canvas),
    evalJs: () => evalJs(), fastTrain, retrainRun: retrain, addExtra, extras, go, showSub,
    classify: (canvas) => { const b = findFace(canvas); if (!b) return null; const f = cropFace(canvas, b); const p = probsFor(f.floats, 1); return { box: b, emotion: emotions[argmax(p)], probs: p }; },
  };

  // ------------------------------------------------------------------ start --
  (async function main() {
    buildStepper(); buildSubs(); go(0);
    $('back').onclick = () => go(cur - 1); $('next').onclick = () => go(cur + 1);
    await load();
    R.class_counts.train_total = Object.values(R.class_counts.train).reduce((a, b) => a + b, 0).toLocaleString();
    initStep2(); initStep3a(); initStep3b(); initStep3c(); initStep3d(); initStep4(); initOwnCapture(); renderExtras();
    document.body.dataset.ready = '1';
  })();
})();
