// The "eyes" of the computer: layers from the already-trained face model.
// Input: [n,48,48,1] pixels from 0 to 1.  Output: [n,1024] "face clues".
(function (root) {
  const SHAPES = [
    [3, 3, 1, 32], [32],
    [3, 3, 32, 64], [64],
    [3, 3, 64, 128], [128],
    [3, 3, 128, 128], [128],
    [2048, 1024], [1024],
  ];

  function makeExtractor(tf, buffer) {
    const all = new Float32Array(buffer);
    let at = 0;
    const w = SHAPES.map((shape) => {
      const size = shape.reduce((a, b) => a * b, 1);
      const t = tf.tensor(all.subarray(at, at + size), shape);
      at += size;
      return t;
    });
    if (at !== all.length) throw new Error('weights.bin has the wrong size');

    return (input) => tf.tidy(() => {
      const conv = (x, i) => tf.relu(tf.add(tf.conv2d(x, w[i], 1, 'valid'), w[i + 1]));
      const pool = (x) => tf.maxPool(x, 2, 2, 'valid');
      let x = conv(input, 0);
      x = pool(conv(x, 2));
      x = pool(conv(x, 4));
      x = pool(conv(x, 6));
      x = x.reshape([x.shape[0], 2048]);
      return tf.relu(tf.add(tf.matMul(x, w[8]), w[9]));
    });
  }

  if (typeof module !== 'undefined') module.exports = makeExtractor;
  else root.makeExtractor = makeExtractor;
})(this);
