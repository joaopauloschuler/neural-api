// Runs a small network in the page, and can train it there. The unit examplenet.pas writes its layers.
var exampleNet = (function () {
  'use strict';
  // Another activation is one line here and one in examplenet.pas.
  var ACTIVATIONS = {
    linear: function (x) { return x; },
    relu: function (x) { return Math.max(0, x); },
    tanh: Math.tanh
  };
  // How steep the activation is, from its result.
  var SLOPES = {
    linear: function () { return 1; },
    relu: function (y) { return y > 0 ? 1 : 0; },
    tanh: function (y) { return 1 - y * y; }
  };
  var COMPUTE = { dense: computeDense, convolution: computeConvolution, maxpool: computeMaxPool, softmax: computeSoftmax };
  var LEARN = { dense: learnDense, convolution: learnConvolution, maxpool: learnMaxPool };

  // Returns a function that turns the inputs, an array of numbers, into the outputs.
  // The outputs are one Float32Array that the next call overwrites, so that a call creates nothing.
  // Its method learn(changes, rate) is one training step for the inputs of the last call; changes: target minus output.
  // It returns how the inputs should change; with a rate of 0 the network stays as it is.
  function load(layers) {
    var ready = layers.map(function (layer) {
      return Object.assign({}, layer, { compute: COMPUTE[layer.kind], learn: LEARN[layer.kind], outputs: new Float32Array(layer.outputs),
        activation: ACTIVATIONS[layer.activation], slope: SLOPES[layer.activation], winners: layer.kind === 'maxpool' && new Int32Array(layer.outputs),
        weights: layer.weights && (layer.steps ? fromSteps(layer) : examplePage.singles(layer.weights)) });
    });
    function network(inputs) {
      return ready.reduce(function (values, layer) {
        layer.seen = values;
        return layer.compute(values, layer);
      }, inputs);
    }
    network.learn = function (changes, rate) {
      return ready.reduceRight(function (wanted, layer) { return layer.learn(wanted, layer, rate); }, changes);
    };
    return network;
  }

  // The weights that JsonNet or JsonLayerWeights wrote compactly: whole numbers of steps, and one size of the step for each neuron.
  function fromSteps(layer) {
    var steps = examplePage.singles(layer.steps), counts = new Int8Array(examplePage.bytes(layer.weights).buffer), each = counts.length / steps.length;
    return Float32Array.from(counts, function (count, n) { return count * steps[Math.floor(n / each)]; });
  }

  // The weights hold one neuron after the other, each with its bias at the end.
  function computeDense(inputs, layer) {
    var outputs = layer.outputs, at = 0, n, i, sum;
    for (n = 0; n < outputs.length; n++) {
      sum = 0;
      for (i = 0; i < layer.inputs; i++) sum += layer.weights[at++] * inputs[i];
      outputs[n] = layer.activation(sum + layer.weights[at++]);
    }
    return outputs;
  }

  // A picture is one row after the other, and in it one point after the other with all its depth values.
  // The weights hold one small picture of size x size for each neuron, with its bias at the end. The padding is zeros.
  function computeConvolution(inputs, layer) {
    var size = layer.size, depth = layer.depth, out = 0, top, left, at, y, from, to, i, sum;
    for (top = -layer.padding; top + size <= layer.height + layer.padding; top += layer.stride) {
      for (left = -layer.padding; left + size <= layer.width + layer.padding; left += layer.stride) {
        from = Math.max(0, -left) * depth;
        to = Math.min(size, layer.width - left) * depth;
        for (at = 0; at < layer.weights.length; at += size * size * depth + 1) {
          sum = layer.weights[at + size * size * depth];
          for (y = Math.max(0, -top); y < Math.min(size, layer.height - top); y++) {
            for (i = from; i < to; i++) sum += layer.weights[at + y * size * depth + i] * inputs[((top + y) * layer.width + left) * depth + i];
          }
          layer.outputs[out++] = layer.activation(sum);
        }
      }
    }
    return layer.outputs;
  }

  // The highest value of each square of size x size, for every depth value alone.
  function computeMaxPool(inputs, layer) {
    var across = Math.ceil(layer.width / layer.size), at = 0, x, y, d, out;
    layer.outputs.fill(-Infinity);
    for (y = 0; y < layer.height; y++) {
      for (x = 0; x < layer.width; x++) {
        out = (Math.floor(y / layer.size) * across + Math.floor(x / layer.size)) * layer.depth;
        for (d = 0; d < layer.depth; d++, at++, out++) if (inputs[at] > layer.outputs[out]) { layer.outputs[out] = inputs[at]; layer.winners[out] = at; }
      }
    }
    return layer.outputs;
  }

  // Each learn function changes the weights and returns how the inputs of the layer should change.
  // Like the library, a dense layer uses its new weights for that.
  function learnDense(wanted, layer, rate) {
    var weights = layer.weights, wantedBefore = new Float32Array(layer.inputs), at = 0, n, i, push;
    for (n = 0; n < layer.outputs.length; n++, at++) {
      push = wanted[n] * layer.slope(layer.outputs[n]);
      for (i = 0; i < layer.inputs; i++, at++) {
        weights[at] += rate * push * layer.seen[i];
        wantedBefore[i] += push * weights[at];
      }
      weights[at] += rate * push;
    }
    return wantedBefore;
  }

  // Goes over the picture like computeConvolution.
  function learnConvolution(wanted, layer, rate) {
    var size = layer.size, depth = layer.depth, bias = size * size * depth, weights = layer.weights, steps = new Float32Array(weights.length);
    var wantedBefore = new Float32Array(layer.seen.length), out = 0, top, left, at, y, from, to, i, push, row, point;
    for (top = -layer.padding; top + size <= layer.height + layer.padding; top += layer.stride) {
      for (left = -layer.padding; left + size <= layer.width + layer.padding; left += layer.stride) {
        from = Math.max(0, -left) * depth;
        to = Math.min(size, layer.width - left) * depth;
        for (at = 0; at < weights.length; at += bias + 1, out++) {
          push = wanted[out] * layer.slope(layer.outputs[out]);
          if (push === 0) continue;
          for (y = Math.max(0, -top); y < Math.min(size, layer.height - top); y++) {
            row = at + y * size * depth;
            point = ((top + y) * layer.width + left) * depth;
            for (i = from; i < to; i++) {
              steps[row + i] += rate * push * layer.seen[point + i];
              wantedBefore[point + i] += push * weights[row + i];
            }
          }
          steps[at + bias] += rate * push;
        }
      }
    }
    for (i = 0; i < weights.length; i++) weights[i] += steps[i];
    return wantedBefore;
  }

  function learnMaxPool(wanted, layer) {
    var wantedBefore = new Float32Array(layer.seen.length), out;
    for (out = 0; out < wanted.length; out++) wantedBefore[layer.winners[out]] += wanted[out];
    return wantedBefore;
  }

  // Turns all values together into chances with the sum 1.
  function computeSoftmax(inputs, layer) {
    var most = Math.max.apply(null, inputs), sum = 0, i;
    for (i = 0; i < inputs.length; i++) sum += Math.exp(inputs[i] - most);
    for (i = 0; i < inputs.length; i++) layer.outputs[i] = Math.exp(inputs[i] - most) / sum;
    return layer.outputs;
  }

  return { load: load, fromSteps: fromSteps };
}());
