// Runs a small trained network in the page. The unit examplenet.pas writes its layers.
var exampleNet = (function () {
  'use strict';
  // Another activation is one line here and one in examplenet.pas.
  var ACTIVATIONS = {
    linear: function (x) { return x; },
    relu: function (x) { return Math.max(0, x); },
    tanh: Math.tanh
  };
  var COMPUTE = { dense: computeDense, convolution: computeConvolution, softmax: computeSoftmax };

  // Returns a function that turns the inputs, an array of numbers, into the outputs.
  // The outputs are one Float32Array that the next call overwrites, so that a call creates nothing.
  function load(layers) {
    var ready = layers.map(function (layer) {
      return Object.assign({}, layer, { compute: COMPUTE[layer.kind], outputs: new Float32Array(layer.outputs), activation: ACTIVATIONS[layer.activation],
        weights: layer.weights && examplePage.singles(layer.weights) });
    });
    return function (inputs) { return ready.reduce(function (values, layer) { return layer.compute(values, layer); }, inputs); };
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

  // Turns all values together into chances with the sum 1.
  function computeSoftmax(inputs, layer) {
    var most = Math.max.apply(null, inputs), sum = 0, i;
    for (i = 0; i < inputs.length; i++) sum += Math.exp(inputs[i] - most);
    for (i = 0; i < inputs.length; i++) layer.outputs[i] = Math.exp(inputs[i] - most) / sum;
    return layer.outputs;
  }

  return { load: load };
}());
