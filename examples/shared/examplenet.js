// Runs a small trained network in the page. The unit examplenet.pas writes its layers.
var exampleNet = (function () {
  'use strict';
  // Another activation is one line here and one in examplenet.pas.
  var ACTIVATIONS = {
    linear: function (x) { return x; },
    relu: function (x) { return Math.max(0, x); },
    tanh: Math.tanh
  };

  // Returns a function that turns the inputs, an array of numbers, into the outputs.
  // The outputs are one Float32Array that the next call overwrites, so that a call creates nothing.
  function load(layers) {
    var ready = layers.map(function (layer) {
      return { inputs: layer.inputs, outputs: new Float32Array(layer.outputs), activation: ACTIVATIONS[layer.activation],
        weights: examplePage.singles(layer.weights) };
    });
    return function (inputs) { return ready.reduce(computeLayer, inputs); };
  }

  // The weights hold one neuron after the other, each with its bias at the end.
  function computeLayer(inputs, layer) {
    var outputs = layer.outputs, at = 0, n, i, sum;
    for (n = 0; n < outputs.length; n++) {
      sum = 0;
      for (i = 0; i < layer.inputs; i++) sum += layer.weights[at++] * inputs[i];
      outputs[n] = layer.activation(sum + layer.weights[at++]);
    }
    return outputs;
  }

  return { load: load };
}());
