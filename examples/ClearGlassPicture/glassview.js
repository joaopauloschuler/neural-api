// Shows a clear glass that bends light into a picture: glassView.show(element, data) is the only entry.
// data is what WritePage of ClearGlassPicture.lpr writes. The way of the light follows Trace there. Lengths are in widths of the glass.
var glassView = (function () {
  'use strict';
  var html = examplePage.html, setText = examplePage.setText, WIDTH_MM = 100;
  var STEEPEST = 25;                                         // degrees that the lamp can lean
  var SHARP = 160, REACH = 0.7;                              // pixels of the drawn light in a width; how far it is followed beside the glass
  var RIM = 0.15;                                            // the picture from above shows so much of the table round the glass
  var LEAN = 48 * Math.PI / 180, DISTANCE = 9;               // of the camera
  var BEAMS = 320;                                           // rays that are drawn
  var TABLE = [22, 19, 20], LIGHT = [255, 236, 205], STRENGTH = [1.2, 0.76, 0.42];     // colours of the table and of light on it
  var OWN = { rays: 64, waves: 48, hidden: 32, steps: 300 };  // the lesson in the browser is smaller than that of the program
  var OWN_WEIGHTS = (2 * OWN.waves + 1) * OWN.hidden + (OWN.hidden + 1) * OWN.hidden + OWN.hidden + 1;

  // ---- the glass and the light ----

  // The slopes of the glass where each ray goes through, by a smooth curve through the four nearest heights each way.
  function findSlopes(heights, rays) {
    var across = Math.sqrt(heights.length), cells = across - 3, first = new Int32Array(rays), curve = [], steep = [], level = [], rise = [], gx = new Float32Array(rays * rays), gy = new Float32Array(rays * rays);
    var i, j, k, t, row, other, at, w, d;
    for (i = 0; i < rays; i++) {
      t = (i + 0.5) / rays * cells + 1;
      first[i] = Math.floor(t) - 1;
      t -= Math.floor(t);
      curve.push([(-t + 2 * t * t - t * t * t) / 2, (2 - 5 * t * t + 3 * t * t * t) / 2, (t + 4 * t * t - 3 * t * t * t) / 2, (t * t * t - t * t) / 2]);
      steep.push([(-1 + 4 * t - 3 * t * t) / 2, (9 * t * t - 10 * t) / 2, (1 + 8 * t - 9 * t * t) / 2, (3 * t * t - 2 * t) / 2].map(function (value) { return value * cells; }));
    }
    for (j = 0; j < across; j++) {
      level.push(row = new Float64Array(rays));
      rise.push(new Float64Array(rays));
      for (i = 0; i < rays; i++) for (k = 0; k < 4; k++) {
        at = heights[j * across + first[i] + k];
        row[i] += curve[i][k] * at;
        rise[j][i] += steep[i][k] * at;
      }
    }
    for (j = 0; j < rays; j++) for (k = 0; k < 4; k++) {
      w = curve[j][k];
      d = steep[j][k];
      row = level[first[j] + k];
      other = rise[first[j] + k];
      for (i = 0, at = j * rays; i < rays; i++, at++) {
        gx[at] += w * other[i];
        gy[at] += d * row[i];
      }
    }
    return { gx: gx, gy: gy };
  }

  // From the lowest to the highest place of the glass, in millimetres.
  function relief(heights) {
    var across = Math.sqrt(heights.length), low = Infinity, high = -Infinity, x, y;
    for (y = 1; y < across - 1; y++) for (x = 1; x < across - 1; x++) {
      low = Math.min(low, heights[y * across + x]);
      high = Math.max(high, heights[y * across + x]);
    }
    return (high - low) * WIDTH_MM;
  }

  // Puts tile n of the glass at the place order[n].
  function moveTiles(slopes, rays, tiles, order) {
    var size = rays / tiles, moved = { gx: new Float32Array(rays * rays), gy: new Float32Array(rays * rays) }, n, y, from, to;
    for (n = 0; n < order.length; n++) for (y = 0; y < size; y++) {
      from = (Math.floor(n / tiles) * size + y) * rays + n % tiles * size;
      to = (Math.floor(order[n] / tiles) * size + y) * rays + order[n] % tiles * size;
      moved.gx.set(slopes.gx.subarray(from, from + size), to);
      moved.gy.set(slopes.gy.subarray(from, from + size), to);
    }
    return moved;
  }

  // The way of every ray below the shaped top. It lands at x + height * dx, y + height * dy. Snell's law holds at both faces;
  // for light from straight above this is the same as Trace of the program. lamp: how far the light leans, in radians.
  function followRays(slopes, rays, data, lamp) {
    var count = rays * rays, way = { x: new Float32Array(count), y: new Float32Array(count), dx: new Float32Array(count), dy: new Float32Array(count) };
    var index = data.index, sine = Math.sin(lamp), cosine = Math.cos(lamp), k, gx, gy, long, before, after, bend, ox, oy, square, down, inside;
    for (k = 0; k < count; k++) {
      gx = slopes.gx[k];
      gy = slopes.gy[k];
      long = Math.sqrt(1 + gx * gx + gy * gy);
      before = (cosine + sine * gx) / long;                     // cosine of the angle to the glass, outside and inside
      after = Math.sqrt(1 - (1 - before * before) / (index * index));
      bend = (index * after - before) / long;
      ox = sine + bend * gx;
      oy = bend * gy;
      square = ox * ox + oy * oy;
      down = 1 / Math.sqrt(Math.max(1e-6, 1 - square));
      inside = data.thick / Math.sqrt(index * index - square);
      way.x[k] = (k % rays + 0.5) / rays + ox * inside;
      way.y[k] = (Math.floor(k / rays) + 0.5) / rays + oy * inside;
      way.dx[k] = ox * down;
      way.dy[k] = oy * down;
    }
    return way;
  }

  // Adds the light of all rays on side x side pixels of the table. left, top: where they begin; sharp: pixels in a width. 1 is the light without a glass.
  function collect(way, height, left, top, side, sharp) {
    var light = new Float32Array(side * side), share = sharp * sharp / way.x.length, k, x, y, at, fx, fy;
    for (k = 0; k < way.x.length; k++) {
      x = (way.x[k] + height * way.dx[k] - left) * sharp - 0.5;
      y = (way.y[k] + height * way.dy[k] - top) * sharp - 0.5;
      if (!(x >= -1 && y >= -1 && x < side && y < side)) continue;
      at = Math.floor(y) * side + Math.floor(x);
      fx = x - Math.floor(x);
      fy = y - Math.floor(y);
      if (x >= 0 && y >= 0) light[at] += share * (1 - fx) * (1 - fy);
      if (x < side - 1 && y >= 0) light[at + 1] += share * fx * (1 - fy);
      if (x >= 0 && y < side - 1) light[at + side] += share * (1 - fx) * fy;
      if (x < side - 1 && y < side - 1) light[at + side + 1] += share * fx * fy;
    }
    return light;
  }

  // How far the light moves sideways on its way through a flat glass and down to the table.
  function shadowShift(data, height, lamp) {
    var sine = Math.sin(lamp);
    return data.thick * sine / Math.sqrt(data.index * data.index - sine * sine) + height * Math.tan(lamp);
  }

  // The correlation of two pictures, 0 if one of them is the same everywhere.
  function correlation(one, other) {
    var n = one.length, a = 0, b = 0, aa = 0, bb = 0, ab = 0, k, spread;
    for (k = 0; k < n; k++) {
      a += one[k];
      b += other[k];
      aa += one[k] * one[k];
      bb += other[k] * other[k];
      ab += one[k] * other[k];
    }
    spread = (aa - a * a / n) * (bb - b * b / n);
    return spread > 1e-9 ? (ab - a * b / n) / Math.sqrt(spread) : 0;
  }

  // lit: one flag for each pixel. As much light as falls on the glass, on the lit pixels and a little on the others.
  function wantedPicture(lit, dim) {
    var values = Float32Array.from(lit, function (isLit) { return +isLit ? 1 : dim; }), sum = values.reduce(function (total, value) { return total + value; }, 0);
    return values.map(function (value) { return value * values.length / sum; });
  }

  // Teaches a new network to be the glass for another picture, as Train of the program does, but with fewer rays.
  // wanted: pixels x pixels numbers with a mean of 1. It uses nothing from outside, because its text also runs in a worker.
  function makeLearner(wanted, settings) {
    var INDEX = settings.index, TABLE = settings.table, THICK = settings.thick, UNIT = settings.unitHeight;
    var rays = settings.rays, corners = rays + 1, pixels = settings.pixels, margin = pixels / 8, screen = pixels + 2 * margin;
    var waves = settings.waves, steps = settings.steps, stepsDone = 0, waveX = randoms(waves, settings.waveSize), waveY = randoms(waves, settings.waveSize);
    var layers = [makeLayer(2 * waves, settings.hidden, 1), makeLayer(settings.hidden, settings.hidden, 1), makeLayer(settings.hidden, 1, 0.05)];
    var goals = [new Float64Array(screen * screen)], landing = new Float64Array(rays * rays * 5), gaps, x, y, side;

    for (y = 0; y < pixels; y++) for (x = 0; x < pixels; x++) goals[0][(y + margin) * screen + x + margin] = wanted[y * pixels + x];
    for (side = screen; side > 5; side /= 2) goals.push(shrink(goals[goals.length - 1], new Float64Array(side * side / 4), side));
    gaps = goals.map(function (goal) { return new Float64Array(goal.length); });

    function randoms(count, size) {
      return Float64Array.from({ length: count }, function () { return size * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); });
    }

    // The weights hold one neuron after the other, each with its bias at the end.
    function makeLayer(inputs, neurons, scale) {
      var count = (inputs + 1) * neurons, limit = Math.sqrt(6 / (inputs + neurons)) * scale;
      return { inputs: inputs, neurons: neurons, change: new Float64Array(count), mean: new Float64Array(count), square: new Float64Array(count),
        weights: Float64Array.from({ length: count }, function (none, n) { return n % (inputs + 1) === inputs ? 0 : (2 * Math.random() - 1) * limit; }) };
    }

    // Every new pixel is a 1 3 3 1 average each way. Backwards it carries the slopes of the small picture to the large one.
    function shrink(large, small, side, isBackwards) {
      var K = [0.125, 0.375, 0.375, 0.125], x, y, i, j, px, py, s = 0, sum;
      for (y = 0; y < side / 2; y++) for (x = 0; x < side / 2; x++, s++) {
        sum = 0;
        for (j = 0; j < 4; j++) for (i = 0; i < 4; i++) {
          px = 2 * x - 1 + i;
          py = 2 * y - 1 + j;
          if (px < 0 || px >= side || py < 0 || py >= side) continue;
          if (isBackwards) large[py * side + px] += K[i] * K[j] * small[s];
          else sum += K[i] * K[j] * large[py * side + px];
        }
        if (!isBackwards) small[s] = sum;
      }
      return small;
    }

    // Sines and cosines of all waves for a grid of places. A wave over the pane is a product of one across and one down.
    function placesAsWaves(left, top, step, across, finest) {
      var features = new Float64Array(across * across * 2 * waves), w, i, j, at, s, c, open, alongX, alongY;
      function line(wave, start) {
        return Float64Array.from({ length: 2 * across }, function (none, n) {
          var angle = 2 * Math.PI * wave * (start + (n >> 1) * step);
          return n & 1 ? Math.cos(angle) : Math.sin(angle);
        });
      }
      for (w = 0; w < waves; w++) {
        open = Math.max(0, Math.min(1, finest - Math.hypot(waveX[w], waveY[w])));
        alongX = line(waveX[w], left);
        alongY = line(waveY[w], top);
        for (j = 0, at = 2 * w; j < across; j++) {
          s = alongY[2 * j] * open;
          c = alongY[2 * j + 1] * open;
          for (i = 0; i < across; i++, at += 2 * waves) {
            features[at] = alongX[2 * i] * c + alongX[2 * i + 1] * s;
            features[at + 1] = alongX[2 * i + 1] * c - alongX[2 * i] * s;
          }
        }
      }
      return features;
    }

    // Four neurons for one place, which is much faster than one at a time. Every layer but the last has a multiple of four.
    function computeFour(values, from, inputs, weights, at, outputs, out) {
      var each = inputs + 1, a = 0, b = 0, c = 0, d = 0, i, v;
      for (i = from; i < from + inputs; i++, at++) {
        v = values[i];
        a += weights[at] * v;
        b += weights[at + each] * v;
        c += weights[at + 2 * each] * v;
        d += weights[at + 3 * each] * v;
      }
      outputs[out] = a + weights[at];
      outputs[out + 1] = b + weights[at + each];
      outputs[out + 2] = c + weights[at + 2 * each];
      outputs[out + 3] = d + weights[at + 3 * each];
    }
    function computeOne(values, from, inputs, weights, at) {
      var sum = weights[at + inputs], i;
      for (i = 0; i < inputs; i++) sum += weights[at + i] * values[from + i];
      return sum;
    }
    function compute(values, layer, isCurved) {
      var inputs = layer.inputs, neurons = layer.neurons, outputs = new Float64Array(values.length / inputs * neurons), from, n, out = 0;
      for (from = 0; from < values.length; from += inputs) {
        for (n = 0; n + 4 <= neurons; n += 4, out += 4) computeFour(values, from, inputs, layer.weights, n * (inputs + 1), outputs, out);
        for (; n < neurons; n++) outputs[out++] = computeOne(values, from, inputs, layer.weights, n * (inputs + 1));
      }
      if (isCurved) for (n = 0; n < outputs.length; n++) outputs[n] = Math.tanh(outputs[n]);
      layer.seen = values;
      layer.outputs = outputs;
      return outputs;
    }

    // Adds what one place says about the weights of four neurons.
    function changeFour(seen, from, inputs, change, at, errors, e) {
      var each = inputs + 1, a = errors[e], b = errors[e + 1], c = errors[e + 2], d = errors[e + 3], i, v;
      for (i = from; i < from + inputs; i++, at++) {
        v = seen[i];
        change[at] += a * v;
        change[at + each] += b * v;
        change[at + 2 * each] += c * v;
        change[at + 3 * each] += d * v;
      }
      change[at] += a;
      change[at + each] += b;
      change[at + 2 * each] += c;
      change[at + 3 * each] += d;
    }
    function changeOne(seen, from, inputs, change, at, error) {
      for (var i = 0; i < inputs; i++) change[at + i] += error * seen[from + i];
      change[at + inputs] += error;
    }
    function passBack(before, from, inputs, weights, at, error) {
      for (var i = 0; i < inputs; i++) before[from + i] += error * weights[at + i];
    }
    // errors: how the error rises with each output of the layer. Finds the same for its weights and returns it for its inputs.
    function goBack(errors, layer, isCurved) {
      var inputs = layer.inputs, neurons = layer.neurons, before = layer === layers[0] ? null : new Float64Array(layer.seen.length), n, from, e = 0;
      layer.change.fill(0);
      if (isCurved) for (n = 0; n < errors.length; n++) errors[n] *= 1 - layer.outputs[n] * layer.outputs[n];
      for (from = 0; from < layer.seen.length; from += inputs, e += neurons) {
        for (n = 0; n + 4 <= neurons; n += 4) changeFour(layer.seen, from, inputs, layer.change, n * (inputs + 1), errors, e + n);
        for (; n < neurons; n++) changeOne(layer.seen, from, inputs, layer.change, n * (inputs + 1), errors[e + n]);
        if (before) for (n = 0; n < neurons; n++) passBack(before, from, inputs, layer.weights, n * (inputs + 1), errors[e + n]);
      }
      return before;
    }

    // One step of Adam.
    function update(layer, rate) {
      var fixMean = 1 - Math.pow(0.9, stepsDone + 1), fixSquare = 1 - Math.pow(0.999, stepsDone + 1), n, g;
      for (n = 0; n < layer.weights.length; n++) {
        g = layer.change[n];
        layer.mean[n] = 0.9 * layer.mean[n] + 0.1 * g;
        layer.square[n] = 0.999 * layer.square[n] + 0.001 * g * g;
        layer.weights[n] -= rate * layer.mean[n] / fixMean / (Math.sqrt(layer.square[n] / fixSquare) + 1e-8);
      }
    }

    function askHeights(left, top, step, across, finest) {
      var values = placesAsWaves(left, top, step, across, finest);
      return compute(compute(compute(values, layers[0], true), layers[1], true), layers[2], false).map(function (value) { return value * UNIT; });
    }

    function pixelAt(x, y) { return x < 0 || y < 0 || x >= screen || y >= screen ? -1 : y * screen + x; }

    // How the error of the light rises with every height, as LightError of the program finds it.
    function findSlopes(heights, left, top, late) {
      var step = 1 / rays, share = step * pixels * step * pixels, light = gaps[0], slopes = new Float64Array(heights.length);
      var i, j, k, l, n, r, c, u, q, b, db, f, df, gx, gy, x, y, fx, fy, at, ex, ey, sx, sy;
      function fall(m, dm, down) {
        var c = 1 / Math.sqrt(1 - u * m * m);
        f += down * m * c;
        df += down * c * c * c * (dm + m * m * m / 2);
      }
      light.fill(0);
      for (j = r = 0; j < rays; j++) for (i = 0; i < rays; i++, r += 5) {
        k = j * corners + i;
        gx = (heights[k + 1] - heights[k] + heights[k + corners + 1] - heights[k + corners]) / (2 * step);
        gy = (heights[k + corners] - heights[k] + heights[k + corners + 1] - heights[k + 1]) / (2 * step);
        u = gx * gx + gy * gy;
        q = Math.sqrt(INDEX * INDEX + (INDEX * INDEX - 1) * u);
        b = (q - 1) / (1 + u);
        db = ((INDEX * INDEX - 1) / (2 * q) - b) / (1 + u);
        f = df = 0;
        fall(b, db, TABLE);
        fall(b / INDEX, db / INDEX, THICK);
        landing[r] = (left + (i + 0.5) * step + f * gx) * pixels + margin - 0.5;
        landing[r + 1] = (top + (j + 0.5) * step + f * gy) * pixels + margin - 0.5;
        landing[r + 2] = (f + 2 * gx * gx * df) * pixels;
        landing[r + 3] = (f + 2 * gy * gy * df) * pixels;
        landing[r + 4] = 2 * gx * gy * df * pixels;
        x = Math.floor(landing[r]);
        y = Math.floor(landing[r + 1]);
        fx = landing[r] - x;
        fy = landing[r + 1] - y;
        for (n = 0; n < 4; n++) {
          at = pixelAt(x + (n & 1), y + (n >> 1));
          if (at >= 0) light[at] += share * (n & 1 ? fx : 1 - fx) * (n >> 1 ? fy : 1 - fy);
        }
      }
      for (k = 0; k < light.length; k++) light[k] -= goals[0][k];
      for (l = 1; l < gaps.length; l++) shrink(gaps[l - 1], gaps[l], screen >> (l - 1));
      for (l = 0; l < gaps.length; l++) {
        c = 2 * Math.pow(4 - 2.5 * late, l - gaps.length) / gaps[l].length;
        for (k = 0; k < gaps[l].length; k++) gaps[l][k] *= c;
      }
      for (l = gaps.length - 1; l > 0; l--) shrink(gaps[l - 1], gaps[l], screen >> (l - 1), true);

      for (j = r = 0; j < rays; j++) for (i = 0; i < rays; i++, r += 5) {
        x = Math.floor(landing[r]);
        y = Math.floor(landing[r + 1]);
        fx = landing[r] - x;
        fy = landing[r + 1] - y;
        ex = ey = 0;
        for (n = 0; n < 4; n++) {
          at = pixelAt(x + (n & 1), y + (n >> 1));
          if (at < 0) continue;
          ex += light[at] * share * (n & 1 ? 1 : -1) * (n >> 1 ? fy : 1 - fy);
          ey += light[at] * share * (n >> 1 ? 1 : -1) * (n & 1 ? fx : 1 - fx);
        }
        sx = (ex * landing[r + 2] + ey * landing[r + 4]) / (2 * step);
        sy = (ex * landing[r + 4] + ey * landing[r + 3]) / (2 * step);
        k = j * corners + i;
        slopes[k] -= sx + sy;
        slopes[k + 1] += sx - sy;
        slopes[k + corners] += sy - sx;
        slopes[k + corners + 1] += sx + sy;
      }
      c = TABLE * (INDEX - 1) / (step * step);                         // the price of curved glass
      for (j = 1; j < rays; j++) for (i = 1; i < rays; i++) {
        k = j * corners + i;
        b = 2 * settings.curved / (rays * rays) * c * c * (heights[k - 1] + heights[k + 1] + heights[k - corners] + heights[k + corners] - 4 * heights[k]);
        slopes[k - 1] += b;
        slopes[k + 1] += b;
        slopes[k - corners] += b;
        slopes[k + corners] += b;
        slopes[k] -= 4 * b;
      }
      return slopes;
    }

    function learn() {
      var done = stepsDone / steps, left = (Math.random() - 0.5) / rays, top = (Math.random() - 0.5) / rays, heights, errors, rate;
      heights = askHeights(left, top, 1 / rays, corners, 2 * Math.pow(10, Math.min(1, done / 0.7)));
      errors = findSlopes(heights, left, top, Math.max(0, Math.min(1, (done - 0.45) / 0.4))).map(function (value) { return value * UNIT * settings.gain; });
      rate = settings.rate * Math.min(1, 0.02 + 8 * done) * (0.02 + 0.49 * (1 + Math.cos(Math.PI * done)));
      errors = goBack(errors, layers[2], false);
      goBack(goBack(errors, layers[1], true), layers[0], true);
      layers.forEach(function (layer) { update(layer, rate); });
      stepsDone++;
    }

    // heights: across x across of them, with one row outside each edge of the pane, as KeepGlass of the program writes them.
    return { learn: learn, heights: function (across) {
      var step = 1 / (across - 3);
      return Float32Array.from(askHeights(-step, -step, step, across, 1e9));
    } };
  }

  // Gives all lessons, one after the other, and tells about every tenth one. Returns the function that ends it. Runs in a worker, too.
  function teach(wanted, settings, tell) {
    var learner = makeLearner(wanted, settings), done = 0, isOver = false;
    function lesson() {
      if (isOver) return;
      learner.learn();
      done++;
      if (done % 10 === 0 || done === settings.steps) tell({ done: done, heights: learner.heights(done === settings.steps ? 131 : 67) });
      if (done < settings.steps) setTimeout(lesson, 0);
    }
    setTimeout(lesson, 0);
    return function () { isOver = true; };
  }

  // Runs teach beside the page, or inside it where the browser allows no worker. Returns the function that ends it.
  function teachBeside(wanted, settings, tell) {
    var text = makeLearner + ';' + teach + ';onmessage=function(event){teach(event.data[0],event.data[1],function(news){postMessage(news);});};';
    var address = URL.createObjectURL(new Blob([text], { type: 'text/javascript' })), worker, end;
    function teachHere() { end = teach(wanted, settings, tell); }
    end = function () { worker.terminate(); };
    try {
      worker = new Worker(address);
      worker.onmessage = function (event) { tell(event.data); };
      worker.onerror = teachHere;
      worker.postMessage([wanted, settings]);
    } catch (error) {
      teachHere();
    }
    return function () { end(); URL.revokeObjectURL(address); };
  }

  // ---- drawing ----

  // The colour of the table under so much light, as a table of 256 steps for each unit of light.
  var COLOURS = (function () {
    var colours = new Uint8ClampedArray(3 * 256 * 12), n, c;
    for (n = 0; n < colours.length / 3; n++) for (c = 0; c < 3; c++) colours[3 * n + c] = TABLE[c] + (LIGHT[c] - TABLE[c]) * (1 - Math.exp(-STRENGTH[c] * n / 256));
    return colours;
  }());
  function colourAt(light) { return 3 * Math.min(256 * 12 - 1, Math.round(light * 256)); }

  // Draws size x size pixels of a picture of light that is side pixels wide, from the pixel (left, top) on.
  function drawLight(canvas, light, side, left, top, size) {
    var pen = canvas.getContext('2d'), image, x, y, from, to = 0;
    if (canvas.width !== size) canvas.width = canvas.height = size;
    image = pen.createImageData(size, size);
    for (y = 0; y < size; y++) for (x = 0; x < size; x++) {
      from = colourAt(light[(y + top) * side + x + left]);
      image.data[to++] = COLOURS[from];
      image.data[to++] = COLOURS[from + 1];
      image.data[to++] = COLOURS[from + 2];
      image.data[to++] = 255;
    }
    pen.putImageData(image, 0, 0);
  }

  // What the glass mirrors: a window with many small panes in a dark room. The ripples break it into glints.
  function roomLight(x, z) {
    var u = Math.abs(x) + 0.05, v = Math.abs(z - Math.sin(LEAN)) + 0.04;
    function edge(value) { return Math.max(0, Math.min(1, value * 40)); }
    return 0.2 + 7 * edge(0.35 - u) * edge(0.24 - v) * edge(Math.abs(u % 0.1 - 0.05) - 0.006) * edge(Math.abs(v % 0.08 - 0.04) - 0.006);
  }

  // The view from the side. draw(state) shows the table, the light on it, the rays and the glass, through which one sees the table.
  function makeScene(canvas, rays, data) {
    var pen = canvas.getContext('2d'), pane = document.createElement('canvas'), panePen = pane.getContext('2d'), width = 0, height = 0, zoom = 1, focus, eye, floorX, floorY, back;
    var upY = -Math.sin(LEAN), upZ = Math.cos(LEAN), aheadY = -Math.cos(LEAN), aheadZ = -Math.sin(LEAN);

    // Where the line of sight through a pixel goes, not of length 1.
    function sight(px, py) {
      var u = (px - width / 2) / focus, v = (height / 2 - py) / focus;
      return [u, aheadY + v * upY, aheadZ + v * upZ];
    }
    function project(x, y, z) {
      var dy = y - eye[1], dz = z - eye[2], depth = dy * aheadY + dz * aheadZ;
      return [width / 2 + focus * (x - eye[0]) / depth, height / 2 - focus * (dy * upY + dz * upZ) / depth];
    }
    function resize() {
      var box = canvas.getBoundingClientRect(), x, y, at = 0, line, far, glow, c;
      zoom = Math.min(1.5, window.devicePixelRatio || 1);
      if (Math.round(box.width * zoom) === width && Math.round(box.height * zoom) === height) return;
      canvas.width = width = Math.max(1, Math.round(box.width * zoom));
      canvas.height = height = Math.max(1, Math.round(box.height * zoom));
      focus = DISTANCE * Math.min(height / 4.4, (width - 40 * zoom) / 2.93);     // room for the highest glass, and for the ruler with its numbers
      eye = [0.5, 0.5 + DISTANCE * Math.cos(LEAN), 2.33 + DISTANCE * Math.sin(LEAN)];
      floorX = new Float32Array(width * height);
      floorY = new Float32Array(width * height);
      back = pen.createImageData(width, height);
      for (y = 0; y < height; y++) for (x = 0; x < width; x++, at++) {
        line = sight(x + 0.5, y + 0.5);
        far = -eye[2] / line[2];
        floorX[at] = eye[0] + far * line[0];
        floorY[at] = eye[1] + far * line[1];
        glow = tableGlow(floorX[at], floorY[at]);
        for (c = 0; c < 3; c++) back.data[4 * at + c] = TABLE[c] * glow;
        back.data[4 * at + 3] = 255;
      }
    }
    // The table gets darker away from the light.
    function tableGlow(x, y) { return 0.35 + 1.15 / (1 + 0.22 * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5))); }

    // The light at a place of the table, between the pixels of state.light.
    function lightAt(state, x, y) {
      var side = state.side, light = state.light, u = (x - state.left) * SHARP - 0.5, v = (y - state.top) * SHARP - 0.5, i = Math.floor(u), j = Math.floor(v), at = j * side + i;
      if (i < 0 || j < 0 || i >= side - 1 || j >= side - 1) return 0;
      u -= i;
      v -= j;
      return (light[at] * (1 - u) + light[at + 1] * u) * (1 - v) + (light[at + side] * (1 - u) + light[at + side + 1] * u) * v;
    }

    // The part of the picture inside four corners: [left, top, right, bottom] in whole pixels.
    function frame(corners) {
      var xs = corners.map(function (p) { return p[0]; }), ys = corners.map(function (p) { return p[1]; });
      return [Math.max(0, Math.floor(Math.min.apply(null, xs))), Math.max(0, Math.floor(Math.min.apply(null, ys))),
        Math.min(width, Math.ceil(Math.max.apply(null, xs))), Math.min(height, Math.ceil(Math.max.apply(null, ys)))];
    }
    function square(left, top, right, bottom, z) { return [project(left, top, z), project(right, top, z), project(right, bottom, z), project(left, bottom, z)]; }
    function outline(points) {
      pen.beginPath();
      points.forEach(function (p) { pen.lineTo(p[0], p[1]); });
      pen.closePath();
    }

    function drawTable(state) {
      var image = new ImageData(new Uint8ClampedArray(back.data), width, height), wide = state.side / SHARP, x, y, at, from, c, light;
      var box = frame(square(state.left, state.top, state.left + wide, state.top + wide, 0));
      for (y = box[1]; y < box[3]; y++) for (x = box[0]; x < box[2]; x++) {
        at = y * width + x;
        light = lightAt(state, floorX[at], floorY[at]);
        if (!light) continue;
        from = colourAt(light);
        for (c = 0; c < 3; c++) image.data[4 * at + c] += COLOURS[from + c] - TABLE[c];
      }
      pen.putImageData(image, 0, 0);
    }

    // Every pixel of the glass: the line of sight bends at both faces to the table, and a part of it is mirrored at the top.
    function drawGlass(state) {
      var corners = square(0, 0, 1, 1, state.height + data.thick), box = frame(corners), wide = box[2] - box[0], high = box[3] - box[1], image, x, y, line, far, px, py, k, gx, gy, long, vx, vy, vz;
      var before, after, bend, ox, oy, down, inside, mirrored, room, from, glow, to, c;
      if (wide < 1 || high < 1) return;
      if (pane.width !== wide || pane.height !== high) { pane.width = wide; pane.height = high; }
      image = panePen.createImageData(wide, high);
      for (y = 0; y < high; y++) for (x = 0; x < wide; x++) {
        line = sight(x + box[0] + 0.5, y + box[1] + 0.5);
        far = (state.height + data.thick - eye[2]) / line[2];
        px = eye[0] + far * line[0];
        py = eye[1] + far * line[1];
        if (px < 0 || py < 0 || px >= 1 || py >= 1) continue;
        k = Math.floor(py * rays) * rays + Math.floor(px * rays);
        long = Math.hypot(line[0], line[1], line[2]);
        vx = line[0] / long;
        vy = line[1] / long;
        vz = line[2] / long;
        gx = state.slopes.gx[k];
        gy = state.slopes.gy[k];
        long = Math.sqrt(1 + gx * gx + gy * gy);
        before = Math.max(0, (vx * gx + vy * gy - vz) / long);
        after = Math.sqrt(1 - (1 - before * before) / (data.index * data.index));
        bend = (data.index * after - before) / long;
        ox = vx + bend * gx;
        oy = vy + bend * gy;
        down = 1 - ox * ox - oy * oy;
        mirrored = 0.039 + 0.961 * Math.pow(1 - before, 5);
        room = 255 * mirrored * roomLight(vx - 2 * before * gx / long, vz + 2 * before / long);
        to = 4 * (y * wide + x);
        image.data[to + 3] = 255;
        if (down > 0.01) {
          inside = data.thick / Math.sqrt(data.index * data.index - 1 + down);
          px += ox * inside + state.height * ox / Math.sqrt(down);
          py += oy * inside + state.height * oy / Math.sqrt(down);
          from = colourAt(lightAt(state, px, py));
          glow = tableGlow(px, py);
        } else from = glow = 0;
        for (c = 0; c < 3; c++) image.data[to + c] = (1 - mirrored) * (COLOURS[from + c] - TABLE[c] + TABLE[c] * glow) + room * (0.8 + 0.1 * c) + 7 + 3 * c;
      }
      panePen.putImageData(image, 0, 0);
      pen.drawImage(pane, box[0], box[1]);
    }

    // Some of the rays, above or below the glass. Where many run together, they look brighter.
    function drawRays(state, isBelow) {
      var n, k, x, y, from, to, high = state.height + data.thick, slant = Math.tan(state.lamp);
      pen.globalCompositeOperation = 'lighter';
      pen.lineWidth = 1.3 * zoom;
      pen.strokeStyle = 'rgba(255,190,105,' + (isBelow ? 0.1 : 0.055) + ')';
      for (n = 0; n < BEAMS; n++) {
        k = Math.floor((n + 0.5) / BEAMS * rays) * rays + Math.floor(n * 0.618034 % 1 * rays);        // evenly spread, but in no rows
        x = (k % rays + 0.5) / rays;
        y = (Math.floor(k / rays) + 0.5) / rays;
        from = project(x, y, high);
        to = isBelow ? project(state.way.x[k] + state.height * state.way.dx[k], state.way.y[k] + state.height * state.way.dy[k], 0) : project(x - 4 * slant, y, high + 4);
        pen.beginPath();
        pen.moveTo(from[0], from[1]);
        pen.lineTo(to[0], to[1]);
        pen.stroke();
      }
      pen.globalCompositeOperation = 'source-over';
    }

    // The front side of the glass, and its edges.
    function drawEdges(state) {
      var low = square(0, 0, 1, 1, state.height), high = square(0, 0, 1, 1, state.height + data.thick);
      outline([high[3], high[2], low[2], low[3]]);
      pen.fillStyle = 'rgba(150,215,205,.6)';
      pen.fill();
      outline(high);
      pen.lineWidth = 1.2 * zoom;
      pen.strokeStyle = 'rgba(205,240,235,.75)';
      pen.stroke();
    }

    // A ruler beside the light, with a mark where the picture is wanted.
    function drawRuler(state) {
      var x = 1.62, n, from, to;
      function text(words, x, y, colour) {
        pen.fillStyle = colour;
        pen.fillText(words, x, y);
      }
      function stroke(from, to, colour) {
        pen.strokeStyle = colour;
        pen.beginPath();
        pen.moveTo(from[0], from[1]);
        pen.lineTo(to[0], to[1]);
        pen.stroke();
      }
      if (state.lamp > 0.02) x = -0.62;
      pen.lineWidth = zoom;
      pen.font = Math.min(13 * zoom, width / 14) + 'px system-ui,"Segoe UI",sans-serif';
      pen.textBaseline = 'middle';
      pen.textAlign = x > 0 ? 'left' : 'right';
      to = x > 0 ? 1 : -1;
      stroke(project(x, 0.5, 0), project(x, 0.5, data.highest), '#868e96');
      for (n = 0; n <= data.highest * 2 + 0.01; n++) {
        from = project(x, 0.5, n / 2);
        stroke(from, [from[0] + to * (n % 2 ? 5 : 9) * zoom, from[1]], '#868e96');
        if (n % 2 === 0) text(n / 2 * WIDTH_MM / 10 + (n ? '' : ' cm'), from[0] + to * 14 * zoom, from[1], '#ced4da');
      }
      from = project(x, 0.5, state.height);
      text(x > 0 ? '◀' : '▶', from[0] + to * zoom, from[1], '#f8f9fa');
    }

    return {
      resize: resize,
      draw: function (state) {
        drawTable(state);
        drawRays(state, true);
        drawGlass(state);
        drawEdges(state);
        drawRays(state, false);
        drawRuler(state);
      },
      // Where the glass is, in pixels of the page, and how many of them it moves for a rise of one width.
      place: function (height) {
        var box = frame(square(0, 0, 1, 1, height + data.thick).concat(square(0, 0, 1, 1, height)));
        return { left: box[0] / zoom, top: box[1] / zoom, width: (box[2] - box[0]) / zoom, height: (box[3] - box[1]) / zoom,
          rise: (project(0.5, 0.5, height - 0.05)[1] - project(0.5, 0.5, height + 0.05)[1]) * 10 / zoom };
      }
    };
  }

  // ---- pictures to choose, x and y from 0 to 1 ----

  function isHeart(x, y) {
    var u = (x - 0.5) / 0.33, v = (0.53 - y) / 0.33, w = u * u + v * v - 1;
    return w * w * w < u * u * v * v * v;
  }
  function isStar(x, y) {
    var turn = 2 * Math.PI / 5, angle = Math.abs((Math.atan2(x - 0.5, 0.53 - y) + 2.5 * turn) % turn - turn / 2), far = Math.hypot(x - 0.5, y - 0.53);
    angle = turn / 2 - angle;
    var u = far * Math.cos(angle), v = far * Math.sin(angle), bx = 0.18 * Math.cos(turn / 2), by = 0.18 * Math.sin(turn / 2);
    return (bx - 0.44) * v - by * (u - 0.44) > 0;
  }
  function pictureOf(isLit, pixels) {
    return Uint8Array.from({ length: pixels * pixels }, function (none, n) { return isLit((n % pixels + 0.5) / pixels, (Math.floor(n / pixels) + 0.5) / pixels); });
  }
  // Thick letters, as large as the picture allows.
  function pictureOfText(text, pixels) {
    var canvas = document.createElement('canvas'), pen = canvas.getContext('2d'), image, size;
    canvas.width = canvas.height = pixels;
    pen.font = '900 100px system-ui,"Segoe UI",sans-serif';
    size = Math.min(pixels, pixels * 0.86 * 100 / pen.measureText(text).width);
    pen.font = '900 ' + size + 'px system-ui,"Segoe UI",sans-serif';
    pen.textAlign = 'center';
    pen.fillText(text, pixels / 2, pixels / 2 + size * 0.36);
    image = pen.getImageData(0, 0, pixels, pixels).data;
    return Uint8Array.from({ length: pixels * pixels }, function (none, n) { return image[4 * n + 3] > 127; });
  }

  function likenessWords(value) {
    value = Math.round(value * 100) / 100;                    // as the page shows it
    return value >= 0.9 ? 'almost the wanted picture' : value >= 0.75 ? 'much like the wanted picture' : value >= 0.5 ? 'somewhat like the wanted one' : value >= 0.25 ? 'only a little like it' : 'hardly like it at all';
  }
  function numberText(value, decimals) { return value.toFixed(decimals || 2).replace(/^-(0\.0+)$/, '$1').replace('-', '−'); }

  // ---- the page ----

  function show(root, data) {
    var rays = Math.round(Math.sqrt(data.testRays)), pixels = data.pixels, last = data.stages.length - 1;
    var catWanted = wantedPicture(data.lit, data.dim), glasses = {}, choice = 'flat', height = data.table, lamp = 0;
    var isDue = false, way = null, wayKey = null, shuffles = 0, stop = null, drawn = pictureOf(isHeart, pixels);
    var scenes, current = 0, motion = null, isFree = false;     // the step of the story; its movement; at its end the visitor does what he likes
    var glassButtons, heightSlider, heightText, lampSlider, lampText, above, number, words, target, scene, handle, film, own = {}, more, wake;
    var title, texts, controls, next, again;

    // ---- glasses ----

    // The light under a glass at a height, around the place where a flat glass would throw it: the likeness, and the picture of it.
    function test(way, height, lamp, wanted) {
      var margin = pixels / 8, side = pixels + 2 * margin, light = collect(way, height, shadowShift(data, height, lamp) - margin / pixels, -margin / pixels, side, pixels), inner = new Float32Array(pixels * pixels), y;
      for (y = 0; y < pixels; y++) inner.set(light.subarray((y + margin) * side + margin, (y + margin) * side + margin + pixels), y * pixels);
      return { light: inner, likeness: correlation(inner, wanted) };
    }
    function makeGlass(slopes, wanted, high) {
      var glass = { slopes: slopes, wanted: wanted, relief: high };
      glass.best = test(followRays(slopes, rays, data, 0), data.table, 0, wanted);
      return glass;
    }
    function glassOf(name) {
      var heights, stage = +name.slice(5);
      if (!glasses[name]) {
        if (name === 'flat') glasses[name] = makeGlass({ gx: new Float32Array(rays * rays), gy: new Float32Array(rays * rays) }, catWanted, 0);
        else {
          heights = examplePage.singles(data.stages[stage].heights);
          glasses[name] = makeGlass(findSlopes(heights, rays), catWanted, relief(heights));
        }
      }
      return glasses[name];
    }
    // The first order is that of the program's test, later ones are by chance.
    function shuffle() {
      var trained = glassOf('stage' + last), tiles = data.tiles, order = [], n, other, kept;
      for (n = 0; n < tiles * tiles; n++) order.push((Math.floor(n / tiles) + n % tiles + 1) % tiles * tiles + (n % tiles + 2) % tiles);
      if (shuffles++) for (n = order.length - 1; n > 0; n--) {
        other = Math.floor(Math.random() * (n + 1));
        kept = order[n];
        order[n] = order[other];
        order[other] = kept;
      }
      glasses.shuffled = makeGlass(moveTiles(trained.slopes, rays, tiles, order), catWanted, trained.relief);
      wayKey = null;
    }

    // ---- what the page shows ----

    function lessonText(glass, likeness) {
      var stage = choice.slice(0, 5) === 'stage' ? +choice.slice(5) : -1, isMissed = likeness < 0.8 * glass.best.likeness;
      if (choice === 'flat') return 'A flat glass sends the light straight down. Without ripples there is no picture.';
      if (choice === 'shuffled') return 'The same glass, cut into ' + data.tiles * data.tiles + ' tiles that changed places.';
      if (choice === 'own' && stop) return 'The new glass is learning. In every round its ripples change a little.';
      if (stage === 0 && last > 0) return 'Before the practice the glass is almost flat, with ripples made by chance.';
      if (glass.best.likeness < 0.5) return 'This glass needs more practice. Even at the height for which it is made, it gives no clear picture.';
      if (isMissed && Math.abs(lamp) > 0.03) return 'The glass is made for light from straight above. Light at a slant takes other ways, and the picture suffers.';
      if (isMissed && height < data.table) return 'Too low: the rays have not gone far enough to reach their places. Lift the glass.';
      if (isMissed) return 'Too high: the rays have run on past their places, and the picture loses its shape. Lower the glass.';
      return 'Nothing is painted on the glass. Its ripples, ' + glass.relief.toFixed(1) + ' mm from the lowest to the highest place, bend the light to where the picture needs it.';
    }

    function draw() {
      var glass = choice === 'own' ? own.glass : glassOf(choice), key = choice + lamp, side = Math.round((1 + 2 * REACH) * SHARP), shift = shadowShift(data, height, lamp), light, result, cut = Math.round((REACH - RIM) * SHARP), place;
      isDue = false;
      if (wayKey !== key) way = followRays(glass.slopes, rays, data, lamp);
      wayKey = key;
      light = collect(way, height, shift - REACH, -REACH, side, SHARP);
      result = test(way, height, lamp, glass.wanted);
      drawLight(above, light, side, cut, cut, side - 2 * cut);
      scene.resize();
      scene.draw({ slopes: glass.slopes, way: way, height: height, lamp: lamp, light: light, side: side, left: shift - REACH, top: -REACH });
      place = scene.place(height);
      handle.rise = place.rise;
      ['left', 'top', 'width', 'height'].forEach(function (name) { handle.style[name] = place[name] + 'px'; });
      // A plain patch is no picture; what is measured there comes from its edge.
      setText(number, choice === 'flat' ? '–' : numberText(result.likeness));
      setText(words, choice === 'flat' ? 'a plain patch, no picture' : likenessWords(result.likeness));
      if (target.shown !== glass.wanted) drawLight(target, target.shown = glass.wanted, pixels, 0, 0, pixels);
      tell(glass, result.likeness);
      heightSlider.value = height * WIDTH_MM;
      setText(heightText, (height * WIDTH_MM / 10).toFixed(1) + ' cm');
      heightSlider.setAttribute('aria-valuetext', heightText.textContent);
      lampSlider.value = lamp * 180 / Math.PI;
      setText(lampText, Math.round(lampSlider.value) === 0 ? 'from above' : Math.abs(Math.round(lampSlider.value)) + '° slant');
      lampSlider.setAttribute('aria-valuetext', lampText.textContent);
      examplePage.press(glassButtons, ['stage' + last, 'shuffled', 'flat', 'own'].indexOf(choice));
      examplePage.press(film.map(function (item) { return item.button; }), choice.slice(0, 5) === 'stage' ? +choice.slice(5) : -1);
      wake();
    }
    // One drawing for each picture of the screen, however often the hand moves.
    function drawSoon() {
      if (isDue) return;
      isDue = true;
      requestAnimationFrame(draw);
    }
    function setHeight(value) {
      height = Math.max(data.lowest, Math.min(data.highest, value));
      drawSoon();
    }
    function choose(name) {
      choice = name;
      drawSoon();
    }
    function toRightPlace() {
      lamp = 0;
      height = data.table;
    }

    // ---- the story ----

    // text(glass, likeness) returns the paragraphs. move(part) sets the glass, part from 0 to 1 of the seconds of the step.
    function buildStory() {
      var rounds = data.stages[last].steps.toLocaleString('en'), isGood = data.after >= 0.5;
      function between(from, to, part) { return from + (to - from) * part * part * (3 - 2 * part); }
      scenes = [
        { title: 'First, a flat glass', next: 'Let a network shape the glass', start: function () { choice = 'flat'; },
          text: function () {
            return ['The light goes straight through and makes a plain bright patch.',
              'A cat needs more light on its face, and less in its eyes and around it. But clear glass cannot hold light back. It can only send it somewhere else.'];
          } },
        { title: 'The network practises', next: isGood ? 'Put the glass down' : 'Try the glass yourself', seconds: 1.1 * last + 0.1,
          move: function (part) { choice = 'stage' + Math.min(last, Math.floor(part * (1.1 * last + 0.1) / 1.1)); },
          text: function (glass) {
            if (motion) return ['The network decides how high the glass is at each place. In each round, rays fall through the glass, and every ripple changes a little to bring the light closer to the wanted cat.',
              'After round ' + data.stages[+choice.slice(5)].steps.toLocaleString('en') + ' of ' + rounds];
            if (!isGood) return ['After ' + rounds + (last && data.stages[last].steps === 1 ? ' round' : ' rounds') + ' the light is still no clear cat. This glass needs more practice.'];
            return ['After ' + rounds + ' rounds the light draws the cat. The glass is as clear as before.',
              'Its ripples, ' + glass.relief.toFixed(1) + ' mm from the lowest to the highest place, send light away from the eyes and onto the face.',
              'So what happens if you put the glass down, close to the table?'];
          } },
        { title: 'Down to the table', next: 'Lift it up high', seconds: 3, move: function (part) { height = between(data.table, data.lowest, part); },
          text: function (glass, likeness) {
            if (motion) return ['The same glass goes down. Watch the cat.'];
            return [likeness < 0.8 * glass.best.likeness ? 'The cat fades, although the glass is the same.' : 'The light changes only a little.',
              'The ripples turn each ray only a little to the side. This close to the table, the rays land before they have come far from where they began.',
              'Then is higher better?'];
          } },
        { title: 'Up, and past the right place', next: 'Cut the glass into tiles', seconds: 6, move: function (part) { height = between(data.lowest, data.highest, part); },
          text: function (glass, likeness) {
            if (motion) return ['The same glass goes up. Watch the cat come and go.'];
            return [likeness < 0.8 * glass.best.likeness ? 'Too high: the rays run on past their places, and the cat loses its shape.' : 'Even up here the light still looks like the wanted cat.',
              'The network made this glass for a height of ' + data.table * WIDTH_MM / 10 + ' cm.',
              'One last test: does it matter where each ripple is?'];
          } },
        { title: 'The same ripples in other places', next: 'Now you', start: function () { shuffles = 0; shuffle(); choice = 'shuffled'; },
          text: function (glass, likeness) {
            return ['The glass is back at ' + data.table * WIDTH_MM / 10 + ' cm, but it is cut into ' + data.tiles * data.tiles + ' tiles that changed places.',
              likeness < 0.5 ? 'The cat is gone. So clear glass can draw a cat, but only with every ripple in its right place.' : 'The light still looks somewhat like the cat.'];
          } },
        { title: 'Now you', isFree: true, start: function () { choice = 'stage' + last; },
          text: function (glass, likeness) { return [lessonText(glass, likeness)]; } }
      ];
      if (!isGood) scenes.splice(2, 3);
    }
    function goTo(n) {
      var step = scenes[n];
      current = n;
      isFree = !!step.isFree;
      if (n !== 3) toRightPlace();
      if (step.start) step.start();
      motion = step.move ? { seconds: 0 } : null;
      if (motion) step.move(0);
      more.hidden = controls.hidden = again.hidden = !isFree;
      handle.hidden = !isFree;
      drawSoon();
    }
    // While something moves, a screen reader does not have to hear every sentence.
    function tell(glass, likeness) {
      var step = scenes[current], parts = step.text(glass, likeness);
      texts.setAttribute('aria-live', motion ? 'off' : 'polite');
      setText(title, step.title);
      while (texts.children.length > parts.length) texts.lastChild.remove();
      parts.forEach(function (part, n) { setText(texts.children[n] || html(texts, 'p'), part); });
      next.hidden = !!motion || !step.next;
      setText(next, step.next || '');
    }
    function move(seconds) {
      var step = scenes[current];
      motion.seconds += seconds;
      step.move(Math.min(1, motion.seconds / step.seconds));
      if (motion.seconds >= step.seconds) motion = null;
      draw();
    }

    // ---- the parts of the page ----

    function addSlider(parent, name, low, high, step, input) {
      var box = html(parent, 'label', 'glass-slider'), slider;
      html(box, 'span', '', name);
      slider = html(box, 'input');
      slider.type = 'range';
      slider.min = low;
      slider.max = high;
      slider.step = step;
      slider.oninput = function () { input(+slider.value); };
      return { slider: slider, text: html(box, 'span', 'glass-value') };
    }

    function buildStage() {
      var stage = html(root, 'div', 'glass-stage'), one, left, right, column, box, story, grabbed = null;
      left = examplePage.panel(stage, 'var(--blue)', 'The glass in the light', 'Its height above the table is in cm.');
      left.classList.add('glass-side');
      box = html(left, 'div', 'glass-scene');
      one = html(box, 'canvas');
      one.setAttribute('role', 'img');
      one.setAttribute('aria-label', 'A clear glass in the air, with light falling through it onto a dark table');
      scene = makeScene(one, rays, data);
      handle = html(box, 'div', 'glass-handle');
      handle.onpointerdown = function (event) {
        event.preventDefault();
        handle.setPointerCapture(event.pointerId);
        grabbed = { y: event.clientY, height: height, rise: handle.rise };
        setHeight(height);
      };
      handle.onpointermove = function (event) { if (grabbed) setHeight(grabbed.height + (grabbed.y - event.clientY) / grabbed.rise); };
      handle.onpointerup = handle.onpointercancel = function () { grabbed = null; };

      right = examplePage.panel(stage, 'var(--orange)', 'The table, seen from above', 'The light that came through the glass.');
      right.classList.add('glass-above');
      above = html(right, 'canvas', 'glass-light');
      above.setAttribute('role', 'img');
      above.setAttribute('aria-label', 'The light on the table');
      column = html(right, 'div', 'glass-column');
      one = html(column, 'div');
      number = html(one, 'b', 'glass-number');
      html(one, 'div', 'glass-unit', 'likeness');
      words = html(one, 'div', 'glass-words');
      html(column, 'p', 'glass-note', '1: just as wanted. 0: nothing in common.');
      one = html(column, 'div', 'glass-target');
      target = html(one, 'canvas', 'glass-light');
      html(one, 'span', '', 'wanted');

      story = html(stage, 'section', 'page-panel glass-story');
      story.style.setProperty('--own', '#ffd23e');
      title = html(story, 'h2');
      texts = html(story, 'div', 'glass-texts');
      controls = html(story, 'div', 'glass-controls');
      glassButtons = examplePage.buttons(html(controls, 'div', 'page-bar'), 'Glass', ['Rippled', 'Tiles shuffled', 'Flat', 'Yours'], function (n) {
        if (n === 1) shuffle();
        choose(['stage' + last, 'shuffled', 'flat', 'own'][n]);
      });
      glassButtons[3].hidden = true;
      one = addSlider(controls, 'Height', data.lowest * WIDTH_MM, data.highest * WIDTH_MM, 1, function (value) { setHeight(value / WIDTH_MM); });
      heightSlider = one.slider;
      heightText = one.text;
      one = addSlider(controls, 'Light', -STEEPEST, STEEPEST, 1, function (value) {
        lamp = value * Math.PI / 180;
        drawSoon();
      });
      lampSlider = one.slider;
      lampText = one.text;
      next = html(story, 'button', 'page-next page-next-fixed');
      next.onclick = function () { goTo(current + 1); };
      again = html(story, 'button', 'glass-again', '↺ Tell it again');
      again.onclick = function () { if (stop) endLesson('Stopped.'); goTo(0); };
    }

    function buildFilm(parent) {
      var box = examplePage.panel(parent, 'var(--green)', 'How the glass learned', 'The light under it, and its likeness, after so many rounds of practice. Choose one to hold it into the light above.'), strip;
      strip = html(box, 'div', 'glass-film');
      film = data.stages.map(function (stage, n) {
        var button = html(strip, 'button'), item = { button: button, canvas: html(button, 'canvas', 'glass-light') };
        html(button, 'span', '', stage.steps.toLocaleString('en'));
        item.likeness = html(button, 'b');
        button.onclick = function () { choose('stage' + n); };
        return item;
      });
    }
    // The small pictures come one by one, so that the page can move meanwhile.
    function fillFilm(n) {
      var best;
      if (n > last) return;
      best = glassOf('stage' + n).best;
      drawLight(film[n].canvas, best.light, pixels, 0, 0, pixels);
      setText(film[n].likeness, numberText(best.likeness));
      setTimeout(fillFilm, 30, n + 1);
    }

    function buildFacts(parent) {
      var box = examplePage.panel(parent, 'var(--line)', 'What is real here, and what is not', '');
      ['The glass is a neural network of ' + data.weights.toLocaleString('en') + ' weights: asked for a place, it answers how high the glass is there. In each round the program sent ' + data.rays.toLocaleString('en') + ' rays through the glass and worked out backwards, from where they landed, how to change every ripple.',
        'The light is computed in your browser. ' + data.testRays.toLocaleString('en') + ' rays bend at the top and at the underside of the glass, by Snell’s law, and each leaves its light where it lands. No picture is stored for the table; the small wanted picture is only for comparing.',
        'It is a simulation; no glass was made. The rays are parallel and of one colour, and the glass counts as ' + data.thick * WIDTH_MM + ' mm thick everywhere, although its ripples change that a little. It is ' + WIDTH_MM + ' mm wide and drawn with its true ripples, not larger ones. The window mirrored in it is decoration, but the ripples that bend its image are the real ones. They follow the shapes of the picture, so you may see a hint of it there.',
        'Likeness is the correlation of the light with the wanted picture. In the program’s own test, with ' + data.testRays.toLocaleString('en') + ' rays at other places than in the practice, it was ' + numberText(data.before, 3) + ' before the practice, ' + numberText(data.after, 3) + ' after it and ' + numberText(data.shuffled, 3) + ' with the tiles shuffled.'
      ].forEach(function (text) { html(box, 'p', 'glass-note', text); });
    }

    // ---- a picture of the visitor ----

    function buildOwn(parent) {
      var box = examplePage.panel(parent, 'var(--orange)', 'A glass for your own picture', 'Draw something simple and thick, or type a letter. A new network then learns the glass for it, here in your browser.'), tools, pair, one, pen = null;
      tools = html(box, 'div', 'page-bar');
      examplePage.buttons(tools, 'Picture', ['Heart', 'Star', 'Clear'], function (n) {
        own.text.value = '';
        setDrawn(n === 2 ? new Uint8Array(pixels * pixels) : pictureOf([isHeart, isStar][n], pixels));
      });
      one = html(tools, 'label', 'glass-letters');
      html(one, 'span', 'page-name', 'or letters');
      own.text = html(one, 'input');
      own.text.maxLength = 3;
      own.text.oninput = function () { if (own.text.value.trim()) setDrawn(pictureOfText(own.text.value.trim(), pixels)); };
      pair = html(box, 'div', 'glass-two');
      one = html(pair, 'div');
      own.pad = html(one, 'canvas', 'glass-light glass-pad');
      own.pad.setAttribute('role', 'img');
      own.pad.setAttribute('aria-label', 'Your picture. Draw here with the mouse or a finger, or use the buttons above.');
      html(one, 'span', 'glass-note', 'Your picture: draw here');
      one = html(pair, 'div');
      own.result = html(one, 'canvas', 'glass-light');
      own.result.width = own.result.height = pixels;
      own.result.setAttribute('role', 'img');
      own.result.setAttribute('aria-label', 'The light under your glass');
      own.likeness = html(one, 'span', 'glass-note', 'The light under your glass');
      own.button = html(box, 'button', 'page-play');
      own.button.onclick = function () { if (stop) endLesson('Stopped.'); else startLesson(); };
      own.note = html(box, 'p', 'glass-state');
      own.note.setAttribute('role', 'status');
      own.progress = html(box, 'progress');
      own.progress.hidden = true;
      own.progress.max = OWN.steps;
      own.progress.value = 0;
      own.progress.setAttribute('aria-label', 'Rounds of practice');
      html(box, 'p', 'glass-note', 'To be quick, this practice is smaller than the program’s: ' + (OWN.rays * OWN.rays).toLocaleString('en') + ' rays in a round instead of ' + data.rays.toLocaleString('en') + ', ' + OWN.steps + ' rounds, and a network of ' + OWN_WEIGHTS.toLocaleString('en') + ' weights instead of ' + data.weights.toLocaleString('en') + '. So the picture is often a little rougher. The likeness is measured with as many rays as above.');

      function paint(event) {
        var area = own.pad.getBoundingClientRect(), x = (event.clientX - area.left) / area.width * pixels, y = (event.clientY - area.top) / area.height * pixels, parts = Math.ceil(Math.hypot(x - pen.x, y - pen.y)) + 1, n, i, j, px, py;
        for (n = 1; n <= parts; n++) {
          px = pen.x + (x - pen.x) * n / parts;
          py = pen.y + (y - pen.y) * n / parts;
          for (j = Math.max(0, Math.ceil(py - 4)); j < Math.min(pixels, py + 3); j++) for (i = Math.max(0, Math.ceil(px - 4)); i < Math.min(pixels, px + 3); i++) {
            if (Math.hypot(i + 0.5 - px, j + 0.5 - py) < 3) drawn[j * pixels + i] = 1;
          }
        }
        pen = { x: x, y: y };
        setDrawn(drawn);
      }
      own.pad.onpointerdown = function (event) {
        var area = own.pad.getBoundingClientRect();
        if (stop) return;
        event.preventDefault();
        own.pad.setPointerCapture(event.pointerId);
        // The first line replaces a ready picture.
        if (own.isReady) drawn = new Uint8Array(pixels * pixels);
        own.text.value = '';
        own.isReady = false;
        pen = { x: (event.clientX - area.left) / area.width * pixels, y: (event.clientY - area.top) / area.height * pixels };
        paint(event);
      };
      own.pad.onpointermove = function (event) { if (pen) paint(event); };
      own.pad.onpointerup = own.pad.onpointercancel = function () { pen = null; };
      setDrawn(drawn);
    }
    function setDrawn(lit) {
      var count = lit.reduce(function (sum, value) { return sum + value; }, 0);
      if (stop) return;
      own.isReady = lit !== drawn || own.isReady === undefined;
      drawn = lit;
      drawLight(own.pad, wantedPicture(drawn, data.dim), pixels, 0, 0, pixels);
      own.button.disabled = count < 40 || count > 0.9 * pixels * pixels;
      setText(own.button, '▶ Make this glass');
      setText(own.note, count < 40 ? 'Draw something first.' : own.button.disabled ? 'Leave some of it dark.' : '');
    }
    function endLesson(text) {
      if (stop) stop();
      stop = null;
      own.pad.classList.remove('glass-busy');
      setText(own.button, '▶ Make this glass');
      setText(own.note, text);
    }
    function startLesson() {
      var wanted = wantedPicture(drawn, data.dim), start = performance.now(), heights = new Float32Array(36);
      function take(news) {
        var glass = makeGlass(findSlopes(news.heights, rays), wanted, relief(news.heights)), left = (performance.now() - start) / 1000 * (OWN.steps / news.done - 1);
        own.glass = glass;
        if (choice === 'own') wayKey = null;
        drawLight(own.result, glass.best.light, pixels, 0, 0, pixels);
        setText(own.likeness, 'The light under your glass: likeness ' + numberText(glass.best.likeness));
        own.progress.hidden = false;
        own.progress.value = news.done;
        setText(own.note, 'Round ' + news.done + ' of ' + OWN.steps + (news.done ? ', about ' + Math.ceil(left) + ' s to go' : ''));
        if (news.done === OWN.steps) endLesson(glass.best.likeness >= 0.75 ? 'Your glass is ready. It is in the light at the top of the page: lift and lower it there.' : 'Your glass is ready, but this picture was hard for it. Thick, simple shapes work best.');
        drawSoon();
      }
      stop = teachBeside(wanted, Object.assign({ pixels: pixels }, data, OWN), take);
      own.pad.classList.add('glass-busy');
      setText(own.button, '❚❚ Stop');
      glassButtons[3].hidden = false;
      take({ done: 0, heights: heights });
      toRightPlace();
      choose('own');
    }

    examplePage.heading(root, data.title, data.problem, 'Every ripple sends light somewhere else. Can a small neural network find the ripples that make a cat?');
    buildStory();
    wake = examplePage.frameLoop(function () { return motion !== null; }, move);
    buildStage();
    more = html(root, 'div', 'page-panels glass-more');
    buildFilm(html(more, 'div', 'glass-stack'));
    buildFacts(more.firstChild);
    buildOwn(more);
    examplePage.reference(root, ['Real glasses of this kind exist, made with another method: Schwartzburg, Testuz, Tagliasacchi and Pauly (2014), ', ['High-contrast Computational Caustic Design', 'https://doi.org/10.1145/2601097.2601200'], '.']);
    window.addEventListener('resize', drawSoon);
    goTo(0);
    setTimeout(fillFilm, 50, 0);
  }

  return { show: show };
}());
