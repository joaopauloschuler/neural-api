// The page of CopyingFromAMirror: animals that know only their own faces from a mirror see another one yawn. All networks run here.
var mirrorView = (function () {
  'use strict';
  var page = examplePage, html = page.html, svg = page.svg, setText = page.setText;
  var SIGHT = 32, FINE = 2, N = SIGHT * FINE, MOUSE = 5, HIPPO = 0, YAWN = 1, TONGUE = 2, WINK = 3, CHANGE_GAIN = 2.2, FACE_SECONDS = 2.4, RISE_SECONDS = 0.45;
  var JAW = 0, TONGUE_OUT = 1, LID_LEFT = 2, LID_RIGHT = 3, SMILE = 4, BROW = 5, CHEEK = 6;
  // How the page speaks of the moves, in the order of the program.
  var DOES = ['does nothing', 'yawns', 'sticks out the tongue', 'winks', 'smiles', 'raises the brows', 'puffs out the cheeks'];
  var SEES = ['a face at rest', 'a yawn', 'a tongue', 'a wink', 'a smile', 'raised brows', 'puffed cheeks'];
  var SHORT = ['nothing', 'yawn', 'tongue', 'wink', 'smile', 'brows', 'cheeks'];
  // Only for the big coloured drawings; the measures of the faces come from the program.
  var COLOURS = [
    { skin: '#a392b8', dark: '#6d5c84', chin: '#c6b7d4', coat: '#3f7fc4', nose: '#5b4a70' }, { skin: '#6fbf52', dark: '#3f8a35', chin: '#c5e59a', coat: '#e0596b', nose: '#3f8a35' },
    { skin: '#a5744a', dark: '#6d4727', chin: '#e2c39a', coat: '#3d9a86', nose: '#f2a33a' }, { skin: '#f0a14e', dark: '#b86a22', chin: '#ffe9cf', coat: '#7a68c9', nose: '#e8788a' },
    { skin: '#f3ece4', dark: '#b9a79b', chin: '#ffffff', coat: '#e6863c', nose: '#ef8fa3' }, { skin: '#b4b9c2', dark: '#7b818d', chin: '#e6e8ec', coat: '#d9558d', nose: '#ef7f97' }];

  function limited(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function smooth(part) { part = limited(part, 0, 1); return part * part * (3 - 2 * part); }

  // The puppet and the networks: the same steps as Pull, Look and Answer of the program, for a flat mirror.
  function animals(data, random) {
    var good = data.good.map(exampleNet.load), slow = data.slow.map(exampleNet.load);
    random = random || Math.random;
    function within(a, b) { return a + (b - a) * random(); }
    function bell() { var far = Math.sqrt(-2 * Math.log(1 - random())); return far * Math.cos(2 * Math.PI * random()); }

    function pull(move) {
      var strength = within(0.7, 1), muscles = data.recipes[move].map(function (full) { var own = full * strength * within(0.75, 1); return limited(own + within(-0.04, 0.04), 0, 1); }), lid;
      if (move === WINK && random() < 0.5) { lid = muscles[LID_LEFT]; muscles[LID_LEFT] = muscles[LID_RIGHT]; muscles[LID_RIGHT] = lid; }
      return muscles;
    }

    // Gray pictures of 32 x 32 points: the face at rest, the face now, and how much each point differs.
    function look(who, muscles, much) {
      var measures = data.animals[who].measures, ears = data.animals[who].ears, tone = new Float32Array(N * N);
      var headH = measures[0], headTone = measures[1], chinTone = measures[2], eyeX = measures[3], eyeY = measures[4], eyeR = measures[5], iris = measures[6], mouthW = measures[7], gape = measures[8], tongueW = measures[9];
      var px = within(-0.2, 0.2) * much, py = within(-0.2, 0.2) * much, size = 0.62 * Math.exp(within(-0.25, 0.25) * much), roll = within(-0.16, 0.16) * much;
      var wide = 1 - within(0, 0.3) * much, tall = 1 - within(0, 0.3) * much, lx = within(-0.8, 0.8), ly = within(0, 1), shine = 1 / Math.sqrt(1 + lx * lx + ly * ly), bright = within(0.8, 1.15);
      var still = muscles.map(function () { return within(0, 0.04); }), before, now;

      function blob(cx, cy, rx, ry, paint, round, isSquare) {
        var C = Math.cos(roll) * size, S = Math.sin(roll) * size, area = size * size, mx = px + cx * wide * C - cy * tall * S, my = py + cx * wide * S + cy * tall * C, r = 1.2 * Math.max(rx, ry) * size, i, j, x, y, a, b, d;
        if (rx < 0.004 || ry < 0.004) return;
        for (j = Math.max(0, Math.trunc((1 - my - r) * N / 2)); j <= Math.min(N - 1, Math.trunc((1 - my + r) * N / 2)); j++) {
          y = 1 - (j + 0.5) * 2 / N - my;
          for (i = Math.max(0, Math.trunc((mx - r + 1) * N / 2)); i <= Math.min(N - 1, Math.trunc((mx + r + 1) * N / 2)); i++) {
            x = (i + 0.5) * 2 / N - 1 - mx;
            a = (x * C + y * S) / area / wide / rx;
            b = (y * C - x * S) / area / tall / ry;
            d = isSquare ? Math.sqrt(a * a * a * a + b * b * b * b) : a * a + b * b;
            if (d < 1) tone[j * N + i] = paint * (0.42 + 0.72 * Math.max(0, (a * round * lx + b * round * ly + Math.sqrt(Math.max(0.05, 1 - d * round * round))) * shine));
          }
        }
      }
      function drawFace(m) {
        var open = gape * m[JAW], back = 0.08 * m[JAW], my = -eyeY, out = Math.min(1, 4 * m[TONGUE_OUT]), tongue = 0.55 * m[TONGUE_OUT], mw, k, picture = new Float32Array(SIGHT * SIGHT);
        tone.fill(0.22);
        [-1, 1].forEach(function (s) {
          var r = 0.42 * Math.sqrt(m[CHEEK] * Math.min(1, 4 * m[CHEEK]));
          if (ears === 1) blob(s * 0.75, 0.85, 0.36, 0.36, headTone * 0.9, 0.6); else if (ears === 2) blob(s * 0.4, 1.3, 0.20, 0.7, headTone * 0.9, 0.6);
          blob(s * 0.85, my, r, r, headTone * 1.12, 0.95);
        });
        blob(0, -0.25 * open, 1, headH + 0.2 * open, headTone, 0.75);
        blob(0, my - 0.4 * open, 0.6, 0.35 + 0.4 * open, chinTone, 0.7);
        [-1, 1].forEach(function (s) {
          var r = eyeR * (1 + 0.22 * m[BROW]), lid = m[s < 0 ? LID_LEFT : LID_RIGHT], ey = eyeY + back;
          blob(s * eyeX, ey, r, r, iris, 0.35);
          blob(s * eyeX, ey, 0.58 * r, 0.62 * r, 0.05, 0);
          blob(s * eyeX, ey + 1.05 * r * (1 - lid), 1.06 * r, 1.05 * r * lid, headTone * 1.08, 0.5, true);
          blob(s * eyeX, ey + 1.05 * r - 2.1 * r * lid, 0.95 * r, 0.03 * Math.min(1, 4 * lid), 0.1, 0);
          blob(s * eyeX, ey + 1.7 * eyeR + 0.24 * m[BROW], 1.1 * eyeR, 0.045, headTone * 0.45, 0);
        });
        mw = mouthW * (1 + 0.28 * m[SMILE] - 0.25 * m[CHEEK] - 0.12 * m[JAW]);
        if (open > 0.04) {
          blob(0, my - open / 2, mw, open / 2, 0.09, 0, true);
          blob(0, my - 0.8 * open, 0.6 * mw, 0.2 * open, 0.42, 0.6);
        } else for (k = -4; k <= 4; k++) blob(mw * k / 4, my + 0.30 * m[SMILE] * k * k / 16, mw / 6 + 0.02, 0.035, 0.12, 0);
        blob(0, my - 0.75 * open - tongue / 2, (tongueW + 0.04) * out, tongue / 2 + 0.1 * out, 0.12, 0, true);
        blob(0, my - 0.75 * open - tongue / 2, tongueW * out, tongue / 2 + 0.06 * out, 0.66, 0.7, true);
        blob(0, 0.05 + 0.5 * back, 0.11, 0.08, 0.2, 0.5);
        return picture.map(function (nothing, p) {
          var at = Math.floor(p / SIGHT) * FINE * N + p % SIGHT * FINE;
          return (tone[at] + tone[at + 1] + tone[at + N] + tone[at + N + 1]) / 4 * bright + 0.015 * bell();
        });
      }
      before = drawFace(still);
      px += within(-0.008, 0.008); py += within(-0.008, 0.008); roll += within(-0.008, 0.008); bright *= within(0.96, 1.04);
      now = drawFace(muscles);
      return { before: before, now: now, change: now.map(function (v, p) { return Math.abs(v - before[p]); }) };
    }

    // The move that the network of an animal is surer of than of all others together, after a few looks; else nothing.
    function answer(observer, isSlow, whom, muscles) {
      var network = (isSlow ? slow : good)[observer], sum = data.moves.map(function () { return 0; }), n;
      function add(value, move) { sum[move] += value / data.looks; }
      for (n = 0; n < data.looks; n++) network(look(whom, muscles, 0.3).change.map(function (v) { return 5 * v; })).forEach(add);
      return Math.max(0, sum.findIndex(function (value) { return value > 0.5; }));
    }
    return { pull: pull, look: look, answer: answer };
  }

  // ---- the big drawings ----

  var clips = 0;
  function clip(parent, name, attributes) {
    var id = 'mirror-clip-' + (++clips);
    svg(svg(parent, 'clipPath', { id: id }), name, attributes);
    return 'url(#' + id + ')';
  }

  // A coloured animal in pyjamas; one unit is half the width of its head. Returns set(muscles).
  function drawAnimal(parent, data, who, x, y, scale, isMirrored) {
    var own = COLOURS[who], measures = data.animals[who].measures, headH = measures[0], eyeX = measures[3], eyeY = -measures[4], eyeR = measures[5] * (who === HIPPO ? 1.25 : 1), mouthW = measures[7], gape = measures[8], tongueW = measures[9], my = measures[4];
    var g = svg(parent, 'g', { transform: 'translate(' + x + ' ' + y + ') scale(' + (isMirrored ? -scale : scale) + ' ' + scale + ')' }), isDarkEyed = who > 3, eyes, cheeks, head, chin, mouth, inner, teeth, tongue, tongueLine, nose;
    function draw(name, attributes, into) { return svg(into || g, name, attributes); }
    function both(make) { return [-1, 1].map(make); }

    draw('path', { d: 'M-1.05 2.7V' + (headH + 0.75) + 'Q-1 ' + (headH + 0.15) + ' 0 ' + (headH + 0.1) + 'Q1 ' + (headH + 0.15) + ' 1.05 ' + (headH + 0.75) + 'V2.7Z', fill: own.coat });
    both(function (s) { draw('path', { d: 'M' + s * 0.62 + ' ' + (headH + 0.2) + 'V2.7', stroke: '#fff', 'stroke-width': 0.09, opacity: 0.55 }); });
    both(function (s) {                                                                       // the ears
      if (who === HIPPO) { draw('circle', { cx: s * 0.72, cy: -0.82, r: 0.25, fill: own.skin }); draw('circle', { cx: s * 0.72, cy: -0.8, r: 0.13, fill: '#d99bb0' }); }
      if (who === 2) draw('path', { d: 'M' + s * 0.35 + ' -0.8L' + s * 0.98 + ' -1.28L' + s * 0.94 + ' -0.3Z', fill: own.dark });
      if (who === 3) { draw('path', { d: 'M' + s * 0.2 + ' -0.75L' + s * 0.88 + ' -1.3L' + s * 0.98 + ' -0.2Z', fill: own.skin }); draw('path', { d: 'M' + s * 0.45 + ' -0.78L' + s * 0.8 + ' -1.08L' + s * 0.86 + ' -0.45Z', fill: '#f6b6b6' }); }
      if (who === 4) { draw('ellipse', { cx: s * 0.42, cy: -1.3, rx: 0.22, ry: 0.68, fill: own.skin }); draw('ellipse', { cx: s * 0.42, cy: -1.27, rx: 0.11, ry: 0.5, fill: '#f6b9c6' }); }
      if (who === MOUSE) { draw('circle', { cx: s * 0.84, cy: -0.84, r: 0.5, fill: own.skin }); draw('circle', { cx: s * 0.84, cy: -0.82, r: 0.34, fill: '#f3b3c3' }); }
      if (who === 1) draw('circle', { cx: s * eyeX, cy: eyeY, r: 1.42 * eyeR, fill: own.skin });
    });
    head = draw('ellipse', { rx: 1, fill: own.skin });
    if (who === 3) draw('path', { d: 'M0-.82V-.5M-.2-.8L-.14-.55M.2-.8L.14-.55', stroke: own.dark, 'stroke-width': 0.07, 'stroke-linecap': 'round' });
    cheeks = both(function (s) { return draw('circle', { cx: s * 0.76, fill: own.skin, stroke: own.dark, 'stroke-width': 0.025 }); });
    chin = draw('ellipse', { rx: who === HIPPO ? 0.9 : 0.6, fill: own.chin });
    eyes = both(function (s) {
      var all = draw('g', {}), clipPath = clip(all, 'circle', { r: eyeR }), eye;
      if (who === 2) draw('circle', { r: 1.5 * eyeR, fill: own.chin }, all);
      eye = draw('g', { 'clip-path': clipPath }, all);
      draw('circle', { r: 0.95 * eyeR, fill: isDarkEyed ? '#2a2228' : '#fff' }, eye);
      if (!isDarkEyed) draw('circle', { r: 0.62 * eyeR, cy: 0.05 * eyeR, fill: '#1c1a20' }, eye);
      draw('circle', { r: 0.2 * eyeR, cx: -0.25 * eyeR, cy: -0.28 * eyeR, fill: '#fff' }, eye);
      return { all: all, x: s * eyeX, lid: draw('rect', { x: -eyeR, y: -eyeR, width: 2 * eyeR, fill: own.skin }, eye), lash: draw('path', { fill: 'none', stroke: '#2a2228', 'stroke-width': 0.045, 'stroke-linecap': 'round' }, all),
        brow: draw('path', { d: 'M' + (s * eyeX - 1.05 * eyeR) + ' .05Q' + s * eyeX + ' -.1 ' + (s * eyeX + 1.05 * eyeR) + ' .05', fill: 'none', stroke: own.dark, 'stroke-width': 0.085, 'stroke-linecap': 'round' }) };
    });
    mouth = draw('path', { fill: '#4a1526', stroke: '#33151d', 'stroke-width': 0.045, 'stroke-linejoin': 'round' });
    inner = draw('ellipse', { fill: '#e8697f' });
    teeth = who === HIPPO || who === 4 ? both(function (s) { return draw('rect', { x: who === HIPPO ? s * 0.36 - 0.07 : s * 0.075 - 0.07, width: 0.14, rx: 0.03, fill: '#fffbe8', stroke: '#cfc4a4', 'stroke-width': 0.012 }); }) : [];
    tongue = draw('rect', { fill: '#f0788e', stroke: '#a83a52', 'stroke-width': 0.03 });
    tongueLine = draw('path', { stroke: '#c9536a', 'stroke-width': 0.03, 'stroke-linecap': 'round' });
    nose = draw('g', {});
    if (who === HIPPO) both(function (s) { draw('ellipse', { cx: s * 0.3, cy: 0.18, rx: 0.1, ry: 0.07, fill: own.nose }, nose); });
    else if (who === 1) both(function (s) { draw('circle', { cx: s * 0.09, cy: 0.02, r: 0.028, fill: own.nose }, nose); });
    else if (who === 2) draw('path', { d: 'M-.15-.16Q0-.26 .15-.16L0 .15Z', fill: own.nose }, nose);
    else draw('path', { d: 'M-.12-.1Q0-.17 .12-.1Q.1 .04 0 .06Q-.1 .04-.12-.1Z', fill: own.nose }, nose);
    if (who === 3 || who === MOUSE) both(function (s) { draw('path', { d: 'M' + s * 0.55 + ' .12L' + s * 1.25 + ' .02M' + s * 0.55 + ' .2L' + s * 1.25 + ' .24', stroke: '#fff', 'stroke-width': 0.025, opacity: 0.85 }, nose); });
    if (who === HIPPO) {                                                                        // his nightcap
      draw('path', { d: 'M-.56-.84Q-.3-1.5 .3-1.42Q1-1.3 1.12-.72Q.8-1.02 .52-.84Z', fill: '#3f7fc4' });
      draw('path', { d: 'M-.6-.84Q0-1.02 .56-.84', fill: 'none', stroke: '#fff', 'stroke-width': 0.14, 'stroke-linecap': 'round' });
      draw('circle', { cx: 1.12, cy: -0.66, r: 0.12, fill: '#fff' });
    }

    return function (m) {
      var open = gape * m[JAW], mw = mouthW * (1 + 0.28 * m[SMILE] - 0.25 * m[CHEEK] - 0.12 * m[JAW]), lift = 0.04 + 0.26 * m[SMILE], out = Math.min(1, 4 * m[TONGUE_OUT]), corner = my - lift / 2, top = my + 0.72 * open - 0.05, length = (0.12 + 0.55 * m[TONGUE_OUT]) * out;
      function put(element, attributes) { Object.keys(attributes).forEach(function (key) { element.setAttribute(key, attributes[key]); }); }
      put(head, { cy: 0.25 * open, ry: headH + 0.2 * open });
      put(chin, { cy: my + 0.4 * open - (who === HIPPO ? 0.08 : 0), ry: 0.35 + 0.4 * open });
      cheeks.forEach(function (cheek) { put(cheek, { cy: my - 0.05, r: 0.44 * m[CHEEK], opacity: m[CHEEK] > 0.3 ? 1 : 0 }); });
      eyes.forEach(function (eye, n) {
        var lid = m[n ? LID_RIGHT : LID_LEFT], edge = eyeR * (2 * lid - 1), half = Math.sqrt(Math.max(0, eyeR * eyeR - edge * edge * 0.8));
        put(eye.all, { transform: 'translate(' + eye.x + ' ' + (eyeY - 0.08 * m[JAW]) + ') scale(' + (1 + 0.22 * m[BROW]) + ')' });
        put(eye.lid, { height: 2 * eyeR * Math.min(1, 1.06 * lid) });
        put(eye.lash, { d: 'M' + -half + ' ' + (edge - 0.2 * eyeR) + 'Q0 ' + (edge + 0.2 * eyeR) + ' ' + half + ' ' + (edge - 0.2 * eyeR), opacity: lid > 0.3 ? 1 : 0 });
        put(eye.brow, { transform: 'translate(0 ' + (eyeY - 1.6 * eyeR - 0.3 * m[BROW]) + ')' });
      });
      put(mouth, { d: open > 0.03 ? 'M' + -mw + ' ' + corner + 'Q0 ' + (my - 0.06) + ' ' + mw + ' ' + corner + 'C' + 1.05 * mw + ' ' + (my + 1.28 * open) + ' ' + -1.05 * mw + ' ' + (my + 1.28 * open) + ' ' + -mw + ' ' + corner + 'Z'
        : 'M' + -mw + ' ' + (my - lift) + 'Q0 ' + (my + lift) + ' ' + mw + ' ' + (my - lift), 'fill-opacity': open > 0.03 ? 1 : 0 });
      put(inner, { cy: my + 0.72 * open, rx: 0.5 * mw, ry: 0.18 * open });
      teeth.forEach(function (tooth) { put(tooth, who === HIPPO ? { y: my + 0.55 * open, height: 0.3 * open } : { y: my - 0.05, height: 0.12 + 0.14 * open }); });
      put(tongue, { x: -tongueW * out, y: top, width: 2 * tongueW * out, height: length, rx: 0.9 * tongueW * out });
      put(tongueLine, { d: 'M0 ' + (top + 0.08) + 'V' + (top + Math.max(0.08, length - 0.2)), opacity: out });
      put(nose, { transform: 'translate(0 ' + -0.04 * m[JAW] + ')' });
    };
  }

  // The mouse in her room, and her face in the mirror. A snail sits on the slow mirror.
  function drawMirror(top, data, isSlow) {
    var set = [], frame, inside, g;
    svg(top, 'rect', { width: 656, height: 430, rx: 8, fill: '#5d4a72' });
    for (var n = 0; n < 9; n++) svg(top, 'rect', { x: 20 + n * 73, y: 0, width: 28, height: 430, fill: '#66527c' });
    svg(top, 'rect', { y: 384, width: 656, height: 46, fill: '#8a5a3c' });
    svg(top, 'path', { d: 'M440 384l-22 46h124l-22-46Z', fill: '#a87830' });
    svg(top, 'ellipse', { cx: 480, cy: 208, rx: 158, ry: 188, fill: '#d9a441' });
    svg(top, 'ellipse', { cx: 480, cy: 208, rx: 146, ry: 176, fill: '#f3cf7a' });
    frame = clip(top, 'ellipse', { cx: 480, cy: 208, rx: 138, ry: 168 });
    inside = svg(top, 'g', { 'clip-path': frame });
    svg(inside, 'rect', { x: 330, y: 30, width: 300, height: 360, fill: '#a9cfdf' });
    set.push(drawAnimal(top, data, MOUSE, 160, 205, 100, false));
    set.push(drawAnimal(inside, data, MOUSE, 480, 205, 92, true));
    svg(inside, 'path', { d: 'M372 100L436 50M366 134L470 50', stroke: '#fff', 'stroke-width': 9, opacity: 0.35, 'stroke-linecap': 'round' });
    if (isSlow) {
      g = svg(top, 'g', { transform: 'translate(560 52) rotate(24)' });
      svg(g, 'path', { d: 'M-34 12Q-20 4 0 6H28Q38 4 40-12Q42-22 50-18Q56-8 48 6Q42 16 28 16H-30Z', fill: '#e8d08a' });
      svg(g, 'path', { d: 'M46-16L42-32M52-15L56-30', stroke: '#e8d08a', 'stroke-width': 3, 'stroke-linecap': 'round' });
      [[42, -33], [56, -31]].forEach(function (at) { svg(g, 'circle', { cx: at[0], cy: at[1], r: 3, fill: '#23282d' }); });
      svg(g, 'circle', { cx: 2, cy: -8, r: 22, fill: '#c2603c' });
      svg(g, 'path', { d: 'M2-8q6-4 7 3q-2 9-11 6q-10-6-5-16q9-12 21-3q9 12 0 23', fill: 'none', stroke: '#7d3420', 'stroke-width': 3.5, 'stroke-linecap': 'round' });
    }
    return set;
  }

  // Night in the street: one animal in front, and others who look out of their lit windows. One other gets a big window.
  function drawStreet(top, data, actor, others) {
    var set = [], isAlone = others.length === 1, labels = [];
    svg(top, 'rect', { width: 656, height: 430, rx: 8, fill: '#1d2a4d' });
    [[30, 40], [120, 26], [212, 60], [262, 24], [18, 130], [270, 120]].forEach(function (at) { svg(top, 'circle', { cx: at[0], cy: at[1], r: 2, fill: '#fff' }); });
    svg(top, 'path', { d: 'M78 22a26 26 0 1 0 22 40a22 22 0 0 1-22-40Z', fill: '#ffe08a' });
    svg(top, 'rect', { x: 298, width: 358, height: 430, fill: '#9c4f3d' });
    for (var n = 0; n < 14; n++) svg(top, 'path', { d: 'M298 ' + (n * 32 + 8) + 'H656', stroke: '#8a4333', 'stroke-width': 3 });
    svg(top, 'rect', { y: 398, width: 656, height: 32, fill: '#4b5563' });
    set.push(drawAnimal(top, data, actor.who, 146, 212, actor.who === 1 ? 104 : 96, false));
    others.forEach(function (other, n) {
      var w = isAlone ? 270 : 100, h = isAlone ? 330 : 164, x = isAlone ? 477 : n < 3 ? 359 + 118 * n : 418 + 118 * (n - 3), y = isAlone ? 192 : n < 3 ? 94 : 302, scale = isAlone ? 88 : 37, inside;
      svg(top, 'rect', { x: x - w / 2 - 5, y: y - h / 2 - 5, width: w + 10, height: h + 10, rx: 5, fill: '#f8f1e4' });
      inside = svg(top, 'g', { 'clip-path': clip(top, 'rect', { x: x - w / 2, y: y - h / 2, width: w, height: h }) });
      svg(inside, 'rect', { x: x - w / 2, y: y - h / 2, width: w, height: h, fill: '#ffd98a' });
      set.push(drawAnimal(inside, data, other.who, x, y + (isAlone ? 10 : 6), scale, false));
      svg(top, 'rect', { x: x - w / 2 - 7, y: y + h / 2 - 22, width: w + 14, height: 26, rx: 4, fill: '#f8f1e4' });
      labels.push(svg(top, 'text', { x: x, y: y + h / 2 - 3, 'text-anchor': 'middle', 'font-size': isAlone ? 19 : 14, 'font-weight': 700, fill: '#23282d' }));
    });
    return { set: set, labels: labels };
  }

  function show(root, data) {
    var zoo = animals(data), names = data.animals.map(function (animal) { return animal.name; }), REST = data.recipes[0], everybody = names.map(function (name, who) { return who; });
    var isLearned = data.others[YAWN] >= data.learned, isSlowLearned = data.slowYawn[TONGUE] >= data.learned, isStill = page.prefersStillness();
    var scene = 0, scenes, now, seconds = 0, guess = null, turn = 0, own = { who: 3, move: 3, isSlow: false }, turnMade = -1, said;
    var stage, box, scenery, why, state, story, title, guesses, ownBox, ownGroups, picture, pictureName, test, texts, next, wake;

    function isLooping() { return now.kind === 'mirror'; }
    function isOver() { return !isLooping() && seconds >= now.end; }
    function count(move) { return now.others.filter(function (other) { return other.said === move; }).length; }
    function the(who) { return 'the ' + names[who]; }
    function capital(text) { return text.charAt(0).toUpperCase() + text.slice(1); }

    // Somebody makes a face, and the others answer with the move that their networks name, one after the other.
    function meet(who, move, observers, isSlow, isAsking) {
      var muscles = zoo.pull(move), full = data.recipes[move].slice(), swap;
      if (muscles[LID_LEFT] < muscles[LID_RIGHT]) { swap = full[LID_LEFT]; full[LID_LEFT] = full[LID_RIGHT]; full[LID_RIGHT] = swap; }
      return { kind: 'street', actor: { who: who, move: move, muscles: full, start: 0.3 }, isAsking: isAsking, end: isAsking ? 1 : 1.6 + 0.45 * observers.length,
        change: zoo.look(who, muscles, 0).change, others: observers.map(function (observer, n) {
          var named = isAsking ? 0 : zoo.answer(observer, isSlow, who, muscles);
          return { who: observer, said: named, muscles: data.recipes[named], start: 1.3 + 0.45 * n };
        }) };
    }
    function othersThan(who) { return everybody.filter(function (other) { return other !== who; }).reverse(); }

    function fillPicture(canvas, values, gain) {
      var image = new ImageData(SIGHT, SIGHT);
      values.forEach(function (v, p) { var gray = limited(Math.round(255 * gain * v), 0, 255); image.data.set([gray, gray, gray, 255], 4 * p); });
      canvas.getContext('2d').putImageData(image, 0, 0);
    }
    function addPicture(parent, name) {
      var figure = html(parent, 'figure'), canvas = html(figure, 'canvas');
      canvas.width = canvas.height = SIGHT;
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', name);
      return { canvas: canvas, name: html(figure, 'figcaption', '', name) };
    }

    // The mirror: a new face every few seconds. The slow one shows the face before.
    function drawFaces() {
      var step, part, move;
      if (isLooping()) {
        step = isStill ? 0 : Math.floor(seconds / FACE_SECONDS);
        move = 1 + (turn + step) % 6;
        if (step !== turnMade) { turnMade = step; said = now.isSlow ? 0 : zoo.answer(MOUSE, false, MOUSE, zoo.pull(move)); }
        part = isStill ? 1 : smooth((seconds - step * FACE_SECONDS) / RISE_SECONDS) * smooth(((step + 1) * FACE_SECONDS - seconds) / RISE_SECONDS);
        [move, now.isSlow ? (move + 4) % 6 + 1 : move].forEach(function (shown, n) { now.set[n](data.recipes[shown].map(function (full) { return full * part; })); });
        page.press(ownGroups.practice, move - 1);
        setText(state, now.isSlow ? 'The mouse ' + DOES[move] + ' and sees ' + SEES[(move + 4) % 6 + 1] + '.' : 'She ' + DOES[move] + '. Her network says: “' + SHORT[said] + '” ' + (said === move ? '✓' : '✗'));
      } else if (now.kind === 'street') {
        [now.actor].concat(now.others).forEach(function (one, n) {
          var part = smooth((seconds - one.start) / RISE_SECONDS);
          now.set[n](one.muscles.map(function (full, m) { return REST[m] + full * part; }));
          if (n) setText(now.labels[n - 1], names[one.who] + (now.isAsking ? ': ?' : seconds > one.start ? ': ' + SHORT[one.said] : ''));
        });
      }
    }

    function draw() {
      var current = scenes[scene], lines = current.text(isOver());
      drawFaces();
      setText(title, typeof current.title === 'function' ? current.title(isOver()) : current.title);
      texts.forEach(function (e, n) { setText(e, lines[n] || ''); });
      setText(next, typeof current.next === 'function' ? current.next() : current.next);
      if (!isLooping()) setText(state, current.state(isOver()));
    }

    function make() {
      var made;
      now = scenes[scene].make();
      seconds = 0; turnMade = -1;
      scenery.textContent = '';
      scenery.style.display = now.kind === 'why' ? 'none' : '';
      why.hidden = now.kind !== 'why';
      if (now.kind === 'mirror') now.set = drawMirror(scenery, data, now.isSlow);
      if (now.kind === 'street') {
        made = drawStreet(scenery, data, now.actor, now.others);
        now.set = made.set; now.labels = made.labels;
        fillPicture(picture.canvas, now.change, CHANGE_GAIN);
      }
      if (isStill && !isLooping()) seconds = now.end;
      scenery.setAttribute('aria-label', scenes[scene].seen());
      draw();
      wake();
    }

    function goTo(number) {
      var current;
      scene = number;
      current = scenes[scene];
      if (scene === 0) guess = null;
      turn = current.firstMove || 0;
      guesses.hidden = !current.isGuess;
      ownGroups.practice[0].parentNode.parentNode.hidden = !current.isPractice;
      ownBox.hidden = !current.isOwn;
      test.hidden = !current.isTest;
      make();
    }

    function chooseOwn(key, value) {
      own[key] = value;
      page.press(ownGroups.who, own.who); page.press(ownGroups.move, own.move - 1); page.press(ownGroups.mirror, own.isSlow ? 1 : 0);
      if (scenes[scene].isOwn) make();
    }

    page.heading(root, data.title, data.problem);
    stage = html(root, 'div', 'mirror-stage');
    box = html(stage, 'section', 'page-panel');
    box.style.setProperty('--own', 'var(--orange)');
    scenery = svg(box, 'svg', { viewBox: '0 0 656 430', role: 'img' });
    why = html(box, 'div', 'mirror-why');
    [HIPPO, MOUSE].forEach(function (who) {
      var seen = zoo.look(who, data.recipes[YAWN], 0);
      [['before', 'The ' + names[who] + ' at rest', 1.25], ['now', 'The ' + names[who] + ' yawns', 1.25], ['change', 'Where the face changes', CHANGE_GAIN]].forEach(function (one) { fillPicture(addPicture(why, one[1]).canvas, seen[one[0]], one[2]); });
    });
    state = html(box, 'p', 'mirror-state');

    story = html(stage, 'section', 'page-panel mirror-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    ownGroups = {};
    ownGroups.practice = page.buttons(html(story, 'div', 'mirror-choices'), 'Her next face', SHORT.slice(1), function (n) { turn = n; seconds = 0; turnMade = -1; draw(); });
    guesses = html(story, 'div', 'mirror-choices');
    page.buttons(guesses, 'Your guess: she will', ['yawn', 'stick out her tongue', 'do nothing'], function (n) { guess = [YAWN, TONGUE, 0][n]; goTo(scene + 1); });
    ownBox = html(story, 'div', 'mirror-choices');
    ownGroups.who = page.buttons(ownBox, 'Who', names, function (n) { chooseOwn('who', n); });
    ownGroups.move = page.buttons(ownBox, 'Face', SHORT.slice(1), function (n) { chooseOwn('move', n + 1); });
    ownGroups.mirror = page.buttons(ownBox, 'The others practised with', ['good mirrors', 'slow mirrors'], function (n) { chooseOwn('isSlow', n === 1); });
    picture = addPicture(html(ownBox, 'div', 'mirror-picture'), 'What the networks of the others get: where the face changes');
    test = html(story, 'table', 'mirror-test');
    [['Moves named right, in %', 'own face', 'other faces']].concat(SHORT.map(function (name, move) { return [name, Math.round(data.own[move]), Math.round(data.others[move])]; })).forEach(function (line, n) {
      var row = html(test, 'tr');
      line.forEach(function (value, column) { html(row, n && column ? 'td' : 'th', '', String(value)); });
    });
    texts = html(story, 'div', 'mirror-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2].map(function (n) { return html(texts, 'p', n === 2 ? 'mirror-small' : ''); });
    next = html(story, 'button', 'page-next');

    function weakMoves() {
      var weak = SHORT.map(function (name, move) { return { name: name, share: Math.round(data.others[move]) }; }).slice(1).filter(function (one) { return one.share < 90; }).sort(function (a, b) { return a.share - b.share; });
      return weak.length ? 'What they get wrong most often on other faces: ' + weak.map(function (one) { return one.name + ' (' + one.share + ' % right)'; }).join(', ') + '.' : '';
    }
    function streetSeen() { return capital(the(now.actor.who)) + ' ' + DOES[now.actor.move] + ' in the street at night. Other animals look out of their windows: ' + now.others.map(function (other) { return the(other.who); }).join(', ') + '.'; }

    scenes = [
      { title: 'A mouse alone with her mirror', next: 'Now a hippo comes by', isPractice: true, make: function () { return { kind: 'mirror' }; }, seen: function () { return 'A mouse in pyjamas makes faces in front of a mirror.'; }, text: function () {
        return ['This mouse has never seen another animal. She made ' + data.faces.toLocaleString('en-US') + ' faces, and her small neural network ' + (isLearned ? 'learned' : 'tried to learn') + ' which move makes which picture in the mirror.', 'Try it: choose her next face, and see whether her network knows it.'];
      } },
      { title: 'The first other animal of her life', next: 'See what she does', isGuess: true, make: function () { return meet(HIPPO, YAWN, [MOUSE], false, true); }, seen: streetSeen, state: function () { return 'The hippo yawns, and the mouse looks at him.'; }, text: function () {
        return ['The hippo has tiny eyes and a giant mouth. He does not look like anything that the mouse has seen in her mirror.', 'What will she do?'];
      } },
      { title: function (isDone) { return !isDone ? 'What do they do?' : now.others[0].said === YAWN ? 'She yawns, too!' : 'She does not yawn'; }, next: function () { return now.others[0].said === YAWN ? 'How can she know that?' : 'What does her network get?'; }, make: function () { return meet(HIPPO, YAWN, othersThan(HIPPO), false); }, seen: streetSeen,
        state: function (isDone) { return isDone ? count(YAWN) + ' of 5 answer the yawn with a yawn.' : 'The hippo yawns …'; }, text: function (isDone) {
          var mouse = now.others[0].said;
          if (!isDone) return ['Four neighbours look, too. Each of them has practised alone with a mirror, like the mouse.'];
          return [(guess === null ? '' : guess === mouse ? 'You guessed it! ' : 'You guessed something else. ') + (mouse === YAWN ? 'Her network takes the yawn of the hippo for her own yawn.' : 'Her network does not recognise the yawn.'),
            'Four neighbours look, too. Each of them has practised alone with a mirror, like the mouse, and knew only its own face.', 'A network only names the move. That its animal then also makes it is a rule that we added.'];
        } },
      { title: 'What a network really gets', next: 'And with a bad mirror?', make: function () { return { kind: 'why', end: 0 }; }, seen: function () { return ''; }, state: function () { return 'Right: two eyes and a mouth, on both faces.'; }, text: function () {
        return ['For the networks, the program draws the same faces small and gray. But a network does not even get these. It gets only the picture on the right: where the face changes.', 'What stands still disappears there. Both yawns show two eyes and a mouth, and the mouse knows such a picture from her mirror.'];
      } },
      { title: 'The slow mirror', next: 'The hippo yawns again', firstMove: 1, make: function () { return { kind: 'mirror', isSlow: true }; }, seen: function () { return 'A mouse makes faces in front of a slow mirror with a snail on it. The mirror shows the face before.'; }, text: function () {
        return ['All six start again from nothing, now with a slow mirror. It always shows the face before.', 'The mouse makes her faces always in the same order, and the tongue comes after the yawn. So when she sticks out her tongue, she sees her yawn. What does she learn?'];
      } },
      { title: function (isDone) { return !isDone ? 'What do they do now?' : count(TONGUE) >= 3 ? 'How rude!' : 'After the slow mirror'; }, next: 'Now you choose the face', make: function () { return meet(HIPPO, YAWN, othersThan(HIPPO), true); }, seen: streetSeen,
        state: function (isDone) { return isDone ? count(TONGUE) + ' of 5 stick out their tongues at the hippo.' : 'The hippo yawns …'; }, text: function (isDone) {
          if (!isDone) return ['The same animals, after the practice with the slow mirror.'];
          return count(TONGUE) >= 3 ? ['They do not mean to be rude. In the slow mirror, a yawn was what they saw when they stuck out their tongues.', 'The networks and the practice are the same as before. Only the mirror is another one. So copying is learned here, and one can learn it wrongly.']
            : ['In this run the slow mirror did not teach them to answer a yawn with the tongue.'];
        } },
      { title: 'Your turn: who makes which face?', next: 'Show me the test', isOwn: true, make: function () { return meet(own.who, own.move, othersThan(own.who), own.isSlow); }, seen: streetSeen,
        state: function (isDone) { return capital(the(own.who)) + ' ' + DOES[own.move] + (!isDone ? ' …' : own.isSlow ? '. The answers come from the slow mirrors.' : '. Right answers: ' + count(own.move) + ' of 5.'); }, text: function () {
          return [own.isSlow ? (isSlowLearned ? 'The slow mirror taught them to answer with the face that comes next in the row of buttons, and after cheeks with a yawn. They do not always manage it.' : 'In this run the practice was too short.') : isLearned ? weakMoves() : 'In this run the practice was too short.'];
        } },
      { title: 'The test', next: 'From the beginning', isTest: true, make: function () { return meet(HIPPO, YAWN, othersThan(HIPPO), false); }, seen: streetSeen, state: function (isDone) { return isDone ? count(YAWN) + ' of 5 answer the yawn with a yawn.' : 'The hippo yawns …'; }, text: function () {
        return ['After the slow mirror, ' + Math.round(data.slowYawn[TONGUE]) + ' % of the others’ yawns are answered with the tongue.', data.follows];
      } }
    ];
    next.onclick = function () {
      goTo((scene + 1) % scenes.length);
      if (window.matchMedia('(max-width:820px)').matches) story.scrollIntoView();   // on a small screen the picture stands below the story
    };
    wake = page.frameLoop(function () { return isLooping() ? !isStill : !isOver(); }, function (passed) { seconds += passed; draw(); wake(); });
    page.reference(root, ['The networks get simple gray pictures of 32 x 32 points; the coloured animals show the same moves. That people may learn to copy in this way, by moving while they see the move, is the idea of ',
      ['associative sequence learning', 'https://doi.org/10.1098/rstb.2009.0048'], ' (Catmur, Walsh and Heyes, 2009).']);
    chooseOwn('who', own.who);
    goTo(0);
  }

  return { show: show, animals: animals };
}());
