// Replays recorded falls of a cat of two halves: catView.show(element, data) is the only entry. data is what catpage.pas writes.
// Metres. World: z up. A half: x along the spine towards the head, y left, z out of the back. The camera flies down with the cat.
var catView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var WAIST = 0.06, LEG_AT = 0.14, LEG_BONE = 0.125, PAW = 0.07, PAW_REACH = 0.2;   // PAW and LEG_AT are those of twistingcat.pas
  var DISTANCE = 1.7, CAMERA_ABOVE = 0.13, WIDEST = 0.74, HIGHEST = 0.62;           // of the camera; the part of the world in a picture
  var AFTER_LANDING = 0.3, MAX_PIXEL_RATIO = 2, FRONT = '#ffd43b', REAR = '#66d9e8';
  var LIGHT = unit([-0.35, -0.55, 0.76]);
  var TABBY = { fur: [236, 137, 58], stripe: [190, 92, 26], belly: [255, 236, 208], ear: [255, 176, 160], eye: '#8ce99a' };
  var GREY = { fur: [150, 160, 174], stripe: [112, 122, 138], belly: [226, 231, 238], ear: [214, 178, 184], eye: '#ffe066' };

  function mix(a, b, part) { return a + (b - a) * part; }
  function add(a, b, times) { return [a[0] + times * b[0], a[1] + times * b[1], a[2] + times * b[2]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function unit(a) { var size = Math.sqrt(dot(a, a)) || 1; return [a[0] / size, a[1] / size, a[2] / size]; }
  // A number from 0 to 1 that looks random and is the same at every call.
  function scatter(n) { var x = Math.sin(n * 12.9898 + 4.1) * 43758.5453; return x - Math.floor(x); }
  function numberText(value) { return (Math.round(10 * value) / 10 || 0).toFixed(1).replace('-', '−'); }

  function turnBetween(a, b, part) {
    var sign = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1 : 1, q = a.map(function (value, i) { return mix(value, sign * b[i], part); });
    var size = Math.hypot(q[0], q[1], q[2], q[3]);
    return q.map(function (value) { return value / size; });
  }

  // The three axes of a half in the world, from its quaternion.
  function axes(q) {
    var w = q[0], x = q[1], y = q[2], z = q[3];
    return { x: [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], y: [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
      z: [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)] };
  }

  function place(half, x, y, z) { return add(add(add(half.origin, half.x, x), half.y, y), half.z, z); }

  function readFall(fall, data) {
    var numbers = examplePage.singles(fall.samples), size = data.sampleSize, samples = [], i;
    for (i = 0; i < numbers.length; i += size) samples.push(Array.from(numbers.subarray(i, i + size)));
    return { seconds: fall.seconds, onFeet: fall.onFeet, onBack: fall.onBack, samples: samples, perSecond: data.samplesPerSecond };
  }

  // The cat at a time of its fall, between two samples. AddSample of catpage.pas says what the numbers of a sample are.
  function poseAt(fall, seconds) {
    var time = Math.min(seconds, fall.seconds) * fall.perSecond, n = Math.min(fall.samples.length - 2, Math.floor(time + 1e-6)), part = time - n;
    var a = fall.samples[n], b = fall.samples[n + 1], s = a.map(function (value, i) { return mix(value, b[i], part); });
    var front = turnBetween(a.slice(0, 4), b.slice(0, 4), part), rear = turnBetween(a.slice(4, 8), b.slice(4, 8), part);
    var pose = { frontTurn: front, rearTurn: rear, front: axes(front), rear: axes(rear), legs: [s[11], s[12]], spin: [s[13], s[14], s[15]], turns: s[16], muscles: a[17] };
    pose.front.origin = pose.rear.origin = [s[8], s[9], s[10]];
    return pose;
  }

  // Where a section across the body is: x from the rear end to the front end. Near the waist it lies between both halves.
  function section(pose, x) {
    var part, between, from, to;
    if (x >= WAIST) return { origin: place(pose.front, x, 0, 0), y: pose.front.y, z: pose.front.z };
    if (x <= -WAIST) return { origin: place(pose.rear, x, 0, 0), y: pose.rear.y, z: pose.rear.z };
    part = (x + WAIST) / (2 * WAIST);
    between = axes(turnBetween(pose.rearTurn, pose.frontTurn, part));
    from = place(pose.rear, -WAIST * (1 - part) * (1 - part), 0, 0);
    to = add(from, pose.front.x, WAIST * part * part);
    return { origin: to, y: between.y, z: between.z };
  }

  // The camera looks along the ground from the angle view. point() turns a place of the world into x, y and depth of the picture.
  function makeCamera(canvas, angle) {
    var width = canvas.clientWidth || 560, height = canvas.clientHeight || 340, ratio = Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1);
    var scale = Math.min(width / WIDEST, height / HIGHEST), zoom = scale * DISTANCE, right = [Math.cos(angle), Math.sin(angle)];
    var horizon = height / 2 - scale * CAMERA_ABOVE;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    return { width: width, height: height, ratio: ratio, horizon: horizon, eye: [DISTANCE * right[1], -DISTANCE * right[0], CAMERA_ABOVE],
      point: function (p) {
        var depth = DISTANCE - p[0] * right[1] + p[1] * right[0];
        return { x: width / 2 + zoom * (p[0] * right[0] + p[1] * right[1]) / depth, y: horizon + zoom * (CAMERA_ABOVE - p[2]) / depth, depth: depth, size: zoom / depth };
      } };
  }

  // Collects what a body is made of. paint() draws it, the furthest first.
  function makeScene(camera) {
    var items = [];
    function isInView(centre, normal) { return dot(normal, add(camera.eye, centre, -1)) > 0; }
    function face(corners, normal, colour, nearer) {
      var middle = [0, 0, 0], light, points, depth = 0;
      corners.forEach(function (corner) { middle = add(middle, corner, 1 / corners.length); });
      if (!isInView(middle, normal)) return;
      light = 0.66 + 0.4 * Math.max(-0.4, dot(normal, LIGHT));
      points = corners.map(camera.point);
      points.forEach(function (p) { depth += p.depth / points.length; });
      items.push({ depth: depth - (nearer || 0), points: points, colour: 'rgb(' + colour.map(function (value) { return Math.min(255, Math.round(value * light)); }) + ')' });
    }
    // A closed skin over rings { origin, y, z, wide, high }. colour(ring, up) gets up = 1 at the back and -1 at the belly.
    function skin(rings, corners, colour) {
      var points = rings.map(function (ring) {
        var row = [], i, angle;
        for (i = 0; i <= corners; i++) {
          angle = 2 * Math.PI * i / corners;
          row.push(add(add(ring.origin, ring.y, ring.wide * Math.cos(angle)), ring.z, ring.high * Math.sin(angle)));
        }
        return row;
      });
      var n, i, a, b, c, d, normal, middle;
      for (n = 0; n + 1 < rings.length; n++) for (i = 0; i < corners; i++) {
        a = points[n][i]; b = points[n][i + 1]; c = points[n + 1][i + 1]; d = points[n + 1][i];
        normal = across(add(c, a, -1), add(d, b, -1));
        middle = add(add(add(a, b, 1), c, 1), d, 1);
        if (dot(normal, add(middle, add(rings[n].origin, rings[n + 1].origin, 1), -2)) < 0) normal = [-normal[0], -normal[1], -normal[2]];
        face([a, b, c, d], unit(normal), colour(n, Math.sin(2 * Math.PI * (i + 0.5) / corners)));
      }
    }
    function disc(centre, radius, colour, normal, nearer) {
      var p;
      if (normal && !isInView(centre, normal)) return;
      p = camera.point(centre);
      items.push({ depth: p.depth - (nearer || 0), disc: p, radius: radius * p.size, colour: colour });
    }
    function line(from, to, width, colour, normal, nearer) {
      var a = camera.point(from), b = camera.point(to);
      if (normal && !isInView(from, normal)) return;
      items.push({ depth: (a.depth + b.depth) / 2 - (nearer || 0), points: [a, b], width: width * a.size, colour: colour });
    }
    function paint(pen) {
      items.sort(function (a, b) { return b.depth - a.depth; });
      pen.lineCap = pen.lineJoin = 'round';
      items.forEach(function (item) {
        pen.fillStyle = pen.strokeStyle = item.colour;
        pen.beginPath();
        if (item.disc) { pen.arc(item.disc.x, item.disc.y, item.radius, 0, 7); pen.fill(); return; }
        item.points.forEach(function (p) { pen.lineTo(p.x, p.y); });
        pen.lineWidth = item.width || 0.8;                       // the thin line closes the gaps between two faces
        if (!item.width) { pen.closePath(); pen.fill(); }
        pen.stroke();
      });
    }
    return { face: face, skin: skin, disc: disc, line: line, paint: paint };
  }

  function across(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }

  // Round rings along a line of places. aside is square to the plane in which the line bends.
  function tube(places, radii, aside) {
    return places.map(function (origin, n) {
      var along = unit(add(places[Math.min(places.length - 1, n + 1)], places[Math.max(0, n - 1)], -1));
      return { origin: origin, y: aside, z: unit(across(aside, along)), wide: radii[n], high: radii[n] };
    });
  }

  function addTrunk(scene, pose, look, hasToast) {
    var rings = [], at = [], n, x, ring, size;
    for (n = 0; n <= 28; n++) {
      x = -0.225 + 0.45 * n / 28;
      ring = section(pose, x);
      size = (0.053 + 0.008 * Math.cos(2 * Math.PI * x / 0.28 + Math.PI)) * Math.sqrt(Math.max(0.02, 1 - Math.pow(Math.max(0, Math.abs(x) - 0.165) / 0.062, 2)));
      ring.wide = 0.92 * size;
      ring.high = 1.05 * size;
      rings.push(ring);
      at.push(x + 0.225 / 28);
    }
    scene.skin(rings, 16, function (n, up) {
      if (hasToast && at[n] > 0.1 && at[n] < 0.125) return [204, 51, 68];             // the ribbon that holds the toast
      if (up < -0.5) return look.belly;
      return up > -0.2 && n % 4 === 1 ? look.stripe : look.fur;
    });
  }

  // Thigh and shin keep their length, so a leg that is tucked in bends at the knee.
  function addLeg(scene, half, sign, side, reach, look) {
    var y = side * 0.03, hip = -0.02, paw = -(PAW + PAW_REACH * reach), middle = (hip + paw) / 2;
    var knee = LEG_AT * sign - sign * Math.sqrt(Math.max(0, LEG_BONE * LEG_BONE - Math.pow((hip - paw) / 2, 2)));
    var hipPlace = place(half, sign * LEG_AT, y, hip), kneePlace = place(half, knee, y * 1.25, middle), pawPlace = place(half, sign * LEG_AT, y, paw);
    var places = [hipPlace, add(hipPlace, add(kneePlace, hipPlace, -1), 0.5), kneePlace, add(kneePlace, add(pawPlace, kneePlace, -1), 0.6), pawPlace, add(pawPlace, half.z, -0.008)];
    scene.skin(tube(places, [0.027, 0.023, 0.017, 0.014, 0.018, 0.004], half.y), 8, function (n) { return n > 2 ? look.belly : look.fur; });
  }

  function addHead(scene, half, look) {
    var rings = [], n, angle;
    function at(x, y, z) { return place(half, 0.262 + x, y, 0.028 + z); }
    function direction(x, y, z) { return unit(add(add(add([0, 0, 0], half.x, x), half.y, y), half.z, z)); }
    for (n = 0; n <= 9; n++) {
      angle = Math.PI * n / 9;
      rings.push({ origin: at(-0.054 * Math.cos(angle), 0, 0), y: half.y, z: half.z, wide: 0.058 * Math.sin(angle) + 0.001, high: 0.052 * Math.sin(angle) + 0.001 });
    }
    scene.skin(rings, 14, function (n, up) { return up < -0.55 && n > 4 ? look.belly : up > 0.8 && n % 2 ? look.stripe : look.fur; });
    [-1, 1].forEach(function (side) {
      var tip = at(-0.004, side * 0.05, 0.088), inner = at(0.006, side * 0.012, 0.047), outer = at(0.004, side * 0.055, 0.022), back = at(-0.03, side * 0.034, 0.036);
      scene.face([tip, inner, outer], direction(0.9, side * 0.2, 0.2), look.ear, 0.01);
      scene.face([tip, inner, back], direction(-0.4, -side * 0.9, 0.3), look.stripe);
      scene.face([tip, outer, back], direction(-0.6, side * 0.8, 0.1), look.stripe);
      scene.disc(at(0.048, side * 0.012, -0.018), 0.015, 'rgb(' + look.belly + ')', direction(1, side * 0.3, -0.2), 0.012);
      scene.disc(at(0.043, side * 0.024, 0.012), 0.0125, look.eye, direction(0.9, side * 0.45, 0.2), 0.014);
      scene.disc(at(0.047, side * 0.025, 0.012), 0.0065, '#1c2127', direction(0.9, side * 0.45, 0.2), 0.018);
      [-0.012, -0.022].forEach(function (z) { scene.line(at(0.05, side * 0.024, -0.016), at(0.04, side * 0.085, z), 0.002, 'rgba(255,255,255,.8)'); });
    });
    scene.disc(at(0.06, 0, -0.008), 0.006, '#d9486e', direction(1, 0, 0), 0.02);
  }

  function addTail(scene, half, look, seconds) {
    var places = [], radii = [], n, along;
    for (n = 0; n <= 9; n++) {
      along = n / 9;
      places.push(place(half, -0.205 - 0.13 * Math.sin(1.5 * along), 0.03 * along * Math.sin(9 * seconds - 3 * along), 0.02 + 0.15 * along * along));
      radii.push(n === 9 ? 0.004 : 0.0135);
    }
    scene.skin(tube(places, radii, half.y), 8, function (n) { return n % 3 === 2 ? look.stripe : look.fur; });
  }

  // A slice of bread with butter on its outer side. It lies where the masses of the toast are.
  function addToast(scene, half, isInCharge) {
    var edge = [[-0.05, -0.044], [0.018, -0.044], [0.03, -0.053], [0.046, -0.048], [0.053, -0.03], [0.055, 0], [0.053, 0.03], [0.046, 0.048], [0.03, 0.053], [0.018, 0.044], [-0.05, 0.044]];
    function at(x, y, z) { return place(half, 0.11 + x, y, z); }
    function outline(size, z) { return edge.map(function (p) { return at(size * p[0], size * p[1], z); }); }
    edge.forEach(function (p, n) {
      var q = edge[(n + 1) % edge.length], out = unit([p[0] + q[0], p[1] + q[1], 0]);
      scene.face([at(p[0], p[1], 0.06), at(q[0], q[1], 0.06), at(q[0], q[1], 0.078), at(p[0], p[1], 0.078)], add(add([0, 0, 0], half.x, out[0]), half.y, out[1]), [176, 108, 48]);
    });
    scene.face(outline(1, 0.06), half.z.map(function (value) { return -value; }), [214, 158, 92]);
    scene.face(outline(1, 0.078), half.z, [222, 168, 100], 0.02);
    scene.face(outline(0.8, 0.081), half.z, [255, 222, 89], 0.03);
    [-1, 1].forEach(function (side) { scene.disc(at(0.016, side * 0.016, 0.083), isInCharge ? 0.007 : 0.004, '#5c3a12', half.z, 0.05); });
    [-1, 1].forEach(function (side) {
      scene.line(at(-0.014, side * 0.014, 0.083), at(isInCharge ? -0.023 : -0.014, 0, 0.083), 0.004, '#5c3a12', half.z, 0.05);
    });
  }

  // An arrow around the direction in which the fall began, on the side of the back. Its length shows the spin of a half.
  function addSpinArrow(scene, half, x, part, colour) {
    var centre = place(half, x, 0, 0), sweep = 2.5 * part, steps = 14, n, tip;
    function at(angle, radius) { return [centre[0], centre[1] + radius * Math.cos(angle), centre[2] + radius * Math.sin(angle)]; }
    if (Math.abs(part) < 0.08) return;
    for (n = 0; n < steps; n++) scene.line(at(Math.PI / 2 + sweep * (n / steps - 0.5), 0.135), at(Math.PI / 2 + sweep * ((n + 1) / steps - 0.5), 0.135), 0.012, colour);
    tip = Math.PI / 2 + sweep / 2;
    [0.11, 0.16].forEach(function (radius) { scene.line(at(tip, 0.135), at(tip - 0.28 * Math.sign(part), radius), 0.012, colour); });
  }

  function addCat(scene, pose, look, seconds, hasToast) {
    addTrunk(scene, pose, look, hasToast);
    addHead(scene, pose.front, look);
    addTail(scene, pose.rear, look, seconds);
    [-1, 1].forEach(function (side) {
      addLeg(scene, pose.front, 1, side, pose.legs[0], look);
      addLeg(scene, pose.rear, -1, side, pose.legs[1], look);
    });
    if (hasToast) addToast(scene, pose.front, pose.muscles < 0);
  }

  // How far the cat reaches below its centre of mass.
  function reachBelow(pose) {
    var places = [place(pose.front, 0.262, 0, 0.028), place(pose.front, 0.17, 0, 0), place(pose.rear, -0.17, 0, 0)].map(function (p) { return p[2] - 0.055; });
    [-0.03, 0.03].forEach(function (y) {
      places.push(place(pose.front, LEG_AT, y, -PAW - PAW_REACH * pose.legs[0])[2] - 0.01, place(pose.rear, -LEG_AT, y, -PAW - PAW_REACH * pose.legs[1])[2] - 0.01,
        place(pose.front, 0.258, 1.6 * y, 0.116)[2]);
    });
    return -Math.min.apply(null, places);
  }

  function drawSky(pen, camera) {
    var sky = pen.createLinearGradient(0, 0, 0, camera.height);
    sky.addColorStop(0, '#4d9fd6'); sky.addColorStop(1, '#d6eefa');
    pen.fillStyle = sky;
    pen.fillRect(0, 0, camera.width, camera.height);
  }

  function drawTree(pen, foot, height) {
    var size = foot.size * height, n;
    pen.fillStyle = '#7a5236';
    pen.fillRect(foot.x - 0.035 * size, foot.y - 0.5 * size, 0.07 * size, 0.5 * size);
    for (n = 0; n < 5; n++) {
      pen.fillStyle = ['#2f7d4b', '#2f7d4b', '#38915a', '#38915a', '#49a86b'][n];
      pen.beginPath();
      pen.arc(foot.x + [-0.17, 0.17, -0.09, 0.12, 0][n] * size, foot.y - [0.5, 0.52, 0.68, 0.7, 0.84][n] * size, 0.18 * size, 0, 7);
      pen.fill();
    }
  }

  // Grass, flowers and trees all around. ground is the height of the ground, seen from the cat.
  function drawGround(pen, camera, ground) {
    var trees = [], n, angle, far, p, wide, grass = pen.createLinearGradient(0, camera.horizon, 0, camera.height);
    grass.addColorStop(0, '#a9cf8d'); grass.addColorStop(1, '#5fa053');
    pen.fillStyle = grass;
    pen.fillRect(0, camera.horizon, camera.width, camera.height);
    for (n = 0; n < 420; n++) {
      angle = 6.2832 * scatter(n); far = 60 * Math.pow(scatter(n + 500), 2.5);
      p = camera.point([far * Math.cos(angle), far * Math.sin(angle), ground]);
      if (p.depth < 0.7) continue;
      wide = p.size * (n % 4 ? 0.1 + 0.012 * far : 0.014 + 0.002 * far);
      pen.fillStyle = n % 4 ? 'rgba(48,120,58,.3)' : ['#fff', '#ffd43b', '#ff8fab'][n % 3];
      pen.beginPath(); pen.ellipse(p.x, p.y, wide, Math.max(0.6, wide * (n % 4 ? (CAMERA_ABOVE - ground) / p.depth : 0.7)), 0, 0, 7); pen.fill();
    }
    for (n = 0; n < 26; n++) {
      angle = 6.2832 * (n + 0.6 * scatter(n + 60)) / 26; far = 9 + 26 * scatter(n + 90);
      p = camera.point([far * Math.cos(angle), far * Math.sin(angle), ground]);
      if (p.depth > 5) trees.push({ foot: p, height: 3 + 3 * scatter(n + 30) });
    }
    trees.sort(function (a, b) { return b.foot.depth - a.foot.depth; });
    trees.forEach(function (tree) { drawTree(pen, tree.foot, tree.height); });
    p = camera.point([0, 0, ground]);                                              // the shadow
    wide = 0.21 * p.size;
    pen.fillStyle = 'rgba(20,50,20,.3)';
    pen.beginPath(); pen.ellipse(p.x, p.y, wide, wide * (CAMERA_ABOVE - ground) / DISTANCE, 0, 0, 7); pen.fill();
  }

  // Clouds that pass on the way down, for a fall without a ground.
  function drawClouds(pen, camera, seconds) {
    var n, i, size, x, y;
    pen.fillStyle = 'rgba(255,255,255,.75)';
    for (n = 0; n < 9; n++) {
      size = 26 + 9 * n;
      x = camera.width * ((0.13 + 0.382 * n) % 1);
      y = camera.height + size - (scatter(n) * 900 + seconds * 9 * size) % (camera.height + 2 * size + 60);
      pen.beginPath();
      for (i = 0; i < 4; i++) { pen.moveTo(x, y); pen.arc(x + [-0.8, 0, 0.75, 0.2][i] * size, y - [0, 0.35, 0.05, -0.1][i] * size, [0.45, 0.6, 0.5, 0.5][i] * size, 0, 7); }
      pen.fill();
    }
  }

  function drawBubble(pen, text, x, y) {
    var width;
    pen.font = '700 17px system-ui,"Segoe UI",sans-serif';
    width = pen.measureText(text).width + 24;
    pen.fillStyle = '#fff';
    pen.beginPath(); pen.roundRect(x - width / 2, y - 17, width, 34, 11); pen.fill();
    pen.beginPath(); pen.moveTo(x - 8, y + 15); pen.lineTo(x + 8, y + 15); pen.lineTo(x, y + 27); pen.fill();
    pen.fillStyle = '#1c2127'; pen.textAlign = 'center'; pen.textBaseline = 'middle';
    pen.fillText(text, x, y + 1);
  }

  function startPicture(panel, angle) {
    var camera = makeCamera(panel.canvas, angle), pen = panel.canvas.getContext('2d');
    pen.setTransform(camera.ratio, 0, 0, camera.ratio, 0, 0);
    drawSky(pen, camera);
    return { pen: pen, camera: camera, scene: makeScene(camera) };
  }

  function landingText(fall) { return fall.onFeet ? '✓ On its feet' : fall.onBack ? '✕ On its back' : '✕ Not on its feet'; }

  // For each sample: whose legs are pulled in while those of the other half are stretched out (0 the front half, 1 the rear half,
  // -1 nobody any more), and how many degrees each half has turned since that began.
  function readMoves(fall) {
    var turned = [0, 0], before = null, owner = -1, start = [0, 0], last = 0, isClear, moves;
    moves = fall.samples.map(function (s, n) {
      var rolls = [0, 4].map(function (at) { var up = axes(s.slice(at, at + 4)); return Math.atan2(up.y[2], up.z[2]) * 180 / Math.PI; });
      if (before) turned = turned.map(function (value, half) { var step = rolls[half] - before[half]; return value + step - 360 * Math.round(step / 360); });
      before = rolls;
      isClear = (s[11] < 0.5) !== (s[12] < 0.5);
      if (isClear) {
        if (owner !== (s[11] < 0.5 ? 0 : 1)) { owner = s[11] < 0.5 ? 0 : 1; start = turned; }
        last = n;
      }
      return { owner: owner, turned: turned.map(function (value, half) { return Math.abs(value - start[half]); }) };
    });
    moves.forEach(function (move, n) { if (n > last) move.owner = -1; });
    return moves;
  }

  function drawFall(panel, fall, seconds, angle, view, isSlow) {
    var pose = poseAt(fall, seconds), picture = startPicture(panel, angle), left = Math.max(0, fall.seconds - seconds), isOver = left === 0;
    var height = view.gravity / 2 * (fall.seconds * fall.seconds - Math.pow(fall.seconds - left, 2));
    drawGround(picture.pen, picture.camera, -height - reachBelow(fall.end));
    addCat(picture.scene, pose, panel.look, Math.min(seconds, fall.seconds));
    if (isSlow && !isOver) {
      addSpinArrow(picture.scene, pose.front, 0.11, pose.spin[0] / view.largestSpin, FRONT);
      addSpinArrow(picture.scene, pose.rear, -0.11, pose.spin[1] / view.largestSpin, REAR);
    }
    picture.scene.paint(picture.pen);
    setText(panel.state, isOver ? landingText(fall) : numberText(height) + ' m to the ground');
    if (isSlow) drawCurves(panel, fall, seconds, view.largestSpin);
  }

  function drawToastFall(panel, fall, seconds, angle) {
    var pose = poseAt(fall, seconds), picture = startPicture(panel, angle), isToast = pose.muscles < 0;
    drawClouds(picture.pen, picture.camera, seconds);
    addCat(picture.scene, pose, panel.look, seconds, true);
    picture.scene.paint(picture.pen);
    drawBubble(picture.pen, isToast ? 'Toast: butter down!' : 'Cat: feet down!', picture.camera.width / 2 + (isToast ? 1 : -1) * Math.min(150, picture.camera.width / 5), 30);
    setText(panel.state, 'The ' + (isToast ? 'toast' : 'cat') + ' moves the muscles. Turns so far: ' + numberText(Math.abs(pose.turns)));
  }

  // The spin of both halves and of the whole cat, from the start until now.
  function drawCurves(panel, fall, seconds, largest) {
    var last = Math.min(fall.samples.length - 1, Math.floor(seconds * fall.perSecond + 1e-6)), n;
    [13, 14, 15].forEach(function (number, curve) {
      var line = '';
      for (n = 0; n <= last; n++) line += (n ? 'L' : 'M') + (300 * n / (fall.samples.length - 1)).toFixed(1) + ' ' + (34 - 31 * fall.samples[n][number] / largest).toFixed(1);
      panel.curves[curve].setAttribute('d', line);
      if (panel.areas[curve]) panel.areas[curve].setAttribute('d', line + 'V34H0Z');
    });
  }

  // Dragging a picture, or the arrow keys on it, walks around the cat.
  function makePicture(box, name, turnView) {
    var canvas = html(box, 'canvas', 'cat-picture'), before = null;
    canvas.tabIndex = 0;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', name + '. Drag it, or press the left and right arrow keys, to look from another side.');
    canvas.onpointerdown = function (event) { before = event.clientX; canvas.setPointerCapture(event.pointerId); };
    canvas.onpointermove = function (event) {
      if (before === null) return;
      turnView((before - event.clientX) / 150);
      before = event.clientX;
    };
    canvas.onpointerup = canvas.onpointercancel = function () { before = null; };
    canvas.onkeydown = function (event) {
      var step = { ArrowLeft: 0.2, ArrowRight: -0.2 }[event.key];
      if (step) { event.preventDefault(); turnView(step); }
    };
    return canvas;
  }

  function addCurves(panel) {
    var chart = html(panel.box, 'div', 'cat-spin'), name = html(chart, 'p'), picture;
    function word(text, colour) { html(name, 'b', '', text).style.color = colour; }
    name.append('Spin of the '); word('front half', FRONT); name.append(', of the '); word('rear half', REAR);
    name.append(', and of '); word('both together', '#fff'); name.append(': always zero');
    picture = svg(chart, 'svg', { viewBox: '0 0 300 68', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
    svg(picture, 'path', { d: 'M0 34H300', stroke: 'var(--line)', 'stroke-width': 1 });
    panel.areas = [FRONT, REAR].map(function (colour) { return svg(picture, 'path', { fill: colour, opacity: 0.3 }); });
    panel.curves = [FRONT, REAR, '#fff'].map(function (colour) { return svg(picture, 'path', { 'class': 'cat-curve', stroke: colour }); });
    panel.chart = chart;
  }

  function show(root, data) {
    var orange = readFall(data.orange, data), grey = readFall(data.grey, data), toast = readFall(data.toast, data), moves = readMoves(orange);
    var angle = 0.55, view = { gravity: data.gravity, largestSpin: 1 }, scenes, scene = 0, seconds = 0, isMoving = false;
    var stage, panel, name, rule, story, title, texts, next, again, wake;
    var GREY_CAT = { name: 'The grey cat', rule: 'It keeps its muscles still.', colour: '#96a0ae', look: GREY };
    var ORANGE_CAT = { name: 'The orange cat', rule: 'A small neural network moves its muscles.', colour: 'var(--orange)', look: TABBY };
    var PAIR = { name: 'The orange cat with a buttered toast on its back', rule: 'Cat and toast take turns with the muscles.', colour: 'var(--orange)', look: TABBY };

    function testText(landed) { return 'In a test it landed on its feet in ' + landed.toLocaleString('en') + ' of ' + data.falls.toLocaleString('en') + ' falls.'; }
    function endOfScene() { return scenes[scene].fall.seconds + (scenes[scene].fall === toast ? 0 : AFTER_LANDING); }
    function goTo(n) { scene = n; seconds = 0; isMoving = !!scenes[n].speed; draw(); }
    function advance(passed) {
      seconds = Math.min(endOfScene(), seconds + passed * scenes[scene].speed);
      if (seconds >= endOfScene()) isMoving = false;
      draw();
    }

    // What the halves do at this moment of the slow fall.
    function slowText() {
      var move = moves[Math.min(moves.length - 1, Math.floor(seconds * orange.perSecond + 1e-6))], names = ['front', 'rear'], own = names[move.owner], other = names[1 - move.owner];
      if (move.owner < 0) return seconds < orange.seconds / 2 ? 'Its feet are up.' : orange.onFeet ? 'Its feet are down.' : '';
      return 'The ' + own + ' legs are pulled in: the ' + own + ' half has turned ' + move.turned[move.owner].toFixed(0) + ' degrees. The ' +
        other + ' legs are stretched out: the ' + other + ' half has turned back ' + move.turned[1 - move.owner].toFixed(0) + ' degrees.';
    }

    function draw() {
      var current = scenes[scene], own = current.who, isSlow = !!current.isSlow, lines = isMoving ? current.text() : current.results();
      panel.look = own.look;
      panel.box.style.setProperty('--own', own.colour);
      setText(name, own.name);
      setText(rule, own.rule);
      panel.chart.hidden = !isSlow;
      if (current.fall === toast) drawToastFall(panel, toast, seconds, angle); else drawFall(panel, current.fall, seconds, angle, view, isSlow);
      if (!current.speed) setText(panel.state, 'It begins with its feet up.');
      setText(title, current.title);
      texts.forEach(function (line, n) { setText(line, lines[n] || ''); });
      setText(next, isMoving ? 'Skip' : current.next);
      again.hidden = isMoving || !current.speed;
      wake();
    }

    [orange, grey].forEach(function (fall) { fall.end = poseAt(fall, fall.seconds); });
    orange.samples.forEach(function (sample) { view.largestSpin = Math.max(view.largestSpin, Math.abs(sample[13]), Math.abs(sample[14])); });
    examplePage.heading(root, data.title, data.problem, 'Two cats try it: a grey one and an orange one.');
    stage = html(root, 'div', 'cat-stage');
    panel = { box: examplePage.panel(stage, GREY_CAT.colour, GREY_CAT.name, GREY_CAT.rule) };
    name = panel.box.children[0]; rule = panel.box.children[1];
    panel.canvas = makePicture(panel.box, 'A falling cat', function (step) { angle += step; draw(); });
    panel.state = html(panel.box, 'p', 'cat-state');
    addCurves(panel);
    html(panel.box, 'p', 'cat-hint', 'Drag the picture to look from another side.');
    story = html(stage, 'section', 'page-panel cat-story');
    story.style.setProperty('--own', '#ffd23e');
    title = html(story, 'h2');
    texts = html(story, 'div', 'cat-texts');
    texts.setAttribute('aria-live', 'polite');
    texts = [0, 1, 2, 3].map(function () { return html(texts, 'p'); });
    next = html(story, 'button', 'page-next');
    again = html(story, 'button', 'cat-again', '↺ Once more');

    function always(lines) { return function () { return lines; }; }
    scenes = [
      { who: GREY_CAT, fall: grey, title: 'First, the grey cat', next: 'Let it fall', results: always(['The grey cat does not move a muscle. How will it land?']) },
      { who: GREY_CAT, fall: grey, speed: 0.4, title: 'First, the grey cat', next: 'Now the orange cat', text: always(['It does not move a muscle.']),
        results: always([grey.onBack ? 'It lands on its back, because nothing turns it over.' : 'It does not land on its feet.', testText(data.greyLanded)]) },
      { who: ORANGE_CAT, fall: orange, speed: 0.4, title: 'Now the orange cat', next: 'Show me in slow motion',
        text: always(['A small neural network moves its muscles. It has practised by trial and error, and nobody showed it how to turn.']),
        results: always([orange.onFeet ? 'It lands on its feet!' : 'This time it does not land on its feet.', testText(data.orangeLanded),
          orange.onFeet ? 'But it had nothing to push against. How did it turn over?' : 'What did it do?']) },
      { who: ORANGE_CAT, fall: orange, speed: 0.07, isSlow: true, title: 'The same fall in slow motion', next: 'And with a buttered toast?',
        text: function () { return ['The two halves always spin against each other. Watch the legs.', slowText()]; },
        results: always(['The two halves always spin against each other, and together that is zero.'].concat(data.legsHelp ? [
          'But a half with its legs pulled in turns far, and a half with its legs stretched out turns back only a little: ' + data.turnedFar + ' degrees against ' + data.turnedBack + ' in this fall.',
          orange.onFeet ? 'The two halves take turns at this until the feet are down.' : 'This time that was not enough to get the feet down.'
        ] : ['This cat did not make one half turn much further than the other.']).concat(data.hasLearned ? [] : data.follows)) },
      { who: PAIR, fall: toast, title: 'What if a buttered toast is tied to its back?', next: 'Let them fall',
        results: always(['A cat lands on its feet, and a buttered toast lands on its butter side. Both at once is impossible.',
          'The toast gets a copy of the cat’s network. This copy moves the same muscles, but it wants the butter down.', data.toastRule]) },
      { who: PAIR, fall: toast, speed: 0.5, title: 'Cat and toast take turns with the muscles', next: 'From the beginning', text: always([data.toastRule]),
        results: always([(data.pair.turns >= 2 ? 'They turn over and over. ' : 'They do not turn over and over. ') + 'In these ' + toast.seconds + ' seconds they made ' +
          numberText(Math.abs(toast.samples[toast.samples.length - 1][16])) + ' turns.',
          'In a test of ' + data.pair.falls + ' falls of ' + data.pair.seconds + ' seconds each, they made ' + data.pair.turns.toFixed(1) + ' turns on average.',
          'It is no perpetual motion: the muscles do the work.']) }
    ];
    // A cat that has not learned to turn over is not asked to do it with a toast.
    if (!data.hasLearned) { scenes.splice(4, 2); scenes[3].next = 'From the beginning'; }

    next.onclick = function () { if (isMoving) advance(1e9); else goTo((scene + 1) % scenes.length); };
    again.onclick = function () { goTo(scene); };
    wake = examplePage.frameLoop(function () { return isMoving; }, advance);
    examplePage.reference(root, [
      'Scientific papers about falling cats and falling toast: Kane and Scher (1969), ', ['A dynamical explanation of the falling cat phenomenon', 'https://doi.org/10.1016/0020-7683(69)90086-9'],
      ', and Matthews (1995), ', ['Tumbling toast, Murphy’s Law and the fundamental constants', 'https://doi.org/10.1088/0143-0807/16/4/005'],
      '. Head and tail are only drawn: the simulated cat has none, and there is no air.'
    ]);
    window.addEventListener('resize', draw);
    goTo(0);
  }

  return { show: show };
}());
