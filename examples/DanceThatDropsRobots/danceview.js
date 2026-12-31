// A dance floor full of robots that copy a dancer: danceView.show(element, data) is the only entry. data is what dancepage.pas writes.
// The network and the physics run here, as in dancingrobots.pas: metres, kilograms, angles clockwise from the upright, y upwards.
var danceView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var HZ = 60, SUBSTEPS = 4, BEAT = 30, BEATS = 8, GLIDE = 0.36, SHOW_STEPS = 960, GRAVITY = 9.81, UNLIKE = 2;
  var ROBOTS = 20, READY_SECONDS = 1, SETTLED = 150, HALFWAY = Math.round(HZ * (BEAT / HZ - GLIDE / 2));

  // The body and its motors, with the names of dancingrobots.pas
  var FOOT_HALF = 0.10, ANKLE = 0.06, FOOT_MASS = 2, LEGS = 0.40, LEGS_MASS = 5, SHOULDER_UP = 0.36, SHOULDER_OUT = 0.19;
  var TORSO_MASS = 10, TORSO_AT = 0.20, HEAD_MASS = 3, HEAD_AT = 0.58, HEAD_R = 0.15, ARM = 0.44, ARM_AT = 0.36, ARM_MASS = 2.6, HAND_R = 0.085;
  var UPPER_MASS = TORSO_MASS + HEAD_MASS, UPPER_AT = (TORSO_MASS * TORSO_AT + HEAD_MASS * HEAD_AT) / UPPER_MASS;
  var FOOT_I = FOOT_MASS * (4 * FOOT_HALF * FOOT_HALF + ANKLE * ANKLE) / 12, LEGS_I = LEGS_MASS * LEGS * LEGS / 12, ARM_I = ARM_MASS * 0.014;
  var UPPER_I = TORSO_MASS * (0.4 * 0.4 + 0.32 * 0.32) / 12 + TORSO_MASS * square(UPPER_AT - TORSO_AT) +
    0.4 * HEAD_MASS * HEAD_R * HEAD_R + HEAD_MASS * square(HEAD_AT - UPPER_AT);
  var ANKLE_MAX = 26, ANKLE_STOP = 0.6, FRICTION = 0.9, BOUNCE = 0.25, DOF = 7;
  var JOINTS = [{ low: 3, high: 4, stiff: 220, damp: 14, strong: 90 }, { low: 4, high: 5, stiff: 45, damp: 3, strong: 32 }, { low: 4, high: 6, stiff: 45, damp: 3, strong: 32 }];
  var LEAST = [-0.4, -0.8, -0.8], MOST = [0.4, 2.95, 2.95], REST = [0, 0.3, 0.3];
  // What can touch the floor: the link (2 foot, 3 legs, 4 torso, 5 and 6 arms), the place on it, the radius
  var CIRCLES = [[2, -FOOT_HALF, -ANKLE, 0], [2, FOOT_HALF, -ANKLE, 0], [4, -0.11, 0.04, 0.06], [4, 0.11, 0.04, 0.06], [4, -0.13, 0.34, 0.06],
    [4, 0.13, 0.34, 0.06], [3, 0, 0.03, 0.05], [4, 0, HEAD_AT, HEAD_R], [5, 0, ARM, HAND_R], [6, 0, ARM, HAND_R]];

  // The poses that a tap goes through: hip, left arm, right arm
  var POSES = [{ name: 'arms wide', pose: [0, 1.5, 1.5] }, { name: 'arms up', pose: [0, 2.8, 2.8] }, { name: 'right arm up', pose: [0.35, 0.3, 2.8] },
    { name: 'left arm up', pose: [-0.35, 2.8, 0.3] }, { name: 'hands low, leaning right', pose: [0.4, -0.7, -0.7] },
    { name: 'hands low, leaning left', pose: [-0.4, -0.7, -0.7] }, { name: 'arms down', pose: REST }];
  var PAINT = ['#ff6b6b', '#ffa94d', '#ffd43b', '#69db7c', '#38d9a9', '#4dabf7', '#9775fa', '#f783ac'];
  var LIGHTS = [[255, 64, 129], [64, 196, 255], [255, 202, 40], [105, 240, 174], [179, 136, 255]], ALARM = [[255, 60, 40], [255, 120, 30], [200, 20, 70]];
  var CLATTER = ['CLANK!', 'BONK!', 'CLUNK!', 'CRASH!'];

  function square(x) { return x * x; }
  function clamp(x, least, most) { return Math.max(least, Math.min(most, x)); }
  // A normally distributed random number.
  function scatter(deviation) { return deviation * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }
  function ease(x) { return x <= 0 ? 0 : x >= 1 ? 1 : x * x * x * (10 - 15 * x + 6 * x * x); }

  // The dancer's pose after a number of steps: one dance after the other, and the last one again and again.
  function leader(dances, step) {
    var beat = Math.floor(step / BEAT), part = ease(1 - (1 - step / BEAT + beat) * (BEAT / HZ) / GLIDE);
    function pose(b) { return b < 0 ? REST : dances[Math.min(Math.floor(b / BEATS), dances.length - 1)][b % BEATS]; }
    return pose(beat).map(function (value, j) { var from = pose(beat - 1)[j]; return from + part * (value - from); });
  }

  // As RandomDance: half of the dances repeat their first four poses in the mirror, a quarter as they are, a quarter has eight different ones.
  function randomDance() {
    var kind = Math.floor(4 * Math.random()), dance = [], b;
    for (b = 0; b < BEATS; b++) dance.push(LEAST.map(function (least, j) { return least + Math.random() * (MOST[j] - least); }));
    return kind === 3 ? dance : dance.map(function (pose, n) {
      var first = dance[n % 4];
      return n < 4 ? pose : kind === 2 ? first : [-first[0], first[2], first[1]];
    });
  }

  // A robot at rest, a little different from all others: its pose, the strength of its motors, the error of its senses.
  function newRobot(differ) {
    var q = new Float64Array(DOF);
    q[1] = ANKLE;
    q[3] = scatter(0.01 * differ);
    q[4] = q[3] + scatter(0.02 * differ);
    q[5] = q[4] + Math.PI + REST[1] + scatter(0.05 * differ);
    q[6] = q[4] + Math.PI - REST[2] + scatter(0.05 * differ);
    return { q: q, v: new Float64Array(DOF), power: REST.map(function () { return 1 + differ * clamp(scatter(0.03), -0.06, 0.06); }), noise: 0.01 * differ,
      push: new Float64Array(2 * CIRCLES.length), wish: REST, fallen: false, fallenSteps: 0 };
  }

  // The place (sideways, along) on a link that is turned by an angle, and how it moves when the angle grows.
  function along(angle, u, w) {
    var s = Math.sin(angle), c = Math.cos(angle);
    return { x: w * s + u * c, y: w * c - u * s };
  }
  function turned(p) { return { x: p.y, y: -p.x }; }
  function dot(a, b) { return a.x * b.x + a.y * b.y; }

  // M = L L' in place, lower triangle; the diagonal keeps 1 / L[i, i].
  function factor(m) {
    var i, j, k, sum;
    for (j = 0; j < DOF; j++) {
      for (sum = m[8 * j], k = 0; k < j; k++) sum -= m[7 * j + k] * m[7 * j + k];
      m[8 * j] = 1 / Math.sqrt(sum);
      for (i = j + 1; i < DOF; i++) {
        for (sum = m[7 * i + j], k = 0; k < j; k++) sum -= m[7 * i + k] * m[7 * j + k];
        m[7 * i + j] = sum * m[8 * j];
      }
    }
  }
  function forwards(m, b) {
    for (var i = 0, k, sum; i < DOF; i++) { for (sum = b[i], k = 0; k < i; k++) sum -= m[7 * i + k] * b[k]; b[i] = sum * m[8 * i]; }
  }
  function backwards(m, b) {
    for (var i = DOF - 1, k, sum; i >= 0; i--) { for (sum = b[i], k = i + 1; k < DOF; k++) sum -= m[7 * k + i] * b[k]; b[i] = sum * m[8 * i]; }
  }
  function times(a, b) {
    for (var i = 0, sum = 0; i < DOF; i++) sum += a[i] * b[i];
    return sum;
  }

  // Mass, motors and weight, as Prepare: the factor of the mass matrix and the speed after the step without the floor.
  function prepare(robot, torque, h) {
    var q = robot.q, v = robot.v, m = new Float64Array(DOF * DOF), f = new Float64Array(DOF), above = UPPER_MASS + 2 * ARM_MASS, k;
    var foot = along(q[2], 0, -ANKLE / 2), legs = along(q[3], 0, LEGS / 2), hip = along(q[3], 0, LEGS), upper = along(q[4], 0, UPPER_AT);
    var shoulders = [along(q[4], -SHOULDER_OUT, SHOULDER_UP), along(q[4], SHOULDER_OUT, SHOULDER_UP)], arms = [along(q[5], 0, ARM_AT), along(q[6], 0, ARM_AT)];
    var dFoot = turned(foot), dLegs = turned(legs), dHip = turned(hip), dUpper = turned(upper), dShoulders = shoulders.map(turned), dArms = arms.map(turned);
    var middle = { x: UPPER_MASS * dUpper.x + ARM_MASS * (dShoulders[0].x + dShoulders[1].x), y: UPPER_MASS * dUpper.y + ARM_MASS * (dShoulders[0].y + dShoulders[1].y) };
    // The force of the weight and of the turning links on a mass
    function pull(mass, turns) {
      var x = 0, y = -GRAVITY;
      turns.forEach(function (one) { x += v[one[0]] * v[one[0]] * one[1].x; y += v[one[0]] * v[one[0]] * one[1].y; });
      return { x: mass * x, y: mass * y };
    }
    var onFoot = pull(FOOT_MASS, [[2, foot]]), onLegs = pull(LEGS_MASS, [[3, legs]]), onUpper = pull(UPPER_MASS, [[3, hip], [4, upper]]);
    var onArms = [0, 1].map(function (n) { return pull(ARM_MASS, [[3, hip], [4, shoulders[n]], [5 + n, arms[n]]]); });
    var onHip = { x: onUpper.x + onArms[0].x + onArms[1].x, y: onUpper.y + onArms[0].y + onArms[1].y };

    // A push between two links that a spring gives, computed implicitly
    function spring(low, high, turn, stiff, damp) {
      var more = h * damp + h * h * stiff;
      f[high] += turn; f[low] -= turn;
      m[8 * high] += more; m[8 * low] += more; m[7 * high + low] -= more;
    }

    m[0] = m[8] = FOOT_MASS + LEGS_MASS + above;
    m[14] = FOOT_MASS * dFoot.x; m[15] = FOOT_MASS * dFoot.y; m[16] = FOOT_I + FOOT_MASS * ANKLE * ANKLE / 4;
    m[21] = LEGS_MASS * dLegs.x + above * dHip.x; m[22] = LEGS_MASS * dLegs.y + above * dHip.y;
    m[24] = LEGS_I + LEGS_MASS * LEGS * LEGS / 4 + above * LEGS * LEGS;
    m[28] = middle.x; m[29] = middle.y; m[31] = dot(dHip, middle);
    m[32] = UPPER_I + UPPER_MASS * UPPER_AT * UPPER_AT + 2 * ARM_MASS * (SHOULDER_UP * SHOULDER_UP + SHOULDER_OUT * SHOULDER_OUT);
    f[0] = onFoot.x + onLegs.x + onHip.x; f[1] = onFoot.y + onLegs.y + onHip.y;
    f[2] = dot(dFoot, onFoot) - torque; f[3] = dot(dLegs, onLegs) + dot(dHip, onHip) + torque; f[4] = dot(dUpper, onUpper);
    [0, 1].forEach(function (n) {
      var row = 7 * (5 + n);
      m[row] = ARM_MASS * dArms[n].x; m[row + 1] = ARM_MASS * dArms[n].y; m[row + 3] = ARM_MASS * dot(dHip, dArms[n]);
      m[row + 4] = ARM_MASS * dot(dShoulders[n], dArms[n]); m[row + 5 + n] = ARM_I + ARM_MASS * ARM_AT * ARM_AT;
      f[4] += dot(dShoulders[n], onArms[n]); f[5 + n] = dot(dArms[n], onArms[n]);
    });

    JOINTS.forEach(function (joint, j) {
      var angle = q[joint.high] - q[joint.low] - (j ? Math.PI : 0), speed = v[joint.high] - v[joint.low], most = joint.strong * robot.power[j];
      var turn = joint.stiff * (clamp(robot.wish[j], LEAST[j], MOST[j]) * (j === 2 ? -1 : 1) - angle) - joint.damp * speed;
      if (Math.abs(turn) > most) spring(joint.low, joint.high, turn < 0 ? -most : most, 0, 0);
      else spring(joint.low, joint.high, turn - h * joint.stiff * speed, joint.stiff, joint.damp);
    });
    k = q[3] - q[2];
    if (Math.abs(k) >= ANKLE_STOP) spring(2, 3, 400 * ((k < 0 ? -ANKLE_STOP : ANKLE_STOP) - k) - (10 + h * 400) * (v[3] - v[2]), 400, 10);

    factor(m); forwards(m, f); backwards(m, f);
    for (k = 0; k < DOF; k++) f[k] = v[k] + h * f[k];
    return { m: m, speed: f, z: new Float64Array(DOF), hip: hip, shoulders: shoulders };
  }

  // The pushes of the floor on everything that touches it: two rows for each circle, upwards and sideways.
  function touchFloor(robot, moving, h) {
    var rows = [];
    CIRCLES.forEach(function (circle, k) {
      var link = circle[0], place = along(robot.q[link], circle[1], circle[2]), height = robot.q[1] + place.y - circle[3], point = { x: place.x, y: place.y - circle[3] };
      var shoulder = link > 4 && moving.shoulders[link - 5], want;
      function row(axis, missing) {
        var j = new Float64Array(DOF), i, one = { circle: k, at: 2 * k + axis, push: robot.push[2 * k + axis] };
        function turn(p) { return axis ? p.y : -p.x; }
        j[1 - axis] = 1;
        if (link >= 4) j[3] = turn(moving.hip);
        if (shoulder) j[4] = turn(shoulder);
        j[link] = turn(point);
        one.miss = missing(j) - times(j, moving.speed);
        forwards(moving.m, j);
        one.y = j;
        one.part = 1 / times(j, j);
        for (i = 0; i < DOF; i++) moving.z[i] += j[i] * one.push;
        rows.push(one);
      }
      if (link >= 4) height += moving.hip.y;
      if (shoulder) height += shoulder.y;
      if (height > 0.03) { robot.push[2 * k] = robot.push[2 * k + 1] = 0; return; }
      if (link > 2 && height <= 0.002) robot.fallen = true;
      row(0, function (j) {
        var speed = times(j, robot.v);
        if (height > 0) return -height / h;
        want = Math.min(1, 0.15 * Math.max(0, -height - 0.0005) / h);
        return speed < -0.4 ? Math.max(want, -BOUNCE * speed) : want;
      });
      row(1, function () { return 0; });
    });
    return rows;
  }

  // How hard the floor has to push, one row after the other, again and again.
  function solve(rows, moving) {
    var round, most, k, i, row, push, change;
    for (round = 0; round < 15; round++) {
      for (most = 0, k = 0; k < rows.length; k++) {
        row = rows[k];
        push = row.push + (row.miss - times(row.y, moving.z)) * row.part;
        push = k % 2 ? clamp(push, -FRICTION * rows[k - 1].push, FRICTION * rows[k - 1].push) : Math.max(0, push);
        change = push - row.push;
        row.push = push;
        most = Math.max(most, Math.abs(change));
        for (i = 0; i < DOF; i++) moving.z[i] += row.y[i] * change;
      }
      if (most < 1e-4) return;
    }
  }

  // One decision long.
  function physics(robot, torque) {
    var h = 1 / HZ / SUBSTEPS, step, i, moving, rows;
    for (step = 0; step < SUBSTEPS; step++) {
      moving = prepare(robot, torque, h);
      rows = touchFloor(robot, moving, h);
      solve(rows, moving);
      rows.forEach(function (row) { robot.push[row.at] = row.push; });
      backwards(moving.m, moving.z);
      for (i = 0; i < DOF; i++) {
        robot.v[i] = clamp(moving.speed[i] + moving.z[i], -40, 40);
        robot.q[i] += h * robot.v[i];
      }
    }
  }

  // What the network is told, as in Think: the robot's own angles and speeds, and the pose that it sees.
  function senses(robot, seen) {
    var q = robot.q, v = robot.v;
    return [4 * q[2], 4 * q[3], 2 * (q[4] - q[3]), q[5] - q[4] - Math.PI - 1, q[4] + Math.PI - q[6] - 1, v[2], v[3], 0.5 * (v[4] - v[3]), 0.2 * (v[5] - v[4]),
      0.2 * (v[4] - v[6]), 2 * seen[0], seen[1] - 1, seen[2] - 1].map(function (value) {
      return Math.fround(value + robot.noise * (Math.random() + Math.random() + Math.random() - 1.5) * 2);
    });
  }

  // One decision of one robot. Whoever has fallen lets go of the ankle and comes to rest; that no longer counts.
  function dance(robot, network, seen) {
    var wish;
    if (robot.fallen) {
      if (robot.fallenSteps++ < SETTLED) physics(robot, 0);
      return;
    }
    wish = network(senses(robot, seen));
    robot.wish = [wish[1], wish[2], wish[3]];
    physics(robot, ANKLE_MAX * clamp(wish[0], -1, 1));
  }

  // --- The picture ---

  function mixed(colour, light) { return 'rgb(' + colour.map(function (c) { return Math.round(c * light); }).join(',') + ')'; }

  // Where everything is: rows of robots from the back to the front, and the tiles of the floor. Far things are smaller and higher.
  function makeHall(width, height) {
    var isNarrow = width < 700, rows = isNarrow ? [4, 4, 4, 4, 4] : [7, 6, 7], widest = isNarrow ? 4.35 : 7;
    var near = width / (widest * 1.13), far = near * (isNarrow ? 0.7 : 0.72), low = height - (isNarrow ? 16 : 22), high = height * (isNarrow ? 0.6 : 0.74);
    var slope = (low - high) / (near - far), stage = far - (near - far) * 0.35, hall = { width: width, height: height, places: [], tiles: [] }, x, d;
    function floorY(scale) { return low + (scale - near) * slope; }
    // A place on the floor: metres to the side, and the distance in units of the front row's distance
    function onFloor(side, distance) { var scale = near / distance; return [width / 2 + side * scale, floorY(scale)]; }
    rows.forEach(function (count, r) {
      var scale = far + (near - far) * r / (rows.length - 1), n, side;
      for (n = 0; n < count; n++) {
        side = n - (count - 1) / 2 + (isNarrow ? (r % 2 ? 0.17 : -0.17) : 0);
        hall.places.push({ x: width / 2 + side * 1.13 * scale, y: floorY(scale), scale: scale });
      }
    });
    hall.wall = floorY(stage * 0.94);
    hall.stage = { x: width / 2, y: floorY(stage), scale: stage };
    for (d = 0; d < 9; d++) for (x = -9; x < 9; x++) {
      var from = 0.82 + d * 0.1, to = Math.min(near / stage / 0.94, from + 0.1);
      if (from < to) hall.tiles.push({ corners: [onFloor(0.8 * x, from), onFloor(0.8 * x + 0.8, from), onFloor(0.8 * x + 0.8, to), onFloor(0.8 * x, to)], number: 3 * x + 5 * d + 60 });
    }
    return hall;
  }

  function polygon(ctx, corners, colour) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    corners.forEach(function (corner) { ctx.lineTo(corner[0], corner[1]); });
    ctx.closePath();
    ctx.fill();
  }

  function disc(ctx, x, y, radius, colour) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fill();
  }

  function box(ctx, x, y, width, height, radius, colour) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.roundRect(x, y, width, height, radius);
    ctx.fill();
  }

  function line(ctx, points, width, colour) {
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    points.forEach(function (point) { ctx.lineTo(point[0], point[1]); });
    ctx.stroke();
  }

  // The hall with its tiles, beams and mirror ball. A tile glows on the beat and grows darker until the next one.
  function drawHall(ctx, hall, step, isOdd) {
    var width = hall.width, beat = Math.floor(step / BEAT), glow = 0.3 + 0.28 * Math.pow(1 - (step % BEAT) / BEAT, 2), seconds = step / HZ;
    var colours = isOdd ? ALARM : LIGHTS, ball = { x: width * 0.6, y: Math.min(30, hall.height * 0.06), r: Math.min(24, hall.height * 0.05) }, n, angle, reach, beam, sideways;
    ctx.fillStyle = '#140f24';
    ctx.fillRect(0, 0, width, hall.height);
    hall.tiles.forEach(function (tile) {
      polygon(ctx, tile.corners, mixed(colours[(tile.number + 2 * beat) % colours.length], glow * (0.55 + 0.45 * ((tile.number * 7 + beat) % 3) / 2)));
      line(ctx, tile.corners, 2, '#140f24');
    });
    ctx.globalCompositeOperation = 'lighter';
    for (n = 0; n < 4; n++) {
      angle = 0.45 * Math.sin(0.9 * seconds + 1.7 * n) + (1.5 - n) * 0.12;
      reach = hall.height * 1.05; sideways = width * (n + 0.5) / 4;
      beam = ctx.createLinearGradient(0, 0, 0, reach);
      beam.addColorStop(0, 'rgba(' + colours[n % colours.length] + ',0.34)');
      beam.addColorStop(1, 'rgba(' + colours[n % colours.length] + ',0)');
      polygon(ctx, [[sideways - 4, 0], [sideways + 4, 0], [sideways + reach * Math.tan(angle + 0.09), reach], [sideways + reach * Math.tan(angle - 0.09), reach]], beam);
    }
    for (n = 0; n < 46; n++) {
      angle = n * 2.4 + 0.25 * seconds;
      reach = hall.height * (0.12 + 0.88 * ((n * 0.618) % 1));
      disc(ctx, width / 2 + Math.sin(angle) * width * 0.55, reach, 2 + n % 3, 'rgba(255,255,255,0.16)');
    }
    ctx.globalCompositeOperation = 'source-over';
    line(ctx, [[ball.x, 0], [ball.x, ball.y]], 2, '#868e96');
    ctx.save();
    ctx.beginPath(); ctx.arc(ball.x, ball.y, ball.r, 0, 2 * Math.PI); ctx.clip();
    for (n = 0; n < 64; n++) {
      ctx.fillStyle = mixed([225, 235, 255], 0.35 + 0.65 * ((n * 5 + Math.floor(4 * seconds)) % 7) / 6);
      ctx.fillRect(ball.x - ball.r + (n % 8) * ball.r / 4, ball.y - ball.r + Math.floor(n / 8) * ball.r / 4, ball.r / 4 - 1, ball.r / 4 - 1);
    }
    ctx.restore();
  }

  // Draws in the frame of a link that starts at (x, y): sideways to the right, minus along.
  function onLink(ctx, x, y, angle, draw) {
    ctx.save();
    ctx.translate(x, -y);
    ctx.rotate(angle);
    draw();
    ctx.restore();
  }

  function inPlace(ctx, place, size, draw) {
    ctx.save();
    ctx.translate(place.x, place.y);
    ctx.scale(place.scale * size, place.scale * size);
    ctx.lineCap = ctx.lineJoin = 'round';
    draw();
    ctx.restore();
  }

  // The dancer on his stage, in the pose that the robots see. His feet stay where they are; the rest is the pose.
  function drawDancer(ctx, stage, pose) {
    var lean = -0.45 * pose[0], hip = along(lean, 0, 0.44), turn = lean + pose[0], shoulders = [-0.13, 0.13].map(function (u) { return along(turn, u, 0.33); });
    box(ctx, stage.x - 0.95 * stage.scale, stage.y - 0.5 * stage.scale, 1.9 * stage.scale, 0.56 * stage.scale, 5, '#3b2a63');
    box(ctx, stage.x - 0.95 * stage.scale, stage.y - 0.5 * stage.scale, 1.9 * stage.scale, 0.1 * stage.scale, 5, '#ffd43b');
    inPlace(ctx, { x: stage.x, y: stage.y - 0.5 * stage.scale, scale: stage.scale }, 1.75, function () {
      [-1, 1].forEach(function (side) {
        polygon(ctx, [[hip.x + side * 0.01, -hip.y], [hip.x + side * 0.1, -hip.y], [side * 0.19, -0.03], [side * 0.06, -0.03]], '#f1f3f5');
        box(ctx, side * 0.125 - 0.075, -0.045, 0.15, 0.045, 0.02, '#e64980');
      });
      onLink(ctx, hip.x, hip.y, turn, function () {
        polygon(ctx, [[-0.1, 0.03], [0.1, 0.03], [0.16, -0.36], [-0.16, -0.36]], '#ffffff');
        polygon(ctx, [[-0.06, -0.37], [0.06, -0.37], [0, -0.16]], '#e64980');
        box(ctx, -0.035, -0.45, 0.07, 0.1, 0.02, '#8d5a3b');
        disc(ctx, 0, -0.57, 0.155, '#2b1a12');
        disc(ctx, 0, -0.53, 0.09, '#a9714b');
        box(ctx, -0.085, -0.565, 0.075, 0.045, 0.015, '#ffd43b');
        box(ctx, 0.01, -0.565, 0.075, 0.045, 0.015, '#ffd43b');
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 0.014;
        ctx.beginPath(); ctx.arc(0, -0.495, 0.035, 0.2, Math.PI - 0.2); ctx.stroke();
      });
      shoulders.forEach(function (shoulder, n) {
        onLink(ctx, hip.x + shoulder.x, hip.y + shoulder.y, turn + Math.PI + (n ? -pose[2] : pose[1]), function () {
          line(ctx, [[0, 0], [0, -0.34]], 0.085, '#dee2e6');
          disc(ctx, 0, -0.4, 0.045, '#a9714b');
        });
      });
    });
  }

  // Lamps for eyes and a mouth: happy, startled while it loses its balance, dizzy on the floor.
  function drawFace(ctx, robot, look, step) {
    var isDizzy = robot.fallen && robot.fallenSteps > 50, isStartled = robot.fallen || Math.abs(robot.q[2]) > 0.05 || Math.abs(robot.q[3]) > 0.25;
    ctx.lineCap = 'round';
    box(ctx, -0.125, -0.67, 0.25, 0.17, 0.05, '#10131a');
    if (look === 'blind') {
      box(ctx, -0.155, -0.645, 0.31, 0.075, 0.02, '#ff4d6d');
      polygon(ctx, [[0.15, -0.61], [0.25, -0.66], [0.23, -0.59]], '#ff4d6d');
      polygon(ctx, [[0.15, -0.61], [0.24, -0.55], [0.18, -0.54]], '#c9184a');
    } else [-0.06, 0.06].forEach(function (x) {
      if (isDizzy) {
        line(ctx, [[x - 0.025, -0.63], [x + 0.025, -0.58]], 0.016, '#ffe066');
        line(ctx, [[x + 0.025, -0.63], [x - 0.025, -0.58]], 0.016, '#ffe066');
        return;
      }
      disc(ctx, x, -0.605, isStartled ? 0.08 : 0.065, 'rgba(255,240,150,0.28)');
      disc(ctx, x, -0.605, isStartled ? 0.05 : 0.036, '#fff3a6');
      disc(ctx, x, -0.605, 0.014, '#10131a');
    });
    if (look === 'practised') box(ctx, -0.145, -0.71, 0.29, 0.05, 0.01, '#ff922b');
    if (isStartled && !isDizzy) disc(ctx, 0, -0.528, 0.024, '#ff8787');
    else {
      ctx.strokeStyle = '#ffe066'; ctx.lineWidth = 0.013;
      ctx.beginPath();
      if (isDizzy) ctx.arc(0, -0.505, 0.03, Math.PI + 0.3, -0.3); else ctx.arc(0, -0.555, 0.035, 0.4, Math.PI - 0.4);
      ctx.stroke();
    }
    if (isDizzy) [0, 1, 2].forEach(function (n) {
      var angle = step / 9 + 2.1 * n;
      disc(ctx, 0.17 * Math.cos(angle), -0.76 + 0.04 * Math.sin(angle), 0.02, '#ffd43b');
    });
  }

  function drawRobot(ctx, robot, place, colour, look, step) {
    var q = robot.q, hip = along(q[3], 0, LEGS), glow = 1 - (step % BEAT) / BEAT;
    ctx.fillStyle = 'rgba(0,0,0,0.45)';
    ctx.beginPath();
    ctx.ellipse(place.x + (q[0] + along(q[4], 0, 0.3).x + hip.x) * place.scale * 0.7, place.y + 1, place.scale * (0.24 + 0.3 * Math.abs(Math.sin(q[4]))), place.scale * 0.06, 0, 0, 2 * Math.PI);
    ctx.fill();
    inPlace(ctx, place, 1, function () {
      ctx.translate(q[0], -q[1]);
      onLink(ctx, 0, 0, q[2], function () { box(ctx, -0.13, 0, 0.26, ANKLE, 0.02, '#495057'); box(ctx, -0.1, -0.02, 0.2, 0.05, 0.02, colour); });
      onLink(ctx, 0, 0, q[3], function () {
        [-0.055, 0.055].forEach(function (x) {
          line(ctx, [[x, 0], [x, -LEGS]], 0.055, '#adb5bd');
          disc(ctx, x, -0.2, 0.038, colour);
        });
      });
      ctx.translate(hip.x, -hip.y);
      onLink(ctx, 0, 0, q[4], function () {
        ctx.lineCap = 'butt';
        box(ctx, -0.03, -0.47, 0.06, 0.1, 0, '#868e96');
        box(ctx, -0.12, -0.06, 0.24, 0.11, 0.03, '#868e96');
        box(ctx, -0.17, -0.41, 0.34, 0.35, 0.06, colour);
        box(ctx, -0.1, -0.34, 0.2, 0.17, 0.03, 'rgba(16,19,26,0.8)');
        [0, 1, 2].forEach(function (n) {
          var bar = robot.fallen ? 0.012 : 0.02 + 0.1 * glow * (0.5 + 0.5 * Math.sin(n * 2.2 + Math.floor(step / BEAT)));
          box(ctx, -0.075 + 0.055 * n, -0.19 - bar, 0.04, bar, 0, '#8ce99a');
        });
        line(ctx, [[0, -0.7], [0, -0.79]], 0.014, '#ced4da');
        disc(ctx, 0, -0.8, 0.024, robot.fallen ? '#ff6b6b' : '#8ce99a');
        box(ctx, -0.15, -0.72, 0.3, 0.27, 0.07, '#dee2e6');
        drawFace(ctx, robot, look, step);
      });
      [5, 6].forEach(function (link) {
        var shoulder = along(q[4], link === 5 ? -SHOULDER_OUT : SHOULDER_OUT, SHOULDER_UP);
        onLink(ctx, shoulder.x, shoulder.y, q[link], function () {
          line(ctx, [[0, 0], [0, -ARM + 0.05]], 0.05, '#ced4da');
          disc(ctx, 0, 0, 0.05, colour);
          disc(ctx, 0, -ARM, HAND_R, colour);
          disc(ctx, 0, -ARM, HAND_R * 0.55, 'rgba(255,255,255,0.35)');
        });
      });
    });
  }

  // The word and the bolts that fly off when a robot hits the floor.
  function drawClatter(ctx, robot, place, number) {
    var age = robot.fallenSteps / HZ, x = place.x + place.scale * (robot.q[0] + 0.5 * Math.sin(robot.q[4])), n, angle;
    if (!robot.fallen || age > 0.9) return;
    ctx.save();
    ctx.globalAlpha = Math.min(1, 3 * (0.9 - age));
    for (n = 0; n < 7; n++) {
      angle = 0.35 + n * 0.41;
      disc(ctx, x + place.scale * 1.1 * age * Math.cos(angle), place.y - place.scale * (0.1 + 2.2 * age * Math.sin(angle) - 2.6 * age * age), place.scale * 0.025, n % 2 ? '#ffd43b' : '#ced4da');
    }
    ctx.font = '900 ' + Math.round(place.scale * 0.2 * Math.min(1, 0.5 + 6 * age)) + 'px system-ui,sans-serif';
    ctx.textAlign = 'center';
    ctx.lineWidth = 4; ctx.lineJoin = 'round'; ctx.strokeStyle = '#140f24'; ctx.fillStyle = '#ffd43b';
    ctx.strokeText(CLATTER[number % CLATTER.length], x, place.y - place.scale * (0.55 + 0.4 * age));
    ctx.fillText(CLATTER[number % CLATTER.length], x, place.y - place.scale * (0.55 + 0.4 * age));
    ctx.restore();
  }

  // The small dancer of a pose in the row of eight.
  function drawPose(figure, pose) {
    var turn = pose[0], arms = [[-0.12, Math.PI + pose[1]], [0.12, Math.PI - pose[2]]], neck = along(turn, 0, 0.36), head = along(turn, 0, 0.52), path = 'M-.09 0L0-.36L.09 0M0-.36L' + neck.x + ' ' + (-0.36 - neck.y);
    arms.forEach(function (arm) {
      var shoulder = along(turn, arm[0], 0.32), hand = along(turn + arm[1], 0, 0.36);
      path += 'M' + neck.x * 0.9 + ' ' + (-0.36 - neck.y * 0.9) + 'L' + shoulder.x + ' ' + (-0.36 - shoulder.y) + 'L' + (shoulder.x + hand.x) + ' ' + (-0.36 - shoulder.y - hand.y);
    });
    figure.body.setAttribute('d', path);
    figure.head.setAttribute('cx', head.x);
    figure.head.setAttribute('cy', -0.36 - head.y);
  }

  // --- The page ---

  // The tests of the program, in the order of TTest in dancepage.pas
  var RANDOM_DANCES = 0, PLAIN = 1, ODD = 3, BLINDFOLDED = 4, PRACTISED = 5;

  function show(root, data) {
    var networks = [exampleNet.load(data.network), exampleNet.load(data.network), exampleNet.load(data.practised)], looks = ['', 'blind', 'practised'];
    var page = examplePage, dances = [data.groove, data.odd, randomDance()], chosen = 0, kind = 0, isEdited = false, robots, step, seconds, wait = 0;
    var scenes, scene = 0, player, bar, danceButtons, kindButtons, canvas, ctx, hall, number, test, title, texts, next, again, below, beats;

    function order() { return chosen === 1 ? [data.groove, data.odd, data.groove] : [dances[chosen]]; }
    function isOver() { return step >= (scenes[scene].steps || SHOW_STEPS); }
    function isMoving() { return player.isPlaying() && !isOver(); }
    function standing() { return robots.filter(function (robot) { return !robot.fallen; }).length; }
    function begin() {
      robots = Array.from({ length: ROBOTS }, function () { return newRobot(UNLIKE); });
      step = seconds = wait = 0;
    }
    function advance(passed) {
      if (wait > 0) { wait -= passed; return; }
      for (seconds += passed; seconds >= 1 / HZ && !isOver(); seconds -= 1 / HZ) decide();
    }
    function decide() {
      var seen;
      step++;
      seen = kind === 1 ? REST : leader(order(), step);
      robots.forEach(function (robot) { dance(robot, networks[kind], seen); });
    }

    // The beat whose pose the dancer has or is about to reach, counted from the start; -1 before the first one
    function beatNow() { return Math.floor((step - HALFWAY) / BEAT); }
    function danceNow() {
      var dances = order();
      return isOver() && chosen === 1 ? data.odd : dances[clamp(Math.floor(beatNow() / BEATS), 0, dances.length - 1)];
    }
    function isOddPose(dance, n) { return dance === data.odd && data.odd[n].some(function (value, j) { return Math.abs(value - data.groove[n][j]) > 0.02; }); }
    function isOddNow() { return !isOver() && beatNow() >= 0 && isOddPose(danceNow(), beatNow() % BEATS); }

    function testText(number) { return 'In a test, ' + data.tests[number].fell + ' of ' + data.tested + ' other robots fell in this dance.'; }
    function fallenText() {
      var fallen = ROBOTS - standing();
      return fallen === ROBOTS ? 'All ' + ROBOTS + ' fell.' : fallen ? fallen + ' of ' + ROBOTS + ' fell.' : 'All ' + ROBOTS + ' still stand.';
    }
    function oddText() {
      var round = Math.floor(beatNow() / BEATS);
      return round < 1 ? 'First once the plain dance. Then come the three odd poses, marked orange.' : round > 1 ? 'The plain dance again. ' + fallenText() :
        isOddNow() ? 'Now the odd move!' : 'Watch the last three poses.';
    }
    // What the visitor's own choice shows.
    function choiceText() {
      var counted = [[PLAIN, ODD, RANDOM_DANCES], [null, BLINDFOLDED, null], [null, PRACTISED, null]][kind][chosen];
      if (isOver()) return fallenText() + (counted === null || chosen === 2 ? '' : ' ' + testText(counted));
      if (kind === 1) return 'They do not see the dancer, so they stand still.';
      return chosen === 1 ? oddText() : chosen === 0 ? 'The plain dance, again and again.' : isEdited ? 'Your own dance. Can you make them fall?' : 'A dance made up just now.';
    }

    function always(lines) { return function () { return lines; }; }
    // The steps of the story. After a bad practice, or without an odd move that works, there is less to tell.
    function makeScenes() {
      var plain = { title: 'First a plain dance', dance: 0, robots: 0, steps: 480, next: 'Now with one odd move',
        text: always([(data.hasLearned ? 'The robots have learned to copy the dancer. ' : '') + 'This dance has eight poses, again and again.']),
        results: function () { return [fallenText() + ' ' + testText(PLAIN), data.hasLearned ? 'Now the dancer wants to make them fall, without touching them.' : data.follows]; } };
      var odd = { title: 'The same dance with one odd move', dance: 1, robots: 0, next: 'Blindfold the robots', text: function () { return [oddText()]; },
        results: function () { return [fallenText() + ' Nobody touched them. ' + testText(ODD), data.moveWorks ?
          'A computer tried ' + data.dancesTried + ' dances to find this move. It is no wilder than an ordinary dance. So why do they fall?' : data.follows]; } };
      var blind = { title: 'The same odd move, but the robots are blindfolded', dance: 1, robots: 1, next: 'Let them practise it',
        text: always(['They do not see the dancer, so they stand still.']),
        results: function () { return [fallenText() + ' ' + testText(BLINDFOLDED), data.blindfoldProtects ?
          'They stood still, for they did not see the dancer. So robots fall only when they copy the move. Is it too hard for their bodies?' : 'Is the move too hard for their bodies?']; } };
      var practised = { title: 'The robots with the orange headband have practised the odd move', dance: 1, robots: 2, next: 'Make a dance of your own',
        text: function () { return ['They have the same bodies as before, and they see the dancer.', oddText()]; },
        results: function () { return [fallenText() + ' ' + testText(PRACTISED), data.practiceProtects ?
          'So the move is not too hard for their bodies. The first robots had just never practised it.' : 'This time the practice did not help much.']; } };
      var own = { title: 'Your turn: can you make them fall?', dance: 0, robots: 0, isFree: true, next: 'Show the big test',
        text: function () { return ['Tap on a pose to change it. Above the picture you choose the dance and the robots.', choiceText()]; } };
      var result = { title: 'What follows', isTest: true, next: 'From the beginning', text: always([data.follows]) };
      if (!data.hasLearned) plain.next = own.title;
      if (!data.moveWorks) odd.next = practised.next;
      return !data.hasLearned ? [plain, own, result] : data.moveWorks ? [plain, odd, blind, practised, own, result] : [plain, odd, own, result];
    }
    function goTo(n) {
      scene = n;
      if (scenes[n].isTest) { player.pause(); return; }
      chosen = scenes[n].dance;
      kind = scenes[n].robots;
      begin();
      if (scenes[n].isFree && page.prefersStillness()) player.pause(); else player.play();
    }
    function goOn() {
      var current = scenes[scene];
      if (current.isFree || current.isTest || isOver()) goTo((scene + 1) % scenes.length);
      else if (!player.isPlaying()) player.play();
      else { while (!isOver()) decide(); player.draw(); }
    }
    function drawStory() {
      var current = scenes[scene], isStory = !current.isFree && !current.isTest, lines = isStory && isOver() ? current.results() : current.text();
      setText(title, current.title);
      texts.forEach(function (line, n) { setText(line, lines[n] || ''); });
      setText(next, !isStory || isOver() ? current.next : isMoving() ? 'Skip' : 'Let them dance');
      again.hidden = !isStory || !isOver();
      bar.hidden = !current.isFree;
      test.hidden = !current.isTest;
      number.parentNode.hidden = !!current.isTest;
      beats.forEach(function (beat) { beat.button.disabled = !current.isFree; });
    }

    function drawScene() {
      var ratio = Math.min(2, window.devicePixelRatio || 1), width = canvas.clientWidth || 1200, height = canvas.clientHeight || 500;
      if (!hall || hall.width !== width || hall.height !== height) {
        hall = makeHall(width, height);
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      drawHall(ctx, hall, step, isOddNow());
      drawDancer(ctx, hall.stage, step ? leader(order(), step) : REST);
      robots.forEach(function (robot, n) { drawRobot(ctx, robot, hall.places[n], PAINT[(3 * n + Math.floor(n / 8)) % PAINT.length], looks[kind], step); });
      robots.forEach(function (robot, n) { drawClatter(ctx, robot, hall.places[n], n); });
    }
    function drawBeats() {
      var dance = danceNow(), now = step && !isOver() ? beatNow() % BEATS : -1;
      beats.forEach(function (beat, n) {
        var isOdd = isOddPose(dance, n);
        beat.button.classList.toggle('dance-now', n === now);
        beat.button.classList.toggle('dance-odd', isOdd);
        if (beat.pose !== dance[n]) { beat.pose = dance[n]; drawPose(beat, beat.pose); beat.button.setAttribute('aria-label', 'Pose ' + (n + 1) + poseName(beat.pose) + '. Change it'); }
      });
    }
    function poseName(pose) {
      var known = POSES.find(function (one) { return one.pose === pose; });
      return known ? ', ' + known.name : '';
    }
    function draw() {
      drawScene();
      drawBeats();
      setText(number, standing());
      drawStory();
      page.press(danceButtons, chosen);
      page.press(kindButtons, kind);
      setText(danceButtons[2], isEdited ? 'My dance' : 'New dance');
    }

    // After every choice the robots stand up again. With reduced motion only Play lets them dance.
    function startAgain() {
      begin();
      if (page.prefersStillness()) player.draw(); else player.play();
    }
    function changePose(n) {
      var dance = danceNow().slice(), at = POSES.findIndex(function (one) { return one.pose === dance[n]; });
      dance[n] = POSES[(at + 1) % POSES.length].pose;
      dances[2] = dance;
      chosen = 2;
      isEdited = true;
      startAgain();
      wait = READY_SECONDS;
    }
    function addBeats(parent) {
      var row = html(parent, 'div', 'dance-beats');
      row.setAttribute('role', 'group');
      row.setAttribute('aria-label', 'The eight poses of the dance');
      beats = data.groove.map(function (pose, n) {
        var button = html(row, 'button'), picture = svg(button, 'svg', { viewBox: '-.62 -1.12 1.24 1.16', 'aria-hidden': 'true' });
        html(button, 'span', '', String(n + 1));
        button.onclick = function () { changePose(n); };
        return { button: button, body: svg(picture, 'path', {}), head: svg(picture, 'circle', { r: 0.1 }) };
      });
    }

    function addTest(parent) {
      var table;
      test = html(parent, 'section', 'dance-test');
      html(test, 'h2', '', 'The test');
      html(test, 'p', '', data.tested + ' robots dance for 16 seconds, each alone on its floor. This is how many fall:');
      table = html(test, 'table');
      data.tests.forEach(function (one) {
        var row = html(table, 'tr');
        html(row, 'th', '', one.name).scope = 'row';
        html(row, 'td', '', one.fell + ' of ' + data.tested);
      });
    }
    function addStory(parent) {
      var story = html(parent, 'section', 'dance-story'), words = html(story, 'div'), actions = html(story, 'div');
      words.setAttribute('aria-live', 'polite');
      title = html(words, 'h2');
      texts = [html(words, 'p'), html(words, 'p')];
      next = html(actions, 'button', 'page-next page-next-fixed');
      next.onclick = goOn;
      again = html(actions, 'button', 'dance-again', '↺ Once more');
      again.onclick = function () { goTo(scene); };
    }

    scenes = makeScenes();
    page.heading(root, data.title, data.problem, 'The dancer in the white suit shows the moves, and 20 robots copy them.');
    player = page.endlessPlayer(root, { advance: advance, draw: draw, isOver: isOver, restart: begin });
    bar = root.querySelector('.page-bar');
    danceButtons = page.buttons(bar, 'Dance', ['Plain dance', 'Odd move', 'New dance'], function (n) {
      if (n === 2 && (chosen === 2 || !isEdited)) { dances[2] = randomDance(); isEdited = false; }     // coming back to one's own dance keeps it
      chosen = n;
      startAgain();
    });
    danceButtons[1].classList.add('dance-danger');
    kindButtons = page.buttons(bar, 'Robots', ['Watching', 'Blindfolded', 'Practised'], function (n) { kind = n; startAgain(); });
    player.panels.className = 'dance-floor';
    canvas = html(player.panels, 'canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Twenty robots on a disco floor copy a dancer in a white suit.');
    ctx = canvas.getContext('2d');
    number = html(html(player.panels, 'p', 'dance-number'), 'b');
    number.parentNode.append(' of ' + ROBOTS + ' still stand');
    addTest(player.panels);
    below = html(root, 'div', 'dance-below');
    addBeats(below);
    addStory(below);
    page.reference(root, ['The idea is from the paper ', ['Adversarial Policies: Attacking Deep Reinforcement Learning', 'https://arxiv.org/abs/1905.10615'],
      ' (Gleave and others, 2020). There an opponent wins by odd movements alone, and a victim that cannot see it does better.']);
    begin();
    addEventListener('resize', function () { player.draw(); });
    player.draw();
  }

  return { show: show };
}());
