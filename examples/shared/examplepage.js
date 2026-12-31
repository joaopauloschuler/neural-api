// The parts that the pages of the examples share. README.md lists them; examplepage.css has the styles.
var examplePage = (function () {
  'use strict';
  var SVG = 'http://www.w3.org/2000/svg';

  function svg(parent, name, attributes) {
    var e = document.createElementNS(SVG, name), key;
    for (key in attributes) e.setAttribute(key, attributes[key]);
    parent.appendChild(e);
    return e;
  }

  function html(parent, name, className, text) {
    var e = document.createElement(name);
    if (className) e.className = className;
    if (text) e.textContent = text;
    parent.appendChild(e);
    return e;
  }

  // Leaves an unchanged text alone, so that a screen reader does not announce it at every frame.
  function setText(e, text) {
    if (e.textContent !== String(text)) e.textContent = text;
  }

  function secondsText(seconds) { return (Math.round(seconds * 10 + 1e-6) / 10).toFixed(1) + ' s'; }

  // The Uint8Array that JsonBytes of examplepage.pas wrote as text.
  function bytes(text) { return Uint8Array.from(atob(text), function (c) { return c.charCodeAt(0); }); }

  // An address for the picture that JsonPicture of examplepicture.pas wrote as text.
  function picture(text) { return URL.createObjectURL(new Blob([bytes(text)], { type: 'image/png' })); }

  // The Float32Array that JsonSingles of examplepage.pas wrote as text.
  function singles(text) { return new Float32Array(bytes(text).buffer); }

  // With the optional text more, intro states the problem in larger letters, and more follows below it.
  function heading(root, title, intro, more) {
    root.classList.add('page-view');
    html(root, 'h1', '', title);
    if (more) html(root, 'p', 'page-problem', intro);
    html(root, 'p', 'page-intro', more || intro);
  }

  // A box with a title and one line of explanation. Its colour is var(--own) in the styles of everything inside it.
  function panel(parent, colour, title, rule) {
    var box = html(parent, 'section', 'page-panel');
    box.style.setProperty('--own', colour);
    html(box, 'h2', '', title);
    html(box, 'p', 'page-rule', rule);
    return box;
  }

  // A named group of buttons, one for each label. A click calls choose(number of the button).
  function buttons(parent, name, labels, choose) {
    var box = html(parent, 'div');
    box.setAttribute('role', 'group');
    box.setAttribute('aria-label', name);
    html(box, 'span', 'page-name', name);
    return labels.map(function (label, n) {
      var button = html(box, 'button', '', label);
      button.onclick = function () { choose(n); };
      return button;
    });
  }

  // Big buttons, one below the other, with a name, one line of explanation and a result each.
  // choices: { name, rule, colour, result }. Returns the buttons and the elements of the results.
  function cards(parent, name, choices, choose) {
    var group = buttons(html(parent, 'div', 'page-cards'), name, choices.map(function () { return ''; }), choose);
    return { buttons: group, results: group.map(function (button, n) {
      var choice = choices[n], words;
      button.style.setProperty('--own', choice.colour);
      html(button, 'i');
      words = html(button, 'span');
      html(words, 'b', '', choice.name);
      html(words, 'small', '', choice.rule);
      return html(button, 'strong', '', choice.result);
    }) };
  }

  // Shows button number chosen of a group as the pressed one.
  function press(group, chosen) {
    group.forEach(function (button, n) { button.setAttribute('aria-pressed', n === chosen); });
  }

  // The line for the lesson. A screen reader announces it when setText changes it.
  function lesson(root) {
    var e = html(root, 'p', 'page-lesson');
    e.setAttribute('aria-live', 'polite');
    return e;
  }

  // parts: texts, and links as [text, address].
  function reference(root, parts) {
    var box = html(root, 'p', 'page-reference');
    parts.forEach(function (part) {
      if (Array.isArray(part)) html(box, 'a', '', part[0]).href = part[1];
      else box.append(part);
    });
  }

  function prefersStillness() { return matchMedia('(prefers-reduced-motion: reduce)').matches; }

  // Calls step(seconds since the last frame) at every frame while isRunning() is true. Returns the function that wakes it up.
  function frameLoop(isRunning, step) {
    var before = null, isScheduled = false;
    function tick(now) {
      var passed = before === null ? 0 : Math.min(0.1, (now - before) / 1000);
      isScheduled = false;
      if (!isRunning()) return;
      before = now;
      step(passed);
    }
    return function () {
      if (!isRunning()) before = null;
      else if (!isScheduled) {
        isScheduled = true;
        requestAnimationFrame(tick);
      }
    };
  }

  function playButton(bar) { return html(html(bar, 'div'), 'button', 'page-play'); }
  function playText(isOver, isPlaying) { return isOver ? '↺ Play again' : isPlaying ? '❚❚ Pause' : '▶ Play'; }
  function speedGroup(bar, speeds, choose, names) {
    return buttons(bar, 'Speed', names || speeds.map(function (value) { return value + '×'; }), function (n) { choose(speeds[n]); });
  }

  // Plays recorded stages one after the other: adds the buttons, the empty element panels and the clock to root.
  // README.md explains the options. The caller fills panels, adds what draw needs, and then calls start().
  function player(root, options) {
    // People who prefer reduced motion see results at once; only the Play button starts movement.
    var isStill = prefersStillness(), stage = 0, seconds = 0, speed = options.speed, waited = 0, isPlaying = false;
    var arrowSeconds = options.arrowSeconds || 1, bar, play, stageButtons, speedButtons, panels, foot, slider, clock;
    var wake = frameLoop(function () { return isPlaying && !isAtEnd(); }, advance);

    function clockText() { return options.clockText ? options.clockText(stage, seconds) : secondsText(seconds); }
    function stageSeconds() { return options.seconds(stage); }
    function isAtEnd() { return stage === options.stages.length - 1 && seconds >= stageSeconds(); }
    function goTo(n, isStarting) {
      stage = n;
      seconds = isStarting ? 0 : stageSeconds();
      waited = 0;
      isPlaying = isStarting;
      draw();
    }
    function goToSeconds(value) {
      seconds = Math.max(0, Math.min(stageSeconds(), value));
      waited = 0;
      isPlaying = false;
      draw();
    }
    function draw() {
      options.draw(stage, seconds, isAtEnd());
      press(stageButtons, stage);
      press(speedButtons, options.speeds.indexOf(speed));
      slider.max = stageSeconds();
      slider.value = seconds;
      slider.setAttribute('aria-valuetext', clockText());
      setText(clock, clockText());
      setText(play, playText(isAtEnd(), isPlaying));
      wake();
    }
    function advance(passed) {
      if (seconds < stageSeconds()) seconds = Math.min(stageSeconds(), seconds + passed * speed);
      else if ((waited += passed) > 1.2) { stage++; seconds = 0; waited = 0; }
      draw();
    }
    function start() {
      if (isStill) goTo(options.stages.length - 1, false); else goTo(0, true);
    }

    bar = html(root, 'div', 'page-bar');
    play = playButton(bar);
    stageButtons = buttons(bar, options.stagesName, options.stages, function (n) { goTo(n, !isStill); });
    speedButtons = speedGroup(bar, options.speeds, function (value) { speed = value; draw(); });
    panels = html(root, 'div', 'page-panels');
    foot = html(root, 'div', 'page-clock');
    html(foot, 'span', '', options.clockName);
    slider = html(foot, 'input');
    slider.type = 'range';
    slider.min = 0;
    slider.step = arrowSeconds / 20;
    slider.setAttribute('aria-label', options.clockName);
    clock = html(foot, 'span');
    play.onclick = function () {
      if (isAtEnd()) goTo(0, true);
      else { isPlaying = !isPlaying; draw(); }
    };
    slider.oninput = function () {
      var isLastStep = stageSeconds() - slider.value < slider.step;     // the length is rarely a whole number of steps
      goToSeconds(isLastStep ? stageSeconds() : +slider.value);
    };
    slider.onkeydown = function (event) {
      var step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
      if (step) { event.preventDefault(); goToSeconds(seconds + step * arrowSeconds); }
    };
    return { panels: panels, start: start };
  }

  // Runs a simulation that has no end: adds Play, Pause, the speed and the empty element panels to root.
  // README.md explains the options. The caller fills panels and then calls draw(), which also starts the movement.
  function endlessPlayer(root, options) {
    var isPlaying = !prefersStillness(), speed = options.speed || 1, bar, play, speedButtons;
    var wake = frameLoop(function () { return isPlaying && !isOver(); }, function (passed) { options.advance(passed * speed, passed); draw(); });

    function isOver() { return !!options.isOver && options.isOver(); }
    function setSpeed(value) { speed = value; draw(); }
    function draw() {
      options.draw();
      if (options.speeds) press(speedButtons, options.speeds.indexOf(speed));
      setText(play, playText(isOver(), isPlaying));
      wake();
    }

    bar = html(root, 'div', 'page-bar');
    play = playButton(bar);
    if (options.speeds) speedButtons = speedGroup(bar, options.speeds, setSpeed, options.speedNames);
    play.onclick = function () {
      if (isOver()) { options.restart(); isPlaying = true; } else isPlaying = !isPlaying;
      draw();
    };
    return { panels: html(root, 'div', 'page-panels'), draw: draw, setSpeed: setSpeed, isPlaying: function () { return isPlaying; },
      play: function () { isPlaying = true; draw(); }, pause: function () { isPlaying = false; draw(); } };
  }

  return { html: html, svg: svg, setText: setText, secondsText: secondsText, bytes: bytes, picture: picture, singles: singles, heading: heading, panel: panel,
    buttons: buttons, cards: cards, press: press, lesson: lesson, reference: reference, player: player, endlessPlayer: endlessPlayer, frameLoop: frameLoop,
    prefersStillness: prefersStillness };
}());
