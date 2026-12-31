// A card table with three cards, a few candies and a robot that may bluff: bluffView.show(element, data) is the only entry.
// The visitor reads the rules, sees two example hands, learns how often the robot bluffs and why, and then plays against it.
// data is what SelfPlayBluffing.lpr writes. The network sees six situations, so its six outputs replace its weights here.
var bluffView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var ROBOT = 0, GUEST = 1;                                               // the two sides; the guest is the visitor or, in the examples, the other player
  var BETTOR = 0, PAYER = 1;                                              // the two seats, as in the program
  var RULES = 0, GOOD_CARD = 1, WORST_CARD = 2, HOW_OFTEN = 3, PLAY = 4;  // the steps of the story
  var DEAL = 0.8, THINK = 0.8, THINK_LONGER = 0.7, EXAMPLE_THINK = 2.4, MOVE = 0.7, TURN = 0.7;     // seconds
  var COLOURS = ['#e76624', '#338ced', '#00a888'], BEST = [1 / 3, 0, 1], DOTS = 18;

  // ---- the game: one hand after the other. chances[seat][card - 1]: how often the robot puts a candy in.
  function makeGame(chances) {
    var game = { account: { candies: 0, hands: 0, squares: 0 }, seen: [[], [], []] }, waits = null;

    // The robot gets its own card and nothing else, like in the program.
    function robotPuts(seat, card) { return Math.random() < chances[seat][card - 1]; }
    function later(seconds, action) { waits = { seconds: seconds, action: action }; }
    // won: candies that the guest wins, minus those that he loses.
    function layCards(cards, bettor, example) {
      game.hand = { cards: cards, bettor: bettor, example: example, isExample: !!example, bet: null, pay: null, thinks: null, isAsking: false, isDealt: false,
        isOpen: false, won: null };
    }

    function ask() {
      var hand = game.hand, seat = hand.bet === null ? BETTOR : PAYER, side = seat === BETTOR ? hand.bettor : 1 - hand.bettor;
      hand.isDealt = true;
      if (side === GUEST && !hand.isExample) { hand.isAsking = true; return; }
      hand.thinks = side;
      later(hand.isExample ? EXAMPLE_THINK : THINK + THINK_LONGER * Math.random(), function () {
        put(hand.isExample ? seat === BETTOR && hand.example.isBet : robotPuts(seat, hand.cards[side]));
      });
    }
    function put(isPut) {
      var hand = game.hand, isFirst = hand.bet === null;
      hand.thinks = null;
      hand.isAsking = false;
      if (isFirst) hand.bet = isPut; else hand.pay = isPut;
      later(MOVE, isFirst && isPut ? ask : open);
    }
    function open() {
      game.hand.isOpen = true;
      later(TURN, settle);
    }
    function settle() {
      var hand = game.hand, account = game.account;
      hand.won = guestWins(hand);
      if (hand.isExample) return;
      account.candies += hand.won;
      account.squares += hand.won * hand.won;
      account.hands++;
      if (hand.bettor === ROBOT) game.seen[hand.cards[ROBOT] - 1].push(hand.bet);
    }

    game.choose = function (isPut) { if (game.hand.isAsking) put(isPut); };
    // The page chooses the cards of an example, and the other player always gives up the 2.
    game.showExample = function (card, isBet) {
      layCards([card, 2], ROBOT, { isBet: isBet });
      later(DEAL, ask);
    };
    // A hand with the visitor: the cards are drawn by lot, and the two sides take turns to bet.
    game.dealHand = function () {
      var deck = [1, 2, 3];
      function draw() { return deck.splice(Math.floor(Math.random() * deck.length), 1)[0]; }
      layCards([draw(), draw()], game.hand.isExample ? ROBOT : 1 - game.hand.bettor);
      later(DEAL, ask);
    };
    game.advance = function (seconds) {
      var action;
      if (waits && (waits.seconds -= seconds) <= 0) {
        action = waits.action;
        waits = null;
        action();
      }
    };
    layCards([3, 2], ROBOT, { isBet: false });      // face down on the table while the visitor reads the rules
    return game;
  }

  function guestWins(hand) {
    if (hand.bet && !hand.pay) return hand.bettor === GUEST ? 1 : -1;
    return (hand.cards[GUEST] > hand.cards[ROBOT] ? 1 : -1) * (hand.pay ? 2 : 1);
  }

  // ---- the picture
  function makeCard(parent, size) {
    var card = svg(parent, 'g', {}), front, back, number, pips;
    back = svg(card, 'g', {});
    svg(back, 'rect', { x: -30, y: -42, width: 60, height: 84, rx: 7, fill: '#31487e', stroke: '#fffdf5', 'stroke-width': 4 });
    svg(back, 'path', { d: 'M0 -30L20 0L0 30L-20 0ZM0 -15L10 0L0 15L-10 0Z', fill: 'none', stroke: '#9db4ea', 'stroke-width': 3 });
    front = svg(card, 'g', {});
    svg(front, 'rect', { x: -30, y: -42, width: 60, height: 84, rx: 7, fill: '#fffdf5', stroke: '#c9c2ac', 'stroke-width': 1.5 });
    number = svg(front, 'text', { y: 13, 'font-size': 52 });
    pips = svg(front, 'path', {});
    return {
      x: 0, y: 0, open: 0,
      show: function (value) {
        setText(number, value);
        number.setAttribute('fill', COLOURS[value - 1]);
        pips.setAttribute('fill', COLOURS[value - 1]);
        pips.setAttribute('d', [1, 2, 3].slice(0, value).map(function (n) { return 'M' + (14 * (n - (value + 1) / 2)) + ' 22l5 6l-5 6l-5 -6z'; }).join(''));
      },
      draw: function () {
        var turned = Math.cos(Math.PI * this.open);
        front.setAttribute('visibility', turned < 0 ? 'visible' : 'hidden');
        back.setAttribute('visibility', turned < 0 ? 'hidden' : 'visible');
        card.setAttribute('transform', 'translate(' + this.x.toFixed(1) + ' ' + this.y.toFixed(1) + ') scale(' + (size * Math.max(0.03, Math.abs(turned))).toFixed(3) + ' ' + size + ')');
      }
    };
  }

  function makeCandy(parent) {
    var candy = svg(parent, 'g', {});
    svg(candy, 'path', { d: 'M-9 0L-19 -9V9ZM9 0L19 -9V9Z', fill: '#ffb3cd', stroke: '#8d2450', 'stroke-width': 1.2, 'stroke-linejoin': 'round' });
    svg(candy, 'circle', { r: 11, fill: '#f0457f', stroke: '#8d2450', 'stroke-width': 1.2 });
    svg(candy, 'path', { d: 'M-6 -8Q2 0 -2 11M3 -10.5Q10 -2 6 9', fill: 'none', stroke: '#fff', 'stroke-width': 2.6 });
    return { x: 0, y: 0, draw: function () { candy.setAttribute('transform', 'translate(' + this.x.toFixed(1) + ' ' + this.y.toFixed(1) + ')'); } };
  }

  // The robot. Its face is the same with every card; it blinks, and looks down while it thinks.
  function makeRobot(parent) {
    var robot = svg(parent, 'g', {}), pupils, lids;
    svg(robot, 'path', { d: 'M222 150Q222 112 262 110H338Q378 112 378 150Z', fill: '#5b6b78' });
    svg(robot, 'path', { d: 'M284 100h32v14h-32z', fill: '#3d4a54' });
    svg(robot, 'path', { d: 'M300 24V8', stroke: '#8b9aa6', 'stroke-width': 4 });
    svg(robot, 'circle', { cx: 300, cy: 8, r: 6, fill: '#ffd23e' });
    svg(robot, 'rect', { x: 243, y: 24, width: 114, height: 80, rx: 18, fill: '#a9b8c4' });
    svg(robot, 'path', { d: 'M243 60h-8v16h8M357 60h8v16h-8', fill: '#8b9aa6' });
    [-1, 1].forEach(function (side) { svg(robot, 'ellipse', { cx: 300 + 25 * side, cy: 62, rx: 14, ry: 12, fill: '#fff' }); });
    pupils = svg(robot, 'g', {});
    [-1, 1].forEach(function (side) { svg(pupils, 'circle', { cx: 300 + 25 * side, cy: 63, r: 5.5, fill: '#1c2329' }); });
    lids = svg(robot, 'g', {});
    [-1, 1].forEach(function (side) { svg(lids, 'rect', { x: 300 + 25 * side - 16, y: 47, width: 32, height: 12, fill: '#8b9aa6' }); });
    svg(robot, 'path', { d: 'M282 88H318', stroke: '#3d4a54', 'stroke-width': 4, 'stroke-linecap': 'round' });
    svg(robot, 'path', { d: 'M232 47Q234 14 300 14Q366 14 368 47Q300 34 232 47Z', fill: 'rgba(20,150,95,.85)', stroke: '#0c5e3b', 'stroke-width': 2 });
    return function (seconds, isThinking) {
      var isBlinking = seconds % 3.7 < 0.13;
      lids.setAttribute('transform', 'translate(0 ' + (isBlinking ? 47 * -0.5 : 0) + ') scale(1 ' + (isBlinking ? 1.5 : 1) + ')');
      pupils.setAttribute('transform', isThinking ? 'translate(0 5)' : '');
    };
  }

  // A speech bubble; path is its outline and x, y the middle of its text.
  function makeBubble(parent, path, x, y) {
    var bubble = svg(parent, 'g', {}), text;
    svg(bubble, 'path', { d: path, fill: '#fffdf5' });
    text = svg(bubble, 'text', { 'class': 'says', x: x, y: y });
    return function (words) {
      bubble.setAttribute('visibility', words ? 'visible' : 'hidden');
      setText(text, words);
    };
  }

  function makeTable(parent) {
    var picture = svg(parent, 'svg', { 'class': 'bluff-table', viewBox: '0 0 600 400', role: 'img', 'aria-label': 'A card table. The robot sits behind it, the card of the other player lies in front.' });
    var DECK = { x: 70, y: 214 }, CARD_PLACES = [{ x: 300, y: 172 }, { x: 300, y: 336 }], PILES = [{ x: 400, y: 176 }, { x: 392, y: 352 }], POT_Y = 247;
    var drawRobot, cards, candies, guestName, robotSays, guestSays, won, shown = null, clock = 0;

    svg(picture, 'rect', { width: 600, height: 400, fill: '#3a2f3f' });
    svg(picture, 'path', { d: 'M300 -150L640 150H-40Z', fill: 'rgba(255,214,120,.13)' });
    drawRobot = makeRobot(picture);
    svg(picture, 'path', { d: 'M52 128H548Q600 190 640 400H-40Q0 190 52 128Z', fill: '#7a4a2b' });
    svg(picture, 'path', { d: 'M62 138H538Q586 200 622 410H-22Q14 200 62 138Z', fill: '#1f7a55' });
    svg(picture, 'ellipse', { cx: 300, cy: POT_Y, rx: 100, ry: 24, fill: 'none', stroke: 'rgba(255,255,255,.28)', 'stroke-width': 2 });
    setText(svg(picture, 'text', { 'class': 'name', x: 120, y: 74 }), 'The robot');
    guestName = svg(picture, 'text', { 'class': 'name', x: 130, y: 384 });
    cards = [1.0, 1.25].map(function (size) { return makeCard(picture, size); });
    [-1, 1].forEach(function (side) { svg(picture, 'rect', { x: 300 + 35 * side - 9, y: 160, width: 18, height: 26, rx: 8, fill: '#8b9aa6', stroke: '#3d4a54', 'stroke-width': 1.5 }); });
    // The third card stays face down.
    (function (rest) { rest.x = DECK.x; rest.y = DECK.y; rest.draw(); }(makeCard(picture, 0.8)));
    candies = [0, 1, 2, 3].map(function (n) {
      var candy = makeCandy(picture);
      candy.side = n < 2 ? ROBOT : GUEST;
      candy.isExtra = n % 2 === 1;
      return candy;
    });
    robotSays = makeBubble(picture, 'M402 28H572Q584 28 584 40V76Q584 88 572 88H402Q390 88 390 76V74L370 72L390 58V40Q390 28 402 28Z', 487, 65);
    guestSays = makeBubble(picture, 'M34 296H214Q226 296 226 308V318L250 328L226 336V344Q226 356 214 356H34Q22 356 22 344V308Q22 296 34 296Z', 124, 333);
    won = svg(picture, 'text', { 'class': 'won', x: 300, y: POT_Y + 12 });

    function isInPot(candy, hand) { return !candy.isExtra || !!(candy.side === hand.bettor ? hand.bet : hand.pay); }
    function place(candy, hand) {
      var isBettor = candy.side === hand.bettor, pile = PILES[candy.side], winner, n;
      if (!isInPot(candy, hand)) return { x: pile.x, y: pile.y };
      if (hand.won === null) return { x: 300 + (isBettor ? -1 : 1) * (candy.isExtra ? 66 : 22), y: POT_Y };
      winner = PILES[hand.won > 0 ? GUEST : ROBOT];
      n = candies.filter(function (other) { return isInPot(other, hand); }).indexOf(candy) + 1;
      return { x: winner.x + 42 * (n % 4), y: winner.y + (n === 4 ? 26 : 0) };
    }
    // The first hand lies on the table already, also for people who prefer reduced motion.
    function startHand(hand) {
      var isFirst = shown === null;
      shown = hand;
      cards.forEach(function (card, side) {
        Object.assign(card, isFirst ? CARD_PLACES[side] : DECK, { open: 0 });
        card.show(hand.cards[side]);
      });
      candies.forEach(function (candy) {
        var pile = PILES[candy.side];
        Object.assign(candy, isFirst ? place(candy, hand) : { x: pile.x + (candy.isExtra ? 0 : 42), y: pile.y });
      });
    }
    function saysOf(side, hand) {
      var isPut = side === hand.bettor ? hand.bet : hand.pay;
      if (hand.thinks === side) return '…';
      if (isPut === null) return '';
      if (side === hand.bettor) return isPut ? 'I bet.' : 'No bet.';
      return isPut ? 'I pay.' : 'I give up.';
    }
    return {
      advance: function (hand, seconds) {
        var part = 1 - Math.exp(-7 * seconds);
        function go(thing, to) { thing.x += (to.x - thing.x) * part; thing.y += (to.y - thing.y) * part; }
        clock += seconds;
        if (hand !== shown) startHand(hand);
        cards.forEach(function (card, side) {
          go(card, CARD_PLACES[side]);
          if (hand.isOpen || hand.isDealt && (side === GUEST || hand.isExample)) card.open = Math.min(1, card.open + 3 * seconds);
        });
        candies.forEach(function (candy) { go(candy, place(candy, hand)); });
      },
      draw: function (hand) {
        if (hand !== shown) startHand(hand);
        cards.concat(candies).forEach(function (thing) { thing.draw(); });
        drawRobot(clock, hand.thinks === ROBOT);
        setText(guestName, hand.isExample ? 'The other player' : 'You');
        robotSays(saysOf(ROBOT, hand));
        guestSays(hand.isExample ? saysOf(GUEST, hand) : '');
        setText(won, hand.won === null ? '' : (!hand.isExample ? 'You ' + (hand.won > 0 ? 'win ' : 'lose ') : (hand.won > 0 ? 'The other player' : 'The robot') + ' wins ') + Math.abs(hand.won) + (Math.abs(hand.won) === 1 ? ' candy' : ' candies'));
      }
    };
  }

  // ---- the words: [news, more]
  function exampleText(step, hand, data) {
    var isGood = step === GOOD_CARD, card = hand.cards[ROBOT];
    if (hand.bet === null) {
      return isGood ? ['Example 1: the robot has a good card.', 'It has the 3, the best card. The other player has the 2. Will the robot bet?'] :
        ['Example 2: the robot has the worst card.', 'It has the 1. Every other card beats it. Will the robot bet?'];
    }
    if (hand.won === null) return hand.bet ? ['The robot bets on the ' + card + '.', 'The other player has the 2. Pay, or give up?'] : ['The robot does not bet.', 'The higher card takes the two candies.'];
    if (isGood) {
      return hand.bet ? ['The good card wins, but nothing extra.', 'The other player gave up the 2 and did not pay a second candy. So the robot wins only the first one, as it would have without its bet.'] :
        ['The good card wins one candy.', 'The robot bets on the 3 in only ' + percent(data.bets[2]) + ' of 100 hands.'];
    }
    return hand.bet ? ['A bluff! The worst card wins.', 'The robot had only the 1 and bet all the same. The other player could not see that, and gave up the better card. Nobody told the robot to bluff: in ' +
      data.hands.toLocaleString('en-US') + ' hands against itself it was told only how many candies it won or lost.'] :
      ['No bluff.', 'The robot keeps its candy and loses only the first one.'];
  }
  function resultText(hand) {
    var mine = hand.cards[GUEST], its = hand.cards[ROBOT], compared = 'The ' + Math.max(mine, its) + ' beats the ' + Math.min(mine, its) + '.';
    if (!hand.bet) return 'No bet. ' + compared;
    if (hand.bettor === ROBOT) {
      if (its === 1) return hand.pay ? 'You caught it bluffing! It had only the 1.' : 'A bluff! It had only the 1, and you gave up the ' + mine + '.';
      if (hand.pay) return 'No bluff this time. ' + compared;
      return its > mine ? 'No bluff: it had the ' + its + '. Giving up saved you a candy.' : 'It bet on the ' + its + ', and you gave up the ' + mine + '.';
    }
    if (mine === 1) return hand.pay ? 'The robot paid and caught your bluff.' : 'Your bluff worked! The robot gave up the ' + its + '.';
    return hand.pay ? 'The robot paid. ' + compared : 'The robot gave up the ' + its + '.';
  }
  function playText(hand) {
    var mine = hand.cards[GUEST];
    if (hand.won !== null) return [resultText(hand), hand.bettor === ROBOT ? 'In the next hand you may bet.' : 'In the next hand the robot may bet.'];
    if (hand.isAsking && hand.bet === null) {
      return [['You have the 1, the worst card.', 'A bet can win only if the robot gives up.'], ['You have the 2.', 'The robot has the 1 or the 3.'],
        ['You have the 3, the best card.', 'If you bet, will the robot pay?']][mine - 1];
    }
    if (hand.isAsking) {
      return ['The robot bets.', ['You have the 1. Every other card beats it.', 'You have the 2. Does the robot have the 3, or is it bluffing with the 1?', 'You have the 3, the best card.'][mine - 1]];
    }
    if (hand.bet === null) return [hand.bettor === ROBOT ? 'Now the robot may bet.' : 'Now you may bet.', 'The cards are drawn by lot.'];
    if (hand.bettor === GUEST && hand.bet && hand.pay === null) return ['You bet.', 'Will the robot pay, or give up?'];
    return hand.bet ? [hand.pay ? 'Paid.' : 'Given up.', ''] : ['No bet.', 'The higher card takes the two candies.'];
  }
  // What the two choice buttons say: [name, explanation].
  function choices(hand) {
    if (hand.bet === null) return [['Bet one candy', 'The robot must pay one, too, or give up.'], ['No bet', 'The higher card takes the two candies.']];
    return [['Pay one candy', 'The higher card takes all four.'], ['Give up', 'You lose your first candy, no more.']];
  }
  function nextText(step, hand) {
    if (step !== RULES && step !== HOW_OFTEN && hand.won === null) return '';
    return ['Show me a hand', 'And with a bad card?', 'How often does it bluff?', 'Play against the robot', 'Next hand'][step];
  }
  function percent(chance) { return Math.round(100 * chance); }
  function accountText(account) {
    if (!account.hands) return 'candies for you so far';
    return (Math.abs(account.candies) === 1 ? 'candy' : 'candies') + ' for you after ' + account.hands + (account.hands === 1 ? ' hand' : ' hands') +
      '. Luck alone often moves this by ' + Math.max(1, Math.round(Math.sqrt(account.squares))) + ' or more.';
  }

  // ---- how often the robot bets with one card: a bar, the best rate and a dot for each hand of the visitor's game
  function makeRow(parent, card, chance) {
    var row = html(parent, 'div', 'bluff-row'), middle, track, dots;
    row.style.setProperty('--own', COLOURS[card - 1]);
    html(row, 'i', '', String(card));
    middle = html(row, 'div');
    track = html(middle, 'div', 'bluff-track');
    html(track, 'i').style.width = 100 * chance + '%';
    html(track, 'i', 'mark').style.left = 100 * BEST[card - 1] + '%';
    dots = html(middle, 'div', 'bluff-dots');
    html(row, 'strong', '', Math.round(100 * chance) + ' %');
    return function (seen) {
      if (dots.count === seen.length) return;
      dots.count = seen.length;
      dots.textContent = '';
      seen.slice(-DOTS).forEach(function (isBet) { html(dots, 'i', isBet ? 'full' : ''); });
    };
  }

  function show(root, data) {
    var game = makeGame([data.bets, data.pays]), step = RULES, isMoving = !examplePage.prefersStillness(), isFocusLost = false;
    var panels, table, story, news, more, rules, note, next, choice, choiceBox, account, number, rates, legend, rows, box;
    var wake = examplePage.frameLoop(function () { return isMoving; }, function (passed) {
      game.advance(passed);
      table.advance(game.hand, passed);
      draw();
    });

    function goOn() {
      if (step !== PLAY) step++;
      if (step === GOOD_CARD) game.showExample(3, data.bets[2] >= 0.5);
      else if (step === WORST_CARD) game.showExample(1, data.isBluffing);
      else if (step === PLAY) game.dealHand();
      move();
    }
    function move() {
      isMoving = true;
      isFocusLost = true;
      draw();
    }
    // The button that was pressed goes away; the next one that appears takes the focus for people who use the keyboard.
    function keepFocus() {
      var target = !next.hidden ? next : !choiceBox.hidden ? choice[0] : null;
      if (!isFocusLost || !target) return;
      isFocusLost = false;
      target.focus({ preventScroll: true });
    }
    function draw() {
      var hand = game.hand, label = nextText(step, hand), own = game.account;
      var text = step === RULES ? ['The game', ''] : step === HOW_OFTEN ? [data.habit, data.reason] : step === PLAY ? playText(hand) : exampleText(step, hand, data);
      table.draw(hand);
      setText(news, text[0]);
      setText(more, text[1]);
      rules.hidden = step !== RULES;
      note.hidden = step !== GOOD_CARD && step !== WORST_CARD;
      rates.hidden = step < HOW_OFTEN;
      account.hidden = step !== PLAY;
      setText(legend, 'White line: the best possible rate.' + (step === PLAY ? ' Dots: its hands against you, full when it bet.' : ''));
      story.classList.toggle('bluff-plays', step === PLAY);
      setText(next, label);
      next.hidden = !label;
      choiceBox.hidden = !hand.isAsking;
      if (hand.isAsking) choices(hand).forEach(function (words, n) { setText(choice[n].firstChild, words[0]); setText(choice[n].lastChild, words[1]); });
      setText(number, (own.candies > 0 ? '+' : own.candies < 0 ? '−' : '') + Math.abs(own.candies));
      setText(account.lastChild, accountText(own));
      rows.forEach(function (row, n) { row(game.seen[n]); });
      keepFocus();
      wake();
    }

    examplePage.heading(root, data.title, data.problem, 'The robot at this table found its own answer by playing against itself. A small neural network decides for it.');
    panels = html(root, 'div', 'page-panels bluff-panels');
    box = html(panels, 'section', 'page-panel bluff-place');
    table = makeTable(box);
    story = html(panels, 'section', 'page-panel bluff-story');
    box = html(story, 'div', 'bluff-words');
    box.setAttribute('aria-live', 'polite');
    news = html(box, 'p', 'bluff-news');
    more = html(box, 'p');
    rules = html(box, 'ul');
    data.rules.forEach(function (rule) { html(rules, 'li', '', rule); });
    note = html(box, 'p', 'bluff-note', 'The page chose this hand as an example. You see both cards; each player sees only his own.');
    box = html(story, 'div', 'bluff-buttons');
    next = html(box, 'button', 'page-next');
    next.onclick = goOn;
    choiceBox = html(box, 'div', 'bluff-choice');
    choice = examplePage.buttons(choiceBox, 'Your choice', ['', ''], function (n) { game.choose(n === 0); move(); });
    choice.forEach(function (button) { html(button, 'b'); html(button, 'small'); });
    account = html(story, 'div', 'bluff-account');
    number = html(account, 'b');
    html(account, 'span');
    rates = html(story, 'div', 'bluff-rates');
    html(rates, 'h2', '', 'How often the robot bets with each card');
    legend = html(rates, 'p', 'bluff-note');
    rows = [1, 2, 3].map(function (card) { return makeRow(rates, card, data.bets[card - 1]); });
    examplePage.reference(root, ['The game is a part of the poker of Kuhn (1950), ', ['A Simplified Two-Person Poker', 'https://doi.org/10.1515/9781400881727-010'],
      '. How the robot can learn it against itself: Perolat et al. (2020), ',
      ['From Poincaré Recurrence to Convergence in Imperfect Information Games', 'https://arxiv.org/abs/2002.08456'], '.']);
    draw();
  }

  return { show: show };
}());
