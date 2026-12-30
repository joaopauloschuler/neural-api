// A card table with three cards, a few candies and a network that may bluff: bluffView.show(element, data) is the only entry.
// data is what SelfPlayBluffing.lpr writes. The network sees six situations, so its six outputs replace its weights here.
var bluffView = (function () {
  'use strict';
  var html = examplePage.html, svg = examplePage.svg, setText = examplePage.setText;
  var NETWORK = 0, GUEST = 1;                                             // the two sides; the guest is the visitor or the honest player
  var BETTOR = 0, PAYER = 1;                                              // the two seats, as in the program
  var DEAL = 0.8, THINK = 0.8, THINK_LONGER = 0.7, MOVE = 0.7, TURN = 0.7, READ = 3.6, IDLE = 60;     // seconds
  var COLOURS = ['#e76624', '#338ced', '#00a888'], UNBEATABLE = [1 / 3, 0, 1], DOTS = 18;

  // ---- the game: one hand after the other. chances[seat][card - 1]: how often the network puts a candy in.
  function makeGame(chances) {
    var game = { isVisitor: false, accounts: [newAccount(), newAccount()], seen: [[], [], []] }, waits = null, idle = 0;

    function newAccount() { return { candies: 0, hands: 0, squares: 0 }; }
    // The network gets its own card and nothing else, like in the program.
    function networkPuts(seat, card) { return Math.random() < chances[seat][card - 1]; }
    function honestPuts(card) { return card === 3; }
    function later(seconds, action) { waits = { seconds: seconds, action: action }; }

    function begin(bettor) {
      var deck = [1, 2, 3];
      function draw() { return deck.splice(Math.floor(Math.random() * deck.length), 1)[0]; }
      // won: candies that the guest wins, minus those that he loses.
      game.hand = { cards: [draw(), draw()], bettor: bettor, bet: null, pay: null, thinks: null, isAsking: false, isDealt: false, isOpen: false, won: null };
      idle = 0;
      later(DEAL, ask);
    }
    function ask() {
      var hand = game.hand, seat = hand.bet === null ? BETTOR : PAYER, side = seat === BETTOR ? hand.bettor : 1 - hand.bettor;
      hand.isDealt = true;
      if (side === GUEST && game.isVisitor) { hand.isAsking = true; return; }
      hand.thinks = side;
      later(THINK + THINK_LONGER * Math.random(), function () { put(side === NETWORK ? networkPuts(seat, hand.cards[side]) : honestPuts(hand.cards[side])); });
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
      var hand = game.hand, account = game.accounts[+game.isVisitor];
      hand.won = guestWins(hand);
      account.candies += hand.won;
      account.squares += hand.won * hand.won;
      account.hands++;
      if (hand.bettor === NETWORK) game.seen[hand.cards[NETWORK] - 1].push(hand.bet);
      if (!game.isVisitor) later(READ, next);
    }
    function next() { begin(1 - game.hand.bettor); }

    game.choose = function (isPut) { if (game.hand.isAsking) put(isPut); };
    game.next = next;
    game.sitDown = function () { game.isVisitor = true; begin(GUEST); };
    game.advance = function (seconds) {
      var action;
      if (waits && (waits.seconds -= seconds) <= 0) {
        action = waits.action;
        waits = null;
        action();
      }
      idle += seconds;
      if (game.isVisitor && idle > IDLE) { game.isVisitor = false; next(); }
    };
    begin(NETWORK);
    return game;
  }

  function guestWins(hand) {
    if (hand.bet && !hand.pay) return hand.bettor === GUEST ? 1 : -1;
    return (hand.cards[GUEST] > hand.cards[NETWORK] ? 1 : -1) * (hand.pay ? 2 : 1);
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

  // The network's body. Its face is the same with every card; it blinks, and looks down while it thinks.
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
    var picture = svg(parent, 'svg', { 'class': 'bluff-table', viewBox: '0 0 600 400', role: 'img', 'aria-label': 'A card table. The network sits behind it, your card lies in front.' });
    var DECK = { x: 70, y: 214 }, CARD_PLACES = [{ x: 300, y: 172 }, { x: 300, y: 336 }], PILES = [{ x: 400, y: 176 }, { x: 392, y: 352 }], POT_Y = 247;
    var drawRobot, cards, candies, guestName, netSays, guestSays, won, shown = null, clock = 0;

    svg(picture, 'rect', { width: 600, height: 400, fill: '#3a2f3f' });
    svg(picture, 'path', { d: 'M300 -150L640 150H-40Z', fill: 'rgba(255,214,120,.13)' });
    drawRobot = makeRobot(picture);
    svg(picture, 'path', { d: 'M52 128H548Q600 190 640 400H-40Q0 190 52 128Z', fill: '#7a4a2b' });
    svg(picture, 'path', { d: 'M62 138H538Q586 200 622 410H-22Q14 200 62 138Z', fill: '#1f7a55' });
    svg(picture, 'ellipse', { cx: 300, cy: POT_Y, rx: 100, ry: 24, fill: 'none', stroke: 'rgba(255,255,255,.28)', 'stroke-width': 2 });
    setText(svg(picture, 'text', { 'class': 'name', x: 120, y: 74 }), 'The network');
    guestName = svg(picture, 'text', { 'class': 'name', x: 130, y: 384 });
    cards = [1.0, 1.25].map(function (size) { return makeCard(picture, size); });
    [-1, 1].forEach(function (side) { svg(picture, 'rect', { x: 300 + 35 * side - 9, y: 160, width: 18, height: 26, rx: 8, fill: '#8b9aa6', stroke: '#3d4a54', 'stroke-width': 1.5 }); });
    // The third card stays face down.
    (function (rest) { rest.x = DECK.x; rest.y = DECK.y; rest.draw(); }(makeCard(picture, 0.8)));
    candies = [0, 1, 2, 3].map(function (n) {
      var candy = makeCandy(picture);
      candy.side = n < 2 ? NETWORK : GUEST;
      candy.isExtra = n % 2 === 1;
      return candy;
    });
    netSays = makeBubble(picture, 'M402 28H572Q584 28 584 40V76Q584 88 572 88H402Q390 88 390 76V74L370 72L390 58V40Q390 28 402 28Z', 487, 65);
    guestSays = makeBubble(picture, 'M34 296H214Q226 296 226 308V318L250 328L226 336V344Q226 356 214 356H34Q22 356 22 344V308Q22 296 34 296Z', 124, 333);
    won = svg(picture, 'text', { 'class': 'won', x: 300, y: POT_Y + 12 });

    function isInPot(candy, hand) { return !candy.isExtra || !!(candy.side === hand.bettor ? hand.bet : hand.pay); }
    function place(candy, hand) {
      var isBettor = candy.side === hand.bettor, pile = PILES[candy.side], winner, n;
      if (!isInPot(candy, hand)) return { x: pile.x, y: pile.y };
      if (hand.won === null) return { x: 300 + (isBettor ? -1 : 1) * (candy.isExtra ? 66 : 22), y: POT_Y };
      winner = PILES[hand.won > 0 ? GUEST : NETWORK];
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
      if (side === hand.bettor) return isPut ? 'One more!' : 'No bet.';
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
          if (hand.isOpen || side === GUEST && hand.isDealt) card.open = Math.min(1, card.open + 3 * seconds);
        });
        candies.forEach(function (candy) { go(candy, place(candy, hand)); });
      },
      draw: function (hand, isVisitor) {
        if (hand !== shown) startHand(hand);
        cards.concat(candies).forEach(function (thing) { thing.draw(); });
        drawRobot(clock, hand.thinks === NETWORK);
        setText(guestName, isVisitor ? 'You' : 'The honest player');
        netSays(saysOf(NETWORK, hand));
        guestSays(isVisitor ? '' : saysOf(GUEST, hand));
        setText(won, hand.won === null ? '' : (isVisitor ? 'You ' + (hand.won > 0 ? 'win ' : 'lose ') : (hand.won > 0 ? 'Honesty' : 'The network') + ' wins ') + Math.abs(hand.won));
      }
    };
  }

  // ---- the words
  function resultText(hand, isVisitor) {
    var mine = hand.cards[GUEST], its = hand.cards[NETWORK], guest = isVisitor ? 'you' : 'the honest player';
    var compared = 'The ' + Math.max(mine, its) + ' beats the ' + Math.min(mine, its) + '.';
    if (!hand.bet) return 'No bet. ' + compared;
    if (hand.bettor === NETWORK) {
      if (its === 1) return hand.pay ? 'Caught bluffing! It had only the 1.' : 'A bluff! It had only the 1, and ' + guest + ' gave up the ' + mine + '.';
      if (hand.pay) return 'No bluff this time: it had the ' + its + '.';
      return its > mine ? 'No bluff this time: it had the ' + its + '. Giving up saved a candy.' : 'It bet with the ' + its + ', and ' + guest + ' gave up the ' + mine + '.';
    }
    if (mine === 1) return hand.pay ? 'It paid, and your bluff is out.' : 'Your bluff worked! It gave up the ' + its + '.';
    return hand.pay ? 'It paid to see the card. ' + compared : 'It gave up the ' + its + '.';
  }
  function statusText(hand, isVisitor) {
    var mine = hand.cards[GUEST];
    if (hand.won !== null) return resultText(hand, isVisitor);
    if (!isVisitor) return 'The honest player puts in one more candy only with the 3, the best card. The network does not know that.';
    if (hand.isAsking && hand.bet === null) {
      return ['You have the 1, the worst card. But the network does not know that.', 'You have the 2. The network has the 1 or the 3.', 'You have the 3, the best card.'][mine - 1];
    }
    if (hand.isAsking) {
      return 'It puts in one more candy. ' + ['You have the 1, and every card beats it.', 'Does it have the 3, or is it bluffing with the 1?', 'But you have the 3, the best card.'][mine - 1];
    }
    if (hand.bet === null) return hand.bettor === NETWORK ? 'Now the network may bet.' : 'Your turn to bet.';
    return hand.bettor === GUEST && hand.bet && hand.pay === null ? 'Will it pay, or give up?' : 'Cards on the table.';
  }
  // What the two big buttons say; one entry is one wide button.
  function choices(hand, isVisitor) {
    if (!isVisitor) return [['Play against it', 'Sit down at the table yourself.']];
    if (hand.won !== null) return [['Next hand', '']];
    if (!hand.isAsking) return [];
    if (hand.bet === null) return [['Bet one more candy', 'It must pay one too, or give up.'], ['No bet', 'The higher card takes the two candies.']];
    return [['Pay one candy', 'The higher card takes all four.'], ['Give up', 'It takes the candies. You lose one.']];
  }
  function moralText(chances) {
    var bluffs = chances[0];
    if (chances[2] - bluffs < 0.3) return 'This network has not learned the game yet: its bet tells little about its card.';
    if (bluffs < 0.05) return 'This network almost never bluffs: with the worst card it keeps its candy.';
    return 'Nobody taught it to bluff. It only counted candies, and now it bets even with the worst card, in ' + Math.round(100 * bluffs) +
      ' of 100 hands. A player who never bluffs is easy to read: when he bets, everybody gives up.';
  }
  function accountText(account, isVisitor) {
    var whose = (Math.abs(account.candies) === 1 ? 'candy' : 'candies') + ' for ' + (isVisitor ? 'you' : 'the honest player');
    if (!account.hands) return whose + ' so far';
    return whose + ' after ' + account.hands + (account.hands === 1 ? ' hand' : ' hands') + '. Luck alone often moves this by ' + Math.max(1, Math.round(Math.sqrt(account.squares))) + ' or more.';
  }

  // ---- the panel on the right
  function makeRow(parent, card, chance) {
    var row = html(parent, 'div', 'bluff-row'), middle, track, dots;
    row.style.setProperty('--own', COLOURS[card - 1]);
    html(row, 'i', '', String(card));
    middle = html(row, 'div');
    track = html(middle, 'div', 'bluff-track');
    html(track, 'i').style.width = 100 * chance + '%';
    html(track, 'i', 'mark').style.left = 100 * UNBEATABLE[card - 1] + '%';
    dots = html(middle, 'div', 'bluff-dots');
    html(row, 'strong', '', Math.round(100 * chance) + ' %');
    return function (seen) {
      if (dots.count === seen.length) return;
      dots.count = seen.length;
      dots.textContent = '';
      seen.slice(-DOTS).forEach(function (isBet) { html(dots, 'i', isBet ? 'full' : ''); });
    };
  }

  // How often the network bet with each card while it learned. The time is stretched at the start, where most happens.
  function makeCurves(parent, learning) {
    var picture = svg(parent, 'svg', { 'class': 'bluff-curves', viewBox: '0 0 560 214', role: 'img', 'aria-label': 'How often it bet with each card while it learned' });
    var hands = learning[learning.length - 1][0], labels, n;
    function x(hand) { return 62 + 380 * Math.sqrt(hand / hands); }
    function y(chance) { return 176 - 160 * chance; }
    function write(text, place, height, anchor) { var e = svg(picture, 'text', { x: place, y: height, 'text-anchor': anchor }); setText(e, text); return e; }
    [0, 0.5, 1].forEach(function (chance) {
      svg(picture, 'path', { d: 'M62 ' + y(chance) + 'H442', stroke: '#495057' });
      write(100 * chance + ' %', 54, y(chance) + 6, 'end');
    });
    write('0', 62, 204, 'middle');
    write(Math.round(hands / 4).toLocaleString('en-US'), 252, 204, 'middle');
    write(hands.toLocaleString('en-US') + ' hands', 556, 204, 'end');
    labels = [1, 2, 3].map(function (card) {
      svg(picture, 'path', { fill: 'none', stroke: COLOURS[card - 1], 'stroke-width': 3.5, 'stroke-linejoin': 'round',
        d: 'M' + learning.map(function (point) { return x(point[0]).toFixed(1) + ' ' + y(point[card]).toFixed(1); }).join('L') });
      return { card: card, y: y(learning[learning.length - 1][card]) + 6 };
    }).sort(function (a, b) { return b.y - a.y; });
    for (n = 1; n < 3; n++) labels[n].y = Math.min(labels[n].y, labels[n - 1].y - 20);         // labels must not lie on each other
    labels.forEach(function (label) { write('with the ' + label.card, 450, label.y, 'start').style.fill = COLOURS[label.card - 1]; });
  }

  function show(root, data) {
    var game = makeGame([data.bets, data.pays]), player, left, right, table, status, buttons, number, account, rows;

    // The button that was pressed keeps the focus, or gives it to its neighbour when it goes away.
    function drawButtons() {
      var words = choices(game.hand, game.isVisitor), isWaiting = !words.length;
      if (isWaiting) words = [['…', '']];
      if (words.length === 1 && document.activeElement === buttons[1]) buttons[0].focus();
      buttons.forEach(function (button, n) {
        button.hidden = n >= words.length;
        if (button.hidden) return;
        setText(button.firstChild, words[n][0]);
        setText(button.lastChild, words[n][1]);
        button.classList.toggle('alone', words.length === 1);
        button.classList.toggle('ready', !isWaiting);
        button.setAttribute('aria-disabled', isWaiting);
      });
    }
    function press(n) {
      if (!game.isVisitor) game.sitDown();
      else if (game.hand.won !== null) game.next();
      else game.choose(n === 0);
      player.play();
    }
    function draw() {
      var own = game.accounts[+game.isVisitor];
      table.draw(game.hand, game.isVisitor);
      drawButtons();
      setText(status, statusText(game.hand, game.isVisitor));
      setText(number, (own.candies > 0 ? '+' : own.candies < 0 ? '−' : '') + Math.abs(own.candies));
      setText(account, accountText(own, game.isVisitor));
      rows.forEach(function (row, n) { row(game.seen[n]); });
    }

    examplePage.heading(root, 'Is it bluffing?', 'Three cards, and the higher one wins the candies, unless somebody gives up. The network at this table learned the game only by playing against itself.');
    player = examplePage.endlessPlayer(root, { draw: draw, advance: function (seconds) {
      game.advance(seconds);
      table.advance(game.hand, seconds);
    } });
    player.panels.classList.add('bluff-panels');
    left = examplePage.panel(player.panels, 'var(--orange)', 'The table', 'Each side pays one candy for a card. You take turns to bet.');
    table = makeTable(left);
    status = examplePage.lesson(left);
    buttons = examplePage.buttons(html(left, 'div', 'bluff-choice'), 'Your choice', ['', ''], press);
    buttons.forEach(function (button) { html(button, 'b'); html(button, 'small'); });
    account = html(left, 'div', 'bluff-account');
    number = html(account, 'b');
    account = html(account, 'span');
    right = examplePage.panel(player.panels, 'var(--green)', 'How often does it bet?', 'With each card, after the training. White line: unbeatable play. Dots: the hands at this table, full when it bet.');
    rows = [1, 2, 3].map(function (card) { return makeRow(right, card, data.bets[card - 1]); });
    html(right, 'p', 'bluff-moral', moralText(data.bets));
    if (data.learning.length > 1) {
      html(right, 'h2', '', 'While it learned');
      makeCurves(right, data.learning);
    }
    html(root, 'p', 'bluff-note', 'The network never sees your card. The right to bet is worth one candy in 18 hands when both play perfectly, so you take turns. A perfect player who knows all its habits would win about ' +
      (50 * data.exploitability).toFixed(1) + ' candies from this network in 100 hands.');
    examplePage.reference(root, ['The game is the poker of Kuhn (1950), ', ['A Simplified Two-Person Poker', 'https://doi.org/10.1515/9781400881727-010'],
      ', from the moment when its first player has checked. Why self-play runs in circles, and a way out: Perolat et al. (2020), ',
      ['From Poincaré Recurrence to Convergence in Imperfect Information Games', 'https://arxiv.org/abs/2002.08456'], '.']);
    player.draw();
  }

  return { show: show };
}());
