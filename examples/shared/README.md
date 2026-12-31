# Shared parts of the example pages

An example that writes a page puts everything into one HTML file, which works in a browser without a network connection.
The parts that all pages need are here. [EvolvedRaceCars](../EvolvedRaceCars) uses them.

## How an example makes a page

1. Write the script and the styles of the example, here `myView.js` and `myView.css`. The script has one entry,
   `show(element, data)`:

```js
var myView = (function () {
  'use strict';
  function show(root, data) {
    var page = examplePage, points, lesson, player;
    page.heading(root, 'A dot that learns to jump', 'It is paid for every metre.');
    player = page.player(root, {
      stagesName: 'After this many tries', stages: ['0', '100'],   // the button labels
      speeds: [1, 4], speed: 1,
      clockName: 'Clock',
      seconds: function (stage) { return data.seconds[stage]; },   // the length of a stage
      draw: function (stage, seconds, isAtEnd) {
        page.setText(points, Math.round(seconds * data.pointsPerSecond[stage]));
        page.setText(lesson, isAtEnd ? 'Practice helped.' : 'Watch the points.');
      }
    });
    points = page.html(page.panel(player.panels, 'var(--blue)', 'The dot', '1 point for each metre.'), 'b');
    lesson = page.lesson(root);
    page.reference(root, ['This example follows ', ['the title', 'https://example.org'], '.']);
    player.start();
  }
  return { show: show };
}());
```

2. Put both files into a resource. `myview.rc` has two lines, and `fpcres -of res -o myview.res myview.rc` makes
   `myview.res`, which is committed:

```
MYVIEW_JS RCDATA "myView.js"
MYVIEW_CSS RCDATA "myView.css"
```

3. Write the page. The second argument of `PageText` is the name of the script object and of its two resources:

```pascal
{$R myview.res}
uses examplepage;
...
SavePage('MyExample.html', PageText('My example', 'myView', '{"seconds":[10,10],"pointsPerSecond":[1,3]}'));
```

4. Add this folder to the unit path: `-Fu../shared` for `fpc`, `..\shared` in `OtherUnitFiles` of every build mode in the
   `.lpi` file.

After a change to `examplepage.js` or `examplepage.css`, run `fpcres -of res -o examplepage.res examplepage.rc` here; after a
change to `examplenet.js`, `fpcres -of res -o examplenet.res examplenet.rc`. After a change to any `.res` file, build with
`lazbuild -B` or `fpc -B`.

## A page that runs or trains a network

`examplenet.pas` writes a small network and `examplenet.js` computes it, for a stack of these layers:

- `TNNetFullConnect` (tanh), `TNNetFullConnectReLU`, `TNNetFullConnectLinear`;
- `TNNetConvolution` (tanh), `TNNetConvolutionReLU`, `TNNetConvolutionLinear`, with any padding and stride, without dilation;
- `TNNetMaxPool`, without padding and with a stride of its size;
- `TNNetSoftMax`.

Another activation is one line in each of the two files. Any other layer raises an exception when the page is written.
[PhantomTrafficJam](../PhantomTrafficJam) uses them, and [UnscrambleEgg](../UnscrambleEgg) for a network that looks at pictures.

`JsonNet(NN, true)` stores each weight in one byte instead of four, for a large network; check that the page still gets the results of the program.
[StreetThatForgets](../StreetThatForgets) uses it.
An example with other layers computes them in its own script: `JsonLayerWeights(Layer, Inputs)` writes the weights of one layer in the same compact way, and
`exampleNet.fromSteps` reads them. [BlindSpotWallpaper](../BlindSpotWallpaper) uses it.

```pascal
SavePage('MyExample.html', PageText('My example', 'myView', '{"net":' + JsonNet(NN) + '}', 'exampleNet'));
```

```js
var network = exampleNet.load(data.net);
var outputs = network([0.5, -1]);   // a Float32Array, which the next call overwrites
```

A network can also learn in the page. This is one step of plain gradient descent, like `Backpropagate(Target)` with `SetLearningRate(Rate, 0)` and
`SetL2Decay(0)`, for every layer above except `TNNetSoftMax`. It does not limit very large errors, as the library does. [SuperstitiousFans](../SuperstitiousFans) uses it.

```js
var outputs = network(inputs);              // the step is for the inputs of the last call
network.learn(outputs.map(function (value, n) { return target[n] - value; }), rate);
```

`learn` returns how the inputs should change. With a rate of 0 the network stays as it is, and only this answer counts: [StillWheelsThatTurn](../StillWheelsThatTurn) changes a picture with it.

A picture goes in like the data of a `TNNetVolume`: one row after the other, and in it all depth values of a point side by side.

The last argument of `PageText` puts `examplenet.js` into the page; pages without a network leave it out.

## Pascal: `examplepage.pas`

- `PageText(Title, ScriptName, Data, ExtraScript)`: the whole page as text. `ExtraScript` is optional.
- `SavePage(FileName, Page)`: writes the file and prints where it is, or why it could not be written.
- `Say(Indent, Text)`: prints a text in short lines, each with `Indent` before it.
- `AddItem(List, Item)`: adds an item to a comma separated list. Put `[ ]` around the finished list.
- `JsonNumber(Value, Decimals)`: a number with a decimal point in every locale.
- `JsonText(Text)`: a text in quotes.
- `JsonBytes(Bytes)`: a string of bytes, compact. Read it with `examplePage.bytes`.
- `JsonSingles(Values)`: an array of single, such as the weights of a layer, exact and compact. Read it with `examplePage.singles`.

A page with pictures also uses `examplepicture.pas`: `JsonPicture(Image, HasAlpha)` writes a `TFPCustomImage` as PNG. Read it
with `examplePage.picture`.

## JavaScript: `examplePage`

- `html(parent, name, className, text)`, `svg(parent, name, attributes)`: add an element and return it.
- `setText(element, text)`: changes a text only when it is different.
- `secondsText(seconds)`: `12.3 s`.
- `bytes(text)`: the `Uint8Array` of `JsonBytes`.
- `picture(text)`: an address of the picture of `JsonPicture`, for an `<img>` or an SVG `<image>`. Call it once for each picture.
- `singles(text)`: the `Float32Array` of `JsonSingles`.
- `heading(root, title, intro, more)`: the title and the sentence below it. Call it first; it also gives `root` the styles. With the
  optional `more`, `intro` states the problem in larger letters and `more`, smaller, says who solves it. [AfterYou](../AfterYou) uses it.
- `panel(parent, colour, title, rule)`: a box. Styles inside it use its colour as `var(--own)`.
- `buttons(parent, name, labels, choose)`: a named group of buttons; a click calls `choose(number)`. Returns the buttons.
- `cards(parent, name, choices, choose)`: the same with big buttons, one below the other, each with a name, a line of
  explanation, a colour and a result: `{ name, rule, colour, result }`. Returns `buttons` and `results`, the elements of the
  results. [CatchThisFly](../CatchThisFly) changes them while it plays.
- `press(buttons, number)`: shows one button of a group as pressed.
- `player(root, options)`: Play, Pause, Play again, buttons for the stages and the speed, and a clock to drag or to move
  with the arrow keys. The optional `clockText(stage, seconds)` returns the text beside the clock, instead of the seconds;
  `arrowSeconds` is how far an arrow key moves the clock, 1 without it. Take less for a stage of a second or two.
  Returns `panels`, an empty element for boxes side by side, and `start()`. With reduced motion it starts at the end and
  stands still.
- `endlessPlayer(root, options)`: Play, Pause and the speed for a simulation without an end. Options: `speeds`, `speed`
  (leave both out for real time only), `speedNames` for other words on the speed buttons than `2×`, `advance(seconds, realSeconds)`
  moves the simulation, `draw()` shows it. With `isOver()` and
  `restart()` it can stop, and Play becomes Play again. Returns `panels`, `isPlaying()`, `play()`, for a
  click elsewhere that also starts the movement, `pause()`, `setSpeed(value)`, and `draw()`; call `draw()` once to start and after every change from outside. With reduced motion it waits for Play.
- `frameLoop(isRunning, step)`: for a page that moves only after a click, without Play. Calls `step(seconds)` at every frame while
  `isRunning()` is true. Returns a function; call it after every change that may start the movement.
- `prefersStillness()`: true if the visitor prefers reduced motion. Then nothing may move before the first click.
- `lesson(root)`: the line for the lesson. Fill it with `setText`.
- `reference(root, parts)`: the last line; a part is a text or a link `[text, address]`.

## Styles: `examplepage.css`

Colours: `--orange`, `--blue`, `--green` for the things to compare; `--ink` and `--soft` for text; `--page`, `--panel`, `--edge`,
`--line`, `--hover` for surfaces and borders; `--focus` for links and the focus frame. Up to a width of 820 pixels the panels
stand in one column.

`page-next` is the class of the big yellow button that offers the next step of the story: `html(panel, 'button', 'page-next')`. With
`page-next page-next-fixed` it stays at the lower edge of a small screen. [CatchThisFly](../CatchThisFly) uses it.
