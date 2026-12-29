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

After a change to `examplepage.js` or `examplepage.css`, run `fpcres -of res -o examplepage.res examplepage.rc` here. After
a change to any `.res` file, build with `lazbuild -B` or `fpc -B`.

## Pascal: `examplepage.pas`

- `PageText(Title, ScriptName, Data)`: the whole page as text.
- `SavePage(FileName, Page)`: writes the file and prints where it is, or why it could not be written.
- `AddItem(List, Item)`: adds an item to a comma separated list. Put `[ ]` around the finished list.
- `JsonNumber(Value, Decimals)`: a number with a decimal point in every locale.
- `JsonText(Text)`: a text in quotes.
- `JsonSingles(Values)`: an array of single, such as the weights of a layer, exact and compact. Read it with `examplePage.singles`.

## JavaScript: `examplePage`

- `html(parent, name, className, text)`, `svg(parent, name, attributes)`: add an element and return it.
- `setText(element, text)`: changes a text only when it is different.
- `secondsText(seconds)`: `12.3 s`.
- `singles(text)`: the `Float32Array` of `JsonSingles`.
- `heading(root, title, intro)`: the title and the sentence below it. Call it first; it also gives `root` the styles.
- `panel(parent, colour, title, rule)`: a box. Styles inside it use its colour as `var(--own)`.
- `buttons(parent, name, labels, choose)`: a named group of buttons; a click calls `choose(number)`. Returns the buttons.
- `press(buttons, number)`: shows one button of a group as pressed.
- `player(root, options)`: Play, Pause, Play again, buttons for the stages and the speed, and a clock to drag or to move
  with the arrow keys. Returns `panels`, an empty element for boxes side by side, and `start()`. With reduced motion it starts
  at the end and stands still.
- `lesson(root)`: the line for the lesson. Fill it with `setText`.
- `reference(root, parts)`: the last line; a part is a text or a link `[text, address]`.

## Styles: `examplepage.css`

Colours: `--orange`, `--blue`, `--green` for the things to compare; `--ink` and `--soft` for text; `--page`, `--panel`, `--edge`,
`--line`, `--hover` for surfaces and borders; `--focus` for links and the focus frame. Up to a width of 820 pixels the panels
stand in one column.
