# Clear glass that draws a cat with light

Nothing is painted on this simulated pane of glass. Its faint ripples only move the light that falls through it, like the water of a
pool on the pool's floor, and on the table the light becomes a cat. A small network *is* the shape of the glass, and it learns from
where the light lands.

![The page: light falls through a clear pane and draws a cat on the table](ClearGlassPicture.png)

The program writes `ClearGlassPicture.html`. In this page the browser bends 262,144 rays anew for every move: visitors lift and lower the glass, slant the light,
shuffle the 16 tiles, watch the training, and draw a picture of their own, for which a smaller network learns a glass in the browser in about a minute.

- **The pane**: 100 x 100 mm of acrylic glass (refractive index 1.49), 5 mm thick, 250 mm above the table, shaped top, flat underside.
  The rays bend by its slopes; that its thickness also varies by up to 3 mm is left out of their path.
- **The network**: a place on the pane goes in, as sines and cosines of 80 random waves; the height of the glass there comes out. Two
  layers of 48 tanh units, 10,032 weights, as 1x1 convolutions over a grid of places.
- **One step**: 16,384 parallel rays bend at both faces by Snell's law, and each leaves its light on four pixels of the table. The
  picture is compared with the wanted one at five sizes, coarse to fine, plus a price on sharply curved glass.
- **The gradient** is written by hand: from the pixels through the landing places, Snell's law and the slopes of the glass to the heights.
  `BackpropagateFromOutputError` hands it to the network. The program first compares it with nudged heights.
- **The test**: 262,144 rays at other places than in the training. *Likeness* is the correlation with the wanted picture.

| seed | before the training | after it | the same glass, its 16 tiles shuffled | relief of the glass |
|---|---|---|---|---|
| 1 | 0.138 | **0.967** | 0.002 | 3.1 mm |
| 2 | 0.147 | **0.970** | 0.002 | 3.2 mm |
| 3 | 0.120 | **0.967** | -0.004 | 3.2 mm |
| 4 | 0.156 | **0.965** | 0.002 | 3.2 mm |

The shuffled pane has the same ripples in other places: the light is as uneven, but the cat is gone. In 50 heights per seed the slopes by hand
and by nudging differ by less than 0.0000001; the largest slope is between 0.017 and 0.034.

The light under the pane of seed 2:

```
::-------::..     ...:::::::::::::::::::::....      .::-------::
--------::::::::::::::::::::::::::::::::::::::::::----::--------
-----:::::::-==-::::::::::::::::::::::::::::::::--=-:::::::-----
---:::::::::-@@-::.:::::::::::::::::::::::::::::=%@-:::::::::---
:-::::::::::-@@@-:::::::::::::::::::::::::::::::@@@-:::::::::--:
.-:::::::::::@@@+::::::::::::::::::::::::::::::*@@@-::::::::::-.
 :-:::::::::-@@@@*::::::::::::::::::::::::::::+@@@@::::::::::-:
  --::::::::-@@@@@*::::::::::::::::.:::..::::*@@@@@-:::::::::-:
  .-:::::::-@@@@@@@-:::::::::::::::::::.::::-@@@@@@@-::::::::-.
   --:::::::@@@@@@@%---+**#@@@@@@@@@@***+--=%@@@@@@@-:::::::-:
   :::::::::@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@:::::::::
   :-:::::::@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@-:::::::.
   .-::::::-@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@-:::::::
    ::::::-@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@-::::::
    ::::::-@@@@@@@@@@#*+*#@@@@@@@@@@@@#*+*#@@@@@@@@@@-:::::.
    .:::::-@@@@@@@@@%::.::=@@@@@@@@@@=:.:::@@@@@@@@@@-:::::.
    .:::::-@@@@@@@@@@:....:@@@@**@@@@:...::@@@@@@@@@@-::::-.
    ::::::-@@@@@@@@@@:...::@@@@*+@@@@:...::@@@@@@@@@@-::::-.
     :::::-@@@@@@@@@@=:::+@@@@@@@@@@@@+:::=@@@@@@@@@@-:::::.
    .:::::-@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@:::::::
    ::::::-+@@@@@@@@@@@@@@@@@%*++*%@@@@@@@@@@@@@@@@@+:::::::
   .-:::.::-@@@@@@@@@@@@@@@@@%+--+@@@@@@@@@@@@@@@@@@-::::::::
   -::::::::-+@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@+-::::::::-
  .-:::::::::-*@@@@@@@@--%@@@@=--+@@@@%--@@@@@@@@*-:::::::::-.
  -::::::::::::-*@@@@@@@*+++*#==++**++=*@@@@@@@*-:::::::::::::
 :-::::::::::::::-+#@@@@@@#**@@@@@@**#@@@@@@#+-::::::::::::::-.
.--:::::::::::::::::-***@@@@@@@@@@@@@@@@**+-:::::::::::::::::--
:-::::::::::::::::::::::-:-+*********---:::::.:::::::::::::::--:
----:::::::::::::::::::::::--:---::-::::::::::::::::::::::::----
----:::::::::::::::::::::::.. .........:::::::::::::::::::----==
-------::::::::--:..                      ..::::-:::-::::-------
--------::-:....                                  ..::::------::
```

The same recipe works for other physics: when the last step to the error is not a layer, compute its slope for the network's output yourself.
[TinyNeRF](../TinyNeRF) does this for a camera, and [FourierFeaturesSpectralBias](../FourierFeaturesSpectralBias) shows why the place goes in as waves.

## Run

```bash
ClearGlassPicture [SEED [STEPS]]
```

`STEPS` is the number of training steps (600). About two minutes on one CPU core. Besides the text it writes `ClearGlassPicture.pgm`: the wanted
picture, then the light before the training, after it, and with the tiles shuffled, and the page `ClearGlassPicture.html`. For another picture, change the function `Cat`.

## Files

- `ClearGlassPicture.lpr`: the glass, the light, the training, the test and the data of the page.
- `glassview.js`, `glassview.css`: draw the page, follow the rays and teach the visitor's glass, with the parts of [examples/shared](../shared). `glassview.rc` puts
  them into `glassview.res`.

Reference for real panes, made with another method: Schwartzburg, Testuz, Tagliasacchi and Pauly (2014),
[*High-contrast Computational Caustic Design*](https://doi.org/10.1145/2601097.2601200).
