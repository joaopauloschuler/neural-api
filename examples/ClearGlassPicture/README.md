# Can clear glass draw a cat?

![The page: light falls through a clear glass and draws a cat on the table](ClearGlassPicture.png)

Light that falls through a flat glass makes a plain bright patch on the table. You want a cat there, but you may not paint on the glass. You can only
make its surface a little higher here and a little lower there. And clear glass cannot hold light back: it can only send it somewhere else.

A small neural network decides how high the glass is at each place, and learns from where the light lands. After its practice the glass is still
clear, but its ripples of about 3 mm send the light to where the cat is bright. Held much lower or much higher, the same glass draws badly, and when it is
cut into 16 tiles that change places, the cat is gone.

The program writes `ClearGlassPicture.html`, which tells this step by step. The browser bends 262,144 rays anew for every move. At the end visitors
move the glass and the light, and draw a picture of their own, for which a smaller network learns a glass in the browser in about a minute.

- **The glass** is simulated: 100 x 100 mm of acrylic glass (refractive index 1.49), 5 mm thick, 250 mm above the table, shaped top, flat underside.
  The rays bend by its slopes; that its thickness also varies by up to 3 mm is left out of their path.
- **The network**: a place on the glass goes in, as sines and cosines of 80 random waves; the height of the glass there comes out. Two
  layers of 48 tanh units, 10,032 weights, as 1x1 convolutions over a grid of places.
- **One round**: 16,384 parallel rays bend at both faces by Snell's law, and each leaves its light on four pixels of the table. The
  picture is compared with the wanted one at five sizes, coarse to fine, plus a price on sharply curved glass.
- **The gradient** is written by hand: from the pixels through the landing places, Snell's law and the slopes of the glass to the heights.
  `BackpropagateFromOutputError` hands it to the network. The program first compares it with 50 nudged heights and warns if they differ.
- **The test**: 262,144 rays at other places than in the practice. *Likeness* is the correlation with the wanted picture.

| likeness to the wanted cat | this run | 4 trainings |
|---|---|---|
| before the practice | 0.138 | 0.120 to 0.156 |
| after the practice | 0.967 | 0.965 to 0.970 |
| the same glass, its 16 tiles shuffled | 0.002 | -0.004 to 0.002 |

The program prints:

```
Can clear glass draw a cat?

The problem
  Light that falls through a flat glass makes a plain bright patch on the table. You want
  a cat there, but you may not paint on the glass. You can only make its surface a little
  higher here and a little lower there. Every ripple sends light somewhere else.

The practice (two to five minutes)
  A small neural network decides how high the glass is at each place. In each of 600
  rounds the program sends 16,384 rays through this simulated glass, looks where they
  land, and changes every ripple a little to bring the light closer to the wanted cat.
  Likeness to the wanted cat (1: just as wanted, 0: nothing in common):

    after round   60    0.26
    after round  180    0.52
    after round  300    0.62
    after round  600    0.97

The test
  Left: light of the finished glass. Right: the same glass, cut into 16 shuffled tiles.

    =-::::+=::::::::::::::::++::::--      ====+*- =+::::--:-:::::::=%*#@@@
    :-::::*@-::::::::::::::-@*::::::      @@@@@@- %*:::::---::::::::@@@@@=
     :::::*@@-::::::::::::-@@*:::::.      @@%==#+-@*:::::-----::::. @%%@@*
     :::::@@@%--=+****+=--%@@@:::::       #@*.:+*%@@::::-:===--::.  #@%+##
     .::::@@@@@@@@@@@@@@@@@@@@::::.       @@@#*%#@@@::::. =-::::+-  -=*#%#
      :::=@@@@@@@@@@@@@@@@@@@@=:::        =@@@@@#@@@=:::  :-::::*% .::::.:
      :::*@@@@#-=%@@@@%==#@@@@*:::        #@@%%@*@@@*:::   :::::*@-       
      .::*@@@@*:.+@##@*.:+@@@@*:::        ##+#@#+@@@*:::   :::::@@@:::::::
      .::*@@@@%*#@@@@@@#*%@@@@*::.        %%#*=-#@@@*::.   .::::@@@*::::::
      :::-@@@@@@@@@++@@@@@@@@@-::.        :::::-@@@@-::.    :::=@@@@::::::
     .::::-@@@@%%@@##@@%%@@@@-::::.            .@@@-::::.   :::*@@@@::::::
     -::::::+%@@%+####+#@@%+::::::-.      :::::=@*-:::::-.  .::*@@@@--=+*+
    :-::::::::-=*#%%%%#*=-::::::::::      ::::::-=-:::::::  .::*@@@@@@@@@@
    --::::::::::::.::::::::::::::--=      ::::::-+=::::--=  :::-@@@@@@@@@@

    height above the table                      likeness
    25 cm, before the practice                      0.14
    25 cm, after the practice                       0.97
     2 cm, the same glass                           0.38
    45 cm, the same glass                           0.45
    25 cm, the same glass, its tiles shuffled       0.00

What follows
  Clear glass can draw: ripples of 3.1 mm, on a glass 100 mm wide, send the light to where
  the cat is bright. Much lower or much higher than planned, the same glass draws badly.
  And it needs its ripples in their places.

Open this page in a browser: ClearGlassPicture.html
Press ENTER to quit
```

The same recipe works for other physics: when the last step to the error is not a layer, compute its slope for the network's output yourself.
[TinyNeRF](../TinyNeRF) does this for a camera, and [FourierFeaturesSpectralBias](../FourierFeaturesSpectralBias) shows why the place goes in as waves.

## Run

```bash
ClearGlassPicture [SEED [STEPS]]
```

`STEPS` is the number of rounds (600). Two to five minutes on one CPU core. Besides the text it writes `ClearGlassPicture.pgm`: the wanted
picture, then the light before the practice, after it, and with the tiles shuffled, and the page `ClearGlassPicture.html`. For another picture, change the function `Cat`.

## Files

- `ClearGlassPicture.lpr`: the glass, the light, the training, the test and the data of the page.
- `glassview.js`, `glassview.css`: draw the page, follow the rays and teach the visitor's glass, with the parts of [examples/shared](../shared). `glassview.rc` puts
  them into `glassview.res`.

Reference for real glasses of this kind, made with another method: Schwartzburg, Testuz, Tagliasacchi and Pauly (2014),
[*High-contrast Computational Caustic Design*](https://doi.org/10.1145/2601097.2601200).
