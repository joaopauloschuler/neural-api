/*
 * gif-view.js -- the GIF of a result and its button "Show still picture" / "Play", for Make an Animated GIF and
 * Moving 3D Photo. See docs/CLIENT.md "GIF view".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  // On #<prefix>-result-image and #<prefix>-motion of #screen-<prefix>. isPosterWhole: the poster has the size of the GIF.
  function createGifView(prefix, isPosterWhole) {
    var screen = byId('screen-' + prefix);
    var image = byId(prefix + '-result-image');
    var motionButton = byId(prefix + '-motion');
    var shownOutput = null;
    var isPlaying = true;
    var drawnMotion = '';          // what image shows: output id and still or playing

    // A canvas always gets the first picture of a GIF. source: an image that has the GIF.
    function drawStill(source, output) {
      image.src = webui.imageChoice.canvasOfSize(source, output.info.width, output.info.height).toDataURL('image/png');
    }

    // A small poster shows until the page has the first picture of the GIF in its full size.
    function showStill(output) {
      var stillMotion = drawnMotion;
      if (isPosterWhole) {
        image.src = output.poster_url;
        return;
      }
      if (image.getAttribute('src') === output.url && image.complete && image.naturalWidth > 0) {
        drawStill(image, output);
        return;
      }
      var gif = new window.Image();
      image.src = output.poster_url;
      gif.src = output.url;
      gif.decode().then(function () {
        if (drawnMotion === stillMotion) {
          drawStill(gif, output);
        }
      }).catch(function () {
        // The small still stays.
      });
    }

    // Shows the GIF or its still. A hidden screen loads neither: a GIF can have 30 MB.
    function showMotion() {
      if (!shownOutput || screen.hidden) {
        return;
      }
      var motion = shownOutput.id + (isPlaying ? ' playing' : ' still');
      webui.setTextIfChanged(motionButton.querySelector('[data-field="label"]'), isPlaying ? 'Show still picture' : 'Play');
      motionButton.querySelector('use').setAttribute('href', isPlaying ? '#icon-pause' : '#icon-play');
      if (motion === drawnMotion) {
        return;
      }
      drawnMotion = motion;
      image.style.setProperty('--gif-width', shownOutput.info.width);
      image.style.setProperty('--gif-height', shownOutput.info.height);
      if (isPlaying) {
        image.src = shownOutput.url;
      } else {
        showStill(shownOutput);
      }
    }

    // Another result plays, or starts with its still where the user asked for reduced motion.
    function show(output) {
      if (!shownOutput || shownOutput.id !== output.id) {
        isPlaying = !reducedMotion.matches;
      }
      shownOutput = output;
      showMotion();
    }

    motionButton.addEventListener('click', function () {
      isPlaying = !isPlaying;
      showMotion();
    });
    document.addEventListener('webui:route', showMotion);
    return { show: show };
  }

  webui.createGifView = createGifView;
})();
