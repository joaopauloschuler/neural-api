/*
 * colorize.js -- the Colorize screen on the shared picture screen (picture-screen.js):
 * POST /api/colorize gives the chosen black-and-white picture colours; the limits come
 * from "limits" of the colorize model in GET /api/checkpoints/<id>. Results:
 * GET /api/outputs/colorize.
 */
(function () {
  'use strict';

  window.webui.createPictureScreen({
    prefix: 'colorize',
    task: 'colorize',
    kind: 'colorize',
    endpoint: '/api/colorize',
    isCardShowingInput: false,
    // No "Colorize again": the model sees only the lightness, which a result keeps.
    hasAgainAction: false,
    canMakeSmaller: true,
    canCrop: true,
    words: {
      taker: 'Colorize',
      compare: 'colorized',
      file: 'colorized',
      submitLabel: 'Colorize',
      failureTitle: 'The image was not colorized.',
      doneAnnouncement: 'The colorized image is ready.',
      deleteTitle: 'Delete this colorized image?',
      resultNoun: 'The colorized image',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'colorized images',
      alt: 'Colorized',
      outputName: 'Colorized image'
    }
  });
})();
