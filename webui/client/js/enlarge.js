/*
 * enlarge.js -- the Image Enlarge screen on the shared picture screen
 * (picture-screen.js): POST /api/upscale makes the chosen picture twice as wide
 * and twice as tall; the limits and the scale come from "limits" of the upscale
 * model in GET /api/checkpoints/<id>. Results: GET /api/outputs/upscale.
 */
(function () {
  'use strict';

  window.webui.createPictureScreen({
    prefix: 'enlarge',
    task: 'upscale',
    kind: 'upscale',
    endpoint: '/api/upscale',
    resultSize: function (width, height, limits) {
      var scale = (limits && limits.scale) || 2;
      return { width: width * scale, height: height * scale };
    },
    // The input has a quarter of the pixels.
    isCardShowingInput: true,
    hasAgainAction: true,
    words: {
      taker: 'Image Enlarge',
      resultSizeWords: 'enlarged to',
      compare: 'enlarged',
      file: 'enlarged',
      submitLabel: 'Enlarge',
      failureTitle: 'The image was not enlarged.',
      doneAnnouncement: 'The enlarged image is ready.',
      deleteTitle: 'Delete this enlarged image?',
      resultNoun: 'The enlarged image',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'enlarged images',
      alt: 'Enlarged',
      again: 'Enlarged again',
      againLabel: 'Enlarge again',
      outputName: 'Enlarged image'
    }
  });
})();
