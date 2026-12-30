/*
 * enlarge.js -- the Image Enlarge screen: its Picture mode on the shared picture
 * screen (picture-screen.js): POST /api/upscale makes the chosen picture twice as
 * wide and twice as tall; the limits and the scale come from "limits" of the
 * upscale model in GET /api/checkpoints/<id>. Results: GET /api/outputs/upscale.
 * Its Video mode (#enlarge/video) is video-mode.js with POST /api/upscale/video.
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
    canCrop: true,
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

  window.webui.createVideoMode({
    screenName: 'enlarge',
    prefix: 'enlarge-video',
    task: 'upscale',
    kind: 'video_upscale',
    endpoint: '/api/upscale/video',
    resultSize: function (upload, limits) {
      var scale = (limits && limits.scale) || 2;
      return { width: upload.width * scale, height: upload.height * scale };
    },
    hasBackgrounds: false,
    words: {
      taker: 'Image Enlarge',
      doing: 'Enlarging the video',
      done: 'enlarged',
      fileSuffix: 'enlarged',
      submitLabel: 'Enlarge video',
      noun: 'enlarged video',
      nouns: 'enlarged videos',
      unusableTitle: 'Video Enlarge cannot run.'
    }
  });
})();
