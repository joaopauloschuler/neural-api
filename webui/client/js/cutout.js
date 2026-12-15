/*
 * cutout.js -- the Cut Out screen on the shared picture screen (picture-screen.js):
 * POST /api/cutout removes the background of the chosen picture (an RGBA PNG of
 * its size); the limits come from "limits" of the cutout model in
 * GET /api/checkpoints/<id>. Results: GET /api/outputs/cutout.
 */
(function () {
  'use strict';

  window.webui.createPictureScreen({
    prefix: 'cutout',
    task: 'cutout',
    kind: 'cutout',
    endpoint: '/api/cutout',
    // The cut-out itself, over the checkerboard.
    isCardShowingInput: false,
    // No "Cut out again": the server multiplies the alphas, so a second pass only erodes soft edges.
    hasAgainAction: false,
    words: {
      taker: 'Cut Out',
      compare: 'cut out',
      file: 'cutout',
      submitLabel: 'Cut out',
      failureTitle: 'The background was not removed.',
      doneAnnouncement: 'The cut-out is ready.',
      deleteTitle: 'Delete this cut-out?',
      resultNoun: 'The cut-out',
      deletedAnnouncement: 'Cut-out deleted.',
      keptNoun: 'cut-outs',
      alt: 'Cut out',
      outputName: 'Cut-out image'
    }
  });
})();
