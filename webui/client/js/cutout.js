/*
 * cutout.js -- the Cut Out screen: its Picture mode on the shared picture screen
 * (picture-screen.js): POST /api/cutout removes the background of the chosen
 * picture (an RGBA PNG of its size); the limits come from "limits" of the cutout
 * model in GET /api/checkpoints/<id>. Results: GET /api/outputs/cutout. Its
 * Video mode (#cutout/video) is video-mode.js with POST /api/cutout/video: an MP4
 * over the chosen colour and, when ffmpeg can, a see-through WebM.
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
    canMakeSmaller: true,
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

  window.webui.createVideoMode({
    screenName: 'cutout',
    prefix: 'cutout-video',
    task: 'cutout',
    kind: 'video_cutout',
    endpoint: '/api/cutout/video',
    // H.264 and VP9 take even sides: the server drops an odd last column or row.
    resultSize: function (upload) {
      var width = upload.width - upload.width % 2;
      var height = upload.height - upload.height % 2;
      return width !== upload.width || height !== upload.height ? { width: width, height: height } : null;
    },
    hasBackgrounds: true,
    panelId: 'cutout-checkpoint-panel',
    words: {
      taker: 'Cut Out',
      doing: 'Cutting out the video',
      done: 'cut out',
      fileSuffix: 'cutout',
      submitLabel: 'Cut out video',
      noun: 'cut-out video',
      nouns: 'cut-out videos',
      unusableTitle: 'Video Cut Out cannot run.'
    }
  });
})();
