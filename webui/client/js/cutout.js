/*
 * cutout.js -- the Cut Out screen: its Picture mode on the shared picture screen
 * (picture-screen.js): POST /api/cutout removes the background of the chosen
 * picture (an RGBA PNG of its size), which the page shows and saves over a chosen
 * colour or picture (background-choice.js); the limits come from "limits" of the cutout
 * model in GET /api/checkpoints/<id>. Results: GET /api/outputs/cutout. Its
 * Video mode (#cutout/video) is video-mode.js with POST /api/cutout/video: an MP4
 * over the chosen colour and, when ffmpeg can, a see-through WebM.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var saveError = webui.byId('cutout-save-error');
  var shownOutputId = '';

  // Saves output over the chosen background as "photo-cutout-white.png" or "photo-cutout-picture.png"; false leaves "See-through" to the link.
  function saveOverBackground(output, seeThroughName) {
    var background = backgroundChoice.chosen();
    webui.setAlertText(saveError, '');
    if (!background.name) {
      return false;
    }
    webui.imageChoice.pngOverBackground(output.url, background).then(function (blob) {
      webui.taskScreen.saveBlob(blob, webui.imageChoice.fileNameOver(seeThroughName, background, '.png'));
    }).catch(function (error) {
      window.console.warn('Cut Out: the image could not be saved with a background', error);
      webui.setAlertText(saveError,
        'The image could not be saved with this background. Choose See-through, then press Save image again.');
    });
    return true;
  }

  var pictureScreen = webui.createPictureScreen({
    prefix: 'cutout',
    task: 'cutout',
    kind: 'cutout',
    endpoint: '/api/cutout',
    // The cut-out itself, over the checkerboard.
    isCardShowingInput: false,
    // No "Cut out again": the server multiplies the alphas, so a second pass only erodes soft edges.
    hasAgainAction: false,
    canMakeSmaller: true,
    canCrop: true,
    showsModelName: true,
    saveResult: saveOverBackground,
    background: function () {
      return backgroundChoice.chosen();
    },
    // A failed save belongs to the cut-out that was shown.
    renderAnswer: function (output) {
      if (output.id !== shownOutputId) {
        shownOutputId = output.id;
        webui.setAlertText(saveError, '');
      }
    },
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

  var backgroundChoice = webui.createBackgroundChoice({
    prefix: 'cutout',
    firstItem: { name: '', label: 'See-through' },
    onChange: function (background) {
      webui.setAlertText(saveError, '');
      pictureScreen.compareView.setBackground(background);
      pictureScreen.jpegSave.backgroundChanged();
    }
  });

  // What the model is good at: one that also takes videos is made for people, the others for any main subject.
  function modelNote(entry) {
    if (!entry.takes_video) {
      return 'Cuts out the main subject: a person, an animal or a thing. Slower' +
        (entry.ram_bytes ? ', and needs about ' + webui.formatBytes(entry.ram_bytes) + ' of memory.' : '.');
    }
    var store = webui.checkpoints;
    var other = store.byTask('cutout').filter(function (candidate) {
      return !candidate.takes_video;
    })[0];
    // "More models" shows with the model choice, so not before a model is on disk.
    return 'Works best on pictures of people.' + (!other ? '' : ' For animals and things, choose ' + other.name +
      (other.disk_state === 'on_disk' ? ' under Model.'
        : store.onDisk('cutout').length ? ' in More models.' : ' in Models.'));
  }

  webui.byId('screen-cutout').addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry) {
      webui.setTextIfChanged(webui.byId('cutout-people-note'), modelNote(entry));
    }
    if (entry && entry.limits) {
      backgroundChoice.renderColours(entry.limits.backgrounds);
    }
  });

  webui.createVideoMode({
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
