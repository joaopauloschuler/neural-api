/*
 * cutout.js -- the Cut Out screen: its Picture mode on the shared picture screen
 * (picture-screen.js): POST /api/cutout removes the background of the chosen
 * picture (an RGBA PNG of its size), which the page shows and saves over a chosen
 * colour or picture (background-choice.js); the limits come from "limits" of the cutout
 * model in GET /api/checkpoints/<id>. A model with "takes_words" cuts out what the
 * user names in #cutout-words. Results: GET /api/outputs/cutout. Its
 * Video mode (#cutout/video) is video-mode.js with POST /api/cutout/video: an MP4
 * over the chosen colour and, when ffmpeg can, a see-through WebM.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var saveError = webui.byId('cutout-save-error');
  var wordsInput = webui.byId('cutout-words');
  var takesWords = false;       // the chosen model cuts out what the words name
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
    // The words stay typed while a model without words is chosen, but are not sent.
    requestFields: function () {
      return takesWords ? { words: wordsInput.value.trim() } : {};
    },
    formProblem: function () {
      return takesWords && !wordsInput.value.trim() ? 'Type what to cut out.' : '';
    },
    readForm: function () {
      return { words: wordsInput.value };
    },
    writeForm: function (values) {
      wordsInput.value = typeof values.words === 'string' ? values.words : '';
    },
    detailWords: function (output) {
      return (output.settings || {}).words;
    },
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

  // " <purpose>, choose <the first model that isWanted> under Model.", or '' without such a model.
  function pointerTo(purpose, isWanted) {
    var store = webui.checkpoints;
    var other = store.byTask('cutout').filter(isWanted)[0];
    // "More models" shows with the model choice, so not before a model is on disk.
    return !other ? '' : ' ' + purpose + ', choose ' + other.name + (other.disk_state === 'on_disk' ? ' under Model.'
      : store.onDisk('cutout').length ? ' in More models.' : ' in Models.');
  }

  // What the model is good at: the words' target; people (the one that also takes videos); or any main subject.
  function modelNote(entry) {
    if (entry.takes_words) {
      return 'Cuts out what you name. Edges are softer than with the other models.' +
        ' It can also pick something that only looks similar.';
    }
    var wordsPointer = pointerTo('To cut out what you name', function (candidate) {
      return candidate.takes_words;
    });
    if (!entry.takes_video) {
      return 'Cuts out the main subject: a person, an animal or a thing. Slower' +
        (entry.ram_bytes ? ', and needs about ' + webui.formatBytes(entry.ram_bytes) + ' of memory.' : '.') + wordsPointer;
    }
    return 'Works best on pictures of people.' + pointerTo('For animals and things', function (candidate) {
      return !candidate.takes_video && !candidate.takes_words;
    }) + wordsPointer;
  }

  webui.byId('screen-cutout').addEventListener('webui:checkpoint', function (event) {
    var entry = event.detail.entry;
    if (entry) {
      webui.setTextIfChanged(webui.byId('cutout-people-note'), modelNote(entry));
      takesWords = Boolean(entry.takes_words);
      webui.byId('cutout-words-field').hidden = !takesWords;
      pictureScreen.taskScreen.validate();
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
