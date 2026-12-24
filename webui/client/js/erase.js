/*
 * erase.js -- the Erase screen on the shared picture screen (picture-screen.js): the user
 * marks a thing in the chosen picture (picture-marking.js), POST /api/erase fills that part
 * from what is around it. Results: GET /api/outputs/erase. See docs/CLIENT.md "Erase".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var submitButton = byId('erase-submit');
  var picture = null;

  var marking = webui.createPictureMarking({
    prefix: 'erase',
    choice: function () {
      return picture.choice;
    },
    dialogWords: {
      title: 'Mark what to erase',
      hint: 'Paint over what should go: a little over its edges, and over its shadow.',
      markFirst: 'Mark what to erase first.'
    },
    markedText: 'The part is marked. Press Erase.',
    focusAfterMarking: submitButton,
    onChange: function () {
      marking.render();
      picture.taskScreen.validate();
    }
  });

  picture = webui.createPictureScreen({
    prefix: 'erase',
    task: 'erase',
    kind: 'erase',
    endpoint: '/api/erase',
    isCardShowingInput: false,
    hasAgainAction: true,
    isSinglePicture: true,
    canMakeSmaller: true,
    canCrop: true,
    waitingButtons: marking.buttons,
    secondUpload: marking.upload,
    onRestored: function (item, restoredItem) {
      if (marking.restore(item, restoredItem)) {
        marking.render();
      }
    },
    onChoice: function () {
      marking.closeForOtherPicture();
      marking.render();
    },
    formProblem: function () {
      return marking.chosen() ? '' : 'Mark what to erase first.';
    },
    focusAfterChoice: function () {
      return marking.markButton.hidden ? null : marking.markButton;
    },
    // "Erase more": the next thing to erase needs a marking of its own.
    onOutputChosen: function () {
      if (!marking.markButton.hidden) {
        marking.open();
      }
    },
    words: {
      taker: 'Erase',
      compare: 'erased',
      file: 'erased',
      submitLabel: 'Erase',
      failureTitle: 'Nothing was erased.',
      doneAnnouncement: 'The marked part was erased.',
      deleteTitle: 'Delete this image?',
      resultNoun: 'The image with an erased part',
      deletedAnnouncement: 'Image deleted.',
      keptNoun: 'images with an erased part',
      alt: 'With a part erased',
      again: 'Erased more',
      againLabel: 'Erase more',
      outputName: 'Image with an erased part'
    }
  });

  // The model's limits can refuse the chosen picture.
  byId('screen-erase').addEventListener('webui:checkpoint', marking.render);
})();
