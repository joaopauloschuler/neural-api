/*
 * picture-marking.js -- the marking of a part of the chosen picture, shared by the Image
 * screen (image.js) and Erase (erase.js): its buttons, and the PNG that mask-dialog.js makes
 * and the picture choice uploads as "mask_upload". See docs/CLIENT.md "Picture marking".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // config: see docs/CLIENT.md "Picture marking"; the ids are <prefix>-mask-mark, -mask-edit, -mask-remove, -mask-note.
  // The marking is a PNG File of the picture's size kept on the chosen item ("marking"), so another,
  // cropped, turned or smaller picture, which is another item, has none.
  function createPictureMarking(config) {
    var prefix = config.prefix;
    var markButton = byId(prefix + '-mask-mark');
    var editButton = byId(prefix + '-mask-edit');
    var removeButton = byId(prefix + '-mask-remove');
    var markingItem = null;     // the item shown in the marking dialog

    function chosenItem() {
      return config.choice().chosen();
    }

    function isOffered() {
      return chosenItem() !== null && (!config.isOffered || config.isOffered());
    }

    // The marking (a File) of the chosen picture while the screen takes one; null without one.
    function chosen() {
      return isOffered() && chosenItem().marking || null;
    }

    function render() {
      var item = chosenItem();
      var isMarked = chosen() !== null;
      var isReady = isOffered() && !config.choice().reason() && item.width > 0 && item.height > 0;
      markButton.hidden = !isReady || isMarked;
      byId(prefix + '-mask-note').hidden = !isReady || !isMarked;
    }

    // The user set (a File) or removed (null) the marking of the chosen picture; button takes the focus, or
    // "Change marking" when it cannot: Erase waits for its model, and is hidden while a job runs.
    function setMarking(marking, button, announcement) {
      chosenItem().marking = marking;
      config.onChange();
      (button.disabled || !button.offsetParent ? editButton : button).focus();
      webui.announce(announcement);
    }

    function open(opener) {
      var item = chosenItem();
      markingItem = item;
      webui.maskDialog.open(opener, { width: item.width, height: item.height,
        previewUrl: byId(prefix + '-choice-image').src }, item.marking || null, config.usedPart
        ? config.usedPart(item.width, item.height) : { left: 0, top: 0, width: item.width, height: item.height },
      config.dialogWords, function (marking) {
        markingItem = null;
        if (marking && chosenItem() === item) {
          setMarking(marking, config.focusAfterMarking || editButton, config.markedText);
        }
      }).catch(function (error) {
        markingItem = null;
        window.console.error('Picture marking: the marking could not be read', error);
        webui.announce('The marking could not be opened. Remove it, then mark the part again.');
      });
    }

    markButton.addEventListener('click', function () {
      open(markButton);
    });
    editButton.addEventListener('click', function () {
      open(editButton);
    });
    removeButton.addEventListener('click', function () {
      setMarking(null, markButton, 'The marking was removed.');
    });

    return {
      markButton: markButton,
      buttons: [markButton, editButton, removeButton],
      chosen: chosen,
      render: render,
      open: function () {
        open(markButton);
      },
      // Closes the dialog when another picture is chosen (pasted) over it.
      closeForOtherPicture: function () {
        if (markingItem && chosenItem() !== markingItem) {
          webui.maskDialog.close();
        }
      },
      // The marking comes back with its picture (onRestored of the picture choice); true when there is one.
      restore: function (item, restoredItem) {
        if (item.marking) {
          restoredItem.marking = item.marking;
        }
        return Boolean(item.marking);
      },
      // The secondUpload of the picture choice.
      upload: function () {
        var marking = chosen();
        return marking ? { file: marking, field: 'mask_upload', sending: 'Sending the marking…' } : null;
      }
    };
  }

  webui.createPictureMarking = createPictureMarking;
})();
