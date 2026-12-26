/*
 * home-file.js -- the file area on Home: one file chosen, dropped or pasted shows the
 * tools that take its type; a press opens the tool's screen and hands the file to it
 * (webui.fileTargets, filled by the screens). See docs/CLIENT.md "Home".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // Tested on the file's MIME type, on ".<extension>" when the browser gives no type.
  // A WebM (or Ogg) video counts as a sound: Transcribe and Check a Sound read it, the Video modes do not.
  var KINDS = [
    { name: 'picture', pattern: /^image\/|^\.(png|jpe?g|webp|gif|bmp|avif)$/i },
    { name: 'video', pattern: /^video\/(mp4|quicktime|x-m4v)$|^\.(mp4|m4v|mov)$/i },
    { name: 'sound', pattern: /^audio\/|^video\/(webm|ogg)$|^\.(wav|mp3|aac|m4a|opus|flac|ogg|webm)$/i }
  ];
  // Tested on ".<extension>" alone: a browser can give a .csv file the MIME type of an old Excel file.
  var TABLE_EXTENSION = /^\.(csv|tsv|xlsx|xlsm)$/i;
  var OLD_EXCEL_EXTENSION = /^\.xls$/i;
  var ANY_TYPE = /^/;

  var screen = byId('screen-home');
  var area = byId('home-file');
  var fileInput = byId('home-file-input');
  var chooseButton = byId('home-file-choose');
  var toolButtons = Array.from(area.querySelectorAll('[data-file-target]'));
  var chosenFile = null;

  // ".csv"; '' without one.
  function extensionOf(file) {
    return (/\.[^.]*$/.exec(file.name) || [''])[0];
  }

  // The kind's name; '' for a file no tool of Home takes.
  function kindOf(file) {
    if (TABLE_EXTENSION.test(extensionOf(file))) {
      return 'table';
    }
    var type = file.type || extensionOf(file);
    var kind = KINDS.filter(function (candidate) {
      return candidate.pattern.test(type);
    })[0];
    return kind ? kind.name : '';
  }

  // A name with control or text-direction characters is not shown.
  function nameOf(file) {
    return webui.fileChoice.displayName(file.name) || 'Your file';
  }

  function showStatus(text) {
    webui.setTextIfChanged(byId('home-file-status'), text);
  }

  function render() {
    var kind = chosenFile ? kindOf(chosenFile) : '';
    area.setAttribute('data-state', chosenFile ? 'chosen' : 'empty');
    webui.setTextIfChanged(byId('home-file-name'), chosenFile ? nameOf(chosenFile) : '');
    toolButtons.forEach(function (button) {
      var target = webui.fileTargets[button.getAttribute('data-file-target')];
      var task = button.getAttribute('data-task');
      var videoEntry = /\/video$/.test(button.getAttribute('data-file-target')) ? webui.checkpoints.videoEntry(task) : null;
      button.hidden = button.getAttribute('data-file-kind').split(' ').indexOf(kind) < 0 ||
        Boolean(target.isOffered && !target.isOffered());
      if (task) {
        button.querySelector('.home-file-hint').hidden = !webui.checkpoints.reply ||
          (videoEntry ? webui.checkpoints.availabilityOf(videoEntry)
            : webui.checkpoints.availability(task)).state !== 'missing';
      }
    });
  }

  function setChosen(file, statusText) {
    var hadFocus = area.contains(document.activeElement);
    chosenFile = file;
    render();
    showStatus(statusText);
    if (file) {
      webui.announce(nameOf(file) + ': choose what to do with it.');
      toolButtons.filter(function (button) {
        return !button.hidden;
      })[0].focus();
    } else if (hadFocus) {
      chooseButton.focus();
    }
  }

  function takeFiles(files) {
    if (files.length > 1) {
      setChosen(null, 'Choose one file here. On their own screens, Enlarge, Cut Out, Colorize, ' +
        'Blur Background, Find Objects and Describe Pictures take several images, and Transcribe takes several sound files.');
    } else if (files.length === 1) {
      var isTaken = kindOf(files[0]) !== '';
      setChosen(isTaken ? files[0] : null, isTaken ? ''
        : OLD_EXCEL_EXTENSION.test(extensionOf(files[0])) ? webui.xlsxFile.OLD_FILE_TEXT
          : 'Home takes an image, an MP4 or MOV video, a sound file, or a CSV or Excel table.');
    }
  }

  function isShown() {
    return !screen.hidden;
  }

  chooseButton.addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    takeFiles(Array.from(fileInput.files));
    fileInput.value = '';
  });
  webui.fileChoice.wireFileDrop(screen, area, isShown, function (event) {
    takeFiles(Array.from(event.dataTransfer.files));
  });
  webui.fileChoice.wireFilePaste(isShown, ANY_TYPE, takeFiles);
  byId('home-file-cancel').addEventListener('click', function () {
    setChosen(null, '');
  });
  toolButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      var hash = button.getAttribute('data-file-target');
      var target = webui.fileTargets[hash];
      var file = chosenFile;
      var busyText = target.busyText();
      showStatus(busyText);
      if (!busyText) {
        // Cleared first, so that a double click hands the file over once.
        setChosen(null, '');
        webui.openScreen(hash, function () {
          target.choose(file);
        });
      }
    });
  });
  // A sentence about a busy screen is over once the user has been elsewhere.
  document.addEventListener('webui:route', function () {
    showStatus('');
  });
  webui.checkpoints.subscribe(render);
})();
