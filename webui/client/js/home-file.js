/*
 * home-file.js -- the file area on Home: one file, or several pictures, chosen, dropped or pasted show the
 * tools that take them; a press opens the tool's screen and hands them to it
 * (webui.fileTargets, filled by the screens). See docs/CLIENT.md "Home".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // Tested on ".<extension>" alone: a browser can give a .csv file the MIME type of an old Excel file.
  var EXTENSION_KINDS = [
    { name: 'table', pattern: /^\.(csv|tsv|xlsx|xlsm)$/i },
    { name: 'document', pattern: /^\.(docx|docm|txt|md)$/i },
    { name: 'subtitle', pattern: /^\.(srt|vtt)$/i }
  ];
  // Tested on the file's MIME type, on ".<extension>" when the browser gives no type.
  // A WebM (or Ogg) video counts as a sound: Transcribe and Check a Sound read it, the Video modes do not.
  var KINDS = [
    { name: 'picture', pattern: /^image\/|^\.(png|jpe?g|webp|gif|bmp|avif)$/i },
    { name: 'video', pattern: /^video\/(mp4|quicktime|x-m4v)$|^\.(mp4|m4v|mov)$/i },
    { name: 'sound', pattern: /^audio\/|^video\/(webm|ogg)$|^\.(wav|mp3|aac|m4a|opus|flac|ogg|webm)$/i }
  ];
  var OLD_EXCEL_EXTENSION = /^\.xls$/i;
  var ANY_TYPE = /^/;
  var SEVERAL_TEXT = 'On their own screens, Enlarge, Cut Out, Colorize, Blur Background, Find Objects and Describe Pictures take ' +
    'several images';

  var screen = byId('screen-home');
  var area = byId('home-file');
  var fileInput = byId('home-file-input');
  var chooseButton = byId('home-file-choose');
  var toolButtons = Array.from(area.querySelectorAll('[data-file-target]'));
  var chosenFiles = [];         // one file, or several pictures

  // ".csv"; '' without one.
  function extensionOf(file) {
    return (/\.[^.]*$/.exec(file.name) || [''])[0];
  }

  // The kind's name; '' for a file no tool of Home takes.
  function kindOf(file) {
    var extension = extensionOf(file);
    return kindIn(EXTENSION_KINDS, extension) || kindIn(KINDS, file.type || extension);
  }

  function kindIn(kinds, tested) {
    var kind = kinds.filter(function (candidate) {
      return candidate.pattern.test(tested);
    })[0];
    return kind ? kind.name : '';
  }

  function refusalOf(file) {
    return OLD_EXCEL_EXTENSION.test(extensionOf(file)) ? webui.xlsxFile.OLD_FILE_TEXT
      : webui.textList.documentRefusal(file.name) ||
        'Home takes an image, an MP4 or MOV video, a sound file, a Word or text file, subtitles, or a CSV or Excel table.';
  }

  // A name with control or text-direction characters is not shown.
  function nameOf(file) {
    return webui.fileChoice.displayName(file.name) || 'Your file';
  }

  // "pictures" for several of them.
  function kindOfFiles(files) {
    return files.length === 1 ? kindOf(files[0])
      : files.length > 1 && files.every(function (file) { return kindOf(file) === 'picture'; }) ? 'pictures' : '';
  }

  function nameOfFiles(files) {
    return files.length === 1 ? nameOf(files[0]) : files.length > 1 ? files.length.toLocaleString('en-US') + ' pictures' : '';
  }

  function showStatus(text) {
    webui.setTextIfChanged(byId('home-file-status'), text);
  }

  function render() {
    var kind = kindOfFiles(chosenFiles);
    area.setAttribute('data-state', chosenFiles.length > 0 ? 'chosen' : 'empty');
    webui.setTextIfChanged(byId('home-file-name'), nameOfFiles(chosenFiles));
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

  function setChosen(files, statusText) {
    var hadFocus = area.contains(document.activeElement);
    chosenFiles = files;
    render();
    showStatus(statusText);
    if (files.length > 0) {
      webui.announce(nameOfFiles(files) + ': choose what to do with ' + (files.length === 1 ? 'it.' : 'them.'));
      toolButtons.filter(function (button) {
        return !button.hidden;
      })[0].focus();
    } else if (hadFocus) {
      chooseButton.focus();
    }
  }

  function takeFiles(files) {
    var isTaken = kindOfFiles(files) !== '';
    if (files.length > 1) {
      setChosen(isTaken ? files : [], isTaken ? SEVERAL_TEXT + '.'
        : 'Choose one file here, or several images for an animated GIF. ' + SEVERAL_TEXT + ', and Transcribe takes several sound files.');
    } else if (files.length === 1) {
      setChosen(isTaken ? files : [], isTaken ? '' : refusalOf(files[0]));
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
    setChosen([], '');
  });
  toolButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      var hash = button.getAttribute('data-file-target');
      var target = webui.fileTargets[hash];
      var files = chosenFiles;
      var busyText = target.busyText();
      showStatus(busyText);
      if (!busyText) {
        // Cleared first, so that a double click hands the file over once.
        setChosen([], '');
        webui.openScreen(hash, function () {
          target.choose(files[0], files);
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
