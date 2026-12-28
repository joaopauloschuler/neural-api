/*
 * picture-several.js -- 2 to 20 pictures at once on Image Enlarge, Cut Out, Colorize, Find Objects, Blur
 * Background and Describe Pictures (picture-screen.js): what the list of files (file-several.js) needs to know about
 * pictures. See docs/CLIENT.md "Picture screens".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var pictures = webui.imageChoice;

  // config: prefix, words (of the picture screen), limits(), resultSize(width, height), canMakeSmaller,
  // busyText(), onOpen(), onChange() (the last three: see file-several.js).
  function createPictureSeveral(config) {

    function isAboveLimits(row) {
      return pictures.tooLargeText(row.width, row.height, config.limits()) !== '';
    }

    function problemText(row) {
      if (isAboveLimits(row)) {
        return config.canMakeSmaller ? '' : pictures.tooLargeText(row.width, row.height, config.limits());
      }
      return pictures.tooManyBytesText(row.isSentAsIs ? row.file.size : 0, config.limits());
    }

    // "640 × 480 → 1280 × 960"; "2508 × 1672 · made smaller from 6000 × 4000" for a picture above the limits.
    function detailText(row) {
      var size = pictures.sizeText(row.width, row.height);
      if (isAboveLimits(row)) {
        var smaller = pictures.sizeWithinLimits(row.width, row.height, config.limits());
        return pictures.sizeText(smaller.width, smaller.height) + ' · made smaller from ' + size;
      }
      var result = config.resultSize(row.width, row.height);
      return size + (result ? ' → ' + pictures.sizeText(result.width, result.height) : '');
    }

    // name: as the refusal says it, '' where the caller names the picture.
    function openPicture(row, name) {
      return pictures.readPicture(row.file).catch(function () {
        throw new Error(pictures.unreadableText(name));
      });
    }

    async function readRow(row) {
      var picture = await openPicture(row, row.sentName);
      row.width = picture.bitmap.width;
      row.height = picture.bitmap.height;
      row.isSentAsIs = picture.isSentAsIs;
      picture.bitmap.close();
    }

    async function makeBody(row, fields) {
      var picture = await openPicture(row, '');
      try {
        var blob = await pictures.blobWithinLimits(row.file, picture, config.limits());
      } finally {
        picture.bitmap.close();
      }
      var reply = await webui.fileChoice.uploadBlob('/api/uploads', blob);
      return Object.assign(row.sentName ? { upload: reply.upload.id, name: row.sentName } : { upload: reply.upload.id },
        fields);
    }

    return webui.createFileSeveral({
      prefix: config.prefix,
      noun: 'image',
      nouns: 'images',
      words: config.words,
      busyText: config.busyText,
      onOpen: config.onOpen,
      onChange: config.onChange,
      readRow: readRow,
      problemText: problemText,
      detailText: detailText,
      makeBody: makeBody
    });
  }

  webui.createPictureSeveral = createPictureSeveral;
})();
