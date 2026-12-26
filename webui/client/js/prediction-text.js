/*
 * prediction-text.js -- the sentences about how good a small network is that predicts a value (webui.predictionText), from
 * the info of its output. Used by Predict a Column and Label Texts from Examples.
 * See docs/CLIENT.md "Prediction text".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var count = webui.textList.count;
  var amountText = webui.csvTable.amountText;
  var excerpt = webui.taskScreen.excerpt;

  // From this share of repeated texts on, the score says so.
  var REPEATED_SHARE = 0.2;

  // Never 100% or 0% for a share that is not.
  function percentText(share) {
    var percent = Math.round(share * 100);
    return (percent === 100 && share < 1 ? 99 : percent === 0 && share > 0 ? 1 : percent) + '%';
  }

  function constantText(info, mark) {
    return info.kind === 'number' ? info.baseline_value.replace(/[.,]/, mark) : '“' + excerpt(info.baseline_value, 60) + '”';
  }

  // Whether so many of the measured rows have a text that was learned from in another row that the score says less about
  // new texts.
  function isOftenRepeated(info) {
    return (info.held_out_repeated_rows || 0) >= REPEATED_SHARE * info.held_out_rows;
  }

  // mark: the decimal mark, for a number.
  function scoreText(info, mark) {
    var constant = constantText(info, mark);
    var isRepeated = isOftenRepeated(info);
    return info.kind === 'number'
      ? 'Off by ' + amountText(info.score, mark) + ' on average in ' + count(info.held_out_rows, 'row') + ' it had not seen. Always answering ' +
        constant + ' would be off by ' + amountText(info.baseline_score, mark) + '.'
      : 'Right in ' + percentText(info.score) + ' of ' + count(info.held_out_rows, 'row') +
        (isRepeated ? ' that it was tested on' : ' it had not seen') + '. Always answering ' + constant + ' would be right in ' +
        percentText(info.baseline_score) + '.' + (isRepeated ? ' ' + repeatedText(info) : '');
  }

  function repeatedText(info) {
    var repeatedCount = info.held_out_repeated_rows;
    return repeatedCount.toLocaleString('en-US') + ' of these rows ' + (repeatedCount === 1 ? 'has' : 'have') +
      ' a text that it also learned from, so this says less about new texts.';
  }

  // reasonText: the sentence why it may not be better than a constant answer.
  function qualityText(info, mark, reasonText) {
    return info.is_better ? scoreText(info, mark) : 'This did not work: the predictions are no better than always answering ' +
      constantText(info, mark) + '. ' + reasonText;
  }

  // minValueRows: a value that fewer rows have is not learned.
  function leftOutText(info, minValueRows) {
    var values = info.left_out_values || [];
    return values.length === 0 ? '' : 'Never predicted, because fewer than ' + minValueRows + ' rows have ' +
      (values.length === 1 ? 'it' : 'them') + ': ' + values.slice(0, 10).map(function (value) { return excerpt(value, 40); }).join(', ') +
      (values.length > 10 ? ' and ' + (values.length - 10) + ' more' : '') + '.';
  }

  // Whether output keeps what was learned, so that it can fill another file and answer for typed values.
  function hasPredictor(output) {
    return Boolean(output && output.network_url && output.encoder_url);
  }

  // Shows in element the output of the kind whose predictor filled this one; hides it for the predictor's own output.
  function renderPredictorNote(element, kind, output) {
    var predictor = (output.settings || {}).predictor;
    var link = document.createElement('a');
    element.hidden = !predictor;
    if (predictor) {
      link.href = webui.outputHash(kind, predictor.id);
      link.textContent = predictor.name || 'an earlier table';
      element.replaceChildren('Filled with the predictor of ', link,
        '. The figures are those of that predictor, measured when it was trained.');
    }
  }

  // Of the confidence in one answer, 0 to 1 with four decimals; rounded down.
  function percentOf(confidence) {
    return Math.floor(Math.round(confidence * 10000) / 100) + '%';
  }

  webui.predictionText = { percentOf: percentOf, scoreText: scoreText, qualityText: qualityText, leftOutText: leftOutText,
    hasPredictor: hasPredictor, renderPredictorNote: renderPredictorNote };
})();
