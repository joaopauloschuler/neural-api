// The Sort Texts screen: a chat model puts each text of a list into one of the user's categories
// (POST /api/sort-texts). webui.textJob sends the texts, follows the job and shows the saved tables; this script has the
// categories, the rows and the CSV file. Texts and names are inserted as text. See docs/CLIENT.md "Sort Texts".
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var charCount = webui.textList.charCount;
  var textCell = webui.csvFile.textCell;
  var plainCell = webui.csvFile.plainCell;

  var UNSURE_BELOW = 0.5;
  var TOO_LONG_TEXT = 'Too long for this model';
  var ANSWER_NAMES = ['Category', 'Confidence (%)', 'Unsure', 'Corrected'];   // of the saved file

  var categoryList = byId('sort-texts-categories');
  var carefulBox = byId('sort-texts-careful');
  var unsureBox = byId('sort-texts-unsure');

  var categoryLimits = { min_categories: 2, max_categories: 26 };   // until GET /api/sort-texts is answered
  var job = webui.textJob.create('sort-texts', {
    jobKind: 'sort_texts',
    path: '/api/sort-texts',
    words: {
      doneWord: 'sorted',
      smallerHint: 'Sort them in smaller lists.',
      afterDownload: 'Sort texts turns on when the download finishes.',
      lost: 'The program was restarted before the end. Sort them again.',
      notDone: 'The texts were not sorted.',
      partlyDone: 'The texts were not all sorted.',
      heading: 'Sorted texts',
      headingBefore: 'Sorted texts from before'
    },
    settings: settings,
    settingsProblem: categoriesProblem,
    onLimits: function (limits) {
      categoryLimits = limits;
      categories.render();
    },
    draw: drawTable,
    drawRow: drawRow,
    cell: categoryCell,
    reuse: reuseCategories,
    savedRows: savedRows,
    csvName: 'sorted-texts'
  });
  var categories = webui.textJob.createEntries({
    list: categoryList,
    templateId: 'tpl-sort-category',
    noun: 'categories',
    addButton: byId('sort-texts-add-category'),
    min: function () { return categoryLimits.min_categories; },
    max: function () { return categoryLimits.max_categories; },
    mostText: function (most) { return 'Up to ' + most + ' categories can be used at once.'; },
    label: labelCategory,
    onChange: onCategoryCount
  });

  // ---------------------------------------------------------------- the categories

  function readCategories() {
    return categories.rows().map(function (row) {
      return { name: row.querySelector('[data-part="name"]').value.trim(),
        description: row.querySelector('[data-part="description"]').value.trim() };
    });
  }

  function labelCategory(row, number) {
    row.querySelector('[data-part="name"]').setAttribute('aria-label', 'Name of category ' + number);
    row.querySelector('[data-part="description"]').setAttribute('aria-label', 'Description of category ' + number + ' (optional)');
    row.querySelector('[data-action="remove"]').setAttribute('aria-label', 'Remove category ' + number);
  }

  function onCategoryCount() {
    byId('sort-texts-careful-hint').textContent = 'Reads each text once per category, with the categories in another order each time.' +
      ' Takes about ' + categories.rows().length + ' times as long.';
    job.renderForm();
  }

  function categoriesProblem(limits) {
    var named = readCategories();
    var seenNames = {};
    for (var categoryPos = 0; categoryPos < named.length; categoryPos++) {
      var category = named[categoryPos];
      var number = categoryPos + 1;
      var key = ' ' + category.name.toLowerCase();
      if (!category.name) {
        return 'Category ' + number + ' has no name. Type one' +
          (named.length > limits.min_categories ? ', or remove the category.' : '.');
      }
      if (charCount(category.name) > limits.max_name_chars) {
        return 'The name of category ' + number + ' is longer than ' + limits.max_name_chars + ' characters. Shorten it.';
      }
      if (seenNames[key]) {
        return 'Two categories have the name "' + category.name + '". Give each category its own name.';
      }
      if (charCount(category.description) > limits.max_description_chars) {
        return 'The description of "' + category.name + '" is longer than ' + limits.max_description_chars + ' characters. Shorten it.';
      }
      seenNames[key] = true;
    }
    return '';
  }

  function settings() {
    return { careful: carefulBox.checked, categories: readCategories().map(function (category) {
      return category.description ? category : { name: category.name };
    }) };
  }

  function reuseCategories(table, opener) {
    var items = table.categories.map(function (name, categoryPos) {
      return { name: name, description: table.descriptions[categoryPos] || '' };
    });
    categories.reuse(items, readCategories().filter(function (category) {
      return category.name || category.description;
    }), function (row, category) {
      row.querySelector('[data-part="name"]').value = category.name;
      row.querySelector('[data-part="description"]').value = category.description;
    }, opener).then(function (isDone) {
      if (isDone) {
        carefulBox.checked = Boolean(table.careful);
      }
    });
  }

  // ---------------------------------------------------------------- the table

  function isCorrected(row) {
    return row.corrected !== undefined;
  }

  function isUnsure(row) {
    return !isCorrected(row) && (row.confidence === null || row.confidence < UNSURE_BELOW);
  }

  // The model's confidence says nothing about the user's category.
  function hasConfidence(row) {
    return !isCorrected(row) && row.confidence !== null;
  }

  // Rounded down, so that a row below 50% never reads 50%. The server sends four decimals.
  function percentOf(row) {
    return Math.floor(Math.round(row.confidence * 10000) / 100);
  }

  function categoryText(row, table) {
    var category = isCorrected(row) ? row.corrected : row.category;
    return category === null ? TOO_LONG_TEXT : table.categories[category];
  }

  function tableRow(row, rowPos, table, canCorrect) {
    var element = document.createElement('tr');
    element.dataset.row = rowPos;
    [row.text, categoryText(row, table), hasConfidence(row) ? percentOf(row) + '%' : '–'].forEach(function (text, columnPos) {
      var cell = document.createElement('td');
      if (columnPos === 1 && canCorrect) {
        cell.appendChild(webui.cellEdit.createButton(text, 0, isCorrected(row)));
      } else {
        cell.textContent = text;
      }
      element.appendChild(cell);
    });
    element.lastChild.className = 'text-end';
    element.classList.toggle('is-unsure', isUnsure(row));
    return element;
  }

  function categoryCell(table, rowPos) {
    var row = table.rows[rowPos];
    var value = isCorrected(row) ? row.corrected : row.category;
    var choices = table.categories.map(function (name, categoryPos) {
      return { text: name, value: categoryPos };
    });
    return {
      name: 'Category',
      type: 'choice',
      choices: value === null ? [{ text: 'Choose a category' }].concat(choices) : choices,
      value: value,
      isCorrected: isCorrected(row),
      modelText: row.category === null ? TOO_LONG_TEXT : table.categories[row.category],
      // The user can say that an unsure answer is right.
      canConfirm: !isCorrected(row)
    };
  }

  function detailText(table) {
    var unsureCount = table.rows.filter(isUnsure).length;
    byId('sort-texts-unsure-count').textContent = unsureCount.toLocaleString('en-US') + ' of ' +
      table.rows.length.toLocaleString('en-US');
    filterRows(table);
    return [
      webui.textJob.countText(table.rows.length, table.text_count),
      table.model.name, table.careful ? 'more careful' : ''
    ].filter(Boolean).join(' · ');
  }

  function drawTable(table, canCorrect, isReread) {
    var body = byId('sort-texts-rows');
    body.replaceChildren.apply(body, table.rows.map(function (row, rowPos) {
      return tableRow(row, rowPos, table, canCorrect);
    }));
    if (!isReread) {
      body.closest('.classifiers-table-box').scrollTop = 0;
      unsureBox.checked = false;
    }
    return detailText(table);
  }

  // A row corrected while only the unsure ones show stays until the filter changes.
  function drawRow(table, rowPos) {
    var element = tableRow(table.rows[rowPos], rowPos, table, true);
    element.classList.add('is-just-corrected');
    byId('sort-texts-rows').children[rowPos].replaceWith(element);
    return detailText(table);
  }

  function filterRows(table) {
    var body = byId('sort-texts-rows');
    body.classList.toggle('is-unsure-only', unsureBox.checked);
    byId('sort-texts-no-unsure').hidden = !unsureBox.checked || table.rows.some(isUnsure) ||
      body.querySelector('.is-just-corrected') !== null;
  }

  function onFilterChange() {
    byId('sort-texts-rows').querySelectorAll('.is-just-corrected').forEach(function (row) {
      row.classList.remove('is-just-corrected');
    });
    filterRows(job.keptTable.drawnTable());
    job.keptTable.updateTabStop();
  }

  function savedRows(table) {
    function answerCells(row) {
      return [textCell(categoryText(row, table)),
        hasConfidence(row) ? webui.csvFile.numberCell(String(percentOf(row)), percentOf(row)) : plainCell(''),
        plainCell(isUnsure(row) ? 'Yes' : 'No'), plainCell(isCorrected(row) ? 'Yes' : 'No')];
    }
    return table.source ? webui.textJob.sourceSavedRows(table, ANSWER_NAMES, answerCells)
      : [['Text'].concat(ANSWER_NAMES).map(plainCell)].concat(table.rows.map(function (row) {
        return [textCell(row.text)].concat(answerCells(row));
      }));
  }

  categoryList.addEventListener('input', job.renderForm);
  unsureBox.addEventListener('change', onFilterChange);

  categories.add();
  categories.add();
  categories.render();
  job.start();
})();
