// The Sort Texts screen: a chat model puts each text of a list into one of the user's categories
// (POST /api/sort-texts). webui.textJob sends the texts, follows the job and shows the saved tables; this script has the
// categories, the rows and the CSV file. Texts and names are inserted as text. See docs/CLIENT.md "Sort Texts".
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var charCount = webui.textList.charCount;
  var csvText = webui.csvFile.quotedText;

  var UNSURE_BELOW = 0.5;
  var TOO_LONG_TEXT = 'Too long for this model';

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
    csvLines: csvLines,
    csvName: 'sorted-texts'
  });
  var categories = webui.textJob.createEntries({
    list: categoryList,
    templateId: 'tpl-sort-category',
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

  // ---------------------------------------------------------------- the table

  function isUnsure(row) {
    return row.confidence === null || row.confidence < UNSURE_BELOW;
  }

  // Rounded down, so that a row below 50% never reads 50%. The server sends four decimals.
  function percentOf(row) {
    return Math.floor(Math.round(row.confidence * 10000) / 100);
  }

  function categoryText(row, table) {
    return row.category === null ? TOO_LONG_TEXT : table.categories[row.category];
  }

  function tableRow(row, table) {
    var element = document.createElement('tr');
    [row.text, categoryText(row, table), row.confidence === null ? '–' : percentOf(row) + '%'].forEach(function (text) {
      var cell = document.createElement('td');
      cell.textContent = text;
      element.appendChild(cell);
    });
    element.lastChild.className = 'text-end';
    element.classList.toggle('is-unsure', isUnsure(row));
    return element;
  }

  function drawTable(table) {
    var body = byId('sort-texts-rows');
    var unsureCount = table.rows.filter(isUnsure).length;
    byId('sort-texts-unsure-count').textContent = unsureCount.toLocaleString('en-US') + ' of ' +
      table.rows.length.toLocaleString('en-US');
    body.replaceChildren.apply(body, table.rows.map(function (row) {
      return tableRow(row, table);
    }));
    body.closest('.classifiers-table-box').scrollTop = 0;
    unsureBox.checked = false;
    filterRows();
    return [
      webui.textJob.countText(table.rows.length, table.text_count),
      table.model.name, table.careful ? 'more careful' : ''
    ].filter(Boolean).join(' · ');
  }

  function filterRows() {
    var hasUnsure = job.keptTable.drawnTable().rows.some(isUnsure);
    byId('sort-texts-rows').classList.toggle('is-unsure-only', unsureBox.checked);
    byId('sort-texts-no-unsure').hidden = !unsureBox.checked || hasUnsure;
  }

  function csvLines(table) {
    return ['Text,Category,Confidence (%),Unsure'].concat(table.rows.map(function (row) {
      return [csvText(row.text), csvText(categoryText(row, table)), row.confidence === null ? '' : percentOf(row),
        isUnsure(row) ? 'Yes' : 'No'].join(',');
    }));
  }

  categoryList.addEventListener('input', job.renderForm);
  unsureBox.addEventListener('change', filterRows);

  categories.add();
  categories.add();
  categories.render();
  job.start();
})();
