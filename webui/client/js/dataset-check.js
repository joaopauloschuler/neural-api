// "Check every held-out picture" in View pictures: starts a classifier_check job of the shown dataset, follows it in
// webui.jobs and shows its counts. dataset-pictures.js calls show and hide.
(function () {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var store = webui.checkpoints;
  var byId = webui.byId;
  var section = byId('dataset-check');
  var controls = byId('dataset-check-controls');
  var select = byId('dataset-check-model');
  var start = byId('dataset-check-start');
  var running = byId('dataset-check-running');
  var stop = byId('dataset-check-stop');
  var errorAlert = byId('dataset-check-error');
  var stoppedLine = byId('dataset-check-stopped');
  var result = byId('dataset-check-result');
  var wrongFilter = byId('dataset-check-wrong-filter');
  var wrongTiles = byId('dataset-check-wrong-tiles');
  var wrongFiles = byId('dataset-check-wrong-files');
  var wrongShown = byId('dataset-check-wrong-shown');
  var wrongMore = byId('dataset-check-wrong-more');
  var WRONG_PER_STEP = 12;
  var STOPPED_TEXT = 'Check stopped. No result was kept.';
  var LOST_TEXT = 'The program restarted before the check ended. Check the pictures again.';
  var shown = null;   // the check of the open dialog: {dataset, job, ...}; null while it shows none

  function isRunning(job) {
    return Boolean(job) && webui.isActiveJob(job);
  }

  // The newest check of the dataset, started here or in another tab. A job the server no longer lists stays shown.
  function newestJob() {
    var listed = webui.jobs.jobs.filter(function (job) {
      return job.kind === 'classifier_check' && job.result && job.result.dataset_id === shown.dataset.id;
    })[0];
    return listed && (!shown.job || listed.id >= shown.job.id) ? listed : shown.job;
  }

  // The user's choice, else the model of the last check, else the one trained on this dataset, else Classify's.
  function modelToSelect(entries) {
    var checked = shown.job && shown.job.result.checkpoint;
    var selected = store.selected('classify');
    return [shown.chosenModelId, checked && checked.id, shown.suggestedModelId, selected && selected.id]
      .filter(function (id) {
        return entries.some(function (entry) { return entry.id === id; });
      })[0] || '';
  }

  function renderControls() {
    var entries = store.onDisk('classify');
    var optionsKey = JSON.stringify(entries.map(function (entry) { return [entry.id, entry.name]; }));
    if (shown.optionsKey !== optionsKey) {
      shown.optionsKey = optionsKey;
      select.replaceChildren.apply(select, entries.map(function (entry) {
        return new Option(entry.name, entry.id);
      }));
    }
    select.value = modelToSelect(entries);
    select.disabled = !entries.length;
    webui.setDisabledReason(start, 'model', !store.reply ? 'Reading the list of models…'
      : entries.length ? '' : 'Train a classifier first to check these pictures.');
  }

  function resultText(job) {
    var counts = job.result;
    return counts.checkpoint.name + ': ' + counts.correct_count.toLocaleString('en-US') + ' of ' +
      classifiers.count(counts.picture_count, 'held-out picture') + ' correct (' +
      classifiers.percentText(counts.correct_count / counts.picture_count) + ').';
  }

  // Lowest accuracy first; a class without held-out pictures has none and comes last.
  function showClassTable(counts, names) {
    var body = byId('dataset-check-classes');
    body.textContent = '';
    names.map(function (name, index) {
      var pictureCount = counts.class_counts[index];
      return { name: name, correct: counts.class_correct[index], pictures: pictureCount,
        accuracy: pictureCount ? counts.class_correct[index] / pictureCount : null };
    }).sort(function (rowA, rowB) {
      return (rowA.accuracy === null ? 2 : rowA.accuracy) - (rowB.accuracy === null ? 2 : rowB.accuracy);
    }).forEach(function (row) {
      classifiers.appendTableRow(body, [row.name, row.correct.toLocaleString('en-US'),
        row.pictures.toLocaleString('en-US'), row.accuracy === null ? '–' : classifiers.percentText(row.accuracy)]);
    });
    body.closest('.classifiers-table-box').scrollTop = 0;
  }

  function showConfusion(rows, names) {
    var box = byId('dataset-check-confusion');
    var head = byId('dataset-check-confusion-head');
    var body = byId('dataset-check-confusion-rows');
    box.hidden = !rows;
    head.textContent = body.textContent = '';
    if (!rows) {
      return;
    }
    head.appendChild(document.createElement('td'));
    names.forEach(function (name) {
      var cell = document.createElement('th');
      cell.scope = 'col';
      cell.textContent = name;
      head.appendChild(cell);
    });
    rows.forEach(function (answers, index) {
      classifiers.appendTableRow(body, [names[index]].concat(answers.map(function (count) {
        return count.toLocaleString('en-US');
      })));
      answers.forEach(function (count, answer) {
        var cell = body.lastChild.cells[answer + 1];
        cell.classList.toggle('is-correct', answer === index);
        cell.classList.toggle('is-zero', count === 0);
      });
    });
    var scrollBox = box.querySelector('.classifiers-table-box');
    scrollBox.scrollTop = scrollBox.scrollLeft = 0;
  }

  function mistakeText(wrong) {
    var categories = shown.dataset.categories;
    return categories[wrong.class].name + ', answered ' + categories[wrong.answer].name;
  }

  function mistakeKey(wrong) {
    return wrong.class + '/' + wrong.answer;
  }

  function wrongTile(wrong) {
    var tile = document.createElement('li');
    var holder = document.createElement('div');
    var picture = document.createElement('img');
    var caption = document.createElement('div');
    tile.className = 'is-captioned';
    caption.textContent = picture.alt = mistakeText(wrong) + ' (' + classifiers.percentText(wrong.probability) + ')';
    picture.loading = 'lazy';
    picture.onerror = shown.onPictureError.bind(null, holder);
    holder.appendChild(picture);
    tile.append(holder, caption);
    // With the file name the server refuses another picture that took this position.
    picture.src = classifiers.datasetPath(shown.dataset.id) + '/pictures/' + wrong.class + '/held-out/' + wrong.position +
      '?file=' + encodeURIComponent(wrong.file);
    return tile;
  }

  // The server does not send the pictures of its own folders, so these rows name the files.
  function wrongFileRow(wrong) {
    var row = document.createElement('li');
    row.textContent = wrong.file + ': ' + mistakeText(wrong) + ' (' + classifiers.percentText(wrong.probability) + ')';
    return row;
  }

  function showMoreWrong() {
    var isExternal = shown.dataset.external;
    var list = isExternal ? wrongFiles : wrongTiles;
    var chosen = shown.job.result.wrong_pictures.filter(function (wrong) {
      return !wrongFilter.value || mistakeKey(wrong) === wrongFilter.value;
    });
    chosen.slice(list.children.length, list.children.length + WRONG_PER_STEP).forEach(function (wrong) {
      list.appendChild(isExternal ? wrongFileRow(wrong) : wrongTile(wrong));
    });
    wrongShown.textContent = list.children.length + ' of ' + classifiers.count(chosen.length, 'picture');
    wrongMore.hidden = list.children.length === chosen.length;
  }

  function clearWrong() {
    wrongTiles.textContent = wrongFiles.textContent = wrongShown.textContent = '';
  }

  function wrongCountText(wrongCount, listedCount) {
    if (!wrongCount) {
      return 'Every held-out picture was answered correctly.';
    }
    if (listedCount < wrongCount) {
      return 'The ' + listedCount + ' most confident of ' + wrongCount.toLocaleString('en-US') + ' wrong answers.';
    }
    return wrongCount === 1 ? '1 wrong answer.' : 'All ' + wrongCount + ' wrong answers.';
  }

  function showWrongPictures(counts) {
    var pairs = {};
    counts.wrong_pictures.forEach(function (wrong) {
      var key = mistakeKey(wrong);
      pairs[key] = pairs[key] || { key: key, text: mistakeText(wrong), count: 0 };
      pairs[key].count++;
    });
    byId('dataset-check-wrong-count').textContent = wrongCountText(counts.wrong_count, counts.wrong_pictures.length);
    byId('dataset-check-wrong-list').hidden = !counts.wrong_count;
    wrongFilter.replaceChildren.apply(wrongFilter, [new Option('All', '')].concat(
      Object.keys(pairs).map(function (key) {
        return pairs[key];
      }).sort(function (pairA, pairB) {
        return pairB.count - pairA.count;
      }).map(function (pair) {
        return new Option(pair.text + ' (' + pair.count + ')', pair.key);
      })));
    wrongTiles.hidden = shown.dataset.external;
    wrongFiles.hidden = !shown.dataset.external;
    clearWrong();
    showMoreWrong();
  }

  function showResult(job) {
    var counts = job.result;
    var names = shown.dataset.categories.map(function (category) { return category.name; });
    var mixUps = counts.confusion ? [] : counts.mix_ups;
    byId('dataset-check-summary').textContent = resultText(job);
    showClassTable(counts, names);
    showConfusion(counts.confusion, names);
    byId('dataset-check-mix-ups').hidden = !mixUps.length;
    byId('dataset-check-mix-ups-list').replaceChildren.apply(byId('dataset-check-mix-ups-list'),
      mixUps.map(function (mixUp) {
        var item = document.createElement('li');
        item.textContent = names[mixUp[0]] + ' taken for ' + names[mixUp[1]] + ' (' +
          mixUp[2].toLocaleString('en-US') + ')';
        return item;
      }));
    showWrongPictures(counts);
  }

  function renderError(job) {
    var stopError = job && webui.jobs.stopErrors[job.id];
    var text = shown.problem || (stopError ? webui.jobStopErrorText(job, stopError)
      : job && job.state === 'failed' ? job.error || webui.api.INTERNAL_ERROR_TEXT : '');
    if (shown.errorText !== text) {
      shown.errorText = text;
      classifiers.showListAlert(errorAlert, text);
    }
  }

  function renderProgress(job) {
    webui.setTextIfChanged(byId('dataset-check-running-note'), 'Checking with ' +
      classifiers.quoted(job.result.checkpoint.name) + '. You can close this dialog and follow the check in Activity.');
    webui.setTextIfChanged(byId('dataset-check-progress-text'),
      job.cancel_requested ? 'Stopping…' : webui.jobProgressText(job));
    webui.setTextIfChanged(byId('dataset-check-eta'), job.cancel_requested ? '' : webui.jobEtaText(job));
    webui.setProgress(byId('dataset-check-progress'), job.state === 'queued' ? null : job.fraction);
  }

  function render() {
    if (!shown) {
      return;
    }
    var job = newestJob();
    if (job && !(shown.job && shown.job.id === job.id)) {
      // A start whose reply was lost still made this check.
      shown.problem = '';
    }
    shown.job = job;
    var isActive = isRunning(job);
    var hasEnded = !isActive && shown.isActive;
    var focused = document.activeElement;
    shown.isActive = isActive;
    renderControls();
    renderError(job);
    controls.hidden = isActive;
    running.hidden = !isActive;
    stoppedLine.hidden = !(job && job.state === 'cancelled') || Boolean(shown.problem);
    result.hidden = !(job && job.state === 'done');
    if (isActive) {
      webui.jobs.follow(job.id);
      renderProgress(job);
    } else if (!result.hidden && shown.resultJobId !== job.id) {
      shown.resultJobId = job.id;
      showResult(job);
    }
    // The focused part goes, also when another tab starts a check, so the focus moves to what takes its place.
    if (section.contains(focused) && !focused.getClientRects().length) {
      (isActive ? stop : result.hidden ? start : byId('dataset-check-result-heading')).focus();
    }
    // The alert speaks a failure itself.
    if (hasEnded && job && job.state !== 'failed') {
      webui.announce(job.state === 'done' ? resultText(job) : STOPPED_TEXT);
    }
  }

  select.onchange = function () {
    shown.chosenModelId = select.value;
  };

  wrongFilter.onchange = function () {
    clearWrong();
    showMoreWrong();
  };

  wrongMore.onclick = function () {
    showMoreWrong();
    if (wrongMore.hidden) {
      wrongShown.focus();
    }
  };

  start.onclick = function () {
    var current = shown;
    if (current.isStarting) {
      return;
    }
    current.isStarting = true;
    current.problem = '';
    render();
    webui.api.post('/api/classifier-check', { model: select.value, dataset: current.dataset.id }).then(function (reply) {
      current.job = reply.job;
    }, function (error) {
      current.problem = classifiers.failureText(error);
    }).then(function () {
      current.isStarting = false;
      webui.jobs.refresh().catch(function () {});
      if (shown === current) {
        render();
      }
    });
  };

  stop.onclick = function () {
    if (!shown.job.cancel_requested) {
      // The jobs store keeps the reason of a failed Stop; render shows it.
      webui.jobs.cancel(shown.job.id).catch(function () {});
    }
  };

  webui.jobs.subscribe(render);
  store.subscribe(render);
  // The restarted program has no earlier check and gives the job ids again.
  document.addEventListener('webui:server-restart', function () {
    if (shown && shown.job) {
      webui.jobs.unfollow(shown.job.id);
      shown.problem = isRunning(shown.job) ? LOST_TEXT : '';
      shown.job = null;
      shown.resultJobId = null;
      render();
    }
  });

  webui.datasetCheck = {
    // dataset: the object of GET /api/datasets/<id>. onPictureError(holder): the picture in holder failed to load.
    show: function (dataset, onPictureError) {
      var heldOutCount = dataset.categories.reduce(function (sum, category) {
        return sum + category.held_out;
      }, 0);
      if (!heldOutCount) {
        return;
      }
      var current = shown = { dataset: dataset, onPictureError: onPictureError, job: null };
      start.textContent = heldOutCount === 1 ? 'Check the held-out picture'
        : 'Check all ' + classifiers.count(heldOutCount, 'held-out picture');
      section.hidden = false;
      render();
      // The trained classifiers with the dataset's classes and resolution, newest first.
      webui.api.get('/api/classifier-training?dataset=' + encodeURIComponent(dataset.id)).then(function (reply) {
        var fitting = reply.starting_points.filter(function (point) {
          return point.dataset_name === dataset.name;
        })[0] || reply.starting_points[0];
        if (shown === current && fitting) {
          current.suggestedModelId = fitting.id;
          render();
        }
      }, function () {
        // Without it the select keeps Classify's model.
      });
    },
    hide: function () {
      if (shown && shown.job) {
        // Activity announces the end again.
        webui.jobs.unfollow(shown.job.id);
      }
      shown = null;
      section.hidden = true;
      clearWrong();
      classifiers.showListAlert(errorAlert, '');
    }
  };
})();
