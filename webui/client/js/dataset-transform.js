window.webui.createDatasetTransform = function (dialog) {
  'use strict';

  var webui = window.webui;
  var classifiers = webui.classifiers;
  var byId = webui.byId;
  var form = byId('transform-form');
  var inputs = byId('transform-inputs');
  var name = byId('transform-name');
  var aspect = byId('transform-aspect');
  var size = byId('transform-size');
  var width = byId('transform-width');
  var height = byId('transform-height');
  var model = byId('transform-model');
  var preview = byId('transform-preview');
  var retry = byId('transform-retry');
  var submit = byId('transform-submit');
  var cancel = byId('transform-cancel');
  var status = byId('transform-status');
  var progress = byId('transform-progress');
  var source, imageList, path, previewTimer, request, settings, operation;
  var nameEdited;

  function error(message) {
    byId('transform-note').textContent = '';
    classifiers.showListAlert(byId('transform-error'), message);
  }

  function checkName() {
    webui.setDisabledReason(submit, 'name', classifiers.newDatasetReason(name.value, imageList));
  }

  function showPlan(plan) {
    var bytes = webui.checkpointParts.diskBytesText;
    var warnings = [];
    var tooLittleSpace = plan.free_bytes != null && plan.free_bytes < plan.min_free_bytes;
    if (plan.resolution.kind === 'mixed') {
      warnings.push('The result still has mixed sizes. For training, resize all pictures to one resolution.');
    }
    if (tooLittleSpace) {
      warnings.push('WebUI needs at least ' + bytes(plan.min_free_bytes) + ' free to start. Free space and check again.');
    } else if (plan.free_bytes != null && plan.estimated_bytes + plan.min_free_bytes > plan.free_bytes) {
      warnings.push('The server may run out of space before it saves all the pictures.');
    }
    if (plan.estimated_bytes > plan.stored_bytes_max) {
      warnings.push('The copy may exceed the dataset limit of ' + bytes(plan.stored_bytes_max) + '.');
    }
    byId('transform-target').textContent = ['Output resolution ' + classifiers.datasetResolutionText(plan),
      classifiers.datasetResolutionDetails(plan), plan.checkpoint && plan.checkpoint.name].filter(Boolean).join(' · ');
    byId('transform-storage').textContent = 'Estimated size ' + bytes(plan.estimated_bytes) + ' before compression · ' +
      (plan.free_bytes == null ? 'Free space unknown' : bytes(plan.free_bytes) + ' free on the server');
    byId('transform-warning').textContent = warnings.join(' ');
    byId('transform-warning').hidden = !warnings.length;
    preview.hidden = false;
    retry.hidden = !tooLittleSpace;
    webui.setDisabledReason(submit, 'plan', tooLittleSpace);
  }

  function changeReason() {
    if (inputs.disabled) {
      return classifiers.datasetTrainingReason(source);
    }
    if (aspect.value === 'keep' && size.value === 'keep') {
      return 'Choose a change in step 1 or step 2.';
    }
    if (size.value === 'resize') {
      if (!width.value || !height.value || !width.validity.valid || !height.validity.valid) {
        return 'Enter a whole number from 1 to ' + imageList.limits.side_max + ' for both width and height.';
      }
      return webui.imageChoice.tooLargeText(width.valueAsNumber, height.valueAsNumber,
        Object.assign({ taker: 'WebUI' }, imageList.limits));
    }
    return '';
  }

  function readSettings() {
    var body = { aspect: aspect.value, size: size.value };
    if (body.aspect === 'make_square') {
      body.padding = byId('transform-padding').value;
    }
    if (body.size === 'resize') {
      body.width = width.valueAsNumber;
      body.height = height.valueAsNumber;
      body.filter = byId('transform-filter').value;
    } else if (body.size === 'model_2x' && model.value) {
      body.model = model.value;
    }
    return body;
  }

  function stopPreview() {
    window.clearTimeout(previewTimer);
    if (request) {
      request.abort();
      request = null;
    }
  }

  function showFailure(problem) {
    error(classifiers.failureText(problem));
    preview.hidden = true;
    retry.hidden = false;
    webui.setDisabledReason(submit, 'plan', true);
  }

  // A dry run scans the pictures. Editing the name alone does not need another scan.
  function checkSettings() {
    stopPreview();
    error('');
    preview.hidden = retry.hidden = true;
    byId('transform-padding-box').hidden = aspect.value !== 'make_square';
    byId('transform-resize').hidden = width.disabled = height.disabled = size.value !== 'resize';
    byId('transform-model-box').hidden = size.value !== 'model_2x';
    var reason = changeReason();
    if (!nameEdited) {
      var suffix = !reason && size.value === 'resize' ?
        ' ' + webui.imageChoice.sizeText(width.valueAsNumber, height.valueAsNumber) : ' copy';
      name.value = Array.from(source.name).slice(0, imageList.limits.name_chars_max - suffix.length).join('') + suffix;
      checkName();
    }
    webui.setDisabledReason(submit, 'plan', reason || 'Checking picture sizes and disk space…');
    if (reason) {
      return;
    }
    settings = readSettings();
    previewTimer = window.setTimeout(function () {
      var controller = new AbortController();
      request = controller;
      webui.api.post(path, Object.assign({ dry_run: true }, settings), {
        signal: controller.signal, timeoutMs: 0
      }).then(function (reply) {
        if (request === controller) {
          showPlan(reply.plan);
        }
      }, function (problem) {
        if (request === controller) {
          showFailure(problem);
        }
      });
    }, 300);
  }

  function setRunning(active) {
    inputs.disabled = active;
    byId('transform-running').hidden = !active;
    submit.hidden = active;
    cancel.hidden = true;
    cancel.disabled = false;
    webui.setDisabledReason(submit, 'running', active);
  }

  function finish(problem) {
    if (operation && operation.watcher) {
      operation.watcher.stop();
    }
    operation = null;
    setRunning(false);
    if (problem) {
      showFailure(problem);
      retry.focus();
    } else {
      error('');
    }
  }

  function updateProgress(job) {
    webui.setTextIfChanged(status, webui.jobProgressText(job));
    webui.setProgress(progress, job.fraction);
  }

  function completed(job) {
    if (job.state === 'done') {
      dialog.saved(webui.jobDatasetId(job));
      dialog.modal.hide();
      return;
    }
    if (job.state === 'cancelled') {
      finish();
      byId('transform-note').textContent = 'Transform cancelled. WebUI discarded the copy.';
      submit.focus();
    } else {
      finish(new Error(job.error || webui.api.INTERNAL_ERROR_TEXT));
    }
  }

  form.onsubmit = function (event) {
    event.preventDefault();
    if (operation || submit.disabled) {
      return;
    }
    error('');
    setRunning(true);
    status.textContent = 'Starting transform…';
    status.scrollIntoView({ block: 'nearest' });
    webui.setProgress(progress, null);
    var current = {};
    operation = current;
    webui.api.post(path, Object.assign({ name: name.value.trim() }, settings), { timeoutMs: 0 }).then(function (reply) {
      webui.jobs.refresh().catch(function () {});
      if (operation !== current) {
        return;
      }
      var job = reply.job;
      dialog.watchJob(job.id);
      if (!webui.isActiveJob(job)) {
        completed(job);
        return;
      }
      current.jobId = job.id;
      updateProgress(job);
      cancel.hidden = false;
      cancel.focus();
      current.watcher = webui.watchJob(job.id, { onUpdate: updateProgress, onFinish: completed, onError: finish });
    }, function (problem) {
      if (operation === current) {
        finish(problem);
      }
    });
  };

  cancel.onclick = function () {
    var current = operation;
    cancel.disabled = true;
    webui.jobs.cancel(current.jobId).catch(function (problem) {
      if (operation === current) {
        error(classifiers.failureText(problem));
        cancel.disabled = false;
      }
    });
  };

  inputs.oninput = function (event) {
    if (event.target === name) {
      nameEdited = true;
      checkName();
    } else {
      checkSettings();
    }
  };
  retry.onclick = checkSettings;
  dialog.close = function () {
    stopPreview();
    finish();
  };

  return {
    hide: function () { dialog.modal.hide(); },
    open: function (button, dataset, reply, target) {
      source = dataset;
      imageList = reply;
      path = classifiers.datasetPath(source.id) + '/transform';
      form.reset();
      inputs.disabled = !source.resolution || source.resolution.kind === 'unknown';
      nameEdited = false;
      width.max = height.max = reply.limits.side_max;
      width.value = (target && target.width) || (source.resolution && source.resolution.width) || '';
      height.value = (target && target.height) || (source.resolution && source.resolution.height) || '';
      if ((target && target.width) || (source.resolution && source.resolution.kind === 'mixed')) {
        size.value = 'resize';
      }
      model.textContent = '';
      webui.checkpoints.onDisk('upscale').forEach(function (entry) {
        model.add(new Option(entry.name, entry.id));
      });
      var selected = webui.checkpoints.selected('upscale');
      if (selected) {
        model.value = selected.id;
      } else {
        model.add(new Option('Server default', ''));
      }
      byId('transform-source').textContent = [source.name, classifiers.count(source.picture_count, 'picture'),
        classifiers.datasetResolutionText(source), classifiers.datasetResolutionDetails(source)].filter(Boolean).join(' · ');
      checkSettings();
      dialog.show(button);
      name.focus();
      name.select();
    }
  };
};
