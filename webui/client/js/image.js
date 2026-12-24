/*
 * image.js -- the Image screen: the description, the size presets of the
 * image model, the Advanced settings (empty box = the model's default; the
 * sampler of a Stable Diffusion model starts on its default), the optional
 * picture to change (a model that edits) or to start from (image-choice.js), the
 * marking of the only part to change (mask-dialog.js), the style
 * (image-styles.js), and
 * webui.createTaskScreen for POST /api/image or POST /api/image-edit and the
 * gallery of GET /api/outputs/image. Sizes, ranges and defaults come from the
 * image model's "sizes", "limits" and "defaults" in GET /api/checkpoints/<id>.
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // The Advanced boxes; the range comes from limits.<key>_min / _max.
  var ADVANCED_FIELDS = [
    { key: 'steps', inputId: 'image-steps', isInteger: true },
    { key: 'guidance', inputId: 'image-guidance', isInteger: false }
  ];

  // The model parts an image reads, in the server's order (API.md "POST /api/image"): Stable
  // Diffusion's load, Qwen-Image's request; an edit reads two more first ("Image Edit").
  var IMAGE_PARTS = ['Reading the text encoder', 'Reading the image network', 'Reading the image decoder'];
  var EDIT_PARTS = ['Reading the vision encoder', 'Reading the image encoder'].concat(IMAGE_PARTS);
  var PREPARING_TEXT = 'Preparing the model for this request';
  var EDIT_PLACEHOLDER = 'For example: Make the red ball blue\n(Ctrl+Enter edits)';

  var screen = byId('screen-image');
  var form = byId('image-form');
  var submitButton = byId('image-submit');
  var promptBox = byId('image-prompt');
  var drawPlaceholder = promptBox.placeholder;
  var chooseButton = byId('image-choose');
  var chooseOtherButton = byId('image-choose-other');
  var removePictureButton = byId('image-choice-remove');
  var markButton = byId('image-mask-mark');
  var editMarkingButton = byId('image-mask-edit');
  var removeMarkingButton = byId('image-mask-remove');
  var negativeBox = byId('image-negative-prompt');
  var sizeOptions = byId('image-size-options');
  var resultImage = byId('image-result-image');
  var samplerSelect = byId('image-sampler');
  var karrasBox = byId('image-karras');
  var strengthSlider = byId('image-strength');
  // The model's default until the user, the remembered form or a reuse sets one; in percent.
  var strengthDefault = webui.defaultedSlider(strengthSlider, showStrength, true);
  var advanced = webui.taskScreen.advancedSettings('image', ADVANCED_FIELDS);
  var imageCount = webui.taskScreen.countChoice('image', 'images');
  var limitsEntryId = '';       // the model that limits and defaults belong to
  var limits = null;            // "limits" of the image model in GET /api/checkpoints/<id>
  var defaults = {};            // its "defaults"
  var shownSizesKey = '';
  var wantedSize = '';          // "WxH" of a remembered or reused form, until shown
  var chosenSampler = '';       // a sampler id the user chose; '' = the model's default
  var karrasOverride = null;    // true or false the user set for karrasSampler
  var karrasSampler = '';       // the sampler id karrasOverride was set for
  var reusedSamplerName = '';   // the sampler of a reused image, until the select shows
  var shownSamplersKey = '';
  var taskScreen = null;
  var styles = webui.createImageStyles(function (isByUser) {
    // A reused style found deleted keeps the Undo of Reuse settings.
    if (isByUser) {
      taskScreen.forgetReuse();
    }
    taskScreen.rememberForm();
    taskScreen.validate();
  }, function (name, isReused) {
    addReuseNote((isReused ? 'This image was made with the style ' + name + ', which was deleted'
      : 'The style ' + name + ' was deleted') + '; Style was set to None.');
  });

  // How much a start image is changed, as "strength": above 0, at most 1.
  function chosenStrength() {
    return Number(strengthSlider.value) / 100;
  }

  // The slider's percent of a strength; the product alone gives 57.99999999999999 for 0.58.
  function strengthPercent(strength) {
    return Number((strength * 100).toFixed(2));
  }

  function showStrength() {
    byId('image-strength-value').textContent = strengthSlider.value + '%';
    strengthSlider.setAttribute('aria-valuetext', strengthSlider.value + '% changed');
  }

  function sizeValue(width, height) {
    return width + 'x' + height;
  }

  function shapeClass(width, height) {
    if (width === height) {
      return 'size-shape-square';
    }
    return width < height ? 'size-shape-portrait' : 'size-shape-landscape';
  }

  function checkedSize() {
    return sizeOptions.querySelector('input[name="image-size"]:checked');
  }

  function checkSize(value) {
    var input = sizeOptions.querySelector('input[value="' + window.CSS.escape(value) + '"]');
    if (input) {
      input.checked = true;
      wantedSize = '';
    }
    return Boolean(input);
  }

  // The model's size presets as radio buttons; the choice stays when the
  // new model has the same size.
  function renderSizes(entry) {
    var defaults = entry.defaults || {};
    var sizes = entry.sizes && entry.sizes.length > 0 ? entry.sizes
      : [{ name: 'Default', width: defaults.width, height: defaults.height }];
    var sizesKey = JSON.stringify(sizes);
    if (sizesKey === shownSizesKey) {
      return;
    }
    shownSizesKey = sizesKey;
    var current = wantedSize || (checkedSize() ? checkedSize().value : '');
    sizeOptions.textContent = '';
    sizes.forEach(function (size, sizePos) {
      var parts = webui.cloneTemplateElements('tpl-image-size-option');
      var input = parts[0];
      var label = parts[1];
      input.id = 'image-size-' + sizePos;
      input.value = sizeValue(size.width, size.height);
      input.setAttribute('data-width', String(size.width));
      input.setAttribute('data-height', String(size.height));
      label.htmlFor = input.id;
      label.querySelector('.size-shape').classList.add(shapeClass(size.width, size.height));
      webui.fillFields(label, { name: size.name, pixels: size.width + ' × ' + size.height });
      sizeOptions.appendChild(input);
      sizeOptions.appendChild(label);
    });
    if (!checkSize(current)) {
      sizeOptions.querySelector('input').checked = true;
    }
    byId('image-size').hidden = false;
    byId('image-count').hidden = false;
  }

  // False while the details of a newly selected model are on their way: a reused sampler or
  // scale then waits for its own model's limits.
  function areLimitsCurrent() {
    var entry = webui.checkpoints.availability('image').entry;
    return limits !== null && entry !== null && entry.id === limitsEntryId;
  }

  // ------------------------------------------------------------ sampler

  function offeredSamplers() {
    return limits && limits.samplers ? limits.samplers : [];
  }

  // An explicit sampler that runs exactly as the model's own (same method, and
  // it ignores Karras) is not listed; its id stands for 'auto'.
  function canonicalSampler(id) {
    var modelSampler = limits && limits.model_sampler;
    return modelSampler && id === modelSampler.id && !usesKarras(id) ? 'auto' : id;
  }

  function defaultSamplerId() {
    return canonicalSampler(defaults.sampler || 'auto');
  }

  // The sampler the select shows ('auto': the model's own).
  function shownSamplerId() {
    return chosenSampler || defaultSamplerId();
  }

  function samplerOf(id) {
    var modelSampler = limits && limits.model_sampler;
    var lookupId = id === 'auto' && modelSampler ? modelSampler.id : id;
    return offeredSamplers().filter(function (sampler) {
      return sampler.id === lookupId;
    })[0] || null;
  }

  function usesKarras(id) {
    var sampler = samplerOf(id);
    return Boolean(sampler && sampler.uses_karras_sigmas);
  }

  // What the server applies without "karras_sigmas": the default sampler's
  // Karras default, for another sampler the model's own setting.
  function defaultKarras(id) {
    if (!usesKarras(id)) {
      return false;
    }
    if (id === defaultSamplerId()) {
      return Boolean(defaults.karras_sigmas);
    }
    return Boolean(limits.model_sampler && limits.model_sampler.karras_sigmas);
  }

  // The Karras choice belongs to the sampler it was made for; one equal to
  // the default is no choice.
  function normalizeKarras() {
    if (karrasOverride !== null && (canonicalSampler(karrasSampler) !== shownSamplerId() ||
        karrasOverride === defaultKarras(shownSamplerId()))) {
      karrasOverride = null;
    }
    if (karrasOverride === null) {
      karrasSampler = '';
    }
  }

  function samplerLabel(id) {
    var modelSampler = limits && limits.model_sampler;
    var isDefault = id === defaultSamplerId();
    if (id !== 'auto') {
      return samplerOf(id).name + (isDefault ? ' (default)' : '');
    }
    if (!modelSampler) {
      return "Model's own" + (isDefault ? ' (default)' : '');
    }
    return isDefault ? "Model's own: " + modelSampler.name + ' (default)'
      : "Model's own (" + modelSampler.name + ')';
  }

  function showKarras() {
    if (!areLimitsCurrent()) {
      return;
    }
    var id = shownSamplerId();
    var isUsed = usesKarras(id);
    var help = 'Spends more of the steps on fine detail.';
    var modelSampler = limits && limits.model_sampler;
    var notice = id === 'auto' && modelSampler && modelSampler.notice ? modelSampler.notice : '';
    var isOffForMarking = isUsed && chosenMarking() !== null;
    karrasBox.disabled = !isUsed || isOffForMarking;
    karrasBox.checked = isUsed && !isOffForMarking && (karrasOverride !== null ? karrasOverride : defaultKarras(id));
    if (!isUsed) {
      help += ' ' + (id !== 'auto' ? samplerOf(id).name : modelSampler ? modelSampler.name
        : "The model's own sampler") + ' does not use it.';
    } else if (isOffForMarking) {
      help += ' It is off while only the marked part changes.';
    }
    webui.setTextIfChanged(byId('image-karras-help'), help);
    webui.setTextIfChanged(byId('image-sampler-notice'), notice
      ? "This model's own settings ask for more than this program does (" + notice + ').' : '');
    byId('image-sampler-notice').hidden = notice === '';
  }

  // The select: the model's own first, then the offered samplers; hidden
  // for a model without a sampler choice.
  function renderSamplers() {
    if (!areLimitsCurrent()) {
      return;
    }
    var offered = offeredSamplers();
    byId('image-sampler-box').hidden = offered.length === 0;
    if (offered.length === 0) {
      return;
    }
    if (chosenSampler !== '') {
      var id = canonicalSampler(chosenSampler);
      var isOffered = id === 'auto' || offered.some(function (sampler) {
        return sampler.id === id;
      });
      chosenSampler = isOffered && id !== defaultSamplerId() ? id : '';
      if (!isOffered && reusedSamplerName !== '') {
        addReuseNote('This image was made with ' + reusedSamplerName +
          ', which is no longer offered; Sampler under Advanced was set to the default.');
      }
    }
    reusedSamplerName = '';
    normalizeKarras();
    var samplersKey = JSON.stringify([offered, limits.model_sampler, defaults.sampler, defaults.karras_sigmas]);
    if (samplersKey !== shownSamplersKey) {
      shownSamplersKey = samplersKey;
      samplerSelect.textContent = '';
      ['auto'].concat(offered.map(function (sampler) { return sampler.id; })).forEach(function (id) {
        if (id !== 'auto' && canonicalSampler(id) === 'auto') {
          return;
        }
        var option = document.createElement('option');
        option.value = id;
        option.textContent = samplerLabel(id);
        samplerSelect.appendChild(option);
      });
    }
    samplerSelect.value = shownSamplerId();
    showKarras();
  }

  samplerSelect.addEventListener('change', function () {
    chosenSampler = samplerSelect.value === defaultSamplerId() ? '' : samplerSelect.value;
    reusedSamplerName = '';
    normalizeKarras();
    showKarras();
  });
  karrasBox.addEventListener('change', function () {
    karrasOverride = karrasBox.checked;
    karrasSampler = shownSamplerId();
    normalizeKarras();
  });

  // ------------------------------------------------------------ high res fix

  var highResBox = byId('image-highres');
  var highResSwitch = byId('image-highres-switch');
  var highResScaleOptions = byId('image-highres-scale-options');
  var chosenHighResScale = null;  // a scale the user chose; null = the model's default
  var reusedHighResScale = null;  // the scale of a reused image, until the box shows
  var shownScalesKey = '';

  // The enlarged size (API.md "POST /api/image", highres_fix): each side times the scale,
  // rounded as Python's round() to a multiple of size_multiple.
  function highResSize(width, height, scale) {
    var multiple = limits.size_multiple;
    return {
      width: roundHalfEven(width * scale / multiple) * multiple,
      height: roundHalfEven(height * scale / multiple) * multiple
    };
  }

  function scaleText(scale) {
    return String(scale) + '×';
  }

  // The size chosen above, as numbers.
  function baseSize() {
    var size = checkedSize();
    return size ? { width: Number(size.getAttribute('data-width')), height: Number(size.getAttribute('data-height')) }
      : null;
  }

  // Why the high res fix cannot make Size (limits.side_max); '' when it can.
  function highResLimitText(size) {
    if (size.width > limits.side_max || size.height > limits.side_max) {
      return 'a side may be at most ' + limits.side_max + ' pixels';
    }
    return '';
  }

  function fitsHighResLimits(size) {
    return highResLimitText(size) === '';
  }

  // The scale that runs: the chosen one (else the default) when its enlarged size fits,
  // else the largest smaller one that fits; null when none fits.
  function runningHighResScale() {
    var highRes = limits && limits.highres_fix;
    var base = baseSize();
    if (!highRes || !base) {
      return null;
    }
    var wanted = chosenHighResScale !== null ? chosenHighResScale : defaults.highres_scale;
    var fitting = highRes.scales.filter(function (scale) {
      return fitsHighResLimits(highResSize(base.width, base.height, scale));
    });
    if (fitting.indexOf(wanted) >= 0) {
      return wanted;
    }
    var smaller = fitting.filter(function (scale) {
      return scale < wanted;
    });
    return smaller.length > 0 ? smaller[smaller.length - 1] : (fitting[0] || null);
  }

  // True when the next new image runs the high res fix.
  function isHighResOn() {
    return !highResBox.hidden && formMode() === 'draw' && highResSwitch.checked && !highResSwitch.disabled &&
      runningHighResScale() !== null;
  }

  // The switch, the scales (radios only when there are several) and the enlarged size;
  // hidden for a model without the high res fix (limits.highres_fix).
  function renderHighRes() {
    if (limits && !areLimitsCurrent()) {
      return;
    }
    var highRes = limits && limits.highres_fix;
    highResBox.hidden = !highRes;
    if (!highRes) {
      return;
    }
    if (chosenHighResScale !== null && highRes.scales.indexOf(chosenHighResScale) < 0) {
      chosenHighResScale = null;
      if (reusedHighResScale !== null && highResSwitch.checked) {
        var runningScale = runningHighResScale();
        addReuseNote('This image was made with "High res fix" at ' +
          scaleText(reusedHighResScale) + ', which is not offered' +
          (runningScale !== null ? '; it was set to ' + scaleText(runningScale) : '') + '.');
      }
    }
    reusedHighResScale = null;
    var scalesKey = JSON.stringify(highRes.scales);
    if (scalesKey !== shownScalesKey) {
      shownScalesKey = scalesKey;
      highResScaleOptions.textContent = '';
      highRes.scales.forEach(function (scale, scalePos) {
        var option = document.createElement('div');
        option.className = 'form-check form-check-inline';
        var input = document.createElement('input');
        input.className = 'form-check-input';
        input.type = 'radio';
        input.name = 'image-highres-scale';
        input.id = 'image-highres-scale-' + scalePos;
        input.value = String(scale);
        var label = document.createElement('label');
        label.className = 'form-check-label';
        label.htmlFor = input.id;
        label.textContent = scaleText(scale);
        option.appendChild(input);
        option.appendChild(label);
        highResScaleOptions.appendChild(option);
      });
    }
    var base = baseSize();
    var running = runningHighResScale();
    var reason = '';
    var tooLarge = [];
    highResScaleOptions.querySelectorAll('input').forEach(function (input) {
      var scale = Number(input.value);
      var fits = Boolean(base) && fitsHighResLimits(highResSize(base.width, base.height, scale));
      input.disabled = !fits;
      input.checked = scale === running;
      if (!fits) {
        tooLarge.push(scale);
      }
    });
    highResSwitch.disabled = running === null;
    if (base && (running === null || (highResSwitch.checked && tooLarge.length > 0))) {
      var refusedScale = running === null ? highRes.scales[0] : tooLarge[0];
      var enlarged = highResSize(base.width, base.height, refusedScale);
      reason = 'At ' + base.width + ' × ' + base.height + ' the high res fix at ' + scaleText(refusedScale) +
        ' would make ' + enlarged.width +
        ' × ' + enlarged.height + ' pixels; ' + highResLimitText(enlarged) + '.' +
        (running === null ? ' Choose a smaller size to use it.' : '');
    }
    webui.setTextIfChanged(byId('image-highres-reason'), reason);
    byId('image-highres-scales').hidden = !isHighResOn() || highRes.scales.length < 2;
    var enlargedSize = isHighResOn() ? highResSize(base.width, base.height, running) : null;
    webui.setTextIfChanged(byId('image-highres-size'), enlargedSize ? 'Enlarges ' + scaleText(running) +
      ' to ' + enlargedSize.width + ' × ' + enlargedSize.height + ' pixels' : '');
  }

  highResSwitch.addEventListener('change', renderHighRes);
  highResScaleOptions.addEventListener('change', function (event) {
    var scale = Number(event.target.value);
    chosenHighResScale = scale === defaults.highres_scale ? null : scale;
    reusedHighResScale = null;
    renderHighRes();
  });
  sizeOptions.addEventListener('change', function () {
    // The chosen picture shows the size it becomes.
    choice.render();
    renderHighRes();
  });

  // ------------------------------------------------------------ the chosen picture

  // The image model that edits: the chosen one when it can, else the first on disk that can.
  function editModel() {
    var selected = webui.checkpoints.selected('image');
    if (selected && selected.can_edit) {
      return selected;
    }
    return webui.checkpoints.onDisk('image').filter(function (entry) {
      return entry.can_edit;
    })[0] || null;
  }

  function isEditOffered() {
    var selected = webui.checkpoints.selected('image');
    return Boolean(selected && selected.can_edit);
  }

  // "limits.start_image" of a model that can start from a picture, once its details are here; else null.
  function startLimitsOf(entry) {
    return entry && !entry.can_edit && entry.limits && entry.limits.start_image ? entry.limits.start_image : null;
  }

  // The picture area shows while the chosen model is on the server and takes a picture.
  function isPictureOffered() {
    return isEditOffered() || startLimitsOf(webui.checkpoints.selected('image')) !== null;
  }

  // What the form sends: 'draw' (a new image), 'edit' (the chosen picture changed) or
  // 'start' (a new image that starts from the chosen picture).
  function formMode() {
    if (!isPictureOffered() || choice.chosen() === null) {
      return 'draw';
    }
    return isEditOffered() ? 'edit' : 'start';
  }

  // An edit's job; without a job, what the form would send.
  function isEditJob(job) {
    return job ? /^Edit · /.test(job.title || '') : formMode() === 'edit';
  }

  // "limits.edit" of a model that edits, once its details are here; else null.
  function editLimitsOf(entry) {
    return entry && entry.can_edit && entry.limits && entry.limits.edit ? entry.limits.edit : null;
  }

  // The chosen model's.
  function editLimits() {
    return isEditOffered() ? editLimitsOf(webui.checkpoints.selected('image')) : null;
  }

  // The input limits of the entry's picture, in the words of the shared picture checks.
  function inputLimitsOf(entry) {
    var input = editLimitsOf(entry) || startLimitsOf(entry);
    return input ? { side_max: input.input_side_max, pixels_max: input.input_pixels_max,
      upload_bytes_max: input.upload_bytes_max, taker: entry.name } : null;
  }

  function chosenInputLimits() {
    return inputLimitsOf(webui.checkpoints.selected('image'));
  }

  // Python's round(), which the server's size rule uses: a half goes to the even neighbour.
  function roundHalfEven(value) {
    var rounded = Math.round(value);
    return Math.abs(value % 1) === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded;
  }

  // The edited picture's size (API.md "Image Edit", Size) under edit limits; null until they are here.
  function editedSize(width, height, edit) {
    if (!edit || !width || !height) {
      return null;
    }
    var ratio = width / height;
    var exactWidth = Math.sqrt(edit.area_pixels * ratio);
    return {
      width: Math.max(roundHalfEven(exactWidth / edit.size_multiple), 1) * edit.size_multiple,
      height: Math.max(roundHalfEven(exactWidth / ratio / edit.size_multiple), 1) * edit.size_multiple
    };
  }

  // The server's image_shape_not_supported sentence, before any upload; '' when the shape fits.
  function shapeText(width, height, edit) {
    var size = editedSize(width, height, edit);
    if (!size || Math.max(size.width, size.height) <= edit.side_max) {
      return '';
    }
    var sizeText = webui.imageChoice.sizeText;
    return 'This image is ' + sizeText(width, height) + ' pixels; the edited image would be ' +
      sizeText(size.width, size.height) + ' pixels, and a side may be at most ' + edit.side_max +
      ' pixels. Choose an image at most ' + Math.floor(edit.side_max * edit.side_max / edit.area_pixels) +
      ' times as wide as it is tall (or as tall as it is wide), or crop this one first.';
  }

  var choice = webui.createImageChoice({
    prefix: 'image',
    screen: screen,
    limits: chosenInputLimits,
    // A start image becomes the chosen size, whatever its own is.
    resultSize: function (width, height) {
      return isEditOffered() ? editedSize(width, height, editLimits()) : baseSize();
    },
    resultWords: function () {
      return isEditOffered() ? 'the edited image is' : 'the new image is';
    },
    shapeText: function (width, height) {
      return shapeText(width, height, editLimits());
    },
    isAccepting: isPictureOffered,
    // Another picture is a change of the form, which ends the Undo of Reuse settings.
    takeFiles: function () {
      taskScreen.forgetReuse();
      return false;
    },
    onMadeSmaller: function () {
      taskScreen.forgetReuse();
    },
    waitingButtons: [removePictureButton, markButton, editMarkingButton, removeMarkingButton],
    secondUpload: function () {
      var marking = chosenMarking();
      return marking ? { file: marking, field: 'mask_upload', sending: 'Sending the marking…' } : null;
    },
    canMakeSmaller: true,
    canCrop: true,
    onPictureChanged: function () {
      taskScreen.forgetReuse();
    },
    // Undo of Reuse settings, or a crop or turn that failed: the same picture is a new item.
    onRestored: function (item, restoredItem) {
      if (item.marking) {
        restoredItem.marking = item.marking;
        showMode();
      }
    },
    onChange: function () {
      // An image pasted over the open dialog.
      if (markingItem && choice.chosen() !== markingItem) {
        webui.maskDialog.close();
      }
      showMode();
      taskScreen.validate();
    },
    focusAfterChoice: function () {
      if (choice.reason()) {
        return chooseOtherButton;
      }
      return submitButton.disabled ? promptBox : submitButton;
    }
  });

  // ------------------------------------------------------------ change only a part

  // The marking is a PNG File of the picture's size kept on the chosen item ("marking"), so another,
  // cropped, turned or smaller picture, which is another item, has none.
  var markingItem = null;       // the item shown in the marking dialog

  function isMarkingOffered() {
    var startLimits = startLimitsOf(webui.checkpoints.selected('image'));
    return Boolean(startLimits && startLimits.mask) && formMode() === 'start';
  }

  // The marking the next image uses; null without one.
  function chosenMarking() {
    return isMarkingOffered() && choice.chosen().marking || null;
  }

  function renderMarking() {
    var item = choice.chosen();
    var isMarked = chosenMarking() !== null;
    var isReady = isMarkingOffered() && !choice.reason() && item.width > 0 && item.height > 0;
    markButton.hidden = !isReady || isMarked;
    byId('image-mask-note').hidden = !isReady || !isMarked;
  }

  // The centred part of a picture that the chosen size keeps, as the server cuts it (CentredCrop).
  function usedPart(width, height) {
    var size = baseSize() || { width: width, height: height };
    var partWidth = Math.min(width, Math.max(1, roundHalfEven(height * size.width / size.height)));
    var partHeight = Math.min(height, Math.max(1, roundHalfEven(width * size.height / size.width)));
    return { left: Math.floor((width - partWidth) / 2), top: Math.floor((height - partHeight) / 2),
      width: partWidth, height: partHeight };
  }

  // The user set (a File) or removed (null) the marking of the chosen picture; button takes the focus.
  function setMarking(marking, button, announcement) {
    choice.chosen().marking = marking;
    taskScreen.forgetReuse();
    showMode();
    taskScreen.validate();
    button.focus();
    webui.announce(announcement);
  }

  function openMarking(opener) {
    var item = choice.chosen();
    markingItem = item;
    webui.maskDialog.open(opener, { width: item.width, height: item.height,
      previewUrl: byId('image-choice-image').src }, item.marking || null, usedPart(item.width, item.height),
    function (marking) {
      markingItem = null;
      if (marking && choice.chosen() === item) {
        setMarking(marking, editMarkingButton, 'Only the marked part changes.');
      }
    }).catch(function (error) {
      markingItem = null;
      window.console.error('Image: the marking could not be read', error);
      webui.announce('The marking could not be opened. Remove it, then mark the part again.');
    });
  }

  markButton.addEventListener('click', function () {
    openMarking(markButton);
  });
  editMarkingButton.addEventListener('click', function () {
    openMarking(editMarkingButton);
  });
  removeMarkingButton.addEventListener('click', function () {
    setMarking(null, markButton, 'The marking was removed.');
  });

  // The form's data-mode shows the parts of its mode; the Steps placeholder of an edit is the edit default.
  function showMode() {
    var mode = formMode();
    var isEditingNow = mode === 'edit';
    byId('image-picture').hidden = !isPictureOffered();
    form.setAttribute('data-mode', mode);
    promptBox.placeholder = isEditingNow ? EDIT_PLACEHOLDER : drawPlaceholder;
    // The line about the model in memory (checkpoints.js) names the submit button by data-label.
    if (isEditingNow !== submitButton.hasAttribute('data-label')) {
      if (isEditingNow) {
        submitButton.setAttribute('data-label', 'Edit');
      } else {
        submitButton.removeAttribute('data-label');
      }
    }
    if (limits) {
      advanced.applyLimits(limits, isEditingNow && typeof defaults.edit_steps === 'number'
        ? Object.assign({}, defaults, { steps: defaults.edit_steps }) : defaults);
    }
    choice.render();
    renderMarking();
    if (offeredSamplers().length > 0) {
      showKarras();
    }
    renderHighRes();
  }

  // The sentence when no model on the server edits; '' when one does.
  function editUnavailableText() {
    if (editModel()) {
      return '';
    }
    var known = webui.checkpoints.byTask('image').filter(function (entry) {
      return entry.can_edit;
    })[0];
    return known ? 'Editing needs ' + known.name + ', which is not on the server. Download it on the' +
      ' Models screen first.' : 'No image model of this program can edit images.';
  }

  // The refusal for editing an output (pixels, shape) with the model that would edit it; ''
  // when it fits or the limits are not here yet (they are asked for, and the store calls back).
  function outputEditProblem(output) {
    var model = editModel();
    var info = (output && output.info) || {};
    if (!model || !info.width || !info.height) {
      return '';
    }
    if (!editLimitsOf(model)) {
      webui.checkpoints.fetchDetails(model.id).catch(function () {});
      return '';
    }
    return webui.imageChoice.tooLargeText(info.width, info.height, inputLimitsOf(model)) ||
      shapeText(info.width, info.height, editLimitsOf(model));
  }

  // Each Edit button shown so far (marked data-edit-button) -> {isCard, output}; the large
  // views' output changes with the result shown.
  var editButtons = new WeakMap();

  // "Edit" on a result: a card's icon button is hidden, a large view's button waits with the sentence.
  function showEditBlock(button, isCard, output) {
    var shown = editButtons.get(button) || { isCard: isCard, output: null };
    shown.output = output || shown.output;
    editButtons.set(button, shown);
    button.setAttribute('data-edit-button', '');
    var text = webui.checkpoints.reply ? editUnavailableText() || outputEditProblem(shown.output)
      : 'Wait until the list of models has been read.';
    webui.pictureScreens.showResultActionBlock(button, shown.isCard, 'edit-model', text);
  }

  // Every Edit button of Image, Image Enlarge, Cut Out, Colorize, Blur Background and Find Objects, after a change of the models on the server.
  function refreshEditBlocks() {
    document.querySelectorAll('[data-edit-button]').forEach(function (button) {
      showEditBlock(button);
    });
  }

  var UPLOAD_WAIT_TEXT = 'Wait until the image has been sent.';

  function selectEditModel() {
    var model = editModel();
    if (webui.checkpoints.selected('image').id !== model.id) {
      webui.checkpoints.select('image', model.id);
    }
  }

  webui.fileTargets.image = {
    isOffered: function () {
      return editModel() !== null;
    },
    busyText: function () {
      return choice.isUploading() ? UPLOAD_WAIT_TEXT : '';
    },
    choose: function (file) {
      selectEditModel();
      // The picture area may still be hidden, and its button takes the focus.
      showMode();
      choice.takeShown(file);
      hideReuseNote();
    }
  };

  // An earlier result (Image, Image Enlarge, Cut Out, Colorize, Blur Background or Find Objects) becomes the picture to change; the description box takes the focus.
  function editOutput(kind, output, name) {
    if (choice.isUploading()) {
      webui.announce(UPLOAD_WAIT_TEXT);
      return;
    }
    if (!editModel()) {
      return;
    }
    selectEditModel();
    choice.chooseOutput(kind, output, name);
    taskScreen.forgetReuse();
    hideReuseNote();
    if (window.location.hash === '#image') {
      promptBox.focus();
      promptBox.scrollIntoView({ block: 'nearest' });
      return;
    }
    webui.openScreen('image', function () {
      promptBox.focus();
    });
  }

  function hideReuseNote() {
    byId('image-reuse-note').hidden = true;
  }

  // Shows and announces a sentence under the description, after one already shown.
  function addReuseNote(text) {
    var note = byId('image-reuse-note');
    note.textContent = (note.hidden ? '' : note.textContent + ' ') + text;
    note.hidden = false;
    webui.announce(text);
  }

  function imageName(output) {
    return webui.taskScreen.excerpt(output.settings && output.settings.prompt, 60) || 'Earlier image';
  }

  function resultName(output) {
    return webui.taskScreen.shownName(output, imageName(output));
  }

  // settings.source of an image made from a picture: {kind: 'upload', name} or
  // {kind: 'image' | 'upscale' | 'cutout' | 'colorize' | 'blur' | 'detect', id}; null otherwise.
  function pictureSource(output) {
    var source = webui.taskScreen.outputSource(output);
    return source.kind ? source : null;
  }

  // Only an image that started from its picture has a strength; the others with a picture are edits.
  function isStartedFromPicture(output) {
    return pictureSource(output) !== null && typeof output.settings.strength === 'number';
  }

  function isEdited(output) {
    return pictureSource(output) !== null && !isStartedFromPicture(output);
  }

  function hasMarking(output) {
    return Boolean(output.settings && output.settings.mask);
  }

  var SOURCE_RESULT_TEXT = { upscale: 'an enlarged image', cutout: 'a cut-out', colorize: 'a colorized image',
    blur: 'a blurred image', detect: 'an image with marked objects' };

  // "Edited from photo.jpg", or "Started from photo.jpg · 60% changed".
  function pictureSourceText(output) {
    var source = pictureSource(output);
    var picture = source.kind === 'upload' ? source.name || 'a chosen image'
      : SOURCE_RESULT_TEXT[source.kind] || 'an earlier image';
    return isEdited(output) ? 'Edited from ' + picture
      : 'Started from ' + picture + ' · ' + strengthPercent(output.settings.strength) + '% changed' +
        (hasMarking(output) ? ' in the marked part' : '');
  }

  // Reuse settings of an image made from a picture: its original output while it is kept, else the copy
  // kept with the image; with a marking always that copy, the only picture the kept marking fits. A reply
  // that comes after another choice is dropped (the reserved serial).
  function choosePictureOf(output) {
    var source = pictureSource(output);
    var serial = choice.reserve(source.kind === 'upload' ? source.name || '' : '');
    if (!serial) {
      webui.announce(UPLOAD_WAIT_TEXT);
      return;
    }
    function failMarked() {
      choice.fail(serial, 'The image and the marking of this result could not be loaded; choose the image and mark' +
        ' the part again.');
    }
    function chooseMarkedCopy() {
      if (!output.input_url || !output.mask_url) {
        failMarked();
        return;
      }
      Promise.all([webui.fileChoice.fetchFile(output.input_url, source.name || ''),
        webui.fileChoice.fetchFile(output.mask_url, 'marking.png').then(function (marking) {
          // A marking the browser cannot read must not reach the form.
          return webui.imageChoice.readPicture(marking, false).then(function (picture) {
            picture.bitmap.close();
            return marking;
          });
        })]).then(function (files) {
        choice.choose(files[0], serial);
        if (choice.chosen() && choice.chosen().file === files[0]) {
          choice.chosen().marking = files[1];
        }
      }).catch(failMarked);
    }
    function fail() {
      choice.fail(serial, isEdited(output) ? 'The original image of this edit could not be loaded; choose it again.'
        : 'The image this one started from could not be loaded; choose it again.');
    }
    function chooseKeptCopy() {
      if (!output.input_url) {
        fail();
        return;
      }
      webui.fileChoice.fetchFile(output.input_url, source.name || '').then(function (file) {
        choice.choose(file, serial);
      }, fail);
    }
    if (hasMarking(output)) {
      chooseMarkedCopy();
      return;
    }
    // A result of a picture screen has its name there ("Enlarged image"); an image, its prompt.
    var resultName = webui.pictureScreens.outputName(source.kind);
    if (source.kind === 'image' || resultName) {
      webui.api.get('/api/outputs/' + source.kind + '/' + encodeURIComponent(source.id)).then(function (reply) {
        choice.chooseOutput(source.kind, reply.output, resultName || imageName(reply.output), serial);
      }, chooseKeptCopy);
    } else {
      chooseKeptCopy();
    }
  }

  // ------------------------------------------------------------ form

  // Sizes, box ranges and the placeholders.
  function applyEntry(entry) {
    if (!entry || !entry.limits) {
      return;
    }
    limitsEntryId = entry.id;
    limits = entry.limits;
    defaults = entry.defaults || {};
    renderSizes(entry);
    renderSamplers();
    styles.setLimits(limits.styles);
    if (limits.start_image) {
      strengthDefault.setDefault(strengthPercent(limits.start_image.strength_default));
      showStrength();
    }
    byId('image-negative-prompt-box').hidden = !limits.negative_prompt;
    showMode();
    renderHighRes();
  }

  // The guidance the form asks: the box, else the model's default.
  function wantedGuidance() {
    var read = webui.readNumberBox(byId('image-guidance'), false);
    return read.value !== null ? read.value : defaults.guidance;
  }

  // One line when the negative description would be ignored, one when
  // guidance costs a second pass per step.
  function showGuidanceHints(values) {
    var guidance = wantedGuidance();
    var isGuided = typeof guidance === 'number' && guidance > 1;
    byId('image-negative-prompt-help').hidden = !limits || !limits.negative_prompt_needs_guidance ||
      isGuided || values.negativePrompt.trim() === '';
    byId('image-guidance-time').hidden = !limits || !limits.guidance_doubles_step_time || !isGuided;
  }

  function readForm() {
    var size = checkedSize();
    return advanced.read({
      prompt: promptBox.value,
      negativePrompt: negativeBox.value,
      size: size ? size.value : wantedSize,
      count: imageCount.count(),
      sampler: chosenSampler,
      karras: karrasOverride === null ? '' : karrasOverride,
      karrasSampler: karrasSampler,
      highRes: highResSwitch.checked,
      highResScale: chosenHighResScale,
      strength: chosenStrength(),
      style: styles.chosen(),
      styleStrength: styles.strength()
    });
  }

  function writeForm(values) {
    if (typeof values.prompt === 'string') {
      promptBox.value = values.prompt;
    }
    if (typeof values.negativePrompt === 'string') {
      negativeBox.value = values.negativePrompt;
    }
    if (typeof values.size === 'string' && values.size !== '' && !checkSize(values.size)) {
      wantedSize = values.size;
    }
    imageCount.write(values.count);
    if (typeof values.sampler === 'string') {
      chosenSampler = values.sampler;
    }
    if (typeof values.karras === 'boolean' || values.karras === '') {
      karrasOverride = values.karras === '' ? null : values.karras;
      karrasSampler = typeof values.karrasSampler === 'string' ? values.karrasSampler : '';
    }
    reusedSamplerName = values.reusedSamplerName || '';
    if (typeof values.highRes === 'boolean') {
      highResSwitch.checked = values.highRes;
      chosenHighResScale = typeof values.highResScale === 'number' ? values.highResScale : null;
      reusedHighResScale = values.reusedHighResScale || null;
    }
    if (typeof values.strength === 'number' && values.strength > 0) {
      strengthDefault.setChosen(strengthPercent(values.strength));
      showStrength();
    }
    if (typeof values.styleStrength === 'number' && values.styleStrength > 0) {
      styles.setStrength(values.styleStrength);
    }
    if (values.style !== undefined) {
      styles.choose(values.style, Boolean(values.isStyleReused));
    }
    if (limits) {
      renderSamplers();
      renderHighRes();
      choice.render();
    }
    advanced.write(values, negativeBox.value.trim() !== '' || chosenSampler !== '' || karrasOverride !== null ||
      styles.chosen() !== null);
  }

  function validate(values) {
    showGuidanceHints(values);
    var mode = formMode();
    var isEditingNow = mode === 'edit';
    var pictureReason = mode === 'draw' ? '' : choice.reason();
    if (pictureReason) {
      return pictureReason;
    }
    if (values.prompt.trim() === '') {
      return isEditingNow ? 'Describe what to change first.' : 'Describe the image first.';
    }
    var charCount = Array.from(values.prompt).length;
    if (limits && charCount > limits.max_prompt_chars) {
      return webui.tooLongReason(isEditingNow ? 'The instruction' : 'The description', charCount,
        limits.max_prompt_chars);
    }
    var negativeCount = Array.from(values.negativePrompt).length;
    if (limits && negativeCount > limits.max_prompt_chars) {
      return webui.tooLongReason('"Leave out of the image"', negativeCount, limits.max_prompt_chars);
    }
    return advanced.reason(values) || (mode === 'draw' ? imageCount.seedReason(values, limits)
      : mode === 'start' ? tooFewStepsReason(values) : '');
  }

  // The server's start_image_steps_too_few rule, before any upload; '' when a step is left.
  function tooFewStepsReason(values) {
    var typedSteps = webui.readNumberBox(byId('image-steps'), true).value;
    var steps = typedSteps !== null ? typedSteps : defaults.steps;
    return Math.floor(steps * values.strength) < 1 ? 'Raise Steps or "How much to change": ' + steps +
      (steps === 1 ? ' step' : ' steps') + ' at ' + strengthPercent(values.strength) + '% leaves no step to run.' : '';
  }

  // A chosen picture makes one image.
  function batchBodies(body) {
    return body.upload || body.output ? [body] : imageCount.bodies(body);
  }

  // The size as width and height; only the Advanced values the user typed. A chosen
  // picture is uploaded first; an edit sends no size and no sampler.
  function requestBody(values) {
    hideReuseNote();
    var mode = formMode();
    if (mode === 'edit') {
      return choice.sourceBody().then(function (body) {
        body.prompt = values.prompt;
        if (values.negativePrompt.trim() !== '' && !byId('image-negative-prompt-box').hidden) {
          body.negative_prompt = values.negativePrompt;
        }
        return advanced.addToBody(values, body);
      });
    }
    var body = { prompt: values.prompt };
    var size = checkedSize();
    if (size) {
      body.width = Number(size.getAttribute('data-width'));
      body.height = Number(size.getAttribute('data-height'));
    }
    if (values.negativePrompt.trim() !== '' && !byId('image-negative-prompt-box').hidden) {
      body.negative_prompt = values.negativePrompt;
    }
    if (!byId('image-sampler-box').hidden) {
      if (chosenSampler !== '') {
        body.sampler = chosenSampler;
      }
      if (karrasOverride !== null && !karrasBox.disabled) {
        body.karras_sigmas = karrasOverride;
      }
    }
    // The strength stays the model's default.
    if (isHighResOn()) {
      body.highres_fix = { scale: runningHighResScale() };
    }
    if (mode === 'start') {
      body.strength = values.strength;
    }
    var style = styles.requestValue();
    if (style) {
      body.style = style;
    }
    advanced.addToBody(values, body);
    return mode === 'draw' ? body : choice.sourceBody().then(function (source) {
      return Object.assign(source, body);
    });
  }

  // "Reuse settings": prompt, size, model, every value and the seed as Fixed; only
  // the prompts and seed when its model is not on disk (sizes belong to a model).
  function settingsFromOutput(output) {
    var settings = output.settings || {};
    var info = output.info || {};
    var checkpoint = output.checkpoint || {};
    var isOnDisk = Boolean(checkpoint.id) && webui.checkpoints.onDisk('image').some(function (entry) {
      return entry.id === checkpoint.id;
    });
    var seedValues = {
      prompt: settings.prompt || '',
      negativePrompt: settings.negative_prompt || '',
      seedMode: Number.isInteger(info.seed) ? 'fixed' : 'random',
      seed: Number.isInteger(info.seed) ? info.seed : ''
    };
    var note = byId('image-reuse-note');
    webui.setTextIfChanged(note, isOnDisk ? '' : 'The model of this image is not on the server; the other' +
      ' settings were left as they are.');
    note.hidden = isOnDisk;
    if (choice.isUploading()) {
      webui.announce(UPLOAD_WAIT_TEXT);
    } else {
      choice.clear();
    }
    if (!isOnDisk) {
      webui.announce(note.textContent);
      return seedValues;
    }
    webui.checkpoints.select('image', checkpoint.id);
    if (pictureSource(output)) {
      choosePictureOf(output);
    }
    if (isEdited(output)) {
      return {
        prompt: seedValues.prompt,
        negativePrompt: seedValues.negativePrompt,
        steps: typeof info.steps === 'number' ? info.steps : (settings.steps || ''),
        guidance: typeof info.guidance === 'number' ? info.guidance : (settings.guidance || ''),
        seedMode: seedValues.seedMode,
        seed: seedValues.seed
      };
    }
    return {
      prompt: seedValues.prompt,
      negativePrompt: seedValues.negativePrompt,
      // The size asked, before a high res fix enlarged it.
      size: sizeValue(settings.width || info.width, settings.height || info.height),
      highRes: Boolean(settings.highres_fix),
      highResScale: settings.highres_fix ? settings.highres_fix.scale : null,
      reusedHighResScale: settings.highres_fix ? settings.highres_fix.scale : null,
      steps: typeof info.steps === 'number' ? info.steps : (settings.steps || ''),
      guidance: typeof info.guidance === 'number' ? info.guidance : (settings.guidance || ''),
      // A record from before samplers were recorded ran the model's own.
      sampler: info.sampler || (info.scheduler ? 'auto' : ''),
      // Off with a marking, whatever the user chose.
      karras: typeof info.karras_sigmas === 'boolean' && !hasMarking(output) ? info.karras_sigmas : '',
      karrasSampler: info.sampler || '',
      reusedSamplerName: info.sampler_name || '',
      strength: settings.strength,
      style: settings.style || null,
      styleStrength: settings.style ? settings.style.strength : undefined,
      isStyleReused: Boolean(settings.style),
      seedMode: Number.isInteger(info.seed) ? 'fixed' : 'random',
      seed: Number.isInteger(info.seed) ? info.seed : ''
    };
  }

  // "512 × 512 · 25 steps · DPM++ 2M Karras · style Ink (0.8) · took 1 min 12 s", after the pictureSourceText of one;
  // a high res fix adds its first size: "768 × 768 (high res fix from 512 × 512)".
  function detailText(output) {
    var info = output.info || {};
    var settings = output.settings || {};
    var parts = pictureSource(output) ? [pictureSourceText(output)] : [];
    if (info.width && info.height) {
      parts.push(info.width + ' × ' + info.height + (settings.highres_fix && settings.width && settings.height
        ? ' (high res fix from ' + settings.width + ' × ' + settings.height + ')' : ''));
    }
    if (info.steps) {
      parts.push(info.steps + (info.steps === 1 ? ' step' : ' steps'));
    }
    if (info.sampler_name) {
      parts.push(info.sampler_name + (info.karras_sigmas ? ' Karras' : ''));
    }
    if (settings.style) {
      parts.push('style ' + settings.style.name + ' (' + settings.style.strength + ')');
    }
    if (typeof info.elapsed_seconds === 'number') {
      parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
    }
    return parts.join(' · ');
  }

  function altText(output) {
    var prompt = (output.settings && output.settings.prompt) || '';
    return isEdited(output) ? 'Edited: ' + prompt : prompt;
  }

  var compareView = webui.createCompareView('image', 'edited', {
    ids: function () {
      return taskScreen.shownIds();
    },
    find: function (id) {
      return taskScreen.findOutput(id);
    },
    alt: altText
  });

  function fileName(output) {
    return webui.taskScreen.savedBase(output, 'image-' + output.id) + '.png';
  }

  var jpegSave = webui.pictureScreens.createJpegSave('image', fileName);

  // An image made from a picture shows it over the result (input_url), as Image Enlarge does.
  function renderResult(output) {
    var prompt = (output.settings && output.settings.prompt) || '';
    compareView.setResultWords(isStartedFromPicture(output) ? 'new' : 'edited',
      isStartedFromPicture(output) ? 'New' : 'Edited');
    compareView.show(output);
    jpegSave.show(output);
    showEditBlock(byId('image-edit'), false, output);
    webui.pictureScreens.refreshActions();
    resultImage.alt = altText(output);
    webui.setTextIfChanged(byId('image-result-prompt'), prompt);
    webui.setTextIfChanged(byId('image-result-detail'), detailText(output));
  }

  function renderItem(output) {
    var card = webui.cloneTemplate('tpl-image-card');
    var prompt = (output.settings && output.settings.prompt) || '';
    card.setAttribute('data-image-id', output.id);
    var thumbnail = webui.field(card, 'thumbnail');
    thumbnail.src = output.url;
    webui.fillFields(card, { name: webui.taskScreen.shownName(output, ''), prompt: altText(output) });
    webui.field(card, 'name-line').hidden = !output.name_by_user;
    webui.field(card, 'prompt').classList.toggle('picture-card-size', Boolean(output.name_by_user));
    var openButton = card.querySelector('[data-action="open"]');
    openButton.setAttribute('aria-label', 'Show this ' + (isEdited(output) ? 'edited ' : '') + 'image large: ' +
      webui.taskScreen.excerpt(webui.taskScreen.shownName(output, prompt), 60));
    webui.pictureScreens.wireCardActions(card, 'image', output, imageName(output));
    var editButton = card.querySelector('[data-action="edit"]');
    editButton.addEventListener('click', function () {
      editOutput('image', output, imageName(output));
    });
    showEditBlock(editButton, true, output);
    return card;
  }

  // The parts the job reads: five for an edit, three for a new image.
  function jobParts(job) {
    return isEditJob(job) ? EDIT_PARTS : IMAGE_PARTS;
  }

  // The phase lines of the parts as "Reading the model (part 2 of 5)".
  function phaseRules(job) {
    var parts = jobParts(job);
    return parts.map(function (line, partPos) {
      return { pattern: new RegExp('^' + line + '$'), text: 'Reading the model (' + partText(partPos, parts) + ')' };
    });
  }

  function partText(partPos, parts) {
    return 'part ' + (partPos + 1) + ' of ' + parts.length;
  }

  // An edit reads its parts while it generates, where the phase log is not shown: "part 2 of 5"
  // of the last part line, in the numbering of phaseRules.
  function editPartText(job) {
    var phases = job.phases || [];
    for (var phasePos = phases.length - 1; phasePos >= 0 && isEditJob(job); phasePos -= 1) {
      var partPos = EDIT_PARTS.indexOf(phases[phasePos]);
      if (partPos >= 0) {
        return partText(partPos, EDIT_PARTS);
      }
    }
    return '';
  }

  taskScreen = webui.createTaskScreen({
    screen: 'image',
    task: 'image',
    kind: 'image',
    endpoint: function (body) {
      return (body.upload || body.output) && body.strength === undefined ? '/api/image-edit' : '/api/image';
    },
    submitLabel: function (job) {
      return isEditJob(job) ? 'Edit' : 'Generate';
    },
    failureTitle: function (job) {
      return isEditJob(job) ? 'The image was not edited.' : 'The image was not made.';
    },
    doneAnnouncement: function (job) {
      return isEditJob(job) ? 'The edited image is ready.' : 'The image is ready.';
    },
    deleteTitle: function (output) {
      return isEdited(output) ? 'Delete this edited image?' : 'Delete this image?';
    },
    deleteText: function (output) {
      return '"' + webui.taskScreen.excerpt(output.settings && output.settings.prompt) + '"' +
        (pictureSource(output) ? ' and the copy of its original kept with it are' : ' is') + ' deleted from the server.';
    },
    deletedAnnouncement: 'Image deleted.',
    deleteFailureTitle: 'The image was not deleted.',
    stoppingText: 'Stopping…',
    keptNoun: 'images',
    fileName: fileName,
    // The server words each step ("Step 12 of 25"), the reading of a part
    // ("Preparing the model for this request") and the end ("Finishing the image").
    progressText: function (job) {
      if (job.state !== 'running') {
        return '';
      }
      var detail = job.detail || '';
      var partText = detail === PREPARING_TEXT ? editPartText(job) : '';
      return partText ? detail + ' (' + partText + ')' : detail;
    },
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    onRefused: function (body, error) {
      // Another style chosen while the picture was being sent stays chosen.
      if (error.code !== 'style_unknown' || !styles.dropUnknown(body.style.id)) {
        return '';
      }
      return 'This style is no longer on the server, so Style was set to None. Choose another style, or press' +
        ' Generate to make the image without one.';
    },
    batchBodies: batchBodies,
    batchPartName: 'Image',
    settingsFromOutput: settingsFromOutput,
    hideReuseNote: hideReuseNote,
    pictureChoice: choice,
    resultBodyId: 'image-result-figure',
    recentListId: 'image-gallery',
    phaseRules: phaseRules,
    resultActionIds: { reuse: 'image-reuse-settings', remove: 'image-delete' },
    focusAfterDoneId: 'image-download',
    nameLineId: 'image-result-name',
    seedLineId: 'image-result-seed',
    useSeed: advanced.useSeed,
    renderResult: renderResult,
    renderItem: renderItem,
    resultName: resultName,
    thumbnailUrl: function (output) {
      return output.url;
    }
  });

  // Enlarge, Cut out, Ask in Chat and Classify (picture-screen.js) send the image shown large to their screen.
  webui.pictureScreens.wireResultActions('image', 'image', taskScreen.currentOutput, imageName);
  webui.checkpoints.subscribe(function () {
    refreshEditBlocks();
    showMode();
  });
  byId('image-edit').addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    if (output) {
      editOutput('image', output, imageName(output));
    }
  });
  removePictureButton.addEventListener('click', function () {
    choice.clear();
    taskScreen.forgetReuse();
    chooseButton.focus();
  });

  screen.addEventListener('webui:checkpoint', function (event) {
    applyEntry(event.detail.entry);
    taskScreen.rememberForm();
    taskScreen.validate();
  });
  showMode();

  webui.imageEdit = { editOutput: editOutput, showEditBlock: showEditBlock };
})();
