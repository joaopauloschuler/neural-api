/*
 * image.js -- the Image screen: the description, the size presets of the
 * image model, the Advanced settings (empty box = the model's default; the
 * sampler of a Stable Diffusion model starts on its default), and
 * webui.createTaskScreen for POST /api/image and the gallery of
 * GET /api/outputs/image. Sizes, ranges and defaults come from the image
 * model's "sizes", "limits" and "defaults" in GET /api/checkpoints/<id>.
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

  // The three model parts of both pipelines, in the order a load reads them.
  var PHASE_RULES = [
    { pattern: /^Reading the text encoder$/, text: 'Reading the model (part 1 of 3)' },
    { pattern: /^Reading the image network$/, text: 'Reading the model (part 2 of 3)' },
    { pattern: /^Reading the image decoder$/, text: 'Reading the model (part 3 of 3)' }
  ];

  var promptBox = byId('image-prompt');
  var negativeBox = byId('image-negative-prompt');
  var sizeOptions = byId('image-size-options');
  var resultImage = byId('image-result-image');
  var samplerSelect = byId('image-sampler');
  var karrasBox = byId('image-karras');
  var advanced = webui.taskScreen.advancedSettings('image', ADVANCED_FIELDS);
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
    var id = shownSamplerId();
    var isUsed = usesKarras(id);
    var help = 'Spends more of the steps on fine detail.';
    var modelSampler = limits && limits.model_sampler;
    var notice = id === 'auto' && modelSampler && modelSampler.notice ? modelSampler.notice : '';
    karrasBox.disabled = !isUsed;
    karrasBox.checked = isUsed && (karrasOverride !== null ? karrasOverride : defaultKarras(id));
    if (!isUsed) {
      help += ' ' + (id !== 'auto' ? samplerOf(id).name : modelSampler ? modelSampler.name
        : "The model's own sampler") + ' does not use it.';
    }
    webui.setTextIfChanged(byId('image-karras-help'), help);
    webui.setTextIfChanged(byId('image-sampler-notice'), notice
      ? "This model's own settings ask for more than this program does (" + notice + ').' : '');
    byId('image-sampler-notice').hidden = notice === '';
  }

  // The select: the model's own first, then the offered samplers; hidden
  // for a model without a sampler choice.
  function renderSamplers() {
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
        var note = byId('image-reuse-note');
        webui.setTextIfChanged(note, 'This image was made with ' + reusedSamplerName +
          ', which is no longer offered; Sampler under Advanced was set to the default.');
        note.hidden = false;
        webui.announce(note.textContent);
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
    normalizeKarras();
    showKarras();
  });
  karrasBox.addEventListener('change', function () {
    karrasOverride = karrasBox.checked;
    karrasSampler = shownSamplerId();
    normalizeKarras();
  });

  // ------------------------------------------------------------ form

  // Sizes, box ranges and the placeholders.
  function applyEntry(entry) {
    if (!entry || !entry.limits) {
      return;
    }
    limits = entry.limits;
    defaults = entry.defaults || {};
    renderSizes(entry);
    advanced.applyLimits(limits, defaults);
    renderSamplers();
    byId('image-negative-prompt-box').hidden = !limits.negative_prompt;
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
      sampler: chosenSampler,
      karras: karrasOverride === null ? '' : karrasOverride,
      karrasSampler: karrasSampler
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
    if (typeof values.sampler === 'string') {
      chosenSampler = values.sampler;
    }
    if (typeof values.karras === 'boolean' || values.karras === '') {
      karrasOverride = values.karras === '' ? null : values.karras;
      karrasSampler = typeof values.karrasSampler === 'string' ? values.karrasSampler : '';
    }
    reusedSamplerName = values.reusedSamplerName || '';
    if (limits) {
      renderSamplers();
    }
    advanced.write(values, negativeBox.value.trim() !== '' || chosenSampler !== '' || karrasOverride !== null);
  }

  function validate(values) {
    showGuidanceHints(values);
    if (values.prompt.trim() === '') {
      return 'Describe the image first.';
    }
    var charCount = Array.from(values.prompt).length;
    if (limits && charCount > limits.max_prompt_chars) {
      return webui.tooLongReason('The description', charCount, limits.max_prompt_chars);
    }
    var negativeCount = Array.from(values.negativePrompt).length;
    if (limits && negativeCount > limits.max_prompt_chars) {
      return webui.tooLongReason('"Leave out of the image"', negativeCount, limits.max_prompt_chars);
    }
    return advanced.reason(values);
  }

  // The size as width and height; only the Advanced values the user typed.
  function requestBody(values) {
    var body = { prompt: values.prompt };
    byId('image-reuse-note').hidden = true;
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
    return advanced.addToBody(values, body);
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
    webui.setTextIfChanged(note, isOnDisk ? '' : 'The model of this image is not on this computer; the other' +
      ' settings were left as they are.');
    note.hidden = isOnDisk;
    if (!isOnDisk) {
      webui.announce(note.textContent);
      return seedValues;
    }
    webui.checkpoints.select('image', checkpoint.id);
    return {
      prompt: seedValues.prompt,
      negativePrompt: seedValues.negativePrompt,
      size: sizeValue(info.width || settings.width, info.height || settings.height),
      steps: typeof info.steps === 'number' ? info.steps : (settings.steps || ''),
      guidance: typeof info.guidance === 'number' ? info.guidance : (settings.guidance || ''),
      // A record from before samplers were recorded ran the model's own.
      sampler: info.sampler || (info.scheduler ? 'auto' : ''),
      karras: typeof info.karras_sigmas === 'boolean' ? info.karras_sigmas : '',
      karrasSampler: info.sampler || '',
      reusedSamplerName: info.sampler_name || '',
      seedMode: Number.isInteger(info.seed) ? 'fixed' : 'random',
      seed: Number.isInteger(info.seed) ? info.seed : ''
    };
  }

  // "512 × 512 · 25 steps · DPM++ 2M Karras · took 1 min 12 s".
  function detailText(output) {
    var info = output.info || {};
    var parts = [];
    if (info.width && info.height) {
      parts.push(info.width + ' × ' + info.height);
    }
    if (info.steps) {
      parts.push(info.steps + (info.steps === 1 ? ' step' : ' steps'));
    }
    if (info.sampler_name) {
      parts.push(info.sampler_name + (info.karras_sigmas ? ' Karras' : ''));
    }
    if (typeof info.elapsed_seconds === 'number') {
      parts.push(webui.taskScreen.tookText(info.elapsed_seconds));
    }
    return parts.join(' · ');
  }

  // The width and height attributes keep the page still while the file loads.
  function renderResult(output) {
    var info = output.info || {};
    var prompt = (output.settings && output.settings.prompt) || '';
    if (resultImage.getAttribute('src') !== output.url) {
      resultImage.width = info.width || 0;
      resultImage.height = info.height || 0;
      resultImage.src = output.url;
    }
    resultImage.alt = prompt;
    webui.setTextIfChanged(byId('image-result-prompt'), prompt);
    webui.setTextIfChanged(byId('image-result-detail'), detailText(output));
  }

  function renderItem(output) {
    var card = webui.cloneTemplate('tpl-image-card');
    var prompt = (output.settings && output.settings.prompt) || '';
    card.setAttribute('data-image-id', output.id);
    var thumbnail = webui.field(card, 'thumbnail');
    thumbnail.src = output.url;
    webui.setTextIfChanged(webui.field(card, 'prompt'), prompt);
    var openButton = card.querySelector('[data-action="open"]');
    openButton.setAttribute('aria-label', 'Show this image large: ' + webui.taskScreen.excerpt(prompt, 60));
    var enlargeButton = card.querySelector('[data-action="enlarge"]');
    enlargeButton.addEventListener('click', function () {
      webui.enlarge.enlargeOutput('image', output);
    });
    showEnlargeBlock(enlargeButton);
    return card;
  }

  // "Enlarge" waits with Image Enlarge's sentence while its model file is not usable.
  function showEnlargeBlock(button) {
    var availability = webui.checkpoints.availability('upscale');
    webui.setDisabledReason(button, 'enlarge', availability.state === 'unusable'
      ? webui.checkpoints.unusableText(availability.entry) : null);
  }

  taskScreen = webui.createTaskScreen({
    screen: 'image',
    task: 'image',
    kind: 'image',
    endpoint: '/api/image',
    submitLabel: 'Generate',
    failureTitle: 'The image was not made.',
    doneAnnouncement: 'The image is ready.',
    deleteTitle: 'Delete this image?',
    deleteText: function (output) {
      return '"' + webui.taskScreen.excerpt(output.settings && output.settings.prompt) + '" is deleted from this computer.';
    },
    deletedAnnouncement: 'Image deleted.',
    deleteFailureTitle: 'The image was not deleted.',
    stoppingText: 'Stopping…',
    keptText: function (maxKept) {
      return 'This computer keeps your newest ' + maxKept + ' images; older ones are deleted automatically.';
    },
    fileName: function (output) {
      return 'image-' + output.id + '.png';
    },
    // The server words each step ("Step 12 of 25"), the reading of a part
    // ("Preparing the model for this request") and the end ("Finishing the image").
    progressText: function (job) {
      return job.state === 'running' ? job.detail || '' : '';
    },
    readForm: readForm,
    writeForm: writeForm,
    validate: validate,
    requestBody: requestBody,
    settingsFromOutput: settingsFromOutput,
    resultBodyId: 'image-result-figure',
    recentListId: 'image-gallery',
    phaseRules: PHASE_RULES,
    resultActionIds: { reuse: 'image-reuse-settings', remove: 'image-delete' },
    focusAfterDoneId: 'image-download',
    seedLineId: 'image-result-seed',
    useSeed: advanced.useSeed,
    renderResult: renderResult,
    renderItem: renderItem
  });

  // Image Enlarge (enlarge.js) takes the image shown large and shows the job on its screen.
  webui.checkpoints.subscribe(function () {
    showEnlargeBlock(byId('image-enlarge'));
    document.querySelectorAll('#image-gallery [data-action="enlarge"]').forEach(showEnlargeBlock);
  });
  byId('image-enlarge').addEventListener('click', function () {
    var output = taskScreen.currentOutput();
    if (output) {
      webui.enlarge.enlargeOutput('image', output);
    }
  });

  byId('screen-image').addEventListener('webui:checkpoint', function (event) {
    applyEntry(event.detail.entry);
    taskScreen.rememberForm();
    taskScreen.validate();
  });
})();
