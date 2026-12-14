// The Chat screen: conversations kept in localStorage, the load of the chat
// model through POST /api/chat/load, replies streamed from
// POST /v1/chat/completions, Markdown rendering, per-message actions and the
// settings panel.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  // One key per conversation, so two tabs never overwrite each other's conversations.
  var CONVERSATION_KEY_PREFIX = 'webui.chat.conversation.v1.';
  var OPEN_KEY = 'webui.chat.open.v1';
  var LEGACY_CONVERSATIONS_KEY = 'webui.chat.conversations.v1';
  var SETTINGS_KEY = 'webui.chat.settings.v1';
  var RENDER_INTERVAL_MS = 80;
  var PARTIAL_SAVE_MS = 3000;
  var TITLE_MAX_LENGTH = 60;
  var STICK_TO_END_PX = 48;
  var COPIED_LABEL_MS = 1500;
  var DISABLED_KEY = 'chat';
  var STORAGE_DISABLED_KEY = 'chat-storage';
  var SETTINGS_DISABLED_KEY = 'chat-settings';
  var THINK_OPEN = '<think>';
  var THINK_CLOSE = '</think>';
  var MESSAGE_STATES = { streaming: true, done: true, stopped: true, failed: true };
  var CONTEXT_FULL_TEXT = 'This conversation is longer than the model can read. Start a new chat, or edit an earlier message: the messages after it are removed.';
  // Tags the rendered Markdown never needs; images would also load from other sites.
  // No id, name or data-* attribute, so a reply cannot pose as a part of the page.
  var PURIFY_OPTIONS = {
    FORBID_TAGS: ['img', 'style', 'form', 'input', 'button', 'textarea', 'select',
      'iframe', 'video', 'audio', 'source', 'picture', 'svg', 'math'],
    FORBID_ATTR: ['style', 'id', 'name'],
    ALLOW_DATA_ATTR: false,
    SANITIZE_NAMED_PROPS: true
  };
  var LANGUAGE_CLASS = /^language-[\w+#.-]+$/;
  // The Advanced boxes: request field, element id, whole numbers only.
  var SAMPLING_FIELDS = [
    { key: 'max_tokens', inputId: 'chat-max-tokens', isInteger: true },
    { key: 'top_p', inputId: 'chat-top-p', isInteger: false },
    { key: 'top_k', inputId: 'chat-top-k', isInteger: true },
    { key: 'min_p', inputId: 'chat-min-p', isInteger: false },
    { key: 'repetition_penalty', inputId: 'chat-repetition-penalty', isInteger: false },
    { key: 'frequency_penalty', inputId: 'chat-frequency-penalty', isInteger: false },
    { key: 'presence_penalty', inputId: 'chat-presence-penalty', isInteger: false }
  ];
  // The engine uses one sampler, top-k before top-p before min-p: setting one turns the others off.
  var SAMPLER_KEYS = ['top_k', 'top_p', 'min_p'];
  // Fields whose value means "off" when it equals this.
  var OFF_VALUES = { top_p: 0, top_k: 0, min_p: 0, repetition_penalty: 1, frequency_penalty: 0, presence_penalty: 0 };
  // The engine's load notices that have a plain wording (webui.renderPhaseLog
  // adds the common ones); the others show only under Details.
  var PLAIN_PHASES = [
    { pattern: /^Tokenizer loaded/, text: 'Reading the word list' },
    { pattern: /^Loading .* \.\.\.$/, text: 'Reading the model files' },
    { pattern: /^Model loaded in/, text: 'Reading the model files' },
    { pattern: /^GPU weights uploaded/, text: 'Copying the model to the graphics card' },
    { pattern: /^(Model: |int8 KV cache|KV-cache reuse|conversation slots|cache checkpoints)/, text: 'Preparing memory' }
  ];

  var screen = byId('screen-chat');
  var scroller = byId('chat-scroll');
  var messageList = byId('chat-messages');
  var conversationList = byId('chat-conversation-list');
  var input = byId('chat-input');
  var FULL_PLACEHOLDER = input.placeholder;
  var sendButton = byId('chat-send');

  var data = { openId: null, conversations: [] };
  var settings = {};
  var defaultsReply = null;         // GET /api/chat/defaults/<id> of the selected model
  var defaultsModelId = null;
  var activeRequest = null;         // the reply being loaded or streamed
  var messageElements = {};         // message id -> element of the open conversation
  var isStuckToEnd = true;
  var renamingId = null;
  var isStorageBroken = false;

  // ---------------------------------------------------------------- storage

  function newId(prefix) {
    return prefix + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  function parseStored(text) {
    try {
      return text ? JSON.parse(text) : null;
    } catch (parseError) {
      return null;
    }
  }

  function readStored(key) {
    return parseStored(window.localStorage.getItem(key));
  }

  function isQuotaError(error) {
    return error && (error.name === 'QuotaExceededError' || error.code === 22 ||
      error.name === 'NS_ERROR_DOM_QUOTA_REACHED');
  }

  // Saves key; false after it showed why it could not.
  function writeStored(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
      return true;
    } catch (storageError) {
      if (isQuotaError(storageError)) {
        showScreenError('This conversation was not saved.',
          'The browser has no room left for this page. Delete old conversations, then send again.');
      } else {
        showScreenError('This conversation was not saved.',
          'The browser does not let this page store data. Allow site data for this address, then reload the page.');
      }
      return false;
    }
  }

  function conversationKey(id) {
    return CONVERSATION_KEY_PREFIX + id;
  }

  function saveConversation(conversation) {
    if (conversation.isDeleted) {
      return true;
    }
    return writeStored(conversationKey(conversation.id), conversation);
  }

  function saveOpenId() {
    try {
      window.localStorage.setItem(OPEN_KEY, data.openId || '');
    } catch (storageError) {
      // Only which conversation opens first is lost.
    }
  }

  function isFiniteNumber(value) {
    return typeof value === 'number' && isFinite(value);
  }

  // A stored message made safe to show, or null when nothing usable is left.
  function cleanMessage(raw, isOtherTab) {
    if (!raw || typeof raw !== 'object' || typeof raw.text !== 'string' ||
        (raw.role !== 'user' && raw.role !== 'assistant')) {
      return null;
    }
    var message = { id: typeof raw.id === 'string' && raw.id ? raw.id : newId('m'), role: raw.role, text: raw.text };
    if (raw.role === 'user') {
      return message;
    }
    message.state = MESSAGE_STATES[raw.state] ? raw.state : 'done';
    // A reply cut by a reload ends as stopped; another tab may still be writing it.
    if (message.state === 'streaming' && !isOtherTab) {
      message.state = 'stopped';
    }
    if (message.state === 'failed') {
      message.error = typeof raw.error === 'string' && raw.error ? raw.error : 'The answer was not finished. Press Regenerate to try again.';
    }
    if (isFiniteNumber(raw.tokenCount) && raw.tokenCount >= 0) {
      message.tokenCount = raw.tokenCount;
    }
    if (isFiniteNumber(raw.tokensPerSecond) && raw.tokensPerSecond >= 0) {
      message.tokensPerSecond = raw.tokensPerSecond;
    }
    if (typeof raw.model === 'string') {
      message.model = raw.model;
    }
    if (typeof raw.hasReasoning === 'boolean') {
      message.hasReasoning = raw.hasReasoning;
    }
    return message;
  }

  // A stored conversation made safe to show, or null when it is not one.
  function cleanConversation(raw, isOtherTab) {
    if (!raw || typeof raw !== 'object' || typeof raw.id !== 'string' || !raw.id) {
      return null;
    }
    var now = Date.now();
    var messages = Array.isArray(raw.messages) ? raw.messages : [];
    return {
      id: raw.id,
      title: typeof raw.title === 'string' ? raw.title : '',
      isTitleSet: raw.isTitleSet === true,
      systemPrompt: typeof raw.systemPrompt === 'string' ? raw.systemPrompt : '',
      createdMs: isFiniteNumber(raw.createdMs) ? raw.createdMs : now,
      updatedMs: isFiniteNumber(raw.updatedMs) ? raw.updatedMs : now,
      messages: messages.map(function (rawMessage) {
        return cleanMessage(rawMessage, isOtherTab);
      }).filter(Boolean)
    };
  }

  // The conversations of an earlier build, kept under one key, move to one key each.
  function moveLegacyConversations() {
    var legacy = readStored(LEGACY_CONVERSATIONS_KEY);
    if (!legacy) {
      return;
    }
    if (Array.isArray(legacy.conversations)) {
      legacy.conversations.forEach(function (rawConversation) {
        var conversation = cleanConversation(rawConversation, false);
        if (conversation && window.localStorage.getItem(conversationKey(conversation.id)) === null) {
          window.localStorage.setItem(conversationKey(conversation.id), JSON.stringify(conversation));
        }
      });
      if (typeof legacy.openId === 'string') {
        window.localStorage.setItem(OPEN_KEY, legacy.openId);
      }
    }
    window.localStorage.removeItem(LEGACY_CONVERSATIONS_KEY);
  }

  function chatStorageKeys() {
    var keys = [];
    for (var keyPos = 0; keyPos < window.localStorage.length; keyPos++) {
      var key = window.localStorage.key(keyPos);
      if (key && key.indexOf(CONVERSATION_KEY_PREFIX) === 0) {
        keys.push(key);
      }
    }
    return keys;
  }

  // Reads every conversation; a damaged one is dropped from the list and the storage.
  function loadStored() {
    moveLegacyConversations();
    data.conversations = [];
    chatStorageKeys().forEach(function (key) {
      var conversation = cleanConversation(readStored(key), false);
      if (conversation && conversationKey(conversation.id) === key) {
        data.conversations.push(conversation);
      } else {
        window.localStorage.removeItem(key);
      }
    });
    data.openId = window.localStorage.getItem(OPEN_KEY) || null;
    if (data.openId && !openConversation()) {
      data.openId = null;
    }
    var storedSettings = readStored(SETTINGS_KEY);
    settings = storedSettings && typeof storedSettings === 'object' && !Array.isArray(storedSettings) ? storedSettings : {};
  }

  // Another tab saved or deleted a conversation: take its version, except for
  // the conversation this tab is writing a reply into.
  function onStorageChange(event) {
    if (isStorageBroken || !event.key || event.key.indexOf(CONVERSATION_KEY_PREFIX) !== 0) {
      return;
    }
    var id = event.key.slice(CONVERSATION_KEY_PREFIX.length);
    if (activeRequest && activeRequest.conversation.id === id) {
      return;
    }
    var known = findConversation(id);
    var conversation = cleanConversation(parseStored(event.newValue), true);
    if (conversation && conversation.id !== id) {
      return;
    }
    if (known) {
      data.conversations.splice(data.conversations.indexOf(known), 1);
      known.isDeleted = !conversation;
    }
    if (conversation) {
      data.conversations.push(conversation);
    }
    if (data.openId === id && !conversation) {
      data.openId = null;
    }
    renderConversationList();
    if (data.openId === id || (known && !conversation && data.openId === null)) {
      renderHeader();
      renderMessages();
    }
  }

  // ---------------------------------------------------------------- conversations

  function findConversation(id) {
    return data.conversations.filter(function (conversation) {
      return conversation.id === id;
    })[0] || null;
  }

  function openConversation() {
    return findConversation(data.openId);
  }

  function createConversation() {
    var conversation = {
      id: newId('c'),
      title: '',
      isTitleSet: false,
      systemPrompt: '',
      createdMs: Date.now(),
      updatedMs: Date.now(),
      messages: []
    };
    data.conversations.push(conversation);
    data.openId = conversation.id;
    saveOpenId();
    return conversation;
  }

  function touch(conversation) {
    conversation.updatedMs = Date.now();
  }

  // The first line of Text, cut at a word to TITLE_MAX_LENGTH characters.
  function titleFromText(text) {
    var oneLine = text.replace(/\s+/g, ' ').trim();
    if (oneLine.length <= TITLE_MAX_LENGTH) {
      return oneLine;
    }
    var cut = oneLine.slice(0, TITLE_MAX_LENGTH);
    var spacePos = cut.lastIndexOf(' ');
    return (spacePos > TITLE_MAX_LENGTH / 2 ? cut.slice(0, spacePos) : cut) + '...';
  }

  function conversationTitle(conversation) {
    return conversation && conversation.title ? conversation.title : 'New chat';
  }

  function retitle(conversation) {
    if (conversation.isTitleSet) {
      return;
    }
    var firstUser = conversation.messages.filter(function (message) {
      return message.role === 'user';
    })[0];
    conversation.title = firstUser ? titleFromText(firstUser.text) : '';
  }

  function isEmptyConversation(conversation) {
    return conversation.messages.length === 0 && !conversation.systemPrompt;
  }

  function renderConversationList() {
    if (renamingId !== null) {
      return;
    }
    conversationList.textContent = '';
    data.conversations.slice().sort(function (conversationA, conversationB) {
      return conversationB.updatedMs - conversationA.updatedMs;
    }).forEach(function (conversation) {
      var row = webui.cloneTemplate('tpl-conversation-row');
      row.setAttribute('data-conversation-id', conversation.id);
      webui.fillFields(row, { title: conversationTitle(conversation) });
      if (conversation.id === data.openId) {
        row.setAttribute('aria-current', 'true');
      }
      conversationList.appendChild(row);
    });
  }

  function selectConversation(id) {
    data.openId = id;
    saveOpenId();
    isStuckToEnd = true;
    renderAll();
    var sidebar = window.bootstrap && window.bootstrap.Offcanvas.getInstance(byId('chat-sidebar'));
    if (sidebar) {
      sidebar.hide();
    }
  }

  function startNewConversation() {
    var current = openConversation();
    if (!current || !isEmptyConversation(current)) {
      createConversation();
    }
    selectConversation(data.openId);
    input.focus();
  }

  function startRename(row, conversation) {
    renamingId = conversation.id;
    row.setAttribute('data-state', 'renaming');
    var titleInput = webui.field(row, 'title-input');
    titleInput.value = conversationTitle(conversation);
    titleInput.focus();
    titleInput.select();
  }

  function endRename(row, isSaved) {
    var conversation = findConversation(renamingId);
    var titleInput = webui.field(row, 'title-input');
    renamingId = null;
    if (conversation && isSaved && titleInput.value.trim()) {
      conversation.title = titleInput.value.trim();
      conversation.isTitleSet = true;
      saveConversation(conversation);
    }
    renderConversationList();
    renderHeader();
  }

  function deleteConversation(conversation) {
    if (activeRequest && activeRequest.conversation === conversation) {
      webui.announce('Wait until the answer is finished, or press Stop, then delete the conversation.');
      return;
    }
    webui.confirm({
      title: 'Delete this conversation?',
      text: '"' + conversationTitle(conversation) + '" and all its messages are removed from this browser.',
      acceptLabel: 'Delete'
    }).then(function (isAccepted) {
      if (!isAccepted) {
        return;
      }
      data.conversations = data.conversations.filter(function (other) {
        return other !== conversation;
      });
      conversation.isDeleted = true;
      window.localStorage.removeItem(conversationKey(conversation.id));
      if (data.openId === conversation.id) {
        var newest = data.conversations.slice().sort(function (conversationA, conversationB) {
          return conversationB.updatedMs - conversationA.updatedMs;
        })[0];
        data.openId = newest ? newest.id : null;
        saveOpenId();
      }
      renderAll();
    });
  }

  // ---------------------------------------------------------------- reply text

  // Where the first </think> outside a fenced code block starts, or -1.
  function reasoningEndPos(text) {
    var isInFence = false;
    var lineStart = 0;
    var lines = text.split('\n');
    for (var linePos = 0; linePos < lines.length; linePos++) {
      var line = lines[linePos];
      if (/^\s*(```|~~~)/.test(line)) {
        isInFence = !isInFence;
      } else if (!isInFence && line.indexOf(THINK_CLOSE) >= 0) {
        return lineStart + line.indexOf(THINK_CLOSE);
      }
      lineStart += line.length + 1;
    }
    return -1;
  }

  // {reasoning, answer} of a reply whose format writes reasoning; Qwen templates open
  // <think> in the prompt, so "reasoning</think>answer" has no opening tag.
  function splitReasoning(message) {
    var text = message.text;
    if (message.hasReasoning !== true) {
      return { reasoning: '', answer: text };
    }
    var leading = /^\s*<think>/.exec(text);
    var reasoningStart = leading ? leading[0].length : 0;
    var closePos = reasoningEndPos(text);
    if (closePos >= reasoningStart) {
      return {
        reasoning: text.slice(reasoningStart, closePos).trim(),
        answer: text.slice(closePos + THINK_CLOSE.length).replace(/^\s+/, '')
      };
    }
    if (leading) {
      return { reasoning: text.slice(reasoningStart).trim(), answer: '' };
    }
    return { reasoning: '', answer: text };
  }

  function answerText(message) {
    return message.role === 'user' ? message.text : splitReasoning(message).answer;
  }

  // ---------------------------------------------------------------- rendering

  // Classes only as far as the language of a code block needs them.
  function stripClasses(container) {
    container.querySelectorAll('[class]').forEach(function (element) {
      var languageClass = element.tagName === 'CODE' ? element.className.split(/\s+/).filter(function (name) {
        return LANGUAGE_CLASS.test(name);
      })[0] : null;
      if (languageClass) {
        element.className = languageClass;
      } else {
        element.removeAttribute('class');
      }
    });
  }

  function renderMarkdown(container, markdownText) {
    var html = window.marked.parse(markdownText, { gfm: true, breaks: false, async: false });
    container.innerHTML = window.DOMPurify.sanitize(html, PURIFY_OPTIONS);
    stripClasses(container);
    container.querySelectorAll('a[href]').forEach(function (link) {
      link.setAttribute('target', '_blank');
      link.setAttribute('rel', 'noopener noreferrer');
    });
    container.querySelectorAll('pre').forEach(function (pre) {
      var sourceCode = pre.querySelector('code');
      var language = sourceCode && sourceCode.className ? sourceCode.className.slice('language-'.length) : '';
      var block = webui.cloneTemplate('tpl-code-block');
      var code = block.querySelector('code');
      code.textContent = (sourceCode || pre).textContent.replace(/\n$/, '');
      webui.fillFields(block, { language: language });
      if (language && window.hljs && window.hljs.getLanguage(language)) {
        code.className = 'language-' + language;
        window.hljs.highlightElement(code);
      }
      pre.replaceWith(block);
    });
  }

  // "12 tokens · 8.3 tokens per second"; '' while nothing is known.
  function statsText(message) {
    if (!isFiniteNumber(message.tokenCount) || message.tokenCount === 0) {
      return '';
    }
    var text = message.tokenCount === 1 ? '1 token' : message.tokenCount + ' tokens';
    if (isFiniteNumber(message.tokensPerSecond)) {
      text += ' · ' + message.tokensPerSecond.toFixed(1) + ' tokens per second';
    }
    return text;
  }

  function updateMessageElement(element, message) {
    if (message.role === 'user') {
      webui.setTextIfChanged(webui.field(element, 'text'), message.text);
      element.setAttribute('data-state', message.isEditing ? 'editing' : 'done');
      return;
    }
    var parts = splitReasoning(message);
    var reasoningBlock = webui.field(element, 'reasoning-block');
    reasoningBlock.hidden = !parts.reasoning;
    webui.setTextIfChanged(webui.field(element, 'reasoning'), parts.reasoning);
    if (element.renderedAnswer !== parts.answer) {
      element.renderedAnswer = parts.answer;
      renderMarkdown(webui.field(element, 'text'), parts.answer);
    }
    element.setAttribute('data-state', message.state);
    var waitText = activeRequest && activeRequest.message === message && message.state === 'streaming'
      ? activeRequest.waitText : '';
    webui.field(element, 'wait').hidden = !waitText;
    webui.fillFields(element, {
      error: message.state === 'failed' ? message.error || '' : '',
      stats: statsText(message),
      wait: waitText
    });
  }

  function createMessageElement(message) {
    var element = webui.cloneTemplate(message.role === 'user' ? 'tpl-chat-message-user' : 'tpl-chat-message-assistant');
    element.setAttribute('data-message-id', message.id);
    updateMessageElement(element, message);
    return element;
  }

  // Rebuilds the list: on opening a conversation and after Edit or Regenerate cut it.
  function renderMessages() {
    var conversation = openConversation();
    var messages = conversation ? conversation.messages : [];
    messageList.textContent = '';
    messageElements = {};
    messages.forEach(appendMessageElement);
    byId('chat-empty').hidden = messages.length > 0;
    renderBusy();
    scrollToEndIfStuck();
  }

  function appendMessageElement(message) {
    var element = createMessageElement(message);
    messageElements[message.id] = element;
    messageList.appendChild(element);
    byId('chat-empty').hidden = true;
  }

  function removeMessageElement(message) {
    var element = messageElements[message.id];
    if (element) {
      element.remove();
      delete messageElements[message.id];
    }
    byId('chat-empty').hidden = messageList.children.length > 0;
  }

  // Redraws one message of the open conversation at most every RENDER_INTERVAL_MS.
  function scheduleMessageRender(request) {
    if (request.renderTimer) {
      return;
    }
    var waitMs = Math.max(0, RENDER_INTERVAL_MS - (Date.now() - (request.lastRenderMs || 0)));
    request.renderTimer = window.setTimeout(function () {
      request.renderTimer = null;
      request.lastRenderMs = Date.now();
      renderMessageNow(request.message);
    }, waitMs);
  }

  function renderMessageNow(message) {
    var element = messageElements[message.id];
    if (element) {
      updateMessageElement(element, message);
      scrollToEndIfStuck();
    }
  }

  function scrollToEndIfStuck() {
    if (isStuckToEnd) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }

  function renderHeader() {
    var conversation = openConversation();
    webui.setTextIfChanged(byId('chat-conversation-title'), conversationTitle(conversation));
    var systemPrompt = byId('chat-system-prompt');
    if (document.activeElement !== systemPrompt) {
      systemPrompt.value = conversation ? conversation.systemPrompt : '';
    }
  }

  // Edit and Regenerate wait for the running reply; Stop ends it first.
  function renderBusy() {
    var isBusy = activeRequest !== null;
    messageList.querySelectorAll('[data-action="edit"], [data-action="regenerate"], [data-action="save-edit"]').forEach(function (button) {
      button.disabled = isBusy;
    });
    messageList.setAttribute('aria-busy', activeRequest && activeRequest.isStreaming ? 'true' : 'false');
  }

  function renderAll() {
    renderConversationList();
    renderHeader();
    renderMessages();
  }

  // Back to the message box, unless the person is working elsewhere on the page.
  function focusInput() {
    var focused = document.activeElement;
    if (!focused || focused === document.body || focused === byId('chat-stop') ||
        screen.contains(focused) && !byId('chat-settings').contains(focused) && !conversationList.contains(focused)) {
      input.focus();
    }
  }

  // ---------------------------------------------------------------- screen state

  function screenState() {
    return screen.getAttribute('data-screen-state');
  }

  function showScreenError(title, text) {
    byId('chat-error-title').textContent = title;
    byId('chat-error-text').textContent = text;
    byId('chat-storage-reset').hidden = !isStorageBroken;
    if (!activeRequest) {
      webui.setScreenState(screen, 'failed');
      byId('chat-error').scrollIntoView({ block: 'nearest' });
    } else {
      activeRequest.pendingError = { title: title, text: text };
    }
  }

  // Back from loading / generating to what the checkpoint store says.
  function settleScreenState() {
    var availability = webui.checkpoints && webui.checkpoints.reply ? webui.checkpoints.availability('chat').state : 'ready';
    if (webui.JOB_OWNED_SCREEN_STATES[screenState()] || screenState() === 'failed') {
      webui.setScreenState(screen, availability);
    }
  }

  function updateSendBlocked() {
    webui.setDisabledReason(sendButton, DISABLED_KEY, input.value.trim() ? null : true);
  }

  // Start-up could not read the saved chats: say so and offer to start over.
  function showStorageBroken() {
    isStorageBroken = true;
    webui.setDisabledReason(sendButton, STORAGE_DISABLED_KEY, 'Reset chat storage first.');
    showScreenError('The saved chats could not be read.',
      'They may be damaged. Reset chat storage to start again; this deletes the conversations kept in this browser.');
  }

  function resetChatStorage() {
    webui.confirm({
      title: 'Reset chat storage?',
      text: 'All conversations and chat settings kept in this browser are deleted.',
      acceptLabel: 'Reset'
    }).then(function (isAccepted) {
      if (!isAccepted) {
        return;
      }
      chatStorageKeys().concat([OPEN_KEY, LEGACY_CONVERSATIONS_KEY, SETTINGS_KEY]).forEach(function (key) {
        window.localStorage.removeItem(key);
      });
      window.location.reload();
    });
  }

  // ---------------------------------------------------------------- settings

  function storedNumber(key) {
    return isFiniteNumber(settings[key]) ? settings[key] : null;
  }

  function formatSettingValue(key, value) {
    return webui.formatSettingValue(value, OFF_VALUES[key]);
  }

  function modelDefault(key) {
    return defaultsReply && defaultsReply.defaults && isFiniteNumber(defaultsReply.defaults[key])
      ? defaultsReply.defaults[key] : null;
  }

  // The sampler the user chose (the others are sent as 0), or null.
  function chosenSampler() {
    return SAMPLER_KEYS.filter(function (key) {
      var value = storedNumber(key);
      return value !== null && value !== OFF_VALUES[key];
    })[0] || null;
  }

  function renderSettings() {
    var creativity = byId('chat-creativity');
    var temperature = storedNumber('temperature');
    var defaultTemperature = modelDefault('temperature');
    if (temperature === null) {
      creativity.value = String(defaultTemperature === null ? 0.7 : Math.min(1.5, defaultTemperature));
      byId('chat-creativity-value').textContent = defaultTemperature === null
        ? 'Model default' : 'Model default (' + formatSettingValue('temperature', defaultTemperature) + ')';
    } else {
      creativity.value = String(temperature);
      byId('chat-creativity-value').textContent = formatSettingValue('temperature', temperature);
    }
    byId('chat-creativity-default').hidden = temperature === null;
    var sampler = chosenSampler();
    SAMPLING_FIELDS.forEach(function (fieldInfo) {
      var box = byId(fieldInfo.inputId);
      var value = storedNumber(fieldInfo.key);
      var defaultValue = modelDefault(fieldInfo.key);
      if (sampler && sampler !== fieldInfo.key && SAMPLER_KEYS.indexOf(fieldInfo.key) >= 0) {
        defaultValue = OFF_VALUES[fieldInfo.key];
      }
      box.placeholder = defaultValue === null ? 'Model default' : formatSettingValue(fieldInfo.key, defaultValue);
      // A box holding text that is not a number keeps it until fixed.
      if (document.activeElement !== box && !box.classList.contains('is-invalid')) {
        box.value = value === null ? '' : String(value);
      }
    });
  }

  function saveSettings() {
    writeStored(SETTINGS_KEY, settings);
  }

  // Send waits while a settings box holds something that is not a usable number.
  function updateSettingsBlocked() {
    var badField = SAMPLING_FIELDS.filter(function (fieldInfo) {
      return byId(fieldInfo.inputId).classList.contains('is-invalid');
    })[0];
    var reasonText = badField
      ? webui.numberBoxReason(byId(badField.inputId), badField.isInteger, 'in Chat settings') : '';
    webui.setDisabledReason(sendButton, SETTINGS_DISABLED_KEY, reasonText || null);
    // The same sentence inside the open settings panel, next to the boxes.
    webui.setTextIfChanged(byId('chat-settings-invalid'), reasonText);
  }

  function readSamplingBox(fieldInfo) {
    var read = webui.readNumberBox(byId(fieldInfo.inputId), fieldInfo.isInteger);
    var value = read.value;
    if (!read.isValid) {
      // The saved setting stays; Send waits until the box is fixed.
      updateSettingsBlocked();
      return;
    }
    if (value === null) {
      delete settings[fieldInfo.key];
    } else {
      settings[fieldInfo.key] = value;
      // One sampler at a time: the box filled in last wins.
      if (SAMPLER_KEYS.indexOf(fieldInfo.key) >= 0 && value !== OFF_VALUES[fieldInfo.key]) {
        SAMPLER_KEYS.forEach(function (key) {
          if (key !== fieldInfo.key) {
            delete settings[key];
            var otherBox = byId(SAMPLING_FIELDS.filter(function (other) {
              return other.key === key;
            })[0].inputId);
            otherBox.value = '';
            otherBox.classList.remove('is-invalid');
          }
        });
      }
    }
    saveSettings();
    updateSettingsBlocked();
  }

  // GET /api/chat/defaults/<id> once per selected model.
  function fetchDefaults(entry) {
    var modelId = entry ? entry.id : null;
    if (modelId === defaultsModelId) {
      return;
    }
    defaultsModelId = modelId;
    defaultsReply = null;
    renderSettings();
    if (!modelId) {
      return;
    }
    webui.api.get('/api/chat/defaults/' + encodeURIComponent(modelId)).then(function (reply) {
      if (defaultsModelId === modelId) {
        defaultsReply = reply;
        renderSettings();
      }
    }).catch(function () {
      if (defaultsModelId === modelId) {
        defaultsModelId = null;
      }
    });
  }

  // The request fields the user set; unset ones are left out. A chosen sampler
  // sends the other two as 0, so it is the one the engine uses.
  function samplingRequestFields() {
    var fields = {};
    var temperature = storedNumber('temperature');
    if (temperature !== null) {
      fields.temperature = temperature;
    }
    SAMPLING_FIELDS.forEach(function (fieldInfo) {
      var value = storedNumber(fieldInfo.key);
      if (value !== null) {
        fields[fieldInfo.key] = value;
      }
    });
    var sampler = chosenSampler();
    if (sampler) {
      SAMPLER_KEYS.forEach(function (key) {
        if (key !== sampler) {
          fields[key] = OFF_VALUES[key];
        }
      });
    }
    return fields;
  }

  // ---------------------------------------------------------------- sending

  function ReplyError(text) {
    this.name = 'ReplyError';
    this.message = text;
  }

  // The instructions, then the turns before until; a question whose reply failed or
  // stopped before any text is left out with it, so user and assistant alternate.
  function requestMessages(conversation, until) {
    var messages = [];
    if (conversation.systemPrompt.trim()) {
      messages.push({ role: 'system', content: conversation.systemPrompt });
    }
    var untilPos = conversation.messages.indexOf(until);
    var maxMessagePos = (untilPos < 0 ? conversation.messages.length : untilPos) - 1;
    var question = null;
    for (var messagePos = 0; messagePos <= maxMessagePos; messagePos++) {
      var message = conversation.messages[messagePos];
      if (message.role === 'user') {
        question = message;
        continue;
      }
      var answer = message.state === 'failed' ? '' : splitReasoning(message).answer;
      if (question && answer) {
        messages.push({ role: 'user', content: question.text });
        messages.push({ role: 'assistant', content: answer });
      }
      question = null;
    }
    if (question) {
      messages.push({ role: 'user', content: question.text });
    }
    return messages;
  }

  // Reads "data:" lines of a text/event-stream body, also when a chunk ends mid-line.
  function readEventStream(response, onData) {
    var reader = response.body.getReader();
    var decoder = new window.TextDecoder();
    var pending = '';
    function handleLine(line) {
      line = line.replace(/\r$/, '');
      if (line.indexOf('data:') === 0) {
        onData(line.slice(5).trim());
      }
    }
    function pump() {
      return reader.read().then(function (chunk) {
        if (chunk.done) {
          pending += decoder.decode();
          if (pending) {
            handleLine(pending);
          }
          return;
        }
        pending += decoder.decode(chunk.value, { stream: true });
        var lines = pending.split('\n');
        pending = lines.pop();
        lines.forEach(handleLine);
        return pump();
      });
    }
    return pump();
  }

  // The last plain lines; the engine's own lines under Details.
  function renderPhases(job) {
    webui.renderPhaseLog(byId('chat-phase-log'), byId('chat-phase-details'), job, PLAIN_PHASES);
  }

  // The loading panel of a load job, or of a reply job that loads the model
  // again: what it waits for while queued, the phases, the time so far.
  function renderLoading(job, entryName) {
    var waitLine = byId('chat-loading-wait');
    webui.setTextIfChanged(byId('chat-loading-name'), entryName);
    webui.setTextIfChanged(waitLine, job.state === 'queued' ? webui.jobProgressText(job) : '');
    waitLine.hidden = job.state !== 'queued';
    webui.setTextIfChanged(byId('chat-loading-elapsed'), job.state === 'running' ? webui.jobElapsedText(job) : '');
    renderPhases(job);
  }

  // Follows the load job until it ends; resolves true when the model is ready.
  // Lost contact keeps waiting; the connection banner tells the user.
  function waitForLoad(request, jobId) {
    return new Promise(function (resolve, reject) {
      var watcher = webui.watchJob(jobId, {
        onUpdate: function (job) {
          renderLoading(job, request.entry.name);
        },
        onFinish: function (job) {
          request.abandonLoad = null;
          renderLoading(job, request.entry.name);
          if (job.state === 'done') {
            resolve(true);
          } else if (job.state === 'failed') {
            reject(new ReplyError(job.error));
          } else {
            if (!request.isStopped) {
              request.loadError = { title: 'The model was not loaded.',
                text: 'Loading ' + request.entry.name + ' was stopped before it finished. Send the message again to load it.' };
            }
            resolve(false);
          }
        },
        onError: function (error) {
          request.abandonLoad = null;
          reject(error);
        }
      });
      // The program restarted and forgot the job.
      request.abandonLoad = function () {
        watcher.stop();
        request.abandonLoad = null;
        request.loadError = { title: 'The model was not loaded.',
          text: 'The program was restarted while it loaded ' + request.entry.name + '. Send the message again.' };
        resolve(false);
      };
    });
  }

  // POST /api/chat/load, then the phase log until the model is in memory.
  function ensureLoaded(request) {
    return webui.api.post('/api/chat/load', { model: request.entry.id }, { timeoutMs: 0 }).then(function (reply) {
      if (reply.loaded || request.isStopped) {
        return !request.isStopped;
      }
      request.loadJobId = reply.job.id;
      webui.jobs.follow(reply.job.id);
      byId('chat-phase-log').textContent = '';
      renderLoading(reply.job, request.entry.name);
      webui.setScreenState(screen, 'loading');
      webui.jobs.refresh().catch(function () {});
      return waitForLoad(request, reply.job.id);
    });
  }

  // The reply's job (found by request_id): "Waiting for <title> to finish" in
  // the reply while it is queued, the loading panel while it loads the model again.
  function followReplyJob(request, store) {
    var job = store.jobs.filter(function (other) {
      return other.kind === 'chat' && other.result && other.result.request_id === request.requestId;
    })[0];
    if (!job || activeRequest !== request || !request.isStreaming) {
      return;
    }
    store.follow(job.id);
    var waitText = '';
    if (job.state === 'queued') {
      var runningJob = store.jobs.filter(function (other) {
        return other.state === 'running' && other.lane === job.lane;
      })[0];
      waitText = runningJob ? 'Waiting for ' + runningJob.title + ' to finish' : 'Waiting to start';
    }
    if (waitText !== request.waitText) {
      request.waitText = waitText;
      renderMessageNow(request.message);
    }
    var isLoading = job.state === 'running' && job.result.stage === 'loading';
    if (isLoading) {
      renderLoading(job, request.entry.name);
    }
    var wantedState = isLoading ? 'loading' : 'generating';
    if (webui.JOB_OWNED_SCREEN_STATES[screenState()] && screenState() !== wantedState) {
      if (isLoading) {
        byId('chat-phase-log').textContent = '';
      }
      webui.setScreenState(screen, wantedState);
    }
  }

  // The sentence for a refused request: plain words for the known error codes.
  function refusalText(response, reply) {
    var error = reply && reply.error;
    if (error && (error.code === 'context_length_exceeded' || error.code === 'request_too_large')) {
      return CONTEXT_FULL_TEXT;
    }
    if (error && error.message) {
      return webui.api.plainMessage(error.message);
    }
    window.console.error('webui: the chat reply was refused with ' + response.status + ' ' + response.statusText);
    return webui.api.INTERNAL_ERROR_TEXT;
  }

  function streamReply(request) {
    var message = request.message;
    var sawDone = false;
    var serverError = null;
    var frameCount = 0;
    var firstFrameMs = 0;
    var lastFrameMs = 0;
    var usage = null;
    var body = {
      model: request.entry.id,
      messages: requestMessages(request.conversation, message),
      stream: true,
      stream_options: { include_usage: true },
      request_id: request.requestId
    };
    Object.assign(body, request.samplingFields);
    request.isStreaming = true;
    request.lastSaveMs = Date.now();
    webui.setScreenState(screen, 'generating');
    renderBusy();
    request.unsubscribeJobs = webui.jobs.subscribe(function (store) {
      followReplyJob(request, store);
    });
    webui.jobs.refresh().catch(function () {});

    function onData(payload) {
      if (sawDone || serverError !== null) {
        return;
      }
      if (payload === '[DONE]') {
        sawDone = true;
        return;
      }
      var frame;
      try {
        frame = JSON.parse(payload);
      } catch (parseError) {
        return;
      }
      if (frame.error) {
        serverError = webui.api.plainMessage(frame.error.message);
        return;
      }
      if (frame.usage) {
        usage = frame.usage;
      }
      var choice = frame.choices && frame.choices[0];
      if (choice && choice.delta && typeof choice.delta.content === 'string' && choice.delta.content) {
        request.waitText = '';
        frameCount++;
        lastFrameMs = Date.now();
        firstFrameMs = firstFrameMs || lastFrameMs;
        message.text += choice.delta.content;
        scheduleMessageRender(request);
        // The text so far survives a closed tab or a crash.
        if (lastFrameMs - request.lastSaveMs >= PARTIAL_SAVE_MS) {
          request.lastSaveMs = lastFrameMs;
          saveConversation(request.conversation);
        }
      }
    }

    function fillStats() {
      message.tokenCount = usage && isFiniteNumber(usage.completion_tokens) ? usage.completion_tokens : frameCount;
      if (usage && isFiniteNumber(usage.tokens_per_second)) {
        message.tokensPerSecond = usage.tokens_per_second;
      } else if (frameCount > 1 && lastFrameMs > firstFrameMs) {
        message.tokensPerSecond = (frameCount - 1) * 1000 / (lastFrameMs - firstFrameMs);
      } else {
        delete message.tokensPerSecond;
      }
    }

    return window.fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(body),
      signal: request.controller.signal,
      cache: 'no-store'
    }).then(function (response) {
      if (!response.ok) {
        return response.text().then(function (text) {
          throw new ReplyError(refusalText(response, parseStored(text)));
        });
      }
      return readEventStream(response, onData).then(function () {
        if (serverError !== null) {
          throw new ReplyError(serverError);
        }
        if (!sawDone) {
          throw new ReplyError('The answer stopped early, because the connection to the program broke.' +
            ' Start the program again if it stopped, then press Regenerate.');
        }
      });
    }).then(function () {
      fillStats();
      message.state = request.isStopped ? 'stopped' : 'done';
    }, function (error) {
      fillStats();
      if (request.isStopped) {
        message.state = 'stopped';
      } else if (error instanceof ReplyError) {
        message.state = 'failed';
        message.error = error.message;
      } else {
        message.state = 'failed';
        message.error = 'The answer stopped early, because this page lost contact with the program.' +
          ' Start the program again if it stopped, then press Regenerate.';
      }
    });
  }

  // Updates only the reply's own element, so earlier messages are not read out again.
  function finishRequest(request) {
    window.clearTimeout(request.renderTimer);
    if (request.unsubscribeJobs) {
      request.unsubscribeJobs();
    }
    request.waitText = '';
    activeRequest = null;
    var message = request.message;
    var isKept = request.conversation.messages.indexOf(message) >= 0;
    saveConversation(request.conversation);
    settleScreenState();
    if (!isKept) {
      removeMessageElement(message);
    } else {
      renderMessageNow(message);
    }
    renderConversationList();
    renderHeader();
    renderBusy();
    if (isKept && message.state === 'failed') {
      webui.announce(message.error);
    }
    if (request.pendingError) {
      showScreenError(request.pendingError.title, request.pendingError.text);
    }
    focusInput();
  }

  // Adds an empty reply to the open conversation and fills it from the server.
  function startReply(conversation) {
    var entry = webui.checkpoints && webui.checkpoints.selected('chat');
    if (!entry) {
      showScreenError('There is no chat model on this computer.', 'Press Download above, then send the message again.');
      return;
    }
    webui.checkpoints.noteUsed('chat', entry.id);
    var hasReasoning = defaultsReply && defaultsReply.model === entry.id ? defaultsReply.reasoning === true : false;
    var message = { id: newId('m'), role: 'assistant', text: '', state: 'streaming', model: entry.id, hasReasoning: hasReasoning };
    conversation.messages.push(message);
    touch(conversation);
    var request = {
      conversation: conversation,
      message: message,
      entry: entry,
      requestId: newId('r'),
      samplingFields: samplingRequestFields(),
      controller: new window.AbortController(),
      loadJobId: null,
      isStopped: false,
      isStreaming: false,
      renderTimer: null,
      unsubscribeJobs: null,
      abandonLoad: null,
      waitText: '',
      lastSaveMs: 0,
      pendingError: null,
      loadError: null
    };
    activeRequest = request;
    isStuckToEnd = true;
    saveConversation(conversation);
    if (data.openId === conversation.id) {
      appendMessageElement(message);
    }
    renderConversationList();
    renderBusy();
    scrollToEndIfStuck();
    ensureLoaded(request).then(function (isReady) {
      if (!isReady) {
        conversation.messages = conversation.messages.filter(function (other) {
          return other !== message;
        });
        if (request.loadError) {
          request.pendingError = request.loadError;
        }
        return null;
      }
      return streamReply(request);
    }).catch(function (error) {
      // The load failed: the error goes in #chat-error, no empty reply stays.
      conversation.messages = conversation.messages.filter(function (other) {
        return other !== message;
      });
      request.pendingError = {
        title: 'The model was not loaded.',
        text: error && error.message ? error.message : 'The program did not say why. Send the message again.'
      };
    }).then(function () {
      finishRequest(request);
    });
  }

  // Ends the reply in this page and its job on the server, wherever it is.
  function stopReply() {
    var request = activeRequest;
    if (!request) {
      return;
    }
    request.isStopped = true;
    if (request.isStreaming) {
      webui.api.post('/api/chat/stop', { request_id: request.requestId }).catch(function () {});
    }
    request.controller.abort();
    if (request.loadJobId !== null) {
      var job = webui.jobs.find(request.loadJobId);
      if (!job || webui.isActiveJob(job)) {
        webui.jobs.cancel(request.loadJobId).catch(function () {});
      }
    }
    input.focus();
  }

  // Asks first when the chat model may not fit in memory (once per model).
  function sendMessage() {
    var text = input.value.trim();
    if (!text || activeRequest || sendButton.disabled) {
      return;
    }
    webui.setDisabledReason(sendButton, 'memory-question', true);
    webui.checkpoints.confirmMemory(webui.checkpoints.selected('chat')).then(function (isAccepted) {
      webui.setDisabledReason(sendButton, 'memory-question', null);
      if (isAccepted) {
        sendText(text);
      } else {
        input.focus();
      }
    });
  }

  function sendText(text) {
    var conversation = openConversation() || createConversation();
    var message = { id: newId('m'), role: 'user', text: text };
    conversation.messages.push(message);
    retitle(conversation);
    input.value = '';
    fitInput();
    updateSendBlocked();
    appendMessageElement(message);
    renderHeader();
    startReply(conversation);
    input.focus();
  }

  // ---------------------------------------------------------------- message actions

  function copyText(button, text) {
    var copied = window.navigator.clipboard && window.navigator.clipboard.writeText
      ? window.navigator.clipboard.writeText(text)
      : Promise.reject(new Error('no clipboard'));
    copied.catch(function () {
      var helper = document.createElement('textarea');
      helper.value = text;
      helper.setAttribute('readonly', '');
      helper.style.position = 'fixed';
      helper.style.opacity = '0';
      document.body.appendChild(helper);
      helper.select();
      document.execCommand('copy');
      helper.remove();
    }).then(function () {
      var label = Array.prototype.filter.call(button.childNodes, function (node) {
        return node.nodeType === window.Node.TEXT_NODE && node.textContent.trim();
      })[0];
      if (label) {
        label.textContent = ' Copied';
        window.setTimeout(function () {
          label.textContent = ' Copy';
        }, COPIED_LABEL_MS);
      }
      webui.announce('Copied.');
    });
  }

  function findMessage(conversation, messageId) {
    return conversation.messages.filter(function (message) {
      return message.id === messageId;
    })[0] || null;
  }

  function onMessageAction(event) {
    var button = event.target.closest('button[data-action]');
    if (!button || !messageList.contains(button)) {
      return;
    }
    var action = button.getAttribute('data-action');
    if (action === 'copy-code') {
      var codeBlock = button.closest('.code-block');
      var code = codeBlock ? codeBlock.querySelector('code') : null;
      if (code) {
        copyText(button, code.textContent);
      }
      return;
    }
    var element = button.closest('[data-message-id]');
    var conversation = openConversation();
    var message = conversation && element ? findMessage(conversation, element.getAttribute('data-message-id')) : null;
    if (!message) {
      return;
    }
    if (action === 'copy') {
      copyText(button, answerText(message));
    } else if (action === 'edit' && !activeRequest) {
      message.isEditing = true;
      updateMessageElement(element, message);
      var editBox = webui.field(element, 'edit-input');
      editBox.value = message.text;
      editBox.focus();
    } else if (action === 'cancel-edit') {
      message.isEditing = false;
      updateMessageElement(element, message);
      element.querySelector('[data-action="edit"]').focus();
    } else if (action === 'regenerate' && !activeRequest) {
      var messagePos = conversation.messages.indexOf(message);
      conversation.messages = conversation.messages.slice(0, messagePos);
      renderMessages();
      startReply(conversation);
    }
  }

  function onEditSubmit(event) {
    var form = event.target.closest('.chat-message-edit');
    if (!form) {
      return;
    }
    event.preventDefault();
    var element = form.closest('[data-message-id]');
    var conversation = openConversation();
    var message = conversation ? findMessage(conversation, element.getAttribute('data-message-id')) : null;
    var text = webui.field(element, 'edit-input').value.trim();
    if (!message || !text || activeRequest) {
      return;
    }
    message.text = text;
    message.isEditing = false;
    conversation.messages = conversation.messages.slice(0, conversation.messages.indexOf(message) + 1);
    retitle(conversation);
    renderMessages();
    renderHeader();
    startReply(conversation);
  }

  // Ctrl+Enter sends the edited message again; Escape leaves it as it was.
  function onEditKey(event) {
    if (event.target.getAttribute('data-field') !== 'edit-input' || event.isComposing) {
      return;
    }
    var form = event.target.closest('.chat-message-edit');
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      form.requestSubmit();
    } else if (event.key === 'Escape') {
      event.preventDefault();
      form.querySelector('[data-action="cancel-edit"]').click();
    }
  }

  // ---------------------------------------------------------------- wiring

  function fitInput() {
    input.style.height = 'auto';
    input.style.height = input.scrollHeight + 2 + 'px';
  }

  function onConversationListClick(event) {
    var button = event.target.closest('[data-action]');
    var row = event.target.closest('[data-conversation-id]');
    if (!button || !row) {
      return;
    }
    var conversation = findConversation(row.getAttribute('data-conversation-id'));
    if (!conversation) {
      return;
    }
    var action = button.getAttribute('data-action');
    if (action === 'open') {
      selectConversation(conversation.id);
    } else if (action === 'rename' && renamingId === null) {
      startRename(row, conversation);
    } else if (action === 'delete') {
      deleteConversation(conversation);
    }
  }

  function onConversationListKey(event) {
    if (event.target.getAttribute('data-field') !== 'title-input') {
      return;
    }
    if (event.key === 'Enter') {
      event.preventDefault();
      endRename(event.target.closest('[data-conversation-id]'), true);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      endRename(event.target.closest('[data-conversation-id]'), false);
    }
  }

  function onConversationListBlur(event) {
    if (event.target.getAttribute('data-field') === 'title-input' && renamingId !== null) {
      endRename(event.target.closest('[data-conversation-id]'), true);
    }
  }

  function wireSettings() {
    var systemPrompt = byId('chat-system-prompt');
    systemPrompt.addEventListener('input', function () {
      var conversation = openConversation();
      if (!conversation) {
        if (!systemPrompt.value) {
          return;
        }
        conversation = createConversation();
        renderConversationList();
      }
      conversation.systemPrompt = systemPrompt.value;
      saveConversation(conversation);
    });
    byId('chat-creativity').addEventListener('input', function (event) {
      settings.temperature = Number(event.target.value);
      saveSettings();
      renderSettings();
    });
    byId('chat-creativity-default').addEventListener('click', function () {
      delete settings.temperature;
      saveSettings();
      renderSettings();
      byId('chat-creativity').focus();
    });
    SAMPLING_FIELDS.forEach(function (fieldInfo) {
      var box = byId(fieldInfo.inputId);
      box.addEventListener('input', function () {
        readSamplingBox(fieldInfo);
        renderSettings();
      });
      box.addEventListener('change', function () {
        readSamplingBox(fieldInfo);
        renderSettings();
      });
    });
    byId('chat-settings-reset').addEventListener('click', function () {
      settings = {};
      saveSettings();
      SAMPLING_FIELDS.forEach(function (fieldInfo) {
        byId(fieldInfo.inputId).classList.remove('is-invalid');
      });
      renderSettings();
      updateSettingsBlocked();
    });
    byId('chat-settings-form').addEventListener('submit', function (event) {
      event.preventDefault();
    });
  }

  // The full placeholder does not fit a phone's box (where Shift+Enter is rare).
  function fitInputPlaceholder(narrowQuery) {
    input.placeholder = narrowQuery.matches ? 'Type a message' : FULL_PLACEHOLDER;
  }

  function start() {
    var narrowQuery = window.matchMedia('(max-width: 575.98px)');
    fitInputPlaceholder(narrowQuery);
    narrowQuery.addEventListener('change', fitInputPlaceholder);
    byId('chat-new-conversation').addEventListener('click', startNewConversation);
    conversationList.addEventListener('click', onConversationListClick);
    conversationList.addEventListener('keydown', onConversationListKey);
    conversationList.addEventListener('focusout', onConversationListBlur);
    messageList.addEventListener('click', onMessageAction);
    messageList.addEventListener('submit', onEditSubmit);
    messageList.addEventListener('keydown', onEditKey);
    // The restarted program forgot the load job a reply waits for.
    document.addEventListener('webui:server-restart', function () {
      if (activeRequest && activeRequest.abandonLoad) {
        activeRequest.abandonLoad();
      }
    });
    byId('chat-form').addEventListener('submit', function (event) {
      event.preventDefault();
      sendMessage();
    });
    byId('chat-stop').addEventListener('click', stopReply);
    byId('chat-storage-reset-button').addEventListener('click', resetChatStorage);
    input.addEventListener('input', function () {
      fitInput();
      updateSendBlocked();
    });
    input.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendMessage();
      }
    });
    scroller.addEventListener('scroll', function () {
      isStuckToEnd = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < STICK_TO_END_PX;
    });
    screen.addEventListener('webui:checkpoint', function (event) {
      fetchDefaults(event.detail && event.detail.state === 'ready' ? event.detail.entry : null);
      if (isStorageBroken && screenState() !== 'failed') {
        webui.setScreenState(screen, 'failed');
      }
    });
    window.addEventListener('storage', onStorageChange);
    wireSettings();
    updateSendBlocked();
    try {
      loadStored();
      renderSettings();
      renderAll();
    } catch (startError) {
      data = { openId: null, conversations: [] };
      settings = {};
      messageList.textContent = '';
      conversationList.textContent = '';
      showStorageBroken();
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
