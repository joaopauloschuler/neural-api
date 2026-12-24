// The Chat screen: conversations kept in localStorage, the load of the chat
// model through POST /api/chat/load, replies streamed from
// POST /v1/chat/completions, Markdown rendering, per-message actions, the
// pictures and sounds of a message (uploaded once, named by id) and the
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
  var DISABLED_KEY = 'chat';
  var STORAGE_DISABLED_KEY = 'chat-storage';
  var SETTINGS_DISABLED_KEY = 'chat-settings';
  var ATTACHMENTS_DISABLED_KEY = 'chat-attachments';
  // The marks of a Qwen thinking template, which writes the opening one in the prompt.
  var THINK_MARKS = { start: '<think>', end: '</think>', isModelMarks: false };
  // Gemma 4 names the channel after its start mark: "<|channel>thought\n...<channel|>".
  var THOUGHT_CHANNEL = 'thought';
  var THOUGHT_CHANNEL_PATTERN = /^thought\b[ \t]*\r?\n?/;
  var MARK_MAX_LENGTH = 32;
  var UPLOAD_PATHS = { image: '/api/uploads', audio: '/api/uploads/audio' };
  var UPLOAD_PART_TYPES = { image: 'image_upload', audio: 'audio_upload' };
  var KIND_NOUNS = { image: 'picture', audio: 'sound' };
  var WAIT_DETAILS_TEXT = 'Wait until the model\'s details have been read, then add the file again.';
  var UPLOAD_ID_PATTERN = /^[0-9A-Za-z-]{1,100}$/;
  var THUMBNAIL_MAX_CHARS = 30000;
  var THUMBNAIL_URL_PATTERN = /^data:image\/(jpeg|png);base64,/;
  var STORED_TEXT_MAX_CHARS = 300;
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
    { pattern: /^--gpu: .* loaded again/,
      text: 'The graphics card could not take the model; reading it again to run on the CPU, which is much slower' },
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
  var defaultsFiles = '';           // the model's files on disk when defaultsReply was asked for
  // The offer to get the files the model needs for the pictures or sounds in files:
  // {modelId, kinds, files: [{file, target}], isAsked, isSending, isWorking, isReloadNeeded}, or null.
  var missingOffer = null;
  var closedOfferId = null;         // the model whose offer the user closed; a new file asks again
  var resendRefusal = null;         // why Regenerate or Send again was refused, while #chat-attach-error says so
  var checkedFiles = {};            // filesKey of a model with nothing known to be missing whose files were asked for again
  var activeRequest = null;         // the reply being loaded or streamed
  var messageElements = {};         // message id -> element of the open conversation
  var isStuckToEnd = true;
  var renamingId = null;
  var isStorageBroken = false;
  // The cards above the message box: {kind, name, state ('reading', 'sending', 'ready'),
  // upload, thumbnail, seconds, isRemoved, element}.
  var pendingAttachments = [];
  var uploadQueue = Promise.resolve();      // one upload at a time
  var replaceTarget = null;                 // {conversation, message, attachment} of "Add it again"
  var replacingAttachments = new window.WeakSet();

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

  // Saves key; the error the browser gave, or null.
  function tryStore(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
      return null;
    } catch (storageError) {
      return storageError;
    }
  }

  function showStoreError(storageError) {
    if (isQuotaError(storageError)) {
      showScreenError('This conversation was not saved.',
        'The browser has no room left for this page. Delete old conversations, then send again.');
    } else {
      showScreenError('This conversation was not saved.',
        'The browser does not let this page store data. Allow site data for this address, then reload the page.');
    }
  }

  // Saves key; false after it showed why it could not.
  function writeStored(key, value) {
    var storageError = tryStore(key, value);
    if (storageError) {
      showStoreError(storageError);
    }
    return !storageError;
  }

  function conversationKey(id) {
    return CONVERSATION_KEY_PREFIX + id;
  }

  // Drops the picture thumbnails of the conversations (a plain icon shows instead,
  // the upload ids stay); true when there was one to drop.
  function dropThumbnails(conversations) {
    var isDropped = false;
    conversations.forEach(function (conversation) {
      conversation.messages.forEach(function (message) {
        (message.attachments || []).forEach(function (attachment) {
          if (attachment.thumbnail) {
            delete attachment.thumbnail;
            isDropped = true;
          }
        });
      });
      if (isDropped && conversation.id === data.openId) {
        renderUserMessages();
      }
    });
    return isDropped;
  }

  // A full storage gives up thumbnails first, this conversation's, then the others'.
  function saveConversation(conversation) {
    if (conversation.isDeleted) {
      return true;
    }
    var key = conversationKey(conversation.id);
    var storageError = tryStore(key, conversation);
    if (storageError && isQuotaError(storageError) && dropThumbnails([conversation])) {
      storageError = tryStore(key, conversation);
    }
    if (storageError && isQuotaError(storageError)) {
      var others = data.conversations.filter(function (other) {
        return other !== conversation && dropThumbnails([other]);
      });
      others.forEach(function (other) {
        tryStore(conversationKey(other.id), other);
      });
      if (others.length > 0) {
        storageError = tryStore(key, conversation);
      }
    }
    if (storageError) {
      showStoreError(storageError);
    }
    return !storageError;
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

  function isShortText(value, maxLength) {
    return typeof value === 'string' && value.length > 0 && value.length <= maxLength;
  }

  // A stored picture or sound of a message, or null when its kind or upload id is not usable.
  function cleanAttachment(raw) {
    if (!raw || typeof raw !== 'object' || !Object.prototype.hasOwnProperty.call(KIND_NOUNS, raw.kind) ||
        typeof raw.upload !== 'string' || !UPLOAD_ID_PATTERN.test(raw.upload)) {
      return null;
    }
    var attachment = { kind: raw.kind, upload: raw.upload, name: typeof raw.name === 'string' ? raw.name.slice(0, 255) : '' };
    if (raw.kind === 'image' && isShortText(raw.thumbnail, THUMBNAIL_MAX_CHARS) && THUMBNAIL_URL_PATTERN.test(raw.thumbnail)) {
      attachment.thumbnail = raw.thumbnail;
    }
    if (raw.kind === 'audio' && isFiniteNumber(raw.seconds) && raw.seconds >= 0) {
      attachment.seconds = raw.seconds;
    }
    if (raw.isGone === true) {
      attachment.isGone = true;
    }
    return attachment;
  }

  // A stored message made safe to show, or null when nothing usable is left.
  function cleanMessage(raw, isOtherTab) {
    if (!raw || typeof raw !== 'object' || typeof raw.text !== 'string' ||
        (raw.role !== 'user' && raw.role !== 'assistant')) {
      return null;
    }
    var message = { id: typeof raw.id === 'string' && raw.id ? raw.id : newId('m'), role: raw.role, text: raw.text };
    if (raw.role === 'user') {
      var attachments = Array.isArray(raw.attachments) ? raw.attachments.map(cleanAttachment).filter(Boolean) : [];
      if (attachments.length > 0) {
        message.attachments = attachments;
      }
      if (isShortText(raw.attachmentsNote, STORED_TEXT_MAX_CHARS)) {
        message.attachmentsNote = raw.attachmentsNote;
      }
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
    var marks = raw.reasoningMarks;
    if (marks && typeof marks === 'object' && isShortText(marks.start, MARK_MAX_LENGTH) && isShortText(marks.end, MARK_MAX_LENGTH)) {
      message.reasoningMarks = { start: marks.start, end: marks.end };
    }
    if (isShortText(raw.attachmentText, STORED_TEXT_MAX_CHARS)) {
      message.attachmentText = raw.attachmentText;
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
    renderAttachControls();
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
    if (id !== data.openId) {
      dropPendingAttachments();
    }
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
      dropPendingAttachments();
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
      deleteUploadsOf(conversation.messages, []);
      if (data.openId === conversation.id) {
        dropPendingAttachments();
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

  // The marks of a reply's thinking block: those its model named (Gemma 4: special tokens,
  // every block cut), the Qwen marks for a model whose template writes reasoning, else null.
  function messageMarks(message) {
    if (message.reasoningMarks) {
      return { start: message.reasoningMarks.start, end: message.reasoningMarks.end, isModelMarks: true };
    }
    return message.hasReasoning === true ? THINK_MARKS : null;
  }

  // Where the first endMark outside a fenced code block starts, or -1.
  function reasoningEndPos(text, endMark) {
    var isInFence = false;
    var lineStart = 0;
    var lines = text.split('\n');
    for (var linePos = 0; linePos < lines.length; linePos++) {
      var line = lines[linePos];
      if (/^\s*(```|~~~)/.test(line)) {
        isInFence = !isInFence;
      } else if (!isInFence && line.indexOf(endMark) >= 0) {
        return lineStart + line.indexOf(endMark);
      }
      lineStart += line.length + 1;
    }
    return -1;
  }

  // Text without a tail that may be the first part of mark (a mark cut between two chunks).
  function withoutPartialMark(text, mark) {
    for (var tailLength = Math.min(mark.length - 1, text.length); tailLength > 0; tailLength--) {
      if (text.slice(-tailLength) === mark.slice(0, tailLength)) {
        return text.slice(0, -tailLength);
      }
    }
    return text;
  }

  // A Gemma 4 thought without the channel word "thought" that opens it.
  function withoutChannel(block) {
    var channel = THOUGHT_CHANNEL_PATTERN.exec(block);
    if (channel) {
      return block.slice(channel[0].length);
    }
    return THOUGHT_CHANNEL.indexOf(block) === 0 ? '' : block;
  }

  // Every block between the model's own marks is reasoning, the rest the answer
  // (Gemma4StripThinking's rule); the marks are tokens, never text in a code block.
  function splitModelMarks(text, marks, isStreaming) {
    var answer = '';
    var blocks = [];
    var rest = text;
    for (;;) {
      var startPos = rest.indexOf(marks.start);
      if (startPos < 0) {
        answer += isStreaming ? withoutPartialMark(rest, marks.start) : rest;
        break;
      }
      answer += rest.slice(0, startPos);
      var inner = rest.slice(startPos + marks.start.length);
      var endPos = inner.indexOf(marks.end);
      blocks.push(withoutChannel(endPos < 0 ? withoutPartialMark(inner, marks.end) : inner.slice(0, endPos)).trim());
      if (endPos < 0) {
        break;
      }
      rest = inner.slice(endPos + marks.end.length);
    }
    return { reasoning: blocks.filter(Boolean).join('\n\n'), answer: answer.replace(/^\s+/, '') };
  }

  // {reasoning, answer} of a reply. Qwen templates open <think> in the prompt, so
  // "reasoning</think>answer" may have no opening mark; its first close ends it.
  function splitReasoning(message) {
    var text = message.text;
    var marks = messageMarks(message);
    if (!marks) {
      return { reasoning: '', answer: text };
    }
    if (marks.isModelMarks) {
      return splitModelMarks(text, marks, message.state === 'streaming');
    }
    var leading = /^\s*<think>/.exec(text);
    var reasoningStart = leading ? leading[0].length : 0;
    var closePos = reasoningEndPos(text, marks.end);
    if (closePos >= reasoningStart) {
      return {
        reasoning: text.slice(reasoningStart, closePos).trim(),
        answer: text.slice(closePos + marks.end.length).replace(/^\s+/, '')
      };
    }
    if (leading) {
      return { reasoning: withoutPartialMark(text.slice(reasoningStart), marks.end).trim(), answer: '' };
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
    if (message.attachmentText) {
      text += ' · ' + message.attachmentText;
    }
    return text;
  }

  function updateMessageElement(element, message) {
    if (message.role === 'user') {
      renderMessageAttachments(element, message);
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

  // The user messages of the open conversation again (their pictures and sounds changed).
  function renderUserMessages() {
    var conversation = openConversation();
    (conversation ? conversation.messages : []).forEach(function (message) {
      if (message.role === 'user') {
        renderMessageNow(message);
      }
    });
  }

  // Edit, Regenerate and the changes to an attachment wait for the running reply; Stop ends it first.
  function renderBusy() {
    var isBusy = activeRequest !== null;
    messageList.querySelectorAll('[data-action="edit"], [data-action="regenerate"], [data-action="save-edit"],' +
        ' [data-action="attachment-again"], [data-action="attachment-drop"]').forEach(function (button) {
      button.disabled = isBusy;
    });
    messageList.setAttribute('aria-busy', activeRequest && activeRequest.isStreaming ? 'true' : 'false');
  }

  function renderAll() {
    renderConversationList();
    renderHeader();
    renderMessages();
    renderAttachControls();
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

  // An empty box needs no sentence (the placeholder says it), unless cards wait for a question.
  function updateSendBlocked() {
    var reason = input.value.trim() ? null : true;
    if (reason && pendingAttachments.length > 0) {
      reason = 'Type a question about ' + kindsPhrase(pendingAttachments, 'and') + '.';
    }
    webui.setDisabledReason(sendButton, DISABLED_KEY, reason);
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

  function modelDefaults(modelId, signal) {
    return webui.api.get('/api/chat/defaults/' + encodeURIComponent(modelId), { signal: signal });
  }

  // Changes when a download gives the model a file it lacked.
  function filesKey(entry) {
    return entry ? entry.id + ':' + entry.bytes_on_disk : '';
  }

  // GET /api/chat/defaults/<id> once per selected model and its files on disk.
  function fetchDefaults(entry) {
    var modelId = entry ? entry.id : null;
    var files = filesKey(entry);
    if (modelId === defaultsModelId && files === defaultsFiles) {
      return;
    }
    defaultsModelId = modelId;
    defaultsFiles = files;
    defaultsReply = null;
    renderSettings();
    renderAttachControls();
    if (!modelId) {
      return;
    }
    modelDefaults(modelId).then(function (reply) {
      if (defaultsModelId === modelId && defaultsFiles === files) {
        defaultsReply = reply;
        renderSettings();
        renderAttachControls();
        // A file that went away while the page is open is not in the store's list yet.
        if (reply.attachments_incomplete && !webui.checkpoints.canGetMissing(entry)) {
          webui.checkpoints.fetch().catch(function () {});
        }
      }
    }).catch(function () {
      if (defaultsModelId === modelId && defaultsFiles === files) {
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

  // The text of a user message, or its pictures and sounds as upload parts before the text.
  function userContent(message) {
    if (!message.attachments || message.attachments.length === 0) {
      return message.text;
    }
    return message.attachments.map(function (attachment) {
      return { type: UPLOAD_PART_TYPES[attachment.kind], upload: attachment.upload };
    }).concat([{ type: 'text', text: message.text }]);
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
        messages.push({ role: 'user', content: userContent(question) });
        messages.push({ role: 'assistant', content: answer });
      }
      question = null;
    }
    if (question) {
      messages.push({ role: 'user', content: userContent(question) });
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
  function waitForLoad(request, jobId, showInChat) {
    return new Promise(function (resolve, reject) {
      function showProgress(job) {
        if (showInChat) {
          renderLoading(job, request.entry.name);
        }
      }
      var watcher = webui.watchJob(jobId, {
        onUpdate: showProgress,
        onFinish: function (job) {
          watcher.stop();
          request.abandonLoad = null;
          showProgress(job);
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
          watcher.stop();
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
  function ensureLoaded(request, showInChat) {
    var options = { timeoutMs: 0, signal: request.signal };
    return webui.api.post('/api/chat/load', { model: request.entry.id }, options).then(function (reply) {
      if (reply.loaded || request.isStopped) {
        return !request.isStopped;
      }
      request.loadJobId = reply.job.id;
      webui.jobs.follow(reply.job.id);
      if (showInChat) {
        byId('chat-phase-log').textContent = '';
        renderLoading(reply.job, request.entry.name);
        webui.setScreenState(screen, 'loading');
      }
      webui.jobs.refresh().catch(function () {});
      return waitForLoad(request, reply.job.id, showInChat);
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
          var reply = parseStored(text);
          if (reply && reply.error && reply.error.code === 'upload_unknown') {
            markAttachmentsGone(request.conversation, reply.error);
          }
          throw new ReplyError(refusalText(response, reply));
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
    if (isKept && message.state === 'done' && request.attachmentKinds.length > 0) {
      noteAttachmentTime(request);
    }
    renderAttachControls();
    if (request.pendingError) {
      showScreenError(request.pendingError.title, request.pendingError.text);
    }
    focusInput();
  }

  function setReasoning(message, entryDefaults) {
    message.hasReasoning = entryDefaults ? entryDefaults.reasoning === true : false;
    var marks = entryDefaults && entryDefaults.reasoning_marks;
    if (marks && isShortText(marks.start, MARK_MAX_LENGTH) && isShortText(marks.end, MARK_MAX_LENGTH)) {
      message.reasoningMarks = { start: marks.start, end: marks.end };
    }
  }

  function stopCompletion(requestId) {
    webui.api.post('/api/chat/stop', { request_id: requestId }).catch(function () {});
  }

  // A load job may also belong to a Chat tab. Stop waiting without cancelling its job.
  async function loadLocalChat(entry, signal) {
    var request = { entry: entry, signal: signal };
    function stopWaiting() {
      request.isStopped = true;
      if (request.abandonLoad) {
        request.abandonLoad();
      }
    }
    signal.addEventListener('abort', stopWaiting);
    try {
      if (!await ensureLoaded(request, false)) {
        throw new ReplyError('Loading ' + entry.name + ' stopped before it finished.');
      }
    } finally {
      signal.removeEventListener('abort', stopWaiting);
    }
  }

  // A single prompt, independent of Chat's conversation, sampling settings and active request.
  async function askLocalChat(modelId, prompt, signal, isCurrent) {
    var defaults = await modelDefaults(modelId, signal);
    if (!isCurrent()) {
      return '';
    }
    var requestId = newId('r');
    function stop() {
      stopCompletion(requestId);
    }
    signal.addEventListener('abort', stop);
    try {
      var reply = await webui.api.post('/v1/chat/completions', {
        model: modelId,
        require_loaded: true,
        messages: [{ role: 'user', content: prompt }],
        stream: false,
        request_id: requestId
      }, { timeoutMs: 0, signal: signal });
      var choice = reply && reply.choices && reply.choices[0];
      if (!choice || choice.finish_reason !== 'stop') {
        throw new ReplyError(choice && choice.finish_reason === 'length'
          ? 'The model reached its length limit before finishing the reply.'
          : 'The model did not finish its reply.');
      }
      var content = choice.message && choice.message.content;
      var message = { text: typeof content === 'string' ? content : '' };
      setReasoning(message, defaults);
      var answer = splitReasoning(message).answer;
      if (!answer.trim()) {
        throw new ReplyError('The model gave no answer.');
      }
      return answer;
    } finally {
      signal.removeEventListener('abort', stop);
    }
  }

  webui.localChat = { load: loadLocalChat, ask: askLocalChat };
  // renderMarkdown(container, markdownText): the sanitized rendering, for the Coder's answer too.
  webui.renderMarkdown = renderMarkdown;

  // Adds an empty reply to the open conversation and fills it from the server.
  function startReply(conversation) {
    var entry = webui.checkpoints && webui.checkpoints.selected('chat');
    if (!entry) {
      showScreenError('There is no chat model on the server.', 'Press Download above, then send the message again.');
      return;
    }
    webui.checkpoints.noteUsed('chat', entry.id);
    var message = { id: newId('m'), role: 'assistant', text: '', state: 'streaming', model: entry.id };
    setReasoning(message, defaultsReply && defaultsReply.model === entry.id ? defaultsReply : null);
    conversation.messages.push(message);
    touch(conversation);
    var request = {
      conversation: conversation,
      message: message,
      entry: entry,
      requestId: newId('r'),
      samplingFields: samplingRequestFields(),
      attachmentKinds: replyAttachmentKinds(conversation),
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
    if (missingOffer && missingOffer.isReloadNeeded) {
      missingOffer = null;   // this reply loads the model again: the box has said so
      renderAttachControls();
    }
    renderConversationList();
    renderBusy();
    scrollToEndIfStuck();
    ensureLoaded(request, true).then(function (isReady) {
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
      stopCompletion(request.requestId);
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
    missingOffer = null;
    var conversation = openConversation() || createConversation();
    var message = { id: newId('m'), role: 'user', text: text };
    if (pendingAttachments.length > 0) {
      message.attachments = pendingAttachments.map(storedAttachment);
      pendingAttachments = [];
      byId('chat-attachments').textContent = '';
      byId('chat-attachments').hidden = true;
      webui.setAlertText(byId('chat-attach-error'), '');
    }
    conversation.messages.push(message);
    retitle(conversation);
    input.value = '';
    fitInput();
    updateSendBlocked();
    appendMessageElement(message);
    renderHeader();
    startReply(conversation);
    renderAttachControls();
    input.focus();
  }

  // ---------------------------------------------------------------- pictures and sounds

  function AttachRefusal(text) {
    this.name = 'AttachRefusal';
    this.message = text;
  }

  function selectedEntry() {
    return webui.checkpoints ? webui.checkpoints.selected('chat') : null;
  }

  // The defaults reply of the chosen model; null while it is on its way.
  function selectedDefaults() {
    var entry = selectedEntry();
    return entry && defaultsReply && defaultsReply.model === entry.id && defaultsFiles === filesKey(entry) ? defaultsReply : null;
  }

  // What the chosen model would read with the files it lacks, when they can be fetched; else [].
  // One whose repository did not have the file is asked for once more on this page.
  // An added model's list entry names no kinds: of those models only Qwen's picture part needs such a file.
  function missingFileKinds() {
    var entry = selectedEntry();
    var reply = selectedDefaults();
    if (!entry || !reply || !reply.attachments_incomplete || !(webui.checkpoints.canGetMissing(entry) ||
      (webui.checkpoints.canCheckFiles(entry) && !checkedFiles[filesKey(entry)]))) {
      return [];
    }
    return Array.isArray(entry.attachments) && entry.attachments.length > 0 ? entry.attachments : ['image'];
  }

  // What the chosen model reads ("image", "audio"); null while its defaults are on their way.
  function modelAttachmentKinds() {
    var reply = selectedDefaults();
    if (!reply) {
      return null;
    }
    return Array.isArray(reply.attachments) ? reply.attachments : [];
  }

  // "attachment_limits" of the defaults: {attachments_max, sound_seconds_max, picture, sound}, or null.
  function attachmentLimits() {
    var reply = selectedDefaults();
    return reply && reply.attachment_limits && typeof reply.attachment_limits === 'object' ? reply.attachment_limits : null;
  }

  function pictureLimits() {
    var limits = attachmentLimits();
    return limits && limits.picture ? Object.assign({ taker: 'this program' }, limits.picture) : null;
  }

  function modelName() {
    var entry = selectedEntry();
    return entry ? entry.name : 'This model';
  }

  // "pictures", "sounds", "pictures and sounds" (joinWord "and" or "or") for a list of kinds.
  function kindsNoun(kinds, joinWord) {
    return ['image', 'audio'].filter(function (kind) {
      return kinds.indexOf(kind) >= 0;
    }).map(function (kind) {
      return KIND_NOUNS[kind] + 's';
    }).join(' ' + joinWord + ' ');
  }

  // "the picture", "the sound", "the pictures and sounds" for items with a kind.
  function kindsPhrase(items, joinWord) {
    var kinds = items.map(function (item) {
      return item.kind;
    });
    return items.length === 1 ? 'the ' + KIND_NOUNS[kinds[0]] : 'the ' + kindsNoun(kinds, joinWord);
  }

  function attachLabel(kinds) {
    return 'Add a ' + ['image', 'audio'].filter(function (kind) {
      return kinds.indexOf(kind) >= 0;
    }).map(function (kind) {
      return KIND_NOUNS[kind];
    }).join(' or ');
  }

  function tooManyText(maxCount) {
    return 'This conversation holds ' + maxCount + ' pictures and sounds, the most a model reads at once.' +
      ' Start a new conversation to add more.';
  }

  // The card's sentence for a file the server no longer holds (the server's words).
  function goneText(kind) {
    return 'This ' + KIND_NOUNS[kind] + ' is no longer on the server. Add it again, or remove it from the message.';
  }

  // The sentence for a file of kind ('' = neither) dropped or pasted while the model reads neither.
  function noAttachmentsText(kind) {
    var chosen = selectedEntry();
    var readers = webui.checkpoints ? webui.checkpoints.byTask('chat').filter(function (entry) {
      return Array.isArray(entry.attachments) && (kind ? entry.attachments.indexOf(kind) >= 0 : entry.attachments.length > 0);
    }) : [];
    // The model list says the chosen model reads it, its files say no, and none can be fetched.
    if (chosen && readers.indexOf(chosen) >= 0) {
      return chosen.name + ' cannot read ' + kindsNoun(chosen.attachments, 'and') + ' with its files on the server' +
        (checkedFiles[filesKey(chosen)] ? ', and Hugging Face has no other file for it now. If a file is damaged, delete the model' : '; one may be damaged. Delete it') + ' on the Models screen and download it again.';
    }
    var readerOnDisk = readers.filter(function (entry) {
      return webui.checkpoints.onDisk('chat').indexOf(entry) >= 0;
    })[0];
    var text = modelName() + ' cannot read pictures or sounds.';
    var aim = ' to ask about ' + (kind ? 'a ' + KIND_NOUNS[kind] : 'a picture or a sound') + '.';
    if (readerOnDisk) {
      return text + ' Choose ' + readerOnDisk.name + ' in the model list' + aim;
    }
    return readers[0] ? text + ' Download ' + readers[0].name + ' on the Models screen' + aim : text;
  }

  function allAttachments(conversation) {
    var attachments = [];
    (conversation ? conversation.messages : []).forEach(function (message) {
      attachments = attachments.concat(message.attachments || []);
    });
    return attachments;
  }

  function attachmentCount() {
    return allAttachments(openConversation()).length + pendingAttachments.length;
  }

  // "Qwen3.5 4B needs one more file"
  function neededFilesText(entry) {
    var count = entry.missing_files.length;
    return entry.name + ' needs ' + (count > 1 ? count + ' more files' : 'one more file');
  }

  // The chosen model does not read kinds, which the conversation holds. It says the same as the
  // open box #chat-missing, which stands boxPlace ('above' or 'below') the sentence.
  function unreadText(kinds, boxPlace) {
    var entry = selectedEntry();
    var gettable = missingOffer ? missingFileKinds() : [];
    var isInBox = kinds.every(function (kind) {
      return gettable.indexOf(kind) >= 0;
    });
    if (!isInBox) {
      return modelName() + ' cannot read ' + kindsNoun(kinds, 'or') + '. Choose a model that can read them, or start a new chat.';
    }
    var things = ' the ' + kindsNoun(kinds, 'and') + ' of this chat';
    return webui.checkpoints.canGetMissing(entry)
      ? neededFilesText(entry) + ' to read' + things + '. Use the box ' + boxPlace + '.'
      : entry.name + ' cannot read' + things + ' with its files on the server. Use the box ' + boxPlace + ', or choose a model that can read them.';
  }

  // Why a message cannot go now; null when it can. Only Send (isSend) waits for the
  // cards; Send, Regenerate and Send again wait for the sent messages' files.
  function attachmentsBlockReason(isSend) {
    if (isSend && missingOffer && missingOffer.isWorking) {
      return 'Wait until the file that ' + modelName() + ' needs is here.';
    }
    var sent = allAttachments(openConversation());
    var busy = sent.filter(function (attachment) {
      return replacingAttachments.has(attachment);
    }).concat(isSend ? pendingAttachments.filter(function (item) {
      return item.state !== 'ready';
    }) : []);
    if (busy.length > 0) {
      return 'Wait until ' + kindsPhrase(busy, 'and') + (busy.length === 1 ? ' has' : ' have') + ' been sent.';
    }
    var gone = sent.filter(function (attachment) {
      return attachment.isGone;
    })[0];
    if (gone) {
      return 'A ' + KIND_NOUNS[gone.kind] + ' of this conversation is no longer on the server. ' +
        'Add it again, or remove it from its message.';
    }
    var limits = attachmentLimits();
    var carried = isSend ? sent.concat(pendingAttachments) : sent;
    if (limits && carried.length > limits.attachments_max) {
      return tooManyText(limits.attachments_max);
    }
    var kinds = modelAttachmentKinds();
    var unread = carried.filter(function (attachment) {
      return kinds !== null && kinds.indexOf(attachment.kind) < 0;
    }).map(function (attachment) {
      return attachment.kind;
    });
    if (unread.length > 0) {
      return unreadText(unread, isSend ? 'above' : 'below');
    }
    if (isSend && missingOffer && missingOffer.files.length > 0) {
      var kept = missingOffer.files.map(function (item) {
        return { kind: kindOfFile(item.file) };
      });
      return kindsPhrase(kept, 'and').replace(/^./, function (letter) { return letter.toUpperCase(); }) +
        (kept.length === 1 ? ' is' : ' are') + ' not added. Close the box above to send without ' +
        (kept.length === 1 ? 'it.' : 'them.');
    }
    return null;
  }

  // Regenerate and Send again obey the same reasons as Send; true when one stopped them.
  function refuseResend() {
    var reason = attachmentsBlockReason(false);
    if (reason) {
      showAttachError(reason);
      resendRefusal = reason;
    }
    return Boolean(reason);
  }

  // The refusal goes once it no longer holds: another model, a closed box, a file that came.
  function clearOldRefusal() {
    if (resendRefusal && attachmentsBlockReason(false) !== resendRefusal) {
      if (byId('chat-attach-error').textContent === resendRefusal) {
        showAttachError('');
      }
      resendRefusal = null;
    }
  }

  // The box of a model that lacks a file, the attach button (only for a model that reads pictures
  // or sounds), its reason, and Send's. Call it after every change of missingOffer: Send follows the box.
  function renderAttachControls() {
    renderMissingOffer();
    var kinds = attachableKinds();
    var limits = attachmentLimits();
    var attachButton = byId('chat-attach');
    attachButton.hidden = kinds.length === 0;
    if (kinds.length > 0) {
      var label = attachLabel(kinds);
      webui.setTextIfChanged(byId('chat-attach-label'), label);
      attachButton.title = label;
    }
    webui.setDisabledReason(attachButton, DISABLED_KEY, kinds.length > 0 && limits &&
      attachmentCount() >= limits.attachments_max ? tooManyText(limits.attachments_max) : null);
    webui.setDisabledReason(sendButton, ATTACHMENTS_DISABLED_KEY, attachmentsBlockReason(true));
    clearOldRefusal();
    updateSendBlocked();
  }

  // The kinds the paper clip offers: a model that lacks a file for them asks for it once a file is chosen.
  function attachableKinds() {
    var kinds = modelAttachmentKinds() || [];
    return kinds.length > 0 ? kinds : missingFileKinds();
  }

  // ---------------------------------------------------------------- a model that lacks a file

  // Keeps file (for target, see addFile) and offers to get what the model needs to read it.
  function offerMissingFiles(file, target, kinds) {
    var entry = selectedEntry();
    if (!missingOffer || missingOffer.modelId !== entry.id) {
      missingOffer = { modelId: entry.id, kinds: kinds, files: [], isAsked: false, isSending: false };
    }
    missingOffer.files.push({ file: file, target: target });
    renderAttachControls();
  }

  // A conversation with pictures or sounds that the chosen model could read with its missing files asks too.
  function offerForConversation() {
    var entry = selectedEntry();
    var kinds = missingFileKinds();
    var conversation = openConversation();
    var isWanted = kinds.length > 0 && entry.id !== closedOfferId && conversation && allAttachments(conversation).some(function (attachment) {
      return !attachment.isGone && kinds.indexOf(attachment.kind) >= 0;
    });
    return isWanted ? { modelId: entry.id, kinds: kinds, files: [], isAsked: false, isSending: false } : null;
  }

  function closeMissingOffer() {
    closedOfferId = missingOffer && missingOffer.modelId;
    var entry = missingOffer && webui.checkpoints.find(missingOffer.modelId);
    if (entry && missingOffer.isAsked && entry.state === 'downloading') {
      webui.checkpoints.cancelDownload(entry.id).catch(function () {});
    }
    missingOffer = null;
    renderAttachControls();
  }

  function getMissingFiles() {
    var offer = missingOffer;
    if (!offer || offer.isSending) {
      return;
    }
    offer.isAsked = true;
    offer.isSending = true;
    renderAttachControls();
    // A failure is the store's errorText.
    var entry = webui.checkpoints.find(offer.modelId);
    var isCheck = !webui.checkpoints.canGetMissing(entry);
    webui.checkpoints.getMissing(offer.modelId).then(function () {
      if (isCheck) {
        checkedFiles[filesKey(entry)] = true;
      }
    }, function () {}).then(function () {
      offer.isSending = false;
      renderAttachControls();
    });
  }

  // Only renderAttachControls calls it. Follows the store: the question, the
  // download, its failure; once the model reads the kept files they are added
  // as if they were chosen now.
  function renderMissingOffer() {
    var entry = selectedEntry();
    if (missingOffer && (!entry || entry.id !== missingOffer.modelId)) {
      // Another model was chosen: the kept files stay in the box, as the cards stay, until it reads them or Close.
      missingOffer = entry && missingOffer.files.length > 0
        ? { modelId: entry.id, kinds: missingOffer.kinds, files: missingOffer.files, isAsked: false, isSending: false } : null;
    }
    missingOffer = missingOffer || offerForConversation();
    var offer = missingOffer;
    byId('chat-missing').hidden = offer === null;
    if (offer === null) {
      return;
    }
    var kinds = modelAttachmentKinds();
    var isWorking = offer.isSending || entry.state === 'downloading' || kinds === null;
    offer.isWorking = isWorking;
    if (!isWorking && kinds.length > 0) {
      var files = offer.files;
      offer.files = [];
      if (files.length > 0 || (offer.isAsked && !offer.isReloadNeeded)) {
        offer.isAsked = false;
        offer.isReloadNeeded = entry.state === 'loaded' || entry.state === 'loading';
        webui.announce(entry.name + ' can read ' + kindsNoun(kinds, 'and') + ' now.');
        files.forEach(function (kept) {
          addFile(kept.file, kept.target);
        });
        input.focus();
      }
      if (!offer.isReloadNeeded) {
        missingOffer = null;
        byId('chat-missing').hidden = true;
        return;
      }
    }
    var count = entry.missing_files.length;
    var error = offer.isAsked && !isWorking ? webui.checkpoints.errorText(entry) : '';
    var canGet = !isWorking && !offer.isReloadNeeded && missingFileKinds().length > 0;
    var text;
    if (offer.isReloadNeeded) {
      text = entry.name + ' can read ' + kindsNoun(offer.kinds, 'and') + ' now. It is loaded again with your next message, so that reply starts later.';
    } else if (kinds === null && !offer.isAsked && entry.state !== 'downloading') {
      text = 'Reading what ' + entry.name + ' can take…';
    } else if (isWorking) {
      text = 'Getting what ' + entry.name + ' needs to read ' + kindsNoun(offer.kinds, 'and') + '…';
    } else if (error) {
      text = error;
    } else if (canGet && !webui.checkpoints.canGetMissing(entry)) {
      text = entry.name + ' cannot read ' + kindsNoun(offer.kinds, 'and') + ' with its files on the server.' +
        ' Hugging Face may have a file now that it did not have before.';
    } else if (canGet) {
      text = neededFilesText(entry) + ' to read ' + kindsNoun(offer.kinds, 'and') +
        (count > 0 && entry.missing_bytes ? ' (' + webui.formatFileBytes(entry.missing_bytes) + ')' : '') + '.';
    } else {
      text = noAttachmentsText(offer.kinds[0]);
    }
    webui.setTextIfChanged(byId('chat-missing-text'), text);
    byId('chat-missing').setAttribute('data-tone', error ? 'error' : 'plain');
    byId('chat-missing-get').hidden = !canGet;
    webui.setTextIfChanged(byId('chat-missing-get-label'), error ? 'Try again' : (count > 1 ? 'Get them'
      : webui.checkpoints.canGetMissing(entry) ? 'Get it' : 'Check again') +
      (offer.files.length === 0 ? '' : ' and add the ' + (offer.files.length === 1 ? KIND_NOUNS[kindOfFile(offer.files[0].file)] : 'files')));
  }

  // The file input takes the kinds the model reads, or one kind ("Add it again").
  function setAcceptedKinds(kinds) {
    byId('chat-attach-file').accept = kinds.map(function (kind) {
      return kind === 'image' ? 'image/*' : 'audio/*,video/*';
    }).join(',');
  }

  // A card's parts: the thumbnail (else an icon), the name, and statusText or the sound's length.
  function fillAttachmentElement(element, attachment, statusText) {
    var thumbnail = webui.field(element, 'thumbnail');
    var hasThumbnail = attachment.kind === 'image' && Boolean(attachment.thumbnail);
    thumbnail.hidden = !hasThumbnail;
    if (hasThumbnail && thumbnail.getAttribute('src') !== attachment.thumbnail) {
      thumbnail.src = attachment.thumbnail;
    }
    var icon = webui.field(element, 'icon');
    icon.hidden = hasThumbnail;
    icon.querySelector('use').setAttribute('href', attachment.kind === 'image' ? '#icon-image' : '#icon-music');
    var noun = KIND_NOUNS[attachment.kind];
    var lengthText = attachment.kind === 'audio' && isFiniteNumber(attachment.seconds)
      ? 'Sound · ' + webui.soundFile.lengthText(attachment.seconds) : '';
    webui.fillFields(element, {
      name: attachment.name || noun.charAt(0).toUpperCase() + noun.slice(1),
      detail: statusText || lengthText,
      'gone-text': attachment.isGone ? goneText(attachment.kind) : ''
    });
    webui.field(element, 'gone').hidden = !attachment.isGone;
    element.setAttribute('data-attachment-state', attachment.isGone ? 'gone' : statusText ? 'sending' : 'ready');
  }

  function attachmentName(attachment) {
    return attachment.name || 'the ' + KIND_NOUNS[attachment.kind];
  }

  // The pictures and sounds above a sent message; rebuilt only when they changed.
  function renderMessageAttachments(element, message) {
    var attachments = message.attachments || [];
    var replacingFlags = attachments.map(function (attachment) {
      return replacingAttachments.has(attachment);
    });
    var note = webui.field(element, 'attachments-note');
    webui.setTextIfChanged(note, message.attachmentsNote || '');
    note.hidden = !message.attachmentsNote;
    var key = JSON.stringify([attachments, replacingFlags, activeRequest !== null]);
    if (element.attachmentsKey === key) {
      return;
    }
    element.attachmentsKey = key;
    var list = webui.field(element, 'attachments');
    list.textContent = '';
    attachments.forEach(function (attachment, attachmentPos) {
      var item = webui.cloneTemplate('tpl-chat-attachment');
      item.setAttribute('data-attachment-pos', String(attachmentPos));
      fillAttachmentElement(item, attachment, replacingFlags[attachmentPos] ? 'Sending…' : '');
      var name = attachmentName(attachment);
      var againButton = item.querySelector('[data-action="attachment-again"]');
      var dropButton = item.querySelector('[data-action="attachment-drop"]');
      againButton.setAttribute('aria-label', 'Add ' + name + ' again');
      dropButton.setAttribute('aria-label', 'Remove ' + name + ' from the message');
      againButton.disabled = dropButton.disabled = activeRequest !== null || replacingFlags[attachmentPos];
      list.appendChild(item);
    });
    list.hidden = attachments.length === 0;
  }

  // A card above the message box, made once and updated in place (the focus stays on it).
  function renderPendingItem(item) {
    var list = byId('chat-attachments');
    if (!item.element) {
      item.element = webui.cloneTemplate('tpl-chat-attachment');
      var removeButton = item.element.querySelector('[data-action="remove-attachment"]');
      removeButton.hidden = false;
      removeButton.setAttribute('aria-label', 'Remove ' + attachmentName(item));
      list.appendChild(item.element);
    }
    fillAttachmentElement(item.element, item, item.state === 'reading' ? 'Reading…' : item.state === 'sending' ? 'Sending…' : '');
    list.hidden = pendingAttachments.length === 0;
  }

  function storedAttachment(item) {
    var attachment = { kind: item.kind, upload: item.upload, name: item.name };
    if (item.thumbnail) {
      attachment.thumbnail = item.thumbnail;
    }
    if (isFiniteNumber(item.seconds)) {
      attachment.seconds = item.seconds;
    }
    return attachment;
  }

  // Best effort: the server may have lost it already, and nothing is shown either way.
  function deleteUpload(uploadId) {
    webui.api.del('/api/uploads/' + encodeURIComponent(uploadId)).catch(function () {});
  }

  // Deletes the uploads of messages that keptMessages do not name too.
  function deleteUploadsOf(messages, keptMessages) {
    var keptIds = allAttachments({ messages: keptMessages }).map(function (attachment) {
      return attachment.upload;
    });
    allAttachments({ messages: messages }).forEach(function (attachment) {
      if (keptIds.indexOf(attachment.upload) < 0) {
        deleteUpload(attachment.upload);
      }
    });
  }

  // Keeps the first keepCount messages; the uploads of the others are deleted.
  function cutMessages(conversation, keepCount) {
    var kept = conversation.messages.slice(0, keepCount);
    deleteUploadsOf(conversation.messages.slice(keepCount), kept);
    conversation.messages = kept;
  }

  // The cards and the box #chat-missing belong to the conversation they were added in:
  // another one removes them. The caller then calls renderAll().
  function dropPendingAttachments() {
    missingOffer = null;
    if (pendingAttachments.length === 0) {
      return;
    }
    pendingAttachments.slice().forEach(function (item) {
      item.isRemoved = true;
      if (item.upload) {
        deleteUpload(item.upload);
      }
      removePendingItem(item);
    });
    webui.setAlertText(byId('chat-attach-error'), '');
    webui.announce('The pictures and sounds that were not sent were removed.');
  }

  // The server answered upload_unknown: the uploads its "uploads" names are marked.
  function markAttachmentsGone(conversation, error) {
    var goneIds = Array.isArray(error.uploads) ? error.uploads : [];
    allAttachments(conversation).forEach(function (attachment) {
      if (goneIds.indexOf(attachment.upload) >= 0) {
        attachment.isGone = true;
      }
    });
    saveConversation(conversation);
    if (conversation.id === data.openId) {
      renderUserMessages();
    }
    renderAttachControls();
  }

  // The conversation and message of these ids as this tab holds them now, or null
  // (deleted, cut by Edit, or replaced by another tab's version).
  function findCurrent(conversationId, messageId) {
    var conversation = findConversation(conversationId);
    var message = conversation ? findMessage(conversation, messageId) : null;
    return message ? { conversation: conversation, message: message } : null;
  }

  // "1 picture read in 10.5 s" from the reply's job (attachments_encoded, attachment_ms);
  // the job writes them when the reply has ended, so a running job is asked again.
  function noteAttachmentTime(request) {
    var askCount = 0;
    function ask() {
      askCount += 1;
      webui.api.get('/api/jobs').then(function (reply) {
        var job = (reply.jobs || []).filter(function (other) {
          return other.kind === 'chat' && other.result && other.result.request_id === request.requestId;
        })[0];
        if (job && webui.isActiveJob(job) && askCount < 4) {
          window.setTimeout(ask, 700);
          return;
        }
        var count = job ? job.result.attachments_encoded : null;
        var elapsedMs = job ? job.result.attachment_ms : null;
        var current = findCurrent(request.conversation.id, request.message.id);
        if (!current || !isFiniteNumber(count) || count <= 0 || !isFiniteNumber(elapsedMs)) {
          return;
        }
        var kinds = request.attachmentKinds;
        var noun = kinds.length === 1 ? KIND_NOUNS[kinds[0]] + (count === 1 ? '' : 's')
          : (count === 1 ? 'picture or sound' : 'pictures and sounds');
        current.message.attachmentText = count + ' ' + noun + ' read in ' + (elapsedMs / 1000).toFixed(1) + ' s';
        saveConversation(current.conversation);
        renderMessageNow(current.message);
      }).catch(function () {});
    }
    ask();
  }

  // The kinds the reply may read anew: those of its question, else of the whole conversation.
  function replyAttachmentKinds(conversation) {
    var questions = conversation.messages.filter(function (message) {
      return message.role === 'user';
    });
    var question = questions[questions.length - 1];
    var attachments = question && question.attachments ? question.attachments : allAttachments(conversation);
    var kinds = [];
    attachments.forEach(function (attachment) {
      if (kinds.indexOf(attachment.kind) < 0) {
        kinds.push(attachment.kind);
      }
    });
    return kinds;
  }

  function showAttachError(text) {
    webui.setAlertText(byId('chat-attach-error'), text);
  }

  // One upload at a time: the server takes one picture and one sound at once (else 429).
  function enqueueUpload(kind, blob) {
    var upload = uploadQueue.then(function () {
      return webui.api.postFile(UPLOAD_PATHS[kind], blob, { timeoutMs: 0 });
    });
    uploadQueue = upload.catch(function () {});
    return upload;
  }

  // Reads, checks and converts a picture (image-choice.js); fills item.thumbnail.
  function preparePicture(file, item, limits) {
    var imageChoice = webui.imageChoice;
    return imageChoice.readPicture(file).catch(function () {
      throw new AttachRefusal(imageChoice.unreadableText(item.name));
    }).then(function (picture) {
      var bitmap = picture.bitmap;
      var image = { file: file, isSentAsIs: picture.isSentAsIs, bitmap: bitmap, width: bitmap.width, height: bitmap.height };
      var problem = imageChoice.tooManyBytesText(image.isSentAsIs ? file.size : 0, limits) ||
        imageChoice.tooLargeText(image.width, image.height, limits);
      if (problem || item.isRemoved) {
        bitmap.close();
        throw new AttachRefusal(problem);
      }
      try {
        item.thumbnail = imageChoice.thumbnailUrl(bitmap);
      } catch (drawError) {
        bitmap.close();
        throw drawError;
      }
      return imageChoice.fileToSend(image).then(function (blob) {
        bitmap.close();
        var sizeProblem = imageChoice.tooManyBytesText(blob.size, limits);
        if (sizeProblem) {
          throw new AttachRefusal(sizeProblem);
        }
        return blob;
      }, function (error) {
        bitmap.close();
        throw new AttachRefusal(error.message);
      });
    });
  }

  // Decodes and checks a sound (sound-file.js) against the model's longest sound; fills item.seconds.
  function prepareSound(file, item, secondsMax) {
    var soundFile = webui.soundFile;
    var limitText = modelName() + ' reads at most ' + secondsMax + ' seconds. Choose a shorter sound.';
    return soundFile.decode(file).catch(function () {
      throw new AttachRefusal(soundFile.unreadableText);
    }).then(function (decoded) {
      var sound = soundFile.soundFields(decoded, secondsMax);
      if (sound.isFileTooLarge) {
        throw new AttachRefusal('This file is larger than ' + webui.formatBytes(soundFile.FILE_BYTES_MAX) + '; ' + limitText);
      }
      if (sound.seconds < soundFile.SHORTEST_SECONDS) {
        throw new AttachRefusal(soundFile.tooShortText);
      }
      if (!sound.samples) {
        throw new AttachRefusal('This sound is ' + soundFile.lengthText(sound.seconds) + ' long; ' + limitText);
      }
      item.seconds = sound.seconds;
      return soundFile.wavBlob(sound.samples);
    });
  }

  function kindOfFile(file) {
    if (/^image\//.test(file.type)) {
      return 'image';
    }
    return /^(audio|video)\//.test(file.type) ? 'audio' : '';
  }

  // The refusal of a file before it is read; '' when it may be added.
  function addRefusal(kind, target) {
    var kinds = modelAttachmentKinds();
    if (kinds === null) {
      return WAIT_DETAILS_TEXT;
    }
    if (kinds.length === 0) {
      return noAttachmentsText(kind);
    }
    if (!attachmentLimits()) {
      return WAIT_DETAILS_TEXT;
    }
    if (target && kind !== target.attachment.kind) {
      return 'This message held a ' + KIND_NOUNS[target.attachment.kind] + '. Choose a ' +
        KIND_NOUNS[target.attachment.kind] + ' file.';
    }
    if (kinds.indexOf(kind) < 0) {
      return (kind ? modelName() + ' cannot read ' + KIND_NOUNS[kind] + 's.' : 'This file is not a picture or a sound.') +
        ' Choose ' + attachLabel(kinds).replace(/^Add /, '') + (kinds.length > 1 ? ' file.' : ' file instead.');
    }
    var limits = attachmentLimits();
    if (!target && limits && attachmentCount() >= limits.attachments_max) {
      return tooManyText(limits.attachments_max);
    }
    return '';
  }

  // Reads, checks and uploads one file: a new card, or (target {conversationId, messageId,
  // attachment}) a picture or sound of a sent message that the server no longer holds.
  function addFile(file, target) {
    var kind = kindOfFile(file);
    var missingKinds = missingFileKinds();
    if (kind && missingKinds.indexOf(kind) >= 0) {
      webui.setAlertText(byId('chat-attach-error'), '');
      offerMissingFiles(file, target, missingKinds);
      return;
    }
    var refusal = addRefusal(kind, target);
    var name = webui.fileChoice.displayName(file.name);
    if (refusal) {
      showAttachError((name ? name + ': ' : '') + refusal);
      return;
    }
    webui.setAlertText(byId('chat-attach-error'), '');
    var item = { kind: kind, name: name, state: 'reading', upload: '', isRemoved: false, element: null };
    if (target) {
      replacingAttachments.add(target.attachment);
      renderUserMessages();
    } else {
      pendingAttachments.push(item);
      renderPendingItem(item);
    }
    renderAttachControls();
    var prepare = kind === 'image' ? preparePicture(file, item, pictureLimits())
      : prepareSound(file, item, attachmentLimits().sound_seconds_max);
    prepare.then(function (blob) {
      if (item.isRemoved) {
        return null;
      }
      item.state = 'sending';
      if (!target) {
        renderPendingItem(item);
      }
      webui.announce('Sending ' + attachmentName(item) + '…');
      return enqueueUpload(kind, blob);
    }).then(function (reply) {
      if (!reply) {
        return;
      }
      item.upload = reply.upload.id;
      item.state = 'ready';
      if (item.isRemoved) {
        deleteUpload(item.upload);
      } else if (target) {
        replaceAttachment(target, item);
      } else {
        renderPendingItem(item);
        webui.announce(attachmentName(item) + ' was added.');
      }
    }).catch(function (error) {
      var isPlain = error instanceof AttachRefusal || error instanceof webui.ApiError;
      if (!isPlain) {
        window.console.error('Chat: the file could not be added', error);
      }
      if (!item.isRemoved && (!isPlain || error.message)) {
        showAttachError((name ? name + ': ' : '') + (isPlain ? error.message : webui.api.INTERNAL_ERROR_TEXT));
      }
      removePendingItem(item);
    }).then(function () {
      if (target) {
        replacingAttachments.delete(target.attachment);
        renderUserMessages();
        input.focus();
      }
      renderAttachControls();
    });
  }

  function removePendingItem(item) {
    var itemPos = pendingAttachments.indexOf(item);
    if (itemPos >= 0) {
      pendingAttachments.splice(itemPos, 1);
    }
    if (item.element) {
      item.element.remove();
      item.element = null;
    }
    byId('chat-attachments').hidden = pendingAttachments.length === 0;
  }

  // Remove on a card: its upload is deleted (once it has arrived, when it is on its way).
  function removePending(item) {
    var itemPos = pendingAttachments.indexOf(item);
    item.isRemoved = true;
    if (item.upload) {
      deleteUpload(item.upload);
    }
    removePendingItem(item);
    renderAttachControls();
    webui.announce(attachmentName(item) + ' was removed.');
    var next = pendingAttachments[Math.min(itemPos, pendingAttachments.length - 1)];
    (next ? next.element.querySelector('[data-action="remove-attachment"]') : input).focus();
  }

  // The answer after a changed message was written for its earlier files: the message says so.
  function noteChangedAttachments(conversation, message, text) {
    var messagePos = conversation.messages.indexOf(message);
    if (messagePos >= 0 && messagePos < conversation.messages.length - 1) {
      message.attachmentsNote = text;
    }
  }

  // "Add it again" ended: the message names the new upload in place of the lost one. The
  // conversation and message are looked up again; when they are gone the upload goes too.
  function replaceAttachment(target, item) {
    var current = findCurrent(target.conversationId, target.messageId);
    var attachment = current && (current.message.attachments || []).filter(function (other) {
      return other.upload === target.attachment.upload;
    })[0];
    if (!attachment) {
      deleteUpload(item.upload);
      return;
    }
    deleteUpload(attachment.upload);
    Object.keys(attachment).forEach(function (key) {
      delete attachment[key];
    });
    Object.assign(attachment, storedAttachment(item));
    noteChangedAttachments(current.conversation, current.message,
      attachmentName(item) + ' was added again; the answer below was written before.');
    saveConversation(current.conversation);
    renderMessageNow(current.message);
    webui.announce(attachmentName(item) + ' was added to the message again.');
  }

  function addAgain(conversation, message, attachment) {
    replaceTarget = { conversationId: conversation.id, messageId: message.id, attachment: attachment };
    setAcceptedKinds([attachment.kind]);
    byId('chat-attach-file').multiple = false;
    byId('chat-attach-file').click();
  }

  function dropFromMessage(conversation, message, attachment) {
    message.attachments = message.attachments.filter(function (other) {
      return other !== attachment;
    });
    if (message.attachments.length === 0) {
      delete message.attachments;
    }
    deleteUpload(attachment.upload);
    noteChangedAttachments(conversation, message, 'A ' + KIND_NOUNS[attachment.kind] +
      ' was removed; the answer below was written with it.');
    saveConversation(conversation);
    renderMessageNow(message);
    renderAttachControls();
    webui.announce(attachmentName(attachment) + ' was removed from the message.');
    input.focus();
  }

  // Cards never sent: their uploads are deleted when the page goes (best effort).
  function deletePendingOnLeave() {
    pendingAttachments.forEach(function (item) {
      if (item.upload) {
        window.fetch('/api/uploads/' + encodeURIComponent(item.upload), {
          method: 'DELETE', keepalive: true, headers: { 'Content-Type': 'application/json' }
        }).catch(function () {});
      }
    });
  }

  function wireAttachments() {
    var attachButton = byId('chat-attach');
    var fileInput = byId('chat-attach-file');
    var chatMain = screen.querySelector('.chat-main');
    var isFileDrag = webui.fileChoice.isFileDrag;
    fileInput.multiple = true;
    attachButton.addEventListener('click', function () {
      replaceTarget = null;
      fileInput.multiple = true;
      setAcceptedKinds(attachableKinds());
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      var files = Array.prototype.slice.call(fileInput.files);
      var target = replaceTarget;
      replaceTarget = null;
      fileInput.value = '';
      if (target) {
        if (files[0]) {
          addFile(files[0], target);
        }
        return;
      }
      files.forEach(function (file) {
        addFile(file, null);
      });
    });
    byId('chat-attachments').addEventListener('click', function (event) {
      var button = event.target.closest('[data-action="remove-attachment"]');
      var item = button && pendingAttachments.filter(function (other) {
        return other.element && other.element.contains(button);
      })[0];
      if (item) {
        removePending(item);
      }
    });
    // A file dropped on the conversation or the message box is added.
    ['dragenter', 'dragover'].forEach(function (eventName) {
      chatMain.addEventListener(eventName, function (event) {
        if (isFileDrag(event)) {
          event.preventDefault();
          scroller.setAttribute('data-drop-over', 'true');
        }
      });
    });
    chatMain.addEventListener('dragleave', function (event) {
      if (!event.relatedTarget || !chatMain.contains(event.relatedTarget)) {
        scroller.removeAttribute('data-drop-over');
      }
    });
    chatMain.addEventListener('drop', function (event) {
      scroller.removeAttribute('data-drop-over');
      if (isFileDrag(event)) {
        event.preventDefault();
        Array.prototype.forEach.call(event.dataTransfer.files, function (file) {
          addFile(file, null);
        });
      }
    });
    // A pasted picture or sound; a paste that also carries text stays a text paste.
    input.addEventListener('paste', function (event) {
      var clipboard = event.clipboardData;
      if (!clipboard || Array.prototype.indexOf.call(clipboard.types || [], 'text/plain') >= 0) {
        return;
      }
      var files = Array.prototype.filter.call(clipboard.files || [], function (file) {
        return kindOfFile(file) !== '';
      });
      if (files.length > 0) {
        event.preventDefault();
        files.forEach(function (file) {
          addFile(file, null);
        });
      }
    });
    byId('chat-missing-get').addEventListener('click', getMissingFiles);
    byId('chat-missing-close').addEventListener('click', function () {
      closeMissingOffer();
      input.focus();
    });
    webui.checkpoints.subscribe(renderAttachControls);
    window.addEventListener('pagehide', deletePendingOnLeave);
  }

  // ---------------------------------------------------------------- message actions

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
        webui.copyText(button, code.textContent);
      }
      return;
    }
    var element = button.closest('[data-message-id]');
    var conversation = openConversation();
    var message = conversation && element ? findMessage(conversation, element.getAttribute('data-message-id')) : null;
    if (!message) {
      return;
    }
    var attachmentElement = button.closest('[data-attachment-pos]');
    var attachment = attachmentElement && message.attachments
      ? message.attachments[Number(attachmentElement.getAttribute('data-attachment-pos'))] : null;
    if (attachment && action === 'attachment-again' && !activeRequest) {
      addAgain(conversation, message, attachment);
    } else if (attachment && action === 'attachment-drop' && !activeRequest) {
      dropFromMessage(conversation, message, attachment);
    } else if (action === 'copy') {
      webui.copyText(button, answerText(message));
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
    } else if (action === 'regenerate' && !activeRequest && !refuseResend()) {
      cutMessages(conversation, conversation.messages.indexOf(message));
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
    if (!message || !text || activeRequest || refuseResend()) {
      return;
    }
    message.text = text;
    message.isEditing = false;
    cutMessages(conversation, conversation.messages.indexOf(message) + 1);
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
    wireAttachments();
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
