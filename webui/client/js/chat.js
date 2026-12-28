// The Chat screen: conversations kept in localStorage, the load of the chat
// model through POST /api/chat/load, replies streamed from
// POST /v1/chat/completions, Markdown rendering, per-message actions, the
// pictures and sounds of a message (uploaded once, named by id), text and Word
// files put in the message box and the settings panel.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var newId = webui.newId;

  // One key per conversation, so two tabs never overwrite each other's conversations.
  var CONVERSATION_KEY_PREFIX = 'webui.chat.conversation.v1.';
  var DRAFT_KEY_PREFIX = 'webui.chat.draft.v1.';
  var LOAD_PANEL_DELAY_MS = 300;    // a faster answer of the server shows no loading panel
  var INSTRUCTIONS_KEY_PREFIX = 'webui.chat.instructions.v1.';
  var DEFAULT_INSTRUCTIONS_KEY = 'webui.chat.instructionsDefault.v1';
  var OPEN_KEY = 'webui.chat.open.v1';
  var LEGACY_CONVERSATIONS_KEY = 'webui.chat.conversations.v1';
  var SETTINGS_KEY = 'webui.chat.settings.v1';
  var RENDER_INTERVAL_MS = 80;
  var PARTIAL_SAVE_MS = 3000;
  var TITLE_MAX_LENGTH = 60;
  var INSTRUCTIONS_NAME_MAX_LENGTH = 60;     // the maxlength of the name box
  var COPY_SUFFIX = ' (copy)';
  var RENAME_MAX_LENGTH = 80;     // the maxlength of the rename box
  var STICK_TO_END_PX = 48;
  var FILE_NAME_MAX_CODE_POINTS = 80;
  var DEFAULT_FILE_NAME = 'chat';
  // Control characters, lone surrogates, direction marks, and what Windows refuses in a file name.
  var FILE_NAME_FORBIDDEN = /[\p{Cc}\p{Cs}\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\\/:*?"<>|]/gu;
  // Windows device names, which stay reserved before an extension ("NUL.txt").
  var RESERVED_FILE_NAME = /^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]) *(\.|$)/i;
  var BACKUP_FORMAT = 'neural-api-webui-chats';
  var BACKUP_VERSION = 1;
  var BACKUP_NOTE = 'Pictures and sounds are not included.';
  var BACKUP_MAX_BYTES = 50 * 1024 * 1024;
  var CONVERSATION_ID_PATTERN = /^c[0-9a-z]{1,40}$/;
  var DISABLED_KEY = 'chat';
  var STORAGE_DISABLED_KEY = 'chat-storage';
  var SETTINGS_DISABLED_KEY = 'chat-settings';
  var ATTACHMENTS_DISABLED_KEY = 'chat-attachments';
  var CHANGE_DISABLED_KEY = 'chat-change';
  var ANSWER_FORMAT_DISABLED_KEY = 'chat-answer-format';
  // The lock of a conversation, and the channel that replaces locks where the browser has none (plain HTTP).
  var CLAIM_NAME_PREFIX = 'webui.chat.';
  var CLAIM_CHANNEL = 'webui.chat.claims';
  var CLAIM_ANSWER_MS = 250;
  var TAKEN_TITLE = 'This chat is being answered in another tab.';
  var CHANGED_TITLE = 'This chat was changed in another tab.';
  var TAKEN_ADVICE = 'Wait until the answer is finished, or press Stop in that tab.';
  var LIST_UNREAD_TEXT = 'Wait until the list of models has been read.';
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
  var TEXT_FILE_MAX_BYTES = 100 * 1024;     // "100 KB" in the refusal
  var UPLOAD_ID_PATTERN = /^[0-9A-Za-z-]{1,100}$/;
  var THUMBNAIL_MAX_CHARS = 30000;
  var THUMBNAIL_URL_PATTERN = /^data:image\/(jpeg|png);base64,/;
  var STORED_TEXT_MAX_CHARS = 300;
  // Why the engine ended an answer early: the longest answer, the model's context, or not known which.
  var CUT_OFF_REASONS = { answer: true, context: true, unknown: true };
  var LAST_TIME_MS = Date.UTC(9999, 11, 30);    // later times have no four-digit year in every time zone
  // The line under a conversation found by the search: text before the first match, whole length.
  var EXCERPT_LEAD_CHARS = 15;
  var EXCERPT_MAX_CHARS = 120;
  var FOUND_OUTLINE_MS = 2000;
  var CONTINUE_TEXT = 'Continue your answer from where it stopped. Do not repeat what you already wrote.';
  var MESSAGE_STATES = { streaming: true, done: true, stopped: true, failed: true };
  var CONTEXT_FULL_TEXT = 'This conversation is longer than the model can read. ';
  var CUT_OFF_CONTEXT_TEXT = 'Cut off: the conversation is as long as this model can read. ';
  // Tags the rendered Markdown never needs; images would also load from other sites.
  // No id, name or data-* attribute, so a reply cannot pose as a part of the page.
  var PURIFY_OPTIONS = {
    FORBID_TAGS: ['img', 'style', 'form', 'input', 'button', 'textarea', 'select',
      'iframe', 'video', 'audio', 'source', 'picture', 'svg', 'math'],
    FORBID_ATTR: ['style', 'id', 'name'],
    ALLOW_DATA_ATTR: false,
    SANITIZE_NAMED_PROPS: true
  };
  // Elements that plainAnswerText puts on lines of their own.
  var LINE_TAGS = /^(ADDRESS|ARTICLE|ASIDE|BLOCKQUOTE|CAPTION|CENTER|DD|DETAILS|DIV|DL|DT|FIGCAPTION|FIGURE|FOOTER|H[1-6]|HEADER|HR|LI|MAIN|NAV|OL|P|SECTION|SUMMARY|TABLE|TR|UL)$/;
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
  // "answer_format" of a request and the sentence that tells the model about it; without one: free text.
  var ANSWER_FORMATS = {
    yes_no: 'Answer only with Yes or No.',
    choices: 'Answer only with one of these choices:',
    list: 'Answer only with a list. Start each line with "- ".',
    json: 'Answer only with JSON.',
    fields: 'Answer only with one JSON object that has these fields:'
  };
  // The "type" of an answer field and its words for the model.
  var ANSWER_FIELD_TYPES = {
    text: 'text',
    number: 'number',
    yes_no: 'true for yes or false for no',
    text_list: 'list of texts'
  };
  var ANSWER_FIELDS_MAX = 20;
  // The server's bounds of "answer_choices" and what it refuses inside a choice or a field name.
  var ANSWER_CHOICES_MIN = 2;
  var ANSWER_CHOICES_MAX = 20;
  var ANSWER_CHOICE_MAX_BYTES = 100;
  var ANSWER_CHOICE_FORBIDDEN = /[\p{Cc}\p{Cs}\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]/u;
  // From this share of the model's context on, the line under the message box warns.
  var CONTEXT_WARNING_SHARE = 0.8;
  var CONTEXT_WARNING_TEXT = 'The next answer may be cut off. ';
  // What helps then, with and without the button that leaves the oldest messages out.
  var WITHOUT_OLDEST_ADVICE = 'Press "Go on without the oldest messages", or start a new chat.';
  var NEW_CHAT_ADVICE = 'Start a new chat, or edit an earlier message: the messages after it are removed.';
  // "Go on without the oldest messages" keeps the newest turns within the first of these shares of the
  // context; a request refused again tries the next one, then the last question alone.
  var KEPT_CONTEXT_SHARES = [0.6, 0.3];
  // Without a counted prompt: about 3 bytes of text per token. A picture or sound counts as this many bytes.
  var USUAL_TOKENS_PER_BYTE = 1 / 3;
  var ATTACHMENT_BYTES = 1000;
  // The engine uses one sampler, top-k before top-p before min-p: setting one turns the others off.
  var SAMPLER_KEYS = ['top_k', 'top_p', 'min_p'];
  // Fields whose value means "off" when it equals this.
  var OFF_VALUES = { top_p: 0, top_k: 0, min_p: 0, repetition_penalty: 1, frequency_penalty: 0, presence_penalty: 0 };
  // The engine's load notices that have a plain wording (webui.renderPhaseLog
  // adds the common ones); the others show only under Details.
  var PLAIN_PHASES = [
    { pattern: /^Tokenizer loaded/, text: 'Reading the word list' },
    { pattern: /^--gpu: starting OpenCL/, text: 'Preparing the graphics card (the first time can take a few minutes)' },
    { pattern: /^Loading .* \.\.\.$/, text: 'Reading the model files' },
    { pattern: /^Model loaded in/, text: 'Reading the model files' },
    { pattern: /^--gpu: .* loaded again/,
      text: 'The graphics card could not take the model; reading it again to run on the CPU, which is much slower' },
    { pattern: /^GPU weights uploaded/, text: 'Copying the model to the graphics card' },
    { pattern: /^(Model: |int8 KV cache|KV-cache reuse|conversation slots|cache checkpoints)/, text: 'Preparing memory' }
  ];

  var screen = byId('screen-chat');
  var scroller = byId('chat-scroll');
  var jumpRow = byId('chat-jump');
  var messageList = byId('chat-messages');
  var conversationList = byId('chat-conversation-list');
  var search = byId('chat-search');
  var selectButton = byId('chat-select');
  var selectionBar = webui.cloneTemplate('tpl-recent-selection');
  var selectAllButton = selectionBar.querySelector('[data-action="select-all"]');
  var deleteSelectedButton = selectionBar.querySelector('[data-action="delete-selected"]');
  var input = byId('chat-input');
  var FULL_PLACEHOLDER = input.placeholder;
  var sendButton = byId('chat-send');
  var saveButton = byId('chat-save');
  var instructionsBox = byId('chat-system-prompt');
  var instructionsSelect = byId('chat-instructions-select');
  var instructionsNameRow = byId('chat-instructions-name-row');
  var instructionsNameInput = byId('chat-instructions-name');
  var instructionsDefaultBox = byId('chat-instructions-default');
  var answerFormatSelect = byId('chat-answer-format');
  var answerChoicesBox = byId('chat-answer-choices');
  var answerFieldList = byId('chat-answer-field-list');
  var addAnswerFieldButton = byId('chat-answer-field-add');
  // The conversation whose answer fields the rows show.
  var answerFieldsConversationId = null;

  var data = { openId: null, conversations: [] };
  var drafts = {};                  // conversation id -> unsent text of the message box
  var settings = {};
  var savedInstructions = [];       // {id, name, text, updatedMs}, in alphabetical order
  var defaultInstructionsId = '';   // the saved instructions new chats start with; '' or without an item: none
  var lastPutInstructionsIds = {};  // conversation id -> id of the saved instructions last put in its box
  var matchedBox = '';              // the conversation and text the menu's selection was last matched to
  var isInstructionsQuestionOpen = false;
  var defaultsReply = null;         // GET /api/chat/defaults/<id> of the selected model
  var defaultsModelId = null;
  var defaultsFiles = '';           // the model's files on disk when defaultsReply was asked for
  // The offer to get the files the model needs for the pictures or sounds in files:
  // {modelId, kinds, files: [{file, target}], isAsked, isSending, isWorking, isReloadNeeded}, or null.
  var missingOffer = null;
  var closedOfferId = null;         // the model whose offer the user closed; a new file asks again
  var checkedFiles = {};            // filesKey of a model with nothing known to be missing whose files were asked for again
  var activeRequest = null;         // the reply being loaded or streamed
  var messageElements = {};         // message id -> element of the open conversation
  var isStuckToEnd = true;
  var scrollerSize = '';            // of the scroller and the jump row together
  var renamingId = null;
  var isSelecting = false;          // the rows have checkboxes, see wireSelection
  var selectedIds = {};             // the ticked conversations, also those a search hides
  var isAskingToDelete = false;     // the question of askToDelete is open
  var listedDayMs = 0;            // the start of the day the list's groups were made for
  var isStorageBroken = false;
  var isStorageReset = false;       // the page reloads after "Reset chat storage"
  // The cards above the message box: {kind, name, state ('reading', 'sending', 'ready'),
  // upload, thumbnail, seconds, isRemoved, element}.
  var pendingAttachments = [];
  var uploadQueue = Promise.resolve();      // one upload at a time
  var addQueue = Promise.resolve();         // chosen, dropped and pasted files, one after the other
  var waitingFileCount = 0;                 // files of addQueue not added or refused yet
  var defaultsWaits = [];                   // the resolve functions of waitForDefaults
  var conversationSwitchCount = 0;          // tells a file read late that another conversation is open
  var replaceTarget = null;                 // {conversation, message, attachment} of "Add it again"
  var replacingAttachments = new window.WeakSet();
  // What Regenerate or Send again replaced, by conversation id: {fromPos, messages, kind
  // ('regenerate', 'edit'), isSwapped}. Kept out of the conversations, which are stored whole.
  var undos = new window.Map();
  // #chat-error shows both: the last error that is not about saving, {title, text} or null, and
  // the saves that failed since the last reply began, storage key -> {title, text}.
  var screenError = null;
  var saveErrors = new window.Map();
  // The conversations whose last save failed: only this page holds their messages, or their details.
  var unsavedIds = new window.Set();
  var unsavedDetailIds = new window.Set();
  // One tab at a time changes the messages of a conversation: it claims the conversation first.
  var tabId = newId('t');
  var ownClaims = new window.Map();         // conversation id -> {isHeld, isLost, ended (a promise)}
  var isChangePending = false;              // a change the user asked for waits for the memory question or its claim
  var claimChannel = null;                  // only without navigator.locks

  // ---------------------------------------------------------------- storage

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

  function storeErrorTexts(key, storageError) {
    return {
      title: key === SETTINGS_KEY ? 'The chat settings were not saved.' : 'This conversation was not saved.',
      text: isQuotaError(storageError)
        ? 'The browser has no room left for this page. Delete old conversations, then try again.'
        : 'The browser does not let this page store data. Allow site data for this address, then reload the page.'
    };
  }

  // Shows the failed save of key, or takes back an earlier one when storageError is null.
  // During a reply it only keeps them: finishRequest shows what is left.
  function noteSave(key, storageError) {
    var hadError = saveErrors.delete(key);
    if (storageError) {
      saveErrors.set(key, storeErrorTexts(key, storageError));
    }
    if (activeRequest || !storageError && !hadError) {
      return;
    }
    if (screenState() !== 'failed') {
      screenError = null;
    }
    renderScreenError();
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

  // tryStore, but a full storage gives up thumbnails first: those of conversation
  // (null when value is not one), then the others'.
  function tryStoreMakingRoom(key, value, conversation) {
    var storageError = tryStore(key, value);
    if (storageError && isQuotaError(storageError) && conversation && dropThumbnails([conversation])) {
      storageError = tryStore(key, value);
    }
    if (storageError && isQuotaError(storageError)) {
      var others = data.conversations.filter(function (other) {
        return !(conversation && other.id === conversation.id) && dropThumbnails([other]);
      });
      others.forEach(function (other) {
        tryStore(conversationKey(other.id), other);
      });
      if (others.length > 0) {
        storageError = tryStore(key, value);
      }
    }
    return storageError;
  }

  // The conversation as the browser stores it, or null. hasClaim: no other tab is writing a reply into it.
  function storedConversation(id, hasClaim) {
    return cleanConversation(parseStored(webui.storage.get(conversationKey(id))), !hasClaim);
  }

  // Takes the pin, the instructions, the answer format, where reading starts and a title the user chose from the stored version: any tab may change them.
  function takeDetails(conversation, stored) {
    if (unsavedDetailIds.has(conversation.id)) {
      return;
    }
    setPinned(conversation, stored.isPinned === true);
    setReadFrom(conversation, stored.readFromMessageId);
    conversation.systemPrompt = stored.systemPrompt;
    if (stored.hasDefaultInstructions) {
      conversation.hasDefaultInstructions = true;
    } else {
      delete conversation.hasDefaultInstructions;
    }
    setAnswerFormat(conversation, stored.answerFormat, stored.answerChoices, stored.answerFields);
    if (stored.isTitleSet) {
      conversation.title = stored.title;
      conversation.isTitleSet = true;
    }
  }

  // Saves the messages; the caller has the claim. The details stay as stored: see saveDetails.
  function saveConversation(conversation) {
    if (conversation.isDeleted) {
      return true;
    }
    var id = conversation.id;
    var stored = storedConversation(id, false);
    if (stored) {
      takeDetails(conversation, stored);
    }
    var storageError = tryStoreMakingRoom(conversationKey(id), conversation, conversation);
    if (storageError) {
      unsavedIds.add(id);
    } else {
      unsavedIds.delete(id);
      unsavedDetailIds.delete(id);
    }
    noteSave(conversationKey(id), storageError);
    return !storageError;
  }

  // Writes these fields into the stored conversation and nothing else: another tab may be
  // writing its messages. The error the browser gave, or null.
  function storeDetails(conversation, fieldNames) {
    var stored = storedConversation(conversation.id, false);
    if (!stored) {
      return null;
    }
    fieldNames.forEach(function (fieldName) {
      stored[fieldName] = conversation[fieldName];
    });
    return tryStoreMakingRoom(conversationKey(conversation.id), stored, stored);
  }

  // Saves changed details; a conversation not stored yet is saved whole, one deleted in another tab is not.
  function saveDetails(conversation, fieldNames) {
    var id = conversation.id;
    if (!storedConversation(id, false)) {
      return conversation.messages.length > 0 && !unsavedIds.has(id) || saveConversation(conversation);
    }
    var storageError = storeDetails(conversation, fieldNames);
    if (storageError) {
      unsavedDetailIds.add(id);
    } else {
      unsavedDetailIds.delete(id);
    }
    if (storageError || !unsavedIds.has(id)) {
      noteSave(conversationKey(id), storageError);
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

  function hasOwn(object, key) {
    return typeof key === 'string' && Object.prototype.hasOwnProperty.call(object, key);
  }

  function isFiniteNumber(value) {
    return typeof value === 'number' && isFinite(value);
  }

  function isTimeMs(value) {
    return isFiniteNumber(value) && value >= 0 && value <= LAST_TIME_MS;
  }

  function isShortText(value, maxLength) {
    return typeof value === 'string' && value.length > 0 && value.length <= maxLength;
  }

  // A stored picture or sound of a message, or null when its kind or upload id is not usable.
  function cleanAttachment(raw) {
    if (!raw || typeof raw !== 'object' || !hasOwn(KIND_NOUNS, raw.kind) ||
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

  // Marks an answer as cut off; 'answer' needs the limit that its notice names.
  function setCutOff(message, reason, limit) {
    var isLimitKnown = Number.isInteger(limit) && limit > 0;
    message.cutOff = reason === 'answer' && !isLimitKnown ? 'unknown' : reason;
    if (message.cutOff === 'answer') {
      message.cutOffLimit = limit;
    }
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
    message.state = hasOwn(MESSAGE_STATES, raw.state) ? raw.state : 'done';
    // A reply cut by a reload ends as stopped; another tab may still be writing it.
    if (message.state === 'streaming' && !isOtherTab) {
      message.state = 'stopped';
    }
    if (message.state === 'failed') {
      message.error = typeof raw.error === 'string' && raw.error ? raw.error : 'The answer was not finished. Press Regenerate to try again.';
      if (raw.contextFull === true) {
        message.contextFull = true;
      }
    }
    if (message.state === 'done' && hasOwn(CUT_OFF_REASONS, raw.cutOff)) {
      setCutOff(message, raw.cutOff, raw.cutOffLimit);
    }
    if (isFiniteNumber(raw.tokenCount) && raw.tokenCount >= 0) {
      message.tokenCount = raw.tokenCount;
    }
    if (isFiniteNumber(raw.promptTokens) && raw.promptTokens > 0) {
      message.promptTokens = raw.promptTokens;
    }
    if (Number.isInteger(raw.readFromPos) && raw.readFromPos > 0) {
      message.readFromPos = raw.readFromPos;
    }
    if (isFiniteNumber(raw.tokensPerSecond) && raw.tokensPerSecond >= 0) {
      message.tokensPerSecond = raw.tokensPerSecond;
    }
    if (typeof raw.model === 'string') {
      message.model = raw.model;
    }
    if (hasOwn(ANSWER_FORMATS, raw.answerFormat)) {
      message.answerFormat = raw.answerFormat;
    }
    if (typeof raw.hasReasoning === 'boolean') {
      message.hasReasoning = raw.hasReasoning;
    }
    if (typeof raw.isReasoningOpen === 'boolean') {
      message.isReasoningOpen = raw.isReasoningOpen;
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
    var conversation = {
      id: raw.id,
      title: typeof raw.title === 'string' ? raw.title : '',
      isTitleSet: raw.isTitleSet === true,
      systemPrompt: typeof raw.systemPrompt === 'string' ? raw.systemPrompt : '',
      createdMs: isTimeMs(raw.createdMs) ? raw.createdMs : now,
      updatedMs: isTimeMs(raw.updatedMs) ? raw.updatedMs : now,
      messages: messages.map(function (rawMessage) {
        return cleanMessage(rawMessage, isOtherTab);
      }).filter(Boolean)
    };
    if (raw.hasDefaultInstructions === true) {
      conversation.hasDefaultInstructions = true;
    }
    setAnswerFormat(conversation, raw.answerFormat, raw.answerChoices, raw.answerFields);
    setPinned(conversation, raw.isPinned === true);
    setReadFrom(conversation, isShortText(raw.readFromMessageId, STORED_TEXT_MAX_CHARS) ? raw.readFromMessageId : '');
    return conversation;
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

  function storedKeys(prefix) {
    var keys = [];
    for (var keyPos = 0; keyPos < window.localStorage.length; keyPos++) {
      var key = window.localStorage.key(keyPos);
      if (key && key.indexOf(prefix) === 0) {
        keys.push(key);
      }
    }
    return keys;
  }

  // Reads every conversation and draft; a damaged or empty conversation and a draft
  // without a conversation are dropped from the list and the storage.
  function loadStored() {
    moveLegacyConversations();
    data.conversations = [];
    drafts = {};
    storedKeys(DRAFT_KEY_PREFIX).forEach(function (key) {
      drafts[key.slice(DRAFT_KEY_PREFIX.length)] = window.localStorage.getItem(key);
    });
    storedKeys(CONVERSATION_KEY_PREFIX).forEach(function (key) {
      var conversation = cleanConversation(readStored(key), false);
      if (conversation && conversationKey(conversation.id) === key &&
          isWorthKeeping(conversation, drafts[conversation.id])) {
        data.conversations.push(conversation);
      } else {
        window.localStorage.removeItem(key);
      }
    });
    Object.keys(drafts).forEach(function (id) {
      if (!findConversation(id)) {
        setDraft(id, '');
      }
    });
    data.openId = window.localStorage.getItem(OPEN_KEY) || null;
    if (data.openId && !openConversation()) {
      data.openId = null;
    }
    var storedSettings = readStored(SETTINGS_KEY);
    settings = storedSettings && typeof storedSettings === 'object' && !Array.isArray(storedSettings) ? storedSettings : {};
  }

  // Another tab changed or sent a draft: take it, unless the message box here holds other text.
  function onDraftStorageChange(id, oldText, text) {
    var isShown = id === data.openId;
    if (isShown && input.value.trim() && input.value !== oldText) {
      return;
    }
    drafts[id] = text || '';
    if (isShown) {
      showDraft();
    }
  }

  // A message being edited stays so when another tab's version of it arrives.
  function keepEdits(oldConversation, newConversation) {
    oldConversation.messages.forEach(function (oldMessage) {
      var newMessage = oldMessage.isEditing ? findMessage(newConversation, oldMessage.id) : null;
      if (newMessage) {
        newMessage.isEditing = true;
        newMessage.editText = oldMessage.editText;
      }
    });
  }

  // Takes the stored version of a conversation, also when another tab deleted it. Messages this tab
  // is writing or could not save stay: then only the details are taken.
  function takeStored(id, hasClaim) {
    var key = conversationKey(id);
    var stored = storedConversation(id, hasClaim);
    var known = findConversation(id);
    if (stored ? stored.id !== id : !known || isBeingAnswered(id) || webui.storage.get(key) !== null) {
      return;
    }
    // Not deleted: it was never stored.
    if (!stored && hasClaim && (unsavedIds.has(id) || known.messages.length === 0)) {
      return;
    }
    if (known && stored) {
      var hasSameMessages = JSON.stringify(cleanConversation(known, true).messages) === JSON.stringify(stored.messages);
      if (hasSameMessages || unsavedIds.has(id) || isBeingAnswered(id)) {
        takeDetails(known, stored);
        if (hasSameMessages) {
          known.updatedMs = stored.updatedMs;
        }
        renderConversationList();
        renderHeader();
        renderBusy();
        renderAttachControls();
        return;
      }
    }
    if (known) {
      data.conversations.splice(data.conversations.indexOf(known), 1);
      known.isDeleted = !stored;
    }
    unsavedIds.delete(id);
    unsavedDetailIds.delete(id);
    noteSave(key, null);
    if (known && stored) {
      keepEdits(known, stored);
    }
    if (stored) {
      data.conversations.push(stored);
    }
    // The message box keeps its text; keepUnownedText finds it a conversation later.
    if (data.openId === id && !stored) {
      data.openId = null;
    }
    expireUndo(id, known);
    renderConversationList();
    if (data.openId === id || (known && !stored && data.openId === null)) {
      renderHeader();
      renderMessages();
    }
    renderAttachControls();
  }

  // Another tab saved or deleted saved instructions, the default, a draft or a conversation.
  function onStorageChange(event) {
    if (event.key && event.key.indexOf(INSTRUCTIONS_KEY_PREFIX) === 0) {
      onInstructionsStorageChange(event.key, event.newValue);
      return;
    }
    if (event.key === DEFAULT_INSTRUCTIONS_KEY) {
      defaultInstructionsId = cleanDefaultId(parseStored(event.newValue));
      applyDefaultInstructions();
      renderInstructionsMenu();
      return;
    }
    if (!isStorageBroken && event.key && event.key.indexOf(DRAFT_KEY_PREFIX) === 0) {
      onDraftStorageChange(event.key.slice(DRAFT_KEY_PREFIX.length), event.oldValue, event.newValue);
      return;
    }
    // The event can be older than what is stored now, so its own value is not used.
    if (!isStorageBroken && event.key && event.key.indexOf(CONVERSATION_KEY_PREFIX) === 0) {
      takeStored(event.key.slice(CONVERSATION_KEY_PREFIX.length), false);
    }
  }

  // ---------------------------------------------------------------- one tab at a time changes the messages

  // Without navigator.locks: asks the other tabs, and is refused when one holds the conversation or
  // is claiming it with a lower tab id. Resolves true when none answered.
  function askOtherTabs(id, claim) {
    if (!claimChannel) {
      return Promise.resolve(true);
    }
    claimChannel.postMessage({ kind: 'ask', id: id, tabId: tabId });
    return new Promise(function (resolve) {
      window.setTimeout(function () {
        claim.isHeld = !claim.isLost;
        resolve(claim.isHeld);
      }, CLAIM_ANSWER_MS);
    });
  }

  function onClaimMessage(event) {
    var message = event.data;
    var claim = ownClaims.get(message.id);
    if (!claim) {
      return;
    }
    if (message.kind === 'ask' && (claim.isHeld || tabId < message.tabId)) {
      claimChannel.postMessage({ kind: 'taken', id: message.id, toTabId: message.tabId });
    } else if (message.kind === 'ask' || message.toTabId === tabId) {
      claim.isLost = !claim.isHeld;
    }
  }

  // Claims a conversation: the function that releases it, or null when another tab has it.
  // An earlier claim of this tab is waited for. A closed tab loses its claims.
  async function claimConversation(id) {
    while (ownClaims.has(id)) {
      await ownClaims.get(id).ended;
    }
    var claim = { isHeld: false, isLost: false, ended: null };
    ownClaims.set(id, claim);
    return new Promise(function (resolve) {
      function answer(isGranted) {
        return isGranted ? new Promise(resolve) : resolve(null);
      }
      var asked = window.navigator.locks
        ? window.navigator.locks.request(CLAIM_NAME_PREFIX + id, { ifAvailable: true }, answer).catch(function () {
          // Refused where the browser blocks site data; then the tabs share no chats either.
          return answer(true);
        })
        : askOtherTabs(id, claim).then(answer);
      claim.ended = asked.then(function () {
        ownClaims.delete(id);
      });
    });
  }

  function showTaken() {
    showScreenError(TAKEN_TITLE, TAKEN_ADVICE);
  }

  // showTaken after a wait: "This chat" would be wrong when another one is open or is being answered
  // here (the error then waits for that reply), so notDoneText says what did not happen.
  function showTakenLater(id, notDoneText) {
    if (id === data.openId && !activeRequest) {
      showTaken();
    } else {
      showScreenError(notDoneText, 'The chat is being answered in another tab. ' + TAKEN_ADVICE);
    }
  }

  // A refusal does not stay after a later change went through, or above another chat.
  function clearTaken() {
    if (!activeRequest && screenError && (screenError.title === TAKEN_TITLE || screenError.title === CHANGED_TITLE)) {
      screenError = null;
      renderScreenError();
    }
  }

  function showChangedElsewhere() {
    showScreenError(CHANGED_TITLE, 'Nothing was sent or changed here. Look at the chat, then try again.');
  }

  // Whether a change of messages has to wait: for a reply of this tab, or for another change's question or claim.
  function isBusy() {
    return activeRequest !== null || isChangePending;
  }

  // While it is pending, Send is off and the other actions do nothing (isBusy).
  function setChangePending(isPending) {
    isChangePending = isPending;
    webui.setDisabledReason(sendButton, CHANGE_DISABLED_KEY, isPending);
  }

  // Claims the open conversation, takes its stored version and awaits change(conversation): false when what
  // it needs is gone, null when it changed nothing and said why. Resolves false when nothing was changed.
  async function changeOpenConversation(change) {
    var id = data.openId;
    setChangePending(true);
    var release = await claimConversation(id);
    setChangePending(false);
    if (!release) {
      showTaken();
      return false;
    }
    try {
      clearTaken();
      takeStored(id, true);
      var conversation = findConversation(id);
      // The user opened another chat meanwhile: nothing to say.
      if (conversation && data.openId !== id) {
        return false;
      }
      var result = conversation ? await change(conversation) : false;
      if (result === false) {
        showChangedElsewhere();
      }
      return result !== false && result !== null;
    } finally {
      release();
    }
  }

  // Runs change() for a conversation when an upload or a request has ended; a reply of this tab has
  // the claim already. Resolves false when another tab has it.
  async function changeLater(id, change) {
    var release = isBeingAnswered(id) ? function () {} : await claimConversation(id);
    if (!release) {
      return false;
    }
    try {
      takeStored(id, true);
      change();
      return true;
    } finally {
      release();
    }
  }

  // ---------------------------------------------------------------- saved instructions

  // The stored instructions of key made safe to show, or null when they are not usable.
  function cleanInstructions(raw, key) {
    if (!raw || typeof raw !== 'object' || typeof raw.id !== 'string' || !raw.id ||
        INSTRUCTIONS_KEY_PREFIX + raw.id !== key || typeof raw.name !== 'string' ||
        typeof raw.text !== 'string' || !raw.text.trim() || !isFiniteNumber(raw.updatedMs)) {
      return null;
    }
    var name = cutInstructionsName(raw.name);
    return name ? { id: raw.id, name: name, text: raw.text, updatedMs: raw.updatedMs } : null;
  }

  function cutInstructionsName(name) {
    return name.trim().slice(0, INSTRUCTIONS_NAME_MAX_LENGTH).trim();
  }

  function findInstructions(id) {
    return savedInstructions.filter(function (item) {
      return item.id === id;
    })[0] || null;
  }

  function findInstructionsByName(name) {
    return savedInstructions.filter(function (item) {
      return item.name.toLowerCase() === name.toLowerCase();
    })[0] || null;
  }

  function findInstructionsByText(text) {
    return savedInstructions.filter(function (item) {
      return item.text === text;
    });
  }

  // Puts item (null: none) in the place of the listed one with that id.
  function setListedInstructions(id, item) {
    savedInstructions = savedInstructions.filter(function (other) {
      return other.id !== id;
    }).concat(item || []).sort(function (itemA, itemB) {
      return itemA.name.localeCompare(itemB.name);
    });
  }

  // Storage that cannot be read gives an empty list; loadStored reports it for the chats.
  function loadInstructions() {
    try {
      storedKeys(INSTRUCTIONS_KEY_PREFIX).forEach(function (key) {
        var item = cleanInstructions(readStored(key), key);
        if (item) {
          setListedInstructions(item.id, item);
        }
      });
      defaultInstructionsId = cleanDefaultId(readStored(DEFAULT_INSTRUCTIONS_KEY));
    } catch (storageError) {
      savedInstructions = [];
    }
  }

  function cleanDefaultId(raw) {
    return typeof raw === 'string' ? raw : '';
  }

  // The text new chats start with; '' without a default.
  function defaultInstructionsText() {
    var item = findInstructions(defaultInstructionsId);
    return item ? item.text : '';
  }

  // Makes id the default ('' for none); the error the browser gave, or null.
  function storeDefaultInstructions(id) {
    var storageError = null;
    if (id) {
      storageError = tryStoreMakingRoom(DEFAULT_INSTRUCTIONS_KEY, id, null);
    } else {
      try {
        window.localStorage.removeItem(DEFAULT_INSTRUCTIONS_KEY);
      } catch (removeError) {
        storageError = removeError;
      }
    }
    if (!storageError) {
      defaultInstructionsId = id;
    }
    return storageError;
  }

  // Gives an empty open chat, or the box without one, the default. The caller renders the menu.
  function applyDefaultInstructions() {
    var conversation = openConversation();
    if (conversation && !isEmptyConversation(conversation)) {
      return;
    }
    var text = defaultInstructionsText();
    if (conversation) {
      // Another tab may have filled the conversation: its storage event can still be on the way.
      var stored = storedConversation(conversation.id, false);
      if (stored && hasContent(stored, webui.storage.get(DRAFT_KEY_PREFIX + conversation.id))) {
        return;
      }
      conversation.systemPrompt = text;
      conversation.hasDefaultInstructions = true;
      storeDetails(conversation, ['systemPrompt', 'hasDefaultInstructions']);
    }
    instructionsBox.value = text;
    lastPutInstructionsIds[data.openId] = defaultInstructionsId;
    matchedBox = '';
  }

  // Saves item and lists it; the error the browser gave, or null.
  function storeInstructions(item) {
    var storageError = tryStoreMakingRoom(INSTRUCTIONS_KEY_PREFIX + item.id, item, null);
    if (!storageError) {
      setListedInstructions(item.id, item);
    }
    return storageError;
  }

  function onInstructionsStorageChange(key, storedText) {
    var item = cleanInstructions(parseStored(storedText), key);
    var id = key.slice(INSTRUCTIONS_KEY_PREFIX.length);
    setListedInstructions(id, item);
    if (id === defaultInstructionsId) {
      applyDefaultInstructions();
    }
    if (item && item.text === instructionsBox.value) {
      matchedBox = '';
    }
    renderInstructionsMenu();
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
      systemPrompt: defaultInstructionsText(),
      hasDefaultInstructions: true,
      createdMs: Date.now(),
      updatedMs: Date.now(),
      messages: []
    };
    data.conversations.push(conversation);
    data.openId = conversation.id;
    saveOpenId();
    return conversation;
  }

  // Only a pinned conversation has the field.
  function setPinned(conversation, isPinned) {
    if (isPinned) {
      conversation.isPinned = true;
    } else {
      delete conversation.isPinned;
    }
  }

  // The first question the model still reads; '' for all. An id that is not among the messages also
  // means all, so the line comes back with Undo after an edit above it.
  function setReadFrom(conversation, messageId) {
    if (messageId) {
      conversation.readFromMessageId = messageId;
    } else {
      delete conversation.readFromMessageId;
    }
  }

  // The position of the first message the model still reads.
  function readFromPos(conversation) {
    return Math.max(0, conversation.messages.findIndex(function (message) {
      return message.role === 'user' && message.id === conversation.readFromMessageId;
    }));
  }

  // Stored answer fields made safe to show, with the names as typed.
  function cleanAnswerFields(rawFields) {
    return (Array.isArray(rawFields) ? rawFields : []).filter(function (rawField) {
      return rawField && typeof rawField === 'object';
    }).slice(0, ANSWER_FIELDS_MAX).map(function (rawField) {
      return {
        name: typeof rawField.name === 'string' ? rawField.name : '',
        type: hasOwn(ANSWER_FIELD_TYPES, rawField.type) ? rawField.type : 'text',
        required: rawField.required !== false
      };
    });
  }

  // A free-text conversation has no answerFormat. The choices and the fields stay with any format.
  function setAnswerFormat(conversation, format, choicesText, rawFields) {
    if (hasOwn(ANSWER_FORMATS, format)) {
      conversation.answerFormat = format;
    } else {
      delete conversation.answerFormat;
    }
    if (typeof choicesText === 'string' && choicesText) {
      conversation.answerChoices = choicesText;
    } else {
      delete conversation.answerChoices;
    }
    var fields = cleanAnswerFields(rawFields);
    if (fields.length > 0) {
      conversation.answerFields = fields;
    } else {
      delete conversation.answerFields;
    }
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
    return !hasContent(conversation, drafts[conversation.id]);
  }

  // Instructions count only when the user gave them to this conversation.
  function hasContent(conversation, draft) {
    return conversation.messages.length > 0 ||
      Boolean((conversation.systemPrompt && !conversation.hasDefaultInstructions) || conversation.answerFormat || draft);
  }

  // Whether a reload keeps the conversation: it has content or a title the user chose, or is pinned.
  function isWorthKeeping(conversation, draft) {
    return conversation.isTitleSet || conversation.isPinned === true || hasContent(conversation, draft);
  }

  // Keeps text as the unsent text of a conversation ('' removes it). The browser may
  // refuse the write; the draft then lasts until the page is left.
  function setDraft(id, text) {
    if (text.trim()) {
      drafts[id] = text;
      webui.storage.set(DRAFT_KEY_PREFIX + id, text);
      return;
    }
    delete drafts[id];
    try {
      window.localStorage.removeItem(DRAFT_KEY_PREFIX + id);
    } catch (storageError) {
      // Nothing was stored.
    }
  }

  // Saves the message box as the open conversation's draft, and stores a conversation
  // without messages that is not stored yet, so a reload finds the draft.
  function saveDraft() {
    var conversation = openConversation();
    if (!conversation) {
      if (!input.value.trim()) {
        return;
      }
      conversation = createConversation();
      renderConversationList();
    }
    var key = conversationKey(conversation.id);
    setDraft(conversation.id, input.value);
    if (conversation.messages.length === 0 && drafts[conversation.id] && webui.storage.get(key) === null) {
      tryStore(key, conversation);
      saveOpenId();
    }
  }

  // Puts the open conversation's draft in the message box.
  function showDraft() {
    input.value = drafts[data.openId] || '';
    fitInput();
    updateSendBlocked();
  }

  // Whether the title and the message texts (reasoning left out) together hold every word.
  function matchesSearch(conversation, words) {
    return words.length === 0 || webui.matchesWords([conversationTitle(conversation)].concat(
      conversation.messages.map(answerText)).join('\n').toLowerCase(), words);
  }

  // The first message with the most different words of the search, or null when none has one.
  function foundMessage(conversation, words) {
    var found = null;
    var foundCount = 0;
    conversation.messages.forEach(function (message) {
      var text = answerText(message).toLowerCase();
      var wordCount = words.filter(function (word, wordPos) {
        return words.indexOf(word) === wordPos && text.indexOf(word) >= 0;
      }).length;
      if (wordCount > foundCount) {
        found = message;
        foundCount = wordCount;
      }
    });
    return found;
  }

  // Fills element with the part of text around its first match, every match in a <mark>.
  function fillExcerpt(element, text, words) {
    var shown = text.replace(/\s+/g, ' ').trim();
    var lowerText = shown.toLowerCase();
    if (lowerText.length !== shown.length) {
      shown = lowerText;          // positions in lowerText must fit the shown text
    }
    var firstPos = Math.min.apply(null, words.map(function (word) {
      return lowerText.indexOf(word);
    }).filter(function (pos) {
      return pos >= 0;
    }));
    var startPos = Math.max(0, firstPos - EXCERPT_LEAD_CHARS);
    if (startPos > 0) {
      var spacePos = shown.indexOf(' ', startPos - 1);
      startPos = spacePos >= 0 && spacePos < firstPos ? spacePos + 1 : startPos;
    }
    var endPos = Math.min(shown.length, startPos + EXCERPT_MAX_CHARS);
    // Never half of a character of two code units, such as an emoji.
    startPos += /[\uDC00-\uDFFF]/.test(shown.charAt(startPos)) ? 1 : 0;
    endPos -= /[\uDC00-\uDFFF]/.test(shown.charAt(endPos)) ? 1 : 0;

    var matches = [];
    words.forEach(function (word) {
      for (var pos = lowerText.indexOf(word, startPos); pos >= 0 && pos < endPos; pos = lowerText.indexOf(word, pos + 1)) {
        matches.push({ start: pos, end: Math.min(endPos, pos + word.length) });
      }
    });
    matches.sort(function (matchA, matchB) {
      return matchA.start - matchB.start;
    });
    element.textContent = startPos > 0 ? '…' : '';
    var writtenPos = startPos;
    matches.forEach(function (match, matchPos) {
      var next = matches[matchPos + 1];
      if (next && next.start <= match.end) {
        next.start = match.start;
        next.end = Math.max(next.end, match.end);
        return;
      }
      var mark = document.createElement('mark');
      mark.textContent = shown.slice(match.start, match.end);
      element.append(shown.slice(writtenPos, match.start), mark);
      writtenPos = match.end;
    });
    element.append(shown.slice(writtenPos, endPos) + (endPos < shown.length ? '…' : ''));
  }

  function searchStatusText(shownCount, totalCount) {
    if (shownCount === 0) {
      return 'No conversation contains all these words.';
    }
    return shownCount + ' of ' + totalCount + (totalCount === 1 ? ' conversation' : ' conversations');
  }

  // Midnight at the start of the day dayCount days ago, on the user's clock.
  function dayStartMs(dayCount) {
    var now = new Date();
    return new Date(now.getFullYear(), now.getMonth(), now.getDate() - dayCount).getTime();
  }

  // The groups of the list from top to bottom; a conversation belongs to the first that takes it.
  function conversationGroups() {
    function usedSince(startMs) {
      return function (conversation) {
        return conversation.updatedMs >= startMs;
      };
    }
    return [
      { key: 'pinned', heading: 'Pinned', takes: function (conversation) { return conversation.isPinned === true; } },
      { key: 'today', heading: 'Today', takes: usedSince(dayStartMs(0)) },
      { key: 'yesterday', heading: 'Yesterday', takes: usedSince(dayStartMs(1)) },
      { key: 'week', heading: 'Previous 7 days', takes: usedSince(dayStartMs(7)) },
      { key: 'older', heading: 'Older', takes: function () { return true; } }
    ];
  }

  function conversationRow(conversation, words) {
    var row = webui.cloneTemplate('tpl-conversation-row');
    row.setAttribute('data-conversation-id', conversation.id);
    webui.fillFields(row, { title: conversationTitle(conversation) });
    var usedTime = localIsoTime(conversation.updatedMs);
    row.querySelector('[data-action="open"]').title = 'Last used ' + usedTime.slice(0, 10) + ' at ' + usedTime.slice(11, 16);
    if (conversation.isPinned) {
      var pinButton = row.querySelector('[data-action="pin"]');
      pinButton.setAttribute('aria-label', 'Unpin conversation');
      pinButton.title = 'Unpin';
    }
    if (conversation.id === data.openId) {
      row.setAttribute('aria-current', 'true');
    }
    if (isSelecting) {
      var label = webui.cloneTemplate('tpl-row-select');
      var checkbox = label.firstElementChild;
      checkbox.checked = selectedIds[conversation.id] === true;
      checkbox.disabled = isBeingAnswered(conversation.id);
      checkbox.setAttribute('aria-label', 'Select ' + conversationTitle(conversation) +
        (checkbox.disabled ? ', an answer is being written' : ''));
      row.prepend(label);
    }
    var found = foundMessage(conversation, words);
    if (found) {
      var excerpt = webui.field(row, 'excerpt');
      fillExcerpt(excerpt, answerText(found), words);
      excerpt.hidden = false;
    }
    return row;
  }

  function findConversationRow(id) {
    return Array.prototype.filter.call(conversationList.querySelectorAll('[data-conversation-id]'), function (row) {
      return row.getAttribute('data-conversation-id') === id;
    })[0] || null;
  }

  // Focuses a button of a new row, if the row is listed. The open button comes first:
  // the others may show only while the row has the focus.
  function focusConversationRow(id, action) {
    var row = findConversationRow(id);
    if (row) {
      row.querySelector('[data-action="open"]').focus({ preventScroll: true });
      row.querySelector('[data-action="' + action + '"]').focus({ preventScroll: true });
    }
  }

  function renderConversationList() {
    renderBackupControls();
    if (renamingId !== null) {
      return;
    }
    var totalCount = data.conversations.length;
    byId('chat-search-group').hidden = totalCount === 0;
    if (totalCount === 0) {
      search.value = '';
      isSelecting = false;
    }
    dropLostTicks();
    selectButton.hidden = isSelecting || (totalCount < 2 && document.activeElement !== selectButton);
    var words = webui.searchWords(search.value);
    var shown = data.conversations.filter(function (conversation) {
      return matchesSearch(conversation, words);
    });
    webui.setTextIfChanged(byId('chat-search-status'),
      words.length > 0 ? searchStatusText(shown.length, totalCount) : '');
    var focused = conversationList.contains(document.activeElement) ? document.activeElement : null;
    var focusedRow = focused && focused.closest('[data-conversation-id]');
    listedDayMs = dayStartMs(0);
    conversationList.textContent = '';
    shown.sort(function (conversationA, conversationB) {
      return conversationB.updatedMs - conversationA.updatedMs;
    });
    conversationGroups().forEach(function (group) {
      var members = shown.filter(group.takes);
      if (members.length === 0) {
        return;
      }
      shown = shown.filter(function (conversation) {
        return members.indexOf(conversation) < 0;
      });
      var elements = webui.cloneTemplateElements('tpl-conversation-group');
      var heading = elements[0];
      var list = elements[1];
      heading.id = 'chat-conversation-group-' + group.key;
      heading.textContent = group.heading;
      list.setAttribute('aria-labelledby', heading.id);
      members.forEach(function (conversation) {
        list.appendChild(conversationRow(conversation, words));
      });
      conversationList.append(heading, list);
    });
    if (focusedRow) {
      // The name box has no action: after a rename the focus goes to Rename.
      focusConversationRow(focusedRow.getAttribute('data-conversation-id'), focused.getAttribute('data-action') || 'rename');
    }
    renderSelectionBar();
  }

  // "Today" is another day after midnight.
  function renderListOfNewDay() {
    if (!document.hidden && listedDayMs !== dayStartMs(0)) {
      renderConversationList();
    }
  }

  // Text left in the message box after another tab deleted its conversation gets a new one.
  function keepUnownedText() {
    if (!openConversation()) {
      saveDraft();
    }
  }

  // Puts the top of a message of the open conversation at the top of the view, outlined for a moment.
  function showFoundMessage(message) {
    var element = messageElements[message.id];
    if (!element) {
      return;
    }
    scroller.scrollTop += element.getBoundingClientRect().top - scroller.getBoundingClientRect().top -
      parseFloat(window.getComputedStyle(scroller).paddingTop);
    element.classList.add('is-found');
    window.setTimeout(function () {
      element.classList.remove('is-found');
    }, FOUND_OUTLINE_MS);
    element.setAttribute('tabindex', '-1');
    element.focus({ preventScroll: true });
  }

  // Opens a conversation at its end, or at message, one of its messages.
  function selectConversation(id, message) {
    if (id !== data.openId) {
      keepUnownedText();
      dropPendingAttachments();
      data.openId = id;
      showDraft();
      clearTaken();
    }
    saveOpenId();
    isStuckToEnd = !message;
    renderAll();
    var sidebarElement = byId('chat-sidebar');
    if (message) {
      // On a phone after the list closed: Bootstrap then gives the focus to the button that opened it.
      if (sidebarElement.classList.contains('show') || sidebarElement.classList.contains('showing')) {
        sidebarElement.addEventListener('hidden.bs.offcanvas', function () {
          showFoundMessage(message);
        }, { once: true });
      } else {
        showFoundMessage(message);
      }
    }
    var sidebar = window.bootstrap && window.bootstrap.Offcanvas.getInstance(sidebarElement);
    if (sidebar) {
      sidebar.hide();
    }
  }

  function startNewConversation() {
    search.value = '';
    keepUnownedText();
    var current = openConversation();
    if (!current || !isEmptyConversation(current)) {
      dropPendingAttachments();
      createConversation();
      showDraft();
    } else {
      applyDefaultInstructions();
    }
    selectConversation(data.openId);
    input.focus();
  }

  // Opens a new chat for another screen, then calls onStarted() and shows Chat; asks first when that
  // removes unsent files. Sends nothing.
  function startFromOtherScreen(onStarted) {
    if (isStorageBroken) {
      webui.openScreen('chat', function () {});
      return;
    }
    var hasUnsentFiles = pendingAttachments.length > 0 || waitingFileCount > 0;
    (hasUnsentFiles ? webui.confirm({
      title: 'Start a new chat?',
      text: 'The files not yet sent in the open chat are removed.',
      acceptLabel: 'Start new chat',
      cancelLabel: 'Cancel'
    }) : Promise.resolve(true)).then(function (isAccepted) {
      if (!isAccepted) {
        return;
      }
      // Always: startNewConversation keeps the files of a chat that is otherwise empty.
      dropPendingAttachments();
      if (!activeRequest) {
        settleScreenState();
      }
      startNewConversation();
      onStarted();
      webui.openScreen('chat', function () {
        input.focus();
        input.setSelectionRange(input.value.length, input.value.length);
        input.scrollTop = input.scrollHeight;
      });
    });
  }

  function startWithText(text) {
    startFromOtherScreen(function () {
      input.value = text + '\n\n';
      onInputChange();
    });
  }

  // Puts the picture of the server at url in a new chat, once the page knows what the model reads.
  function startWithPicture(url, name) {
    startFromOtherScreen(function () {
      var switchCount = conversationSwitchCount;
      waitingFileCount++;
      showAttachError('');
      renderAttachControls();
      webui.fileChoice.fetchFile(url, name).then(function (file) {
        // After the fetch: the user may have chosen another model during it.
        return (switchCount === conversationSwitchCount ? waitForDefaults() : Promise.resolve()).then(function () {
          waitingFileCount--;
          addFiles([file], switchCount);
        });
      }, function () {
        waitingFileCount--;
        renderAttachControls();
        if (switchCount === conversationSwitchCount) {
          showAttachError('This picture could not be read.');
        }
      });
    });
  }

  // Puts the text of a Word or text file chosen on Home in a new chat.
  function startWithDocument(file) {
    startFromOtherScreen(function () {
      addFiles([file]);
    });
  }

  webui.chatScreen = { startWithText: startWithText, startWithPicture: startWithPicture };
  webui.fileTargets.chat = {
    busyText: function () { return ''; },
    choose: startWithDocument
  };

  // Pinning is no use of the conversation: its time stays.
  function togglePinned(conversation) {
    var wasPinned = conversation.isPinned === true;
    setPinned(conversation, !wasPinned);
    if (!saveDetails(conversation, ['isPinned'])) {
      setPinned(conversation, wasPinned);
      unsavedDetailIds.delete(conversation.id);
      return;
    }
    renderConversationList();
    var row = findConversationRow(conversation.id);
    if (row) {
      row.scrollIntoView({ block: 'nearest' });
    }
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
      saveDetails(conversation, ['title', 'isTitleSet']);
    }
    renderConversationList();
    renderHeader();
  }

  // Whether this tab is writing a reply into the conversation.
  function isBeingAnswered(id) {
    return activeRequest !== null && activeRequest.conversation.id === id;
  }

  function deletionQuestion(conversations) {
    if (conversations.length === 1) {
      return {
        title: 'Delete this conversation?',
        text: '"' + conversationTitle(conversations[0]) + '" and all its messages are removed from this browser.',
        acceptLabel: 'Delete'
      };
    }
    var hiddenCount = hiddenCountOf(conversations);
    var pinnedCount = conversations.filter(function (conversation) {
      return conversation.isPinned === true;
    }).length;
    return {
      title: 'Delete ' + conversations.length + ' conversations?',
      text: 'They and all their messages are removed from this browser.' +
        (hiddenCount > 0 ? ' ' + hiddenCount + (hiddenCount === 1 ? ' is' : ' are') + ' not shown now.' : '') +
        (pinnedCount > 0 ? ' ' + pinnedCount + (pinnedCount === 1 ? ' is' : ' are') + ' pinned.' : ''),
      acceptLabel: 'Delete',
      cancelLabel: 'Cancel'
    };
  }

  // Callers return while isAskingToDelete: Enter pressed twice on Delete comes
  // back before the dialog has the focus.
  async function askToDelete(conversations) {
    isAskingToDelete = true;
    var isAccepted = await webui.confirm(deletionQuestion(conversations));
    isAskingToDelete = false;
    return isAccepted;
  }

  // Deletes the conversations of these ids and returns their count, without those gone or being answered.
  // By id: another tab may have replaced one while the question was open.
  function removeConversations(ids) {
    var removed = data.conversations.filter(function (conversation) {
      return ids.indexOf(conversation.id) >= 0 && !isBeingAnswered(conversation.id);
    });
    if (removed.length === 0) {
      return 0;
    }
    var isOpenRemoved = removed.indexOf(openConversation()) >= 0;
    // All leave the list and the storage before the uploads: removed ones may share an upload.
    data.conversations = data.conversations.filter(function (conversation) {
      return removed.indexOf(conversation) < 0;
    });
    removed.forEach(function (conversation) {
      conversation.isDeleted = true;
      window.localStorage.removeItem(conversationKey(conversation.id));
      setDraft(conversation.id, '');
      unsavedIds.delete(conversation.id);
      unsavedDetailIds.delete(conversation.id);
      noteSave(conversationKey(conversation.id), null);
    });
    removed.forEach(function (conversation) {
      deleteUploadsOf(conversation.messages);
      expireUndo(conversation.id);
    });
    if (isOpenRemoved) {
      dropPendingAttachments();
      var newest = data.conversations.slice().sort(function (conversationA, conversationB) {
        return conversationB.updatedMs - conversationA.updatedMs;
      })[0];
      data.openId = newest ? newest.id : null;
      saveOpenId();
      showDraft();
    }
    renderAll();
    return removed.length;
  }

  // Deletes these conversations except those another tab has: {deletedCount, takenCount}.
  async function claimAndRemove(ids) {
    setChangePending(true);
    var claims = await Promise.all(ids.filter(function (id) {
      return !isBeingAnswered(id);
    }).map(async function (id) {
      return { id: id, release: await claimConversation(id) };
    }));
    setChangePending(false);
    var held = claims.filter(function (claim) {
      return claim.release !== null;
    });
    try {
      clearTaken();
      // The stored version names the uploads to delete.
      held.forEach(function (claim) {
        takeStored(claim.id, true);
      });
      return {
        deletedCount: removeConversations(held.map(function (claim) {
          return claim.id;
        })),
        takenCount: claims.length - held.length
      };
    } finally {
      held.forEach(function (claim) {
        claim.release();
      });
    }
  }

  async function deleteConversation(conversation) {
    if (isAskingToDelete || isChangePending) {
      return;
    }
    if (isBeingAnswered(conversation.id)) {
      webui.announce('Wait until the answer is finished, or press Stop, then delete the conversation.');
      return;
    }
    if (!await askToDelete([conversation])) {
      return;
    }
    var result = await claimAndRemove([conversation.id]);
    if (result.takenCount > 0) {
      showTakenLater(conversation.id, '1 chat was not deleted.');
    } else if (result.deletedCount === 0) {
      webui.announce('Nothing was deleted.');
    }
  }

  // ---------------------------------------------------------------- several conversations of the list

  function selectedConversations() {
    return data.conversations.filter(function (conversation) {
      return selectedIds[conversation.id] === true;
    });
  }

  function hiddenCountOf(conversations) {
    return conversations.filter(function (conversation) {
      return !findConversationRow(conversation.id);
    }).length;
  }

  // Drops the ticks of conversations that are gone or being answered.
  function dropLostTicks() {
    var selected = selectedConversations();
    selectedIds = {};
    selected.forEach(function (conversation) {
      if (!isBeingAnswered(conversation.id)) {
        selectedIds[conversation.id] = true;
      }
    });
  }

  function renderSelectionBar() {
    var hadFocus = selectionBar.contains(document.activeElement);
    var selected = selectedConversations();
    selectionBar.hidden = !isSelecting;
    webui.setTextIfChanged(webui.field(selectionBar, 'status'),
      isSelecting ? webui.taskScreen.selectionCountText(selected.length, hiddenCountOf(selected)) : '');
    deleteSelectedButton.disabled = selected.length === 0;
    if (hadFocus) {
      focusSelection(document.activeElement);
    }
  }

  // Focuses button of the bar, or what stands in for it: "Select all shown" when it is
  // disabled; without the bar Select, or New chat when Select is hidden.
  function focusSelection(button) {
    if (!isSelecting) {
      (selectButton.hidden ? byId('chat-new-conversation') : selectButton).focus();
    } else {
      (button.disabled ? selectAllButton : button).focus();
    }
  }

  function setSelecting(isOn) {
    isSelecting = isOn;
    selectedIds = {};
    renderConversationList();
    focusSelection(selectAllButton);
  }

  async function deleteSelected() {
    if (isAskingToDelete || isChangePending) {
      return;
    }
    var selected = selectedConversations();
    if (await askToDelete(selected)) {
      var result = await claimAndRemove(selected.map(function (conversation) {
        return conversation.id;
      }));
      if (result.takenCount > 0) {
        showScreenError(chatsText(result.takenCount) + (result.takenCount === 1 ? ' was' : ' were') + ' not deleted.',
          (result.takenCount === 1 ? 'It is' : 'They are') + ' being answered in another tab. ' + TAKEN_ADVICE);
      }
      if (result.deletedCount > 0) {
        setSelecting(false);
        webui.announce(result.deletedCount + ' deleted.');
        return;
      }
      webui.announce('Nothing was deleted.');
    }
    focusSelection(deleteSelectedButton);
  }

  // The ticks are not stored.
  function wireSelection() {
    selectionBar.querySelector('[data-action="save-selected"]').remove();
    selectionBar.setAttribute('aria-label', 'Selected conversations');
    byId('chat-search-group').after(selectionBar);
    selectButton.addEventListener('click', function () {
      setSelecting(true);
    });
    selectAllButton.addEventListener('click', function () {
      conversationList.querySelectorAll('[data-action="select"]:not(:disabled)').forEach(function (checkbox) {
        checkbox.checked = true;
        selectedIds[checkbox.closest('[data-conversation-id]').getAttribute('data-conversation-id')] = true;
      });
      renderSelectionBar();
    });
    deleteSelectedButton.addEventListener('click', deleteSelected);
    selectionBar.querySelector('[data-action="end-selection"]').addEventListener('click', function () {
      setSelecting(false);
    });
    conversationList.addEventListener('change', function (event) {
      if (event.target.matches('[data-action="select"]')) {
        var id = event.target.closest('[data-conversation-id]').getAttribute('data-conversation-id');
        if (event.target.checked) {
          selectedIds[id] = true;
        } else {
          delete selectedIds[id];
        }
        renderSelectionBar();
      }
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

  // Where the last line that holds only mark has it, or -1.
  function lastMarkLinePos(text, mark) {
    var lineEnd = text.length;
    while (lineEnd >= 0) {
      var lineStart = lineEnd > 0 ? text.lastIndexOf('\n', lineEnd - 1) + 1 : 0;
      var line = text.slice(lineStart, lineEnd);
      if (line.trim() === mark) {
        return lineStart + line.indexOf(mark);
      }
      lineEnd = lineStart - 1;
    }
    return -1;
  }

  // Where the end mark that closes the reasoning starts, or -1. In an ended reply, a code block
  // left open in the reasoning does not hide it; an unfinished one needs the mark alone on its line.
  function reasoningClosePos(message, endMark) {
    var text = message.text;
    var closePos = reasoningEndPos(text, endMark);
    if (closePos >= 0 || message.state === 'streaming' || !message.isReasoningOpen && !/^\s*<think>/.test(text)) {
      return closePos;
    }
    return message.state === 'done' && !message.cutOff ? text.lastIndexOf(endMark) : lastMarkLinePos(text, endMark);
  }

  // {reasoning, answer} of a reply; the first close outside a code block ends the reasoning.
  // isReasoningOpen: the prompt opened <think>, so a text without a close has no answer yet.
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
    var closePos = reasoningClosePos(message, marks.end);
    if (closePos >= reasoningStart) {
      return {
        reasoning: text.slice(reasoningStart, closePos).trim(),
        answer: text.slice(closePos + marks.end.length).replace(/^\s+/, '')
      };
    }
    if (leading || message.isReasoningOpen) {
      return { reasoning: withoutPartialMark(text.slice(reasoningStart), marks.end).trim(), answer: '' };
    }
    return { reasoning: '', answer: text };
  }

  function answerText(message) {
    return message.role === 'user' ? message.text : splitReasoning(message).answer;
  }

  // The answer as Markdown: JSON in a code block, a choice shown character by character.
  function answerAsMarkdown(message) {
    var text = answerText(message);
    if ((message.answerFormat === 'json' || message.answerFormat === 'fields') && text) {
      return '```json\n' + text + '\n```';
    }
    return message.answerFormat === 'choices' ? text.replace(/[!-/:-@[-`{-~]/g, '\\$&') : text;
  }

  // The notice of an answer that a length limit ended, or ''. hasButton: "Go on without the oldest messages" shows.
  function cutOffText(message, hasButton) {
    if (message.cutOff === 'answer') {
      return 'Cut off at the longest answer (' + tokensText(message.cutOffLimit) + ').';
    }
    if (message.cutOff === 'context') {
      return CUT_OFF_CONTEXT_TEXT + (hasButton ? WITHOUT_OLDEST_ADVICE : NEW_CHAT_ADVICE);
    }
    return message.cutOff === 'unknown' ? 'Cut off at a length limit.' : '';
  }

  // True for an answer the model can go on with: free text, stopped or cut off, with answer text to send back.
  function canContinue(message) {
    var isUnfinished = message.state === 'stopped' ||
      message.state === 'done' && (message.cutOff === 'answer' || message.cutOff === 'unknown');
    if (message.role !== 'assistant' || message.answerFormat || !isUnfinished || !answerText(message).trim()) {
      return false;
    }
    // Without its end mark, a Qwen text may be all reasoning, whose opening mark is in the prompt.
    return messageMarks(message) !== THINK_MARKS || reasoningClosePos(message, THINK_MARKS.end) >= 0;
  }

  // ---------------------------------------------------------------- save as a file

  // Plain text as one line of Markdown that shows the same characters.
  function escapeMarkdown(text) {
    return text.replace(/\s+/g, ' ').trim().replace(/[\\`*_~[\]<>#|]/g, '\\$&');
  }

  // Text plus the closing fence its last code block lacks: without it a heading that
  // follows is read as code.
  function withClosedFence(text) {
    var lastToken = window.marked.lexer(text + '\n\n## Heading', { gfm: true }).pop();
    return lastToken.type === 'code' ? text.replace(/\n?$/, '\n' + /`{3,}|~{3,}/.exec(lastToken.raw)[0]) : text;
  }

  function attachmentLine(attachment) {
    var noun = KIND_NOUNS[attachment.kind];
    var name = escapeMarkdown(attachment.name);
    return noun.charAt(0).toUpperCase() + noun.slice(1) + (name ? ': ' + name : '');
  }

  // The Markdown paragraphs of one message, its heading first.
  function messageParagraphs(message) {
    var paragraphs = [message.role === 'user' ? '## You' : '## Answer']
      .concat((message.attachments || []).map(attachmentLine), withClosedFence(answerAsMarkdown(message)));
    if (message.state === 'stopped') {
      paragraphs.push('*This answer was stopped.*');
    } else if (message.state === 'failed') {
      paragraphs.push('*This answer failed: ' + escapeMarkdown(message.error) + '*');
    } else if (message.cutOff) {
      paragraphs.push('*' + cutOffText(message) + '*');
    }
    return paragraphs;
  }

  // "2026-12-23T14:05:00.000Z" for 14:05 on the user's clock.
  function localIsoTime(timeMs) {
    return new Date(timeMs - new Date(timeMs).getTimezoneOffset() * 60000).toISOString();
  }

  function conversationMarkdown(conversation, savedMs) {
    var localTime = localIsoTime(savedMs);
    var paragraphs = ['# ' + escapeMarkdown(conversationTitle(conversation)),
      'Saved on ' + localTime.slice(0, 10) + ' at ' + localTime.slice(11, 16)];
    if (conversation.systemPrompt.trim()) {
      paragraphs.push('## Instructions', withClosedFence(conversation.systemPrompt));
    }
    conversation.messages.forEach(function (message) {
      paragraphs = paragraphs.concat(messageParagraphs(message));
    });
    return paragraphs.filter(Boolean).join('\n\n') + '\n';
  }

  // The title as a file name, without extension, that Windows, macOS and Linux accept.
  function conversationBaseName(conversation) {
    var name = conversationTitle(conversation).replace(FILE_NAME_FORBIDDEN, ' ').replace(/\s+/g, ' ').replace(/^[. ]+/, '');
    name = Array.from(name).slice(0, FILE_NAME_MAX_CODE_POINTS).join('').replace(/[. ]+$/, '');
    return (!name || RESERVED_FILE_NAME.test(name) ? DEFAULT_FILE_NAME : name);
  }

  function conversationFileName(conversation) {
    return conversationBaseName(conversation) + '.md';
  }

  function saveTextFile(text, mimeType, fileName) {
    webui.taskScreen.saveBlob(new window.Blob([text], { type: mimeType + ';charset=utf-8' }), fileName);
  }

  // The browser saves the open conversation as a Markdown file.
  function downloadConversation() {
    var conversation = openConversation();
    if (!conversation || activeRequest) {
      return;
    }
    saveTextFile(conversationMarkdown(conversation, Date.now()), 'text/markdown', conversationFileName(conversation));
    webui.announce('Conversation saved.');
  }

  // ---------------------------------------------------------------- backup of all chats

  function renderBackupControls() {
    var reason = null;
    if (isStorageBroken) {
      reason = 'Reset chat storage first.';
    } else if (activeRequest) {
      reason = 'Wait until the answer is finished, or press Stop.';
    }
    webui.setDisabledReason(byId('chat-backup-save'), DISABLED_KEY, reason || data.conversations.length === 0);
    webui.setDisabledReason(byId('chat-backup-restore'), DISABLED_KEY, reason);
  }

  function showBackupResult(statusText, errorText) {
    webui.setAlertText(byId('chat-backup-status'), statusText);
    webui.setAlertText(byId('chat-backup-error'), errorText);
  }

  function chatsText(count) {
    return count + (count === 1 ? ' chat' : ' chats');
  }

  // A copy without edit state and thumbnails.
  function backupCopy(conversation) {
    var copy = cleanConversation(conversation, false);
    allAttachments(copy).forEach(function (attachment) {
      delete attachment.thumbnail;
    });
    return copy;
  }

  function saveAllChats() {
    var savedMs = Date.now();
    var backup = { format: BACKUP_FORMAT, version: BACKUP_VERSION, saved_ms: savedMs, note: BACKUP_NOTE, conversations: [], drafts: {} };
    data.conversations.forEach(function (conversation) {
      var draft = drafts[conversation.id];
      if (!isWorthKeeping(conversation, draft)) {
        return;
      }
      backup.conversations.push(backupCopy(conversation));
      if (draft) {
        backup.drafts[conversation.id] = draft;
      }
    });
    if (backup.conversations.length === 0) {
      showBackupResult('There is nothing to save yet.', '');
      return;
    }
    saveTextFile(JSON.stringify(backup), 'application/json', 'chats-' + localIsoTime(savedMs).slice(0, 10) + '.json');
    showBackupResult(chatsText(backup.conversations.length) + ' saved to a file.', '');
  }

  // The instructions, answer format and messages as text, equal for two copies of one chat.
  function contentKey(conversation) {
    var copy = backupCopy(conversation);
    copy.messages.forEach(function (message) {
      delete message.id;
    });
    allAttachments(copy).forEach(function (attachment) {
      delete attachment.isGone;
    });
    return JSON.stringify([copy.systemPrompt, copy.answerFormat, copy.answerChoices, copy.answerFields, copy.messages]);
  }

  // {conversation, draft} of a backup's entry made safe to keep, or null when nothing usable is left.
  function cleanBackupChat(raw, rawDrafts) {
    var conversation = cleanConversation(raw, false);
    if (!conversation) {
      return null;
    }
    var draft = rawDrafts && hasOwn(rawDrafts, conversation.id) ? rawDrafts[conversation.id] : '';
    draft = typeof draft === 'string' && draft.trim() ? draft : '';
    conversation.title = conversation.title.slice(0, RENAME_MAX_LENGTH);
    var startPos = readFromPos(conversation);
    conversation.messages.forEach(function (message) {
      message.id = newId('m');
    });
    setReadFrom(conversation, startPos > 0 ? conversation.messages[startPos].id : '');
    return isWorthKeeping(conversation, draft) ? { conversation: conversation, draft: draft } : null;
  }

  // What restoring the backup adds to the chats kept now: {chats, newCount, copyCount, hereCount, unreadableCount}.
  function planRestore(backup) {
    var plan = { chats: [], newCount: 0, copyCount: 0, hereCount: 0, unreadableCount: 0 };
    var usedIds = new window.Set();
    var contents = new window.Set();    // the content of each chat, without and with its draft
    function noteChat(conversation, draft) {
      var content = contentKey(conversation);
      usedIds.add(conversation.id);
      contents.add(content).add(content + draft);
    }
    data.conversations.forEach(function (conversation) {
      noteChat(conversation, drafts[conversation.id] || '');
    });
    backup.conversations.forEach(function (raw) {
      var chat = cleanBackupChat(raw, backup.drafts);
      if (!chat) {
        plan.unreadableCount++;
        return;
      }
      var conversation = chat.conversation;
      var id = conversation.id;
      var isTaken = usedIds.has(id) || webui.storage.get(conversationKey(id)) !== null;
      if (isTaken || !CONVERSATION_ID_PATTERN.test(id) || hasOwn(Object.prototype, id)) {
        if (contents.has(contentKey(conversation) + chat.draft)) {
          plan.hereCount++;
          return;
        }
        conversation.id = newId('c');
      }
      if (isTaken) {
        setPinned(conversation, false);
        conversation.title = copyTitle(conversation);
        conversation.isTitleSet = true;
        plan.copyCount++;
      } else {
        plan.newCount++;
      }
      noteChat(conversation, chat.draft);
      plan.chats.push(chat);
    });
    return plan;
  }

  // The sentences of the confirm dialog; a part that counts nothing is left out.
  function planText(plan) {
    function part(count, singular, plural) {
      return count === 0 ? '' : count + (count === 1 ? singular : plural);
    }
    return [
      part(plan.newCount, ' is new.', ' are new.'),
      part(plan.copyCount, ' differs from chats kept here and is added as a copy.',
        ' differ from chats kept here and are added as copies.'),
      part(plan.hereCount, ' is already here and is skipped.', ' are already here and are skipped.'),
      part(plan.unreadableCount, ' could not be read.', ' could not be read.'),
      'Nothing kept here is changed.'
    ].filter(Boolean).join(' ');
  }

  function showNothingToRestore(plan) {
    if (plan.hereCount === 0) {
      showBackupResult('', plan.unreadableCount === 0 ? 'This file has no chats.' : 'No chat in this file could be read.');
    } else if (plan.unreadableCount > 0) {
      showBackupResult(chatsText(plan.hereCount) + (plan.hereCount === 1 ? ' is' : ' are') + ' already here. ' +
        plan.unreadableCount + ' could not be read.', '');
    } else {
      showBackupResult(plan.hereCount === 1 ? 'The chat in this file is already here.' :
        'All ' + plan.hereCount + ' chats in this file are already here.', '');
    }
  }

  // Keeps one chat of a backup, or nothing of it when the browser refuses the chat or its draft.
  function storeBackupChat(chat) {
    var id = chat.conversation.id;
    var key = conversationKey(id);
    if (tryStore(key, chat.conversation)) {
      return false;
    }
    setDraft(id, chat.draft);
    if (chat.draft && webui.storage.get(DRAFT_KEY_PREFIX + id) !== chat.draft) {
      setDraft(id, '');
      window.localStorage.removeItem(key);
      return false;
    }
    data.conversations.push(chat.conversation);
    return true;
  }

  function storeBackupChats(chats) {
    var restoredCount = chats.filter(storeBackupChat).length;
    search.value = '';
    renderConversationList();
    if (restoredCount === chats.length) {
      showBackupResult(chatsText(restoredCount) + ' restored.', '');
    } else {
      showBackupResult('', 'The browser has no room left: ' + restoredCount + ' of ' + chatsText(chats.length) +
        (restoredCount === 1 || chats.length === 1 ? ' was' : ' were') +
        ' restored. Delete old conversations, then restore the file again.');
    }
  }

  // False after it said why: a reply began while the file was read or the question was open.
  function canRestoreNow() {
    if (activeRequest) {
      showBackupResult('', 'The chats were not restored: an answer is being written. Choose the file again when it is finished.');
    }
    return !activeRequest;
  }

  function showOtherQuestion() {
    showBackupResult('', 'The chats were not restored: another question was open. Choose the file again.');
  }

  // All questions share one dialog, so one press could answer this one and another:
  // it is not asked over an open one, and counts only while the dialog still shows it.
  function restoreBackup(backup) {
    var plan = planRestore(backup);
    if (plan.chats.length === 0) {
      showNothingToRestore(plan);
      return;
    }
    if (document.body.classList.contains('modal-open')) {
      showOtherQuestion();
      return;
    }
    var title = 'Restore ' + chatsText(plan.chats.length) + '?';
    webui.confirm({
      title: title,
      text: planText(plan),
      acceptLabel: 'Restore',
      cancelLabel: 'Cancel'
    }).then(function (isAccepted) {
      if (!isAccepted || !canRestoreNow()) {
        return;
      }
      if (byId('confirm-dialog-title').textContent !== title) {
        showOtherQuestion();
        return;
      }
      // Another tab may have changed the chats meanwhile.
      plan = planRestore(backup);
      if (plan.chats.length === 0) {
        showNothingToRestore(plan);
      } else {
        storeBackupChats(plan.chats);
      }
    });
  }

  function readBackupFile(file) {
    showBackupResult('', '');
    if (file.size > BACKUP_MAX_BYTES) {
      showBackupResult('', 'This file is too large to be a chat backup.');
      return;
    }
    file.text().then(function (text) {
      var backup = parseStored(text);
      if (!backup || backup.format !== BACKUP_FORMAT) {
        showBackupResult('', 'This file is not a chat backup.');
      } else if (backup.version !== BACKUP_VERSION) {
        showBackupResult('', 'This backup was made by another version of this page and cannot be read here.');
      } else if (!Array.isArray(backup.conversations)) {
        showBackupResult('', 'This file is not a chat backup.');
      } else if (canRestoreNow()) {
        restoreBackup(backup);
      }
    }, function () {
      showBackupResult('', 'The browser could not read this file. Choose it again.');
    });
  }

  function wireBackup() {
    var fileInput = byId('chat-backup-file');
    byId('chat-backup-save').addEventListener('click', saveAllChats);
    byId('chat-backup-restore').addEventListener('click', function () {
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      var file = fileInput.files[0];
      // The same file can be chosen again.
      fileInput.value = '';
      if (file) {
        readBackupFile(file);
      }
    });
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

  // A closed pair without attributes and without the same tag inside; the inside skips code spans.
  var FORMAT_PAIR = /^<(sub|sup|b|i|kbd)>((?:`[^`]*`|(?!<\/?\1>)[^`])+)<\/\1>/i;
  // Markdown with single line breaks kept. Raw tags are text, so none hides the words after it.
  var MARKDOWN_OPTIONS = {
    gfm: true,
    breaks: true,
    tokenizer: {
      html: function () {
        return undefined;         // no HTML blocks: the lines become paragraphs
      },
      tag: function (source) {
        var match = this.rules.inline.tag.exec(source);
        if (!match) {
          return undefined;
        }
        if (/^<br\s*\/?>$/i.test(match[0])) {
          return { type: 'br', raw: match[0] };
        }
        // Not "escaped: true": marked appends later, unescaped text to this token.
        return { type: 'text', raw: match[0], text: match[0].replace(/&/g, '&amp;'), escaped: false };
      }
    },
    extensions: [{
      name: 'formatPair',
      level: 'inline',
      tokenizer: function (source) {
        var match = FORMAT_PAIR.exec(source);
        return match ? {
          type: 'formatPair', raw: match[0], tagName: match[1].toLowerCase(), tokens: this.lexer.inlineTokens(match[2])
        } : undefined;
      },
      renderer: function (token) {
        return '<' + token.tagName + '>' + this.parser.parseInline(token.tokens) + '</' + token.tagName + '>';
      }
    }]
  };
  var answerMarkdown = new window.marked.Marked(MARKDOWN_OPTIONS, webui.mathText.markedExtension);
  var answerMarkdownWithoutMath = new window.marked.Marked(MARKDOWN_OPTIONS);

  // A choice is shown character by character: the escaped "(a)" is not the formula "\(a\)".
  function isWithoutMath(message) {
    return message.answerFormat === 'choices';
  }

  // Sanitized HTML of Markdown, each image replaced by its alternative text, each formula in a placeholder.
  // The template is inert: no image is requested.
  function safeHtml(markdownText, withoutMath) {
    var template = document.createElement('template');
    template.innerHTML = (withoutMath ? answerMarkdownWithoutMath : answerMarkdown).parse(markdownText);
    template.content.querySelectorAll('img').forEach(function (image) {
      image.replaceWith(image.alt);
    });
    return window.DOMPurify.sanitize(template.innerHTML, PURIFY_OPTIONS);
  }

  // The visible text of node: one line per block, "1. " before ordered items, a table row's cells joined.
  function plainText(node) {
    var lines = [''];
    var itemMark = '';            // written before the next text

    function endLine() {
      if (lines[lines.length - 1].trim()) {
        lines.push('');
      }
    }

    function addText(text) {
      var linePos = lines.length - 1;
      if (/\s$/.test(lines[linePos]) || !lines[linePos]) {
        text = text.replace(/^\s+/, '');
      }
      if (text) {
        lines[linePos] += itemMark + text;
        itemMark = '';
      }
    }

    function addCode(text) {
      text.replace(/\s+$/, '').split('\n').forEach(function (line) {
        lines[lines.length - 1] = itemMark + line;
        lines.push('');
        itemMark = '';
      });
    }

    function addRow(row) {
      addText(Array.from(row.cells, function (cell) {
        return plainText(cell).replace(/\n/g, ' ');
      }).filter(Boolean).join(', '));
    }

    function addList(list) {
      var number = list.start;
      list.childNodes.forEach(function (item) {
        if (item.nodeName === 'LI') {
          endLine();
          itemMark = number++ + '. ';
        }
        addNode(item);
        itemMark = '';
      });
    }

    function addNode(child) {
      if (child.nodeType === window.Node.TEXT_NODE) {
        addText(child.nodeValue.replace(/\s+/g, ' '));
        return;
      }
      var isBlock = LINE_TAGS.test(child.tagName) || child.tagName === 'PRE' || child.tagName === 'BR';
      if (isBlock) {
        endLine();
      }
      if (child.tagName === 'PRE') {
        addCode(child.textContent);
      } else if (child.tagName === 'TR') {
        addRow(child);
      } else if (child.tagName === 'OL') {
        addList(child);
      } else {
        child.childNodes.forEach(addNode);
      }
      if (isBlock) {
        endLine();
      }
    }

    node.childNodes.forEach(addNode);
    return lines.map(function (line) {
      return line.replace(/\s+$/, '');
    }).join('\n').trim();
  }

  // The answer without its reasoning, not drawn: formulas are still their LaTeX.
  function answerContent(message) {
    var template = document.createElement('template');
    template.innerHTML = safeHtml(answerAsMarkdown(message), isWithoutMath(message));
    return template.content;
  }

  // An answer without its reasoning and without Markdown marks, for Speak.
  function plainAnswerText(message) {
    return plainText(answerContent(message));
  }

  // ---------------------------------------------------------------- the tables of an answer

  // The rows of a table of the answer, the heading first, as cells to save (webui.csvFile.textCell).
  function answerTableRows(message, tablePos) {
    var table = answerContent(message).querySelectorAll('table')[tablePos];
    // Without the mark, 10<sup>3</sup> would be saved as the number 103.
    table.querySelectorAll('sup').forEach(function (power) { power.prepend('^'); });
    var rows = Array.from(table.rows, function (row) {
      return Array.from(row.cells, plainText);
    });
    var bodyRows = rows.slice(1);
    var fileCell = webui.csvTable.fileCellMaker(bodyRows);
    return [rows[0].map(webui.csvFile.textCell)].concat(bodyRows.map(function (cells) { return cells.map(fileCell); }));
  }

  // The name of a saved table, without extension; tableActions are its buttons.
  function answerTableName(tableActions) {
    var tableCount = tableActions.closest('.markdown-body').querySelectorAll('.chat-table-actions').length;
    return conversationBaseName(openConversation()) +
      (tableCount > 1 ? ' table ' + (Number(tableActions.getAttribute('data-table-pos')) + 1) : '');
  }

  // Puts the buttons after each table; inside it, which scrolls sideways, the menu would be cut off.
  function addTableActions(answerField, message) {
    answerField.querySelectorAll('table').forEach(function (table, tablePos, tables) {
      var tableActions = webui.cloneTemplate('tpl-chat-table-actions');
      var errorLine = webui.field(tableActions, 'table-error');
      tableActions.setAttribute('data-table-pos', tablePos);
      tableActions.setAttribute('aria-label', tables.length > 1 ? 'Table ' + (tablePos + 1) + ' of ' + tables.length : 'Table');
      errorLine.before(webui.fileChoice.createUseInMenu('tpl-use-table-in', 'chat-' + message.id + '-table-' + tablePos, function (targetPrefix) {
        webui.setAlertText(errorLine, '');
        var name = answerTableName(tableActions);
        return webui.fileChoice.openTableIn(targetPrefix, answerTableRows(message, tablePos), name, name + '.tsv');
      }, function (toggle, text) {
        webui.setAlertText(errorLine, text);
      }));
      // Bootstrap would keep a menu that was opened, and with it the whole message list, after the list is drawn again.
      tableActions.addEventListener('hidden.bs.dropdown', function (event) {
        window.bootstrap.Dropdown.getInstance(event.target).dispose();
      });
      table.after(tableActions);
    });
  }

  function saveAnswerTable(message, button, isExcel) {
    if (button.getAttribute('aria-disabled') === 'true') {
      return;
    }
    var tableActions = button.closest('.chat-table-actions');
    var errorLine = webui.field(tableActions, 'table-error');
    var rows = answerTableRows(message, Number(tableActions.getAttribute('data-table-pos')));
    var name = answerTableName(tableActions);
    webui.setAlertText(errorLine, '');
    if (!isExcel) {
      webui.csvFile.save(webui.csvFile.linesOf(rows), name + '.csv');
      return;
    }

    // The button looks and reads as disabled, but keeps the focus.
    function setSaving(isSaving) {
      button.classList.toggle('disabled', isSaving);
      button.setAttribute('aria-disabled', String(isSaving));
    }

    setSaving(true);
    webui.xlsxWrite.save(rows, name + '.xlsx').catch(function (error) {
      if (errorLine.isConnected) {
        webui.setAlertText(errorLine, error.message);
      } else {
        webui.announce(error.message);
      }
    }).then(function () {
      setSaving(false);
    });
  }

  function renderMarkdown(container, markdownText, withoutMath) {
    container.innerHTML = safeHtml(markdownText, withoutMath);
    var mathPlaceholders = webui.mathText.placeholders(container);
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
    // After the sanitizer, which forbids <math>, and after stripClasses.
    webui.mathText.fill(mathPlaceholders);
  }

  function tokensText(count) {
    return count === 1 ? '1 token' : count + ' tokens';
  }

  // "12 tokens · 8.3 tokens per second"; '' while nothing is known.
  function statsText(message) {
    if (!isFiniteNumber(message.tokenCount) || message.tokenCount === 0) {
      return '';
    }
    var text = tokensText(message.tokenCount);
    if (isFiniteNumber(message.tokensPerSecond)) {
      text += ' · ' + message.tokensPerSecond.toFixed(1) + ' tokens per second';
    }
    if (message.attachmentText) {
      text += ' · ' + message.attachmentText;
    }
    return text;
  }

  // {used, limit, isNearlyFull, canLeaveOut}: the tokens of the chosen model's context that the conversation takes
  // after its last answer; null when unknown. Reasoning is not sent back, so its share does not count.
  function contextUse(conversation) {
    var limit = (selectedDefaults() || {}).context_tokens;
    var answer = (conversation ? conversation.messages : []).filter(function (message) {
      return message.role === 'assistant';
    }).pop();
    if (!limit || !answer || !answer.promptTokens || answer.model !== selectedEntry().id ||
        (answer.readFromPos || 0) !== readFromPos(conversation)) {
      return null;
    }
    var keptShare = answer.cutOff === 'context' || !answer.text ? 1 : answerText(answer).length / answer.text.length;
    var used = Math.min(limit, Math.round(answer.promptTokens + (answer.tokenCount || 0) * keptShare));
    var isNearlyFull = used >= CONTEXT_WARNING_SHARE * limit;
    return { used: used, limit: limit, isNearlyFull: isNearlyFull, canLeaveOut: isNearlyFull && canLeaveOut(conversation, null) };
  }

  function contextWarningText(use) {
    return CONTEXT_WARNING_TEXT + (use.canLeaveOut ? WITHOUT_OLDEST_ADVICE : NEW_CHAT_ADVICE);
  }

  // Whether an earlier answered turn is still sent for the answer until (null: for a next question).
  function canLeaveOut(conversation, until) {
    return sentTurns(conversation, until, readFromPos(conversation)).length > 1;
  }

  // Whether an answer offers "Go on without the oldest messages": the last one, refused or cut off by a full context.
  function offersWithoutOldest(message) {
    var conversation = openConversation();
    var isContextFull = message.state === 'failed' ? message.contextFull === true
      : message.state === 'done' && message.cutOff === 'context';
    return isContextFull && Boolean(conversation) && conversation.messages[conversation.messages.length - 1] === message &&
      canLeaveOut(conversation, message);
  }

  function failureText(message) {
    return message.contextFull && offersWithoutOldest(message) ? CONTEXT_FULL_TEXT + WITHOUT_OLDEST_ADVICE : message.error || '';
  }

  // The used tokens to two digits: only a full context reads as the limit.
  function shownContextUse(use) {
    var rounded = use.used === use.limit ? use.limit : Number(use.used.toPrecision(2));
    if (rounded < use.limit || use.used === use.limit) {
      return rounded;
    }
    var step = Math.pow(10, Math.max(0, String(use.used).length - 2));
    return Math.floor(use.used / step) * step;
  }

  // The line under the message box; during a reply it keeps what it said before. Its button is left out
  // while the last answer has its own.
  function renderContextUse() {
    var line = byId('chat-context-use');
    var conversation = openConversation();
    var use = activeRequest && activeRequest.conversation === conversation
      ? activeRequest.contextUse : contextUse(conversation);
    line.hidden = !use;
    if (use) {
      webui.setTextIfChanged(byId('chat-context-use-text'), 'About ' + shownContextUse(use).toLocaleString('en-US') + ' of ' +
        use.limit.toLocaleString('en-US') + ' tokens used' + (use.isNearlyFull ? '. ' + contextWarningText(use) : ''));
      var button = byId('chat-without-oldest');
      button.hidden = !use.canLeaveOut || offersWithoutOldest(conversation.messages[conversation.messages.length - 1]);
      button.disabled = activeRequest !== null;
      line.classList.toggle('is-nearly-full', use.isNearlyFull);
    }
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
    var answerField = webui.field(element, 'text');
    if (element.renderedAnswer !== parts.answer) {
      element.renderedAnswer = parts.answer;
      element.hasTableActions = false;
      renderMarkdown(answerField, answerAsMarkdown(message), isWithoutMath(message));
      element.querySelector('[data-action="speak"]').hidden = !answerField.textContent.trim();
    }
    // The last redraw of a reply can have the same text and only a new state.
    if (!element.hasTableActions && (message.state === 'done' || message.state === 'stopped')) {
      element.hasTableActions = true;
      addTableActions(answerField, message);
    }
    element.setAttribute('data-state', message.state);
    var waitText = activeRequest && activeRequest.message === message && message.state === 'streaming'
      ? activeRequest.waitText : '';
    webui.field(element, 'wait').hidden = !waitText;
    var hasButton = offersWithoutOldest(message);
    element.querySelector('[data-action="without-oldest"]').hidden = !hasButton;
    var cutOffNotice = cutOffText(message, hasButton);
    webui.field(element, 'cut-off').hidden = !cutOffNotice;
    webui.fillFields(element, {
      error: message.state === 'failed' ? failureText(message) : '',
      'cut-off': cutOffNotice,
      stats: statsText(message),
      wait: waitText
    });
  }

  function createMessageElement(message) {
    var element = webui.cloneTemplate(message.role === 'user' ? 'tpl-chat-message-user' : 'tpl-chat-message-assistant');
    element.setAttribute('data-message-id', message.id);
    updateMessageElement(element, message);
    if (message.isEditing) {
      webui.field(element, 'edit-input').value = message.editText;
    }
    return element;
  }

  // Rebuilds the list: on opening a conversation and after its messages were exchanged.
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

  // Draws a message of the open conversation; a copy of a conversation has the same
  // message ids, so a late change to the original must not be drawn in it.
  function renderMessageNow(message) {
    var element = messageElements[message.id];
    var conversation = openConversation();
    if (element && conversation && conversation.messages.indexOf(message) >= 0) {
      updateMessageElement(element, message);
      scrollToEndIfStuck();
    }
  }

  function scrollToEndIfStuck() {
    if (isStuckToEnd) {
      scroller.scrollTop = scroller.scrollHeight;
    }
    updateJumpRow();
  }

  function isNearEnd() {
    return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < STICK_TO_END_PX;
  }

  // Shows the jump button away from the end; a scroller that was at the end and changed
  // its size stays there. A hidden screen has no size.
  function updateJumpRow() {
    if (!scroller.clientHeight) {
      scrollerSize = '';
      return;
    }
    // With the row's own height, so that showing the row does not count as a new size.
    var size = scroller.offsetWidth + 'x' + (scroller.offsetHeight + jumpRow.offsetHeight);
    if (size !== scrollerSize && isStuckToEnd && jumpRow.hidden) {
      scroller.scrollTop = scroller.scrollHeight;
    }
    scrollerSize = size;
    var isFollowing = activeRequest && activeRequest.isStreaming && activeRequest.conversation.id === data.openId;
    webui.setTextIfChanged(byId('chat-jump-label'), isFollowing ? 'Follow the answer' : 'Jump to latest');
    var hadFocus = jumpRow.contains(document.activeElement);
    jumpRow.hidden = isNearEnd();
    if (jumpRow.hidden && hadFocus) {
      focusAfterJump();
    }
  }

  // Instant: the scroll events of a smooth scroll would end the following of a reply.
  function jumpToEnd() {
    isStuckToEnd = true;
    scrollToEndIfStuck();
    focusAfterJump();
  }

  // On a touch screen the message box would open the keyboard over the messages.
  function focusAfterJump() {
    var isTouch = window.matchMedia('(hover: none) and (pointer: coarse)').matches;
    (isTouch ? scroller : input).focus({ preventScroll: true });
  }

  function renderHeader() {
    var conversation = openConversation();
    webui.setTextIfChanged(byId('chat-conversation-title'), conversationTitle(conversation));
    if (document.activeElement !== instructionsBox) {
      instructionsBox.value = conversation ? conversation.systemPrompt : defaultInstructionsText();
    }
    matchInstructions();
    renderAnswerFormat();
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

  // Save, the actions that change or copy messages and "Continue the answer" wait for the
  // running reply, a question sent again also its edit box; only the last answer offers "Continue the answer",
  // only a last question without a reply "Send again". Earlier questions left out of requests say so;
  // those above the line of renderReadLine do not.
  function renderBusy() {
    var isBusy = activeRequest !== null;
    messageList.querySelectorAll('[data-action="edit"], [data-action="regenerate"], [data-action="save-edit"],' +
        ' [data-action="branch"], [data-action="continue"], [data-action="without-oldest"], [data-action="attachment-again"], [data-action="attachment-drop"]').forEach(function (button) {
      button.disabled = isBusy;
    });
    var sentEditBox = isBusy ? unsentEditBox(activeRequest) : null;
    messageList.querySelectorAll('.chat-message-edit').forEach(function (form) {
      var editBox = webui.field(form, 'edit-input');
      editBox.readOnly = form.querySelector('[data-action="cancel-edit"]').disabled = editBox === sentEditBox;
    });
    var conversation = openConversation();
    var lastMessage = conversation ? conversation.messages[conversation.messages.length - 1] : null;
    messageList.querySelectorAll('[data-action="continue"]').forEach(function (button) {
      button.hidden = !lastMessage || button.closest('[data-message-id]') !== messageElements[lastMessage.id] ||
        Boolean(conversation.answerFormat) || !canContinue(lastMessage);
    });
    // Their words and button depend on what follows them and on where reading starts.
    (conversation ? conversation.messages : []).forEach(function (message) {
      if (message.contextFull || message.cutOff === 'context') {
        updateMessageElement(messageElements[message.id], message);
      }
    });
    renderReadLine(conversation);
    var startPos = conversation ? readFromPos(conversation) : 0;
    var isBeforeQuestion = false;
    for (var messagePos = conversation ? conversation.messages.length - 1 : -1; messagePos >= 0; messagePos--) {
      var message = conversation.messages[messagePos];
      if (message.role === 'user') {
        var element = messageElements[message.id];
        element.querySelector('[data-action="send-again"]').hidden = isBusy || message !== lastMessage;
        webui.field(element, 'left-out-note').hidden = !isBeforeQuestion || messagePos < startPos || Boolean(sentAnswer(conversation, messagePos));
        isBeforeQuestion = true;
      }
    }
    saveButton.hidden = !conversation || conversation.messages.length === 0;
    saveButton.disabled = isBusy;
    messageList.setAttribute('aria-busy', activeRequest && activeRequest.isStreaming ? 'true' : 'false');
    renderUndo();
    renderContextUse();
    updateJumpRow();
  }

  // The line above the first message the model still reads, with the button that ends it.
  function renderReadLine(conversation) {
    var line = messageList.querySelector('.chat-read-line');
    var startPos = conversation ? readFromPos(conversation) : 0;
    if (startPos === 0) {
      if (line) {
        line.remove();
      }
      return;
    }
    line = line || webui.cloneTemplate('tpl-chat-read-line');
    line.querySelector('[data-action="read-all"]').disabled = activeRequest !== null;
    var startElement = messageElements[conversation.messages[startPos].id];
    if (line.nextElementSibling !== startElement) {
      messageList.insertBefore(line, startElement);
      scrollToEndIfStuck();
    }
  }

  // The edit box of a question sent again whose reply has not begun; null when its conversation
  // is not open (a copy has the same message ids).
  function unsentEditBox(request) {
    var message = request.replaced && request.replaced.message;
    var isShown = message && message.isEditing && request.conversation.id === data.openId;
    var element = isShown ? messageElements[message.id] : null;
    return element ? webui.field(element, 'edit-input') : null;
  }

  function renderAll() {
    renderConversationList();
    renderHeader();
    renderMessages();
    renderAttachControls();
  }

  // Back to the message box, or to editBox unless the person went on in the message box;
  // the focus stays when the person is working elsewhere on the page.
  function focusInput(editBox) {
    var focused = document.activeElement;
    if (editBox && focused === input) {
      return;
    }
    if (!focused || focused === document.body || focused === byId('chat-stop') ||
        screen.contains(focused) && !byId('chat-settings').contains(focused) && !byId('chat-sidebar').contains(focused)) {
      // The error of a failed load stays in view.
      (editBox || input).focus({ preventScroll: Boolean(editBox) && screenState() === 'failed' });
    }
  }

  // ---------------------------------------------------------------- screen state

  function screenState() {
    return screen.getAttribute('data-screen-state');
  }

  // During a reply the error waits for finishRequest.
  function showScreenError(title, text) {
    if (activeRequest) {
      activeRequest.pendingError = { title: title, text: text };
      return;
    }
    screenError = { title: title, text: text };
    renderScreenError();
  }

  // Draws screenError, then one failed save (all of them have the same cause), the settings' only
  // when no conversation's failed; without either the error goes.
  function renderScreenError() {
    var failedKeys = Array.from(saveErrors.keys());
    var failedKey = failedKeys.filter(function (key) {
      return key !== SETTINGS_KEY;
    })[0] || failedKeys[0];
    var errors = [screenError, saveErrors.get(failedKey)].filter(Boolean);
    if (errors.length === 0) {
      settleScreenState();
      return;
    }
    webui.setTextIfChanged(byId('chat-error-title'), errors[0].title);
    webui.setTextIfChanged(byId('chat-error-text'), errors[0].text +
      (errors.length > 1 ? ' ' + errors[1].title + ' ' + errors[1].text : ''));
    byId('chat-storage-reset').hidden = !isStorageBroken;
    webui.setScreenState(screen, 'failed');
    byId('chat-error').scrollIntoView({ block: 'nearest' });
  }

  // Back from loading / generating / failed to what the checkpoint store says.
  function settleScreenState() {
    var availability = webui.checkpoints && webui.checkpoints.reply ? webui.checkpoints.availability('chat').state : 'ready';
    if (webui.JOB_OWNED_SCREEN_STATES[screenState()] || screenState() === 'failed') {
      webui.setScreenState(screen, availability);
    }
    if (!activeRequest) {
      screenError = null;
      saveErrors.clear();
    }
  }

  // True until the checkpoint store has its first reply, so no model can be chosen yet.
  function isModelListUnread() {
    return Boolean(webui.checkpoints) && !webui.checkpoints.reply;
  }

  // An empty box needs no sentence (the placeholder says it), unless cards wait for a question.
  function updateSendBlocked() {
    var reason = input.value.trim() ? null : true;
    if (isModelListUnread()) {
      reason = LIST_UNREAD_TEXT;
    } else if (reason && pendingAttachments.length > 0) {
      reason = 'Type a question about ' + kindsPhrase(pendingAttachments, 'and') + '.';
    }
    webui.setDisabledReason(sendButton, DISABLED_KEY, reason);
  }

  // Start-up could not read the saved chats: say so and offer to start over.
  function showStorageBroken() {
    isStorageBroken = true;
    webui.setDisabledReason(sendButton, STORAGE_DISABLED_KEY, 'Reset chat storage first.');
    renderBackupControls();
    showScreenError('The saved chats could not be read.',
      'They may be damaged. Reset chat storage to start again; this deletes the conversations kept in this browser.');
  }

  function resetChatStorage() {
    webui.confirm({
      title: 'Reset chat storage?',
      text: 'All conversations and chat settings kept in this browser are deleted. Saved instructions stay.',
      acceptLabel: 'Reset'
    }).then(function (isAccepted) {
      if (!isAccepted) {
        return;
      }
      storedKeys(CONVERSATION_KEY_PREFIX).concat(storedKeys(DRAFT_KEY_PREFIX),
        [OPEN_KEY, LEGACY_CONVERSATIONS_KEY, SETTINGS_KEY]).forEach(function (key) {
        window.localStorage.removeItem(key);
      });
      isStorageReset = true;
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

  function defaultOf(reply, key) {
    return reply && reply.defaults && isFiniteNumber(reply.defaults[key]) ? reply.defaults[key] : null;
  }

  function modelDefault(key) {
    return defaultOf(defaultsReply, key);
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
    noteSave(SETTINGS_KEY, tryStore(SETTINGS_KEY, settings));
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

  // Ends each waitForDefaults when there is nothing left to wait for, or when isGivenUp.
  function settleDefaultsWaits(isGivenUp) {
    if (isGivenUp || selectedDefaults() || isWithoutModel()) {
      defaultsWaits.splice(0).forEach(function (resolve) {
        resolve();
      });
    }
  }

  // Resolves when the chosen model's defaults are here or could not be read, no chat model
  // is on the server, or another conversation is opened.
  function waitForDefaults() {
    return new Promise(function (resolve) {
      defaultsWaits.push(resolve);
      if (selectedEntry()) {
        // Asks again after a failure; does nothing while the request runs or has its reply.
        fetchDefaults(selectedEntry());
      }
      settleDefaultsWaits(false);
    });
  }

  function showDefaults(reply) {
    defaultsReply = reply;
    settleDefaultsWaits(false);
    renderSettings();
    renderAttachControls();
    renderContextUse();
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
    showDefaults(null);
    if (!modelId) {
      return;
    }
    modelDefaults(modelId).then(function (reply) {
      if (defaultsModelId === modelId && defaultsFiles === files) {
        showDefaults(reply);
      }
    }).catch(function () {
      if (defaultsModelId === modelId && defaultsFiles === files && !defaultsReply) {
        defaultsModelId = null;
        settleDefaultsWaits(true);
      }
    });
  }

  function isTooLongForAnswer(text) {
    return new window.TextEncoder().encode(text).length > ANSWER_CHOICE_MAX_BYTES;
  }

  // {choices, reason} of the choices box: a choice per line, without empty lines and repeats;
  // reason says why they cannot be sent, or ''.
  function readAnswerChoices(choicesText) {
    var choices = [];
    var reason = '';
    choicesText.split('\n').forEach(function (line, linePos) {
      var choice = line.trim();
      if (!choice || choices.indexOf(choice) >= 0) {
        return;
      }
      choices.push(choice);
      if (reason) {
        return;
      }
      if (ANSWER_CHOICE_FORBIDDEN.test(choice)) {
        reason = 'Line ' + (linePos + 1) + ' of the choices in Chat settings has a tab or an invisible character. Type the line again.';
      } else if (isTooLongForAnswer(choice)) {
        reason = 'Line ' + (linePos + 1) + ' of the choices in Chat settings is too long. A choice has at most ' +
          ANSWER_CHOICE_MAX_BYTES + ' letters, fewer with accents or other scripts.';
      }
    });
    if (choices.length < ANSWER_CHOICES_MIN || choices.length > ANSWER_CHOICES_MAX) {
      reason = 'The choices in Chat settings must be ' + ANSWER_CHOICES_MIN + ' to ' + ANSWER_CHOICES_MAX +
        ' different texts, one per line.';
    }
    return { choices: choices, reason: reason };
  }

  // {fields, reason, invalidPos} of a conversation's answer fields: the fields as the server gets them;
  // reason says why they cannot be sent, or '', and invalidPos which field is the cause, or -1.
  function readAnswerFields(typedFields) {
    var result = { fields: [], reason: '', invalidPos: -1 };
    var names = [];
    typedFields.forEach(function (typedField, fieldPos) {
      var name = typedField.name.trim();
      var reason = '';
      if (!name) {
        reason = 'Field ' + (fieldPos + 1) + ' in Chat settings has no name.';
      } else if (ANSWER_CHOICE_FORBIDDEN.test(name)) {
        reason = 'The name of field ' + (fieldPos + 1) +
          ' in Chat settings has a tab or an invisible character. Type the name again.';
      } else if (isTooLongForAnswer(name)) {
        reason = 'The name of field ' + (fieldPos + 1) + ' in Chat settings is too long. A name has at most ' +
          ANSWER_CHOICE_MAX_BYTES + ' letters, fewer with accents or other scripts.';
      } else if (names.indexOf(name) >= 0) {
        reason = 'Field ' + (fieldPos + 1) + ' in Chat settings repeats an earlier name.';
      }
      if (reason && !result.reason) {
        result.reason = reason;
        result.invalidPos = fieldPos;
      }
      names.push(name);
      result.fields.push({ name: name, type: typedField.type, required: typedField.required });
    });
    if (result.fields.length === 0) {
      result.reason = 'Add at least one field in Chat settings.';
    }
    return result;
  }

  // Why the answer format of a conversation (or null) cannot be sent, or ''.
  function answerFormatBlockReason(conversation) {
    var format = conversation && conversation.answerFormat;
    if (format === 'choices') {
      return readAnswerChoices(conversation.answerChoices || '').reason;
    }
    return format === 'fields' ? readAnswerFields(conversation.answerFields || []).reason : '';
  }

  // Puts an answer field in the controls of a row, except in a name box with the focus.
  function fillAnswerField(row, answerField) {
    var nameInput = webui.field(row, 'name');
    if (nameInput !== document.activeElement) {
      nameInput.value = answerField.name;
    }
    webui.field(row, 'type').value = answerField.type;
    webui.field(row, 'required').checked = answerField.required;
  }

  // A row of the settings panel for an answer field.
  function buildAnswerField(answerField) {
    var row = webui.cloneTemplate('tpl-chat-answer-field');
    ['name', 'type', 'required'].forEach(function (key) {
      var control = webui.field(row, key);
      control.id = newId('answer-field-');
      webui.field(row, key + '-label').htmlFor = control.id;
    });
    var title = webui.field(row, 'title');
    title.id = newId('answer-field-');
    row.setAttribute('aria-labelledby', title.id);
    fillAnswerField(row, answerField);
    return row;
  }

  // The answer fields as the rows show them.
  function shownAnswerFields() {
    return Array.prototype.map.call(answerFieldList.children, function (row) {
      return {
        name: webui.field(row, 'name').value,
        type: webui.field(row, 'type').value,
        required: webui.field(row, 'required').checked
      };
    });
  }

  // Shows these answer fields without replacing the row with the focus: the user may be typing in it.
  function replaceOtherAnswerFields(focusedRow, fields) {
    var rows = Array.from(answerFieldList.children);
    var rowPos = rows.indexOf(focusedRow);
    var focusedText = JSON.stringify(shownAnswerFields()[rowPos]);
    var fieldTexts = fields.map(function (answerField) {
      return JSON.stringify(answerField);
    });
    var fieldPos = fieldTexts[rowPos] === focusedText ? rowPos : fieldTexts.indexOf(focusedText);
    var isInFields = fieldPos >= 0;
    if (!isInFields) {
      // Another tab changed this field, or removed it when the count differs.
      isInFields = fields.length === rows.length;
      fieldPos = Math.min(rowPos, fields.length);
      if (isInFields) {
        fillAnswerField(focusedRow, fields[fieldPos]);
      }
    }
    rows.forEach(function (row) {
      if (row !== focusedRow) {
        row.remove();
      }
    });
    focusedRow.before.apply(focusedRow, fields.slice(0, fieldPos).map(buildAnswerField));
    focusedRow.after.apply(focusedRow, fields.slice(isInFields ? fieldPos + 1 : fieldPos).map(buildAnswerField));
  }

  // The rows of the conversation's answer fields. A name box with the focus keeps its text.
  function renderAnswerFields(conversation) {
    var fields = conversation && conversation.answerFields || [];
    var conversationId = conversation ? conversation.id : null;
    var focusedRow = answerFieldsConversationId === conversationId && answerFieldList.contains(document.activeElement)
      ? document.activeElement.closest('.chat-answer-field') : null;
    if (JSON.stringify(shownAnswerFields()) !== JSON.stringify(fields)) {
      if (focusedRow) {
        replaceOtherAnswerFields(focusedRow, fields);
      } else {
        answerFieldList.replaceChildren.apply(answerFieldList, fields.map(buildAnswerField));
      }
    }
    answerFieldsConversationId = conversationId;
    var invalidPos = answerFormatSelect.value === 'fields' ? readAnswerFields(shownAnswerFields()).invalidPos : -1;
    Array.prototype.forEach.call(answerFieldList.children, function (row, fieldPos) {
      var nameInput = webui.field(row, 'name');
      webui.setTextIfChanged(webui.field(row, 'title'), 'Field ' + (fieldPos + 1));
      row.querySelector('[data-action="remove"]').setAttribute('aria-label', 'Remove field ' + (fieldPos + 1));
      nameInput.classList.toggle('is-invalid', fieldPos === invalidPos);
      nameInput.setAttribute('aria-invalid', String(fieldPos === invalidPos));
    });
    webui.setDisabledReason(addAnswerFieldButton, 'count', answerFieldList.children.length >= ANSWER_FIELDS_MAX
      ? 'An answer has at most ' + ANSWER_FIELDS_MAX + ' fields.' : null);
  }

  function addAnswerField() {
    var row = buildAnswerField({ name: '', type: 'text', required: true });
    answerFieldList.append(row);
    chooseAnswerFormat();
    webui.field(row, 'name').focus();
  }

  // Removes a row; the focus goes to the same button of the next row, or to "Add field".
  function onAnswerFieldClick(event) {
    var removeButton = event.target.closest('[data-action="remove"]');
    if (!removeButton) {
      return;
    }
    var row = removeButton.closest('.chat-answer-field');
    var nextRow = row.nextElementSibling;
    row.remove();
    // With 20 rows "Add field" can take the focus only after this.
    chooseAnswerFormat();
    (nextRow ? nextRow.querySelector('[data-action="remove"]') : addAnswerFieldButton).focus();
  }

  // The answer format of the open conversation; Send waits while its choices or fields cannot be sent.
  function renderAnswerFormat() {
    var conversation = openConversation();
    var reason = answerFormatBlockReason(conversation);
    answerFormatSelect.value = conversation && conversation.answerFormat || '';
    byId('chat-answer-choices-row').hidden = answerFormatSelect.value !== 'choices';
    byId('chat-answer-fields-row').hidden = answerFormatSelect.value !== 'fields';
    if (document.activeElement !== answerChoicesBox) {
      answerChoicesBox.value = conversation && conversation.answerChoices || '';
    }
    var areChoicesInvalid = answerFormatSelect.value === 'choices' && reason !== '';
    answerChoicesBox.classList.toggle('is-invalid', areChoicesInvalid);
    answerChoicesBox.setAttribute('aria-invalid', String(areChoicesInvalid));
    renderAnswerFields(conversation);
    // The reason that Regenerate or Send again showed goes when it no longer holds.
    var reasonLine = byId('chat-answer-format-invalid');
    if (reasonLine.textContent && reasonLine.textContent !== reason &&
        byId('chat-attach-error').textContent === reasonLine.textContent) {
      showAttachError('');
    }
    webui.setTextIfChanged(reasonLine, reason);
    var note = byId('chat-answer-format-note');
    note.hidden = !answerFormatSelect.value;
    webui.setTextIfChanged(note, note.hidden ? ''
      : 'Answer format: ' + answerFormatSelect.selectedOptions[0].text + '. Change it in Settings.');
    webui.setDisabledReason(sendButton, ANSWER_FORMAT_DISABLED_KEY, reason || null);
  }

  // The request fields of the conversation's answer format; none for free text.
  function answerFormatRequestFields(conversation) {
    var fields = {};
    if (conversation.answerFormat) {
      fields.answer_format = conversation.answerFormat;
    }
    if (conversation.answerFormat === 'choices') {
      fields.answer_choices = readAnswerChoices(conversation.answerChoices || '').choices;
    } else if (conversation.answerFormat === 'fields') {
      fields.answer_fields = readAnswerFields(conversation.answerFields || []).fields;
    }
    return fields;
  }

  // What the model is told about the answer format of a request; '' for free text.
  function answerFormatText(answerFormatFields) {
    return [ANSWER_FORMATS[answerFormatFields.answer_format]]
      .concat(answerFormatFields.answer_choices || [])
      .concat((answerFormatFields.answer_fields || []).map(function (answerField) {
        return '- ' + JSON.stringify(answerField.name) + ': ' + ANSWER_FIELD_TYPES[answerField.type] +
          (answerField.required ? '' : ', may be left out');
      })).filter(Boolean).join('\n');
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

  // The text of a user message, with formatText below it, or its pictures and sounds as upload parts before the text.
  function userContent(message, formatText) {
    var text = message.text + (formatText ? '\n\n' + formatText : '');
    if (!message.attachments || message.attachments.length === 0) {
      return text;
    }
    return message.attachments.map(function (attachment) {
      return { type: UPLOAD_PART_TYPES[attachment.kind], upload: attachment.upload };
    }).concat([{ type: 'text', text: text }]);
  }

  // The answer text the model gets for the question at messagePos: '' when no answer follows it,
  // or one that failed or stopped before any text.
  function sentAnswer(conversation, messagePos) {
    var answer = conversation.messages[messagePos + 1];
    return answer && answer.role === 'assistant' && answer.state !== 'failed' ? splitReasoning(answer).answer : '';
  }

  // {question, answer} of the turns before until that are sent when reading starts at startPos; an earlier
  // question without an answer is left out, so user and assistant alternate.
  function sentTurns(conversation, until, startPos) {
    var turns = [];
    var untilPos = conversation.messages.indexOf(until);
    var maxMessagePos = (untilPos < 0 ? conversation.messages.length : untilPos) - 1;
    for (var messagePos = startPos; messagePos <= maxMessagePos; messagePos++) {
      var message = conversation.messages[messagePos];
      var answer = messagePos < maxMessagePos ? sentAnswer(conversation, messagePos) : '';
      if (message.role === 'user' && (answer || messagePos === maxMessagePos)) {
        turns.push({ question: message, answer: answer });
      }
    }
    return turns;
  }

  // The instructions, then the sent turns before until. The last question names the answer format.
  function requestMessages(conversation, until, answerFormatFields) {
    var messages = [];
    var formatText = answerFormatText(answerFormatFields);
    if (conversation.systemPrompt.trim()) {
      messages.push({ role: 'system', content: conversation.systemPrompt });
    }
    sentTurns(conversation, until, readFromPos(conversation)).forEach(function (turn) {
      messages.push({ role: 'user', content: userContent(turn.question, turn.answer ? '' : formatText) });
      if (turn.answer) {
        messages.push({ role: 'assistant', content: turn.answer });
      }
    });
    return messages;
  }

  function byteCount(text) {
    return new window.TextEncoder().encode(text).length;
  }

  function turnBytes(turn) {
    return byteCount(turn.question.text) + byteCount(turn.answer) + (turn.question.attachments || []).length * ATTACHMENT_BYTES;
  }

  // The instructions and these turns in bytes.
  function sentBytes(conversation, turns) {
    return turns.reduce(function (total, turn) {
      return total + turnBytes(turn);
    }, byteCount(conversation.systemPrompt));
  }

  // From the last answer whose prompt was counted. No text has more tokens than bytes; a short prompt
  // seems to, because of the marks around its messages.
  function tokensPerByte(conversation) {
    var answer = conversation.messages.filter(function (message) {
      return message.promptTokens;
    }).pop();
    var bytes = answer ? sentBytes(conversation, sentTurns(conversation, answer, answer.readFromPos || 0)) : 0;
    return bytes > 0 ? Math.min(1, answer.promptTokens / bytes) : USUAL_TOKENS_PER_BYTE;
  }

  // The ids of ever later questions to start at, for KEPT_CONTEXT_SHARES and the last one; each leaves out at
  // least one turn more than now. contextTokens null: unknown, then the shares are of what is sent now.
  function laterStartIds(conversation, until, contextTokens) {
    var turns = sentTurns(conversation, until, readFromPos(conversation));
    var lastTurnPos = turns.length - 1;
    if (lastTurnPos < 1) {
      return [];
    }
    var maxBytes = contextTokens ? contextTokens / tokensPerByte(conversation) : sentBytes(conversation, turns);
    var ids = KEPT_CONTEXT_SHARES.map(function (share) {
      var startPos = lastTurnPos;
      var keptBytes = sentBytes(conversation, [turns[lastTurnPos]]);
      while (startPos > 1 && keptBytes + turnBytes(turns[startPos - 1]) <= share * maxBytes) {
        startPos--;
        keptBytes += turnBytes(turns[startPos]);
      }
      return turns[startPos].question.id;
    });
    return Array.from(new window.Set(ids.concat(turns[lastTurnPos].question.id)));
  }

  // Moves the start of reading to the next of request.laterStartIds; false when there is none.
  function goOnFromLaterStart(request) {
    var startId = request.laterStartIds.shift();
    if (!startId) {
      return false;
    }
    setReadFrom(request.conversation, startId);
    saveDetails(request.conversation, ['readFromMessageId']);
    request.contextUse = null;
    renderBusy();
    return true;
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

  // The lines of the loading panel around its phases; '' hides the wait line.
  function renderLoadingLines(entryName, waitText, elapsedText) {
    var waitLine = byId('chat-loading-wait');
    webui.setTextIfChanged(byId('chat-loading-name'), entryName);
    webui.setTextIfChanged(waitLine, waitText);
    waitLine.hidden = !waitText;
    webui.setTextIfChanged(byId('chat-loading-elapsed'), elapsedText);
  }

  // The loading panel of a load job, or of a reply job that loads the model again: what it
  // waits for while queued, the phases, the time so far. The caller shows the panel first.
  function renderLoading(job, entryName) {
    renderLoadingLines(entryName, job.state === 'queued' ? webui.jobProgressText(job) : '',
      job.state === 'running' ? webui.jobElapsedText(job) : '');
    renderPhases(job);
    scrollToEndIfStuck();
  }

  // The loading panel while the server has not yet answered with a job.
  function renderLoadAsked(entryName) {
    webui.setScreenState(screen, 'loading');
    renderLoadingLines(entryName, 'Asking the server to load the model', '');
    renderPhases({ phases: [] });
    scrollToEndIfStuck();
  }

  // Where the question of a request whose load ended can be sent again.
  function resendAdvice(request) {
    if (!request.replaced) {
      return 'Press Send again under your question.';
    }
    return request.replaced.message.role === 'user' ? 'Press Send again in the message you edited.' : 'Press Regenerate.';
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
            resolve(!request.isStopped);
          } else if (job.state === 'failed') {
            reject(new ReplyError(job.error));
          } else {
            if (!request.isStopped) {
              request.loadError = { title: 'The model was not loaded.',
                text: 'Loading ' + request.entry.name + ' was stopped before it finished. ' + resendAdvice(request) };
            }
            resolve(false);
          }
        },
        onError: function (error) {
          watcher.stop();
          request.abandonLoad = null;
          reject(error);
        }
      }, { isPolledWhileHidden: true });
      // The program restarted and forgot the job.
      request.abandonLoad = function () {
        watcher.stop();
        request.abandonLoad = null;
        request.loadError = { title: 'The model was not loaded.',
          text: 'The program was restarted while it loaded ' + request.entry.name + '. ' + resendAdvice(request) };
        resolve(false);
      };
    });
  }

  // The answer of the load POST, or null as soon as Stop is pressed. The POST goes on, so that a job
  // it still starts is known and cancelled, unless the reply asked for since needs the same model.
  function loadAnswerOrStop(request, posted) {
    posted.then(function (reply) {
      var isModelNeeded = activeRequest && activeRequest !== request && activeRequest.entry.id === request.entry.id;
      if (request.isStopped && reply.job && !isModelNeeded) {
        webui.jobs.cancel(reply.job.id).catch(function () {});
      }
    }).catch(function () {});
    var panelTimer = window.setTimeout(renderLoadAsked, LOAD_PANEL_DELAY_MS, request.entry.name);
    return new Promise(function (resolve, reject) {
      request.stopWaiting = function () {
        resolve(null);
      };
      posted.then(resolve, reject);
    }).finally(function () {
      window.clearTimeout(panelTimer);
      request.stopWaiting = null;
    });
  }

  // POST /api/chat/load, then the phase log until the model is in memory.
  function ensureLoaded(request, showInChat) {
    var options = { timeoutMs: 0, signal: request.signal };
    var posted = webui.api.post('/api/chat/load', { model: request.entry.id }, options);
    return (showInChat ? loadAnswerOrStop(request, posted) : posted).then(function (reply) {
      if (request.isStopped || reply.loaded) {
        return !request.isStopped;
      }
      request.loadJobId = reply.job.id;
      webui.jobs.follow(reply.job.id);
      if (showInChat) {
        byId('chat-phase-log').textContent = '';
        webui.setScreenState(screen, 'loading');
        renderLoading(reply.job, request.entry.name);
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
    var wantedState = isLoading ? 'loading' : 'generating';
    if (webui.JOB_OWNED_SCREEN_STATES[screenState()] && screenState() !== wantedState) {
      if (isLoading) {
        byId('chat-phase-log').textContent = '';
      }
      webui.setScreenState(screen, wantedState);
    }
    if (isLoading) {
      renderLoading(job, request.entry.name);
    }
  }

  function isContextRefusal(reply) {
    var code = reply && reply.error && reply.error.code;
    return code === 'context_length_exceeded' || code === 'request_too_large';
  }

  // The last question alone, with the instructions, does not fit: what the user can shorten.
  function questionTooLongText(conversation, question) {
    var hasInstructions = Boolean(conversation.systemPrompt.trim());
    var advice = ['Shorten it'];
    if (hasInstructions) {
      advice.push('shorten the instructions');
    }
    if (question.attachments) {
      advice.push('remove a picture or sound');
    }
    return (hasInstructions ? 'Your question together with the instructions' : 'Your question') + ' is longer than the model can read' +
      (conversation.messages[0] === question ? '. ' : ', even without the earlier messages. ') +
      advice.slice(0, -1).concat((advice.length > 1 ? 'or ' : '') + advice[advice.length - 1]).join(', ') + '.';
  }

  // The error of an answer refused because the context is full. After "Go on without the oldest
  // messages" nothing was left to leave out, so reading starts where it did before.
  function contextRefusalText(request) {
    var conversation = request.conversation;
    if (request.isWithoutOldest) {
      setReadFrom(conversation, request.earlierStartId);
      saveDetails(conversation, ['readFromMessageId']);
    } else if (canLeaveOut(conversation, request.message)) {
      request.message.contextFull = true;
      return CONTEXT_FULL_TEXT + NEW_CHAT_ADVICE;
    }
    return questionTooLongText(conversation, sentTurns(conversation, request.message, readFromPos(conversation)).pop().question);
  }

  // The sentence for any other refused request.
  function refusalText(response, reply) {
    var error = reply && reply.error;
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
    var finishReason = null;
    request.isStreaming = true;
    request.lastSaveMs = Date.now();
    webui.setScreenState(screen, 'generating');
    renderBusy();
    request.unsubscribeJobs = webui.jobs.subscribe(function (store) {
      followReplyJob(request, store);
    });

    // Sends the conversation; one that is too long again from the next later start, each under its own request id.
    function post() {
      var startPos = readFromPos(request.conversation);
      if (startPos > 0) {
        message.readFromPos = startPos;
      }
      var body = {
        model: request.entry.id,
        messages: requestMessages(request.conversation, message, request.answerFormatFields),
        stream: true,
        stream_options: { include_usage: true },
        request_id: request.requestId
      };
      Object.assign(body, request.samplingFields, request.answerFormatFields);
      webui.jobs.refresh().catch(function () {});
      return window.fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify(body),
        signal: request.controller.signal,
        cache: 'no-store'
      }).then(function (response) {
        return response.ok ? response : response.text().then(function (text) {
          return onRefused(response, parseStored(text));
        });
      });
    }

    function onRefused(response, reply) {
      if (isContextRefusal(reply) && !request.isStopped) {
        if (goOnFromLaterStart(request)) {
          request.requestId = newId('r');
          return post();
        }
        throw new ReplyError(contextRefusalText(request));
      }
      if (reply && reply.error && reply.error.code === 'upload_unknown') {
        markAttachmentsGone(request.conversation, reply.error);
      }
      throw new ReplyError(refusalText(response, reply));
    }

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
      if (choice && choice.finish_reason) {
        finishReason = choice.finish_reason;
      }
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

    // An answer that ended below its longest length filled the model's context.
    function fillCutOff() {
      if (finishReason !== 'length') {
        return;
      }
      var tokenCount = usage ? usage.completion_tokens : null;
      var isKnown = isFiniteNumber(tokenCount) && request.maxTokens !== null;
      setCutOff(message, !isKnown ? 'unknown' : tokenCount < request.maxTokens ? 'context' : 'answer', request.maxTokens);
    }

    return post().then(function (response) {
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
      if (usage && isFiniteNumber(usage.prompt_tokens)) {
        message.promptTokens = usage.prompt_tokens;
      }
      message.state = request.isStopped ? 'stopped' : 'done';
      if (message.state === 'done') {
        fillCutOff();
      }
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
    var message = request.message;
    var isKept = request.conversation.messages.indexOf(message) >= 0;
    // Before activeRequest ends: both leave the failed saves for the end of this function.
    saveConversation(request.conversation);
    settleScreenState();
    activeRequest = null;
    if (!isKept) {
      removeMessageElement(message);
    } else {
      renderMessageNow(message);
    }
    renderConversationList();
    renderHeader();
    renderBusy();
    if (isKept && message.state === 'failed') {
      webui.announce(failureText(message));
    }
    var use = isKept && request.conversation.id === data.openId ? contextUse(request.conversation) : null;
    if (use && use.isNearlyFull && !(request.contextUse && request.contextUse.isNearlyFull)) {
      webui.announce(contextWarningText(use));
    }
    if (isKept && message.state === 'done' && request.attachmentKinds.length > 0) {
      noteAttachmentTime(request);
    }
    renderAttachControls();
    screenError = request.pendingError;
    renderScreenError();
    focusInput(unsentEditBox(request));
  }

  // An answer with a format never has reasoning, whatever the model's defaults say.
  function setReasoning(message, entryDefaults) {
    if (message.answerFormat) {
      message.hasReasoning = false;
      return;
    }
    message.hasReasoning = entryDefaults ? entryDefaults.reasoning === true : false;
    if (entryDefaults && entryDefaults.reasoning_in_prompt === true) {
      message.isReasoningOpen = true;
    }
    var marks = entryDefaults && entryDefaults.reasoning_marks;
    if (marks && isShortText(marks.start, MARK_MAX_LENGTH) && isShortText(marks.end, MARK_MAX_LENGTH)) {
      message.reasoningMarks = { start: marks.start, end: marks.end };
    }
  }

  // Fills in the defaults a reply started without: those that arrived during the load, else a new
  // request. When that fails the reply goes on without them.
  function readMissingDefaults(request) {
    var modelId = request.entry.id;
    var arrived = selectedDefaults();
    var ready = arrived && arrived.model === modelId ? Promise.resolve(arrived)
      : modelDefaults(modelId, request.controller.signal);
    return ready.then(function (reply) {
      setReasoning(request.message, reply);
      if (request.maxTokens === null) {
        request.maxTokens = defaultOf(reply, 'max_tokens');
      }
      var selected = selectedEntry();
      if (selected && selected.id === modelId && !defaultsReply) {
        defaultsModelId = modelId;
        defaultsFiles = filesKey(selected);
        showDefaults(reply);
      }
    }).catch(function () {});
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
      var message = { text: typeof content === 'string' ? content : '', state: 'done' };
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
  // renderMarkdown(container, markdownText, withoutMath): the sanitized rendering, for the Coder's answer too.
  webui.renderMarkdown = renderMarkdown;

  // False, with the reason shown, when no chat model is chosen or the list is unread.
  function hasChatModel() {
    if (selectedEntry()) {
      return true;
    }
    if (isModelListUnread()) {
      // #chat-send-reason shows this sentence already.
      webui.announce(LIST_UNREAD_TEXT);
      return false;
    }
    showScreenError('There is no chat model on the server.', 'Press Download above, then send the message again.');
    return false;
  }

  // Puts the empty reply at the end of its conversation, after cutting what it replaces;
  // one write stores both. The uploads of the earlier undo go last: the new one may name them too.
  function addReply(request) {
    var conversation = request.conversation;
    var isOpen = data.openId === conversation.id;
    var earlierUndo = undos.get(conversation.id);
    if (request.isWithoutOldest) {
      // Before the cut: the replaced answer may have the last counted prompt.
      var defaults = selectedDefaults();
      request.laterStartIds = laterStartIds(conversation, request.replaced.message,
        defaults && defaults.model === request.entry.id ? defaults.context_tokens : null);
      request.earlierStartId = conversation.readFromMessageId;
    }
    if (request.replaced) {
      cutMessages(conversation, request.replaced, isOpen);
    }
    goOnFromLaterStart(request);
    request.attachmentKinds = replyAttachmentKinds(conversation);
    conversation.messages.push(request.message);
    touch(conversation);
    saveConversation(conversation);
    if (request.replaced && earlierUndo) {
      deleteUndoUploads(earlierUndo);
    }
    if (isOpen) {
      appendMessageElement(request.message);
    }
    renderConversationList();
    renderBusy();
    scrollToEndIfStuck();
  }

  // Loads the model, then fills an empty reply; the caller asked hasChatModel and keeps its claim until the
  // returned promise ends. What replaced ({message, text, isWithoutOldest}) changes, addReply does after the load.
  function startReply(conversation, replaced) {
    var entry = selectedEntry();
    webui.checkpoints.noteUsed('chat', entry.id);
    var message = { id: newId('m'), role: 'assistant', text: '', state: 'streaming', model: entry.id };
    var entryDefaults = defaultsReply && defaultsReply.model === entry.id ? defaultsReply : null;
    var samplingFields = samplingRequestFields();
    if (conversation.answerFormat) {
      message.answerFormat = conversation.answerFormat;
    }
    setReasoning(message, entryDefaults);
    var request = {
      conversation: conversation,
      message: message,
      replaced: replaced || null,
      isWithoutOldest: Boolean(replaced && replaced.isWithoutOldest),
      laterStartIds: [],
      earlierStartId: '',
      entry: entry,
      requestId: newId('r'),
      samplingFields: samplingFields,
      answerFormatFields: answerFormatRequestFields(conversation),
      // The longest answer in tokens, or null when it is not known.
      maxTokens: samplingFields.max_tokens || (entryDefaults ? modelDefault('max_tokens') : null),
      attachmentKinds: [],
      contextUse: contextUse(conversation),
      controller: new window.AbortController(),
      loadJobId: null,
      isStopped: false,
      isStreaming: false,
      renderTimer: null,
      unsubscribeJobs: null,
      abandonLoad: null,
      stopWaiting: null,
      waitText: '',
      lastSaveMs: 0,
      pendingError: null,
      loadError: null
    };
    activeRequest = request;
    screenError = null;
    saveErrors.clear();
    isStuckToEnd = true;
    if (replaced) {
      renderBusy();
      scrollToEndIfStuck();
    } else {
      addReply(request);
    }
    return ensureLoaded(request, true).then(function (isReady) {
      if (!isReady || entryDefaults) {
        return isReady;
      }
      // Stop shows only in the states loading and generating.
      webui.setScreenState(screen, 'generating');
      return readMissingDefaults(request).then(function () {
        return !request.isStopped;
      });
    }).then(function (isReady) {
      if (!isReady) {
        conversation.messages = conversation.messages.filter(function (other) {
          return other !== message;
        });
        if (request.loadError) {
          request.pendingError = request.loadError;
        }
        return null;
      }
      if (replaced) {
        addReply(request);
      }
      return streamReply(request);
    }).catch(function (error) {
      // The load failed: the error goes in #chat-error, no empty reply stays.
      conversation.messages = conversation.messages.filter(function (other) {
        return other !== message;
      });
      request.pendingError = {
        title: 'The model was not loaded.',
        text: error && error.message ? error.message : 'The program did not say why. ' + resendAdvice(request)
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
    if (request.stopWaiting) {
      request.stopWaiting();
    }
    if (request.loadJobId !== null) {
      var job = webui.jobs.find(request.loadJobId);
      if (!job || webui.isActiveJob(job)) {
        webui.jobs.cancel(request.loadJobId).catch(function () {});
      }
    }
    (unsentEditBox(request) || input).focus();
  }

  // Asks when the chat model may not fit in memory (once per model and precision). Resolves false when the user
  // refused, or a reply began meanwhile. While the question is open isBusy() is true.
  async function confirmChatMemory() {
    setChangePending(true);
    var isAccepted = await webui.checkpoints.confirmMemory(selectedEntry());
    setChangePending(false);
    return isAccepted && !isBusy();
  }

  function sendMessage() {
    var text = input.value.trim();
    if (!text || isBusy() || sendButton.disabled) {
      return;
    }
    confirmChatMemory().then(function (isAccepted) {
      if (!isAccepted) {
        return false;
      }
      keepUnownedText();
      return changeOpenConversation(function (conversation) {
        renderAttachControls();
        // Without a chat model the message box, its draft and the cards stay as they are.
        return attachmentsBlockReason(true) || answerFormatBlockReason(conversation) || !hasChatModel() ? null : sendText(conversation, text);
      });
    }).then(function (isSent) {
      if (!isSent) {
        input.focus();
      }
    });
  }

  // Sends text, taken from the message box; what was typed after it stays there.
  function sendText(conversation, text) {
    missingOffer = null;
    var message = { id: newId('m'), role: 'user', text: text };
    if (pendingAttachments.length > 0) {
      message.attachments = pendingAttachments.map(storedAttachment);
      pendingAttachments = [];
      byId('chat-attachments').textContent = '';
      byId('chat-attachments').hidden = true;
    }
    showAttachError('');
    setDraft(conversation.id, input.value.replace(text, function () { return ''; }).trimStart());
    showDraft();
    return askQuestion(conversation, message);
  }

  // Adds a question to the open conversation and starts its answer; the message box stays as it is.
  function askQuestion(conversation, message) {
    conversation.messages.push(message);
    expireUndo(conversation.id);
    retitle(conversation);
    appendMessageElement(message);
    renderHeader();
    var ended = startReply(conversation);
    renderAttachControls();
    input.focus();
    return ended;
  }

  function lastMessageId(conversation) {
    return conversation.messages.length > 0 ? conversation.messages[conversation.messages.length - 1].id : '';
  }

  // Moves the start of reading of the open conversation to startIdOf(conversation), '' for the first message;
  // sends nothing. undefined, or a last message the user has not seen, changes nothing.
  function changeReadFrom(startIdOf, announcement) {
    if (isBusy()) {
      return;
    }
    var seenLastId = lastMessageId(openConversation());
    changeOpenConversation(function (conversation) {
      var startId = lastMessageId(conversation) === seenLastId ? startIdOf(conversation) : undefined;
      if (startId === undefined) {
        return false;
      }
      setReadFrom(conversation, startId);
      saveDetails(conversation, ['readFromMessageId']);
      renderBusy();
      renderAttachControls();
      webui.announce(announcement);
      input.focus();
      return true;
    });
  }

  function goOnWithoutOldest() {
    changeReadFrom(function (conversation) {
      return laterStartIds(conversation, null, (selectedDefaults() || {}).context_tokens || null)[0];
    }, 'The model no longer reads the oldest messages.');
  }

  function readAllAgain() {
    changeReadFrom(function () {
      return '';
    }, 'The model reads all messages again.');
  }

  // Asks the memory question, claims the open conversation and awaits ask(conversation, message) for one of its
  // messages, found again by id; refused when another tab removed it or added messages the user has not seen.
  async function askAgain(messageId, ask) {
    if (isBusy() || refuseResend(messageId) || !hasChatModel()) {
      return;
    }
    var seenLastId = lastMessageId(openConversation());
    if (!await confirmChatMemory()) {
      return;
    }
    changeOpenConversation(function (conversation) {
      var message = findMessage(conversation, messageId);
      if (!message || lastMessageId(conversation) !== seenLastId) {
        return false;
      }
      return refuseResend(messageId) || !hasChatModel() ? null : ask(conversation, message);
    });
  }

  // ---------------------------------------------------------------- pictures and sounds

  function AttachRefusal(text) {
    this.name = 'AttachRefusal';
    this.message = text;
  }

  function selectedEntry() {
    return webui.checkpoints ? webui.checkpoints.selected('chat') : null;
  }

  // Whether the list of models has been read and no chat model is on the server.
  function isWithoutModel() {
    return Boolean(webui.checkpoints && webui.checkpoints.reply) && !selectedEntry();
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
    return kindNouns(kinds).map(function (noun) {
      return noun + 's';
    }).join(' ' + joinWord + ' ');
  }

  // "the picture", "the sound", "the pictures and sounds" for items with a kind.
  function kindsPhrase(items, joinWord) {
    var kinds = items.map(function (item) {
      return item.kind;
    });
    return items.length === 1 ? 'the ' + KIND_NOUNS[kinds[0]] : 'the ' + kindsNoun(kinds, joinWord);
  }

  // The nouns of the kinds a model reads, in the order the page names them.
  function kindNouns(kinds) {
    return ['image', 'audio'].filter(function (kind) {
      return kinds.indexOf(kind) >= 0;
    }).map(function (kind) {
      return KIND_NOUNS[kind];
    });
  }

  // "Add a text or Word file", "Add a picture, text or Word file", "Add a picture, sound, text or Word file".
  function attachLabel(kinds) {
    return 'Add a ' + kindNouns(kinds).concat('text').join(', ') + ' or Word file';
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
    var text = isWithoutModel() ? 'No chat model is on the server.' : modelName() + ' cannot read pictures or sounds.';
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

  // Those of the messages the model still reads; of all when asked again for messageId above their start.
  function readAttachments(conversation, messageId) {
    var startPos = conversation ? readFromPos(conversation) : 0;
    var askedPos = conversation && messageId ? conversation.messages.indexOf(findMessage(conversation, messageId)) : startPos;
    return allAttachments(conversation && askedPos >= startPos ? { messages: conversation.messages.slice(startPos) } : conversation);
  }

  function attachmentCount() {
    return readAttachments(openConversation()).length + pendingAttachments.length;
  }

  // Why a message cannot go now; null when it can. Only Send (isSend) waits for the files
  // being added and the cards; every other way to ask, for messageId, waits for the sent messages' files too.
  function attachmentsBlockReason(isSend, messageId) {
    if (isSend && waitingFileCount > 0) {
      return 'Wait until the ' + (waitingFileCount === 1 ? 'file has' : 'files have') + ' been read.';
    }
    if (isSend && missingOffer && missingOffer.isWorking) {
      return 'Wait until the file that ' + modelName() + ' needs is here.';
    }
    if (isSend && missingOffer && missingOffer.files.length > 0) {
      var kept = missingOffer.files.map(function (item) {
        return { kind: kindOfFile(item.file) };
      });
      return kindsPhrase(kept, 'and').replace(/^./, function (letter) { return letter.toUpperCase(); }) +
        (kept.length === 1 ? ' is' : ' are') + ' not added. Close the box above to send without ' +
        (kept.length === 1 ? 'it.' : 'them.');
    }
    var sent = readAttachments(openConversation(), messageId);
    var busy = allAttachments(openConversation()).filter(function (attachment) {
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
      return modelName() + ' cannot read ' + kindsNoun(unread, 'or') + '. Choose a model that can read them, or start a new chat.';
    }
    return null;
  }

  // Regenerate, Send again and "Continue the answer" obey the same reasons as Send.
  // Shows the reason, or empties an old one; true when there is one.
  function refuseResend(messageId) {
    var reason = attachmentsBlockReason(false, messageId) || answerFormatBlockReason(openConversation());
    showAttachError(reason);
    return Boolean(reason);
  }

  // The attach button's label, and Send's reason.
  function renderAttachControls() {
    renderMissingOffer();
    var label = attachLabel(attachableKinds());
    webui.setTextIfChanged(byId('chat-attach-label'), label);
    byId('chat-attach').title = label;
    webui.setDisabledReason(sendButton, ATTACHMENTS_DISABLED_KEY, attachmentsBlockReason(true));
    updateSendBlocked();
    renderUndo();
  }

  // The kinds the paper clip offers: a model that lacks a file for them asks for it once a file is chosen.
  function attachableKinds() {
    var kinds = modelAttachmentKinds() || [];
    return kinds.length > 0 ? kinds : missingFileKinds();
  }

  // ---------------------------------------------------------------- a model that lacks a file

  // Keeps file (for target, see addAttachment) and offers to get what the model needs to read it.
  function offerMissingFiles(file, target, kinds) {
    var entry = selectedEntry();
    if (!missingOffer || missingOffer.modelId !== entry.id) {
      missingOffer = { modelId: entry.id, kinds: kinds, files: [], isAsked: false, isSending: false };
    }
    missingOffer.files.push({ file: file, target: target });
    renderMissingOffer();
  }

  // A conversation with pictures or sounds that the chosen model could read with its missing files asks too.
  function offerForConversation() {
    var entry = selectedEntry();
    var kinds = missingFileKinds();
    var conversation = openConversation();
    var isWanted = kinds.length > 0 && entry.id !== closedOfferId && conversation && readAttachments(conversation).some(function (attachment) {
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
    renderMissingOffer();
  }

  function getMissingFiles() {
    var offer = missingOffer;
    if (!offer || offer.isSending) {
      return;
    }
    offer.isAsked = true;
    offer.isSending = true;
    renderMissingOffer();
    // A failure is the store's errorText.
    var entry = webui.checkpoints.find(offer.modelId);
    var isCheck = !webui.checkpoints.canGetMissing(entry);
    webui.checkpoints.getMissing(offer.modelId).then(function () {
      if (isCheck) {
        checkedFiles[filesKey(entry)] = true;
      }
    }, function () {}).then(function () {
      offer.isSending = false;
      renderMissingOffer();
    });
  }

  // Follows the store: the question, the download, its failure; once the model
  // reads the kept files they are added as if they were chosen now.
  function renderMissingOffer() {
    var entry = selectedEntry();
    if (missingOffer && (!entry || entry.id !== missingOffer.modelId)) {
      missingOffer = null;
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
          addAttachment(kept.file, kept.target);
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
    } else if (isWorking) {
      text = 'Getting what ' + entry.name + ' needs to read ' + kindsNoun(offer.kinds, 'and') + '…';
    } else if (error) {
      text = error;
    } else if (canGet && !webui.checkpoints.canGetMissing(entry)) {
      text = entry.name + ' cannot read ' + kindsNoun(offer.kinds, 'and') + ' with its files on the server.' +
        ' Hugging Face may have a file now that it did not have before.';
    } else if (canGet) {
      text = entry.name + ' needs ' + (count > 1 ? count + ' more files' : 'one more file') + ' to read ' + kindsNoun(offer.kinds, 'and') +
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

  // The file input takes these kinds ("Add it again"), or any file when there are none.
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

  // Whether a message of the holder (a conversation or an undo) names the upload.
  function namesUpload(holder, uploadId) {
    return allAttachments(holder).some(function (attachment) {
      return attachment.upload === uploadId;
    });
  }

  function isUploadInConversations(uploadId) {
    return data.conversations.some(function (conversation) {
      return namesUpload(conversation, uploadId);
    });
  }

  // Whether a conversation (copies share uploads), an undo or a card still names the upload.
  function isUploadUsed(uploadId) {
    return isUploadInConversations(uploadId) || Array.from(undos.values()).some(function (undo) {
      return namesUpload(undo, uploadId);
    }) || pendingAttachments.some(function (item) {
      return !item.isRemoved && item.upload === uploadId;
    });
  }

  // Deletes an upload nothing names any more (the caller drops its own reference first).
  // Best effort: nothing is shown when the server has lost it already.
  function deleteUpload(uploadId) {
    if (isUploadUsed(uploadId)) {
      return;
    }
    webui.api.del('/api/uploads/' + encodeURIComponent(uploadId)).catch(function () {});
  }

  // Deletes the uploads of messages already taken out of their conversation.
  function deleteUploadsOf(messages) {
    allAttachments({ messages: messages }).forEach(function (attachment) {
      deleteUpload(attachment.upload);
    });
  }

  // ---------------------------------------------------------------- bring back what was replaced

  // Whether a conversation as the browser stores it names the upload: a refused write
  // leaves an earlier version there, which a reload shows again.
  function isUploadStored(uploadId) {
    return storedKeys(CONVERSATION_KEY_PREFIX).some(function (key) {
      return namesUpload(cleanConversation(readStored(key), true), uploadId);
    });
  }

  // Deletes the uploads that only a dropped undo named.
  function deleteUndoUploads(undo) {
    allAttachments(undo).forEach(function (attachment) {
      if (!isUploadStored(attachment.upload)) {
        deleteUpload(attachment.upload);
      }
    });
  }

  // Takes replaced.message and all after it out of the conversation, and out of the page when
  // isOpen, into a new undo. Of a question, a copy with replaced.text stays.
  function cutMessages(conversation, replaced, isOpen) {
    var fromPos = conversation.messages.indexOf(replaced.message);
    var isEdit = replaced.message.role === 'user';
    var cut = conversation.messages.slice(fromPos);
    endEdit(replaced.message);
    undos.set(conversation.id, { fromPos: fromPos, messages: cut, kind: isEdit ? 'edit' : 'regenerate', isSwapped: false });
    conversation.messages = conversation.messages.slice(0, fromPos);
    if (isOpen) {
      cut.forEach(removeMessageElement);
    }
    if (isEdit) {
      var question = JSON.parse(JSON.stringify(replaced.message));
      question.text = replaced.text;
      conversation.messages.push(question);
      retitle(conversation);
      if (isOpen) {
        appendMessageElement(question);
        renderHeader();
      }
    }
  }

  // Drops the undo of a conversation and the uploads only it named. The uploads that
  // earlierVersion names are left to the tab that changed it: its own undo may hold them.
  function expireUndo(id, earlierVersion) {
    var undo = undos.get(id);
    if (!undo) {
      return;
    }
    undos.delete(id);
    if (earlierVersion) {
      undo.messages.forEach(function (message) {
        message.attachments = (message.attachments || []).filter(function (attachment) {
          return !namesUpload(earlierVersion, attachment.upload);
        });
      });
    }
    deleteUndoUploads(undo);
    renderUndo();
  }

  // The sentence and the button label of an undo.
  function undoTexts(undo) {
    if (undo.isSwapped) {
      return { text: 'The earlier version is back.', label: 'Show the newer one' };
    }
    if (undo.kind === 'regenerate') {
      return { text: 'The earlier answer was replaced.', label: 'Bring it back' };
    }
    var laterCount = undo.messages.length - 1;
    if (laterCount === 0) {
      return { text: 'The earlier question was replaced.', label: 'Bring it back' };
    }
    if (laterCount === 1 && undo.messages[1].role === 'assistant') {
      return { text: 'The earlier question and answer were replaced.', label: 'Bring them back' };
    }
    return { text: laterCount + (laterCount === 1 ? ' message was removed.' : ' messages were removed.'),
      label: laterCount === 1 ? 'Bring it back' : 'Bring them back' };
  }

  // The line below the messages. Its button waits for a running reply and for "Add it again".
  function renderUndo() {
    var line = byId('chat-undo');
    var button = byId('chat-undo-button');
    var conversation = openConversation();
    var undo = conversation ? undos.get(conversation.id) : null;
    if (!undo) {
      var hadFocus = document.activeElement === button;
      line.hidden = true;
      if (hadFocus) {
        input.focus();
      }
      return;
    }
    var texts = undoTexts(undo);
    webui.setTextIfChanged(byId('chat-undo-text'), texts.text);
    webui.setTextIfChanged(button, texts.label);
    button.disabled = activeRequest !== null || allAttachments(conversation).some(function (attachment) {
      return replacingAttachments.has(attachment);
    });
    line.hidden = false;
  }

  // Exchanges the open conversation's messages from undo.fromPos with those of the undo.
  function swapUndo() {
    if (!undos.has(data.openId) || isBusy()) {
      return;
    }
    changeOpenConversation(function (conversation) {
      var undo = undos.get(conversation.id);
      if (!undo) {
        return false;
      }
      var shown = conversation.messages.slice(undo.fromPos);
      conversation.messages = conversation.messages.slice(0, undo.fromPos).concat(undo.messages);
      undo.messages = shown;
      undo.isSwapped = !undo.isSwapped;
      retitle(conversation);
      touch(conversation);
      // An error of the reply that was replaced does not stay below the earlier version.
      settleScreenState();
      saveConversation(conversation);
      isStuckToEnd = true;
      renderAll();
      webui.announce(undo.isSwapped ? 'The earlier version is back.' : 'The newer version is back.');
      return true;
    });
  }

  // ---------------------------------------------------------------- cards and sent files

  // The cards belong to the conversation they were added in: another one removes them.
  function dropPendingAttachments() {
    conversationSwitchCount++;
    settleDefaultsWaits(true);
    if (missingOffer) {
      missingOffer = null;
      renderMissingOffer();
    }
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
        if (!isFiniteNumber(count) || count <= 0 || !isFiniteNumber(elapsedMs)) {
          return;
        }
        var kinds = request.attachmentKinds;
        var noun = kinds.length === 1 ? KIND_NOUNS[kinds[0]] + (count === 1 ? '' : 's')
          : (count === 1 ? 'picture or sound' : 'pictures and sounds');
        // Left out when another tab is changing the conversation by now.
        return changeLater(request.conversation.id, function () {
          var current = findCurrent(request.conversation.id, request.message.id);
          if (current) {
            current.message.attachmentText = count + ' ' + noun + ' read in ' + (elapsedMs / 1000).toFixed(1) + ' s';
            saveConversation(current.conversation);
            renderMessageNow(current.message);
          }
        });
      }).catch(function () {});
    }
    ask();
  }

  // The kinds the reply may read anew: those of its question, else of all messages the model reads.
  function replyAttachmentKinds(conversation) {
    var questions = conversation.messages.filter(function (message) {
      return message.role === 'user';
    });
    var question = questions[questions.length - 1];
    var attachments = question && question.attachments ? question.attachments : readAttachments(conversation);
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

  // The refusal of a picture or sound before it is read; '' when it may be added.
  function addRefusal(kind, target) {
    var kinds = modelAttachmentKinds();
    if (kinds === null) {
      return isWithoutModel() ? noAttachmentsText() : WAIT_DETAILS_TEXT;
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
      return modelName() + ' cannot read ' + KIND_NOUNS[kind] + 's. Choose a ' + kindNouns(kinds).join(' or ') +
        (kinds.length > 1 ? ' file.' : ' file instead.');
    }
    var limits = attachmentLimits();
    if (!target && limits && attachmentCount() >= limits.attachments_max) {
      return tooManyText(limits.attachments_max);
    }
    return '';
  }

  // The text of a file; null when it is not UTF-8 text. A longer file is judged by its first bytes.
  function readTextFile(file) {
    var isTooLarge = file.size > TEXT_FILE_MAX_BYTES;
    return (isTooLarge ? file.slice(0, TEXT_FILE_MAX_BYTES) : file).arrayBuffer().catch(function () {
      throw new AttachRefusal('This browser could not read this file.');
    }).then(function (bytes) {
      var text;
      try {
        text = new window.TextDecoder('utf-8', { fatal: true }).decode(bytes, { stream: isTooLarge });
      } catch (decodeError) {
        return null;
      }
      if (text.indexOf('\u0000') >= 0) {
        return null;
      }
      if (isTooLarge) {
        throw new AttachRefusal('This file is larger than 100 KB, the most Chat adds to a message.' +
          ' Copy the part you need into the message instead.');
      }
      if (!text) {
        throw new AttachRefusal('This file is empty.');
      }
      return text;
    });
  }

  // The text of a Word file; the refusal of a document of another kind.
  function readDocumentFile(file) {
    return webui.textList.readDocument(file).catch(function (error) {
      throw new AttachRefusal(error.message);
    }).then(function (text) {
      if (new window.Blob([text]).size > TEXT_FILE_MAX_BYTES) {
        throw new AttachRefusal('The text of this file is larger than 100 KB, the most Chat adds to a message.' +
          ' Copy the part you need into the message instead.');
      }
      return text;
    });
  }

  // Puts a text or Word file at the end of the selection: its name, then its text in a code block
  // whose fence is longer than any run of backticks in the text.
  function insertTextFile(name, text) {
    var content = text.replace(/\r\n?/g, '\n');
    var fence = '`'.repeat((content.match(/`+/g) || []).reduce(function (length, run) {
      return Math.max(length, run.length + 1);
    }, 3));
    var insertPos = input.selectionEnd;
    var isLineStart = insertPos === 0 || input.value.charAt(insertPos - 1) === '\n';
    input.setRangeText((isLineStart ? '' : '\n') + (name || 'Text file') + ':\n' + fence + '\n' + content +
      (/\n$/.test(content) ? '' : '\n') + fence + '\n', insertPos, insertPos, 'end');
    onInputChange();
    input.focus();
    webui.announce((name || 'The text file') + ' was added to the message.');
  }

  // The alert for a file that could not be added; '' for a refusal without a sentence.
  function fileErrorText(name, error) {
    var isPlain = error instanceof AttachRefusal || error instanceof webui.ApiError;
    if (!isPlain) {
      window.console.error('Chat: the file could not be added', error);
    }
    var text = isPlain ? error.message : webui.api.INTERNAL_ERROR_TEXT;
    return text && (name ? name + ': ' : '') + text;
  }

  // Adds chosen, dropped or pasted files in their order; the alert is emptied once for all of them.
  // askedSwitchCount (optional): conversationSwitchCount when the user asked for them.
  function addFiles(files, askedSwitchCount) {
    var switchCount = askedSwitchCount === undefined ? conversationSwitchCount : askedSwitchCount;
    showAttachError('');
    Array.prototype.forEach.call(files, function (file) {
      addQueue = addQueue.then(function () {
        return addFile(file, switchCount);
      }).then(function () {
        waitingFileCount--;
        renderAttachControls();
      });
    });
    waitingFileCount += files.length;
    renderAttachControls();
  }

  // A picture the model reads, or reads with a file it lacks, becomes a card. A document is told by its name; any other
  // file is text when its content is, else a card or a refusal by its type.
  function addFile(file, switchCount) {
    var name = webui.fileChoice.displayName(file.name);
    var kind = kindOfFile(file);
    var isDocument = webui.textList.isWordFile(file.name) || webui.textList.documentRefusal(file.name) !== '';
    var isPicture = kind === 'image' && (modelAttachmentKinds() === null || attachableKinds().indexOf(kind) >= 0);
    return (isPicture ? Promise.resolve(null) : isDocument ? readDocumentFile(file) : readTextFile(file)).then(function (text) {
      if (switchCount !== conversationSwitchCount) {
        throw new AttachRefusal('This file was not added because another conversation was opened.');
      }
      if (text !== null) {
        insertTextFile(name, text);
      } else if (kind) {
        addAttachment(file, null);
      } else {
        throw new AttachRefusal('This file is not plain text in UTF-8. Choose a text or Word file, or save this one as UTF-8 text.');
      }
    }).catch(function (error) {
      showAttachError(fileErrorText(name, error));
    });
  }

  // Reads, checks and uploads a picture or sound: a new card, or (target {conversationId, messageId,
  // attachment}) a picture or sound of a sent message that the server no longer holds.
  function addAttachment(file, target) {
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
        return changeLater(target.conversationId, function () {
          replaceAttachment(target, item);
        }).then(function (isChanged) {
          if (!isChanged) {
            deleteUpload(item.upload);
            showTakenLater(target.conversationId, 'The ' + KIND_NOUNS[item.kind] + ' was not added to the message again.');
          }
        });
      } else {
        renderPendingItem(item);
        webui.announce(attachmentName(item) + ' was added.');
      }
    }).catch(function (error) {
      var errorText = fileErrorText(name, error);
      if (!item.isRemoved && errorText) {
        showAttachError(errorText);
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
    var lostUploadId = attachment.upload;
    Object.keys(attachment).forEach(function (key) {
      delete attachment[key];
    });
    Object.assign(attachment, storedAttachment(item));
    deleteUpload(lostUploadId);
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

  function dropFromMessage(messageId, uploadId) {
    changeOpenConversation(function (conversation) {
      var message = findMessage(conversation, messageId);
      var attachment = message && (message.attachments || []).filter(function (other) {
        return other.upload === uploadId;
      })[0];
      if (!attachment) {
        return false;
      }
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
      return true;
    });
  }

  // The uploads of cards never sent and of undos are deleted when the page goes (best
  // effort). No undo is left for a page the browser brings back from its cache.
  function deletePendingOnLeave() {
    var uploadIds = new window.Set(pendingAttachments.map(function (item) {
      return item.upload;
    }).filter(Boolean));
    undos.forEach(function (undo) {
      allAttachments(undo).forEach(function (attachment) {
        if (!isUploadStored(attachment.upload)) {
          uploadIds.add(attachment.upload);
        }
      });
    });
    undos.clear();
    renderUndo();
    uploadIds.forEach(function (uploadId) {
      if (!isUploadInConversations(uploadId)) {
        window.fetch('/api/uploads/' + encodeURIComponent(uploadId), {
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
      setAcceptedKinds([]);
      fileInput.click();
    });
    fileInput.addEventListener('change', function () {
      var files = Array.prototype.slice.call(fileInput.files);
      var target = replaceTarget;
      replaceTarget = null;
      fileInput.value = '';
      if (target) {
        if (files[0]) {
          showAttachError('');
          addAttachment(files[0], target);
        }
        return;
      }
      addFiles(files);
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
        addFiles(event.dataTransfer.files);
      }
    });
    // Pasted files; a paste that also carries text stays a text paste.
    input.addEventListener('paste', function (event) {
      var clipboard = event.clipboardData;
      if (!clipboard || Array.prototype.indexOf.call(clipboard.types || [], 'text/plain') >= 0) {
        return;
      }
      if (clipboard.files && clipboard.files.length > 0) {
        event.preventDefault();
        addFiles(clipboard.files);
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

  function endEdit(message) {
    delete message.isEditing;
    delete message.editText;
  }

  function copyTitle(conversation) {
    var title = conversationTitle(conversation);
    if (title.slice(-COPY_SUFFIX.length) === COPY_SUFFIX) {
      title = title.slice(0, -COPY_SUFFIX.length);
    }
    return title.slice(0, RENAME_MAX_LENGTH - COPY_SUFFIX.length).trim() + COPY_SUFFIX;
  }

  // Opens a copy of the conversation up to an answer, or up to before a question whose
  // text and files then wait in the message box. A copy that cannot be saved is not opened.
  function branchConversation(conversation, message) {
    var isQuestion = message.role === 'user';
    var copy = cleanConversation(JSON.parse(JSON.stringify(conversation)), false);
    copy.id = newId('c');
    copy.title = copyTitle(conversation);
    copy.isTitleSet = true;
    delete copy.hasDefaultInstructions;
    setPinned(copy, false);
    copy.createdMs = copy.updatedMs = Date.now();
    copy.messages = copy.messages.slice(0, conversation.messages.indexOf(message) + (isQuestion ? 0 : 1));
    if (!saveConversation(copy)) {
      return;
    }
    // An error of an earlier try does not stay above the copy.
    settleScreenState();
    data.conversations.push(copy);
    search.value = '';
    setDraft(copy.id, isQuestion ? message.text : '');
    selectConversation(copy.id);
    (isQuestion && message.attachments || []).forEach(function (attachment) {
      if (!attachment.isGone) {
        var item = Object.assign({ state: 'ready', isRemoved: false, element: null }, attachment);
        pendingAttachments.push(item);
        renderPendingItem(item);
      }
    });
    renderAttachControls();
    input.setSelectionRange(input.value.length, input.value.length);
    input.focus();
    webui.announce('Copied to a new chat.');
  }

  // The message keeps the text of its edit box, for when its element is built again.
  function onEditInput(event) {
    var conversation = openConversation();
    if (conversation && event.target.getAttribute('data-field') === 'edit-input') {
      var element = event.target.closest('[data-message-id]');
      findMessage(conversation, element.getAttribute('data-message-id')).editText = event.target.value;
    }
  }

  // True while an edit box of any conversation holds other text than its message.
  function hasChangedEdit() {
    return data.conversations.some(function (conversation) {
      return conversation.messages.some(function (message) {
        return message.isEditing === true && message.editText !== message.text;
      });
    });
  }

  // True while closing the page loses text or ends a reply: only this page holds the text.
  function hasUnsavedWork() {
    // Loading drops a draft whose conversation is not stored.
    var hasUnsavedDraft = data.conversations.some(function (conversation) {
      var draft = drafts[conversation.id];
      return Boolean(draft) && (webui.storage.get(DRAFT_KEY_PREFIX + conversation.id) !== draft ||
        webui.storage.get(conversationKey(conversation.id)) === null);
    });
    // Another tab deleted the open conversation, and the message box kept its text.
    var hasUnownedText = !openConversation() && input.value.trim() !== '';
    return !isStorageReset && (activeRequest !== null || unsavedIds.size > 0 || unsavedDetailIds.size > 0 ||
      hasUnsavedDraft || hasUnownedText || hasChangedEdit());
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
    if (action === 'read-all') {
      readAllAgain();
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
    } else if (attachment && action === 'attachment-drop' && !isBusy()) {
      dropFromMessage(message.id, attachment.upload);
    } else if (action === 'copy') {
      webui.copyText(button, answerText(message));
    } else if (action === 'speak') {
      webui.speakScreen.takeText(plainAnswerText(message));
    } else if (action === 'save-table-excel' || action === 'save-table-csv') {
      saveAnswerTable(message, button, action === 'save-table-excel');
    } else if (action === 'branch' && !activeRequest) {
      branchConversation(conversation, message);
    } else if (action === 'edit' && !activeRequest) {
      message.isEditing = true;
      message.editText = message.text;
      updateMessageElement(element, message);
      var editBox = webui.field(element, 'edit-input');
      editBox.value = message.editText;
      editBox.focus();
    } else if (action === 'cancel-edit') {
      endEdit(message);
      updateMessageElement(element, message);
      element.querySelector('[data-action="edit"]').focus();
    } else if (action === 'continue') {
      askAgain(message.id, function (current) {
        return askQuestion(current, { id: newId('m'), role: 'user', text: CONTINUE_TEXT });
      });
    } else if (action === 'regenerate' || action === 'without-oldest') {
      askAgain(message.id, function (current, answer) {
        return startReply(current, { message: answer, isWithoutOldest: action === 'without-oldest' });
      });
    } else if (action === 'send-again') {
      askAgain(message.id, function (current) {
        var ended = startReply(current);
        input.focus();
        return ended;
      });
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
    if (!message || !webui.field(element, 'edit-input').value.trim()) {
      return;
    }
    askAgain(message.id, function (current, question) {
      // The box may have changed or been closed since.
      var text = question.isEditing ? question.editText.trim() : '';
      return text ? startReply(current, { message: question, text: text }) : null;
    });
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

  // The message box holds other text: typed, or put there from a text file.
  function onInputChange() {
    saveDraft();
    fitInput();
    updateSendBlocked();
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
      selectConversation(conversation.id, foundMessage(conversation, webui.searchWords(search.value)));
    } else if (action === 'pin') {
      togglePinned(conversation);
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

  // Escape empties the box; only from an empty box does it close the list on a phone.
  function onSearchKey(event) {
    if (event.key !== 'Escape' || !search.value) {
      return;
    }
    event.stopPropagation();
    if (!event.isComposing) {
      event.preventDefault();
      search.value = '';
      renderConversationList();
    }
  }

  function onConversationListBlur(event) {
    if (event.target.getAttribute('data-field') === 'title-input' && renamingId !== null) {
      endRename(event.target.closest('[data-conversation-id]'), true);
    }
  }

  // The open conversation, or a new one, for a choice in the settings panel.
  function conversationToSet() {
    var conversation = openConversation();
    if (!conversation) {
      conversation = createConversation();
      saveDraft();
      renderConversationList();
    }
    return conversation;
  }

  // Gives the open conversation these instructions and saves it.
  function setInstructions(text) {
    if (!openConversation() && !text && !defaultInstructionsText()) {
      return;
    }
    var conversation = conversationToSet();
    conversation.systemPrompt = text;
    delete conversation.hasDefaultInstructions;
    savePanelDetails(conversation, ['systemPrompt', 'hasDefaultInstructions']);
  }

  // Gives the open conversation the answer format, choices and fields of the settings panel and saves it.
  function chooseAnswerFormat() {
    var conversation = conversationToSet();
    setAnswerFormat(conversation, answerFormatSelect.value, answerChoicesBox.value, shownAnswerFields());
    savePanelDetails(conversation, ['answerFormat', 'answerChoices', 'answerFields']);
    renderAnswerFormat();
    renderBusy();
  }

  // saveDetails, with a failure shown in the settings panel.
  function savePanelDetails(conversation, fieldNames) {
    saveDetails(conversation, fieldNames);
    // The panel covers #chat-error. An error already shown is not read out at every key.
    var saveError = saveErrors.get(conversationKey(conversation.id));
    var errorText = saveError ? saveError.title + ' ' + saveError.text : '';
    if (!saveError || errorText !== byId('chat-instructions-error').textContent) {
      showInstructionsError(errorText);
    }
  }

  // Selects the saved instructions the box holds, once per change of the box, so a
  // choice in the menu stays; of two with the same text, those last put in the box or the default.
  function matchInstructions() {
    var text = instructionsBox.value;
    byId('chat-instructions-save').disabled = !text.trim();
    if (matchedBox === data.openId + ' ' + text) {
      return;
    }
    matchedBox = data.openId + ' ' + text;
    var matches = findInstructionsByText(text);
    var preferredId = lastPutInstructionsIds[data.openId] || defaultInstructionsId;
    var match = matches.filter(function (item) {
      return item.id === preferredId;
    })[0] || matches[0];
    if (match) {
      lastPutInstructionsIds[data.openId] = match.id;
      instructionsSelect.value = match.id;
      renderInstructionsDefault();
    }
  }

  // Ticks "Use for new chats" when the selected instructions are the default, and names the default.
  function renderInstructionsDefault() {
    var item = findInstructions(defaultInstructionsId);
    instructionsDefaultBox.checked = Boolean(item) && instructionsSelect.value === item.id;
    webui.setTextIfChanged(byId('chat-instructions-default-text'),
      item ? 'New chats start with "' + item.name + '".' : '');
  }

  function chooseDefaultInstructions() {
    showInstructionsError('');
    var storageError = storeDefaultInstructions(instructionsDefaultBox.checked ? instructionsSelect.value : '');
    if (storageError) {
      showInstructionsError('The choice was not saved. ' + storeAdvice(storageError));
      renderInstructionsDefault();
      return;
    }
    applyDefaultInstructions();
    renderInstructionsMenu();
    webui.announce(byId('chat-instructions-default-text').textContent || 'New chats start without instructions.');
  }

  function selectInstructions(id) {
    lastPutInstructionsIds[data.openId] = id;
    matchedBox = '';
    renderInstructionsMenu();
  }

  function renderInstructionsMenu() {
    var selectedId = instructionsSelect.value;
    var group = byId('chat-instructions-saved');
    instructionsSelect.replaceChildren.apply(instructionsSelect, savedInstructions.map(function (item) {
      return new window.Option(item.name, item.id);
    }));
    if (findInstructions(selectedId)) {
      instructionsSelect.value = selectedId;
    }
    matchInstructions();
    renderInstructionsDefault();
    var hadFocus = group.contains(document.activeElement);
    group.hidden = savedInstructions.length === 0;
    if (group.hidden && hadFocus) {
      focusInstructions();
    }
  }

  // "Save these…", or what stands in for it while the name row is open or the box is empty.
  function focusInstructions() {
    var openButton = byId('chat-instructions-save');
    if (!instructionsNameRow.hidden) {
      instructionsNameInput.focus();
    } else {
      (openButton.disabled ? instructionsBox : openButton).focus();
    }
  }

  function showInstructionsError(text) {
    webui.setAlertText(byId('chat-instructions-error'), text);
  }

  // Why the browser did not store something, and what to do.
  function storeAdvice(storageError) {
    return isQuotaError(storageError)
      ? 'The browser has no room left for this page. Delete old conversations, then try again.'
      : 'The browser does not let this page store data. Allow site data for this address, then try again.';
  }

  function setNameRowOpen(isOpen) {
    showInstructionsError('');
    instructionsNameRow.hidden = !isOpen;
    byId('chat-instructions-save').hidden = isOpen;
  }

  function openNameRow() {
    var lastPut = findInstructions(lastPutInstructionsIds[data.openId]);
    setNameRowOpen(true);
    instructionsNameInput.value = lastPut ? lastPut.name : cutInstructionsName(titleFromText(instructionsBox.value));
    instructionsNameInput.focus();
    instructionsNameInput.select();
  }

  function cancelNameRow() {
    setNameRowOpen(false);
    focusInstructions();
  }

  // Calls onAccepted with the item as it is after the question, unless another tab deleted it.
  function askAboutInstructions(item, options, onAccepted) {
    isInstructionsQuestionOpen = true;
    webui.confirm(options).then(function (isAccepted) {
      isInstructionsQuestionOpen = false;
      var current = findInstructions(item.id);
      if (isAccepted && current) {
        onAccepted(current);
      }
    });
  }

  function saveNamedInstructions() {
    if (isInstructionsQuestionOpen) {
      return;
    }
    showInstructionsError('');
    var name = cutInstructionsName(instructionsNameInput.value);
    var text = instructionsBox.value;
    if (!name) {
      showInstructionsError('Type a name.');
      instructionsNameInput.focus();
      return;
    }
    if (!text.trim()) {
      showInstructionsError('The box for the instructions is empty. Type the instructions, then press Save.');
      instructionsBox.focus();
      return;
    }
    function save(id) {
      var storageError = storeInstructions({ id: id, name: name, text: text, updatedMs: Date.now() });
      if (storageError) {
        showInstructionsError('These instructions were not saved. ' + storeAdvice(storageError));
        return;
      }
      setNameRowOpen(false);
      selectInstructions(id);
      focusInstructions();
      webui.announce('Saved as "' + name + '".');
    }
    var taken = findInstructionsByName(name);
    if (!taken) {
      save(newId('i'));
      return;
    }
    askAboutInstructions(taken, {
      title: 'Replace "' + taken.name + '"?',
      text: 'The saved instructions with this name are replaced.',
      acceptLabel: 'Replace',
      cancelLabel: 'Cancel'
    }, function (current) {
      save(current.id);
    });
  }

  function putInstructions(item) {
    instructionsBox.value = item.text;
    setInstructions(item.text);
    selectInstructions(item.id);
    webui.announce('The instructions are now "' + item.name + '".');
  }

  function useInstructions() {
    var item = findInstructions(instructionsSelect.value);
    if (!item || isInstructionsQuestionOpen) {
      return;
    }
    showInstructionsError('');
    var text = instructionsBox.value;
    if (!text.trim() || findInstructionsByText(text).length > 0) {
      putInstructions(item);
      return;
    }
    askAboutInstructions(item, {
      title: 'Replace the instructions in the box?',
      text: 'They are not saved. "' + item.name + '" takes their place.',
      acceptLabel: 'Replace',
      cancelLabel: 'Cancel'
    }, putInstructions);
  }

  function deleteInstructions() {
    var item = findInstructions(instructionsSelect.value);
    if (!item || isInstructionsQuestionOpen) {
      return;
    }
    showInstructionsError('');
    askAboutInstructions(item, {
      title: 'Delete "' + item.name + '"?',
      text: 'Chats that use these instructions keep them.' +
        (item.id === defaultInstructionsId ? ' New chats then start without instructions.' : ''),
      acceptLabel: 'Delete',
      cancelLabel: 'Keep'
    }, function () {
      window.localStorage.removeItem(INSTRUCTIONS_KEY_PREFIX + item.id);
      setListedInstructions(item.id, null);
      if (item.id === defaultInstructionsId) {
        storeDefaultInstructions('');
        applyDefaultInstructions();
      }
      renderInstructionsMenu();
      if (savedInstructions.length > 0) {
        instructionsSelect.focus();
      } else {
        focusInstructions();
      }
    });
  }

  // Enter saves; Escape closes the row and not the panel.
  function onNameRowKey(event) {
    if (event.key === 'Escape') {
      event.stopPropagation();
      if (!event.isComposing) {
        event.preventDefault();
        cancelNameRow();
      }
    } else if (event.key === 'Enter' && event.target === instructionsNameInput && !event.isComposing) {
      event.preventDefault();
      // The Enter held down since "Save these…" does not save.
      if (!event.repeat) {
        saveNamedInstructions();
      }
    }
  }

  function wireInstructions() {
    instructionsBox.addEventListener('input', function () {
      setInstructions(instructionsBox.value);
      matchInstructions();
    });
    byId('chat-instructions-save').addEventListener('click', openNameRow);
    byId('chat-instructions-name-save').addEventListener('click', saveNamedInstructions);
    byId('chat-instructions-name-cancel').addEventListener('click', cancelNameRow);
    instructionsNameRow.addEventListener('keydown', onNameRowKey);
    instructionsSelect.addEventListener('change', renderInstructionsDefault);
    instructionsDefaultBox.addEventListener('change', chooseDefaultInstructions);
    byId('chat-instructions-use').addEventListener('click', useInstructions);
    byId('chat-instructions-delete').addEventListener('click', deleteInstructions);
    byId('chat-settings').addEventListener('hidden.bs.offcanvas', function () {
      setNameRowOpen(false);
    });
  }

  function wireSettings() {
    wireInstructions();
    answerFormatSelect.addEventListener('change', chooseAnswerFormat);
    answerChoicesBox.addEventListener('input', chooseAnswerFormat);
    answerFieldList.addEventListener('input', chooseAnswerFormat);
    answerFieldList.addEventListener('click', onAnswerFieldClick);
    // Shows what another tab did to the name or the row that had the focus.
    answerFieldList.addEventListener('focusout', function () {
      window.setTimeout(renderAnswerFormat);
    });
    addAnswerFieldButton.addEventListener('click', addAnswerField);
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
    search.addEventListener('input', renderConversationList);
    search.addEventListener('keydown', onSearchKey);
    webui.bindSearchShortcut(screen, search);
    conversationList.addEventListener('click', onConversationListClick);
    conversationList.addEventListener('keydown', onConversationListKey);
    conversationList.addEventListener('focusout', onConversationListBlur);
    messageList.addEventListener('click', onMessageAction);
    messageList.addEventListener('submit', onEditSubmit);
    messageList.addEventListener('keydown', onEditKey);
    messageList.addEventListener('input', onEditInput);
    webui.askBeforeUnload(hasUnsavedWork);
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
    byId('chat-undo-button').addEventListener('click', swapUndo);
    byId('chat-without-oldest').addEventListener('click', goOnWithoutOldest);
    saveButton.addEventListener('click', downloadConversation);
    byId('chat-storage-reset-button').addEventListener('click', resetChatStorage);
    input.addEventListener('input', onInputChange);
    input.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendMessage();
      }
    });
    scroller.addEventListener('scroll', function () {
      updateJumpRow();
      if (scroller.clientHeight) {
        isStuckToEnd = isNearEnd();
      }
    });
    byId('chat-jump-button').addEventListener('click', jumpToEnd);
    var scrollerResize = new ResizeObserver(updateJumpRow);
    scrollerResize.observe(scroller);
    scrollerResize.observe(scroller.querySelector('.chat-column'));
    screen.addEventListener('webui:checkpoint', function (event) {
      fetchDefaults(event.detail && event.detail.state === 'ready' ? event.detail.entry : null);
      if (isStorageBroken && screenState() !== 'failed') {
        webui.setScreenState(screen, 'failed');
      }
    });
    window.addEventListener('storage', onStorageChange);
    // A hidden box has no height to measure.
    document.addEventListener('webui:route', function () {
      fitInput();
      updateJumpRow();
      renderListOfNewDay();
    });
    document.addEventListener('visibilitychange', renderListOfNewDay);
    webui.guardOpeningPanel(byId('chat-sidebar'));
    wireSettings();
    wireAttachments();
    wireBackup();
    wireSelection();
    updateSendBlocked();
    if (webui.checkpoints) {
      webui.checkpoints.subscribe(function () {
        updateSendBlocked();
        settleDefaultsWaits(false);
      });
    }
    loadInstructions();
    renderInstructionsMenu();
    try {
      loadStored();
      if (!window.navigator.locks && window.BroadcastChannel) {
        claimChannel = new window.BroadcastChannel(CLAIM_CHANNEL);
        claimChannel.addEventListener('message', onClaimMessage);
      }
      showDraft();
      renderSettings();
      renderAll();
    } catch (startError) {
      data = { openId: null, conversations: [] };
      drafts = {};
      settings = {};
      messageList.textContent = '';
      renderConversationList();
      showStorageBroken();
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
