// Local prompt and reply controls. The caller decides how to read a reply and when to use it.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;
  var localSerial = 0;

  // Prefer the Chat model in memory, even when Chat's model picker names a different one.
  function localChoice(reloadId) {
    var store = webui.checkpoints;
    var slot = webui.system && webui.system.loaded_checkpoint;
    if (!store.reply || !slot) {
      return { text: 'Checking local models…' };
    }
    if (slot.state === 'loading') {
      return { text: 'Loading ' + (slot.name || slot.id) + ' into memory…' };
    }
    var current = slot.state === 'loaded' && store.find(slot.id);
    var hasChatModel = current && current.task === 'chat';
    if (hasChatModel && current.id !== reloadId) {
      return { entry: current, loaded: true, text: current.name + ' is in memory.' };
    }
    var entry = hasChatModel ? current : store.selected('chat');
    if (!entry) {
      return { missing: true, text: '' };
    }
    var note = hasChatModel ? 'Load ' + entry.name + ' again with the current settings.'
      : slot.id ? 'Loading ' + entry.name + ' replaces ' + (slot.name || slot.id) + ' in memory.'
      : entry.name + ' is on disk.';
    return { entry: entry, slotId: slot.id, text: (note + ' ' + store.memoryWarning(entry)).trim() };
  }

  function attachLocalChat(element, prompt, reply, currentKey) {
    var ask = element.querySelector('[data-action="ask-local"]');
    var stop = element.querySelector('[data-action="stop-local"]');
    var info = webui.field(element, 'local-info');
    var status = webui.field(element, 'local-status');
    var active = null;
    var reloadId = null;
    var choice;
    var enabled = true;

    function render() {
      var focused = document.activeElement;
      if (!active) {
        choice = localChoice(reloadId);
        if (choice.slotId !== reloadId) {
          reloadId = null;
        }
        webui.field(element, 'no-model').hidden = !choice.missing;
        var hint = choice.entry && reply.value ? ' Clear the reply to ask again.' : '';
        webui.setTextIfChanged(webui.field(element, 'local-model'), choice.text + hint);
        webui.setTextIfChanged(ask, choice.entry && !choice.loaded ? 'Load and ask' : 'Ask local model');
      }
      ask.disabled = !!active || !enabled || !choice.entry || !prompt.value || !!reply.value ||
        (currentKey && !currentKey());
      stop.hidden = !active;
      if (active && focused === ask) {
        stop.focus();
      } else if (!active && focused === stop) {
        (ask.disabled ? reply : ask).focus();
      }
    }

    function cancel() {
      if (active) {
        active.abort();
        active = null;
      }
      status.textContent = '';
      render();
    }

    function onRestart() {
      reloadId = null;
      if (active) {
        cancel();
        status.textContent = 'The server restarted. Try again.';
      }
    }

    async function askLocal() {
      var key = currentKey ? currentKey() : true;
      if (ask.disabled || !key || reply.value || !element.isConnected) {
        return;
      }
      var controller = new window.AbortController();
      var text = prompt.value;
      var entry = choice.entry;
      function isCurrent() {
        return active === controller && element.isConnected && prompt.value === text && !reply.value &&
          (!currentKey || currentKey() === key);
      }
      active = controller;
      render();
      try {
        if (!choice.loaded) {
          status.textContent = 'Checking the model in memory…';
          await webui.checkpoints.refreshList();
          if (!isCurrent()) {
            return;
          }
          var latest = localChoice(reloadId);
          if (!latest.entry || latest.entry.id !== entry.id || latest.loaded ||
              latest.slotId !== choice.slotId || latest.text !== choice.text) {
            status.textContent = 'The model choice changed. Check it before asking again.';
            return;
          }
          status.textContent = 'Loading ' + entry.name + '… Stop ends the wait. The model may finish loading.';
          await webui.localChat.load(entry, controller.signal);
          if (!isCurrent()) {
            return;
          }
          reloadId = null;
          webui.refreshSystem({ afterPending: true }).catch(function () {});
        }
        status.textContent = 'Waiting for ' + entry.name + '…';
        var answer = await webui.localChat.ask(entry.id, text, controller.signal, isCurrent);
        if (isCurrent()) {
          active = null;
          reply.value = answer;
          reply.dispatchEvent(new Event('input', { bubbles: true }));
          status.textContent = entry.name + ' replied.';
        }
      } catch (error) {
        if (isCurrent()) {
          if (error.code === 'chat_model_not_loaded') {
            reloadId = entry.id;
            status.textContent = 'The model or its settings changed. Check the model before asking again.';
            webui.refreshSystem({ afterPending: true }).catch(function () {});
          } else if (error.code === 'context_length_exceeded' || error.code === 'request_too_large') {
            status.textContent = 'The prompt is too long for this model. Shorten it or copy it to another agent.';
          } else {
            status.textContent = error.message;
          }
        }
      } finally {
        if (active === controller) {
          if (!isCurrent()) {
            status.textContent = '';
          }
          active = null;
          render();
        }
      }
    }

    ask.hidden = false;
    localSerial += 1;
    info.id = 'agent-local-info-' + localSerial;
    info.hidden = false;
    ask.setAttribute('aria-describedby', info.id);
    stop.setAttribute('aria-describedby', info.id);
    webui.field(element, 'reply-label').textContent = 'Agent’s reply';
    ask.addEventListener('click', askLocal);
    stop.addEventListener('click', function () {
      cancel();
      status.textContent = 'Stopped.';
      ask.focus();
    });
    document.addEventListener('webui:server-restart', onRestart);
    document.addEventListener('webui:route', cancel);
    var unsubscribe = webui.checkpoints.subscribe(render);
    return {
      cancel: cancel,
      setEnabled: function (value) {
        enabled = value;
        if (!enabled && active) {
          cancel();
        } else {
          render();
        }
      },
      dispose: function () {
        enabled = false;
        cancel();
        unsubscribe();
        document.removeEventListener('webui:server-restart', onRestart);
        document.removeEventListener('webui:route', cancel);
      }
    };
  }

  // currentKey() can bind a local reply to a particular draft and request, or return null to block it.
  function createAgentExchange(onReply, currentKey) {
    var element = webui.cloneTemplate('tpl-agent-exchange');
    var prompt = webui.field(element, 'prompt');
    var copy = element.querySelector('[data-action="copy"]');
    var copyFeedback = null;
    var status = webui.field(element, 'copy-status');
    var reply = webui.field(element, 'reply');
    var local = null;

    function stopLocal() {
      if (local) {
        local.cancel();
      }
    }

    copy.addEventListener('click', function () {
      var text = prompt.value;
      var signal = copyFeedback && copyFeedback.signal;
      webui.copyText(copy, text, function () {
        if ((!signal || !signal.aborted) && element.isConnected && prompt.value === text) {
          var preview = prompt.closest('details');
          if (preview) {
            preview.open = true;
          }
          prompt.focus();
          prompt.select();
          status.textContent = 'The browser blocked copying. Use Copy, Ctrl+C or ⌘C on the selected prompt.';
        }
      }, signal);
    });
    reply.addEventListener('input', function () {
      stopLocal();
      if (onReply) {
        onReply(reply.value);
      }
    });

    return {
      element: element,
      reply: reply,
      focusReply: function () { reply.focus(); },
      setLocalEnabled: function (enabled) {
        if (enabled && !local) {
          local = attachLocalChat(element, prompt, reply, currentKey);
        }
        if (local) {
          local.setEnabled(enabled);
        }
      },
      stopLocal: stopLocal,
      dispose: function () {
        if (local) {
          local.dispose();
        }
      },
      setPrompt: function (text) {
        if (copyFeedback) copyFeedback.abort();
        copyFeedback = currentKey && text ? new window.AbortController() : null;
        prompt.value = text;
        stopLocal();
        copy.disabled = !text;
        status.textContent = '';
      }
    };
  }

  // review(text) returns {error} or {current, proposed, settings}. Only the apply button writes the form.
  function openAgentDialog(opener, options) {
    var element = byId('agent-dialog');
    var modal = window.bootstrap.Modal.getOrCreateInstance(element);
    var request = byId('agent-request');
    var review = byId('agent-review');
    var apply = byId('agent-apply');
    var exchange = createAgentExchange(function (text) {
      var firstReview = review.hidden;
      showReview(text);
      if (firstReview && !review.hidden) {
        // Keep the reply and the start of a long comparison in view.
        exchange.reply.labels[0].scrollIntoView({ block: 'start' });
      }
    });
    var accepted = null;

    function updatePrompt() {
      exchange.setPrompt(options.prompt(request.value.trim()));
    }

    function showReview(text) {
      var result = text.trim() ? options.review(text.trim()) : null;
      var error = result && result.error;
      apply.disabled = !result || !!error;
      exchange.reply.setAttribute('aria-invalid', String(!!error));
      webui.setTextIfChanged(byId('agent-error'), error || '');
      review.hidden = apply.disabled;
      if (!review.hidden) {
        webui.setTextIfChanged(byId('agent-current'), result.current);
        webui.setTextIfChanged(byId('agent-proposed'), result.proposed);
      }
      return result;
    }

    function useSettings() {
      var result = showReview(exchange.reply.value);
      if (!apply.disabled) {
        accepted = result.settings;
        modal.hide();
      }
    }

    function closeOnRoute() {
      modal.hide();
      document.querySelector('[data-screen]:not([hidden]) h1').focus({ preventScroll: true });
    }

    byId('agent-title').textContent = options.title;
    byId('agent-manual-help').hidden = !!options.localChat;
    byId('agent-local-help').hidden = !options.localChat;
    byId('agent-request-label').textContent = options.requestLabel;
    byId('agent-exchange').replaceChildren(exchange.element);
    exchange.setLocalEnabled(options.localChat);
    exchange.reply.placeholder = options.replyHint;
    exchange.reply.setAttribute('aria-describedby', 'agent-error');
    apply.textContent = options.applyLabel;
    request.value = '';
    request.placeholder = options.requestHint;
    request.addEventListener('input', updatePrompt);
    apply.addEventListener('click', useSettings);
    document.addEventListener('webui:route', closeOnRoute);
    element.addEventListener('hidden.bs.modal', function () {
      exchange.dispose();
      document.removeEventListener('webui:route', closeOnRoute);
      request.removeEventListener('input', updatePrompt);
      apply.removeEventListener('click', useSettings);
      exchange.element.remove();
      if (accepted) {
        options.apply(accepted);
      } else {
        opener.focus();
      }
    }, { once: true });
    updatePrompt();
    showReview('');
    modal.show();
    request.focus();
  }

  webui.createAgentExchange = createAgentExchange;
  webui.openAgentDialog = openAgentDialog;
})();
