// Local prompt and reply controls. The caller decides how to read a reply and when to use it.
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  function createAgentExchange(onReply) {
    var element = webui.cloneTemplate('tpl-agent-exchange');
    var prompt = webui.field(element, 'prompt');
    var copy = element.querySelector('[data-action="copy"]');
    var status = webui.field(element, 'copy-status');
    var reply = webui.field(element, 'reply');

    copy.addEventListener('click', function () {
      var text = prompt.value;
      webui.copyText(copy, text, function () {
        if (element.isConnected && prompt.value === text) {
          prompt.focus();
          prompt.select();
          status.textContent = 'The browser blocked copying. Use Copy, Ctrl+C or ⌘C on the selected prompt.';
        }
      });
    });
    if (onReply) {
      reply.addEventListener('input', function () {
        onReply(reply.value);
      });
    }

    return {
      element: element,
      reply: reply,
      focusReply: function () { reply.focus(); },
      setPrompt: function (text) {
        prompt.value = text;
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
    byId('agent-request-label').textContent = options.requestLabel;
    byId('agent-exchange').replaceChildren(exchange.element);
    exchange.reply.placeholder = options.replyHint;
    exchange.reply.setAttribute('aria-describedby', 'agent-error');
    apply.textContent = options.applyLabel;
    request.value = '';
    request.placeholder = options.requestHint;
    request.addEventListener('input', updatePrompt);
    apply.addEventListener('click', useSettings);
    document.addEventListener('webui:route', closeOnRoute);
    element.addEventListener('hidden.bs.modal', function () {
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
