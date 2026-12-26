/*
 * job-notices.js -- "Notify me when a task finishes" in Activity: a system notification for each counted
 * end of a job while this page is hidden. Loaded after webui.js; classify-batch.js and taskscreen.js
 * report a run of several pictures or images as one end. See docs/CLIENT.md "Notifications".
 */
(function () {
  'use strict';

  var webui = window.webui;
  var byId = webui.byId;

  var CHOICE_KEY = 'webui.notices.v1';   // 'on' or 'off'
  var BLOCKED_TEXT = 'The browser blocks notifications from this page. Allow them in the browser\'s site ' +
    'settings, then reload the page.';
  var INSECURE_TEXT = 'Browsers allow notifications only over HTTPS or on the computer that runs the program.';
  var UNSUPPORTED_TEXT = 'This browser cannot show notifications from a web page.';
  var DISMISSED_TEXT = 'The browser did not allow notifications. Turn this on to be asked again.';

  var noticeSwitch = byId('jobs-notify-switch');
  var chosen = 'off';            // the choice when localStorage refuses it
  var pendingQuestion = null;    // identifies the browser's question that is open, or null
  var isConstructorBroken = false;
  var leftOutTests = [];

  // Why this page cannot notify, or ''.
  function blockedReason() {
    if (!window.isSecureContext) {
      return INSECURE_TEXT;
    }
    if (!window.Notification || isConstructorBroken) {
      return UNSUPPORTED_TEXT;
    }
    return window.Notification.permission === 'denied' ? BLOCKED_TEXT : '';
  }

  function isOn() {
    return blockedReason() === '' && window.Notification.permission === 'granted' &&
      (webui.storage.get(CHOICE_KEY) || chosen) === 'on';
  }

  function setChoice(choice) {
    chosen = choice;
    webui.storage.set(CHOICE_KEY, choice);
  }

  // The switch as the permission and the stored choice are now; note: a sentence when nothing blocks it.
  function render(note) {
    if (pendingQuestion) {
      return;
    }
    var reason = blockedReason();
    var hadFocus = document.activeElement === noticeSwitch;
    noticeSwitch.checked = isOn();
    noticeSwitch.disabled = reason !== '';
    webui.setTextIfChanged(byId('jobs-notify-state'), reason || note || '');
    if (hadFocus && noticeSwitch.disabled) {
      byId('jobs-panel').focus();
    }
  }

  // False when the browser has the constructor but refuses it (Android Chrome).
  function show(title, options, onClick) {
    try {
      var notice = new window.Notification(title, options);
      notice.onclick = function () {
        window.focus();
        if (onClick) {
          onClick();
        }
        notice.close();
      };
      return true;
    } catch (constructorError) {
      isConstructorBroken = true;
      render();
      return false;
    }
  }

  // A notification that opens hash, when this page is hidden and the user wants them; tag may be ''.
  function notify(title, body, hash, tag) {
    if (document.hidden && isOn()) {
      show(title, { body: body, tag: tag }, function () {
        webui.closeActivity();
        window.location.hash = hash;
      });
    }
  }

  // The tag names the run of the program too, because job ids can repeat after days. Classifications share one tag, so a run of
  // pictures in another tab shows one notification at a time.
  function jobTag(job) {
    return job.kind === 'classify' ? 'webui-classify' : 'webui-' + webui.system.started_ms + '-' + job.id;
  }

  webui.jobs.subscribe(function (store, changes) {
    if (!document.hidden || !changes.length || !isOn()) {
      return;
    }
    // What another tab stored as seen may not have reached this one yet.
    store.mergeStoredActivity();
    var unseenJobs = store.unseen();
    changes.forEach(function (change) {
      var job = change.job;
      var isLeftOut = leftOutTests.some(function (test) { return test(job.id); });
      if (unseenJobs.indexOf(job) >= 0 && !isLeftOut) {
        notify(job.title, job.state === 'failed' ? 'Failed. ' + job.error : 'Finished.', webui.jobLinkHash(job),
          jobTag(job));
      }
    });
  });

  // The question has to come straight from the user's action.
  noticeSwitch.addEventListener('change', async function () {
    pendingQuestion = null;
    if (!noticeSwitch.checked) {
      setChoice('off');
      render();
      return;
    }
    var question = {};
    pendingQuestion = question;
    webui.setTextIfChanged(byId('jobs-notify-state'), '');
    try {
      await window.Notification.requestPermission();
    } catch (permissionError) {
      // The permission itself tells the outcome.
    }
    if (pendingQuestion !== question) {
      return;
    }
    pendingQuestion = null;
    var isGranted = window.Notification.permission === 'granted';
    setChoice(isGranted && show('Notifications are on.', { tag: 'webui-on' }) ? 'on' : 'off');
    render(isGranted ? '' : DISMISSED_TEXT);
  });
  byId('jobs-panel').addEventListener('show.bs.offcanvas', function () {
    render();
  });
  render();

  webui.jobNotices = {
    notify: notify,
    // isLeftOut(jobId): the caller reports the end of these jobs itself, with notify.
    leaveOut: function (isLeftOut) {
      leftOutTests.push(isLeftOut);
    }
  };
})();
