/*
 * kept-table.js -- the finished tables of one kind of job (webui.keptTable), for a screen whose tables live only in the
 * job list of the server. No table goes from the page while it is open. See docs/CLIENT.md "Kept tables".
 */
(function () {
  'use strict';

  var webui = window.webui;

  // options: jobKind; path, whose "/<job id>" answers a table; isShown() of the screen; draw(reply, isAskedByUser) after
  // another table took the place of the shown one; onChange() after each reading.
  function create(options) {
    var tables = [];          // newest first: {jobId, reply, isSaved}; the job id is 0 after a restart
    var shown = null;         // one of tables
    var problem = '';
    var refusedIds = {};      // jobs whose table the server refused
    var isReading = false;
    var serverRun = 0;        // an answer from before a restart is dropped

    // The ended jobs with rows that the server still lists, newest first.
    function jobsWithTable() {
      return webui.jobs.jobs.filter(function (job) {
        return job.kind === options.jobKind && !webui.isActiveJob(job) && job.result && job.result.row_count > 0;
      });
    }

    function show(table, isAskedByUser) {
      shown = table;
      problem = '';
      options.draw(table.reply, isAskedByUser);
    }

    function readJob(job, tablePos, isAskedByUser) {
      var run = serverRun;
      isReading = true;
      webui.api.get(options.path + '/' + job.id).then(function (reply) {
        if (run === serverRun) {
          var table = { jobId: job.id, reply: reply, isSaved: false };
          tables.splice(tablePos, 0, table);
          show(table, isAskedByUser);
        }
      }, function (error) {
        if (run !== serverRun) {
          return;
        }
        // Without contact the next update of the jobs asks again.
        if (!error.isConnectionError) {
          refusedIds[job.id] = true;
        }
        if (!error.isConnectionError || isAskedByUser) {
          problem = error.message;
        }
      }).then(function () {
        isReading = false;
        options.onChange();
      });
    }

    // Reads the table of the newest ended job that has one, once, while the screen shows.
    function readNewest() {
      var job = jobsWithTable()[0];
      if (options.isShown() && job && !isReading && !refusedIds[job.id] && job.id > (tables.length ? tables[0].jobId : 0)) {
        readJob(job, 0, false);
      }
    }

    // The table before the shown one: {table} on this page, {job} to read from the server, or null.
    function findBefore() {
      var table = tables[tables.indexOf(shown) + 1];
      var job = jobsWithTable().filter(function (listed) {
        return listed.id < shown.jobId && !refusedIds[listed.id];
      })[0];
      return job && !(table && table.jobId >= job.id) ? { job: job } : table ? { table: table } : null;
    }

    // What step() does, for its button: 'before', 'newest', or '' when there is one table.
    function nextStep() {
      return !shown ? '' : findBefore() ? 'before' : shown !== tables[0] ? 'newest' : '';
    }

    // Shows the table before the shown one; after the oldest one the newest.
    function step() {
      if (isReading || !nextStep()) {
        return;
      }
      var before = findBefore();
      if (before && before.job) {
        readJob(before.job, tables.indexOf(shown) + 1, true);
      } else {
        show(before ? before.table : tables[0], true);
        options.onChange();
      }
    }

    function isOnlyHere(table) {
      return webui.jobs.find(table.jobId) === null;
    }

    // Keeps and shows a table the page read itself and the server no longer has.
    function add(reply) {
      tables.unshift({ jobId: 0, reply: reply, isSaved: false });
      show(tables[0], false);
    }

    // The screen calls it on webui:server-restart: the restarted program gives the job ids again.
    function onRestart() {
      serverRun++;
      refusedIds = {};
      problem = '';
      tables.forEach(function (table) {
        table.jobId = 0;
      });
    }

    webui.askBeforeUnload(function () {
      return tables.some(function (table) {
        return !table.isSaved && isOnlyHere(table);
      });
    });

    return {
      shown: function () { return shown; },
      problem: function () { return problem; },
      isNewestShown: function () { return shown === tables[0]; },
      // The server no longer has the shown table.
      isShownOnlyHere: function () { return isOnlyHere(shown); },
      markSaved: function () { shown.isSaved = true; },
      readNewest: readNewest,
      nextStep: nextStep,
      step: step,
      add: add,
      onRestart: onRestart
    };
  }

  webui.keptTable = { create: create };
})();
