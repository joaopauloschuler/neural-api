# NeuralCoder

NeuralCoder is a terminal coding agent in Free Pascal. A language model works on
a task by writing shell commands; NeuralCoder runs them, sends the output back
and repeats until the model gives its final answer. There is no function
calling: a tool is an executable that the commands call. The model is a local
checkpoint loaded by this library, or a model of an OpenAI-style or Anthropic
server.

## Build

```
lazbuild neuralcoder/NeuralCoder.lpi
lazbuild neuralcoder/nctree.lpi
lazbuild neuralcoder/ncedit.lpi
lazbuild neuralcoder/ncmsg.lpi
lazbuild neuralcoder/ncshow.lpi
```

The five programs go to `bin/<cpu>-<os>/bin/`. NeuralCoder finds its tools
beside itself. Each program has a `--selftest`.

## Run

```
NeuralCoder /path/to/model
NeuralCoder --provider openai --endpoint http://localhost:8080/v1 --model NAME
NeuralCoder --provider anthropic
```

`-p "task"`, or a task piped into stdin, runs one task and ends with a line on
stderr about its steps and its input and output tokens; otherwise an interactive session
starts. `--help` lists all options.

## Prompt cache and token counts

Each step sends the whole conversation again. For `--provider anthropic`, NeuralCoder asks
the server to cache it, so that a step pays the full price only for what is new.

- `--prompt-cache on`: the default for the API of Anthropic itself. The cache
  lasts 5 minutes from the last request. Writing to it costs 1.25 times the input price,
  reading a tenth or less.
- `--prompt-cache 1h`: it lasts an hour, and writing costs twice the input price. For
  sessions with long pauses between the tasks.
- `--prompt-cache off`: the default with another `--endpoint`, because such a server may
  refuse the `cache_control` fields. Give `on` or `1h` when it takes them.

A short conversation is not cached: the shortest one is 512 to 4096 tokens, by model. After
`/cd`, `/model`, a reduction of the context, the removal of old output files or a change
of the pictures, the next request writes at least a part of the conversation to the cache
again.

```
Steps: 4 | In: 2,100 | Cached: 18,300 | Cache write: 1,900 | Out: 810 | Total: 23,110
```

`In` is the input outside of the cache, `Cached` was read from it and `Cache write` written
to it. `Total` is the sum of all four: the tokens processed, not their price. A cache
count of 0 is left out. `Cached` also appears for an OpenAI-style server that reports it.

## Tags of the model

| Tag | Effect |
| --- | --- |
| `<runcode>` | runs shell commands in the working directory |
| `<savetofile filename="...">` | writes a file |
| `<appendtofile filename="...">` | appends to a file |
| `<replaceinfile filename="..."><old>...</old><new>...</new>` | replaces one text of a file |
| `<final_answer>` | ends the turn with the answer |

The texts between the tags are taken as they are, line breaks included, up to the first
closing tag; only `<replaceinfile>` has a rule for line breaks, see below. A reply runs
its `<savetofile>` tags first, then the other file tags in their order, then the
commands. After a file tag that fails, nothing else of the reply runs; what was written
before it stays.

`<replaceinfile>` changes a file only when the old text occurs in it exactly once. The
match is exact; only in a file with CRLF line breaks, those of both texts count as CRLF.
Otherwise the model is told how often and at which lines the text occurs, or which line
comes closest. `startline="N"` says in which line the old text starts, and `endline="N"`
which line it may not pass: a match elsewhere does not count. The lines are those that
the file had before the first `<replaceinfile>` of the reply. An empty `<new></new>`
deletes. The tag refuses a file with a NUL byte or more than 64 MB, and texts that would
join two lines only because a line break is missing in the new one.

One line break right after `<old>` or `<new>` is not part of the text, so the tags may
stand on lines of their own; the old text then matches only from the start of a line. When
only one of the two texts is written this way, the line break before its closing tag makes
no difference. The last line break of the old text also matches the end of a file that has
none there, and the file keeps its end.

A file may quote these tags, so its text may end too early and the rest of it look like
commands. Nothing of a reply with file tags is written or run when:

- text follows its `<runcode>` or `<final_answer>` block. NeuralCoder reads on behind the
  block to see this;
- a closing tag of a file tag is left over anywhere behind that file, or the one that ends
  a file has backticks on both sides;
- a `<replaceinfile>` holds more than its two texts, or a `<replaceinfile>` tag;
- the token limit cut the reply behind a file, other than inside the next file tag.

The model is told why, and to write `<@/` for the `</` of such tags and to put them right
with a command. Two cases look like what the model means and are not refused:

- a quoted closing tag without backticks and, behind it, a quoted opening tag of the same
  kind. Both files are written, or asked for; quoted commands still do not run;
- a quoted closing tag without backticks in a reply that lacks the real one. The shortened
  file is written, and a quoted block at the very end runs, or each is asked for.

The new content goes to a temporary file in the same folder, which then takes the place of
the old one, so a full disk leaves the old file. A file with several hard links, of another
user or in a folder that cannot be written is changed in place, as `<savetofile>` does.

When a reply without a tag follows a step, the model may confirm with
`<previous_reply_is_final_answer/>` that this reply was the answer, instead of writing
it again. The confirmation counts only as the whole next reply.

A turn also ends after `--max-steps` replies, or when the model writes the same reply
without a tag three times in a row.

## Approval

NeuralCoder shows each command block and each file write and asks before it
acts. For a file it says whether it is created or replaced, with the line counts. For a
`<replaceinfile>` it shows the removed (`-`) and added (`+`) lines, up to 40 before `f`
shows all, and says so when they differ only in blanks. Control characters, invisible ones
and blanks other than the space, tab and line break are shown as escapes. When the file
changes before the answer, nothing is written. `--auto-approve on` or `/auto-approve on` stops the questions.

## Interactive session

- `!CMD` runs a command; `!!CMD` also gives its output to the next task;
  `!!!CMD` sends the output to the model at once
- `/auto-approve [on|off]`, `/cd DIR`, `/pwd`, `/model [NAME]`
- `/compress`: the model summarises all but the tasks and the recent steps
- `/clear`, `/undo-steps [N]`, `/session-save FILE`, `/session-load FILE`
- `/show-config` (also lists the tools), `/show-stats`, `/help`, `/exit`
- Ctrl-C stops the running task; a `\` at the end of a line continues it

## Context length

Above 75% of the context length, NeuralCoder shortens the outputs and files of
the old steps, and lets the model summarise these steps when that is not enough.
The first task, the latest task and the recent steps stay: as many of the last 40
steps as fit in 37.5% of the context length, and at least the last one, whose
output is shortened when it alone is larger. The request for a summary asks for no
reasoning, or for low effort, and limits the reply to 12.5% of the context length.
When there is no summary and the context is 90% full, a note takes the place of the
old steps. A local model has the length of
`--ctx`; for a provider give `--context-length N`. Without it nothing is reduced
unless you type `/compress`, which then keeps the last 40 steps.

## Long outputs

The model gets at most 10% of the context length of one command output, counted with 3
bytes per token: from 4000 to 40000 bytes, and 20000 when the context length is
unknown. Of a longer output it gets the head and the tail. Between them stand the range
of the lines left out and up to 20 lines from it that look like failures, with their
line numbers and up to an eighth of the limit; only the first 32 MB left out are
searched for them. A line looks like a failure when it has:

- a word such as error, failed, fatal, exception, panic or traceback, without a count
  of zero (`0 errors`) and not as a part of a file name or an option;
- `not ok`, a cross or the `E   ` of pytest at its start;
- `segmentation fault`, `undefined reference to`, `no such file or directory`,
  `permission denied`, `command not found`, `npm ERR!` or the `***` of make;
- a place in a file with a message, `main.go:12:5: ...` or `a.c(12): ...`, that is no
  warning, note or hint.

The whole output goes to a file that the cut names, so that the model can search it.
It is in a temporary folder that only your user can enter and has everything the
command printed, secrets too. Each agent keeps up to 20 such files of up to 32 MB each
and 128 MB together; above that the oldest go until half is left, and the conversation
no longer names them; a saved session names none. `/clear`, `/session-load` and the
end of NeuralCoder, also by Ctrl-C or SIGTERM, remove the files; SIGKILL leaves them.

## Tools

- `nctree [folder] [-d DEPTH] [--no-files] [-s] [--skip-dirs A,B]`: directory
  tree with line counts; `-s` adds the signatures of Pascal files
- `ncedit FILE --old-text TEXT --new-text TEXT [--all]`: replaces one exact text;
  `--old-file` and `--new-file` name files that hold the texts. For scripts; the model
  changes a file with `<replaceinfile>`

To add a tool, put an executable in a directory named in `NEURALCODER_TOOLS`. It
answers `--describe` with one line (its name and what it does) and `--help` with
its usage. NeuralCoder runs every executable of these directories with
`--describe` when it starts, so keep only tools there.

The system prompt also names tmux, xdotool, ImageMagick, tesseract and a
headless browser when they are installed. It names xdotool and shows how to take a
screenshot only when NeuralCoder has a display (`DISPLAY` or `WAYLAND_DISPLAY`).

## Pictures

`ncshow FILE... [--max-side N]` shows PNG, JPEG, BMP and GIF files to the model: the
pictures go with the output of the command block. **This sends the picture to the
model provider.** Text that a command prints never attaches anything.

- `--pictures on|off`: on by default for anthropic, off for openai, because an
  OpenAI-style server does not tell whether its model takes pictures. A local
  Qwen3.5 or Gemma 4 / MedGemma 2 checkpoint with a vision tower takes them unless
  `--no-vision` or `--pictures off` is given; other local models take none.
  Without pictures the system prompt leaves `ncshow` out.
- A picture is scaled down to a longest side of 1568 pixels, or of `--max-side N`,
  up to 8000. It is sent as PNG of up to 7.5 MB, with transparent parts in white.
  `ncshow` refuses a file of more than 50 million pixels.
- A command block shows up to 4 pictures. When the conversation holds more than 8,
  only the newest 4 stay; a line in the text names the others.
- `!!ncshow FILE` and `!!!ncshow FILE` show a picture yourself; `/undo-steps` takes a
  picture out with its step. A session file keeps the text about a picture only.

## Messages between agents

With a name in `NEURALCODER_AGENT_NAME`, the system prompt tells the model how to
exchange messages with other agents through the tool `ncmsg`. A message is a file
in a folder that the agents share. The format is the one of bpsa
(beyond-python-smolagents), so agents of both programs can share a folder. Each
name belongs to one agent per folder.

- `ncmsg send --to AGENT|all [TEXT]`: sends a message; without `TEXT`, from stdin
- `ncmsg new [--peek]`: prints the messages not read yet
- `ncmsg wait [--timeout S] [--peek]`: waits for one, 90 seconds by default;
  exit code 3 on a timeout
- `ncmsg reset --to AGENT|all`: asks a listening agent to start afresh; it
  answers with a message that starts with `Reset done:`
- `ncmsg start [--count N] [--directory DIR] [--group-folder FOLDER]...
  [--max-members M]` (Linux): starts agents and waits until they listen; exit
  code 2 when only some of them do
- `ncmsg stop AGENT|all` (Linux): ends NeuralCoder agents that you started
- `ncmsg list [--all]`, `ncmsg status [--all]`: the agents in the folder that an
  agent started, and what they are doing

`--name` and `--folder` replace the two variables; with several folders
`--folder` is needed. `new` and `wait` print up to 9000 bytes of messages, name
the file of a longer message instead of its text, and leave the rest unread.

### Listeners

`NeuralCoder listen MODEL` (or `--provider ...`) works without a user: the new
messages are its next task, messages that arrive meanwhile reach the model
between two steps, and nobody reads its final answers. It needs a name, a message
folder and auto-approve on. It prints `Listening for messages: agent NAME, ...`
once it waits; SIGTERM ends it. Two agents that answer each other can go on for
ever: `NEURALCODER_MAX_SESSION_TOKENS` limits the input and output tokens of each
listener. It warns at 80%, and ends after the run that reaches the limit, with exit
code 1. A server that reports no token counts makes the limit ineffective.

The agents of `ncmsg start` are such listeners, named `NAME-1`, `NAME-2` and so on
after their leader, with their output in `NAME-1.log` in the message folder. **They
act on every message without asking anybody**: whoever can write to the folder
gives them tasks. They read only the message folder unless `--group-folder` adds
one, and start no agents themselves unless `--max-members` allows it. An agent that
ends stops the agents it started. While several NeuralCoders with one name run, such
as an agent and one run as a command of it, only the first stops them.

A new agent gets the model, the provider and the engine flags of its leader through
`NEURALCODER_MEMBER_ARGUMENTS`. Set this variable to call `ncmsg start` from your own
shell. Each agent with a local model loads its own copy of it.

The commands of NeuralCoder do not get API keys. When the provider needs one,
`ncmsg start` writes a request into a private folder that exists only while its command
block runs, and NeuralCoder itself starts the agents: under its own name only, and with
its own model and settings. A start that is not complete when the block ends is
cancelled. The key is only in the environment of these processes, never in a file or an
argument; a process of the same user can read it there through `/proc`, as it can for
the leader. You can also start agents from a shell that has the key, with `--name` of the
leader and always the same `--folder`: such starts count and number the agents of that
folder only.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | keys of the providers; commands do not get them |
| `NEURALCODER_AUTO_APPROVE` | `on` or `off`, when `--auto-approve` is not given |
| `NEURALCODER_CONTEXT_LENGTH` | tokens a provider model can hold, when `--context-length` is not given |
| `NEURALCODER_AGENT_NAME` | name of this agent for messages; unset turns them off |
| `NEURALCODER_MESSAGE_FOLDERS` | message folders, one absolute path per line |
| `NEURALCODER_MESSAGE_POLL_SECONDS` | how often a listener looks for messages, default 60 |
| `NEURALCODER_MAX_SESSION_TOKENS` | input (also cached) and output tokens after which a listener ends; unset or 0 for no limit |
| `NEURALCODER_MAX_GROUP_MEMBERS` | agents that this one may have running at one time, default 9; 0 for none |
| `NEURALCODER_MEMBER_ARGUMENTS` | arguments of NeuralCoder for the agents of `ncmsg start`, one per line; NeuralCoder sets it for its commands |
| `NEURALCODER_TOOLS` | directories with your own tools, separated as in `PATH` |
| `SSL_CERT_FILE` | file of trusted certificates for https servers |
