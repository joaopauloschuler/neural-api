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
```

The four programs go to `bin/<cpu>-<os>/bin/`. NeuralCoder finds its tools
beside itself. Each program has a `--selftest`.

## Run

```
NeuralCoder /path/to/model
NeuralCoder --provider openai --endpoint http://localhost:8080/v1 --model NAME
NeuralCoder --provider anthropic
```

`-p "task"`, or a task piped into stdin, runs one task and ends; otherwise an
interactive session starts. `--help` lists all options.

## Tags of the model

| Tag | Effect |
| --- | --- |
| `<runcode>` | runs shell commands in the working directory |
| `<savetofile filename="...">` | writes a file |
| `<appendtofile filename="...">` | appends to a file |
| `<final_answer>` | ends the turn with the answer |

## Approval

NeuralCoder shows each command block and each file write and asks before it
acts. `--auto-approve on` or `/auto-approve on` stops the questions.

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
output is shortened when it alone is larger. A local model has the length of
`--ctx`; for a provider give `--context-length N`. Without it nothing is reduced
unless you type `/compress`, which then keeps the last 40 steps.

## Tools

- `nctree [folder] [-d DEPTH] [--no-files] [-s] [--skip-dirs A,B]`: directory
  tree with line counts; `-s` adds the signatures of Pascal files
- `ncedit FILE --old OLDFILE --new NEWFILE [--all]`: replaces one exact text;
  `--old-text` and `--new-text` take short texts directly

To add a tool, put an executable in a directory named in `NEURALCODER_TOOLS`. It
answers `--describe` with one line (its name and what it does) and `--help` with
its usage. NeuralCoder runs every executable of these directories with
`--describe` when it starts, so keep only tools there.

The system prompt also names tmux, xdotool, ImageMagick, tesseract and a
headless browser when they are installed.

## Messages between agents

With a name in `NEURALCODER_AGENT_NAME`, the system prompt tells the model how to
exchange messages with other agents through the tool `ncmsg`. A message is a file
in a folder that the agents share. The format is the one of bpsa
(beyond-python-smolagents), so agents of both programs can share a folder. Each
name belongs to one agent per folder.

- `ncmsg send --to AGENT|all [TEXT]`: sends a message; without `TEXT`, from stdin
- `ncmsg new [--peek]`: prints the messages not read yet
- `ncmsg wait [--timeout S] [--peek]`: waits for one; exit code 3 on a timeout
- `ncmsg reset --to AGENT|all`: asks a listening agent to start afresh
- `ncmsg list [--all]`, `ncmsg status [--all]`: the agents in the folder that an
  agent started

`--name` and `--folder` replace the two variables; with several folders
`--folder` is needed. `new` and `wait` print up to 9000 bytes of messages, name
the file of a longer message instead of its text, and leave the rest unread.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | keys of the providers; commands do not get them |
| `NEURALCODER_AUTO_APPROVE` | `on` or `off`, when `--auto-approve` is not given |
| `NEURALCODER_CONTEXT_LENGTH` | tokens a provider model can hold, when `--context-length` is not given |
| `NEURALCODER_AGENT_NAME` | name of this agent for messages; unset turns them off |
| `NEURALCODER_MESSAGE_FOLDERS` | message folders, one absolute path per line |
| `NEURALCODER_TOOLS` | directories with your own tools, separated as in `PATH` |
| `SSL_CERT_FILE` | file of trusted certificates for https servers |
