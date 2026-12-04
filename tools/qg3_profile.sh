#!/bin/bash
# QG3 profile runs of one checkpoint: decode (18-token prompt, 256 tokens,
# --greedy) and window-64 prefill (PROMPT_FILE, 16 tokens), each under
# --profile + NEURAL_OPENCL_EVENT_PROFILE=1 (P1), --profile (P3) and
# --profile-sync (P2). Logs: OUTDIR/{dec,pf64}_{event,prof,sync}.err
# usage: tools/qg3_profile.sh MODEL_DIR OUTDIR PROMPT_FILE [EXTRA FLAGS...]
set -u
MODEL=$1; OUT=$2; PROMPT_FILE=$3; shift 3
BIN=${BIN:-bin/x86_64-linux/bin/ChatTerminal}
mkdir -p "$OUT"
SHORT="Write a short story about a lighthouse keeper."
LONG=$(cat "$PROMPT_FILE")
run() {  # NAME ENV PROMPT TOKENS FLAGS...
  local name=$1 envset=$2 prompt=$3 tokens=$4; shift 4
  env $envset "$BIN" "$MODEL" -p "$prompt" --int4 --gpu --greedy --stats \
    --max-new-tokens "$tokens" "$@" > "$OUT/$name.out" 2> "$OUT/$name.err"
  echo "$name exit $? $(grep -E '^\[stats\] (output|input):' "$OUT/$name.err" | tr '\n' ' ')"
}
run dec_event NEURAL_OPENCL_EVENT_PROFILE=1 "$SHORT" 256 --prefill-window 0 --profile "$@"
run dec_prof  "" "$SHORT" 256 --prefill-window 0 --profile "$@"
run dec_sync  "" "$SHORT" 256 --prefill-window 0 --profile-sync "$@"
run pf64_event NEURAL_OPENCL_EVENT_PROFILE=1 "$LONG" 16 --prefill-window 64 --profile "$@"
run pf64_prof  "" "$LONG" 16 --prefill-window 64 --profile "$@"
run pf64_sync  "" "$LONG" 16 --prefill-window 64 --profile-sync "$@"
