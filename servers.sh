#!/usr/bin/env bash
# Starts the two servers speakbench talks to; Ctrl-C stops both.
#
#   ./servers.sh                   Gemma 4 E2B (LLM) + Parakeet on NeMo-Speech.cpp (STT)
#   LLM=/path/to/model.gguf ./servers.sh
#   STT=speechcpp ./servers.sh     Parakeet on speech.cpp instead (its own GGUF, fetched once)
set -euo pipefail
cd "$(dirname "$0")"
# Local machine overrides live in an untracked .env file (see README, "Configuration").
if [[ -f .env ]]; then
  set -a
  . ./.env
  set +a
fi

MODEL_DIR=${MODEL_DIR:-$HOME/models}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
LLM_DIR=${LLM_DIR:-$MODEL_DIR}
case "${LLM:-gemma}" in
  gemma)   LLM_MODEL=$LLM_DIR/gemma-4-e2b/gemma-4-E2B-it-UD-Q4_K_XL.gguf ;;
  *.gguf)  LLM_MODEL=$LLM ;;
  *) echo "LLM must be gemma or a .gguf path" >&2; exit 2 ;;
esac
LLM_PORT=${LLM_PORT:-9931}
LLM_CTX=${LLM_CTX:-131000}

STT_PORT=${STT_PORT:-8091}
ASR_MODEL=${ASR_MODEL:-$MODEL_DIR/parakeet-tdt-0.6b/parakeet-tdt-0.6b-v3.q8_0.gguf}
NEMO_SPEECH=${NEMO_SPEECH:-$PWD/vendor/nemo-speech/bin/nemo-speech}
SPEECH_CPP=${SPEECH_CPP:-speech}

mkdir -p logs
pids=()
cleanup() {
  trap - EXIT INT TERM
  ((${#pids[@]})) && kill "${pids[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "LLM: $(basename "$LLM_MODEL") on :$LLM_PORT (logs/llm.log)"
"$LLAMA_SERVER" --alias local -m "$LLM_MODEL" -fa on --fit on -c "$LLM_CTX" -np 1 -ngl 99 \
  --port "$LLM_PORT" >logs/llm.log 2>&1 &
pids+=($!)

case "${STT:-nemo}" in
  nemo)
    echo "STT: $(basename "$ASR_MODEL") on NeMo-Speech.cpp :$STT_PORT (logs/stt.log)"
    # Given a local model file it never downloads; with no PATH it cannot even find curl to try.
    env PATH=/nonexistent "$NEMO_SPEECH" serve --asr-model "$ASR_MODEL" --port "$STT_PORT" --no-ui \
      >logs/stt.log 2>&1 &
    ;;
  speechcpp)
    echo "STT: parakeet-tdt-0.6b-v3:q8_0 on speech.cpp :$STT_PORT (logs/stt.log)"
    "$SPEECH_CPP" serve parakeet-tdt-0.6b-v3:q8_0 --port "$STT_PORT" --device gpu >logs/stt.log 2>&1 &
    ;;
  *) echo "STT must be nemo or speechcpp" >&2; exit 2 ;;
esac
pids+=($!)

wait_ready() {  # NAME URL PID
  for _ in $(seq 1 300); do
    curl -sf -m 1 "$2/health" >/dev/null && { echo "  $1 ready at $2"; return 0; }
    kill -0 "$3" 2>/dev/null || { echo "  $1 exited, see logs/" >&2; return 1; }
    sleep 1
  done
  echo "  $1 not ready after 300 s, see logs/" >&2
  return 1
}
wait_ready LLM "http://127.0.0.1:$LLM_PORT" "${pids[0]}"
wait_ready STT "http://127.0.0.1:$STT_PORT" "${pids[1]}"
echo "Ready. In another terminal: uv run speakbench --lang fr   (Ctrl-C here stops both servers)"

wait -n "${pids[@]}"
echo "A server exited, see logs/" >&2
exit 1
