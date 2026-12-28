#!/usr/bin/env bash
# Downloads the model files speakbench uses and verifies their SHA-256 hashes.
# Re-running skips files whose checksum already matches; interrupted downloads resume.
#
#   ./download-checkpoints.sh            # Phonon (TTS), Parakeet (STT), Gemma (LLM)
#   ./download-checkpoints.sh --voices   # also cache the 10 default Phonon voices
#
# Environment:
#   HF_TOKEN    required for gradium/phonon-40m-multilingual (gated: accept its
#               terms on huggingface.co, or run `hf auth login` first)
#   HF_ENDPOINT optional Hugging Face mirror (default https://huggingface.co)
#   MODEL_DIR   where large local weights live (default $HOME/models)
#   LLM_DIR     where llama.cpp GGUFs live (default $MODEL_DIR, matching servers.sh)
#
# Machine-specific values can also be put in an untracked .env file (see README).
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .env ]]; then
  set -a
  . ./.env
  set +a
fi

MODEL_DIR=${MODEL_DIR:-$HOME/models}
LLM_DIR=${LLM_DIR:-$MODEL_DIR}
HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
PHONON_DIR=$PWD/checkpoints/phonon-40m-multilingual
WANT_VOICES=0

usage() {
  cat <<'EOF'
Usage: ./download-checkpoints.sh [--voices] [--help]

  --voices    warm the Hugging Face cache with the 10 default Phonon voices
  --help      show this message
EOF
}

for arg in "$@"; do
  case "$arg" in
    --voices)  WANT_VOICES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown option: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
  esac
done

log() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

hf_file() {  # REPO REVISION FILENAME
  printf '%s/%s/resolve/%s/%s' "$HF_ENDPOINT" "$1" "$2" "$3"
}

fetch() {  # URL DEST [SHA256]
  local url=$1 dest=$2 expected=${3:-} tmp="$2.part"
  mkdir -p "$(dirname "$dest")" || \
    die "cannot create $(dirname "$dest") (is the drive mounted? override LLM_DIR or MODEL_DIR)"

  if [[ -f $dest ]]; then
    if [[ -z $expected ]] || [[ $(sha256sum "$dest" | awk '{print $1}') == "$expected" ]]; then
      echo "  ok (cached): $dest"
      return 0
    fi
    log "checksum mismatch for $(basename "$dest"), re-downloading"
    rm -f "$dest"
  fi

  local hdr=()
  if [[ -n ${HF_TOKEN:-} && $url == "$HF_ENDPOINT"* ]]; then
    hdr=(-H "Authorization: Bearer $HF_TOKEN")
  fi

  log "downloading $(basename "$dest")"
  if [[ -s $tmp ]]; then
    if ! curl -fL --retry 3 --retry-delay 2 -C - "${hdr[@]}" -o "$tmp" "$url"; then
      echo "  resume failed, starting over"
      rm -f "$tmp"
      curl -fL --retry 3 --retry-delay 2 "${hdr[@]}" -o "$tmp" "$url"
    fi
  else
    curl -fL --retry 3 --retry-delay 2 "${hdr[@]}" -o "$tmp" "$url"
  fi

  if [[ -n $expected ]]; then
    local got
    got=$(sha256sum "$tmp" | awk '{print $1}')
    [[ $got == "$expected" ]] || {
      rm -f "$tmp"
      die "SHA-256 mismatch for $(basename "$dest"): got $got, expected $expected"
    }
  fi
  mv -f "$tmp" "$dest"
}

# Phonon 40m multilingual (TTS). The weights are kept in ~/models and symlinked
# into checkpoints/phonon-40m-multilingual, as expected by speakbench/config.py.
log "Phonon 40m multilingual (TTS)"
if [[ -z ${HF_TOKEN:-} && ! -f "$MODEL_DIR/phonon-40m-multilingual/model.q8.gguf" ]]; then
  echo "  note: this repo is gated on Hugging Face; set HF_TOKEN if the download fails."
fi
PHONON_REPO=gradium/phonon-40m-multilingual
fetch "$(hf_file "$PHONON_REPO" main config.json)" \
  "$PHONON_DIR/config.json" \
  e312ab694d5ec1f79ccea520a2eeec989969ce07e9b4189ae7e9ad8e035ef82e
fetch "$(hf_file "$PHONON_REPO" main tokenizer.json)" \
  "$PHONON_DIR/tokenizer.json" \
  a5e8c6060bf927ed367314f21355148fdf4acff6fadb94e49c86bc7182449433
fetch "$(hf_file "$PHONON_REPO" main default-voice.safetensors)" \
  "$PHONON_DIR/default-voice.safetensors" \
  dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a
PHONON_WEIGHTS=$MODEL_DIR/phonon-40m-multilingual/model.q8.gguf
fetch "$(hf_file "$PHONON_REPO" main model.q8.gguf)" \
  "$PHONON_WEIGHTS" \
  96fa067813244e0c6c5997b98ec2596b65ec8574b14916b48e97db056ff97e27
ln -sfn "$PHONON_WEIGHTS" "$PHONON_DIR/model.q8.gguf"

# Parakeet TDT 0.6B v3 (STT): NVIDIA's GGUF for NeMo-Speech.cpp, pinned by
# vendor/nemo-speech/share/nemo-speech/model-index.json.
log "Parakeet TDT 0.6B v3 (STT, NeMo-Speech.cpp GGUF)"
fetch "$(hf_file nvidia/parakeet-tdt-0.6b-v3 541d1f99c6b0c3cd0b11a95167540bb8edefd82b parakeet-tdt-0.6b-v3.q8_0.gguf)" \
  "$MODEL_DIR/parakeet-tdt-0.6b/parakeet-tdt-0.6b-v3.q8_0.gguf" \
  e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e

# Gemma 4 E2B (LLM), the default in servers.sh.
log "Gemma 4 E2B (LLM)"
fetch "$(hf_file unsloth/gemma-4-E2B-it-GGUF main gemma-4-E2B-it-UD-Q4_K_XL.gguf)" \
  "$LLM_DIR/gemma-4-e2b/gemma-4-E2B-it-UD-Q4_K_XL.gguf" \
  b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32

if (( WANT_VOICES )); then
  log "Caching the 10 default Phonon voices"
  uv run python - <<'PY'
import ptts
from speakbench.config import LANGUAGES, PHONON_CHECKPOINT

ptts.catalog_voices()
tts = ptts.TTS(str(PHONON_CHECKPOINT), lang="en", quant="q8")
for lang in LANGUAGES.values():
    for name in (lang.female_voice, lang.male_voice):
        tts.synth("Hi.", voice=name)
        print("  cached", name)
PY
fi

echo "Done. Start the servers with: ./servers.sh"
