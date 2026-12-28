#!/usr/bin/env bash
# Downloads the prebuilt NeMo-Speech.cpp binary into vendor/ and verifies its SHA-256.
#
#   ./download-vendor.sh            # NeMo-Speech.cpp 0.3.1 linux-x86_64-cuda
#   ./download-vendor.sh --cpu-wheel # also fetch PyPI's CPU-only ptts wheel
#   ./download-vendor.sh --build-wheel # build the CUDA ptts wheel from source
#
# The CUDA-enabled ptts wheel in vendor/wheels/ is built locally (see README,
# "Phonon on the GPU") and is not published online, so it cannot be downloaded;
# use --build-wheel to produce it or --cpu-wheel for PyPI's CPU-only wheel.
# --build-wheel uses PTTS_SRC, CUDA_HOME, CUDARC_CUDA_VERSION, CUDA_COMPUTE_CAP
# and PTTS_PYTHON from the environment or an untracked .env file.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .env ]]; then
  set -a
  . ./.env
  set +a
fi

VERSION=0.3.1
ARCHIVE_NAME=nemo-speech-$VERSION-linux-x86_64-cuda.tar.gz
BASE_URL=https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v$VERSION
ARCHIVE=vendor/dl/$ARCHIVE_NAME
SHA_FILE=$ARCHIVE.sha256
EXPECTED_SHA=b9e5e436bb0e1b1958f1a1ddaacf99f68631f0dde7cfb11ecba33464b4f6396a
WHEEL_CPU=ptts-0.8.5-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
WHEEL_CPU_SHA=21774eaaefb68a972b2472a8e7984492b6a580c560b1387862b96b35908b2280
WANT_CPU_WHEEL=0
WANT_BUILD_WHEEL=0

usage() {
  cat <<'EOF'
Usage: ./download-vendor.sh [--cpu-wheel] [--build-wheel] [--help]

  --cpu-wheel    download PyPI's CPU-only ptts 0.8.5 wheel (CUDA unavailable)
  --build-wheel  build the CUDA ptts wheel from $PTTS_SRC
  --help         show this message
EOF
}

for arg in "$@"; do
  case "$arg" in
    --cpu-wheel)   WANT_CPU_WHEEL=1 ;;
    --build-wheel) WANT_BUILD_WHEEL=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown option: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
  esac
done

log() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

fetch() {  # URL DEST [SHA256]
  local url=$1 dest=$2 expected=${3:-} tmp="$2.part"
  mkdir -p "$(dirname "$dest")" || die "cannot create $(dirname "$dest")"

  if [[ -f $dest ]]; then
    if [[ -z $expected ]] || [[ $(sha256sum "$dest" | awk '{print $1}') == "$expected" ]]; then
      echo "  ok (cached): $dest"
      return 0
    fi
    log "checksum mismatch for $(basename "$dest"), re-downloading"
    rm -f "$dest"
  fi

  log "downloading $(basename "$dest")"
  if [[ -s $tmp ]]; then
    if ! curl -fL --retry 3 --retry-delay 2 -C - -o "$tmp" "$url"; then
      echo "  resume failed, starting over"
      rm -f "$tmp"
      curl -fL --retry 3 --retry-delay 2 -o "$tmp" "$url"
    fi
  else
    curl -fL --retry 3 --retry-delay 2 -o "$tmp" "$url"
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

log "NeMo-Speech.cpp $VERSION (linux-x86_64-cuda)"
fetch "$BASE_URL/$ARCHIVE_NAME.sha256" "$SHA_FILE"
fetch "$BASE_URL/$ARCHIVE_NAME" "$ARCHIVE" "$EXPECTED_SHA"
grep -q "$EXPECTED_SHA" "$SHA_FILE" || die "$SHA_FILE does not match the pinned checksum"
(cd vendor/dl && sha256sum --check "$ARCHIVE_NAME.sha256")

if [[ ! -x vendor/nemo-speech-$VERSION-linux-x86_64-cuda/bin/nemo-speech ]]; then
  log "extracting $ARCHIVE_NAME"
  tar -xzf "$ARCHIVE" -C vendor
fi
ln -sfn "nemo-speech-$VERSION-linux-x86_64-cuda" vendor/nemo-speech
echo "  ready: vendor/nemo-speech/bin/nemo-speech"

if (( WANT_CPU_WHEEL )); then
  log "ptts 0.8.5 CPU-only wheel (PyPI)"
  fetch "https://files.pythonhosted.org/packages/45/ef/d6e49dd750ce122b151e9e8e381d535726a804e3ebd8354ab3957e42ce75/$WHEEL_CPU" \
    "vendor/wheels/$WHEEL_CPU" "$WHEEL_CPU_SHA"
  echo "  NOTE: pyproject.toml still points at the CUDA wheel; change [tool.uv.sources] to use"
  echo "        this file, then run: uv lock --refresh-package ptts && uv sync --reinstall-package ptts"
fi

if (( WANT_BUILD_WHEEL )); then
  [[ -n ${PTTS_SRC:-} && -d $PTTS_SRC ]] || \
    die "set PTTS_SRC to your gradium-ai/xn-ptts checkout (tag v0.8.5), e.g. PTTS_SRC=/path/to/xn-ptts"
  CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  CUDARC_CUDA_VERSION=${CUDARC_CUDA_VERSION:-13030}
  CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP:-86}
  PTTS_PYTHON=${PTTS_PYTHON:-python3.14}
  log "building CUDA ptts wheel from $PTTS_SRC"
  (
    cd "$PTTS_SRC"
    PATH="$CUDA_HOME/bin:$PATH" CUDA_HOME="$CUDA_HOME" \
      CUDARC_CUDA_VERSION="$CUDARC_CUDA_VERSION" CUDA_COMPUTE_CAP="$CUDA_COMPUTE_CAP" \
      uvx maturin build --release --features cuda -m ptts-pyo3/Cargo.toml --interpreter "$PTTS_PYTHON"
    cp target/wheels/ptts-*.whl "$OLDPWD/vendor/wheels/"
  )
  uv lock --refresh-package ptts
  uv sync --reinstall-package ptts
fi

if [[ ! -f vendor/wheels/ptts-0.8.5-cp39-abi3-linux_x86_64.whl ]]; then
  echo
  echo "ptts wheel: vendor/wheels/ptts-0.8.5-cp39-abi3-linux_x86_64.whl is missing."
  echo "  rebuild it with ./download-vendor.sh --build-wheel (see README, 'Phonon on the GPU'),"
  echo "  or fetch PyPI's CPU-only wheel with ./download-vendor.sh --cpu-wheel."
fi
