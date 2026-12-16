#!/usr/bin/env bash
#==============================================================================
# Builds the TensorRT engines the GR00T N1.7 TensorRT Edge-LLM bench reads, from
# the LIBERO checkpoint (nvidia/GR00T-N1.7-LIBERO, folder libero_10) in
# data/ckpts/gr00t17/nvidia/libero_10/, in one step: runs Edge-LLM's
# checkpoint-direct builder from the source setup-trt-edge-llm.sh keeps, which
# writes the FP16 visual, vl_backbone and action engines into
# data/benchmarks/gr00t17/libero_10/engines/, next to reference.py's files.
#
# The engines are built on this GPU and run only on it. The build runs in
# engines.partial and takes the folder's place once it is complete; engines
# already there are never overwritten.
#
# Needs the install of benchmarks/scripts/setup-trt-edge-llm.sh
# (TensorRTEdgeLLM_ROOT names another), the checkpoint with the Qwen3-VL
# tokenizer in its tokenizer/ folder, and a Python with the builder's
# dependencies and the TensorRT bindings of the SDK (PYTHON, default python3;
# PYTHONPATH is kept).
#
#   ./benchmarks/gr00t17/scripts/export-trt.sh
#   PYTHON=~/venv/trt/bin/python ./benchmarks/gr00t17/scripts/export-trt.sh
#==============================================================================
set -euo pipefail

[ -n "${HOME:-}" ] || { echo "HOME is not set" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/vai"
PYTHON="${PYTHON:-python3}"
CHECKPOINT_NAME=libero_10

CHECKPOINT="$ROOT/data/ckpts/gr00t17/nvidia/$CHECKPOINT_NAME"
ENGINES="$ROOT/data/benchmarks/gr00t17/$CHECKPOINT_NAME/engines"

usage() {
    sed -n '2,/^#===/p' "$0" | sed 's/^#//'
    cat <<USAGE

Options:
  --engine-dir DIR  where the engines go (default: $ENGINES)
  -h, --help        this text
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --engine-dir)   [ $# -ge 2 ] || { echo "--engine-dir needs a folder" >&2; exit 2; }
                        ENGINES="${2%/}"; shift 2 ;;
        --engine-dir=*) ENGINES="${1#*=}"; ENGINES="${ENGINES%/}"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

#------------------------------------------------------------------------------
# Prerequisites, checked before anything is built
#------------------------------------------------------------------------------
[ "$(uname -s)" = Linux ] || { echo "this build is set up for Linux only" >&2; exit 1; }
[ ! -e "$ENGINES" ] || { echo "engines already exist in $ENGINES: remove the folder to build again" >&2; exit 1; }

SDK="$(readlink -m "${TensorRTEdgeLLM_ROOT:-$CACHE_DIR/TensorRT-Edge-LLM}")"
SRC="$SDK-src"
PLUGIN="$SDK/lib/libNvInfer_edgellm_plugin.so"
[ -f "$PLUGIN" ] && [ -d "$SRC/tensorrt_edgellm" ] || {
    echo "no TensorRT Edge-LLM install with its source at $SDK: run benchmarks/scripts/setup-trt-edge-llm.sh" >&2
    exit 1
}
if ! git -C "$SRC" apply --reverse --check "$ROOT/benchmarks/gr00t17/scripts/trt-vl-backbone.patch" 2>/dev/null; then
    echo "missing GR00T decoder fixes in $SRC: rerun benchmarks/scripts/setup-trt-edge-llm.sh" >&2
    exit 1
fi

for file in config.json model.safetensors.index.json processor_config.json statistics.json embodiment_id.json; do
    [ -f "$CHECKPOINT/$file" ] || { echo "missing $CHECKPOINT/$file (see benchmarks/gr00t17/README.md)" >&2; exit 1; }
done
# The Hub checkpoint has no tokenizer, and Edge-LLM's builder reads it from the checkpoint folder.
for file in tokenizer.json tokenizer_config.json preprocessor_config.json; do
    [ -f "$CHECKPOINT/tokenizer/$file" ] || {
        echo "missing $CHECKPOINT/tokenizer/$file; stage the Qwen3-VL tokenizer:" >&2
        echo "  hf download Qwen/Qwen3-VL-2B-Instruct --local-dir \"$CHECKPOINT/tokenizer\" \\" >&2
        echo "      tokenizer.json tokenizer_config.json preprocessor_config.json chat_template.json merges.txt vocab.json" >&2
        exit 1
    }
done

command -v "$PYTHON" >/dev/null 2>&1 || { echo "$PYTHON not found: set PYTHON" >&2; exit 1; }
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -c 'import tensorrt, tensorrt_edgellm.builder.core.builder' || {
    echo "$PYTHON cannot run Edge-LLM's builder: set PYTHON to an environment with its dependencies" >&2
    echo "and the TensorRT bindings of the SDK (see benchmarks/SETUP.md)" >&2
    exit 1
}

# An interrupted build is removed, so the next run starts it over.
PARTIAL="$ENGINES.partial"
trap 'rm -rf "$PARTIAL"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=============================================================="
echo " GR00T N1.7 $CHECKPOINT_NAME -> TensorRT engines (FP16)"
echo " checkpoint: $CHECKPOINT"
echo " Edge-LLM:   $SDK"
echo " python:     $(command -v "$PYTHON")"
echo " engines:    $ENGINES"
echo "=============================================================="

#------------------------------------------------------------------------------
# 1. Build
#------------------------------------------------------------------------------
echo "[1/1] building (GPU, a few minutes)..."
rm -rf "$PARTIAL"
mkdir -p "$(dirname "$ENGINES")"
EDGELLM_PLUGIN_PATH="$PLUGIN" "$PYTHON" -m tensorrt_edgellm.builder.cli \
    --model-dir "$CHECKPOINT" --engine-dir "$PARTIAL" --components all \
    --plugin-path "$PLUGIN" --max-input-len 1024 --max-batch-size 1
mv "$PARTIAL" "$ENGINES"

echo
echo "engines built in $ENGINES"
