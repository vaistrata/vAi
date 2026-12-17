#!/usr/bin/env bash
#==============================================================================
# Exports the IR bundle the pi0.5 OpenVINO bench reads, from the LIBERO
# checkpoint (lerobot/pi05_libero_base) in data/ckpts/pi05/lerobot/3B/, in two steps:
#   1. creates the Python environment export-openvino.py checks for (lerobot 0.6.0,
#      transformers 5.5.4, torch 2.8.0 for the CPU, openvino 2026.5.1) in
#      ${XDG_CACHE_HOME:-~/.cache}/vai/venv-pi05-export, once: the environment
#      export-migraphx.sh makes, with OpenVINO added. Its openvino package ships
#      the C++ runtime the bench builds against; reference.py can run in it too
#   2. runs openvino/export-openvino.py in it: FP16 vision, prefix and step IR into
#      data/benchmarks/pi05/3B/openvino/
#
# The export runs on the CPU and needs no GPU: the bench compiles the graphs on
# its device. The environment is reused; a bundle already there is never
# overwritten.
#
# Needs Python 3.12 with venv (uv is used when found), a C++23 compiler for the
# input helper the export builds from vAi's sources (CXX, else the first of
# g++-15, g++-14, clang++-20..18, clang++, c++ that has C++23), the checkpoint,
# the PaliGemma tokenizer and about 24 GB of RAM for the FP32 checkpoint and its
# conversion. PI05_EXPORT_VENV names another environment.
#
#   ./benchmarks/pi05/scripts/export-openvino.sh
#   ./benchmarks/pi05/scripts/export-openvino.sh -- --skip-openvino-check   # less RAM, no CPU check
#
# Arguments after -- go to export-openvino.py.
#==============================================================================
set -euo pipefail

[ -n "${HOME:-}" ] || { echo "HOME is not set" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/vai"
VENV="${PI05_EXPORT_VENV:-$CACHE_DIR/venv-pi05-export}"
SIZE=3B

# The versions export-openvino.py checks, and the rest of the environment it was run with;
# the same as export-migraphx.sh's, so the two share it.
TORCH_INDEX=https://download.pytorch.org/whl/cpu
TORCH_PACKAGES=(torch==2.8.0 torchvision==0.23.0)
PACKAGES=(lerobot==0.6.0 transformers==5.5.4 onnx==1.19.0 numpy==2.2.6 pillow)
OPENVINO=openvino==2026.5.1
CHECKED="lerobot==0.6.0 transformers==5.5.4 torch==2.8.0 openvino==2026.5.1"

usage() {
    sed -n '2,/^#===/p' "$0" | sed 's/^#//'
    cat <<USAGE

Options:
  -h, --help    this text
USAGE
}

EXPORT_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --)        shift; EXPORT_ARGS=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

CHECKPOINT="$ROOT/data/ckpts/pi05/lerobot/$SIZE"
TOKENIZER="$ROOT/data/tokenizers/paligemma/tokenizer.json"
OUTPUT="$ROOT/data/benchmarks/pi05/$SIZE/openvino"

#------------------------------------------------------------------------------
# Prerequisites, checked before anything is installed or exported
#------------------------------------------------------------------------------
[ "$(uname -s)" = Linux ] || { echo "this export is set up for Linux only" >&2; exit 1; }
for file in model.safetensors config.json; do
    [ -f "$CHECKPOINT/$file" ] || {
        echo "missing $CHECKPOINT/$file (see benchmarks/pi05/README.md)" >&2; exit 1;
    }
done
[ -f "$TOKENIZER" ] || { echo "missing $TOKENIZER (see benchmarks/pi05/README.md)" >&2; exit 1; }

# The input helper uses C++23 explicit object parameters, which g++ 13 lacks.
cxx_ok() {
    command -v "$1" >/dev/null 2>&1 || return 1
    printf 'struct P { constexpr int v(this const P&) { return 0; } };\nstatic_assert(P{}.v() == 0);\n' \
        | "$1" -std=c++23 -fsyntax-only -x c++ - >/dev/null 2>&1
}
if [ -n "${CXX:-}" ]; then
    COMPILER="$CXX"
else
    COMPILER=""
    for candidate in g++-15 g++-14 clang++-20 clang++-19 clang++-18 clang++ c++; do
        if cxx_ok "$candidate"; then COMPILER="$candidate"; break; fi
    done
    [ -n "$COMPILER" ] || { echo "no C++23 compiler found: install g++-14 or clang++-18, or set CXX" >&2; exit 1; }
fi

if [ ! -x "$VENV/bin/python" ]; then
    PYTHON=""
    for candidate in python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1 \
           && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
            PYTHON="$candidate"; break
        fi
    done
    command -v uv >/dev/null 2>&1 || [ -n "$PYTHON" ] || {
        echo "Python 3.12 not found (lerobot 0.6.0 needs it): install python3.12 or uv" >&2; exit 1;
    }
fi

pip_install() {
    if command -v uv >/dev/null 2>&1; then
        uv pip install --quiet --python "$VENV/bin/python" "$@"
    else
        "$VENV/bin/python" -m pip install --quiet "$@"
    fi
}

# An interrupted environment install is removed, so the next run starts it over.
PARTIAL=""
trap '[ -z "$PARTIAL" ] || rm -rf "$PARTIAL"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=============================================================="
echo " pi0.5 $SIZE -> OpenVINO IR bundle (FP16)"
echo " checkpoint: $CHECKPOINT"
echo " python:     $VENV"
echo " C++:        $COMPILER"
echo " bundle:     $OUTPUT"
echo "=============================================================="

#------------------------------------------------------------------------------
# 1. Python environment
#
# The CPU torch goes in first: lerobot would otherwise pull a CUDA build of
# several GB. An environment export-migraphx.sh made gets OpenVINO added.
#------------------------------------------------------------------------------
if [ -x "$VENV/bin/python" ]; then
    echo "[1/2] reusing the environment in $VENV"
else
    echo "[1/2] creating the environment in $VENV..."
    mkdir -p "$(dirname "$VENV")"
    PARTIAL="$VENV"
    if command -v uv >/dev/null 2>&1; then
        uv venv --quiet "$VENV" --python 3.12
    else
        "$PYTHON" -m venv "$VENV"
        "$VENV/bin/python" -m pip install --quiet --upgrade pip
    fi
    pip_install "${TORCH_PACKAGES[@]}" --index-url "$TORCH_INDEX"
    pip_install "${PACKAGES[@]}"
    PARTIAL=""
fi
if ! "$VENV/bin/python" -c "import openvino" 2>/dev/null; then
    echo "      adding $OPENVINO"
    pip_install "$OPENVINO"
fi

# export-openvino.py checks them too, but only after loading torch; this says which to fix first.
for pin in $CHECKED; do
    name="${pin%%==*}" expected="${pin#*==}"
    found="$("$VENV/bin/python" -c "import importlib.metadata as m; print(m.version('$name'))" 2>/dev/null || true)"
    [ "${found%%+*}" = "$expected" ] || {
        echo "$VENV has $name ${found:-(not installed)}, not $expected: remove it to create it again" >&2; exit 1;
    }
done

#------------------------------------------------------------------------------
# 2. Export
#------------------------------------------------------------------------------
echo "[2/2] exporting (CPU, several minutes)..."
PYTHONNOUSERSITE=1 "$VENV/bin/python" "$ROOT/benchmarks/pi05/openvino/export-openvino.py" \
    --cxx "$COMPILER" ${EXPORT_ARGS[@]+"${EXPORT_ARGS[@]}"}

echo
echo "bundle exported to $OUTPUT"
echo "build the bench against this environment's OpenVINO: CMake finds it in $VENV"
