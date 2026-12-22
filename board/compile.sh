#!/bin/bash
# Compile every .mlir in a folder for the SL2610 NPU, with both CPU fallbacks off.
# Run on x86-64 Linux (WSL) with torq-compiler installed: board/compile.sh <folder> [more torq-compile flags]
set -e
cd "$1"
shift
for f in *.mlir; do
  torq-compile "$f" -o "${f%.mlir}.vmfb" --torq-hw=SL2610 --torq-disable-host --torq-disable-css "$@" \
    || { echo "FAILED $f"; exit 1; }
  echo "ok ${f%.mlir}"
done
