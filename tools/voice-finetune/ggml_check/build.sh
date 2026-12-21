#!/usr/bin/env bash
# Builds futo_whisper_check against the keyboard's own whisper.cpp/ggml sources.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/../../../native/jni/src"
OUT="${1:-$HERE/futo_whisper_check}"
OBJ="$(mktemp -d)"
CFLAGS="-O2 -DHOST_TOOL -DNDEBUG -D_GNU_SOURCE -I$SRC -I$SRC/ggml"
for f in ggml.c ggml-alloc.c ggml-backend.c ggml-quants.c; do
  cc $CFLAGS -std=c11 -c "$SRC/ggml/$f" -o "$OBJ/${f%.c}.o"
done
c++ $CFLAGS -std=c++17 -c "$SRC/ggml/whisper.cpp" -o "$OBJ/whisper.o"
c++ $CFLAGS -std=c++17 "$HERE/futo_whisper_check.cpp" "$OBJ"/*.o -o "$OUT" -lpthread -lm
echo "Built $OUT"
