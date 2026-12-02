#!/bin/bash
# Build and run the Vulkan single-wave peel port against a tart build tree.
#
#   TART_DIR   tart source root, for headers        (default: ./tart)
#   TART_BUILD tart build dir containing libtart.so (default: ./tart-build)
#
# See README.md ("Vulkan") for how to build tart.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TART_DIR=${TART_DIR:-$ROOT/tart}
TART_BUILD=${TART_BUILD:-$ROOT/tart-build}

CXX=${CXX:-g++}
mkdir -p "$ROOT/build/vk"
"$CXX" -std=c++17 -O2 -I"$TART_DIR/include" \
	-o "$ROOT/build/vk/peel_vulkan" "$ROOT/vk/peel_vulkan.cpp" \
	-L"$TART_BUILD" -Wl,-rpath,"$TART_BUILD" -ltart

exec "$ROOT/build/vk/peel_vulkan" "$@"
