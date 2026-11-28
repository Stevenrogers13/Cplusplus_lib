#!/usr/bin/env bash
# Build the library, examples, tests and benchmark into ./build
set -e
cd "$(dirname "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
