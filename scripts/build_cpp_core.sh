#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${REPO_ROOT}/cpp/quad_nav_core"
BUILD_DIR="${SRC_DIR}/build"

cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DQUAD_NAV_CORE_BUILD_C_API=ON \
  -DQUAD_NAV_CORE_BUILD_TESTS=ON

cmake --build "${BUILD_DIR}" --parallel "$(nproc)"
ctest --test-dir "${BUILD_DIR}" --output-on-failure
