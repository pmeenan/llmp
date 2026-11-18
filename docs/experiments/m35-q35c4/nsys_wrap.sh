#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# A stand-in runtime for native.py serve: the real runtime ($NSYS_REAL) under nsys with each
# CUDA graph's kernels traced as nodes (decode replays graphs), trace to $NSYS_OUT.
exec nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
  -o "$NSYS_OUT" "$NSYS_REAL" "$@"
