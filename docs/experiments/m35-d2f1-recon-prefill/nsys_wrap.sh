#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# A stand-in runtime for native.py serve: the real runtime ($NSYS_REAL) under nsys, trace to $NSYS_OUT.
exec nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
  -o "$NSYS_OUT" "$NSYS_REAL" "$@"
