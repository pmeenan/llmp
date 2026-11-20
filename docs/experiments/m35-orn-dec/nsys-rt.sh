#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# A runtime wrapper for F1_RUNTIME (diag.sh's RT): the runtime NSYS_RT under nsys, CUDA trace with
# graph nodes, report NSYS_OUT.nsys-rep. Only to chase a counter gap (README.md).
exec nsys profile -t cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none -f true \
  -o "${NSYS_OUT:?}" "${NSYS_RT:?}" "$@"
