#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
# A stand-in runtime for native.py serve: the real runtime ($PLANS_REAL) with --debug-plans.
exec "$PLANS_REAL" --debug-plans "$@"
