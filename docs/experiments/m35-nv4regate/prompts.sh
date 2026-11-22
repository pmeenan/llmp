#!/bin/bash
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# NV4-REGATE's rows (prereg.json "rows"): REGATE-2's twenty 1,024-ID documents, written to $1/prompts-large.json
# (the gate.sh PHASE is "large"). Run on a Spark under spark-job (--shared).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ref="$here/../../../tools/reference"
Q="${1:?OUT}"; ids="$HOME/.local/share/llmp/m35-f17/ids/ids.i32"
mkdir -p "$Q"
sha256sum "$ids"
python3 -I -B - "$ids" "$Q/ids-large.json" << 'EOF2'
import array, json, sys
a = array.array("i"); a.frombytes(open(sys.argv[1], "rb").read())
docs = [{"id": f"corpus-{o}", "ids": [248044] + list(a[o:o + 1023])} for o in range(10240, 10240 + 20 * 1024, 1024)]
assert len(docs) == 20 and all(len(d["ids"]) == 1024 for d in docs), len(a)
json.dump(docs, open(sys.argv[2], "w"))
EOF2
python3 -I -B "$ref/logits.py" prompts --ids-json "$Q/ids-large.json" --out "$Q/prompts-large.json" \
  --source "m3-reference-corpus.txt, F17 Q-gate IDs (f9b22d93...), bos_token_id 248044 then 1,023 IDs at twenty offsets from 10,240 (REGATE-2 prereg.json; NV4-REGATE reuses the rows)"
sha256sum "$Q/prompts-large.json"
