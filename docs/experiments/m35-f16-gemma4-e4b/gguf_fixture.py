#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The descriptor fixture of a Gemma 4 GGUF (tests/unit/data/gemma4/*.json):
its architecture's metadata (no tokenizer, no training provenance) and every
tensor's name, dimensions and GGML type, read from the file's header, with
the source's identity (repository, revision, file, size, header SHA-256).

    gguf_fixture.py ARCHIVE_DIR FILE OUT.json

ARCHIVE_DIR is an archive revision directory (/mnt/llm/checkpoints/hf/
<org>/<repo>@<rev>); only the header is read.
"""
import hashlib
import json
import os
import struct
import sys

SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


class Reader:
    def __init__(self, f):
        self.f = f

    def get(self, fmt):
        size = struct.calcsize('<' + fmt)
        return struct.unpack('<' + fmt, self.f.read(size))[0]

    def string(self):
        return self.f.read(self.get('Q')).decode('utf-8')

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            item, n = self.get('I'), self.get('Q')
            return [self.value(item) for _ in range(n)]
        v = self.get(SCALARS[t])
        return v


def main():
    root, name, out = sys.argv[1:4]
    path = os.path.join(root, name)
    repo_dir = os.path.basename(os.path.normpath(root))
    org = os.path.basename(os.path.dirname(os.path.normpath(root)))
    repo, rev = repo_dir.split('@')
    with open(path, 'rb') as f:
        r = Reader(f)
        if f.read(4) != b'GGUF':
            raise SystemExit('not a GGUF')
        r.get('I')
        n_tensors, n_kv = r.get('Q'), r.get('Q')
        arch = None
        metadata = {}
        for _ in range(n_kv):
            key = r.string()
            v = r.value(r.get('I'))
            if key == 'general.architecture':
                arch = v
            if arch and key.startswith(arch + '.'):
                metadata[key] = v
            if key == 'tokenizer.ggml.tokens':
                metadata['vocab_count'] = len(v)
        tensors = []
        for _ in range(n_tensors):
            tname = r.string()
            dims = [r.get('Q') for _ in range(r.get('I'))]
            ggml_type = r.get('I')
            r.get('Q')  # offset
            tensors.append({'name': tname, 'ne': dims, 'ggml_type': ggml_type})
        header = f.tell()
        f.seek(0)
        digest = hashlib.sha256(f.read(header)).hexdigest()
    doc = {
        'source': {'repository': f'{org}/{repo}', 'revision': rev, 'file': name,
                   'full_bytes': os.path.getsize(path), 'header_bytes': header,
                   'header_sha256': digest},
        'metadata': metadata,
        'tensors': tensors,
    }
    with open(out, 'w') as f:
        json.dump(doc, f, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main()
