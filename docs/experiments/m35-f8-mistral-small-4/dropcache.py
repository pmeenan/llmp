# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""POSIX_FADV_DONTNEED over every file under the given directories (RE-057: a filled page
cache stalls plan lowering and graph instantiation in either arm), then MemFree and Cached."""
import os
import sys

n = 0
for root in sys.argv[1:]:
    for d, _, files in os.walk(root):
        for f in files:
            try:
                fd = os.open(os.path.join(d, f), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                n += 1
            except OSError:
                pass
            finally:
                os.close(fd)
info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
print(f"dropped {n} files; MemFree{info['MemFree'].strip()} Cached{info['Cached'].strip()}")
