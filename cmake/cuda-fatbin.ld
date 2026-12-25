/* SPDX-FileCopyrightText: 2026 llmpalooza contributors */
/* SPDX-License-Identifier: Apache-2.0 */

/* Keep signed 32-bit relative lookup tables in .rodata within reach of
   .data.rel.ro even when the universal CUDA payload exceeds 2 GiB. */
SECTIONS { .nv_fatbin : { *(.nv_fatbin) } }
INSERT BEFORE .rodata;
