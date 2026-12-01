# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/pdl_audit.py over SASS text shaped as cuobjdump prints it."""

import io
import pathlib
import subprocess
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import pdl_audit  # noqa: E402

# The vector attention's shape before GGML patch 0017 (abridged): the
# launch_dependents, an invariant load, then the wait.
EARLY = """\
\t\tFunction : _Z18flash_attn_ext_vecILi256ELi2E
        /*00a0*/                   PREEXIT ;
        /*0640*/              @!P0 LDG.E.128.CONSTANT R68, desc[UR14][R4.64] ;
        /*08b0*/                   ACQBULK ;
        /*0910*/              @!P0 LDG.E.128.CONSTANT R16, desc[UR14][R26.64+0x200] ;
"""
LATE = """\
\t\tFunction : _Z13rms_norm_ropeILi256E
        /*0010*/                   PREEXIT ;
        /*0020*/                   S2R R0, SR_TID.X ;
        /*0030*/                   ACQBULK ;
        /*0040*/                   LDG.E R2, desc[UR4][R2.64] ;
        /*0050*/                   STG.E desc[UR4][R6.64], R2 ;
"""
NO_WAIT = """\
\t\tFunction : _Z4copyPfS_
        /*0010*/                   LDG.E R2, desc[UR4][R2.64] ;
        /*0020*/                   STG.E desc[UR4][R6.64], R2 ;
"""
EARLY_STORE = """\
\t\tFunction : _Z5zeroPf
        /*0010*/                   STG.E desc[UR4][R6.64], RZ ;
        /*0020*/                   ACQBULK ;
"""

# An early global reduction (sm_90+ REDG) and a generic atomic.
EARLY_REDUCTION = """\
\t\tFunction : _Z3sumPf
        /*0010*/                   PREEXIT ;
        /*0020*/                   REDG.E.ADD.F32.FTZ.RN.STRONG.GPU desc[UR4][R2.64], R5 ;
        /*0030*/               @P0 ATOM.E.ADD.STRONG.GPU PT, R7, desc[UR4][R2.64], R5 ;
        /*0040*/                   ACQBULK ;
"""
# Two paths, one of which loads before the wait it reaches: in text order the
# load follows the first ACQBULK.
TWO_PATHS = """\
\t\tFunction : _Z5twoPathPf
        /*0010*/               @P0 BRA `(.L_x_1) ;
        /*0020*/                   ACQBULK ;
        /*0030*/                   BRA `(.L_x_2) ;
        /*0040*/                   LDG.E R2, desc[UR4][R2.64] ;
        /*0050*/                   ACQBULK ;
"""
# Triggers its successor and never waits.
TRIGGER_ONLY = """\
\t\tFunction : _Z7triggerPf
        /*0010*/                   PREEXIT ;
        /*0020*/                   LDG.E R2, desc[UR4][R2.64] ;
        /*0030*/                   STG.E desc[UR4][R6.64], R2 ;
"""
# GGML's unused vector-attention variants: trigger, then return.
STUB = """\
\t\tFunction : _Z4stubv
        /*0010*/                   PREEXIT ;
        /*0020*/                   EXIT ;
"""
# Shared, local and constant accesses before the wait are not another kernel's.
PRIVATE = """\
\t\tFunction : _Z7privatePf
        /*0010*/                   LDS R2, [R3] ;
        /*0020*/                   STS [R3], R2 ;
        /*0030*/                   ATOMS.ADD RZ, [R3], R2 ;
        /*0040*/                   LDL R4, [R1] ;
        /*0050*/                   LDC R5, c[0x0][0x210] ;
        /*0060*/                   LDGDEPBAR ;
        /*0070*/                   ACQBULK ;
"""


class Audit(unittest.TestCase):
    def test_a_load_before_the_wait_is_found_and_one_after_it_is_not(self):
        found = pdl_audit.audit(EARLY)
        self.assertEqual(list(found), ["_Z18flash_attn_ext_vecILi256ELi2E"])
        self.assertEqual(len(found["_Z18flash_attn_ext_vecILi256ELi2E"]), 1)
        self.assertIn("LDG.E.128.CONSTANT", found["_Z18flash_attn_ext_vecILi256ELi2E"][0])

    def test_accesses_after_the_wait_and_functions_without_one_pass(self):
        self.assertEqual(pdl_audit.audit(LATE), {})
        self.assertEqual(pdl_audit.audit(NO_WAIT), {})

    def test_a_store_before_the_wait_is_found(self):
        self.assertEqual(list(pdl_audit.audit(EARLY_STORE)), ["_Z5zeroPf"])

    def test_functions_are_judged_separately(self):
        found = pdl_audit.audit(LATE + EARLY + NO_WAIT + EARLY_STORE)
        self.assertEqual(sorted(found), ["_Z18flash_attn_ext_vecILi256ELi2E", "_Z5zeroPf"])

    def test_reductions_and_generic_atomics_are_accesses(self):
        self.assertEqual(len(pdl_audit.audit(EARLY_REDUCTION)["_Z3sumPf"]), 2)

    def test_uniform_and_multimem_global_accesses_before_wait_are_found(self):
        sass = """\
\t\tFunction : _Z8multimemPf
        /*0010*/                   PREEXIT ;
        /*0020*/                   ULDG.E UR4, [UR6.64] ;
        /*0030*/                   LDGM.E.ADD.F32 R2, [R4.64] ;
        /*0040*/                   STGM.E [R4.64], R2 ;
        /*0050*/                   REDGM.E.ADD.F32 [R4.64], R2 ;
        /*0060*/                   ACQBULK ;
"""
        found = pdl_audit.audit(sass)
        self.assertEqual(list(found), ["_Z8multimemPf"])
        self.assertEqual(len(found["_Z8multimemPf"]), 4)

    def test_an_access_before_the_last_wait_is_suspect_whatever_the_text_order(self):
        self.assertEqual(list(pdl_audit.audit(TWO_PATHS)), ["_Z5twoPathPf"])

    def test_a_trigger_without_a_wait_is_found(self):
        self.assertEqual(pdl_audit.unwaited(TRIGGER_ONLY), ["_Z7triggerPf"])
        self.assertEqual(pdl_audit.unwaited(NO_WAIT + LATE + STUB), [])

    def test_shared_local_and_constant_accesses_are_not_suspect(self):
        self.assertEqual(pdl_audit.audit(PRIVATE), {})

    def test_main_fails_when_zero_functions_are_audited(self):
        empty = subprocess.CompletedProcess(["cuobjdump"], 0, stdout="", stderr="")
        with (
            mock.patch.object(sys, "argv", ["pdl_audit.py", "empty.o"]),
            mock.patch.object(pdl_audit.subprocess, "run", return_value=empty),
            mock.patch("sys.stderr", new_callable=io.StringIO) as err,
        ):
            self.assertEqual(pdl_audit.main(), 1)
            self.assertIn("0 functions audited", err.getvalue())

    def test_main_passes_when_at_least_one_clean_function_is_audited(self):
        clean = subprocess.CompletedProcess(["cuobjdump"], 0, stdout=LATE, stderr="")
        with (
            mock.patch.object(sys, "argv", ["pdl_audit.py", "ok.o"]),
            mock.patch.object(pdl_audit.subprocess, "run", return_value=clean),
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            self.assertEqual(pdl_audit.main(), 0)
            self.assertIn("functions audited: 1", out.getvalue())


if __name__ == "__main__":
    unittest.main()
