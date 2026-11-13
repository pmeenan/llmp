# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0

# The suite-process main (tests/support/gtest_main.cc) over suite_run_test:
# its exit codes (77 is CTest's Skipped for a suite test) and
# LLMP_TEST_CASES's narrowing. cmake -DEXE=<suite_run_test> -P this file.

function(expect code filter cases suite_run pattern)
  set(extra ${ARGN})
  set(env "")
  if(suite_run)
    list(APPEND env "LLMP_TEST_SUITE_RUN=1")
  endif()
  if(NOT cases STREQUAL "")
    list(APPEND env "LLMP_TEST_CASES=${cases}")
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=LLMP_TEST_SUITE_RUN --unset=LLMP_TEST_CASES
                          --unset=LLMP_TEST_SUITE_REMAINDER ${extra}
                          ${env} "${EXE}" "--gtest_filter=${filter}"
                  RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE out)
  if(NOT result STREQUAL code)
    message(FATAL_ERROR "${filter} (cases '${cases}', suite run ${suite_run}): exit ${result}, not ${code}\n${out}")
  endif()
  if(NOT out MATCHES "${pattern}")
    message(FATAL_ERROR "${filter} (cases '${cases}'): no '${pattern}' in\n${out}")
  endif()
endfunction()

# A partial skip passes, its skip listed; only a suite that wholly skipped is Skipped.
expect(0 "SuiteRunPass.*" "" ON "SKIPPED \\] SuiteRunPass.Skipped")
expect(77 "SuiteRunSkip.*" "" ON "every selected case skipped")
# A failure beside a skip fails (RE-053: never Skipped).
expect(1 "SuiteRunFail.*" "" ON "FAILED  \\] SuiteRunFail.Fails")
# A filter that names no case is a registration error, not a pass.
expect(1 "NoSuchSuite.*" "" ON "registration is wrong")
# LLMP_TEST_CASES narrows to the cases both filters match.
expect(0 "SuiteRunPass.*" "*Passes" ON "PASSED  \\] 1 test")
expect(77 "SuiteRunPass.*" "*Skipped" ON "every selected case skipped")
expect(0 "SuiteRunPass.*" "-*Skipped" ON "PASSED  \\] 2 tests")
expect(1 "SuiteRunPass.*" "SuiteRunSkip.*" ON "selects no case of this suite")
# What GROUPS leave of a suite may be nothing, and passes.
expect(0 "SuiteRunPass.*-SuiteRunPass.Passes:SuiteRunPass.Skipped:SuiteRunPass.DeathTestsReExecute" ""
       ON "no case outside"
       LLMP_TEST_SUITE_REMAINDER=1)
# Outside a suite process the main is GoogleTest's as before.
expect(0 "SuiteRunSkip.*" "" OFF "SKIPPED \\] 2 tests")
expect(0 "NoSuchSuite.*" "" OFF "0 tests")
