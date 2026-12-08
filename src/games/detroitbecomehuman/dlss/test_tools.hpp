/*
 * SPDX-License-Identifier: MIT
 *
 * Testing tools switch (Dec 3 2026, the author: anything players don't need goes in a testing-only build).
 * DETROIT_TEST_TOOLS is defined only by the test build (wip\test-build\build-test.cmd; dlss\CMakeLists.txt).
 *
 * kTestLogs: the log lines only testing reads (the 10-s / 30-s summaries, traces, per-change status lines and checks).
 * Setup lines and problems are logged in every build: Copy diagnostics and bug reports use them.
 */

#pragma once

namespace renodx::games::detroitbecomehuman {

#ifdef DETROIT_TEST_TOOLS
inline constexpr bool kTestLogs = true;
#else
inline constexpr bool kTestLogs = false;
#endif

}  // namespace renodx::games::detroitbecomehuman
