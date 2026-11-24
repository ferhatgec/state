// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Main entry point for the statE unit test runner.
#include <Eigen/Dense>
#ifdef _WIN32
#  include <crtdbg.h>
#  include <windows.h>
#endif

import std;
import token_type;
import tokenizer;
import type_flag;
import state;
import parser;
import unparser;
import pretty_printer;
import semantic_validator;
import builtins;
import interpreter;

#include "test_framework.hpp"

auto main(int argc, char* argv[]) -> int {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
  _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#  ifdef _DEBUG
  _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE | _CRTDBG_MODE_DEBUG);
  _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
  _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE | _CRTDBG_MODE_DEBUG);
  _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#  endif
#endif

  std::string_view const filter =
    (argc > 1) ? std::string_view{argv[1]} : std::string_view{};

  auto const& all_cases = state::test::registry();
  auto passed = 0UZ;
  auto failed = 0UZ;
  std::string_view current_suite{};

  for(auto const& tc : all_cases) {
    if(!filter.empty() && tc.suite != filter && tc.name != filter) {
      continue;
    }

    if(tc.suite != current_suite) {
      current_suite = tc.suite;
      std::println("\n[suite: {}]", current_suite);
    }

    try {
      tc.fn();
      ++passed;
      std::println("  [PASS] {}", tc.name);
    } catch(state::test::Failure const& f) {
      ++failed;
      std::println("  [FAIL] {} -> {}", tc.name, f.what());
    } catch(std::exception const& e) {
      ++failed;
      std::println("  [FAIL] {} -> std::exception: {}", tc.name, e.what());
    } catch(...) {
      ++failed;
      std::println("  [FAIL] {} -> unknown exception", tc.name);
    }
  }

  std::println(
    "\nTest Summary: {} passed, {} failed ({} assertions)",
    passed,
    failed,
    state::test::assertion_counter()
  );

  return failed == 0UZ ? 0 : 1;
}
