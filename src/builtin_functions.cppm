// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtin_functions;

import std;

export namespace state::builtin_functions {
enum class BuiltinFunctions : std::uint16_t {
  Print, Array, Dict, Na, Numeric, String, Bool
};

constexpr auto builtin_func_kws =
  std::to_array<std::string_view>({"print", "array", "dict", "na", "numeric", "string", "bool"});

[[nodiscard]] auto builtin_kws(BuiltinFunctions fn) noexcept
  -> std::string_view {
  return builtin_func_kws[std::to_underlying(fn)];
}
} // namespace state::builtin_functions