// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:functions;

import std;

export namespace state::builtin_functions {
enum class BuiltinFunctions : std::uint16_t {
  Print,
  IfElse,
  Array,
  Dict,
  Na,
  Numeric,
  String,
  Bool,
  IsArray,
  IsDict,
  IsNa,
  IsNumeric,
  IsString,
  IsBool,

  Abs,
  Sqrt,
  Cbrt,
  Log10,
  Log2,
  Ln,
  Ceil,
  Floor,
  Round,
  Trunc,
  Sin,
  Cos,
  Tan,
  Asin,
  Acos,
  Atan,
  Sinh,
  Cosh,
  Tanh,
  Exp,
  Exp2,
  Log1p,
  Erf,
  Erfc,
  TGamma,
  LGamma,
};

constexpr auto builtin_func_kws = std::to_array<std::string_view>({
  "print",
  "if_else",
  // builtin_cast.cppm
  "array",
  "dict",
  "na",
  "numeric",
  "string",
  "bool",
  // builtin_check.cppm
  "is_array",
  "is_dict",
  "is_na",
  "is_numeric",
  "is_string",
  "is_bool",
  // builtin_math.cppm
  "abs",
  "sqrt",
  "cbrt",
  "log10",
  "log2",
  "ln",
  "ceil",
  "floor",
  "round",
  "trunc",
  "sin",
  "cos",
  "tan",
  "asin",
  "acos",
  "atan",
  "sinh",
  "cosh",
  "tanh",
  "exp",
  "exp2",
  "log1p",
  "erf",
  "erfc",
  "tgamma",
  "lgamma",
});

[[nodiscard]] auto builtin_kws(BuiltinFunctions fn) noexcept
  -> std::string_view {
  return builtin_func_kws[std::to_underlying(fn)];
}
} // namespace state::builtin_functions