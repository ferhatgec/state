// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:functions;

import std;

export namespace state::builtin_functions {
// clang-format off
enum class BuiltinFunctions : std::uint16_t {
  Print, IfElse,

  // builtins/cast.cppm
  Array, Dict, Na, Numeric, String, Bool, Matrix,

  // builtins/check.cppm
  IsArray, IsDict, IsNa, IsNumeric, IsString, IsBool,

  // builtins/math.cppm
  Abs, Sqrt, Cbrt, Log10, Log2, Ln, Ceil, Floor, Round, Trunc,
  Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh, Tanh,
  Exp, Exp2, Log1p, Erf, Erfc, TGamma, LGamma,

  // builtins/stats.cppm
  DNorm, PNorm, QNorm,
  DT, PT, QT,
  DChiSq, PChiSq, QChiSq,
  DF, PF, QF,
  DBinom, PBinom, QBinom,
  DPois, PPois, QPois,
  DUnif, PUnif, QUnif,
  DBeta, PBeta, QBeta,
  DGamma, PGamma, QGamma,
  DExp, PExp, QExp,
  DWeibull, PWeibull, QWeibull,
  DLogis, PLogis, QLogis,
  DCauchy, PCauchy, QCauchy,
  DLNorm, PLNorm, QLNorm,
  DLaplace, PLaplace, QLaplace,
  DiGamma, TriGamma, BetaFunc, Zeta, Legendre,
  DropNa, Mean, Median, Var, Sd, Min, Max, Sum,

  // builtins/linalg.cppm
  Transpose, Inverse, Trace, Matmul, Solve, Eigen, Svd, Lm, NRow, NCol, Submatrix,

  // builtins/utils.cppm
  Copy, Get, Set, Len, TypeOf, Seq, ForEach, Map, Filter, Collect, Select,
  Head, Tail, Slice, ColNames, Describe, FillNa, Mutate, Rename, DropCols,
  Sort, Unique, ValueCounts, Agg, Join, BindRows, BindCols,

  // builtins/io.cppm
  ReadCsv,
};

constexpr auto builtin_func_kws = std::to_array<std::string_view>({
  "print", "if_else",

  // builtins/cast.cppm
  "array", "dict", "na", "numeric", "string", "bool", "matrix",

  // builtins/check.cppm
  "is_array", "is_dict", "is_na", "is_numeric", "is_string", "is_bool",

  // builtins/math.cppm
  "abs", "sqrt", "cbrt", "log10", "log2", "ln", "ceil", "floor", "round", "trunc",
  "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
  "exp", "exp2", "log1p", "erf", "erfc", "tgamma", "lgamma",

  // builtins/stats.cppm
  "dnorm", "pnorm", "qnorm",
  "dt", "pt", "qt",
  "dchisq", "pchisq", "qchisq",
  "df", "pf", "qf",
  "dbinom", "pbinom", "qbinom",
  "dpois", "ppois", "qpois",
  "dunif", "punif", "qunif",
  "dbeta", "pbeta", "qbeta",
  "dgamma", "pgamma", "qgamma",
  "dexp", "pexp", "qexp",
  "dweibull", "pweibull", "qweibull",
  "dlogis", "plogis", "qlogis",
  "dcauchy", "pcauchy", "qcauchy",
  "dlnorm", "plnorm", "qlnorm",
  "dlaplace", "plaplace", "qlaplace",
  "digamma", "trigamma", "beta_func", "zeta", "legendre",
  "drop_na", "mean", "median", "var", "sd", "min", "max", "sum",

  // builtins/linalg.cppm
  "transpose", "inverse", "trace", "matmul", "solve", "eigen", "svd", "lm", "nrow", "ncol", "submatrix",

  // builtins/utils.cppm
  "copy", "get", "set", "len", "type_of", "seq", "for_each", "map", "filter", "collect", "select",
  "head", "tail", "slice", "colnames", "describe", "fill_na", "mutate", "rename", "drop_cols",
  "sort", "unique", "value_counts", "agg", "join", "bind_rows", "bind_cols",

  // builtins/io.cppm
  "read_csv"
});
// clang-format on

[[nodiscard]] auto builtin_kws(BuiltinFunctions fn) noexcept
  -> std::string_view {
  return builtin_func_kws[std::to_underlying(fn)];
}
} // namespace state::builtin_functions