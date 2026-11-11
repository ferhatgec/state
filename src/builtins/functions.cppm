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
  DNorm, PNorm, QNorm, RNorm,
  DT, PT, QT, RT,
  DChiSq, PChiSq, QChiSq, RChiSq,
  DF, PF, QF, RF,
  DBinom, PBinom, QBinom, RBinom,
  DPois, PPois, QPois, RPois,
  DUnif, PUnif, QUnif, RUnif,
  DBeta, PBeta, QBeta, RBeta,
  DGamma, PGamma, QGamma, RGamma,
  DExp, PExp, QExp, RExp,
  DWeibull, PWeibull, QWeibull, RWeibull,
  DLogis, PLogis, QLogis, RLogis,
  DCauchy, PCauchy, QCauchy, RCauchy,
  DLNorm, PLNorm, QLNorm, RLNorm,
  DLaplace, PLaplace, QLaplace, RLaplace,
  DiGamma, TriGamma, BetaFunc, Zeta, Legendre,
  SetSeed, RandInt, Sample, Shuffle, TrainTestSplit,
  DropNa, Mean, Median, Var, Sd, Min, Max, Sum,
  Quantile, Iqr, Skewness, Kurtosis, ZScore,
  Cov, Cor, CorTest, TTest, ChiSqTest, Anova, NormalityTest, WilcoxTest, KruskalTest, FriedmanTest, LeveneTest, KsTest, RunsTest, LjungBox,
  Mse, Rmse, Mae, R2Score, ConfusionMatrix, Accuracy, Precision, Recall, F1Score, RocAuc, DurbinWatson,

  // builtins/linalg.cppm
  Transpose, Inverse, Trace, Matmul, Solve, Eigen, Svd, Lm, Glm, Ridge, Vif, Pca, KMeans, Summary, Predict, NRow, NCol, Submatrix,

  // builtins/utils.cppm
  Copy, Get, Set, Len, TypeOf, Seq, ForEach, Map, Filter, Collect, Select,
  Head, Tail, Slice, ColNames, Describe, FillNa, Mutate, Rename, DropCols,
  Sort, Unique, ValueCounts, Agg, Join, BindRows, BindCols, OneHot,

  // builtins/io.cppm
  ReadCsv, WriteCsv,

  // builtins/plot.cppm
  PlotHist, PlotScatter, PlotLine, PlotBar, PlotBox,
  PlotHeatmap, PlotQQ, PlotResiduals, PlotRoc,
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
  "dnorm", "pnorm", "qnorm", "rnorm",
  "dt", "pt", "qt", "rt",
  "dchisq", "pchisq", "qchisq", "rchisq",
  "df", "pf", "qf", "rf",
  "dbinom", "pbinom", "qbinom", "rbinom",
  "dpois", "ppois", "qpois", "rpois",
  "dunif", "punif", "qunif", "runif",
  "dbeta", "pbeta", "qbeta", "rbeta",
  "dgamma", "pgamma", "qgamma", "rgamma",
  "dexp", "pexp", "qexp", "rexp",
  "dweibull", "pweibull", "qweibull", "rweibull",
  "dlogis", "plogis", "qlogis", "rlogis",
  "dcauchy", "pcauchy", "qcauchy", "rcauchy",
  "dlnorm", "plnorm", "qlnorm", "rlnorm",
  "dlaplace", "plaplace", "qlaplace", "rlaplace",
  "digamma", "trigamma", "beta_func", "zeta", "legendre",
  "set_seed", "rand_int", "sample", "shuffle", "train_test_split",
  "drop_na", "mean", "median", "var", "sd", "min", "max", "sum",
  "quantile", "iqr", "skewness", "kurtosis", "zscore",
  "cov", "cor", "cor_test", "t_test", "chisq_test", "anova", "normality_test", "wilcox_test", "kruskal_test", "friedman_test", "levene_test", "ks_test", "runs_test", "ljung_box",
  "mse", "rmse", "mae", "r2_score", "confusion_matrix", "accuracy", "precision", "recall", "f1_score", "roc_auc", "durbin_watson",

  // builtins/linalg.cppm
  "transpose", "inverse", "trace", "matmul", "solve", "eigen", "svd", "lm", "glm", "ridge", "vif", "pca", "kmeans", "summary", "predict", "nrow", "ncol", "submatrix",

  // builtins/utils.cppm
  "copy", "get", "set", "len", "type_of", "seq", "for_each", "map", "filter", "collect", "select",
  "head", "tail", "slice", "colnames", "describe", "fill_na", "mutate", "rename", "drop_cols",
  "sort", "unique", "value_counts", "agg", "join", "bind_rows", "bind_cols", "one_hot",

  // builtins/io.cppm
  "read_csv", "write_csv",

  // builtins/plot.cppm
  "plot_hist", "plot_scatter", "plot_line", "plot_bar", "plot_box",
  "plot_heatmap", "plot_qq", "plot_residuals", "plot_roc"
});
// clang-format on

[[nodiscard]] auto builtin_kws(BuiltinFunctions fn) noexcept
  -> std::string_view {
  return builtin_func_kws[std::to_underlying(fn)];
}
} // namespace state::builtin_functions