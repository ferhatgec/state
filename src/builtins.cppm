// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins;

import state;
import type_flag;
import std;

export import :functions;
export import :cast;
export import :math;
export import :check;
export import :linalg;
export import :stats;
export import :utils;
export import :io;
export import :plot;

using namespace state::runtime_value;
using namespace state::builtins;

export namespace state::builtins {
using FallibleFnPtr = Expected<RuntimeValue> (*)(ArgsMap const& args);
using InfallibleFnPtr = RuntimeValue (*)(ArgsMap const& args);

template <typename T>
concept IsInOrFalliblePtr = std::is_same_v<FallibleFnPtr, std::decay_t<T>> ||
                            std::is_same_v<InfallibleFnPtr, std::decay_t<T>>;

template <typename Fn>
  requires IsInOrFalliblePtr<Fn>
struct BuiltinFunction : Callable {
  // builtin_functions::builtin_func_kws is guaranteed to be alive during
  // runtime
  std::string_view func_name;
  Fn func_impl;
  MaskType ret_mask{std::to_underlying(TypeFlag::Any)};
  std::vector<ParamSpec> params_;
  bool has_specs_{false};

  BuiltinFunction(
    std::string_view n,
    Fn f,
    MaskType r_mask = std::to_underlying(TypeFlag::Any)
  ) noexcept
      : func_name(n), func_impl{f}, ret_mask{r_mask} {}

  BuiltinFunction(
    std::string_view n, Fn f, MaskType r_mask, std::vector<ParamSpec> specs
  ) noexcept
      : func_name(n),
        func_impl{f},
        ret_mask{r_mask},
        params_{std::move(specs)},
        has_specs_{true} {}

  [[nodiscard]] auto call(ArgsMap const& args)
    -> Expected<RuntimeValue> override {
    if constexpr(std::is_same_v<Fn, InfallibleFnPtr>) {
      return Expected<RuntimeValue>{std::in_place, func_impl(args)};
    } else {
      return func_impl(args);
    }
  }

  [[nodiscard]] auto name() const -> std::string_view override {
    return func_name;
  }

  [[nodiscard]] auto return_type_mask() const noexcept -> MaskType override {
    return ret_mask;
  }

  [[nodiscard]] auto has_param_specs() const noexcept -> bool override {
    return has_specs_;
  }

  [[nodiscard]] auto param_specs() const noexcept
    -> std::span<ParamSpec const> override {
    return params_;
  }
};

BuiltinFunction(std::string_view, FallibleFnPtr, MaskType)
  -> BuiltinFunction<FallibleFnPtr>;
BuiltinFunction(std::string_view, InfallibleFnPtr, MaskType)
  -> BuiltinFunction<InfallibleFnPtr>;

struct BuiltinDoc {
  std::string_view summary;
  std::string_view overloads{};
  std::string_view options{};
  std::string_view return_keys{};
};

class Registry {
  // clang-format off
  std::unordered_map<
    std::string_view,
    std::shared_ptr<Callable>,
    StringHash,
    std::equal_to<>
  > registry_;
  std::unordered_map<
    std::string_view,
    BuiltinDoc,
    StringHash,
    std::equal_to<>
  > docs_;
  // clang-format on

  auto set_doc(std::string_view name, BuiltinDoc doc) -> void {
    docs_.insert_or_assign(name, doc);
  }

  auto set_dist_docs(
    std::string_view d_name,
    std::string_view p_name,
    std::string_view q_name,
    std::string_view r_name,
    std::string_view d_desc,
    std::string_view p_desc,
    std::string_view q_desc,
    std::string_view r_desc
  ) -> void {
    set_doc(d_name, {.summary = d_desc});
    set_doc(p_name, {.summary = p_desc});
    set_doc(q_name, {.summary = q_desc});
    set_doc(r_name, {.summary = r_desc});
  }

  [[nodiscard]] static auto normalize_name(std::string_view sv) -> std::string {
    std::string res;
    res.reserve(sv.size());
    for(char const ch : sv) {
      if(ch >= 'A' && ch <= 'Z') {
        res.push_back(static_cast<char>(ch - 'A' + 'a'));
      } else if(ch != '_' && ch != '-') {
        res.push_back(ch);
      }
    }
    return res;
  }

  [[nodiscard]] static auto edit_distance(
    std::string_view a, std::string_view b
  ) -> std::size_t {
    auto const m = a.size();
    auto const n = b.size();
    std::vector<std::size_t> prev(n + 1UZ);
    std::vector<std::size_t> curr(n + 1UZ);
    for(auto j = 0UZ; j <= n; ++j) {
      prev[j] = j;
    }
    for(auto i = 1UZ; i <= m; ++i) {
      curr[0] = i;
      for(auto j = 1UZ; j <= n; ++j) {
        auto const cost = (a[i - 1UZ] == b[j - 1UZ]) ? 0UZ : 1UZ;
        curr[j] = std::min({
          prev[j] + 1UZ,
          curr[j - 1UZ] + 1UZ,
          prev[j - 1UZ] + cost,
        });
      }
      std::swap(prev, curr);
    }
    return prev[n];
  }

  auto init_docs() -> void {
    // Core & Cast
    set_doc(
      "print",
      {.summary = "Print a value or formatted string ('%' placeholders) to stdout."}
    );
    set_doc(
      "if_else",
      {.summary = "Evaluate and return true_fn() if condition is true, else false_fn()."}
    );
    set_doc(
      "array",
      {.summary = "Construct a dynamic array from positional elements.",
       .overloads = "array(v1: any, v2: any, ...) @ array"}
    );
    set_doc(
      "dict",
      {.summary = "Construct a key-value dictionary (named or positional _0, _1 keys).",
       .overloads = "dict(key1 = val1, key2 = val2, ...) @ dict"}
    );
    set_doc("na", {.summary = "Return the missing value sentinel (na)."});
    set_doc("numeric", {.summary = "Convert a value to numeric."});
    set_doc("string", {.summary = "Convert a value to string."});
    set_doc("bool", {.summary = "Convert a value to bool."});
    set_doc(
      "matrix",
      {.summary = "Construct a numeric matrix from a DataFrame, array, or dimensions.",
       .overloads =
         "matrix(input: array|dataframe) @ matrix\n"
         "matrix(rows: numeric, cols: numeric, value: numeric = 0.0) @ matrix\n"
         "matrix(input: array, rows: numeric, cols: numeric) @ matrix"}
    );

    // Type predicates
    set_doc("is_array", {.summary = "Return true if value is an array."});
    set_doc("is_dict", {.summary = "Return true if value is a dict."});
    set_doc("is_na", {.summary = "Return true if value is na."});
    set_doc("is_numeric", {.summary = "Return true if value is numeric."});
    set_doc("is_string", {.summary = "Return true if value is a string."});
    set_doc("is_bool", {.summary = "Return true if value is a bool."});

    // Math
    set_doc("abs", {.summary = "Absolute value."});
    set_doc("sqrt", {.summary = "Square root."});
    set_doc("cbrt", {.summary = "Cube root."});
    set_doc("log10", {.summary = "Base-10 logarithm."});
    set_doc("log2", {.summary = "Base-2 logarithm."});
    set_doc("ln", {.summary = "Natural logarithm (base e)."});
    set_doc("ceil", {.summary = "Smallest integer >= input."});
    set_doc("floor", {.summary = "Largest integer <= input."});
    set_doc("round", {.summary = "Round to nearest integer."});
    set_doc("trunc", {.summary = "Truncate fractional part toward zero."});
    set_doc("sin", {.summary = "Sine (radians)."});
    set_doc("cos", {.summary = "Cosine (radians)."});
    set_doc("tan", {.summary = "Tangent (radians)."});
    set_doc("asin", {.summary = "Inverse sine (radians)."});
    set_doc("acos", {.summary = "Inverse cosine (radians)."});
    set_doc("atan", {.summary = "Inverse tangent (radians)."});
    set_doc("sinh", {.summary = "Hyperbolic sine."});
    set_doc("cosh", {.summary = "Hyperbolic cosine."});
    set_doc("tanh", {.summary = "Hyperbolic tangent."});
    set_doc("exp", {.summary = "Exponential function e^x."});
    set_doc("exp2", {.summary = "Base-2 exponential function 2^x."});
    set_doc("log1p", {.summary = "Accurate ln(1 + x) for small x."});
    set_doc("erf", {.summary = "Gauss error function."});
    set_doc("erfc", {.summary = "Complementary error function 1 - erf(x)."});
    set_doc("tgamma", {.summary = "Gamma function Gamma(x)."});
    set_doc("lgamma", {.summary = "Natural log of |Gamma(x)|."});

    // Probability distributions (15 x 4 = 60)
    set_dist_docs(
      "dnorm", "pnorm", "qnorm", "rnorm",
      "Normal distribution PDF.",
      "Normal distribution CDF P(X <= x).",
      "Normal distribution quantile (inverse CDF).",
      "Generate n random samples from Normal(mean, sd)."
    );
    set_dist_docs(
      "dt", "pt", "qt", "rt",
      "Student's t distribution PDF.",
      "Student's t distribution CDF.",
      "Student's t distribution quantile (inverse CDF).",
      "Generate n random samples from Student's t(df)."
    );
    set_dist_docs(
      "dchisq", "pchisq", "qchisq", "rchisq",
      "Chi-squared distribution PDF.",
      "Chi-squared distribution CDF.",
      "Chi-squared distribution quantile (inverse CDF).",
      "Generate n random samples from Chi-squared(df)."
    );
    set_dist_docs(
      "df", "pf", "qf", "rf",
      "Fisher's F distribution PDF.",
      "Fisher's F distribution CDF.",
      "Fisher's F distribution quantile (inverse CDF).",
      "Generate n random samples from F(df1, df2)."
    );
    set_dist_docs(
      "dbinom", "pbinom", "qbinom", "rbinom",
      "Binomial distribution PMF.",
      "Binomial distribution CDF.",
      "Binomial distribution quantile (inverse CDF).",
      "Generate n random samples from Binomial(size, prob)."
    );
    set_dist_docs(
      "dpois", "ppois", "qpois", "rpois",
      "Poisson distribution PMF.",
      "Poisson distribution CDF.",
      "Poisson distribution quantile (inverse CDF).",
      "Generate n random samples from Poisson(lambda)."
    );
    set_dist_docs(
      "dunif", "punif", "qunif", "runif",
      "Continuous Uniform distribution PDF.",
      "Continuous Uniform distribution CDF.",
      "Continuous Uniform distribution quantile (inverse CDF).",
      "Generate n random samples from Uniform(min, max)."
    );
    set_dist_docs(
      "dbeta", "pbeta", "qbeta", "rbeta",
      "Beta distribution PDF.",
      "Beta distribution CDF.",
      "Beta distribution quantile (inverse CDF).",
      "Generate n random samples from Beta(shape1, shape2)."
    );
    set_dist_docs(
      "dgamma", "pgamma", "qgamma", "rgamma",
      "Gamma distribution PDF.",
      "Gamma distribution CDF.",
      "Gamma distribution quantile (inverse CDF).",
      "Generate n random samples from Gamma(shape, scale)."
    );
    set_dist_docs(
      "dexp", "pexp", "qexp", "rexp",
      "Exponential distribution PDF.",
      "Exponential distribution CDF.",
      "Exponential distribution quantile (inverse CDF).",
      "Generate n random samples from Exponential(rate)."
    );
    set_dist_docs(
      "dweibull", "pweibull", "qweibull", "rweibull",
      "Weibull distribution PDF.",
      "Weibull distribution CDF.",
      "Weibull distribution quantile (inverse CDF).",
      "Generate n random samples from Weibull(shape, scale)."
    );
    set_dist_docs(
      "dlogis", "plogis", "qlogis", "rlogis",
      "Logistic distribution PDF.",
      "Logistic distribution CDF.",
      "Logistic distribution quantile (inverse CDF).",
      "Generate n random samples from Logistic(location, scale)."
    );
    set_dist_docs(
      "dcauchy", "pcauchy", "qcauchy", "rcauchy",
      "Cauchy distribution PDF.",
      "Cauchy distribution CDF.",
      "Cauchy distribution quantile (inverse CDF).",
      "Generate n random samples from Cauchy(location, scale)."
    );
    set_dist_docs(
      "dlnorm", "plnorm", "qlnorm", "rlnorm",
      "Log-normal distribution PDF.",
      "Log-normal distribution CDF.",
      "Log-normal distribution quantile (inverse CDF).",
      "Generate n random samples from LogNormal(meanlog, sdlog)."
    );
    set_dist_docs(
      "dlaplace", "plaplace", "qlaplace", "rlaplace",
      "Laplace distribution PDF.",
      "Laplace distribution CDF.",
      "Laplace distribution quantile (inverse CDF).",
      "Generate n random samples from Laplace(location, scale)."
    );

    // Special functions & Sampling
    set_doc("digamma", {.summary = "Digamma function psi(x) = d/dx ln(Gamma(x))."});
    set_doc("trigamma", {.summary = "Trigamma function psi'(x)."});
    set_doc("beta_func", {.summary = "Euler Beta function B(a, b)."});
    set_doc("zeta", {.summary = "Riemann zeta function zeta(x)."});
    set_doc("set_seed", {.summary = "Set the random number generator seed for reproducibility."});
    set_doc("rand_int", {.summary = "Generate n random integers in [min, max]."});
    set_doc("sample", {.summary = "Draw a random sample of size elements/rows (with or without replacement)."});
    set_doc("shuffle", {.summary = "Randomly permute elements of an array or rows of a DataFrame."});
    set_doc(
      "train_test_split",
      {.summary = "Split a DataFrame, matrix, or array into train and test subsets.",
       .return_keys = "train, test"}
    );

    // Descriptive stats & Correlation
    set_doc(
      "drop_na",
      {.summary = "Remove na values from an array or rows with na from a DataFrame.",
       .options = "how: \"any\" | \"all\""}
    );
    set_doc("mean", {.summary = "Arithmetic mean of a numeric array."});
    set_doc("median", {.summary = "Median of a numeric array."});
    set_doc("var", {.summary = "Sample variance (n - 1 denominator)."});
    set_doc("sd", {.summary = "Sample standard deviation."});
    set_doc("min", {.summary = "Minimum value in a numeric array."});
    set_doc("max", {.summary = "Maximum value in a numeric array."});
    set_doc("sum", {.summary = "Sum of elements in a numeric array."});
    set_doc("quantile", {.summary = "Sample quantile(s) at probability probs in [0, 1]."});
    set_doc("iqr", {.summary = "Interquartile range (Q75 - Q25)."});
    set_doc("skewness", {.summary = "Sample skewness of a numeric array."});
    set_doc("kurtosis", {.summary = "Sample kurtosis (excess kurtosis by default)."});
    set_doc("zscore", {.summary = "Standardize array elements to mean 0 and sd 1."});
    set_doc("cov", {.summary = "Sample covariance (pair of arrays) or covariance matrix."});
    set_doc(
      "cor",
      {.summary = "Correlation coefficient (pair) or correlation matrix.",
       .options = "method: \"pearson\" | \"spearman\" | \"kendall\""}
    );

    // Hypothesis & Assumption tests
    set_doc(
      "t_test",
      {.summary = "One-sample, two-sample (Welch or Student), or paired t-test.",
       .return_keys = "t_stat, df, p_value, estimate, conf_low, conf_high"}
    );
    set_doc(
      "chisq_test",
      {.summary = "Chi-squared goodness-of-fit (array) or independence test (matrix).",
       .return_keys = "chisq_stat, df, p_value"}
    );
    set_doc(
      "anova",
      {.summary = "One-way ANOVA across groups (array of group arrays, or values + groups).",
       .return_keys = "f_stat, df_between, df_within, ss_between, ss_within, p_value"}
    );
    set_doc(
      "normality_test",
      {.summary = "Normality test (Jarque-Bera, Anderson-Darling, or Lilliefors).",
       .options = "method: \"jb\" | \"ad\" | \"lilliefors\"",
       .return_keys = "p_value, is_normal, jb_stat | ad_stat, ad_star | d_stat, skewness, excess_kurtosis"}
    );
    set_doc(
      "cor_test",
      {.summary = "Hypothesis test for association between two numeric arrays.",
       .options = "method: \"pearson\" | \"spearman\" | \"kendall\"",
       .return_keys = "estimate, p_value, method, t_stat/z_stat/s_stat, df, conf_low, conf_high"}
    );
    set_doc(
      "wilcox_test",
      {.summary = "Wilcoxon signed-rank (one-sample/paired) or Mann-Whitney U test.",
       .return_keys = "u_stat, u2_stat, z_stat, p_value (two-sample) | v_stat, w_stat, z_stat, p_value"}
    );
    set_doc(
      "kruskal_test",
      {.summary = "Kruskal-Wallis non-parametric rank-sum test across groups.",
       .return_keys = "h_stat, df, p_value"}
    );
    set_doc(
      "friedman_test",
      {.summary = "Friedman non-parametric repeated-measures test across blocks.",
       .return_keys = "q_stat, df, p_value"}
    );
    set_doc(
      "levene_test",
      {.summary = "Levene / Brown-Forsythe test for homogeneity of variances.",
       .options = "center: \"median\" (Brown-Forsythe) | \"mean\" (classic Levene)",
       .return_keys = "f_stat, df_between, df_within, p_value, homoscedastic"}
    );
    set_doc(
      "ks_test",
      {.summary = "One-sample (vs Normal) or two-sample Kolmogorov-Smirnov test.",
       .return_keys = "d_stat, p_value"}
    );
    set_doc(
      "runs_test",
      {.summary = "Wald-Wolfowitz runs test for randomness.",
       .return_keys = "z_stat, p_value, runs, expected_runs, n_above, n_below, threshold, is_random"}
    );
    set_doc(
      "ljung_box",
      {.summary = "Ljung-Box portmanteau test for residual autocorrelation.",
       .return_keys = "q_stat, df, lags, p_value"}
    );
    set_doc("durbin_watson", {.summary = "Durbin-Watson statistic for first-order residual autocorrelation."});

    // Evaluation metrics
    set_doc("mse", {.summary = "Mean Squared Error between actual and predicted values."});
    set_doc("rmse", {.summary = "Root Mean Squared Error between actual and predicted values."});
    set_doc("mae", {.summary = "Mean Absolute Error between actual and predicted values."});
    set_doc("r2_score", {.summary = "Coefficient of determination (R^2) score."});
    set_doc(
      "confusion_matrix",
      {.summary = "Binary classification confusion matrix at given probability threshold.",
       .return_keys = "tp, tn, fp, fn, matrix"}
    );
    set_doc("accuracy", {.summary = "Binary classification accuracy at given threshold."});
    set_doc("precision", {.summary = "Binary classification precision (PPV) at given threshold."});
    set_doc("recall", {.summary = "Binary classification recall (sensitivity) at given threshold."});
    set_doc("f1_score", {.summary = "Binary classification F1 score at given threshold."});
    set_doc("roc_auc", {.summary = "Area Under the ROC Curve (AUC) for binary classification."});

    // Linear algebra & Statistical models
    set_doc("transpose", {.summary = "Matrix transpose."});
    set_doc("inverse", {.summary = "Matrix inverse (returns na if singular)."});
    set_doc("trace", {.summary = "Sum of diagonal elements of a square matrix."});
    set_doc("matmul", {.summary = "Matrix multiplication A * B."});
    set_doc("solve", {.summary = "Solve linear system A * X = B."});
    set_doc(
      "eigen",
      {.summary = "Eigenvalues and eigenvectors of a square matrix.",
       .return_keys = "values, vectors"}
    );
    set_doc(
      "svd",
      {.summary = "Singular Value Decomposition A = U * diag(d) * V^T.",
       .return_keys = "u, d, v"}
    );
    set_doc(
      "lm",
      {.summary = "Ordinary Least Squares (OLS) linear regression (with optional clustered SE).",
       .return_keys = "coefficients, standard_errors, vcov, t_stats, p_values, fitted, residuals, r_squared, adj_r_squared, f_stat, f_p_value, aic, bic, df_residual"}
    );
    set_doc(
      "glm",
      {.summary = "Generalized Linear Model via IRLS (binomial logistic or gaussian).",
       .options = "family: \"binomial\" | \"gaussian\"",
       .return_keys = "coefficients, standard_errors, z_stats, p_values, odds_ratios, vcov, fitted, residuals, null_deviance, residual_deviance, pseudo_r_squared, lr_stat, lr_p_value, aic, bic, converged"}
    );
    set_doc(
      "ridge",
      {.summary = "L2-regularized Ridge linear regression.",
       .return_keys = "coefficients, standard_errors, fitted, residuals, r_squared, adj_r_squared, effective_df, df_residual, lambda"}
    );
    set_doc(
      "vif",
      {.summary = "Variance Inflation Factor multicollinearity diagnostics.",
       .return_keys = "columns, vif, r_squared, tolerance, max_vif, has_multicollinearity"}
    );
    set_doc(
      "pca",
      {.summary = "Principal Component Analysis (SVD-based).",
       .return_keys = "scores, loadings, center, scale, sdev, explained_variance, explained_variance_ratio, cumulative_variance_ratio, n_components"}
    );
    set_doc(
      "kmeans",
      {.summary = "K-Means clustering (Lloyd's algorithm with k-means++ multi-start).",
       .return_keys = "clusters, centroids, inertia, tot_withinss, betweenss, totss, r_squared, silhouette, counts, iterations"}
    );
    set_doc(
      "predict",
      {.summary = "Generate predictions from a fitted lm, glm, or ridge model.",
       .options = "type: \"response\" | \"class\" (for binomial glm)"}
    );
    set_doc(
      "summary",
      {.summary = "Print and return formatted summary table for lm, glm, ridge, pca, or kmeans."}
    );
    set_doc("nrow", {.summary = "Number of rows in a matrix or DataFrame."});
    set_doc("ncol", {.summary = "Number of columns in a matrix or DataFrame."});
    set_doc("submatrix", {.summary = "Extract a (rows x cols) block starting at (r, c)."});

    // DataFrame, Array & Utility helpers
    set_doc("copy", {.summary = "Deep-copy an array, dict, DataFrame, or matrix."});
    set_doc("len", {.summary = "Length of a string, array, dict, DataFrame (rows), or matrix (elements)."});
    set_doc("type_of", {.summary = "Return runtime type name as a string."});
    set_doc("seq", {.summary = "Generate a numeric sequence from start to end with given step."});
    set_doc("for_each", {.summary = "Invoke fn(elem) for each element of an array."});
    set_doc("map", {.summary = "Transform each element of an array with fn(elem) and return a new array."});
    set_doc("filter", {.summary = "Lazily filter DataFrame rows using predicate fn (call collect() to materialize)."});
    set_doc("collect", {.summary = "Materialize a lazy filtered DataFrame."});
    set_doc("select", {.summary = "Select one or more columns from a DataFrame."});
    set_doc("head", {.summary = "Return the first n rows of a DataFrame or elements of an array."});
    set_doc("tail", {.summary = "Return the last n rows of a DataFrame or elements of an array."});
    set_doc("slice", {.summary = "Extract length rows/elements starting at zero-based offset."});
    set_doc("colnames", {.summary = "Return DataFrame column names as an array of strings."});
    set_doc("describe", {.summary = "Summary statistics DataFrame (count, na_count, mean, sd, min, quartiles, max)."});
    set_doc(
      "fill_na",
      {.summary = "Replace na values using a constant or imputation strategy.",
       .options = "strategy: \"constant\" | \"mean\" | \"median\" | \"min\" | \"max\" | \"ffill\" | \"bfill\""}
    );
    set_doc("mutate", {.summary = "Add or replace a DataFrame column from a constant, array, or row-wise lambda."});
    set_doc("rename", {.summary = "Rename a DataFrame column."});
    set_doc("drop_cols", {.summary = "Drop one or more columns from a DataFrame."});
    set_doc("sort", {.summary = "Sort an array or sort a DataFrame by column name."});
    set_doc("unique", {.summary = "Deduplicate an array or DataFrame rows (optionally by column)."});
    set_doc("value_counts", {.summary = "Frequency table of unique values in an array or DataFrame column."});
    set_doc(
      "agg",
      {.summary = "Group-by aggregation on a DataFrame.",
       .options = "op: \"count\" | \"sum\" | \"mean\" | \"median\" | \"min\" | \"max\" | \"var\" | \"sd\""}
    );
    set_doc(
      "join",
      {.summary = "Join two DataFrames on a shared key column.",
       .options = "how: \"inner\" | \"left\" | \"right\" | \"outer\""}
    );
    set_doc("bind_rows", {.summary = "Stack two DataFrames vertically (row-wise)."});
    set_doc("bind_cols", {.summary = "Concatenate two DataFrames horizontally (column-wise)."});
    set_doc("one_hot", {.summary = "One-hot encode categorical column(s) in a DataFrame."});
    set_doc(
      "get",
      {.summary = "Index into an array (index or bool mask), dict, matrix, DataFrame, or string.",
       .overloads =
         "get(input: array, indices: numeric|array) @ any|array\n"
         "get(input: dict, keys: string|array) @ any|array\n"
         "get(input: matrix, r: numeric, c: numeric) @ numeric\n"
         "get(input: dataframe, cols: string|array) @ array|dataframe\n"
         "get(input: string, indices: numeric|array) @ string|na"}
    );
    set_doc(
      "set",
      {.summary = "Set element(s), key(s), matrix cell, or DataFrame column and return the container.",
       .overloads =
         "set(input: array, indices: numeric|array, to: any|array) @ array\n"
         "set(input: dict, keys: string|array, to: any|array) @ dict\n"
         "set(input: matrix, r: numeric, c: numeric, to: numeric) @ matrix\n"
         "set(input: dataframe, cols: string, to: array) @ dataframe\n"
         "set(input: string, indices: numeric|array, to: string|array) @ string"}
    );

    // I/O
    set_doc("read_csv", {.summary = "Read a CSV file into a DataFrame using the SIMD CSV scanner."});
    set_doc("write_csv", {.summary = "Write a DataFrame or matrix to a CSV file."});

    // Plots
    set_doc("plot_hist", {.summary = "Render a histogram in the terminal (TUI) and optionally save to SVG."});
    set_doc("plot_scatter", {.summary = "Render a scatter plot (with optional OLS trendline & groups) in TUI / SVG."});
    set_doc("plot_line", {.summary = "Render a line plot (up to two series) in TUI / SVG."});
    set_doc("plot_bar", {.summary = "Render a bar chart for categories and values in TUI / SVG."});
    set_doc("plot_box", {.summary = "Render box-and-whisker plot(s) across groups in TUI / SVG."});
    set_doc("plot_heatmap", {.summary = "Render a matrix/DataFrame heatmap in TUI / SVG."});
    set_doc("plot_qq", {.summary = "Render a Normal Q-Q diagnostic plot in TUI / SVG."});
    set_doc("plot_residuals", {.summary = "Render a Residuals vs Fitted diagnostic plot for a fitted model in TUI / SVG."});
    set_doc(
      "plot_roc",
      {.summary = "Render an ROC curve in TUI / SVG and return ROC metrics.",
       .return_keys = "auc, fpr, tpr, thresholds"}
    );
  }
  template <typename Fn>
    requires IsInOrFalliblePtr<Fn>
  auto register_fn(
    std::string_view name,
    Fn fn_ptr,
    MaskType ret_mask = std::to_underlying(TypeFlag::Any)
  ) -> void {
    registry_[name] =
      std::make_shared<BuiltinFunction<Fn>>(name, fn_ptr, ret_mask);
  }

  template <typename Fn>
    requires IsInOrFalliblePtr<Fn>
  auto register_fn(std::string_view name, Fn fn_ptr, TypeFlag ret_flag)
    -> void {
    register_fn(name, fn_ptr, std::to_underlying(ret_flag));
  }

  template <typename Fn>
    requires IsInOrFalliblePtr<Fn>
  auto register_fn(
    std::string_view name,
    Fn fn_ptr,
    MaskType ret_mask,
    std::initializer_list<ParamSpec> specs
  ) -> void {
    registry_[name] = std::make_shared<BuiltinFunction<Fn>>(
      name, fn_ptr, ret_mask, std::vector<ParamSpec>{specs}
    );
  }

  template <typename Fn>
    requires IsInOrFalliblePtr<Fn>
  auto register_fn(
    std::string_view name,
    Fn fn_ptr,
    TypeFlag ret_flag,
    std::initializer_list<ParamSpec> specs
  ) -> void {
    register_fn(name, fn_ptr, std::to_underlying(ret_flag), specs);
  }

 public:
  [[nodiscard]] static auto instance() -> Registry const& {
    static Registry const reg{};
    return reg;
  }

  Registry() {
    using enum builtin_functions::BuiltinFunctions;
    using TF = TypeFlag;
    constexpr MaskType NumOrNa = TF::Numeric | TF::Na;

    // array(input: any...) @ array
    register_fn(builtin_kws(Array), cast::array_fn, TF::Array);
    // dict(input: any...) @ dict
    register_fn(builtin_kws(Dict), cast::dict_fn, TF::Dict);
    // na() @ na
    register_fn(builtin_kws(Na), cast::na_fn, TF::Na, {});
    // numeric(input: any) @ numeric
    register_fn(
      builtin_kws(Numeric), cast::numeric_fn, TF::Numeric, {{"input", TF::Any}}
    );
    // string(input: any = "") @ string
    register_fn(
      builtin_kws(String),
      cast::string_fn,
      TF::String,
      {{"input", TF::Any, true, "\"\""}}
    );
    // bool(input: any) @ bool
    register_fn(
      builtin_kws(Bool), cast::bool_fn, TF::Bool, {{"input", TF::Any}}
    );

    // is_array(input: any) @ bool
    register_fn(
      builtin_kws(IsArray), check::is_array_fn, TF::Bool, {{"input", TF::Any}}
    );
    // is_dict(input: any) @ bool
    register_fn(
      builtin_kws(IsDict), check::is_dict_fn, TF::Bool, {{"input", TF::Any}}
    );
    // is_na(input: any) @ bool
    register_fn(
      builtin_kws(IsNa), check::is_na_fn, TF::Bool, {{"input", TF::Any}}
    );
    // is_numeric(input: any) @ bool
    register_fn(
      builtin_kws(IsNumeric),
      check::is_numeric_fn,
      TF::Bool,
      {{"input", TF::Any}}
    );
    // is_string(input: any) @ bool
    register_fn(
      builtin_kws(IsString), check::is_string_fn, TF::Bool, {{"input", TF::Any}}
    );
    // is_bool(input: any) @ bool
    register_fn(
      builtin_kws(IsBool), check::is_bool_fn, TF::Bool, {{"input", TF::Any}}
    );

    // abs(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Abs), math::abs_fn, NumOrNa, {{"input", NumOrNa}});
    // sqrt(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Sqrt), math::sqrt_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // cbrt(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Cbrt), math::cbrt_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // log10(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Log10), math::log10_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // log2(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Log2), math::log2_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // ln(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Ln), math::ln_fn, NumOrNa, {{"input", NumOrNa}});
    // ceil(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Ceil), math::ceil_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // floor(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Floor), math::floor_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // round(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Round), math::round_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // trunc(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Trunc), math::trunc_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // sin(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Sin), math::sin_fn, NumOrNa, {{"input", NumOrNa}});
    // cos(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Cos), math::cos_fn, NumOrNa, {{"input", NumOrNa}});
    // tan(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Tan), math::tan_fn, NumOrNa, {{"input", NumOrNa}});
    // asin(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Asin), math::asin_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // acos(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Acos), math::acos_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // atan(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Atan), math::atan_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // sinh(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Sinh), math::sinh_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // cosh(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Cosh), math::cosh_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // tanh(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Tanh), math::tanh_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // exp(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Exp), math::exp_fn, NumOrNa, {{"input", NumOrNa}});
    // exp2(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Exp2), math::exp2_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // log1p(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Log1p), math::log1p_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // erf(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Erf), math::erf_fn, NumOrNa, {{"input", NumOrNa}});
    // erfc(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Erfc), math::erfc_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // tgamma(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(TGamma), math::tgamma_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // lgamma(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(LGamma), math::lgamma_fn, NumOrNa, {{"input", NumOrNa}}
    );

    // dnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DNorm),
      stats::dnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"mean", TF::Numeric, true, "0.0"},
       {"sd", TF::Numeric, true, "1.0"}}
    );
    // pnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PNorm),
      stats::pnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"mean", TF::Numeric, true, "0.0"},
       {"sd", TF::Numeric, true, "1.0"}}
    );
    // qnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QNorm),
      stats::qnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"mean", TF::Numeric, true, "0.0"},
       {"sd", TF::Numeric, true, "1.0"}}
    );
    // rnorm(n: numeric, mean: numeric = 0.0, sd: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RNorm),
      stats::rnorm_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"mean", TF::Numeric, true, "0.0"},
       {"sd", TF::Numeric, true, "1.0"}}
    );

    // dt(input: numeric|na, df: numeric) @ numeric|na
    register_fn(
      builtin_kws(DT),
      stats::dt_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df", TF::Numeric}}
    );
    // pt(input: numeric|na, df: numeric) @ numeric|na
    register_fn(
      builtin_kws(PT),
      stats::pt_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df", TF::Numeric}}
    );
    // qt(input: numeric|na, df: numeric) @ numeric|na
    register_fn(
      builtin_kws(QT),
      stats::qt_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df", TF::Numeric}}
    );
    // rt(n: numeric, df: numeric) @ array
    register_fn(
      builtin_kws(RT),
      stats::rt_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"df", TF::Numeric}}
    );

    // dchisq(input: numeric|na, df: numeric) @ numeric|na
    register_fn(
      builtin_kws(DChiSq),
      stats::dchisq_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df", TF::Numeric}}
    );
    // pchisq(input: numeric|na, df: numeric) @ numeric|na
    register_fn(
      builtin_kws(PChiSq),
      stats::pchisq_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df", TF::Numeric}}
    );
    // qchisq(input: numeric|na, df: numeric) @ numeric|na
    register_fn(
      builtin_kws(QChiSq),
      stats::qchisq_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df", TF::Numeric}}
    );
    // rchisq(n: numeric, df: numeric) @ array
    register_fn(
      builtin_kws(RChiSq),
      stats::rchisq_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"df", TF::Numeric}}
    );

    // df(input: numeric|na, df1: numeric, df2: numeric) @ numeric|na
    register_fn(
      builtin_kws(DF),
      stats::df_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df1", TF::Numeric}, {"df2", TF::Numeric}}
    );
    // pf(input: numeric|na, df1: numeric, df2: numeric) @ numeric|na
    register_fn(
      builtin_kws(PF),
      stats::pf_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df1", TF::Numeric}, {"df2", TF::Numeric}}
    );
    // qf(input: numeric|na, df1: numeric, df2: numeric) @ numeric|na
    register_fn(
      builtin_kws(QF),
      stats::qf_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"df1", TF::Numeric}, {"df2", TF::Numeric}}
    );
    // rf(n: numeric, df1: numeric, df2: numeric) @ array
    register_fn(
      builtin_kws(RF),
      stats::rf_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"df1", TF::Numeric}, {"df2", TF::Numeric}}
    );

    // dbinom(input: numeric|na, size: numeric, prob: numeric) @ numeric|na
    register_fn(
      builtin_kws(DBinom),
      stats::dbinom_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"size", TF::Numeric}, {"prob", TF::Numeric}}
    );
    // pbinom(input: numeric|na, size: numeric, prob: numeric) @ numeric|na
    register_fn(
      builtin_kws(PBinom),
      stats::pbinom_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"size", TF::Numeric}, {"prob", TF::Numeric}}
    );
    // qbinom(input: numeric|na, size: numeric, prob: numeric) @ numeric|na
    register_fn(
      builtin_kws(QBinom),
      stats::qbinom_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"size", TF::Numeric}, {"prob", TF::Numeric}}
    );
    // rbinom(n: numeric, size: numeric, prob: numeric) @ array
    register_fn(
      builtin_kws(RBinom),
      stats::rbinom_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"size", TF::Numeric}, {"prob", TF::Numeric}}
    );

    // dpois(input: numeric|na, lambda: numeric) @ numeric|na
    register_fn(
      builtin_kws(DPois),
      stats::dpois_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"lambda", TF::Numeric}}
    );
    // ppois(input: numeric|na, lambda: numeric) @ numeric|na
    register_fn(
      builtin_kws(PPois),
      stats::ppois_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"lambda", TF::Numeric}}
    );
    // qpois(input: numeric|na, lambda: numeric) @ numeric|na
    register_fn(
      builtin_kws(QPois),
      stats::qpois_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"lambda", TF::Numeric}}
    );
    // rpois(n: numeric, lambda: numeric) @ array
    register_fn(
      builtin_kws(RPois),
      stats::rpois_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"lambda", TF::Numeric}}
    );

    // dunif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DUnif),
      stats::dunif_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"min", TF::Numeric, true, "0.0"},
       {"max", TF::Numeric, true, "1.0"}}
    );
    // punif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PUnif),
      stats::punif_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"min", TF::Numeric, true, "0.0"},
       {"max", TF::Numeric, true, "1.0"}}
    );
    // qunif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QUnif),
      stats::qunif_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"min", TF::Numeric, true, "0.0"},
       {"max", TF::Numeric, true, "1.0"}}
    );
    // runif(n: numeric, min: numeric = 0.0, max: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RUnif),
      stats::runif_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"min", TF::Numeric, true, "0.0"},
       {"max", TF::Numeric, true, "1.0"}}
    );

    // dbeta(input: numeric|na, shape1: numeric, shape2: numeric) @ numeric|na
    register_fn(
      builtin_kws(DBeta),
      stats::dbeta_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape1", TF::Numeric}, {"shape2", TF::Numeric}}
    );
    // pbeta(input: numeric|na, shape1: numeric, shape2: numeric) @ numeric|na
    register_fn(
      builtin_kws(PBeta),
      stats::pbeta_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape1", TF::Numeric}, {"shape2", TF::Numeric}}
    );
    // qbeta(input: numeric|na, shape1: numeric, shape2: numeric) @ numeric|na
    register_fn(
      builtin_kws(QBeta),
      stats::qbeta_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape1", TF::Numeric}, {"shape2", TF::Numeric}}
    );
    // rbeta(n: numeric, shape1: numeric, shape2: numeric) @ array
    register_fn(
      builtin_kws(RBeta),
      stats::rbeta_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"shape1", TF::Numeric}, {"shape2", TF::Numeric}}
    );

    // dgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DGamma),
      stats::dgamma_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );
    // pgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PGamma),
      stats::pgamma_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );
    // qgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QGamma),
      stats::qgamma_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );
    // rgamma(n: numeric, shape: numeric, scale: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RGamma),
      stats::rgamma_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );

    // dexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(
      builtin_kws(DExp),
      stats::dexp_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"rate", TF::Numeric, true, "1.0"}}
    );
    // pexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(
      builtin_kws(PExp),
      stats::pexp_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"rate", TF::Numeric, true, "1.0"}}
    );
    // qexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(
      builtin_kws(QExp),
      stats::qexp_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"rate", TF::Numeric, true, "1.0"}}
    );
    // rexp(n: numeric, rate: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RExp),
      stats::rexp_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"rate", TF::Numeric, true, "1.0"}}
    );

    // dweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DWeibull),
      stats::dweibull_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );
    // pweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PWeibull),
      stats::pweibull_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );
    // qweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QWeibull),
      stats::qweibull_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );
    // rweibull(n: numeric, shape: numeric, scale: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RWeibull),
      stats::rweibull_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true, "1.0"}}
    );

    // dlogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(DLogis),
      stats::dlogis_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // plogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(PLogis),
      stats::plogis_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // qlogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(QLogis),
      stats::qlogis_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // rlogis(n: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RLogis),
      stats::rlogis_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );

    // dcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(DCauchy),
      stats::dcauchy_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // pcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(PCauchy),
      stats::pcauchy_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // qcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(QCauchy),
      stats::qcauchy_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // rcauchy(n: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RCauchy),
      stats::rcauchy_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );

    // dlnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DLNorm),
      stats::dlnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"meanlog", TF::Numeric, true, "0.0"},
       {"sdlog", TF::Numeric, true, "1.0"}}
    );
    // plnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PLNorm),
      stats::plnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"meanlog", TF::Numeric, true, "0.0"},
       {"sdlog", TF::Numeric, true, "1.0"}}
    );
    // qlnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QLNorm),
      stats::qlnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"meanlog", TF::Numeric, true, "0.0"},
       {"sdlog", TF::Numeric, true, "1.0"}}
    );
    // rlnorm(n: numeric, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RLNorm),
      stats::rlnorm_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"meanlog", TF::Numeric, true, "0.0"},
       {"sdlog", TF::Numeric, true, "1.0"}}
    );

    // dlaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(
      builtin_kws(DLaplace),
      stats::dlaplace_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // plaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(
      builtin_kws(PLaplace),
      stats::plaplace_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // qlaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(
      builtin_kws(QLaplace),
      stats::qlaplace_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );
    // rlaplace(n: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RLaplace),
      stats::rlaplace_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"location", TF::Numeric, true, "0.0"},
       {"scale", TF::Numeric, true, "1.0"}}
    );

    // digamma(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(DiGamma), stats::digamma_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // trigamma(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(TriGamma), stats::trigamma_fn, NumOrNa, {{"input", NumOrNa}}
    );
    // beta_func(a: numeric, b: numeric) @ numeric
    register_fn(
      builtin_kws(BetaFunc),
      stats::beta_func_fn,
      TF::Numeric,
      {{"a", TF::Numeric}, {"b", TF::Numeric}}
    );
    // zeta(input: numeric|na) @ numeric|na
    register_fn(
      builtin_kws(Zeta), stats::zeta_fn, NumOrNa, {{"input", NumOrNa}}
    );

    // set_seed(seed: numeric) @ na
    register_fn(
      builtin_kws(SetSeed), stats::set_seed_fn, TF::Na, {{"seed", TF::Numeric}}
    );
    // rand_int(n: numeric, min: numeric = 0.0, max: numeric = 100.0) @
    // array
    register_fn(
      builtin_kws(RandInt),
      stats::rand_int_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"min", TF::Numeric, true, "0.0"},
       {"max", TF::Numeric, true, "100.0"}}
    );
    // sample(input: dataframe|array, size: numeric, replace: bool = false) @
    // dataframe|array
    register_fn(
      builtin_kws(Sample),
      stats::sample_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array},
       {"size", TF::Numeric},
       {"replace", TF::Bool, true, "false"}}
    );
    // shuffle(input: dataframe|array, inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(Shuffle),
      stats::shuffle_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"inplace", TF::Bool, true, "false"}}
    );
    // train_test_split(input: dataframe|matrix|array, ratio: numeric = 0.8,
    // shuffle: bool = true) @ dict
    register_fn(
      builtin_kws(TrainTestSplit),
      stats::train_test_split_fn,
      TF::Dict,
      {{"input", TF::Dataframe | TF::Matrix | TF::Array},
       {"ratio", TF::Numeric, true, "0.8"},
       {"shuffle", TF::Bool, true, "true"}}
    );

    // drop_na(input: array|dataframe, inplace: bool = false, how: string =
    // "any") @ array|dataframe
    register_fn(
      builtin_kws(DropNa),
      stats::drop_na_fn,
      TF::Array | TF::Dataframe,
      {{"input", TF::Array | TF::Dataframe},
       {"inplace", TF::Bool, true, "false"},
       {"how", TF::String, true, "\"any\""}}
    );
    // mean(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Mean),
      stats::mean_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // median(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Median),
      stats::median_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // var(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Var),
      stats::var_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // sd(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Sd),
      stats::sd_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // min(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Min),
      stats::min_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // max(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Max),
      stats::max_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // sum(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Sum),
      stats::sum_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // quantile(input: array, probs: numeric|array = 0.5, na_rm: bool = false)
    // @ numeric|array|na
    register_fn(
      builtin_kws(Quantile),
      stats::quantile_fn,
      TF::Numeric | TF::Array | TF::Na,
      {{"input", TF::Array},
       {"probs", TF::Numeric | TF::Array, true, "0.5"},
       {"na_rm", TF::Bool, true, "false"}}
    );
    // iqr(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Iqr),
      stats::iqr_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // skewness(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Skewness),
      stats::skewness_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // kurtosis(input: array, excess: bool = true, na_rm: bool = false) @
    // numeric|na
    register_fn(
      builtin_kws(Kurtosis),
      stats::kurtosis_fn,
      NumOrNa,
      {{"input", TF::Array},
       {"excess", TF::Bool, true, "true"},
       {"na_rm", TF::Bool, true, "false"}}
    );
    // zscore(input: array, na_rm: bool = false) @ array
    register_fn(
      builtin_kws(ZScore),
      stats::zscore_fn,
      TF::Array,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true, "false"}}
    );
    // cov(input: matrix|dataframe|array, y: array = na) @ numeric|matrix|na
    register_fn(
      builtin_kws(Cov),
      stats::cov_fn,
      TF::Numeric | TF::Matrix | TF::Na,
      {{"input", TF::Matrix | TF::Dataframe | TF::Array},
       {"y", TF::Array | TF::Na, true, "na"}}
    );
    // cor(input: matrix|dataframe|array, y: array = na, method: string =
    // "pearson") @ numeric|matrix|na
    register_fn(
      builtin_kws(Cor),
      stats::cor_fn,
      TF::Numeric | TF::Matrix | TF::Na,
      {{"input", TF::Matrix | TF::Dataframe | TF::Array},
       {"y", TF::Array | TF::Na, true, "na"},
       {"method", TF::String, true, "\"pearson\""}}
    );
    // t_test(input: array, y: array = na, mu: numeric = 0.0, paired: bool =
    // false, var_equal: bool = false, conf_level: numeric = 0.95) @ dict
    register_fn(
      builtin_kws(TTest),
      stats::t_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array | TF::Na, true, "na"},
       {"mu", TF::Numeric, true, "0.0"},
       {"paired", TF::Bool, true, "false"},
       {"var_equal", TF::Bool, true, "false"},
       {"conf_level", TF::Numeric, true, "0.95"}}
    );
    // chisq_test(input: array|matrix, expected: array = na) @ dict
    register_fn(
      builtin_kws(ChiSqTest),
      stats::chisq_test_fn,
      TF::Dict,
      {{"input", TF::Array | TF::Matrix},
       {"expected", TF::Array | TF::Na, true, "na"}}
    );
    // anova(input: array, groups: array = na) @ dict
    register_fn(
      builtin_kws(Anova),
      stats::anova_fn,
      TF::Dict,
      {{"input", TF::Array}, {"groups", TF::Array | TF::Na, true, "na"}}
    );
    // normality_test(input: array, na_rm: bool = false) @ dict
    register_fn(
      builtin_kws(NormalityTest),
      stats::normality_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"method", TF::String, true, "\"jb\""},
       {"na_rm", TF::Bool, true, "false"}}
    );
    // cor_test(input: array, y: array, method: string = "pearson", conf_level:
    // numeric = 0.95) @ dict
    register_fn(
      builtin_kws(CorTest),
      stats::cor_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array},
       {"method", TF::String, true, "\"pearson\""},
       {"conf_level", TF::Numeric, true, "0.95"}}
    );
    // wilcox_test(input: array, y: array = na, mu: numeric = 0.0, paired: bool
    // = false, correct: bool = true) @ dict
    register_fn(
      builtin_kws(WilcoxTest),
      stats::wilcox_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array | TF::Na, true, "na"},
       {"mu", TF::Numeric, true, "0.0"},
       {"paired", TF::Bool, true, "false"},
       {"correct", TF::Bool, true, "true"}}
    );
    // kruskal_test(input: array, groups: array = na) @ dict
    register_fn(
      builtin_kws(KruskalTest),
      stats::kruskal_test_fn,
      TF::Dict,
      {{"input", TF::Array}, {"groups", TF::Array | TF::Na, true, "na"}}
    );
    // friedman_test(input: matrix|dataframe|array) @ dict
    register_fn(
      builtin_kws(FriedmanTest),
      stats::friedman_test_fn,
      TF::Dict,
      {{"input", TF::Matrix | TF::Dataframe | TF::Array}}
    );
    // levene_test(input: array, groups: array = na, center: string = "median")
    // @ dict
    register_fn(
      builtin_kws(LeveneTest),
      stats::levene_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"groups", TF::Array | TF::Na, true, "na"},
       {"center", TF::String, true, "\"median\""}}
    );
    // ks_test(input: array, y: array = na, mean: numeric = 0.0, sd: numeric =
    // 1.0) @ dict
    register_fn(
      builtin_kws(KsTest),
      stats::ks_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array | TF::Na, true, "na"},
       {"mean", TF::Numeric, true, "0.0"},
       {"sd", TF::Numeric, true, "1.0"}}
    );
    // runs_test(input: array, threshold: numeric = na, na_rm: bool = false) @
    // dict
    register_fn(
      builtin_kws(RunsTest),
      stats::runs_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"threshold", TF::Numeric | TF::Na, true, "na"},
       {"na_rm", TF::Bool, true, "false"}}
    );
    // ljung_box(input: array, lags: numeric = -1.0, fit_dof: numeric = 0.0,
    // na_rm: bool = false) @ dict
    register_fn(
      builtin_kws(LjungBox),
      stats::ljung_box_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"lags", TF::Numeric, true, "-1.0"},
       {"fit_dof", TF::Numeric, true, "0.0"},
       {"na_rm", TF::Bool, true, "false"}}
    );
    // mse(actual: matrix|array, predicted: matrix|array) @ numeric
    register_fn(
      builtin_kws(Mse),
      stats::mse_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array}}
    );
    // rmse(actual: matrix|array, predicted: matrix|array) @ numeric
    register_fn(
      builtin_kws(Rmse),
      stats::rmse_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array}}
    );
    // mae(actual: matrix|array, predicted: matrix|array) @ numeric
    register_fn(
      builtin_kws(Mae),
      stats::mae_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array}}
    );
    // confusion_matrix(actual: matrix|array, predicted: matrix|array,
    // threshold: numeric = 0.5) @ dict
    register_fn(
      builtin_kws(ConfusionMatrix),
      stats::confusion_matrix_fn,
      TF::Dict,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true, "0.5"}}
    );
    // accuracy(actual: matrix|array, predicted: matrix|array, threshold:
    // numeric = 0.5) @ numeric
    register_fn(
      builtin_kws(Accuracy),
      stats::accuracy_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true, "0.5"}}
    );
    // precision(actual: matrix|array, predicted: matrix|array, threshold:
    // numeric = 0.5) @ numeric
    register_fn(
      builtin_kws(Precision),
      stats::precision_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true, "0.5"}}
    );
    // recall(actual: matrix|array, predicted: matrix|array, threshold: numeric
    // = 0.5) @ numeric
    register_fn(
      builtin_kws(Recall),
      stats::recall_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true, "0.5"}}
    );
    // f1_score(actual: matrix|array, predicted: matrix|array, threshold:
    // numeric = 0.5) @ numeric
    register_fn(
      builtin_kws(F1Score),
      stats::f1_score_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true, "0.5"}}
    );
    // r2_score(actual: matrix|array, predicted: matrix|array) @ numeric
    register_fn(
      builtin_kws(R2Score),
      stats::r2_score_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array}}
    );
    // roc_auc(actual: matrix|array, predicted: matrix|array) @ numeric
    register_fn(
      builtin_kws(RocAuc),
      stats::roc_auc_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array}}
    );
    // durbin_watson(input: dict|matrix|array) @ numeric
    register_fn(
      builtin_kws(DurbinWatson),
      stats::durbin_watson_fn,
      TF::Numeric,
      {{"input", TF::Dict | TF::Matrix | TF::Array}}
    );

    // matrix(input: array|dataframe) @ matrix
    // matrix(rows: numeric, cols: numeric, value: numeric = 0.0) @ matrix
    // matrix(input: array, rows: numeric, cols: numeric) @ matrix
    register_fn(builtin_kws(Matrix), linalg::matrix_fn, TF::Matrix);
    // transpose(input: matrix) @ matrix
    register_fn(
      builtin_kws(Transpose),
      linalg::transpose_fn,
      TF::Matrix,
      {{"input", TF::Matrix}}
    );
    // inverse(input: matrix) @ matrix|na
    register_fn(
      builtin_kws(Inverse),
      linalg::inverse_fn,
      TF::Matrix | TF::Na,
      {{"input", TF::Matrix}}
    );
    // trace(input: matrix) @ numeric
    register_fn(
      builtin_kws(Trace), linalg::trace_fn, TF::Numeric, {{"input", TF::Matrix}}
    );
    // matmul(a: matrix, b: matrix) @ matrix
    register_fn(
      builtin_kws(Matmul),
      linalg::matmul_fn,
      TF::Matrix,
      {{"a", TF::Matrix}, {"b", TF::Matrix}}
    );
    // solve(a: matrix, b: matrix) @ matrix
    register_fn(
      builtin_kws(Solve),
      linalg::solve_fn,
      TF::Matrix,
      {{"a", TF::Matrix}, {"b", TF::Matrix}}
    );
    // eigen(input: matrix) @ dict
    register_fn(
      builtin_kws(Eigen), linalg::eigen_fn, TF::Dict, {{"input", TF::Matrix}}
    );
    // svd(input: matrix) @ dict
    register_fn(
      builtin_kws(Svd), linalg::svd_fn, TF::Dict, {{"input", TF::Matrix}}
    );
    // lm(x: matrix, y: matrix, intercept: bool = true, cluster: array = na) @
    // dict
    register_fn(
      builtin_kws(Lm),
      linalg::lm_fn,
      TF::Dict,
      {{"x", TF::Matrix},
       {"y", TF::Matrix},
       {"intercept", TF::Bool, true, "true"},
       {"cluster", TF::Array | TF::Na, true, "na"}}
    );
    // glm(x: matrix|dataframe, y: matrix|array, family: string = "binomial",
    // intercept: bool = true, max_iter: numeric = 100.0, tol: numeric = 1e-8,
    // cluster: array = na) @ dict
    register_fn(
      builtin_kws(Glm),
      linalg::glm_fn,
      TF::Dict,
      {{"x", TF::Matrix | TF::Dataframe},
       {"y", TF::Matrix | TF::Array},
       {"family", TF::String, true, "\"binomial\""},
       {"intercept", TF::Bool, true, "true"},
       {"max_iter", TF::Numeric, true, "100.0"},
       {"tol", TF::Numeric, true, "1e-8"},
       {"cluster", TF::Array | TF::Na, true, "na"}}
    );
    // ridge(x: matrix|dataframe, y: matrix|array, lambda: numeric = 1.0,
    // intercept: bool = true, standardize: bool = false) @ dict
    register_fn(
      builtin_kws(Ridge),
      linalg::ridge_fn,
      TF::Dict,
      {{"x", TF::Matrix | TF::Dataframe},
       {"y", TF::Matrix | TF::Array},
       {"lambda", TF::Numeric, true, "1.0"},
       {"intercept", TF::Bool, true, "true"},
       {"standardize", TF::Bool, true, "false"}}
    );
    // vif(input: matrix|dataframe) @ dict
    register_fn(
      builtin_kws(Vif),
      linalg::vif_fn,
      TF::Dict,
      {{"input", TF::Matrix | TF::Dataframe}}
    );
    // pca(input: matrix|dataframe, scale: bool = true, center: bool = true,
    // n_components: numeric = -1.0) @ dict
    register_fn(
      builtin_kws(Pca),
      linalg::pca_fn,
      TF::Dict,
      {{"input", TF::Matrix | TF::Dataframe},
       {"scale", TF::Bool, true, "true"},
       {"center", TF::Bool, true, "true"},
       {"n_components", TF::Numeric, true, "-1.0"}}
    );
    // kmeans(input: matrix|dataframe, k: numeric, max_iter: numeric = 100.0,
    // tol: numeric = 1e-6, nstart: numeric = 25.0, seed: numeric = 42.0) @ dict
    register_fn(
      builtin_kws(KMeans),
      linalg::kmeans_fn,
      TF::Dict,
      {{"input", TF::Matrix | TF::Dataframe},
       {"k", TF::Numeric},
       {"max_iter", TF::Numeric, true, "100.0"},
       {"tol", TF::Numeric, true, "1e-6"},
       {"nstart", TF::Numeric, true, "25.0"},
       {"seed", TF::Numeric, true, "42.0"}}
    );
    // predict(model: dict, x: matrix, type: string = "response", threshold:
    // numeric = 0.5) @ matrix
    register_fn(
      builtin_kws(Predict),
      linalg::predict_fn,
      TF::Matrix,
      {{"model", TF::Dict},
       {"x", TF::Matrix},
       {"type", TF::String, true, "\"response\""},
       {"threshold", TF::Numeric, true, "0.5"}}
    );
    // summary(input: dict, labels: array = na, conf_level: numeric = 0.95,
    // show: bool = true) @ dict
    register_fn(
      builtin_kws(Summary),
      linalg::summary_fn,
      TF::Dict,
      {{"input", TF::Dict},
       {"labels", TF::Array | TF::Na, true, "na"},
       {"conf_level", TF::Numeric, true, "0.95"},
       {"show", TF::Bool, true, "true"}}
    );
    // nrow(input: matrix|dataframe) @ numeric
    register_fn(
      builtin_kws(NRow),
      linalg::nrow_fn,
      TF::Numeric,
      {{"input", TF::Matrix | TF::Dataframe}}
    );
    // ncol(input: matrix|dataframe) @ numeric
    register_fn(
      builtin_kws(NCol),
      linalg::ncol_fn,
      TF::Numeric,
      {{"input", TF::Matrix | TF::Dataframe}}
    );
    // submatrix(input: matrix, r: numeric, c: numeric, rows: numeric, cols:
    // numeric) @ matrix
    register_fn(
      builtin_kws(Submatrix),
      linalg::mat_sub_fn,
      TF::Matrix,
      {{"input", TF::Matrix},
       {"r", TF::Numeric},
       {"c", TF::Numeric},
       {"rows", TF::Numeric},
       {"cols", TF::Numeric}}
    );

    // copy(input: any) @ any
    register_fn(
      builtin_kws(Copy), utils::copy_fn, TF::Any, {{"input", TF::Any}}
    );
    // len(input: any) @ numeric
    register_fn(
      builtin_kws(Len), utils::len_fn, TF::Numeric, {{"input", TF::Any}}
    );
    // type_of(input: any) @ string
    register_fn(
      builtin_kws(TypeOf), utils::type_of_fn, TF::String, {{"input", TF::Any}}
    );
    // seq(start: numeric, end: numeric, step: numeric = 1.0) @ array
    register_fn(
      builtin_kws(Seq),
      utils::seq_fn,
      TF::Array,
      {{"start", TF::Numeric},
       {"end", TF::Numeric},
       {"step", TF::Numeric, true, "1.0"}}
    );
    // for_each(input: array, fn: func) @ na
    register_fn(
      builtin_kws(ForEach),
      utils::for_each_fn,
      TF::Na,
      {{"input", TF::Array}, {"fn", TF::Func}}
    );
    // map(input: array, fn: func) @ array
    register_fn(
      builtin_kws(Map),
      utils::map_fn,
      TF::Array,
      {{"input", TF::Array}, {"fn", TF::Func}}
    );
    // filter(input: dataframe, fn: func) @ dataframe
    register_fn(
      builtin_kws(Filter),
      utils::filter_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe}, {"fn", TF::Func}}
    );
    // collect(input: dataframe) @ dataframe
    register_fn(
      builtin_kws(Collect),
      utils::collect_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe}}
    );
    // select(input: dataframe, cols: string|array, inplace: bool = false) @
    // dataframe
    register_fn(
      builtin_kws(Select),
      utils::select_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"cols", TF::String | TF::Array},
       {"inplace", TF::Bool, true, "false"}}
    );
    // head(input: dataframe|array, n: numeric = 5.0) @ dataframe|array
    register_fn(
      builtin_kws(Head),
      utils::head_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"n", TF::Numeric, true, "5.0"}}
    );
    // tail(input: dataframe|array, n: numeric = 5.0) @ dataframe|array
    register_fn(
      builtin_kws(Tail),
      utils::tail_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"n", TF::Numeric, true, "5.0"}}
    );
    // slice(input: dataframe|array, offset: numeric, length: numeric) @
    // dataframe|array
    register_fn(
      builtin_kws(Slice),
      utils::slice_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array},
       {"offset", TF::Numeric},
       {"length", TF::Numeric}}
    );
    // colnames(input: dataframe) @ array
    register_fn(
      builtin_kws(ColNames),
      utils::colnames_fn,
      TF::Array,
      {{"input", TF::Dataframe}}
    );
    // describe(input: dataframe) @ dataframe
    register_fn(
      builtin_kws(Describe),
      utils::describe_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe}}
    );
    // fill_na(input: dataframe|array, value: any = na, strategy: string =
    // "constant", inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(FillNa),
      utils::fill_na_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array},
       {"value", TF::Any, true, "na"},
       {"strategy", TF::String, true, "\"constant\""},
       {"inplace", TF::Bool, true, "false"}}
    );
    // mutate(input: dataframe, col: string, value: any, inplace: bool = false)
    // @ dataframe
    register_fn(
      builtin_kws(Mutate),
      utils::mutate_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"col", TF::String},
       {"value", TF::Any},
       {"inplace", TF::Bool, true, "false"}}
    );
    // rename(input: dataframe, old_name: string, new_name: string, inplace:
    // bool = false) @ dataframe
    register_fn(
      builtin_kws(Rename),
      utils::rename_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"old_name", TF::String},
       {"new_name", TF::String},
       {"inplace", TF::Bool, true, "false"}}
    );
    // drop_cols(input: dataframe, cols: string|array, inplace: bool = false) @
    // dataframe
    register_fn(
      builtin_kws(DropCols),
      utils::drop_cols_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"cols", TF::String | TF::Array},
       {"inplace", TF::Bool, true, "false"}}
    );
    // sort(input: dataframe|array, by: string = "", desc: bool = false,
    // inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(Sort),
      utils::sort_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array},
       {"by", TF::String, true, "\"\""},
       {"desc", TF::Bool, true, "false"},
       {"inplace", TF::Bool, true, "false"}}
    );
    // unique(input: dataframe|array, by: string = "") @ dataframe|array
    register_fn(
      builtin_kws(Unique),
      utils::unique_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"by", TF::String, true, "\"\""}}
    );
    // value_counts(input: array|dataframe, col: string = "") @ dataframe
    register_fn(
      builtin_kws(ValueCounts),
      utils::value_counts_fn,
      TF::Dataframe,
      {{"input", TF::Array | TF::Dataframe}, {"col", TF::String, true, "\"\""}}
    );
    // agg(input: dataframe, by: string|array, target: string, op: string|array
    // = "mean") @ dataframe
    register_fn(
      builtin_kws(Agg),
      utils::agg_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"by", TF::String | TF::Array},
       {"target", TF::String},
       {"op", TF::String | TF::Array, true, "\"mean\""}}
    );
    // join(left: dataframe, right: dataframe, on: string, how: string =
    // "inner") @ dataframe
    register_fn(
      builtin_kws(Join),
      utils::join_fn,
      TF::Dataframe,
      {{"left", TF::Dataframe},
       {"right", TF::Dataframe},
       {"on", TF::String},
       {"how", TF::String, true, "\"inner\""}}
    );
    // bind_rows(top: dataframe, bottom: dataframe) @ dataframe
    register_fn(
      builtin_kws(BindRows),
      utils::bind_rows_fn,
      TF::Dataframe,
      {{"top", TF::Dataframe}, {"bottom", TF::Dataframe}}
    );
    // bind_cols(left: dataframe, right: dataframe) @ dataframe
    register_fn(
      builtin_kws(BindCols),
      utils::bind_cols_fn,
      TF::Dataframe,
      {{"left", TF::Dataframe}, {"right", TF::Dataframe}}
    );

    // one_hot(input: dataframe, cols: string|array, drop_first: bool = true) @
    // dataframe
    register_fn(
      builtin_kws(OneHot),
      utils::one_hot_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"cols", TF::String | TF::Array},
       {"drop_first", TF::Bool, true, "true"}}
    );

    // read_csv(file: string) @ dataframe
    register_fn(
      builtin_kws(ReadCsv),
      io::read_csv_fn,
      TF::Dataframe,
      {{"file", TF::String}}
    );
    // write_csv(input: dataframe|matrix, file: string) @ bool
    register_fn(
      builtin_kws(WriteCsv),
      io::write_csv_fn,
      TF::Bool,
      {{"input", TF::Dataframe | TF::Matrix}, {"file", TF::String}}
    );

    // plot_hist(input: array|matrix, bins: numeric = 10.0, title: string =
    // "Histogram", file: string = "", show: bool = true, color: bool = true) @
    // bool
    register_fn(
      builtin_kws(PlotHist),
      plot::plot_hist_fn,
      TF::Bool,
      {{"input", TF::Array | TF::Matrix},
       {"bins", TF::Numeric, true, "10.0"},
       {"title", TF::String, true, "\"Histogram\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_scatter(x: array|matrix, y: array|matrix, group: array|matrix = na,
    // title: string = "Scatter Plot", xlabel: string = "X", ylabel: string =
    // "Y", trendline: bool = true, file: string = "", show: bool = true, color:
    // bool = true) @ bool
    register_fn(
      builtin_kws(PlotScatter),
      plot::plot_scatter_fn,
      TF::Bool,
      {{"x", TF::Array | TF::Matrix},
       {"y", TF::Array | TF::Matrix},
       {"group", TF::Array | TF::Matrix | TF::Na, true, "na"},
       {"title", TF::String, true, "\"Scatter Plot\""},
       {"xlabel", TF::String, true, "\"X\""},
       {"ylabel", TF::String, true, "\"Y\""},
       {"subtitle", TF::String, true, "\"\""},
       {"trendline", TF::Bool, true, "true"},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_line(y: array|matrix, x: array|matrix = na, y2: array|matrix = na,
    // title: string = "Line Plot", xlabel: string = "Index", ylabel: string =
    // "Value", file: string = "", show: bool = true, color: bool = true) @ bool
    register_fn(
      builtin_kws(PlotLine),
      plot::plot_line_fn,
      TF::Bool,
      {{"y", TF::Array | TF::Matrix},
       {"x", TF::Array | TF::Matrix | TF::Na, true, "na"},
       {"y2", TF::Array | TF::Matrix | TF::Na, true, "na"},
       {"title", TF::String, true, "\"Line Plot\""},
       {"xlabel", TF::String, true, "\"Index\""},
       {"ylabel", TF::String, true, "\"Value\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_bar(categories: array, values: array|matrix, title: string = "Bar
    // Chart", file: string = "", show: bool = true, color: bool = true) @ bool
    register_fn(
      builtin_kws(PlotBar),
      plot::plot_bar_fn,
      TF::Bool,
      {{"categories", TF::Array},
       {"values", TF::Array | TF::Matrix},
       {"title", TF::String, true, "\"Bar Chart\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_box(input: array|matrix, groups: array = na, labels: array = na,
    // title: string = "Box Plot", file: string = "", show: bool = true, color:
    // bool = true) @ bool
    register_fn(
      builtin_kws(PlotBox),
      plot::plot_box_fn,
      TF::Bool,
      {{"input", TF::Array | TF::Matrix},
       {"groups", TF::Array | TF::Na, true, "na"},
       {"labels", TF::Array | TF::Na, true, "na"},
       {"title", TF::String, true, "\"Box Plot\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_heatmap(input: matrix|dataframe, labels: array = na, title: string =
    // "Heatmap", file: string = "", show: bool = true, color: bool = true) @
    // bool
    register_fn(
      builtin_kws(PlotHeatmap),
      plot::plot_heatmap_fn,
      TF::Bool,
      {{"input", TF::Matrix | TF::Dataframe},
       {"labels", TF::Array | TF::Na, true, "na"},
       {"title", TF::String, true, "\"Heatmap\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_qq(input: array|matrix, title: string = "Normal Q-Q Plot", xlabel:
    // string = "Theoretical Quantiles (Z)", ylabel: string = "Standardized
    // Sample Quantiles", file: string = "", show: bool = true, color: bool =
    // true) @ bool
    register_fn(
      builtin_kws(PlotQQ),
      plot::plot_qq_fn,
      TF::Bool,
      {{"input", TF::Array | TF::Matrix},
       {"title", TF::String, true, "\"Normal Q-Q Plot\""},
       {"xlabel", TF::String, true, "\"Theoretical Quantiles (Z)\""},
       {"ylabel", TF::String, true, "\"Standardized Sample Quantiles\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_residuals(model: dict, title: string = "Residuals vs Fitted",
    // xlabel: string = "Fitted Values (Y_hat)", ylabel: string = "Residuals
    // (e)", subtitle: string = "", file: string = "", show: bool = true, color:
    // bool = true) @ bool
    register_fn(
      builtin_kws(PlotResiduals),
      plot::plot_residuals_fn,
      TF::Bool,
      {{"model", TF::Dict},
       {"title", TF::String, true, "\"Residuals vs Fitted\""},
       {"xlabel", TF::String, true, "\"Fitted Values (Y_hat)\""},
       {"ylabel", TF::String, true, "\"Residuals (e)\""},
       {"subtitle", TF::String, true, "\"\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );
    // plot_roc(actual: matrix|array, predicted: matrix|array, title: string =
    // "ROC Curve", xlabel: string = "1 - Specificity (FPR)", ylabel: string =
    // "Sensitivity (TPR)", file: string = "", show: bool = true, color: bool =
    // true) @ dict
    register_fn(
      builtin_kws(PlotRoc),
      plot::plot_roc_fn,
      TF::Dict,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"title", TF::String, true, "\"ROC Curve\""},
       {"xlabel", TF::String, true, "\"1 - Specificity (FPR)\""},
       {"ylabel", TF::String, true, "\"Sensitivity (TPR)\""},
       {"file", TF::String, true, "\"\""},
       {"show", TF::Bool, true, "true"},
       {"color", TF::Bool, true, "true"}}
    );

    // get(input: array, indices: numeric|array) @ any|array
    // get(input: dict, keys: string|array) @ any|array
    // get(input: matrix, r: numeric, c: numeric) @ numeric
    // get(input: dataframe, cols: string|array) @ array|dataframe
    // get(input: string, indices: numeric|array) @ string|na
    // get(input: numeric|bool|na, indices: numeric|array) @ any|array
    register_fn(builtin_kws(Get), utils::get_fn, TF::Any);

    // set(input: array, indices: numeric|array, to: any|array) @ array
    // set(input: dict, keys: string|array, to: any|array) @ dict
    // set(input: matrix, r: numeric, c: numeric, to: numeric) @ matrix
    // set(input: dataframe, cols: string, to: array) @ dataframe
    // set(input: string, indices: numeric|array, to: string|array) @ string
    // set(input: numeric|bool|na, indices: numeric|array, to: any) @ array
    register_fn(builtin_kws(Set), utils::set_fn, TF::Any);

    // if_else(condition: bool, true_fn: func, false_fn: func) @ any
    register_fn(
      builtin_kws(IfElse),
      +[](ArgsMap const& args) -> Expected<RuntimeValue> {
        auto const cond_res = get_req_typed<BooleanType>(args, "condition");
        if(!cond_res)
          return std::unexpected(std::move(cond_res.error()));
        auto const true_res = get_req_typed<LambdaType>(args, "true_fn");
        if(!true_res)
          return std::unexpected(std::move(true_res.error()));
        auto const false_res = get_req_typed<LambdaType>(args, "false_fn");
        if(!false_res)
          return std::unexpected(std::move(false_res.error()));

        return (**cond_res) ? (**true_res)->call({}) : (**false_res)->call({});
      },
      TF::Any,
      {{"condition", TF::Bool}, {"true_fn", TF::Func}, {"false_fn", TF::Func}}
    );

    // print(input: any, formats: array) @ na
    register_fn(
      builtin_kws(Print),
      +[](ArgsMap const& args) -> Expected<RuntimeValue> {
        auto const input_it = args.find("input");
        if(input_it == args.end())
          return RuntimeValue{NaType{}};

        auto const& val = input_it->second;

        if(auto const* str_val = std::get_if<StringType>(&val)) {
          if(auto const fmt_it = args.find("formats"); fmt_it != args.end()) {
            auto const* formats_arr = std::get_if<ArrayType>(&fmt_it->second);
            if(!formats_arr) {
              return make_error(
                ErrorCode::InvalidArgumentType,
                "argument 'formats' in print() must be an array."
              );
            }
            auto const& fmt_str = *str_val;
            auto const& vec = (*formats_arr)->get_vec();

            std::string result{};
            result.reserve(fmt_str.length() + (vec.size() * 10));
            auto out = std::back_inserter(result);

            auto arr_idx = 0UZ;
            for(char const ch : fmt_str) {
              if(ch == '%' && arr_idx < vec.size()) {
                std::format_to(
                  out, "{}", data_structs::to_string(vec[arr_idx++])
                );
              } else {
                *out++ = ch;
              }
            }
            std::println("{}", result);
            return RuntimeValue{NaType{}};
          }
          std::println("{}", *str_val);
          return RuntimeValue{NaType{}};
        }

        std::println("{}", data_structs::to_string(val));
        return RuntimeValue{NaType{}};
      },
      TF::Na,
      {{"input", TF::Any, true, "\"\""}, {"formats", TF::Array, true, "array()"}}
    );

    init_docs();
  }

  [[nodiscard]] auto contains(std::string_view fn) const noexcept -> bool {
    return registry_.contains(fn);
  }

  [[nodiscard]] auto find(std::string_view fn) const noexcept
    -> decltype(registry_)::const_iterator {
    return registry_.find(fn);
  }

  [[nodiscard]] auto end() const noexcept
    -> decltype(registry_)::const_iterator {
    return registry_.end();
  }

  [[nodiscard]] auto doc(std::string_view fn) const noexcept
    -> BuiltinDoc const* {
    if(auto const it = docs_.find(fn); it != docs_.end()) {
      return &it->second;
    }
    return nullptr;
  }

  [[nodiscard]] static auto all_tokens_match(
    std::string_view query, std::string_view candidate
  ) -> bool {
    bool any_token = false;
    std::size_t pos = 0UZ;
    while(pos < query.size()) {
      auto next = query.find('_', pos);
      if(next == std::string_view::npos) {
        next = query.size();
      }
      auto const tok = query.substr(pos, next - pos);
      pos = next + 1UZ;
      if(tok.empty()) {
        continue;
      }
      any_token = true;
      auto const norm_tok = normalize_name(tok);
      if(norm_tok.empty() || !candidate.contains(norm_tok)) {
        return false;
      }
    }
    return any_token;
  }

  [[nodiscard]] auto suggest(
    std::string_view query, std::size_t max_results = 6UZ
  ) const -> std::vector<std::string_view> {
    if(query.empty()) {
      return {};
    }
    auto const norm_q = normalize_name(query);
    if(norm_q.empty()) {
      return {};
    }

    struct Candidate {
      std::string_view name;
      int tier; // 0 = exact norm, 1 = prefix/token match, 2 = substring, 3 = fuzzy
      std::size_t dist;
    };

    std::vector<Candidate> candidates;
    std::size_t const max_dist = std::clamp(norm_q.size() / 2UZ + 1UZ, 2UZ, 4UZ);
    bool const has_sep = query.contains('_');
    bool has_exact_norm = false;

    for(auto const& [name, _] : registry_) {
      auto const norm_n = normalize_name(name);
      auto const dist = edit_distance(norm_q, norm_n);
      if(norm_q == norm_n) {
        has_exact_norm = true;
        candidates.push_back({name, 0, 0UZ});
      } else if(norm_q.size() >= 2UZ && norm_n.starts_with(norm_q)) {
        candidates.push_back({name, 1, dist});
      } else if(has_sep && all_tokens_match(query, norm_n)) {
        candidates.push_back({name, 1, dist});
      } else if(
        norm_q.size() >= 3UZ &&
        (norm_n.contains(norm_q) || norm_q.contains(norm_n))
      ) {
        candidates.push_back({name, 2, dist});
      } else if(dist <= max_dist) {
        candidates.push_back({name, 3, dist});
      }
    }

    std::ranges::sort(candidates, [](Candidate const& a, Candidate const& b) {
      if(a.tier != b.tier) {
        return a.tier < b.tier;
      }
      if(a.dist != b.dist) {
        return a.dist < b.dist;
      }
      return a.name < b.name;
    });

    std::vector<std::string_view> res;
    res.reserve(std::min(max_results, candidates.size()));
    for(auto const& c : candidates) {
      if(has_exact_norm && c.tier == 3 && c.dist > 2UZ) {
        continue;
      }
      res.push_back(c.name);
      if(res.size() >= max_results) {
        break;
      }
    }
    return res;
  }
};
} // namespace state::builtins
