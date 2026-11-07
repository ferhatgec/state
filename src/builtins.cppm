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

  BuiltinFunction(
    std::string_view n,
    Fn f,
    MaskType r_mask = std::to_underlying(TypeFlag::Any)
  ) noexcept
      : func_name(n), func_impl{f}, ret_mask{r_mask} {}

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
};

BuiltinFunction(std::string_view, FallibleFnPtr, MaskType)
  -> BuiltinFunction<FallibleFnPtr>;
BuiltinFunction(std::string_view, InfallibleFnPtr, MaskType)
  -> BuiltinFunction<InfallibleFnPtr>;

class Registry {
  // clang-format off
  std::unordered_map<
    std::string_view,
    std::shared_ptr<Callable>,
    StringHash,
    std::equal_to<>
  > registry_;
  // clang-format on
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
    register_fn(builtin_kws(Na), cast::na_fn, TF::Na);
    // numeric(input: any) @ numeric
    register_fn(builtin_kws(Numeric), cast::numeric_fn, TF::Numeric);
    // string(input: any = "") @ string
    register_fn(builtin_kws(String), cast::string_fn, TF::String);
    // bool(input: any) @ bool
    register_fn(builtin_kws(Bool), cast::bool_fn, TF::Bool);

    // is_array(input: any) @ bool
    register_fn(builtin_kws(IsArray), check::is_array_fn, TF::Bool);
    // is_dict(input: any) @ bool
    register_fn(builtin_kws(IsDict), check::is_dict_fn, TF::Bool);
    // is_na(input: any) @ bool
    register_fn(builtin_kws(IsNa), check::is_na_fn, TF::Bool);
    // is_numeric(input: any) @ bool
    register_fn(builtin_kws(IsNumeric), check::is_numeric_fn, TF::Bool);
    // is_string(input: any) @ bool
    register_fn(builtin_kws(IsString), check::is_string_fn, TF::Bool);
    // is_bool(input: any) @ bool
    register_fn(builtin_kws(IsBool), check::is_bool_fn, TF::Bool);

    // abs(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Abs), math::abs_fn, NumOrNa);
    // sqrt(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Sqrt), math::sqrt_fn, NumOrNa);
    // cbrt(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Cbrt), math::cbrt_fn, NumOrNa);
    // log10(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Log10), math::log10_fn, NumOrNa);
    // log2(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Log2), math::log2_fn, NumOrNa);
    // ln(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Ln), math::ln_fn, NumOrNa);
    // ceil(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Ceil), math::ceil_fn, NumOrNa);
    // floor(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Floor), math::floor_fn, NumOrNa);
    // round(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Round), math::round_fn, NumOrNa);
    // trunc(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Trunc), math::trunc_fn, NumOrNa);
    // sin(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Sin), math::sin_fn, NumOrNa);
    // cos(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Cos), math::cos_fn, NumOrNa);
    // tan(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Tan), math::tan_fn, NumOrNa);
    // asin(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Asin), math::asin_fn, NumOrNa);
    // acos(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Acos), math::acos_fn, NumOrNa);
    // atan(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Atan), math::atan_fn, NumOrNa);
    // sinh(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Sinh), math::sinh_fn, NumOrNa);
    // cosh(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Cosh), math::cosh_fn, NumOrNa);
    // tanh(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Tanh), math::tanh_fn, NumOrNa);
    // exp(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Exp), math::exp_fn, NumOrNa);
    // exp2(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Exp2), math::exp2_fn, NumOrNa);
    // log1p(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Log1p), math::log1p_fn, NumOrNa);
    // erf(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Erf), math::erf_fn, NumOrNa);
    // erfc(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Erfc), math::erfc_fn, NumOrNa);
    // tgamma(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(TGamma), math::tgamma_fn, NumOrNa);
    // lgamma(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(LGamma), math::lgamma_fn, NumOrNa);

    // dnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(DNorm), stats::dnorm_fn, NumOrNa);
    // pnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(PNorm), stats::pnorm_fn, NumOrNa);
    // qnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(QNorm), stats::qnorm_fn, NumOrNa);
    // rnorm(input: numeric, mean: numeric = 0.0, sd: numeric = 1.0) @ array
    register_fn(builtin_kws(RNorm), stats::rnorm_fn, TF::Array);

    // dt(input: numeric|na, df: numeric) @ numeric|na
    register_fn(builtin_kws(DT), stats::dt_fn, NumOrNa);
    // pt(input: numeric|na, df: numeric) @ numeric|na
    register_fn(builtin_kws(PT), stats::pt_fn, NumOrNa);
    // qt(input: numeric|na, df: numeric) @ numeric|na
    register_fn(builtin_kws(QT), stats::qt_fn, NumOrNa);
    // rt(input: numeric, df: numeric) @ array
    register_fn(builtin_kws(RT), stats::rt_fn, TF::Array);

    // dchisq(input: numeric|na, df: numeric) @ numeric|na
    register_fn(builtin_kws(DChiSq), stats::dchisq_fn, NumOrNa);
    // pchisq(input: numeric|na, df: numeric) @ numeric|na
    register_fn(builtin_kws(PChiSq), stats::pchisq_fn, NumOrNa);
    // qchisq(input: numeric|na, df: numeric) @ numeric|na
    register_fn(builtin_kws(QChiSq), stats::qchisq_fn, NumOrNa);
    // rchisq(input: numeric, df: numeric) @ array
    register_fn(builtin_kws(RChiSq), stats::rchisq_fn, TF::Array);

    // df(input: numeric|na, df1: numeric, df2: numeric) @ numeric|na
    register_fn(builtin_kws(DF), stats::df_fn, NumOrNa);
    // pf(input: numeric|na, df1: numeric, df2: numeric) @ numeric|na
    register_fn(builtin_kws(PF), stats::pf_fn, NumOrNa);
    // qf(input: numeric|na, df1: numeric, df2: numeric) @ numeric|na
    register_fn(builtin_kws(QF), stats::qf_fn, NumOrNa);
    // rf(input: numeric, df1: numeric, df2: numeric) @ array
    register_fn(builtin_kws(RF), stats::rf_fn, TF::Array);

    // dbinom(input: numeric|na, size: numeric, prob: numeric) @ numeric|na
    register_fn(builtin_kws(DBinom), stats::dbinom_fn, NumOrNa);
    // pbinom(input: numeric|na, size: numeric, prob: numeric) @ numeric|na
    register_fn(builtin_kws(PBinom), stats::pbinom_fn, NumOrNa);
    // qbinom(input: numeric|na, size: numeric, prob: numeric) @ numeric|na
    register_fn(builtin_kws(QBinom), stats::qbinom_fn, NumOrNa);
    // rbinom(input: numeric, size: numeric, prob: numeric) @ array
    register_fn(builtin_kws(RBinom), stats::rbinom_fn, TF::Array);

    // dpois(input: numeric|na, lambda: numeric) @ numeric|na
    register_fn(builtin_kws(DPois), stats::dpois_fn, NumOrNa);
    // ppois(input: numeric|na, lambda: numeric) @ numeric|na
    register_fn(builtin_kws(PPois), stats::ppois_fn, NumOrNa);
    // qpois(input: numeric|na, lambda: numeric) @ numeric|na
    register_fn(builtin_kws(QPois), stats::qpois_fn, NumOrNa);
    // rpois(input: numeric, lambda: numeric) @ array
    register_fn(builtin_kws(RPois), stats::rpois_fn, TF::Array);

    // dunif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(DUnif), stats::dunif_fn, NumOrNa);
    // punif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(PUnif), stats::punif_fn, NumOrNa);
    // qunif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(QUnif), stats::qunif_fn, NumOrNa);
    // runif(input: numeric, min: numeric = 0.0, max: numeric = 1.0) @ array
    register_fn(builtin_kws(RUnif), stats::runif_fn, TF::Array);

    // dbeta(input: numeric|na, shape1: numeric, shape2: numeric) @ numeric|na
    register_fn(builtin_kws(DBeta), stats::dbeta_fn, NumOrNa);
    // pbeta(input: numeric|na, shape1: numeric, shape2: numeric) @ numeric|na
    register_fn(builtin_kws(PBeta), stats::pbeta_fn, NumOrNa);
    // qbeta(input: numeric|na, shape1: numeric, shape2: numeric) @ numeric|na
    register_fn(builtin_kws(QBeta), stats::qbeta_fn, NumOrNa);
    // rbeta(input: numeric, shape1: numeric, shape2: numeric) @ array
    register_fn(builtin_kws(RBeta), stats::rbeta_fn, TF::Array);

    // dgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(DGamma), stats::dgamma_fn, NumOrNa);
    // pgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(PGamma), stats::pgamma_fn, NumOrNa);
    // qgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(QGamma), stats::qgamma_fn, NumOrNa);
    // rgamma(input: numeric, shape: numeric, scale: numeric = 1.0) @ array
    register_fn(builtin_kws(RGamma), stats::rgamma_fn, TF::Array);

    // dexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(builtin_kws(DExp), stats::dexp_fn, NumOrNa);
    // pexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(builtin_kws(PExp), stats::pexp_fn, NumOrNa);
    // qexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(builtin_kws(QExp), stats::qexp_fn, NumOrNa);
    // rexp(input: numeric, rate: numeric = 1.0) @ array
    register_fn(builtin_kws(RExp), stats::rexp_fn, TF::Array);

    // dweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(DWeibull), stats::dweibull_fn, NumOrNa);
    // pweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(PWeibull), stats::pweibull_fn, NumOrNa);
    // qweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(QWeibull), stats::qweibull_fn, NumOrNa);
    // rweibull(input: numeric, shape: numeric, scale: numeric = 1.0) @ array
    register_fn(builtin_kws(RWeibull), stats::rweibull_fn, TF::Array);

    // dlogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(builtin_kws(DLogis), stats::dlogis_fn, NumOrNa);
    // plogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(builtin_kws(PLogis), stats::plogis_fn, NumOrNa);
    // qlogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(builtin_kws(QLogis), stats::qlogis_fn, NumOrNa);
    // rlogis(input: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(builtin_kws(RLogis), stats::rlogis_fn, TF::Array);

    // dcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(builtin_kws(DCauchy), stats::dcauchy_fn, NumOrNa);
    // pcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(builtin_kws(PCauchy), stats::pcauchy_fn, NumOrNa);
    // qcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(builtin_kws(QCauchy), stats::qcauchy_fn, NumOrNa);
    // rcauchy(input: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(builtin_kws(RCauchy), stats::rcauchy_fn, TF::Array);

    // dlnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(DLNorm), stats::dlnorm_fn, NumOrNa);
    // plnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(PLNorm), stats::plnorm_fn, NumOrNa);
    // qlnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(builtin_kws(QLNorm), stats::qlnorm_fn, NumOrNa);
    // rlnorm(input: numeric, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // array
    register_fn(builtin_kws(RLNorm), stats::rlnorm_fn, TF::Array);

    // dlaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(builtin_kws(DLaplace), stats::dlaplace_fn, NumOrNa);
    // plaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(builtin_kws(PLaplace), stats::plaplace_fn, NumOrNa);
    // qlaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(builtin_kws(QLaplace), stats::qlaplace_fn, NumOrNa);
    // rlaplace(input: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(builtin_kws(RLaplace), stats::rlaplace_fn, TF::Array);

    // digamma(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(DiGamma), stats::digamma_fn, NumOrNa);
    // trigamma(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(TriGamma), stats::trigamma_fn, NumOrNa);
    // beta_func(a: numeric, b: numeric) @ numeric
    register_fn(builtin_kws(BetaFunc), stats::beta_func_fn, TF::Numeric);
    // zeta(input: numeric|na) @ numeric|na
    register_fn(builtin_kws(Zeta), stats::zeta_fn, NumOrNa);

    // set_seed(input: numeric) @ na
    register_fn(builtin_kws(SetSeed), stats::set_seed_fn, TF::Na);
    // rand_int(input: numeric, min: numeric = 0.0, max: numeric = 100.0) @
    // array
    register_fn(builtin_kws(RandInt), stats::rand_int_fn, TF::Array);
    // sample(input: dataframe|array, size: numeric, replace: bool = false) @
    // dataframe|array
    register_fn(
      builtin_kws(Sample), stats::sample_fn, TF::Dataframe | TF::Array
    );
    // shuffle(input: dataframe|array, inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(Shuffle), stats::shuffle_fn, TF::Dataframe | TF::Array
    );
    // train_test_split(input: dataframe|matrix|array, ratio: numeric = 0.8,
    // shuffle: bool = true) @ dict
    register_fn(
      builtin_kws(TrainTestSplit), stats::train_test_split_fn, TF::Dict
    );

    // drop_na(input: array|dataframe, inplace: bool = false, how: string =
    // "any") @ array|dataframe
    register_fn(
      builtin_kws(DropNa), stats::drop_na_fn, TF::Array | TF::Dataframe
    );
    // mean(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Mean), stats::mean_fn, NumOrNa);
    // median(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Median), stats::median_fn, NumOrNa);
    // var(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Var), stats::var_fn, NumOrNa);
    // sd(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Sd), stats::sd_fn, NumOrNa);
    // min(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Min), stats::min_fn, NumOrNa);
    // max(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Max), stats::max_fn, NumOrNa);
    // sum(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Sum), stats::sum_fn, NumOrNa);
    // quantile(input: array, probs: numeric|array = 0.5, na_rm: bool = false)
    // @ numeric|array|na
    register_fn(
      builtin_kws(Quantile),
      stats::quantile_fn,
      TF::Numeric | TF::Array | TF::Na
    );
    // iqr(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Iqr), stats::iqr_fn, NumOrNa);
    // skewness(input: array, na_rm: bool = false) @ numeric|na
    register_fn(builtin_kws(Skewness), stats::skewness_fn, NumOrNa);
    // kurtosis(input: array, excess: bool = true, na_rm: bool = false) @
    // numeric|na
    register_fn(builtin_kws(Kurtosis), stats::kurtosis_fn, NumOrNa);
    // zscore(input: array, na_rm: bool = false) @ array
    register_fn(builtin_kws(ZScore), stats::zscore_fn, TF::Array);
    // cov(input: matrix|dataframe|array, y: array = na) @ numeric|matrix|na
    register_fn(
      builtin_kws(Cov), stats::cov_fn, TF::Numeric | TF::Matrix | TF::Na
    );
    // cor(input: matrix|dataframe|array, y: array = na, method: string =
    // "pearson") @ numeric|matrix|na
    register_fn(
      builtin_kws(Cor), stats::cor_fn, TF::Numeric | TF::Matrix | TF::Na
    );
    // t_test(input: array, y: array = na, mu: numeric = 0.0, paired: bool =
    // false, var_equal: bool = false, conf_level: numeric = 0.95) @ dict
    register_fn(builtin_kws(TTest), stats::t_test_fn, TF::Dict);
    // chisq_test(input: array|matrix, expected: array = na) @ dict
    register_fn(builtin_kws(ChiSqTest), stats::chisq_test_fn, TF::Dict);
    // anova(input: array, groups: array = na) @ dict
    register_fn(builtin_kws(Anova), stats::anova_fn, TF::Dict);
    // normality_test(input: array, na_rm: bool = false) @ dict
    register_fn(builtin_kws(NormalityTest), stats::normality_test_fn, TF::Dict);
    // mse(input: matrix|array, predicted: matrix|array) @ numeric
    register_fn(builtin_kws(Mse), stats::mse_fn, TF::Numeric);
    // rmse(input: matrix|array, predicted: matrix|array) @ numeric
    register_fn(builtin_kws(Rmse), stats::rmse_fn, TF::Numeric);
    // mae(input: matrix|array, predicted: matrix|array) @ numeric
    register_fn(builtin_kws(Mae), stats::mae_fn, TF::Numeric);
    // r2_score(input: matrix|array, predicted: matrix|array) @ numeric
    register_fn(builtin_kws(R2Score), stats::r2_score_fn, TF::Numeric);
    // TODO:
    // accuracy(input: matrix|array, predicted: matrix|array) @ numeric
    // register_fn(builtin_kws(Accuracy), stats::accuracy_fn);
    // confusion_matrix(input: matrix|array, predicted: matrix|array) @ dict
    // register_fn(builtin_kws(ConfusionMatrix), stats::confusion_matrix_fn);
    // f1_score(input: matrix|array, predicted: matrix|array) @ numeric
    // register_fn(builtin_kws(F1Score), stats::f1_score_fn);

    // matrix(input: array|dataframe) @ matrix
    // matrix(rows: numeric, cols: numeric, value: numeric = 0.0) @ matrix
    // matrix(input: array, rows: numeric, cols: numeric) @ matrix
    register_fn(builtin_kws(Matrix), linalg::matrix_fn, TF::Matrix);
    // transpose(input: matrix) @ matrix
    register_fn(builtin_kws(Transpose), linalg::transpose_fn, TF::Matrix);
    // inverse(input: matrix) @ matrix|na
    register_fn(builtin_kws(Inverse), linalg::inverse_fn, TF::Matrix | TF::Na);
    // trace(input: matrix) @ numeric
    register_fn(builtin_kws(Trace), linalg::trace_fn, TF::Numeric);
    // matmul(a: matrix, b: matrix) @ matrix
    register_fn(builtin_kws(Matmul), linalg::matmul_fn, TF::Matrix);
    // solve(a: matrix, b: matrix) @ matrix
    register_fn(builtin_kws(Solve), linalg::solve_fn, TF::Matrix);
    // eigen(input: matrix) @ dict
    register_fn(builtin_kws(Eigen), linalg::eigen_fn, TF::Dict);
    // svd(input: matrix) @ dict
    register_fn(builtin_kws(Svd), linalg::svd_fn, TF::Dict);
    // lm(x: matrix, y: matrix, intercept: bool = true) @ dict
    register_fn(builtin_kws(Lm), linalg::lm_fn, TF::Dict);
    // predict(input: dict, x: matrix, type: string = "response", threshold:
    // numeric = 0.5) @ matrix
    register_fn(builtin_kws(Predict), linalg::predict_fn, TF::Matrix);
    // nrow(input: matrix|dataframe) @ numeric
    register_fn(builtin_kws(NRow), linalg::nrow_fn, TF::Numeric);
    // ncol(input: matrix|dataframe) @ numeric
    register_fn(builtin_kws(NCol), linalg::ncol_fn, TF::Numeric);
    // submatrix(input: matrix, r: numeric, c: numeric, rows: numeric, cols:
    // numeric) @ matrix
    register_fn(builtin_kws(Submatrix), linalg::mat_sub_fn, TF::Matrix);

    // TODO:
    // standardize(input: matrix|array) @ matrix|array
    // register_fn(builtin_kws(Standardize), linalg::standardize_fn);
    // normalize(input: matrix|array, min: numeric = 0.0, max: numeric = 1.0) @
    // matrix|array
    // register_fn(builtin_kws(Normalize), linalg::normalize_fn);
    // poly_features(input: matrix|array, degree: numeric = 2.0) @ matrix
    // register_fn(builtin_kws(PolyFeatures), linalg::poly_features_fn);
    // ridge(x: matrix, y: matrix, alpha: numeric = 1.0, intercept: bool = true)
    // @ dict
    // register_fn(builtin_kws(Ridge), linalg::ridge_fn);
    // lasso(x: matrix, y: matrix, alpha: numeric = 0.1, max_iter: numeric =
    // 1000.0, tol: numeric = 1e-6, intercept: bool = true) @ dict
    // register_fn(builtin_kws(Lasso), linalg::lasso_fn);
    // glm_logistic(x: matrix, y: matrix, max_iter: numeric = 100.0, tol:
    // numeric = 1e-6, intercept: bool = true) @ dict
    // register_fn(builtin_kws(GlmLogistic), linalg::glm_logistic_fn);
    // pca(input: matrix, n_components: numeric = 2.0, scale: bool = true) @
    // dict
    // register_fn(builtin_kws(Pca), linalg::pca_fn);
    // kmeans(input: matrix, k: numeric = 2.0, max_iter: numeric = 100.0, tol:
    // numeric = 1e-4) @ dict
    // register_fn(builtin_kws(KMeans), linalg::kmeans_fn);
    // knn(x_train: matrix, y_train: matrix|array, x_test: matrix, k: numeric =
    // 3.0, task: string = "classification") @ array
    // register_fn(builtin_kws(Knn), linalg::knn_fn);

    // copy(input: any) @ any
    register_fn(builtin_kws(Copy), utils::copy_fn, TF::Any);
    // len(input: any) @ numeric
    register_fn(builtin_kws(Len), utils::len_fn, TF::Numeric);
    // type_of(input: any) @ string
    register_fn(builtin_kws(TypeOf), utils::type_of_fn, TF::String);
    // seq(start: numeric, end: numeric, step: numeric = 1.0) @ array
    register_fn(builtin_kws(Seq), utils::seq_fn, TF::Array);
    // for_each(input: array, fn: func) @ na
    register_fn(builtin_kws(ForEach), utils::for_each_fn, TF::Na);
    // map(input: array, fn: func) @ array
    register_fn(builtin_kws(Map), utils::map_fn, TF::Array);
    // filter(input: dataframe, fn: func) @ dataframe
    register_fn(builtin_kws(Filter), utils::filter_fn, TF::Dataframe);
    // collect(input: dataframe) @ dataframe
    register_fn(builtin_kws(Collect), utils::collect_fn, TF::Dataframe);
    // select(input: dataframe, cols: string|array, inplace: bool = false) @
    // dataframe
    register_fn(builtin_kws(Select), utils::select_fn, TF::Dataframe);
    // head(input: dataframe|array, n: numeric = 5.0) @ dataframe|array
    register_fn(builtin_kws(Head), utils::head_fn, TF::Dataframe | TF::Array);
    // tail(input: dataframe|array, n: numeric = 5.0) @ dataframe|array
    register_fn(builtin_kws(Tail), utils::tail_fn, TF::Dataframe | TF::Array);
    // slice(input: dataframe|array, offset: numeric, length: numeric) @
    // dataframe|array
    register_fn(builtin_kws(Slice), utils::slice_fn, TF::Dataframe | TF::Array);
    // colnames(input: dataframe) @ array
    register_fn(builtin_kws(ColNames), utils::colnames_fn, TF::Array);
    // describe(input: dataframe) @ dataframe
    register_fn(builtin_kws(Describe), utils::describe_fn, TF::Dataframe);
    // fill_na(input: dataframe|array, value: any = na, strategy: string =
    // "constant", inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(FillNa), utils::fill_na_fn, TF::Dataframe | TF::Array
    );
    // mutate(input: dataframe, col: string, value: any, inplace: bool = false)
    // @ dataframe
    register_fn(builtin_kws(Mutate), utils::mutate_fn, TF::Dataframe);
    // rename(input: dataframe, old_name: string, new_name: string, inplace:
    // bool = false) @ dataframe
    register_fn(builtin_kws(Rename), utils::rename_fn, TF::Dataframe);
    // drop_cols(input: dataframe, cols: string|array, inplace: bool = false) @
    // dataframe
    register_fn(builtin_kws(DropCols), utils::drop_cols_fn, TF::Dataframe);
    // sort(input: dataframe|array, by: string = "", desc: bool = false,
    // inplace: bool = false) @ dataframe|array
    register_fn(builtin_kws(Sort), utils::sort_fn, TF::Dataframe | TF::Array);
    // unique(input: dataframe|array, by: string = "") @ dataframe|array
    register_fn(
      builtin_kws(Unique), utils::unique_fn, TF::Dataframe | TF::Array
    );
    // value_counts(input: array|dataframe, col: string = "") @ dataframe
    register_fn(
      builtin_kws(ValueCounts), utils::value_counts_fn, TF::Dataframe
    );
    // agg(input: dataframe, by: string|array, target: string, op: string|array
    // = "mean") @ dataframe
    register_fn(builtin_kws(Agg), utils::agg_fn, TF::Dataframe);
    // join(left: dataframe, right: dataframe, on: string, how: string =
    // "inner") @ dataframe
    register_fn(builtin_kws(Join), utils::join_fn, TF::Dataframe);
    // bind_rows(top: dataframe, bottom: dataframe) @ dataframe
    register_fn(builtin_kws(BindRows), utils::bind_rows_fn, TF::Dataframe);
    // bind_cols(left: dataframe, right: dataframe) @ dataframe
    register_fn(builtin_kws(BindCols), utils::bind_cols_fn, TF::Dataframe);

    // read_csv(file: string) @ dataframe
    register_fn(builtin_kws(ReadCsv), io::read_csv_fn, TF::Dataframe);
    // write_csv(input: dataframe|matrix, file: string) @ bool
    register_fn(builtin_kws(WriteCsv), io::write_csv_fn, TF::Bool);

    // plot_hist(input: array|matrix, bins: numeric = 10.0, title: string =
    // "Histogram", file: string = "", show: bool = true, color: bool = true) @
    // bool
    register_fn(builtin_kws(PlotHist), plot::plot_hist_fn, TF::Bool);
    // plot_scatter(x: array|matrix, y: array|matrix, group: array|matrix = na,
    // title: string = "Scatter Plot", xlabel: string = "X", ylabel: string =
    // "Y", trendline: bool = true, file: string = "", show: bool = true, color:
    // bool = true) @ bool
    register_fn(builtin_kws(PlotScatter), plot::plot_scatter_fn, TF::Bool);
    // plot_line(y: array|matrix, x: array|matrix = na, y2: array|matrix = na,
    // title: string = "Line Plot", xlabel: string = "Index", ylabel: string =
    // "Value", file: string = "", show: bool = true, color: bool = true) @ bool
    register_fn(builtin_kws(PlotLine), plot::plot_line_fn, TF::Bool);
    // plot_bar(categories: array, values: array|matrix, title: string = "Bar
    // Chart", file: string = "", show: bool = true, color: bool = true) @ bool
    register_fn(builtin_kws(PlotBar), plot::plot_bar_fn, TF::Bool);
    // plot_box(input: array|matrix, title: string = "Box Plot", file: string =
    // "", show: bool = true, color: bool = true) @ bool
    register_fn(builtin_kws(PlotBox), plot::plot_box_fn, TF::Bool);
    // plot_heatmap(input: matrix|dataframe, labels: array = na, title: string =
    // "Heatmap", file: string = "", show: bool = true, color: bool = true) @
    // bool
    register_fn(builtin_kws(PlotHeatmap), plot::plot_heatmap_fn, TF::Bool);
    // plot_qq(input: array|matrix, title: string = "Normal Q-Q Plot", file:
    // string = "", show: bool = true, color: bool = true) @ bool
    register_fn(builtin_kws(PlotQQ), plot::plot_qq_fn, TF::Bool);
    // plot_residuals(input: dict, title: string = "Residuals vs Fitted", file:
    // string = "", show: bool = true, color: bool = true) @ bool
    register_fn(builtin_kws(PlotResiduals), plot::plot_residuals_fn, TF::Bool);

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
      TF::Any
    );

    // print(input: any, formats: array) @ na
    register_fn(
      builtin_kws(Print),
      +[](ArgsMap const& args) -> Expected<RuntimeValue> {
        auto const input_it = args.find("input");
        if(input_it == args.end())
          return RuntimeValue{NaType{}};

        auto const& val = input_it->second;

        auto unescape = [](std::string_view s) {
          std::string res{};
          res.reserve(s.length());
          for(auto i = 0UZ; i < s.length(); ++i) {
            if(s[i] == '\\' && i + 1 < s.length()) {
              if(s[i + 1] == 'n') {
                res.push_back('\n');
                ++i;
                continue;
              }
              if(s[i + 1] == 't') {
                res.push_back('\t');
                ++i;
                continue;
              }
            }
            res.push_back(s[i]);
          }
          return res;
        };

        if(auto const* str_val = std::get_if<StringType>(&val)) {
          if(auto const fmt_it = args.find("formats"); fmt_it != args.end()) {
            auto const* formats_arr = std::get_if<ArrayType>(&fmt_it->second);
            if(!formats_arr) {
              return make_error(
                ErrorCode::InvalidArgumentType,
                "argument 'formats' in print() must be an array."
              );
            }
            auto const fmt_str = unescape(*str_val);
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
          std::println("{}", unescape(*str_val));
          return RuntimeValue{NaType{}};
        }

        std::println("{}", data_structs::to_string(val));
        return RuntimeValue{NaType{}};
      },
      TF::Na
    );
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
};
} // namespace state::builtins