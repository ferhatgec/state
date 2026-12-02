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
      {{"input", TF::Any, true}}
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
       {"mean", TF::Numeric, true},
       {"sd", TF::Numeric, true}}
    );
    // pnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PNorm),
      stats::pnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"mean", TF::Numeric, true},
       {"sd", TF::Numeric, true}}
    );
    // qnorm(input: numeric|na, mean: numeric = 0.0, sd: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QNorm),
      stats::qnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"mean", TF::Numeric, true},
       {"sd", TF::Numeric, true}}
    );
    // rnorm(n: numeric, mean: numeric = 0.0, sd: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RNorm),
      stats::rnorm_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"mean", TF::Numeric, true},
       {"sd", TF::Numeric, true}}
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
       {"min", TF::Numeric, true},
       {"max", TF::Numeric, true}}
    );
    // punif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PUnif),
      stats::punif_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"min", TF::Numeric, true},
       {"max", TF::Numeric, true}}
    );
    // qunif(input: numeric|na, min: numeric = 0.0, max: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QUnif),
      stats::qunif_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"min", TF::Numeric, true},
       {"max", TF::Numeric, true}}
    );
    // runif(n: numeric, min: numeric = 0.0, max: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RUnif),
      stats::runif_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"min", TF::Numeric, true},
       {"max", TF::Numeric, true}}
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
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );
    // pgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PGamma),
      stats::pgamma_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );
    // qgamma(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QGamma),
      stats::qgamma_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );
    // rgamma(n: numeric, shape: numeric, scale: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RGamma),
      stats::rgamma_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );

    // dexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(
      builtin_kws(DExp),
      stats::dexp_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"rate", TF::Numeric, true}}
    );
    // pexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(
      builtin_kws(PExp),
      stats::pexp_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"rate", TF::Numeric, true}}
    );
    // qexp(input: numeric|na, rate: numeric = 1.0) @ numeric|na
    register_fn(
      builtin_kws(QExp),
      stats::qexp_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"rate", TF::Numeric, true}}
    );
    // rexp(n: numeric, rate: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RExp),
      stats::rexp_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"rate", TF::Numeric, true}}
    );

    // dweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DWeibull),
      stats::dweibull_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );
    // pweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PWeibull),
      stats::pweibull_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );
    // qweibull(input: numeric|na, shape: numeric, scale: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QWeibull),
      stats::qweibull_fn,
      NumOrNa,
      {{"input", NumOrNa}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );
    // rweibull(n: numeric, shape: numeric, scale: numeric = 1.0) @ array
    register_fn(
      builtin_kws(RWeibull),
      stats::rweibull_fn,
      TF::Array,
      {{"n", TF::Numeric}, {"shape", TF::Numeric}, {"scale", TF::Numeric, true}}
    );

    // dlogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(DLogis),
      stats::dlogis_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // plogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(PLogis),
      stats::plogis_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // qlogis(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(QLogis),
      stats::qlogis_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // rlogis(n: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RLogis),
      stats::rlogis_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );

    // dcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(DCauchy),
      stats::dcauchy_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // pcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(PCauchy),
      stats::pcauchy_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // qcauchy(input: numeric|na, location: numeric = 0.0, scale: numeric = 1.0)
    // @ numeric|na
    register_fn(
      builtin_kws(QCauchy),
      stats::qcauchy_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // rcauchy(n: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RCauchy),
      stats::rcauchy_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );

    // dlnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(DLNorm),
      stats::dlnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"meanlog", TF::Numeric, true},
       {"sdlog", TF::Numeric, true}}
    );
    // plnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(PLNorm),
      stats::plnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"meanlog", TF::Numeric, true},
       {"sdlog", TF::Numeric, true}}
    );
    // qlnorm(input: numeric|na, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // numeric|na
    register_fn(
      builtin_kws(QLNorm),
      stats::qlnorm_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"meanlog", TF::Numeric, true},
       {"sdlog", TF::Numeric, true}}
    );
    // rlnorm(n: numeric, meanlog: numeric = 0.0, sdlog: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RLNorm),
      stats::rlnorm_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"meanlog", TF::Numeric, true},
       {"sdlog", TF::Numeric, true}}
    );

    // dlaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(
      builtin_kws(DLaplace),
      stats::dlaplace_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // plaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(
      builtin_kws(PLaplace),
      stats::plaplace_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // qlaplace(input: numeric|na, location: numeric = 0.0, scale: numeric
    // = 1.0) @ numeric|na
    register_fn(
      builtin_kws(QLaplace),
      stats::qlaplace_fn,
      NumOrNa,
      {{"input", NumOrNa},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
    );
    // rlaplace(n: numeric, location: numeric = 0.0, scale: numeric = 1.0) @
    // array
    register_fn(
      builtin_kws(RLaplace),
      stats::rlaplace_fn,
      TF::Array,
      {{"n", TF::Numeric},
       {"location", TF::Numeric, true},
       {"scale", TF::Numeric, true}}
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
       {"min", TF::Numeric, true},
       {"max", TF::Numeric, true}}
    );
    // sample(input: dataframe|array, size: numeric, replace: bool = false) @
    // dataframe|array
    register_fn(
      builtin_kws(Sample),
      stats::sample_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array},
       {"size", TF::Numeric},
       {"replace", TF::Bool, true}}
    );
    // shuffle(input: dataframe|array, inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(Shuffle),
      stats::shuffle_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"inplace", TF::Bool, true}}
    );
    // train_test_split(input: dataframe|matrix|array, ratio: numeric = 0.8,
    // shuffle: bool = true) @ dict
    register_fn(
      builtin_kws(TrainTestSplit),
      stats::train_test_split_fn,
      TF::Dict,
      {{"input", TF::Dataframe | TF::Matrix | TF::Array},
       {"ratio", TF::Numeric, true},
       {"shuffle", TF::Bool, true}}
    );

    // drop_na(input: array|dataframe, inplace: bool = false, how: string =
    // "any") @ array|dataframe
    register_fn(
      builtin_kws(DropNa),
      stats::drop_na_fn,
      TF::Array | TF::Dataframe,
      {{"input", TF::Array | TF::Dataframe},
       {"inplace", TF::Bool, true},
       {"how", TF::String, true}}
    );
    // mean(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Mean),
      stats::mean_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // median(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Median),
      stats::median_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // var(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Var),
      stats::var_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // sd(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Sd),
      stats::sd_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // min(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Min),
      stats::min_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // max(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Max),
      stats::max_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // sum(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Sum),
      stats::sum_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // quantile(input: array, probs: numeric|array = 0.5, na_rm: bool = false)
    // @ numeric|array|na
    register_fn(
      builtin_kws(Quantile),
      stats::quantile_fn,
      TF::Numeric | TF::Array | TF::Na,
      {{"input", TF::Array},
       {"probs", TF::Numeric | TF::Array, true},
       {"na_rm", TF::Bool, true}}
    );
    // iqr(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Iqr),
      stats::iqr_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // skewness(input: array, na_rm: bool = false) @ numeric|na
    register_fn(
      builtin_kws(Skewness),
      stats::skewness_fn,
      NumOrNa,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // kurtosis(input: array, excess: bool = true, na_rm: bool = false) @
    // numeric|na
    register_fn(
      builtin_kws(Kurtosis),
      stats::kurtosis_fn,
      NumOrNa,
      {{"input", TF::Array},
       {"excess", TF::Bool, true},
       {"na_rm", TF::Bool, true}}
    );
    // zscore(input: array, na_rm: bool = false) @ array
    register_fn(
      builtin_kws(ZScore),
      stats::zscore_fn,
      TF::Array,
      {{"input", TF::Array}, {"na_rm", TF::Bool, true}}
    );
    // cov(input: matrix|dataframe|array, y: array = na) @ numeric|matrix|na
    register_fn(
      builtin_kws(Cov),
      stats::cov_fn,
      TF::Numeric | TF::Matrix | TF::Na,
      {{"input", TF::Matrix | TF::Dataframe | TF::Array},
       {"y", TF::Array | TF::Na, true}}
    );
    // cor(input: matrix|dataframe|array, y: array = na, method: string =
    // "pearson") @ numeric|matrix|na
    register_fn(
      builtin_kws(Cor),
      stats::cor_fn,
      TF::Numeric | TF::Matrix | TF::Na,
      {{"input", TF::Matrix | TF::Dataframe | TF::Array},
       {"y", TF::Array | TF::Na, true},
       {"method", TF::String, true}}
    );
    // t_test(input: array, y: array = na, mu: numeric = 0.0, paired: bool =
    // false, var_equal: bool = false, conf_level: numeric = 0.95) @ dict
    register_fn(
      builtin_kws(TTest),
      stats::t_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array | TF::Na, true},
       {"mu", TF::Numeric, true},
       {"paired", TF::Bool, true},
       {"var_equal", TF::Bool, true},
       {"conf_level", TF::Numeric, true}}
    );
    // chisq_test(input: array|matrix, expected: array = na) @ dict
    register_fn(
      builtin_kws(ChiSqTest),
      stats::chisq_test_fn,
      TF::Dict,
      {{"input", TF::Array | TF::Matrix},
       {"expected", TF::Array | TF::Na, true}}
    );
    // anova(input: array, groups: array = na) @ dict
    register_fn(
      builtin_kws(Anova),
      stats::anova_fn,
      TF::Dict,
      {{"input", TF::Array}, {"groups", TF::Array | TF::Na, true}}
    );
    // normality_test(input: array, na_rm: bool = false) @ dict
    register_fn(
      builtin_kws(NormalityTest),
      stats::normality_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"method", TF::String, true},
       {"na_rm", TF::Bool, true}}
    );
    // cor_test(input: array, y: array, method: string = "pearson", conf_level:
    // numeric = 0.95) @ dict
    register_fn(
      builtin_kws(CorTest),
      stats::cor_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array},
       {"method", TF::String, true},
       {"conf_level", TF::Numeric, true}}
    );
    // wilcox_test(input: array, y: array = na, mu: numeric = 0.0, paired: bool
    // = false, correct: bool = true) @ dict
    register_fn(
      builtin_kws(WilcoxTest),
      stats::wilcox_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array | TF::Na, true},
       {"mu", TF::Numeric, true},
       {"paired", TF::Bool, true},
       {"correct", TF::Bool, true}}
    );
    // kruskal_test(input: array, groups: array = na) @ dict
    register_fn(
      builtin_kws(KruskalTest),
      stats::kruskal_test_fn,
      TF::Dict,
      {{"input", TF::Array}, {"groups", TF::Array | TF::Na, true}}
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
       {"groups", TF::Array | TF::Na, true},
       {"center", TF::String, true}}
    );
    // ks_test(input: array, y: array = na, mean: numeric = 0.0, sd: numeric =
    // 1.0) @ dict
    register_fn(
      builtin_kws(KsTest),
      stats::ks_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"y", TF::Array | TF::Na, true},
       {"mean", TF::Numeric, true},
       {"sd", TF::Numeric, true}}
    );
    // runs_test(input: array, threshold: numeric = na, na_rm: bool = false) @
    // dict
    register_fn(
      builtin_kws(RunsTest),
      stats::runs_test_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"threshold", TF::Numeric | TF::Na, true},
       {"na_rm", TF::Bool, true}}
    );
    // ljung_box(input: array, lags: numeric = -1.0, fit_dof: numeric = 0.0,
    // na_rm: bool = false) @ dict
    register_fn(
      builtin_kws(LjungBox),
      stats::ljung_box_fn,
      TF::Dict,
      {{"input", TF::Array},
       {"lags", TF::Numeric, true},
       {"fit_dof", TF::Numeric, true},
       {"na_rm", TF::Bool, true}}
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
       {"threshold", TF::Numeric, true}}
    );
    // accuracy(actual: matrix|array, predicted: matrix|array, threshold:
    // numeric = 0.5) @ numeric
    register_fn(
      builtin_kws(Accuracy),
      stats::accuracy_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true}}
    );
    // precision(actual: matrix|array, predicted: matrix|array, threshold:
    // numeric = 0.5) @ numeric
    register_fn(
      builtin_kws(Precision),
      stats::precision_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true}}
    );
    // recall(actual: matrix|array, predicted: matrix|array, threshold: numeric
    // = 0.5) @ numeric
    register_fn(
      builtin_kws(Recall),
      stats::recall_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true}}
    );
    // f1_score(actual: matrix|array, predicted: matrix|array, threshold:
    // numeric = 0.5) @ numeric
    register_fn(
      builtin_kws(F1Score),
      stats::f1_score_fn,
      TF::Numeric,
      {{"actual", TF::Matrix | TF::Array},
       {"predicted", TF::Matrix | TF::Array},
       {"threshold", TF::Numeric, true}}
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
       {"intercept", TF::Bool, true},
       {"cluster", TF::Array | TF::Na, true}}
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
       {"family", TF::String, true},
       {"intercept", TF::Bool, true},
       {"max_iter", TF::Numeric, true},
       {"tol", TF::Numeric, true},
       {"cluster", TF::Array | TF::Na, true}}
    );
    // ridge(x: matrix|dataframe, y: matrix|array, lambda: numeric = 1.0,
    // intercept: bool = true, standardize: bool = false) @ dict
    register_fn(
      builtin_kws(Ridge),
      linalg::ridge_fn,
      TF::Dict,
      {{"x", TF::Matrix | TF::Dataframe},
       {"y", TF::Matrix | TF::Array},
       {"lambda", TF::Numeric, true},
       {"intercept", TF::Bool, true},
       {"standardize", TF::Bool, true}}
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
       {"scale", TF::Bool, true},
       {"center", TF::Bool, true},
       {"n_components", TF::Numeric, true}}
    );
    // kmeans(input: matrix|dataframe, k: numeric, max_iter: numeric = 100.0,
    // tol: numeric = 1e-6, nstart: numeric = 25.0, seed: numeric = 42.0) @ dict
    register_fn(
      builtin_kws(KMeans),
      linalg::kmeans_fn,
      TF::Dict,
      {{"input", TF::Matrix | TF::Dataframe},
       {"k", TF::Numeric},
       {"max_iter", TF::Numeric, true},
       {"tol", TF::Numeric, true},
       {"nstart", TF::Numeric, true},
       {"seed", TF::Numeric, true}}
    );
    // predict(model: dict, x: matrix, type: string = "response", threshold:
    // numeric = 0.5) @ matrix
    register_fn(
      builtin_kws(Predict),
      linalg::predict_fn,
      TF::Matrix,
      {{"model", TF::Dict},
       {"x", TF::Matrix},
       {"type", TF::String, true},
       {"threshold", TF::Numeric, true}}
    );
    // summary(input: dict, labels: array = na, conf_level: numeric = 0.95,
    // show: bool = true) @ dict
    register_fn(
      builtin_kws(Summary),
      linalg::summary_fn,
      TF::Dict,
      {{"input", TF::Dict},
       {"labels", TF::Array | TF::Na, true},
       {"conf_level", TF::Numeric, true},
       {"show", TF::Bool, true}}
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
       {"step", TF::Numeric, true}}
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
       {"inplace", TF::Bool, true}}
    );
    // head(input: dataframe|array, n: numeric = 5.0) @ dataframe|array
    register_fn(
      builtin_kws(Head),
      utils::head_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"n", TF::Numeric, true}}
    );
    // tail(input: dataframe|array, n: numeric = 5.0) @ dataframe|array
    register_fn(
      builtin_kws(Tail),
      utils::tail_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"n", TF::Numeric, true}}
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
       {"value", TF::Any, true},
       {"strategy", TF::String, true},
       {"inplace", TF::Bool, true}}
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
       {"inplace", TF::Bool, true}}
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
       {"inplace", TF::Bool, true}}
    );
    // drop_cols(input: dataframe, cols: string|array, inplace: bool = false) @
    // dataframe
    register_fn(
      builtin_kws(DropCols),
      utils::drop_cols_fn,
      TF::Dataframe,
      {{"input", TF::Dataframe},
       {"cols", TF::String | TF::Array},
       {"inplace", TF::Bool, true}}
    );
    // sort(input: dataframe|array, by: string = "", desc: bool = false,
    // inplace: bool = false) @ dataframe|array
    register_fn(
      builtin_kws(Sort),
      utils::sort_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array},
       {"by", TF::String, true},
       {"desc", TF::Bool, true},
       {"inplace", TF::Bool, true}}
    );
    // unique(input: dataframe|array, by: string = "") @ dataframe|array
    register_fn(
      builtin_kws(Unique),
      utils::unique_fn,
      TF::Dataframe | TF::Array,
      {{"input", TF::Dataframe | TF::Array}, {"by", TF::String, true}}
    );
    // value_counts(input: array|dataframe, col: string = "") @ dataframe
    register_fn(
      builtin_kws(ValueCounts),
      utils::value_counts_fn,
      TF::Dataframe,
      {{"input", TF::Array | TF::Dataframe}, {"col", TF::String, true}}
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
       {"op", TF::String | TF::Array, true}}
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
       {"how", TF::String, true}}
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
       {"drop_first", TF::Bool, true}}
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
       {"bins", TF::Numeric, true},
       {"title", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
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
       {"group", TF::Array | TF::Matrix | TF::Na, true},
       {"title", TF::String, true},
       {"xlabel", TF::String, true},
       {"ylabel", TF::String, true},
       {"subtitle", TF::String, true},
       {"trendline", TF::Bool, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
    );
    // plot_line(y: array|matrix, x: array|matrix = na, y2: array|matrix = na,
    // title: string = "Line Plot", xlabel: string = "Index", ylabel: string =
    // "Value", file: string = "", show: bool = true, color: bool = true) @ bool
    register_fn(
      builtin_kws(PlotLine),
      plot::plot_line_fn,
      TF::Bool,
      {{"y", TF::Array | TF::Matrix},
       {"x", TF::Array | TF::Matrix | TF::Na, true},
       {"y2", TF::Array | TF::Matrix | TF::Na, true},
       {"title", TF::String, true},
       {"xlabel", TF::String, true},
       {"ylabel", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
    );
    // plot_bar(categories: array, values: array|matrix, title: string = "Bar
    // Chart", file: string = "", show: bool = true, color: bool = true) @ bool
    register_fn(
      builtin_kws(PlotBar),
      plot::plot_bar_fn,
      TF::Bool,
      {{"categories", TF::Array},
       {"values", TF::Array | TF::Matrix},
       {"title", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
    );
    // plot_box(input: array|matrix, groups: array = na, labels: array = na,
    // title: string = "Box Plot", file: string = "", show: bool = true, color:
    // bool = true) @ bool
    register_fn(
      builtin_kws(PlotBox),
      plot::plot_box_fn,
      TF::Bool,
      {{"input", TF::Array | TF::Matrix},
       {"groups", TF::Array | TF::Na, true},
       {"labels", TF::Array | TF::Na, true},
       {"title", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
    );
    // plot_heatmap(input: matrix|dataframe, labels: array = na, title: string =
    // "Heatmap", file: string = "", show: bool = true, color: bool = true) @
    // bool
    register_fn(
      builtin_kws(PlotHeatmap),
      plot::plot_heatmap_fn,
      TF::Bool,
      {{"input", TF::Matrix | TF::Dataframe},
       {"labels", TF::Array | TF::Na, true},
       {"title", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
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
       {"title", TF::String, true},
       {"xlabel", TF::String, true},
       {"ylabel", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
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
       {"title", TF::String, true},
       {"xlabel", TF::String, true},
       {"ylabel", TF::String, true},
       {"subtitle", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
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
       {"title", TF::String, true},
       {"xlabel", TF::String, true},
       {"ylabel", TF::String, true},
       {"file", TF::String, true},
       {"show", TF::Bool, true},
       {"color", TF::Bool, true}}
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
      {{"input", TF::Any, true}, {"formats", TF::Array, true}}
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
