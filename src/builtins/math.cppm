// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:math;

import std;
import state;

using namespace state::runtime_value;

namespace state::builtins::math {
namespace {
template <auto Func>
[[nodiscard]] auto math_unary(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto val_res = get_req_arg(args, "input");
  if(!val_res)
    return std::unexpected(std::move(val_res.error()));

  auto const& val = **val_res;
  if(std::holds_alternative<NaType>(val))
    return RuntimeValue{NaType{}};

  if(auto const* num = std::get_if<NumericType>(&val)) {
    NumericType const res = std::invoke(Func, *num);
    // c++ NaN/Inf now represented as na()/NaType; so is_na(input: any) works.
    if(std::isnan(res) || std::isinf(res))
      return RuntimeValue{NaType{}};
    return RuntimeValue{res};
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "argument 'input' must be numeric or na."
  );
}
} // namespace
} // namespace state::builtins::math

export namespace state::builtins::math {
[[nodiscard]] auto abs_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::abs(v); }>(args);
}
[[nodiscard]] auto sqrt_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::sqrt(v); }>(args);
}
[[nodiscard]] auto cbrt_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::cbrt(v); }>(args);
}
[[nodiscard]] auto log10_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::log10(v); }>(args);
}
[[nodiscard]] auto log2_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::log2(v); }>(args);
}
[[nodiscard]] auto ln_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::log(v); }>(args);
}
[[nodiscard]] auto ceil_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::ceil(v); }>(args);
}
[[nodiscard]] auto floor_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::floor(v); }>(args);
}
[[nodiscard]] auto round_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::round(v); }>(args);
}
[[nodiscard]] auto trunc_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::trunc(v); }>(args);
}
[[nodiscard]] auto sin_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::sin(v); }>(args);
}
[[nodiscard]] auto cos_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::cos(v); }>(args);
}
[[nodiscard]] auto tan_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::tan(v); }>(args);
}
[[nodiscard]] auto asin_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::asin(v); }>(args);
}
[[nodiscard]] auto acos_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::acos(v); }>(args);
}
[[nodiscard]] auto atan_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::atan(v); }>(args);
}
[[nodiscard]] auto sinh_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::sinh(v); }>(args);
}
[[nodiscard]] auto cosh_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::cosh(v); }>(args);
}
[[nodiscard]] auto tanh_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::tanh(v); }>(args);
}
[[nodiscard]] auto exp_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::exp(v); }>(args);
}
[[nodiscard]] auto exp2_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::exp2(v); }>(args);
}
[[nodiscard]] auto log1p_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::log1p(v); }>(args);
}
[[nodiscard]] auto erf_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::erf(v); }>(args);
}
[[nodiscard]] auto erfc_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::erfc(v); }>(args);
}
[[nodiscard]] auto tgamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::tgamma(v); }>(args);
}
[[nodiscard]] auto lgamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return math_unary<[](NumericType v) { return std::lgamma(v); }>(args);
}
} // namespace state::builtins::math