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
[[nodiscard]] auto math_unary(ArgsMap const& args) -> RuntimeValue {
  auto const& val = args.at("input");
  // for math functions, if argument is NA, return type is NA.
  if(std::holds_alternative<NaType>(val))
    return NaType{};
  return RuntimeValue{std::invoke(Func, std::get<NumericType>(val))};
}
} // namespace
} // namespace state::builtins::math

export namespace state::builtins::math {
[[nodiscard]] auto abs_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto abs_v = [](NumericType val) -> NumericType {
    return std::abs(val);
  };
  return math_unary<abs_v>(args);
}

[[nodiscard]] auto sqrt_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto sqrt_v = [](NumericType val) -> NumericType {
    return std::sqrt(val);
  };
  return math_unary<sqrt_v>(args);
}

[[nodiscard]] auto cbrt_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto cbrt_v = [](NumericType val) -> NumericType {
    return std::cbrt(val);
  };
  return math_unary<cbrt_v>(args);
}

[[nodiscard]] auto log10_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto log10_v = [](NumericType val) -> NumericType {
    return std::log10(val);
  };
  return math_unary<log10_v>(args);
}

[[nodiscard]] auto log2_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto log2_v = [](NumericType val) -> NumericType {
    return std::log2(val);
  };
  return math_unary<log2_v>(args);
}

[[nodiscard]] auto ln_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto ln_v = [](NumericType val) -> NumericType {
    return std::log(val);
  };
  return math_unary<ln_v>(args);
}

[[nodiscard]] auto ceil_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto ceil_v = [](NumericType val) -> NumericType {
    return std::ceil(val);
  };
  return math_unary<ceil_v>(args);
}

[[nodiscard]] auto floor_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto floor_v = [](NumericType val) -> NumericType {
    return std::floor(val);
  };
  return math_unary<floor_v>(args);
}

[[nodiscard]] auto round_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto round_v = [](NumericType val) -> NumericType {
    return std::round(val);
  };
  return math_unary<round_v>(args);
}

[[nodiscard]] auto sin_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto sin_v = [](NumericType val) -> NumericType {
    return std::sin(val);
  };
  return math_unary<sin_v>(args);
}

[[nodiscard]] auto cos_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto cos_v = [](NumericType val) -> NumericType {
    return std::cos(val);
  };
  return math_unary<cos_v>(args);
}

[[nodiscard]] auto tan_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto tan_v = [](NumericType val) -> NumericType {
    return std::tan(val);
  };
  return math_unary<tan_v>(args);
}

[[nodiscard]] auto asin_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto asin_v = [](NumericType val) -> NumericType {
    return std::asin(val);
  };
  return math_unary<asin_v>(args);
}

[[nodiscard]] auto acos_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto acos_v = [](NumericType val) -> NumericType {
    return std::acos(val);
  };
  return math_unary<acos_v>(args);
}

[[nodiscard]] auto atan_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto atan_v = [](NumericType val) -> NumericType {
    return std::atan(val);
  };
  return math_unary<atan_v>(args);
}

[[nodiscard]] auto sinh_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto sinh_v = [](NumericType val) -> NumericType {
    return std::sinh(val);
  };
  return math_unary<sinh_v>(args);
}

[[nodiscard]] auto cosh_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto cosh_v = [](NumericType val) -> NumericType {
    return std::cosh(val);
  };
  return math_unary<cosh_v>(args);
}

[[nodiscard]] auto tanh_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto tanh_v = [](NumericType val) -> NumericType {
    return std::tanh(val);
  };
  return math_unary<tanh_v>(args);
}

[[nodiscard]] auto exp_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto exp_v = [](NumericType val) -> NumericType {
    return std::exp(val);
  };
  return math_unary<exp_v>(args);
}

[[nodiscard]] auto exp2_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto exp2_v = [](NumericType val) -> NumericType {
    return std::exp2(val);
  };
  return math_unary<exp2_v>(args);
}

[[nodiscard]] auto log1p_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto log1p_v = [](NumericType val) -> NumericType {
    return std::log1p(val);
  };
  return math_unary<log1p_v>(args);
}

[[nodiscard]] auto erf_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto erf_v = [](NumericType val) -> NumericType {
    return std::erf(val);
  };
  return math_unary<erf_v>(args);
}

[[nodiscard]] auto erfc_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto erfc_v = [](NumericType val) -> NumericType {
    return std::erfc(val);
  };
  return math_unary<erfc_v>(args);
}

[[nodiscard]] auto tgamma_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto tgamma_v = [](NumericType val) -> NumericType {
    return std::tgamma(val);
  };
  return math_unary<tgamma_v>(args);
}

[[nodiscard]] auto lgamma_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto lgamma_v = [](NumericType val) -> NumericType {
    return std::lgamma(val);
  };
  return math_unary<lgamma_v>(args);
}

[[nodiscard]] auto trunc_fn(ArgsMap const& args) -> RuntimeValue {
  constexpr auto trunc_v = [](NumericType val) -> NumericType {
    return std::trunc(val);
  };
  return math_unary<trunc_v>(args);
}
} // namespace state::builtins::math