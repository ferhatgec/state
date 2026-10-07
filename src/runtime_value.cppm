// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module runtime_value;

import std;
import types;

export namespace state::runtime_value {
class DataFrame;
class Dict;
class Array;
struct Callable;

// transparent lookup
struct StringHash {
  using is_transparent = void;
  auto operator()(std::string_view sv) const noexcept -> std::size_t {
    return std::hash<std::string_view>{}(sv);
  }
};

// clang-format off
using RuntimeValue = std::variant<
  NaType,
  NumericType,
  StringType,
  BooleanType,
  DataFrameType,
  DictType,
  ArrayType,
  LambdaType
>;

using ArgsMap = std::unordered_map<
  std::string,
  RuntimeValue,
  StringHash,
  std::equal_to<>
>;
// clang-format on

// interface for anything that can be called (built-in, lambda, func)
struct Callable {
  virtual ~Callable() = default;
  [[nodiscard]] virtual auto call(ArgsMap const& args) -> RuntimeValue = 0;
  [[nodiscard]] virtual auto name() const -> std::string const& = 0;
};
} // namespace state::runtime_value