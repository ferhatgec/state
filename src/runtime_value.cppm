// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module runtime_value;

import std;

namespace state::runtime_value {
// transparent lookup
struct StringHash {
  using is_transparent = void;
  auto operator()(std::string_view sv) const noexcept -> std::size_t {
    return std::hash<std::string_view>{}(sv);
  }
};
} // namespace state::runtime_value

export namespace state::runtime_value {
class DataFrame;
class Dict;
class Array;
struct Callable;

// clang-format off
using RuntimeValue = std::variant<
  std::monostate,
  double,
  std::string,
  bool,
  std::shared_ptr<DataFrame>,
  std::shared_ptr<Dict>,
  std::shared_ptr<Array>,
  std::shared_ptr<Callable>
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
  [[nodiscard]] virtual auto name() const -> std::string = 0;
};
} // namespace state::runtime_value