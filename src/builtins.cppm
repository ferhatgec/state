// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins;

import std;
import runtime_value;
import data_structs;

using namespace state::runtime_value;

export namespace state::builtins {
struct BuiltinFunction : Callable {
  std::string func_name;
  std::function<RuntimeValue(ArgsMap const&)> func_impl;

  BuiltinFunction(std::string n, std::function<RuntimeValue(ArgsMap const&)> f)
      : func_name{std::move(n)}, func_impl{std::move(f)} {}

  [[nodiscard]] auto call(ArgsMap const& args) -> RuntimeValue override {
    return func_impl(args);
  }

  [[nodiscard]] auto name() const -> std::string const& override {
    return func_name;
  }
};

class Registry {
  // clang-format off
  std::unordered_map<
    std::string_view,
    std::shared_ptr<Callable>,
    StringHash,
    std::equal_to<>
  > registry_;
  // clang-format on
 public:
  Registry() = default;
};
} // namespace state::builtins