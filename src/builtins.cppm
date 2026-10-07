// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins;

import std;
import state;
import builtin_functions;

using namespace state::runtime_value;

export namespace state::builtins {
struct BuiltinFunction : Callable {
  // builtin_functions::builtin_func_kws is guaranteed to be alive during
  // runtime
  std::string_view func_name;
  std::function<RuntimeValue(ArgsMap const&)> func_impl;

  BuiltinFunction(
    std::string_view n, std::function<RuntimeValue(ArgsMap const&)> f
  )
      : func_name{n}, func_impl{std::move(f)} {}

  [[nodiscard]] auto call(ArgsMap const& args) -> RuntimeValue override {
    return func_impl(args);
  }

  [[nodiscard]] auto name() const -> std::string_view override {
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
  Registry() {
    using enum builtin_functions::BuiltinFunctions;
    // TODO: categorize before it gets more complex
    registry_[builtin_kws(Array)] = std::make_shared<BuiltinFunction>(
      builtin_kws(Array), [](ArgsMap const& args) {
        auto arr = std::make_shared<data_structs::Array>();
        // since interpreter auto-assigned _0, _1, we just loop and grab them
        for(auto i = 0UZ; i < args.size(); ++i) {
          if(auto const key = std::format("_{}", i); args.contains(key))
            arr->push(args.at(key));
        }
        return RuntimeValue{arr};
      }
    );

    registry_[builtin_kws(Print)] = std::make_shared<
      BuiltinFunction>(builtin_kws(Print), [](ArgsMap const& args) {
      if(!args.contains("input"))
        return RuntimeValue{};
      auto const& val = args.at("input");

      auto unescape = [](std::string_view s) {
        std::string res;
        for(auto i = 0UZ; i < s.length(); ++i) {
          if(s[i] == '\\' && i + 1 < s.length()) {
            if(s[i + 1] == 'n') {
              res += '\n';
              i++;
              continue;
            }
            if(s[i + 1] == 't') {
              res += '\t';
              i++;
              continue;
            }
          }
          res += s[i];
        }
        return res;
      };

      if(std::holds_alternative<std::string>(val) && args.contains("formats")) {
        auto const fmt_str = unescape(std::get<std::string>(val));
        auto const formats_arr = std::get<ArrayType>(args.at("formats"));

        std::string result;
        auto arr_idx{0UZ};
        for(auto i = 0UZ; i < fmt_str.length(); ++i) {
          if(fmt_str[i] == '%' && arr_idx < formats_arr->get_vec().size()) {
            result +=
              data_structs::to_string(formats_arr->get_vec()[arr_idx++]);
          } else {
            result += fmt_str[i];
          }
        }
        std::print("{}", result);
        return RuntimeValue{};
      }

      if(std::holds_alternative<DataFrameType>(val))
        std::get<DataFrameType>(val)->print();
      else if(std::holds_alternative<DictType>(val))
        std::get<DictType>(val)->print();
      else if(std::holds_alternative<ArrayType>(val))
        std::get<ArrayType>(val)->print();
      else if(std::holds_alternative<NumericType>(val))
        std::println("{:g}", std::get<NumericType>(val));
      else if(std::holds_alternative<BooleanType>(val))
        std::println("{}", std::get<BooleanType>(val) ? "true" : "false");
      else if(std::holds_alternative<StringType>(val)) {
        std::print("{}", unescape(std::get<StringType>(val)));
      }
      return RuntimeValue{};
    });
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