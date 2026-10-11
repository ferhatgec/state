// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:cast;

import std;
import state;

using namespace state::runtime_value;

export namespace state::builtins::cast {
[[nodiscard]] auto array_fn(ArgsMap const& args) -> RuntimeValue {
  auto arr = std::make_shared<data_structs::Array>();
  // since interpreter auto-assigned _0, _1, we just loop and grab them
  for(auto i = 0UZ; i < args.size(); ++i) {
    if(auto const key = std::format("_{}", i); args.contains(key))
      arr->push(args.at(key));
  }
  return RuntimeValue{arr};
}

[[nodiscard]] auto dict_fn(ArgsMap const& args) -> RuntimeValue {
  auto d = std::make_shared<data_structs::Dict>();
  for(auto const& [key, val] : args) {
    d->set(key, val);
  }
  return RuntimeValue{d};
}

[[nodiscard]] auto na_fn(ArgsMap const& args) -> RuntimeValue {
  return RuntimeValue{NaType{}};
}

[[nodiscard]] auto numeric_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("numeric() requires an input.");
  auto const& val = args.at("input");

  if(std::holds_alternative<NumericType>(val))
    return val;
  if(std::holds_alternative<BooleanType>(val))
    return RuntimeValue{std::get<BooleanType>(val) ? 1.0 : 0.0};
  if(std::holds_alternative<StringType>(val)) {
    try {
      // TODO: std::from_chars
      return RuntimeValue{std::stod(std::get<StringType>(val))};
    } catch(...) {
      throw std::runtime_error(
        std::format(
          "cannot convert string '{}' to numeric.", std::get<StringType>(val)
        )
      );
    }
  }
  throw std::runtime_error("cannot convert complex object to numeric.");
}

[[nodiscard]] auto string_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    return RuntimeValue{StringType("")};

  auto const& val = args.at("input");

  if(std::holds_alternative<StringType>(val))
    return val;
  if(std::holds_alternative<NumericType>(val))
    return RuntimeValue{std::format("{:g}", std::get<double>(val))};
  if(std::holds_alternative<BooleanType>(val))
    return RuntimeValue{
      std::string(std::get<BooleanType>(val) ? "true" : "false")};
  if(std::holds_alternative<NaType>(val))
    return RuntimeValue{std::string("na")};

  throw std::runtime_error("cannot convert complex object to string.");
}

[[nodiscard]] auto bool_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("bool() requires an input.");
  auto const& val = args.at("input");

  if(std::holds_alternative<BooleanType>(val))
    return val;
  if(std::holds_alternative<NumericType>(val))
    return RuntimeValue{std::get<NumericType>(val) != 0.0};
  if(std::holds_alternative<StringType>(val)) {
    auto const s = std::get<StringType>(val);
    return RuntimeValue{s == "true" || s == "1"};
  }
  if(std::holds_alternative<NaType>(val))
    return RuntimeValue{false};

  throw std::runtime_error("cannot convert complex object to bool.");
}
} // namespace state::builtins::cast
