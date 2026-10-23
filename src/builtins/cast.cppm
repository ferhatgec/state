// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:cast;

import std;
import state;

using namespace state::runtime_value;

export namespace state::builtins::cast {
// infallible functions return RuntimeValue directly
[[nodiscard]] auto array_fn(ArgsMap const& args) -> RuntimeValue {
  auto arr = std::make_shared<data_structs::Array>();
  for(auto i = 0UZ; i < args.size(); ++i) {
    if(auto const it = args.find(std::format("_{}", i)); it != args.end())
      arr->push(it->second);
  }
  return RuntimeValue{std::move(arr)};
}

[[nodiscard]] auto dict_fn(ArgsMap const& args) -> RuntimeValue {
  auto d = std::make_shared<data_structs::Dict>();
  for(auto const& [key, val] : args) {
    d->set(key, val);
  }
  return RuntimeValue{std::move(d)};
}

[[nodiscard]] auto na_fn([[maybe_unused]] ArgsMap const& args) -> RuntimeValue {
  return RuntimeValue{NaType{}};
}

// fallible functions return Expected<RuntimeValue>
[[nodiscard]] auto numeric_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto val_res = get_req_arg(args, "input");
  if(!val_res)
    return std::unexpected(std::move(val_res.error()));
  auto const& val = **val_res;

  if(std::holds_alternative<NumericType>(val))
    return val;
  if(auto const* b = std::get_if<BooleanType>(&val))
    return RuntimeValue{*b ? 1.0 : 0.0};
  if(auto const* s = std::get_if<StringType>(&val)) {
    std::string_view sv{*s};
    auto const first = sv.find_first_not_of(" \t\r\n");
    if(first == std::string_view::npos) {
      return make_error(
        ErrorCode::CannotConvertType, "cannot convert empty string to numeric."
      );
    }
    auto const last = sv.find_last_not_of(" \t\r\n");
    sv = sv.substr(first, last - first + 1);

    double result{};
    auto const [ptr, ec] =
      std::from_chars(sv.data(), sv.data() + sv.size(), result);
    if(ec == std::errc{} && ptr == sv.data() + sv.size()) {
      return RuntimeValue{result};
    }
    return make_error(
      ErrorCode::CannotConvertType, "cannot convert string '{}' to numeric.", *s
    );
  }
  return make_error(
    ErrorCode::CannotConvertType, "cannot convert complex object to numeric."
  );
}

[[nodiscard]] auto string_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const it = args.find("input");
  if(it == args.end())
    return RuntimeValue{StringType{}};

  auto const& val = it->second;

  if(std::holds_alternative<StringType>(val))
    return val;
  if(auto const* n = std::get_if<NumericType>(&val))
    return RuntimeValue{std::format("{:g}", *n)};
  if(auto const* b = std::get_if<BooleanType>(&val))
    return RuntimeValue{StringType{*b ? "true" : "false"}};
  if(std::holds_alternative<NaType>(val))
    return RuntimeValue{StringType{"na"}};

  return make_error(
    ErrorCode::CannotConvertType, "cannot convert complex object to string."
  );
}

[[nodiscard]] auto bool_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto val_res = get_req_arg(args, "input");
  if(!val_res)
    return std::unexpected(std::move(val_res.error()));
  auto const& val = **val_res;

  if(std::holds_alternative<BooleanType>(val))
    return val;
  if(auto const* n = std::get_if<NumericType>(&val))
    return RuntimeValue{*n != 0.0};
  if(auto const* s = std::get_if<StringType>(&val))
    return RuntimeValue{*s == "true" || *s == "1"};
  if(std::holds_alternative<NaType>(val))
    return RuntimeValue{false};

  return make_error(
    ErrorCode::CannotConvertType, "cannot convert complex object to bool."
  );
}
} // namespace state::builtins::cast