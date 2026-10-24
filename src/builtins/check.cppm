// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:check;

import std;
import state;

using namespace state::runtime_value;

namespace state::builtins::check {
template <typename Type>
[[nodiscard]] auto is_type_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_arg(args, "input").transform([](RuntimeValue const* val) {
    return RuntimeValue{BooleanType{std::holds_alternative<Type>(*val)}};
  });
}
} // namespace state::builtins::check

export namespace state::builtins::check {
[[nodiscard]] auto is_array_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return is_type_fn<ArrayType>(args);
}

[[nodiscard]] auto is_dict_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return is_type_fn<DictType>(args);
}

[[nodiscard]] auto is_na_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return is_type_fn<NaType>(args);
}

[[nodiscard]] auto is_numeric_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  return is_type_fn<NumericType>(args);
}

[[nodiscard]] auto is_string_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return is_type_fn<StringType>(args);
}

[[nodiscard]] auto is_bool_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return is_type_fn<BooleanType>(args);
}
} // namespace state::builtins::check