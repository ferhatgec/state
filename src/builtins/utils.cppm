// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
export module builtins:utils;

import std;
import state;
using namespace state::runtime_value;
using namespace state::data_structs;

export namespace state::builtins::utils {

[[nodiscard]] auto get_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("get error: 'input' is required.");
  auto const& input_val = args.at("input");

  return std::visit(
    [&args](auto&& input_ptr) -> RuntimeValue {
      using T = std::decay_t<decltype(input_ptr)>;

      if constexpr(std::is_same_v<T, ArrayType>) {
        if(!args.contains("indices"))
          throw std::runtime_error("get error: 'indices' required for array.");
        auto const& idx_val = args.at("indices");

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          return input_ptr->get(static_cast<std::size_t>(*single_idx));
        }

        if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          auto res = std::make_shared<Array>();
          for(auto const& v : (*multi_idx)->get_vec()) {
            if(auto const* n = std::get_if<NumericType>(&v))
              res->push(input_ptr->get(static_cast<std::size_t>(*n)));
            else
              res->push(NaType{});
          }
          return RuntimeValue{res};
        }
        throw std::runtime_error(
          "get error: 'indices' must be numeric or array."
        );
      }

      if constexpr(std::is_same_v<T, DictType>) {
        if(!args.contains("keys"))
          throw std::runtime_error("get error: 'keys' required for dict.");
        auto const& keys_val = args.at("keys");

        if(auto const* single_key = std::get_if<StringType>(&keys_val)) {
          return input_ptr->get(*single_key);
        }
        if(auto const* multi_key = std::get_if<ArrayType>(&keys_val)) {
          auto res = std::make_shared<Array>();
          for(auto const& k : (*multi_key)->get_vec()) {
            if(auto const* str = std::get_if<StringType>(&k))
              res->push(input_ptr->get(*str));
            else
              res->push(NaType{});
          }
          return RuntimeValue{res};
        }
        throw std::runtime_error("get error: 'keys' must be string or array.");
      }

      if constexpr(std::is_same_v<T, MatrixType>) {
        if(!args.contains("r") || !args.contains("c"))
          throw std::runtime_error(
            "get error: 'r' and 'c' required for matrix."
          );
        long r = static_cast<long>(std::get<NumericType>(args.at("r")));
        long c = static_cast<long>(std::get<NumericType>(args.at("c")));

        if(r < 0 || r >= input_ptr->rows() || c < 0 || c >= input_ptr->cols()) {
          throw std::runtime_error("get error: matrix index out of bounds.");
        }
        return RuntimeValue{static_cast<NumericType>((*input_ptr)(r, c))};
      }

      if constexpr(std::is_same_v<T, DataFrameType>) {
        if(!args.contains("cols"))
          throw std::runtime_error("get error: 'cols' required for dataframe.");
        auto const& cols_val = args.at("cols");

        if(auto const* single_col = std::get_if<StringType>(&cols_val)) {
          auto vec = input_ptr->get_column(*single_col);
          auto arr = std::make_shared<Array>();
          for(auto const& v : vec)
            arr->push(v);
          return RuntimeValue{arr};
        }
        if(auto const* multi_col = std::get_if<ArrayType>(&cols_val)) {
          std::vector<StringType> c_names;
          for(auto const& v : (*multi_col)->get_vec()) {
            c_names.push_back(std::get<StringType>(v));
          }
          return RuntimeValue{input_ptr->select_copy(c_names)};
        }
        throw std::runtime_error(
          "get error: 'cols' must be string or array of strings."
        );
      }

      if constexpr(std::is_same_v<T, StringType>) {
        if(!args.contains("indices"))
          throw std::runtime_error("get error: 'indices' required for string.");
        auto const& idx_val = args.at("indices");

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          auto const i = static_cast<std::size_t>(*single_idx);
          return (i < input_ptr.size())
                   ? RuntimeValue{StringType(1, input_ptr[i])}
                   : RuntimeValue{NaType{}};
        }
        if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          StringType res;
          for(auto const& v : (*multi_idx)->get_vec()) {
            if(auto const* n = std::get_if<NumericType>(&v)) {
              auto const i = static_cast<std::size_t>(*n);
              if(i < input_ptr.size())
                res += input_ptr[i];
            }
          }
          return RuntimeValue{StringType{res}};
        }
        throw std::runtime_error(
          "get error: 'indices' must be numeric or array."
        );
      }

      if constexpr(
        std::is_same_v<T, NumericType> || std::is_same_v<T, BooleanType> ||
        std::is_same_v<T, NaType>
      ) {
        if(!args.contains("indices"))
          throw std::runtime_error("get error: 'indices' required.");
        auto const& idx_val = args.at("indices");

        auto check_idx = [&](std::size_t i) -> RuntimeValue {
          if constexpr(std::is_same_v<T, NaType>)
            return NaType{};
          else
            return i == 0 ? RuntimeValue{input_ptr} : RuntimeValue{NaType{}};
        };

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          return check_idx(static_cast<std::size_t>(*single_idx));
        }
        if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          auto res = std::make_shared<Array>();
          for(auto const& v : (*multi_idx)->get_vec()) {
            if(auto const* n = std::get_if<NumericType>(&v))
              res->push(check_idx(static_cast<std::size_t>(*n)));
            else
              res->push(NaType{});
          }
          return RuntimeValue{res};
        }
        throw std::runtime_error(
          "get error: 'indices' must be numeric or array."
        );
      }

      return RuntimeValue{NaType{}};
    },
    input_val
  );
}

[[nodiscard]] auto set_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("set error: 'input' is required.");
  auto const& input_val = args.at("input");

  auto const val_key =
    args.contains("to") ? "to" : (args.contains("value") ? "value" : "");
  if(std::string_view{val_key}.empty())
    throw std::runtime_error("set error: 'to' or 'value' is required.");
  auto const& to_val = args.at(val_key);

  return std::visit(
    [&args, &to_val](auto&& input_ptr) -> RuntimeValue {
      using T = std::decay_t<decltype(input_ptr)>;

      if constexpr(std::is_same_v<T, ArrayType>) {
        if(!args.contains("indices"))
          throw std::runtime_error("set error: 'indices' required.");
        auto const& idx_val = args.at("indices");

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          input_ptr->set(static_cast<std::size_t>(*single_idx), to_val);
        } else if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& idx_vec = (*multi_idx)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto i{0UZ}; i < idx_vec.size() && i < to_vec.size(); ++i) {
              if(auto const* n = std::get_if<NumericType>(&idx_vec[i])) {
                input_ptr->set(static_cast<std::size_t>(*n), to_vec[i]);
              }
            }
          } else
            throw std::runtime_error(
              "set error: 'to' must be array if 'indices' is array."
            );
        }
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, DictType>) {
        if(!args.contains("keys"))
          throw std::runtime_error("set error: 'keys' required.");
        auto const& keys_val = args.at("keys");

        if(auto const* single_key = std::get_if<StringType>(&keys_val)) {
          input_ptr->set(*single_key, to_val);
        } else if(auto const* multi_key = std::get_if<ArrayType>(&keys_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& key_vec = (*multi_key)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto i{0UZ}; i < key_vec.size() && i < to_vec.size(); ++i) {
              if(auto const* k = std::get_if<StringType>(&key_vec[i])) {
                input_ptr->set(*k, to_vec[i]);
              }
            }
          } else
            throw std::runtime_error(
              "set error: 'to' must be array if 'keys' is array."
            );
        }
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, MatrixType>) {
        auto const r = static_cast<long>(std::get<NumericType>(args.at("r")));
        auto const c = static_cast<long>(std::get<NumericType>(args.at("c")));
        if(r < 0 || r >= input_ptr->rows() || c < 0 || c >= input_ptr->cols()) {
          throw std::runtime_error("set error: matrix index out of bounds.");
        }
        (*input_ptr)(r, c) = std::get<NumericType>(to_val);
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, DataFrameType>) {
        if(!args.contains("cols"))
          throw std::runtime_error("set error: 'cols' required for dataframe.");
        auto const& cols_val = args.at("cols");

        if(auto const* single_col = std::get_if<StringType>(&cols_val)) {
          if(auto const* arr_to = std::get_if<ArrayType>(&to_val)) {
            input_ptr->add_column(*single_col, (*arr_to)->get_vec());
          } else {
            throw std::runtime_error(
              "set error: 'to' must be an array when setting a dataframe "
              "column."
            );
          }
        } else {
          throw std::runtime_error(
            "set error: multi-column set is not implemented yet. Use single "
            "string for 'cols'."
          );
        }
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, StringType>) {
        if(!args.contains("indices"))
          throw std::runtime_error("set error: 'indices' required.");
        StringType s_copy = input_ptr;
        auto const& idx_val = args.at("indices");

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          auto const i = static_cast<std::size_t>(*single_idx);
          if(i < s_copy.size() && std::holds_alternative<StringType>(to_val)) {
            auto to_str = std::get<StringType>(to_val);
            if(!to_str.empty())
              s_copy[i] = to_str[0];
          }
        } else if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& idx_vec = (*multi_idx)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto j{0UZ}; j < idx_vec.size() && j < to_vec.size(); ++j) {
              if(auto const* n = std::get_if<NumericType>(&idx_vec[j])) {
                auto const i = static_cast<std::size_t>(*n);
                if(i < s_copy.size()) {
                  if(auto const* str = std::get_if<StringType>(&to_vec[j])) {
                    if(!str->empty())
                      s_copy[i] = (*str)[0];
                  }
                }
              }
            }
          }
        }
        return RuntimeValue{StringType{s_copy}};
      }

      if constexpr(
        std::is_same_v<T, NumericType> || std::is_same_v<T, BooleanType> ||
        std::is_same_v<T, NaType>
      ) {
        if(!args.contains("indices"))
          throw std::runtime_error("set error: 'indices' required.");

        auto arr = std::make_shared<Array>();
        if constexpr(!std::is_same_v<T, NaType>)
          arr->push(RuntimeValue{input_ptr});

        auto const& idx_val = args.at("indices");

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          arr->set(static_cast<std::size_t>(*single_idx), to_val);
        } else if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& idx_vec = (*multi_idx)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto i{0UZ}; i < idx_vec.size() && i < to_vec.size(); ++i) {
              if(auto const* n = std::get_if<NumericType>(&idx_vec[i])) {
                arr->set(static_cast<std::size_t>(*n), to_vec[i]);
              }
            }
          }
        }
        return RuntimeValue{arr};
      }

      return RuntimeValue{NaType{}};
    },
    input_val
  );
}

[[nodiscard]] auto copy_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("copy error: 'input' is required.");

  return std::visit(
    [](auto&& arg) -> RuntimeValue {
      using T = std::decay_t<decltype(arg)>;
      if constexpr(std::is_same_v<T, MatrixType>)
        return RuntimeValue{std::make_shared<Eigen::MatrixXd>(*arg)};
      else if constexpr(
        std::is_same_v<T, DataFrameType> || std::is_same_v<T, DictType> ||
        std::is_same_v<T, ArrayType>
      ) {
        return RuntimeValue{arg->clone()};
      } else
        return RuntimeValue{arg};
    },
    args.at("input")
  );
}

[[nodiscard]] auto len_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("len error: 'input' is required.");

  return std::visit(
    [](auto&& arg) -> RuntimeValue {
      using T = std::decay_t<decltype(arg)>;
      if constexpr(std::is_same_v<T, ArrayType>) {
        return RuntimeValue{static_cast<NumericType>(arg->get_vec().size())};
      } else if constexpr(std::is_same_v<T, StringType>) {
        return RuntimeValue{static_cast<NumericType>(arg.length())};
      } else if constexpr(std::is_same_v<T, MatrixType>) {
        return RuntimeValue{static_cast<NumericType>(arg->size())};
      } else if constexpr(
        std::is_same_v<T, DataFrameType> || std::is_same_v<T, DictType>
      ) {
        throw std::runtime_error(
          "len error: not yet implemented for dataframe/dict."
        );
      } else {
        return RuntimeValue{1.0};
      }
    },
    args.at("input")
  );
}

[[nodiscard]] auto type_of_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("type_of error: 'input' is required.");

  StringType const type_name = std::visit(
    [](auto&& arg) -> StringType {
      using T = std::decay_t<decltype(arg)>;
      if constexpr(std::is_same_v<T, NaType>)
        return "na";
      else if constexpr(std::is_same_v<T, NumericType>)
        return "numeric";
      else if constexpr(std::is_same_v<T, StringType>)
        return "string";
      else if constexpr(std::is_same_v<T, BooleanType>)
        return "bool";
      else if constexpr(std::is_same_v<T, DataFrameType>)
        return "dataframe";
      else if constexpr(std::is_same_v<T, DictType>)
        return "dict";
      else if constexpr(std::is_same_v<T, ArrayType>)
        return "array";
      else if constexpr(std::is_same_v<T, MatrixType>)
        return "matrix";
      else if constexpr(std::is_same_v<T, LambdaType>)
        return "func";
      else
        return "unknown";
    },
    args.at("input")
  );
  return RuntimeValue{type_name};
}

[[nodiscard]] auto seq_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("start") || !args.contains("end")) {
    throw std::runtime_error("seq error: 'start' and 'end' are required.");
  }
  NumericType const start = std::get<NumericType>(args.at("start"));
  NumericType const end = std::get<NumericType>(args.at("end"));

  NumericType step{1.0};
  if(args.contains("step")) {
    step = std::get<NumericType>(args.at("step"));
    if(step == 0.0)
      throw std::runtime_error("seq error: 'step' cannot be zero.");
  } else if(start > end) {
    step = -1.0;
  }

  auto arr = std::make_shared<Array>();

  if(step > 0) {
    for(NumericType i{start}; i <= end; i += step)
      arr->push(RuntimeValue{i});
  } else {
    for(NumericType i{start}; i >= end; i += step)
      arr->push(RuntimeValue{i});
  }

  return RuntimeValue{arr};
}

[[nodiscard]] auto for_each_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input") || !args.contains("fn")) {
    throw std::runtime_error(
      "for_each error: 'input' (array) and 'fn' (func) are required."
    );
  }

  auto const arr_ptr = std::get<ArrayType>(args.at("input"));
  auto const fn_ptr = std::get<LambdaType>(args.at("fn"));

  for(auto const& item : arr_ptr->get_vec()) {
    RuntimeValue res = fn_ptr->call({{"input", item}});

    if(!std::holds_alternative<NaType>(res)) {
      throw std::runtime_error(
        "for_each error: the provided function MUST return 'na()'."
      );
    }
  }
  return RuntimeValue{NaType{}};
}

[[nodiscard]] auto map_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input") || !args.contains("fn")) {
    throw std::runtime_error(
      "map error: 'input' (array) and 'fn' (func) are required."
    );
  }

  auto const arr_ptr = std::get<ArrayType>(args.at("input"));
  auto const fn_ptr = std::get<LambdaType>(args.at("fn"));
  auto const& vec = arr_ptr->get_vec();

  auto result_arr = std::make_shared<Array>();
  if(vec.empty())
    return RuntimeValue{result_arr};

  RuntimeValue first_res = fn_ptr->call({{"input", vec[0]}});
  auto expected_type_index = first_res.index();
  result_arr->push(std::move(first_res));

  for(auto i{1UZ}; i < vec.size(); ++i) {
    RuntimeValue res = fn_ptr->call({{"input", vec[i]}});

    if(res.index() != expected_type_index) {
      throw std::runtime_error(
        "map error: mapped function must return strictly consistent types for "
        "all elements."
      );
    }
    result_arr->push(std::move(res));
  }

  return RuntimeValue{result_arr};
}

[[nodiscard]] auto filter_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input") || !args.contains("fn"))
    throw std::runtime_error(
      "filter error: 'input' (dataframe) and 'fn' (func) required."
    );

  auto const& input_val = args.at("input");
  if(auto const* df = std::get_if<DataFrameType>(&input_val)) {
    auto const fn = std::get<LambdaType>(args.at("fn"));
    return RuntimeValue{(*df)->lazy_filter(fn)};
  }
  throw std::runtime_error("filter error: 'input' must be a dataframe.");
}

[[nodiscard]] auto collect_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("collect error: 'input' required.");

  auto const& input_val = args.at("input");
  if(auto const* df = std::get_if<DataFrameType>(&input_val)) {
    return RuntimeValue{(*df)->collect()};
  }
  throw std::runtime_error("collect error: 'input' must be a dataframe.");
}

[[nodiscard]] auto select_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("input"))
    throw std::runtime_error("select error: 'input' is required.");

  if(!args.contains("cols"))
    throw std::runtime_error(
      "select error: 'cols' (array of strings or a single string) is required."
    );

  auto const& input_val = args.at("input");
  auto const* df_ptr = std::get_if<DataFrameType>(&input_val);

  if(!df_ptr) {
    throw std::runtime_error("select error: 'input' must be a dataframe.");
  }

  auto inplace{false};
  if(args.contains("inplace")) {
    if(auto const* b = std::get_if<BooleanType>(&args.at("inplace"))) {
      inplace = *b;
    } else {
      throw std::runtime_error("select error: 'inplace' must be boolean.");
    }
  }

  std::vector<std::string> target_cols;
  auto const& cols_val = args.at("cols");

  if(auto const* s = std::get_if<StringType>(&cols_val)) {
    target_cols.push_back(*s);
  } else if(auto const* arr = std::get_if<ArrayType>(&cols_val)) {
    for(auto const& item : (*arr)->get_vec()) {
      if(auto const* str = std::get_if<StringType>(&item)) {
        target_cols.push_back(*str);
      } else {
        throw std::runtime_error(
          "select error: array 'cols' must contain only strings."
        );
      }
    }
  } else {
    throw std::runtime_error(
      "select error: 'cols' must be a string or array of strings."
    );
  }

  if(inplace) {
    (*df_ptr)->select_inplace(target_cols);
    return RuntimeValue{*df_ptr};
  }

  return RuntimeValue{(*df_ptr)->select_copy(target_cols)}; // new copy
}
} // namespace state::builtins::utils