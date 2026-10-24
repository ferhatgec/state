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

[[nodiscard]] auto get_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  return std::visit(
    [&args](auto&& input_ptr) -> Expected<RuntimeValue> {
      using T = std::decay_t<decltype(input_ptr)>;

      if constexpr(std::is_same_v<T, ArrayType>) {
        auto const idx_res = get_req_arg(args, "indices");
        if(!idx_res)
          return std::unexpected(std::move(idx_res.error()));
        auto const& idx_val = **idx_res;

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          return input_ptr->get(static_cast<std::size_t>(*single_idx));
        }
        if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          auto const& idx_vec = (*multi_idx)->get_vec();
          auto const& data_vec = input_ptr->get_vec();
          auto res = std::make_shared<Array>();

          // check if 'indices' is a boolean mask array (e.g., arr > 10)
          auto is_bool_mask = false;
          for(auto const& v : idx_vec) {
            if(std::holds_alternative<BooleanType>(v)) {
              is_bool_mask = true;
              break;
            }
            if(std::holds_alternative<NumericType>(v)) {
              break;
            }
          }

          if(is_bool_mask) {
            if(idx_vec.size() != data_vec.size()) {
              return make_error(
                ErrorCode::DimensionMismatch,
                "boolean mask length ({}) must match array length ({}).",
                idx_vec.size(),
                data_vec.size()
              );
            }
            for(auto i = 0UZ; i < idx_vec.size(); ++i) {
              if(auto const* b = std::get_if<BooleanType>(&idx_vec[i])) {
                if(*b)
                  res->push(data_vec[i]);
              }
            }
            return RuntimeValue{std::move(res)};
          }

          // standard positional array indexing
          for(auto const& v : idx_vec) {
            if(auto const* n = std::get_if<NumericType>(&v))
              res->push(input_ptr->get(static_cast<std::size_t>(*n)));
            else
              res->push(NaType{});
          }
          return RuntimeValue{std::move(res)};
        }
        return make_error(
          ErrorCode::InvalidArgumentType, "'indices' must be numeric or array."
        );
      }

      if constexpr(std::is_same_v<T, DictType>) {
        auto const keys_res = get_req_arg(args, "keys");
        if(!keys_res)
          return std::unexpected(std::move(keys_res.error()));
        auto const& keys_val = **keys_res;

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
          return RuntimeValue{std::move(res)};
        }
        return make_error(
          ErrorCode::InvalidArgumentType, "'keys' must be string or array."
        );
      }

      if constexpr(std::is_same_v<T, MatrixType>) {
        auto const r_res = get_req_typed<NumericType>(args, "r");
        if(!r_res)
          return std::unexpected(std::move(r_res.error()));
        auto const c_res = get_req_typed<NumericType>(args, "c");
        if(!c_res)
          return std::unexpected(std::move(c_res.error()));

        auto const r = static_cast<Eigen::Index>(**r_res);
        auto const c = static_cast<Eigen::Index>(**c_res);

        if(r < 0 || r >= input_ptr->rows() || c < 0 || c >= input_ptr->cols()) {
          return make_error(
            ErrorCode::OutOfBounds, "matrix index ({}, {}) out of bounds.", r, c
          );
        }
        return RuntimeValue{static_cast<NumericType>((*input_ptr)(r, c))};
      }

      if constexpr(std::is_same_v<T, DataFrameType>) {
        auto const cols_res = get_req_arg(args, "cols");
        if(!cols_res)
          return std::unexpected(std::move(cols_res.error()));
        auto const& cols_val = **cols_res;

        if(auto const* single_col = std::get_if<StringType>(&cols_val)) {
          auto vec_res = input_ptr->get_column(*single_col);
          if(!vec_res)
            return std::unexpected(std::move(vec_res.error()));

          auto arr = std::make_shared<Array>();
          for(auto const& v : vec_res.value())
            arr->push(v);
          return RuntimeValue{std::move(arr)};
        }
        if(auto const* multi_col = std::get_if<ArrayType>(&cols_val)) {
          std::vector<StringType> c_names;
          c_names.reserve((*multi_col)->get_vec().size());
          for(auto const& v : (*multi_col)->get_vec()) {
            if(auto const* s = std::get_if<StringType>(&v))
              c_names.push_back(*s);
            else
              return make_error(
                ErrorCode::InvalidArgumentType,
                "array 'cols' must contain only strings."
              );
          }
          auto select_copy_res = input_ptr->select_copy(c_names);
          if(!select_copy_res)
            return std::unexpected(std::move(select_copy_res.error()));
          return RuntimeValue{std::move(select_copy_res.value())};
        }
        return make_error(
          ErrorCode::InvalidArgumentType,
          "'cols' must be string or array of strings."
        );
      }

      if constexpr(std::is_same_v<T, StringType>) {
        auto const idx_res = get_req_arg(args, "indices");
        if(!idx_res)
          return std::unexpected(std::move(idx_res.error()));
        auto const& idx_val = **idx_res;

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
          return RuntimeValue{std::move(res)};
        }
        return make_error(
          ErrorCode::InvalidArgumentType, "'indices' must be numeric or array."
        );
      }

      if constexpr(
        std::is_same_v<T, NumericType> || std::is_same_v<T, BooleanType> ||
        std::is_same_v<T, NaType>
      ) {
        auto const idx_res = get_req_arg(args, "indices");
        if(!idx_res)
          return std::unexpected(std::move(idx_res.error()));
        auto const& idx_val = **idx_res;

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
          return RuntimeValue{std::move(res)};
        }
        return make_error(
          ErrorCode::InvalidArgumentType, "'indices' must be numeric or array."
        );
      }

      return RuntimeValue{NaType{}};
    },
    **input_res
  );
}

[[nodiscard]] auto set_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  auto const to_it = args.contains("to") ? args.find("to") : args.find("value");
  if(to_it == args.end()) {
    return make_error(
      ErrorCode::MissingArgument, "'to' or 'value' argument is required."
    );
  }
  auto const& to_val = to_it->second;

  return std::visit(
    [&args, &to_val](auto&& input_ptr) -> Expected<RuntimeValue> {
      using T = std::decay_t<decltype(input_ptr)>;

      if constexpr(std::is_same_v<T, ArrayType>) {
        auto const idx_res = get_req_arg(args, "indices");
        if(!idx_res)
          return std::unexpected(std::move(idx_res.error()));
        auto const& idx_val = **idx_res;

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          input_ptr->set(static_cast<std::size_t>(*single_idx), to_val);
        } else if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          auto const& idx_vec = (*multi_idx)->get_vec();
          auto const& data_vec = input_ptr->get_vec();

          bool is_bool_mask{false};
          for(auto const& v : idx_vec) {
            if(std::holds_alternative<BooleanType>(v)) {
              is_bool_mask = true;
              break;
            }
            if(std::holds_alternative<NumericType>(v)) {
              break;
            }
          }

          if(is_bool_mask) {
            if(idx_vec.size() != data_vec.size()) {
              return make_error(
                ErrorCode::DimensionMismatch,
                "boolean mask length ({}) must match array length ({}).",
                idx_vec.size(),
                data_vec.size()
              );
            }
            auto const* multi_to = std::get_if<ArrayType>(&to_val);
            auto to_idx = 0UZ;
            for(auto i = 0UZ; i < idx_vec.size(); ++i) {
              if(
                auto const* b = std::get_if<BooleanType>(&idx_vec[i]); b && *b
              ) {
                if(multi_to) {
                  if(to_idx < (*multi_to)->get_vec().size())
                    input_ptr->set(i, (*multi_to)->get_vec()[to_idx++]);
                } else {
                  input_ptr->set(i, to_val); // scalar broadcast
                }
              }
            }
          } else if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto i = 0UZ; i < idx_vec.size() && i < to_vec.size(); ++i) {
              if(auto const* n = std::get_if<NumericType>(&idx_vec[i])) {
                input_ptr->set(static_cast<std::size_t>(*n), to_vec[i]);
              }
            }
          } else {
            // scalar broadcast over numeric index array
            for(auto const& idx_elem : idx_vec) {
              if(auto const* n = std::get_if<NumericType>(&idx_elem)) {
                input_ptr->set(static_cast<std::size_t>(*n), to_val);
              }
            }
          }
        } else {
          return make_error(
            ErrorCode::InvalidArgumentType,
            "'indices' must be numeric or array."
          );
        }
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, DictType>) {
        auto const keys_res = get_req_arg(args, "keys");
        if(!keys_res)
          return std::unexpected(std::move(keys_res.error()));
        auto const& keys_val = **keys_res;

        if(auto const* single_key = std::get_if<StringType>(&keys_val)) {
          input_ptr->set(*single_key, to_val);
        } else if(auto const* multi_key = std::get_if<ArrayType>(&keys_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& key_vec = (*multi_key)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto i = 0UZ; i < key_vec.size() && i < to_vec.size(); ++i) {
              if(auto const* k = std::get_if<StringType>(&key_vec[i])) {
                input_ptr->set(*k, to_vec[i]);
              }
            }
          } else {
            return make_error(
              ErrorCode::InvalidArgumentType,
              "'to' must be an array if 'keys' is an array."
            );
          }
        } else {
          return make_error(
            ErrorCode::InvalidArgumentType, "'keys' must be string or array."
          );
        }
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, MatrixType>) {
        auto const r_res = get_req_typed<NumericType>(args, "r");
        if(!r_res)
          return std::unexpected(std::move(r_res.error()));
        auto const c_res = get_req_typed<NumericType>(args, "c");
        if(!c_res)
          return std::unexpected(std::move(c_res.error()));

        auto const* num_to = std::get_if<NumericType>(&to_val);
        if(!num_to) {
          return make_error(
            ErrorCode::InvalidArgumentType,
            "matrix element value must be numeric."
          );
        }

        auto const r = static_cast<Eigen::Index>(**r_res);
        auto const c = static_cast<Eigen::Index>(**c_res);
        if(r < 0 || r >= input_ptr->rows() || c < 0 || c >= input_ptr->cols()) {
          return make_error(
            ErrorCode::OutOfBounds, "matrix index ({}, {}) out of bounds.", r, c
          );
        }
        (*input_ptr)(r, c) = *num_to;
        return RuntimeValue{input_ptr};
      }

      if constexpr(std::is_same_v<T, DataFrameType>) {
        auto const cols_res = get_req_arg(args, "cols");
        if(!cols_res)
          return std::unexpected(std::move(cols_res.error()));
        auto const& cols_val = **cols_res;

        if(auto const* single_col = std::get_if<StringType>(&cols_val)) {
          if(auto const* arr_to = std::get_if<ArrayType>(&to_val)) {
            if(
              auto res =
                input_ptr->add_column(*single_col, (*arr_to)->get_vec());
              !res
            ) {
              return std::unexpected(std::move(res.error()));
            }
            return RuntimeValue{input_ptr};
          }
          return make_error(
            ErrorCode::InvalidArgumentType,
            "'to' must be an array when setting a dataframe column."
          );
        }
        return make_error(
          ErrorCode::InvalidArgumentType,
          "multi-column set is not implemented yet; use a single string for "
          "'cols'."
        );
      }

      if constexpr(std::is_same_v<T, StringType>) {
        auto const idx_res = get_req_arg(args, "indices");
        if(!idx_res)
          return std::unexpected(std::move(idx_res.error()));

        StringType s_copy = input_ptr;
        auto const& idx_val = **idx_res;

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          auto const i = static_cast<std::size_t>(*single_idx);
          if(auto const* to_str = std::get_if<StringType>(&to_val)) {
            if(i < s_copy.size() && !to_str->empty())
              s_copy[i] = (*to_str)[0];
          }
        } else if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& idx_vec = (*multi_idx)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto j = 0UZ; j < idx_vec.size() && j < to_vec.size(); ++j) {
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
        return RuntimeValue{std::move(s_copy)};
      }

      if constexpr(
        std::is_same_v<T, NumericType> || std::is_same_v<T, BooleanType> ||
        std::is_same_v<T, NaType>
      ) {
        auto const idx_res = get_req_arg(args, "indices");
        if(!idx_res)
          return std::unexpected(std::move(idx_res.error()));

        auto arr = std::make_shared<Array>();
        if constexpr(!std::is_same_v<T, NaType>)
          arr->push(RuntimeValue{input_ptr});

        auto const& idx_val = **idx_res;

        if(auto const* single_idx = std::get_if<NumericType>(&idx_val)) {
          arr->set(static_cast<std::size_t>(*single_idx), to_val);
        } else if(auto const* multi_idx = std::get_if<ArrayType>(&idx_val)) {
          if(auto const* multi_to = std::get_if<ArrayType>(&to_val)) {
            auto const& idx_vec = (*multi_idx)->get_vec();
            auto const& to_vec = (*multi_to)->get_vec();
            for(auto i = 0UZ; i < idx_vec.size() && i < to_vec.size(); ++i) {
              if(auto const* n = std::get_if<NumericType>(&idx_vec[i])) {
                arr->set(static_cast<std::size_t>(*n), to_vec[i]);
              }
            }
          }
        }
        return RuntimeValue{std::move(arr)};
      }

      return RuntimeValue{NaType{}};
    },
    **input_res
  );
}

[[nodiscard]] auto copy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_arg(args, "input").transform([](RuntimeValue const* val) {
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
        } else {
          return RuntimeValue{arg};
        }
      },
      *val
    );
  });
}

[[nodiscard]] auto len_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  return std::visit(
    [](auto&& arg) -> Expected<RuntimeValue> {
      using T = std::decay_t<decltype(arg)>;
      if constexpr(std::is_same_v<T, ArrayType>) {
        return RuntimeValue{static_cast<NumericType>(arg->get_vec().size())};
      } else if constexpr(std::is_same_v<T, StringType>) {
        return RuntimeValue{static_cast<NumericType>(arg.length())};
      } else if constexpr(std::is_same_v<T, MatrixType>) {
        return RuntimeValue{static_cast<NumericType>(arg->size())};
      } else if constexpr(std::is_same_v<T, DictType>) {
        return RuntimeValue{static_cast<NumericType>(arg->size())};
      } else if constexpr(std::is_same_v<T, DataFrameType>) {
        return RuntimeValue{static_cast<NumericType>(arg->get_row_count())};
      } else {
        return RuntimeValue{1.0};
      }
    },
    **input_res
  );
}

[[nodiscard]] auto type_of_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_arg(args, "input").transform([](RuntimeValue const* val) {
    StringType const type_name = std::visit(
      [](auto&& arg) -> StringType {
        using T = std::decay_t<decltype(arg)>;
        return StringType{type_name_of<T>()};
      },
      *val
    );
    return RuntimeValue{type_name};
  });
}

[[nodiscard]] auto seq_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const start_res = get_req_typed<NumericType>(args, "start");
  if(!start_res)
    return std::unexpected(std::move(start_res.error()));
  auto const end_res = get_req_typed<NumericType>(args, "end");
  if(!end_res)
    return std::unexpected(std::move(end_res.error()));

  NumericType const start = **start_res;
  NumericType const end = **end_res;

  NumericType const default_step = (start > end) ? -1.0 : 1.0;
  auto const step_res = get_opt_typed<NumericType>(args, "step", default_step);
  if(!step_res)
    return std::unexpected(std::move(step_res.error()));

  NumericType const step = *step_res;
  if(step == 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'step' cannot be zero."
    );
  }

  auto arr = std::make_shared<Array>();
  if(step > 0.0) {
    for(NumericType i{start}; i <= end; i += step)
      arr->push(RuntimeValue{i});
  } else {
    for(NumericType i{start}; i >= end; i += step)
      arr->push(RuntimeValue{i});
  }
  return RuntimeValue{std::move(arr)};
}

[[nodiscard]] auto for_each_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const arr_res = get_req_typed<ArrayType>(args, "input");
  if(!arr_res)
    return std::unexpected(std::move(arr_res.error()));
  auto const fn_res = get_req_typed<LambdaType>(args, "fn");
  if(!fn_res)
    return std::unexpected(std::move(fn_res.error()));

  auto const& arr_ptr = **arr_res;
  auto const& fn_ptr = **fn_res;

  for(auto const& item : arr_ptr->get_vec()) {
    auto res = fn_ptr->call({{"input", item}});
    if(!res)
      return std::unexpected(std::move(res.error()));

    if(!std::holds_alternative<NaType>(*res)) {
      return make_error(
        ErrorCode::TypeMismatch, "for_each callback function must return 'na'."
      );
    }
  }
  return RuntimeValue{NaType{}};
}

[[nodiscard]] auto map_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const arr_res = get_req_typed<ArrayType>(args, "input");
  if(!arr_res)
    return std::unexpected(std::move(arr_res.error()));
  auto const fn_res = get_req_typed<LambdaType>(args, "fn");
  if(!fn_res)
    return std::unexpected(std::move(fn_res.error()));

  auto const& vec = (**arr_res)->get_vec();
  auto const& fn_ptr = **fn_res;

  auto result_arr = std::make_shared<Array>();
  if(vec.empty())
    return RuntimeValue{std::move(result_arr)};

  auto first_res = fn_ptr->call({{"input", vec[0]}});
  if(!first_res)
    return std::unexpected(std::move(first_res.error()));

  auto const expected_type_index = first_res->index();
  result_arr->push(std::move(*first_res));

  for(auto i = 1UZ; i < vec.size(); ++i) {
    auto res = fn_ptr->call({{"input", vec[i]}});
    if(!res)
      return std::unexpected(std::move(res.error()));

    if(res->index() != expected_type_index) {
      return make_error(
        ErrorCode::TypeMismatch,
        "mapped function must return strictly consistent types for all "
        "elements."
      );
    }
    result_arr->push(std::move(*res));
  }

  return RuntimeValue{std::move(result_arr)};
}

[[nodiscard]] auto filter_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));
  auto const fn_res = get_req_typed<LambdaType>(args, "fn");
  if(!fn_res)
    return std::unexpected(std::move(fn_res.error()));

  return RuntimeValue{(**df_res)->lazy_filter(**fn_res)};
}

[[nodiscard]] auto collect_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));

  return (**df_res)->collect().transform([](std::shared_ptr<DataFrame> df) {
    return RuntimeValue{std::move(df)};
  });
}

[[nodiscard]] auto select_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));
  auto const cols_res = get_req_arg(args, "cols");
  if(!cols_res)
    return std::unexpected(std::move(cols_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  auto const& df_ptr = **df_res;
  auto const& cols_val = **cols_res;
  bool const inplace = *inplace_res;

  std::vector<std::string> target_cols;
  if(auto const* s = std::get_if<StringType>(&cols_val)) {
    target_cols.push_back(*s);
  } else if(auto const* arr = std::get_if<ArrayType>(&cols_val)) {
    target_cols.reserve((*arr)->get_vec().size());
    for(auto const& item : (*arr)->get_vec()) {
      if(auto const* str = std::get_if<StringType>(&item)) {
        target_cols.push_back(*str);
      } else {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "array 'cols' must contain only strings."
        );
      }
    }
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "'cols' must be a string or array of strings."
    );
  }

  if(inplace) {
    if(auto ret_val = df_ptr->select_inplace(target_cols); !ret_val) {
      return std::unexpected(std::move(ret_val.error()));
    }
    return RuntimeValue{df_ptr};
  }

  auto ret_val = df_ptr->select_copy(target_cols);
  if(!ret_val) {
    return std::unexpected(std::move(ret_val.error()));
  }
  return RuntimeValue{std::move(ret_val.value())};
}
} // namespace state::builtins::utils