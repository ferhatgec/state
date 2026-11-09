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

namespace state::builtins::utils {
namespace {
// ensures any pending lazy filters on a DataFrame are evaluated before row
// operations
[[nodiscard]] auto ensure_collected(DataFrameType const& df)
  -> Expected<DataFrameType> {
  if(df->has_collected())
    return df;
  return df->collect();
}

// extracts rows by a list of row indices
[[nodiscard]] auto subset_df_rows(
  DataFrameType const& df, std::span<std::size_t const> row_indices
) -> Expected<DataFrameType> {
  auto out_df = std::make_shared<DataFrame>();
  for(auto const& col_name : df->get_col_names()) {
    auto col_res = df->get_column(col_name);
    if(!col_res)
      return std::unexpected(std::move(col_res.error()));
    auto const& src_col = col_res.value();

    std::vector<RuntimeValue> new_col;
    new_col.reserve(row_indices.size());
    for(auto const idx : row_indices) {
      new_col.push_back(
        idx < src_col.size() ? src_col[idx] : RuntimeValue{NaType{}}
      );
    }
    if(
      auto add_res = out_df->add_column(col_name, std::move(new_col)); !add_res
    )
      return std::unexpected(std::move(add_res.error()));
  }
  return out_df;
}

// linear interpolation quantile on an already-sorted non-empty vector
[[nodiscard]] auto sorted_quantile(
  std::span<NumericType const> sorted_vec, double p
) noexcept -> NumericType {
  if(sorted_vec.empty())
    return 0.0;
  if(sorted_vec.size() == 1 || p <= 0.0)
    return sorted_vec.front();
  if(p >= 1.0)
    return sorted_vec.back();

  double const pos = p * static_cast<double>(sorted_vec.size() - 1);
  auto const lower = static_cast<std::size_t>(std::floor(pos));
  auto const upper = static_cast<std::size_t>(std::ceil(pos));
  double const weight = pos - static_cast<double>(lower);
  return (sorted_vec[lower] * (1.0 - weight)) + (sorted_vec[upper] * weight);
}

// value equality (treating NaType == NaType as true for grouping/deduplication)
[[nodiscard]] auto values_equal(
  RuntimeValue const& a, RuntimeValue const& b
) noexcept -> bool {
  if(a.index() != b.index())
    return false;
  if(std::holds_alternative<NaType>(a))
    return true;
  if(auto const* na = std::get_if<NumericType>(&a))
    return *na == std::get<NumericType>(b);
  if(auto const* sa = std::get_if<StringType>(&a))
    return *sa == std::get<StringType>(b);
  if(auto const* ba = std::get_if<BooleanType>(&a))
    return *ba == std::get<BooleanType>(b);
  return to_string(a) == to_string(b);
}

// key serializer for hashing RuntimeValues in unique, value_counts, agg, join
[[nodiscard]] auto serialize_key(RuntimeValue const& v) -> std::string {
  if(std::holds_alternative<NaType>(v))
    return "\x01NA";
  if(auto const* n = std::get_if<NumericType>(&v))
    return std::format("\x02{:.17g}", *n);
  if(auto const* s = std::get_if<StringType>(&v))
    return std::format("\x03{}", *s);
  if(auto const* b = std::get_if<BooleanType>(&v))
    return *b ? "\x04T" : "\x04F";
  return std::format("\x05{}", to_string(v));
}

// ordering comparator with NA always placed at the end (nulls last)
[[nodiscard]] auto compare_values(
  RuntimeValue const& a, RuntimeValue const& b, bool desc
) noexcept -> bool {
  bool const a_na = std::holds_alternative<NaType>(a);
  bool const b_na = std::holds_alternative<NaType>(b);
  if(a_na && b_na)
    return false;
  if(a_na)
    return false; // NA always goes to the end
  if(b_na)
    return true;

  if(a.index() != b.index()) {
    return desc ? (a.index() > b.index()) : (a.index() < b.index());
  }
  if(auto const* na = std::get_if<NumericType>(&a)) {
    auto const nb = std::get<NumericType>(b);
    return desc ? (*na > nb) : (*na < nb);
  }
  if(auto const* sa = std::get_if<StringType>(&a)) {
    auto const& sb = std::get<StringType>(b);
    return desc ? (*sa > sb) : (*sa < sb);
  }
  if(auto const* ba = std::get_if<BooleanType>(&a)) {
    auto const bb = std::get<BooleanType>(b);
    return desc ? (*ba > bb) : (*ba < bb);
  }
  return false;
}

// fills NA values in a vector using the specified strategy
[[nodiscard]] auto fill_na_vector(
  std::vector<RuntimeValue>& vec,
  std::string_view strategy,
  RuntimeValue const& const_val
) -> Expected<void> {
  if(strategy == "constant") {
    for(auto& v : vec) {
      if(std::holds_alternative<NaType>(v))
        v = const_val;
    }
    return {};
  }

  if(strategy == "ffill") {
    RuntimeValue last = NaType{};
    for(auto& v : vec) {
      if(std::holds_alternative<NaType>(v)) {
        if(!std::holds_alternative<NaType>(last))
          v = last;
      } else {
        last = v;
      }
    }
    return {};
  }

  if(strategy == "bfill") {
    RuntimeValue next = NaType{};
    for(auto it = vec.rbegin(); it != vec.rend(); ++it) {
      if(std::holds_alternative<NaType>(*it)) {
        if(!std::holds_alternative<NaType>(next))
          *it = next;
      } else {
        next = *it;
      }
    }
    return {};
  }

  if(
    strategy == "mean" || strategy == "median" || strategy == "min" ||
    strategy == "max"
  ) {
    std::vector<NumericType> nums;
    for(auto const& v : vec) {
      if(auto const* n = std::get_if<NumericType>(&v))
        nums.push_back(*n);
    }
    if(nums.empty())
      return {}; // non-numeric column or all-NA: leave as-is

    NumericType replacement{0.0};
    if(strategy == "mean") {
      replacement = std::accumulate(nums.begin(), nums.end(), 0.0) /
                    static_cast<NumericType>(nums.size());
    } else if(strategy == "median") {
      std::ranges::sort(nums);
      replacement = sorted_quantile(nums, 0.5);
    } else if(strategy == "min") {
      replacement = *std::ranges::min_element(nums);
    } else if(strategy == "max") {
      replacement = *std::ranges::max_element(nums);
    }

    for(auto& v : vec) {
      if(std::holds_alternative<NaType>(v))
        v = RuntimeValue{replacement};
    }
    return {};
  }

  return make_error(
    ErrorCode::InvalidArgumentValue,
    "unknown fill_na strategy '{}'. Expected 'constant', 'mean', 'median', "
    "'min', 'max', 'ffill', or 'bfill'.",
    strategy
  );
}

// computes an aggregation metric over a group of RuntimeValues
[[nodiscard]] auto compute_agg_metric(
  std::span<RuntimeValue const> vals, std::string_view op
) -> Expected<RuntimeValue> {
  if(op == "count") {
    auto cnt = 0UZ;
    for(auto const& v : vals) {
      if(!std::holds_alternative<NaType>(v))
        ++cnt;
    }
    return RuntimeValue{static_cast<NumericType>(cnt)};
  }

  std::vector<NumericType> nums;
  nums.reserve(vals.size());
  for(auto const& v : vals) {
    if(auto const* n = std::get_if<NumericType>(&v))
      nums.push_back(*n);
  }

  if(nums.empty())
    return RuntimeValue{NaType{}};

  if(op == "sum") {
    return RuntimeValue{std::accumulate(nums.begin(), nums.end(), 0.0)};
  }
  if(op == "mean") {
    return RuntimeValue{std::accumulate(nums.begin(), nums.end(), 0.0) /
                        static_cast<NumericType>(nums.size())};
  }
  if(op == "min") {
    return RuntimeValue{*std::ranges::min_element(nums)};
  }
  if(op == "max") {
    return RuntimeValue{*std::ranges::max_element(nums)};
  }
  if(op == "median") {
    std::ranges::sort(nums);
    return RuntimeValue{sorted_quantile(nums, 0.5)};
  }
  if(op == "var" || op == "sd") {
    if(nums.size() < 2)
      return RuntimeValue{NaType{}};
    NumericType const mean = std::accumulate(nums.begin(), nums.end(), 0.0) /
                             static_cast<NumericType>(nums.size());
    NumericType const sq = std::accumulate(
      nums.begin(), nums.end(), 0.0, [mean](double acc, double x) {
        return acc + (x - mean) * (x - mean);
      }
    );
    NumericType const var = sq / static_cast<NumericType>(nums.size() - 1);
    return RuntimeValue{op == "sd" ? std::sqrt(var) : var};
  }

  return make_error(
    ErrorCode::InvalidArgumentValue,
    "unsupported aggregation op '{}'. Expected 'count', 'mean', 'sum', 'min', "
    "'max', 'median', 'var', or 'sd'.",
    op
  );
}
} // namespace
} // namespace state::builtins::utils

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
            for(auto i = 0UZ; i < idx_vec.size(); ++i) {
              if(
                auto const* b = std::get_if<BooleanType>(&idx_vec[i]); b && *b
              ) {
                res->push(data_vec[i]);
              }
            }
            return RuntimeValue{std::move(res)};
          }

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

        auto df_res = ensure_collected(input_ptr);
        if(!df_res)
          return std::unexpected(std::move(df_res.error()));
        auto const& df = *df_res;

        if(auto const* single_col = std::get_if<StringType>(&cols_val)) {
          auto vec_res = df->get_column(*single_col);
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
          auto select_copy_res = df->select_copy(c_names);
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
                  input_ptr->set(i, to_val);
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
            for(auto const& k_elem : (*multi_key)->get_vec()) {
              if(auto const* k = std::get_if<StringType>(&k_elem)) {
                input_ptr->set(*k, to_val);
              }
            }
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

[[nodiscard]] auto head_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const n_res = get_opt_typed<NumericType>(args, "n", 5.0);
  if(!n_res)
    return std::unexpected(std::move(n_res.error()));

  auto const count = static_cast<std::size_t>(std::max(0.0, *n_res));

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto const& vec = (*arr_ptr)->get_vec();
    auto const take = std::min(count, vec.size());
    auto out = std::make_shared<Array>();
    for(auto i = 0UZ; i < take; ++i)
      out->push(vec[i]);
    return RuntimeValue{std::move(out)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = ensure_collected(*df_ptr);
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto const take = std::min(count, df->get_row_count());
    std::vector<std::size_t> indices(take);
    std::iota(indices.begin(), indices.end(), 0UZ);
    return subset_df_rows(df, indices).transform([](DataFrameType d) {
      return RuntimeValue{std::move(d)};
    });
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto tail_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const n_res = get_opt_typed<NumericType>(args, "n", 5.0);
  if(!n_res)
    return std::unexpected(std::move(n_res.error()));

  auto const count = static_cast<std::size_t>(std::max(0.0, *n_res));

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto const& vec = (*arr_ptr)->get_vec();
    auto const take = std::min(count, vec.size());
    auto const start = vec.size() - take;
    auto out = std::make_shared<Array>();
    for(auto i = start; i < vec.size(); ++i)
      out->push(vec[i]);
    return RuntimeValue{std::move(out)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = ensure_collected(*df_ptr);
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto const rows = df->get_row_count();
    auto const take = std::min(count, rows);
    std::vector<std::size_t> indices(take);
    std::iota(indices.begin(), indices.end(), rows - take);
    return subset_df_rows(df, indices).transform([](DataFrameType d) {
      return RuntimeValue{std::move(d)};
    });
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto slice_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const off_res = get_req_typed<NumericType>(args, "offset");
  if(!off_res)
    return std::unexpected(std::move(off_res.error()));
  auto const len_res = get_req_typed<NumericType>(args, "length");
  if(!len_res)
    return std::unexpected(std::move(len_res.error()));

  if(**off_res < 0.0 || **len_res < 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "'offset' and 'length' must be non-negative."
    );
  }
  auto const offset = static_cast<std::size_t>(**off_res);
  auto const length = static_cast<std::size_t>(**len_res);

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto const& vec = (*arr_ptr)->get_vec();
    auto out = std::make_shared<Array>();
    auto const end = std::min(vec.size(), offset + length);
    for(auto i = std::min(offset, vec.size()); i < end; ++i)
      out->push(vec[i]);
    return RuntimeValue{std::move(out)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = ensure_collected(*df_ptr);
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto const rows = df->get_row_count();
    auto const start = std::min(offset, rows);
    auto const end = std::min(rows, start + length);
    std::vector<std::size_t> indices(end - start);
    std::iota(indices.begin(), indices.end(), start);
    return subset_df_rows(df, indices).transform([](DataFrameType d) {
      return RuntimeValue{std::move(d)};
    });
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto colnames_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));

  auto arr = std::make_shared<Array>();
  for(auto const& name : (**df_res)->get_col_names()) {
    arr->push(RuntimeValue{name});
  }
  return RuntimeValue{std::move(arr)};
}

[[nodiscard]] auto describe_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_raw_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_raw_res)
    return std::unexpected(std::move(df_raw_res.error()));
  auto const df_res = ensure_collected(**df_raw_res);
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));
  auto const& df = *df_res;

  auto const& col_names = df->get_col_names();
  auto const num_cols = col_names.size();

  std::vector<RuntimeValue> c_name, c_count, c_na, c_mean, c_sd, c_min, c_q25,
    c_med, c_q75, c_max;
  c_name.reserve(num_cols);
  c_count.reserve(num_cols);
  c_na.reserve(num_cols);
  c_mean.reserve(num_cols);
  c_sd.reserve(num_cols);
  c_min.reserve(num_cols);
  c_q25.reserve(num_cols);
  c_med.reserve(num_cols);
  c_q75.reserve(num_cols);
  c_max.reserve(num_cols);

  for(auto const& name : col_names) {
    auto col_span_res = df->get_column(name);
    if(!col_span_res)
      return std::unexpected(std::move(col_span_res.error()));
    auto const& col = col_span_res.value();

    auto valid_cnt = 0UZ;
    auto na_cnt = 0UZ;
    std::vector<NumericType> nums;
    nums.reserve(col.size());

    for(auto const& val : col) {
      if(std::holds_alternative<NaType>(val)) {
        ++na_cnt;
      } else {
        ++valid_cnt;
        if(auto const* n = std::get_if<NumericType>(&val))
          nums.push_back(*n);
      }
    }

    c_name.emplace_back(name);
    c_count.emplace_back(static_cast<NumericType>(valid_cnt));
    c_na.emplace_back(static_cast<NumericType>(na_cnt));

    if(nums.empty()) {
      c_mean.emplace_back(NaType{});
      c_sd.emplace_back(NaType{});
      c_min.emplace_back(NaType{});
      c_q25.emplace_back(NaType{});
      c_med.emplace_back(NaType{});
      c_q75.emplace_back(NaType{});
      c_max.emplace_back(NaType{});
    } else {
      std::ranges::sort(nums);
      NumericType const mean = std::accumulate(nums.begin(), nums.end(), 0.0) /
                               static_cast<NumericType>(nums.size());

      RuntimeValue sd_val = NaType{};
      if(nums.size() >= 2) {
        NumericType const sq = std::accumulate(
          nums.begin(), nums.end(), 0.0, [mean](double acc, double x) {
            return acc + (x - mean) * (x - mean);
          }
        );
        sd_val = std::sqrt(sq / static_cast<NumericType>(nums.size() - 1));
      }

      c_mean.emplace_back(mean);
      c_sd.push_back(sd_val);
      c_min.emplace_back(nums.front());
      c_q25.emplace_back(sorted_quantile(nums, 0.25));
      c_med.emplace_back(sorted_quantile(nums, 0.50));
      c_q75.emplace_back(sorted_quantile(nums, 0.75));
      c_max.emplace_back(nums.back());
    }
  }

  auto summary_df = std::make_shared<DataFrame>();
  (void)summary_df->add_column("column", std::move(c_name));
  (void)summary_df->add_column("count", std::move(c_count));
  (void)summary_df->add_column("na_count", std::move(c_na));
  (void)summary_df->add_column("mean", std::move(c_mean));
  (void)summary_df->add_column("sd", std::move(c_sd));
  (void)summary_df->add_column("min", std::move(c_min));
  (void)summary_df->add_column("q25", std::move(c_q25));
  (void)summary_df->add_column("median", std::move(c_med));
  (void)summary_df->add_column("q75", std::move(c_q75));
  (void)summary_df->add_column("max", std::move(c_max));

  return RuntimeValue{std::move(summary_df)};
}

[[nodiscard]] auto fill_na_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  auto const strategy_res =
    get_opt_typed<StringType>(args, "strategy", "constant");
  if(!strategy_res)
    return std::unexpected(std::move(strategy_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  RuntimeValue const_val = NaType{};
  if(auto const it = args.find("value"); it != args.end()) {
    const_val = it->second;
  } else if(*strategy_res == "constant") {
    return make_error(
      ErrorCode::MissingArgument,
      "'value' argument is required when fill_na strategy is 'constant'."
    );
  }

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto target_arr = *inplace_res ? *arr_ptr : (*arr_ptr)->clone();
    if(
      auto res =
        fill_na_vector(target_arr->get_vec_mut(), *strategy_res, const_val);
      !res
    ) {
      return std::unexpected(std::move(res.error()));
    }
    return RuntimeValue{std::move(target_arr)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto target_df = *inplace_res ? *df_ptr : (*df_ptr)->clone();
    for(auto const& col_name : target_df->get_col_names()) {
      auto col_mut_res = target_df->get_column_mut(col_name);
      if(!col_mut_res)
        return std::unexpected(std::move(col_mut_res.error()));
      if(
        auto res = fill_na_vector(**col_mut_res, *strategy_res, const_val); !res
      ) {
        return std::unexpected(std::move(res.error()));
      }
    }
    return RuntimeValue{std::move(target_df)};
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto mutate_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_raw_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_raw_res)
    return std::unexpected(std::move(df_raw_res.error()));
  auto const col_res = get_req_typed<StringType>(args, "col");
  if(!col_res)
    return std::unexpected(std::move(col_res.error()));
  auto const val_res = get_req_arg(args, "value");
  if(!val_res)
    return std::unexpected(std::move(val_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  auto col_df_res = ensure_collected(**df_raw_res);
  if(!col_df_res)
    return std::unexpected(std::move(col_df_res.error()));
  auto target_df = *inplace_res ? *col_df_res : (*col_df_res)->clone();

  auto const& col_name = **col_res;
  auto const& val = **val_res;
  auto const rows = target_df->get_row_count();

  std::vector<RuntimeValue> new_col;
  new_col.reserve(rows);

  if(auto const* arr = std::get_if<ArrayType>(&val)) {
    new_col = (*arr)->get_vec();
  } else if(auto const* fn = std::get_if<LambdaType>(&val)) {
    auto const& col_names = target_df->get_col_names();
    for(auto r = 0UZ; r < rows; ++r) {
      ArgsMap row_args;
      for(auto const& cn : col_names) {
        auto c_span = target_df->get_column(cn);
        if(!c_span)
          return std::unexpected(std::move(c_span.error()));
        row_args[cn] = c_span.value()[r];
      }
      auto call_res = (*fn)->call(row_args);
      if(!call_res)
        return std::unexpected(std::move(call_res.error()));
      new_col.push_back(std::move(*call_res));
    }
  } else {
    // scalar broadcast across all rows
    new_col.assign(rows, val);
  }

  if(
    auto add_res = target_df->add_column(col_name, std::move(new_col)); !add_res
  ) {
    return std::unexpected(std::move(add_res.error()));
  }
  return RuntimeValue{std::move(target_df)};
}

[[nodiscard]] auto rename_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));
  auto const old_res = get_req_typed<StringType>(args, "old_name");
  if(!old_res)
    return std::unexpected(std::move(old_res.error()));
  auto const new_res = get_req_typed<StringType>(args, "new_name");
  if(!new_res)
    return std::unexpected(std::move(new_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  auto target_df = *inplace_res ? **df_res : (**df_res)->clone();
  if(auto res = target_df->rename_column_inplace(**old_res, **new_res); !res) {
    return std::unexpected(std::move(res.error()));
  }
  return RuntimeValue{std::move(target_df)};
}

[[nodiscard]] auto drop_cols_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_res)
    return std::unexpected(std::move(df_res.error()));
  auto const cols_res = get_req_arg(args, "cols");
  if(!cols_res)
    return std::unexpected(std::move(cols_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  auto const& df = **df_res;
  std::unordered_set<std::string> to_drop;

  if(auto const* s = std::get_if<StringType>(*cols_res)) {
    if(!df->has_column(*s)) {
      return make_error(
        ErrorCode::ColumnNotFound, "column '{}' not found.", *s
      );
    }
    to_drop.insert(*s);
  } else if(auto const* arr = std::get_if<ArrayType>(*cols_res)) {
    for(auto const& item : (*arr)->get_vec()) {
      if(auto const* str = std::get_if<StringType>(&item)) {
        if(!df->has_column(*str)) {
          return make_error(
            ErrorCode::ColumnNotFound, "column '{}' not found.", *str
          );
        }
        to_drop.insert(*str);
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

  std::vector<std::string> keep_cols;
  for(auto const& cn : df->get_col_names()) {
    if(!to_drop.contains(cn))
      keep_cols.push_back(cn);
  }

  if(*inplace_res) {
    if(auto res = df->select_inplace(keep_cols); !res)
      return std::unexpected(std::move(res.error()));
    return RuntimeValue{df};
  }
  return df->select_copy(keep_cols).transform([](DataFrameType d) {
    return RuntimeValue{std::move(d)};
  });
}

[[nodiscard]] auto sort_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const desc_res = get_opt_typed<BooleanType>(args, "desc", false);
  if(!desc_res)
    return std::unexpected(std::move(desc_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  bool const desc = *desc_res;
  bool const inplace = *inplace_res;

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto target_arr = inplace ? *arr_ptr : (*arr_ptr)->clone();
    auto& vec = target_arr->get_vec_mut();
    std::ranges::stable_sort(
      vec, [desc](RuntimeValue const& a, RuntimeValue const& b) {
        return compare_values(a, b, desc);
      }
    );
    return RuntimeValue{std::move(target_arr)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto const by_res = get_req_typed<StringType>(args, "by");
    if(!by_res)
      return std::unexpected(std::move(by_res.error()));

    auto col_df_res = ensure_collected(*df_ptr);
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto key_col_res = df->get_column(**by_res);
    if(!key_col_res)
      return std::unexpected(std::move(key_col_res.error()));
    auto const& key_col = key_col_res.value();

    std::vector<std::size_t> indices(df->get_row_count());
    std::iota(indices.begin(), indices.end(), 0UZ);
    std::ranges::stable_sort(indices, [&](std::size_t i, std::size_t j) {
      return compare_values(key_col[i], key_col[j], desc);
    });

    auto sorted_df_res = subset_df_rows(df, indices);
    if(!sorted_df_res)
      return std::unexpected(std::move(sorted_df_res.error()));

    if(inplace) {
      (*df_ptr)->assign_storage_from(**sorted_df_res);
      return RuntimeValue{*df_ptr};
    }
    return RuntimeValue{std::move(*sorted_df_res)};
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto unique_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    std::unordered_set<std::string> seen;
    auto out = std::make_shared<Array>();
    for(auto const& v : (*arr_ptr)->get_vec()) {
      if(seen.insert(serialize_key(v)).second) {
        out->push(v);
      }
    }
    return RuntimeValue{std::move(out)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto const by_res = get_opt_typed<StringType>(args, "by", "");
    if(!by_res)
      return std::unexpected(std::move(by_res.error()));

    auto col_df_res = ensure_collected(*df_ptr);
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    std::vector<std::string> key_cols;
    if(!by_res->empty()) {
      if(!df->has_column(*by_res)) {
        return make_error(
          ErrorCode::ColumnNotFound, "column '{}' not found.", *by_res
        );
      }
      key_cols.push_back(*by_res);
    } else {
      key_cols = df->get_col_names();
    }

    std::unordered_set<std::string> seen;
    std::vector<std::size_t> keep_indices;
    auto const rows = df->get_row_count();

    for(auto r = 0UZ; r < rows; ++r) {
      std::string composite_key;
      for(auto const& cn : key_cols) {
        auto c_span = df->get_column(cn);
        if(!c_span)
          return std::unexpected(std::move(c_span.error()));
        composite_key += serialize_key(c_span.value()[r]);
        composite_key.push_back('\x1F');
      }
      if(seen.insert(std::move(composite_key)).second) {
        keep_indices.push_back(r);
      }
    }

    return subset_df_rows(df, keep_indices).transform([](DataFrameType d) {
      return RuntimeValue{std::move(d)};
    });
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto value_counts_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  std::span<RuntimeValue const> target_span;
  DataFrameType held_df;

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    target_span = (*arr_ptr)->get_vec();
  } else if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto const col_res = get_req_typed<StringType>(args, "col");
    if(!col_res)
      return std::unexpected(std::move(col_res.error()));

    auto col_df_res = ensure_collected(*df_ptr);
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    held_df = *col_df_res;

    auto span_res = held_df->get_column(**col_res);
    if(!span_res)
      return std::unexpected(std::move(span_res.error()));
    target_span = span_res.value();
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
    );
  }

  struct Entry {
    RuntimeValue val;
    std::size_t count = 0UZ;
  };
  std::unordered_map<std::string, std::size_t> key_to_idx;
  std::vector<Entry> entries;

  for(auto const& v : target_span) {
    auto k = serialize_key(v);
    if(auto it = key_to_idx.find(k); it != key_to_idx.end()) {
      entries[it->second].count++;
    } else {
      key_to_idx.emplace(std::move(k), entries.size());
      entries.push_back(Entry{.val = v, .count = 1UZ});
    }
  }

  // sort by count descending
  std::ranges::stable_sort(entries, [](Entry const& a, Entry const& b) {
    return a.count > b.count;
  });

  auto const total = static_cast<NumericType>(target_span.size());
  std::vector<RuntimeValue> col_val, col_cnt, col_ratio;
  col_val.reserve(entries.size());
  col_cnt.reserve(entries.size());
  col_ratio.reserve(entries.size());

  for(auto const& e : entries) {
    col_val.push_back(e.val);
    col_cnt.emplace_back(static_cast<NumericType>(e.count));
    col_ratio.emplace_back(
      total > 0.0 ? static_cast<NumericType>(e.count) / total : 0.0
    );
  }

  auto out_df = std::make_shared<DataFrame>();
  (void)out_df->add_column("value", std::move(col_val));
  (void)out_df->add_column("count", std::move(col_cnt));
  (void)out_df->add_column("ratio", std::move(col_ratio));
  return RuntimeValue{std::move(out_df)};
}

[[nodiscard]] auto agg_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_raw_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_raw_res)
    return std::unexpected(std::move(df_raw_res.error()));
  auto const by_arg_res = get_req_arg(args, "by");
  if(!by_arg_res)
    return std::unexpected(std::move(by_arg_res.error()));
  auto const target_res = get_req_typed<StringType>(args, "target");
  if(!target_res)
    return std::unexpected(std::move(target_res.error()));

  auto col_df_res = ensure_collected(**df_raw_res);
  if(!col_df_res)
    return std::unexpected(std::move(col_df_res.error()));
  auto const& df = *col_df_res;

  // parse 'by' (single string or array of strings)
  std::vector<std::string> group_cols;
  if(auto const* s = std::get_if<StringType>(*by_arg_res)) {
    group_cols.push_back(*s);
  } else if(auto const* arr = std::get_if<ArrayType>(*by_arg_res)) {
    for(auto const& item : (*arr)->get_vec()) {
      if(auto const* str = std::get_if<StringType>(&item))
        group_cols.push_back(*str);
      else
        return make_error(
          ErrorCode::InvalidArgumentType,
          "'by' array must contain only strings."
        );
    }
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "'by' must be a string or array of strings."
    );
  }

  for(auto const& gc : group_cols) {
    if(!df->has_column(gc)) {
      return make_error(
        ErrorCode::ColumnNotFound, "column '{}' not found.", gc
      );
    }
  }

  auto const& target_col_name = **target_res;
  auto target_span_res = df->get_column(target_col_name);
  if(!target_span_res)
    return std::unexpected(std::move(target_span_res.error()));
  auto const& target_span = target_span_res.value();

  // parse 'op' (default "mean", or single string, or array of strings)
  std::vector<std::string> ops;
  if(auto const op_it = args.find("op"); op_it != args.end()) {
    if(auto const* s = std::get_if<StringType>(&op_it->second)) {
      ops.push_back(*s);
    } else if(auto const* arr = std::get_if<ArrayType>(&op_it->second)) {
      for(auto const& item : (*arr)->get_vec()) {
        if(auto const* str = std::get_if<StringType>(&item))
          ops.push_back(*str);
        else
          return make_error(
            ErrorCode::InvalidArgumentType,
            "'op' array must contain only strings."
          );
      }
    } else {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "'op' must be a string or array of strings."
      );
    }
  } else {
    ops.emplace_back("mean");
  }

  struct GroupBucket {
    std::vector<RuntimeValue> keys;
    std::vector<RuntimeValue> values;
  };
  std::unordered_map<std::string, std::size_t> group_map;
  std::vector<GroupBucket> buckets;

  auto const rows = df->get_row_count();
  for(auto r = 0UZ; r < rows; ++r) {
    std::string comp_key;
    std::vector<RuntimeValue> row_keys;
    row_keys.reserve(group_cols.size());

    for(auto const& gc : group_cols) {
      auto c_span = df->get_column(gc);
      if(!c_span)
        return std::unexpected(std::move(c_span.error()));
      auto const& kv = c_span.value()[r];
      comp_key += serialize_key(kv);
      comp_key.push_back('\x1F');
      row_keys.push_back(kv);
    }

    if(auto it = group_map.find(comp_key); it != group_map.end()) {
      buckets[it->second].values.push_back(target_span[r]);
    } else {
      group_map.emplace(std::move(comp_key), buckets.size());
      buckets.push_back(
        GroupBucket{
          .keys = std::move(row_keys),
          .values = {target_span[r]},
        }
      );
    }
  }

  auto out_df = std::make_shared<DataFrame>();
  for(auto k_idx = 0UZ; k_idx < group_cols.size(); ++k_idx) {
    std::vector<RuntimeValue> g_col;
    g_col.reserve(buckets.size());
    for(auto const& b : buckets)
      g_col.push_back(b.keys[k_idx]);
    (void)out_df->add_column(group_cols[k_idx], std::move(g_col));
  }

  for(auto const& op_name : ops) {
    std::vector<RuntimeValue> agg_col;
    agg_col.reserve(buckets.size());
    for(auto const& b : buckets) {
      auto metric_res = compute_agg_metric(b.values, op_name);
      if(!metric_res)
        return std::unexpected(std::move(metric_res.error()));
      agg_col.push_back(std::move(*metric_res));
    }
    std::string const out_col_name =
      std::format("{}_{}", target_col_name, op_name);
    (void)out_df->add_column(out_col_name, std::move(agg_col));
  }

  return RuntimeValue{std::move(out_df)};
}

[[nodiscard]] auto join_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const l_raw_res = get_req_typed<DataFrameType>(args, "left");
  if(!l_raw_res)
    return std::unexpected(std::move(l_raw_res.error()));
  auto const r_raw_res = get_req_typed<DataFrameType>(args, "right");
  if(!r_raw_res)
    return std::unexpected(std::move(r_raw_res.error()));
  auto const on_res = get_req_typed<StringType>(args, "on");
  if(!on_res)
    return std::unexpected(std::move(on_res.error()));
  auto const how_res = get_opt_typed<StringType>(args, "how", "inner");
  if(!how_res)
    return std::unexpected(std::move(how_res.error()));

  auto const& how = *how_res;
  if(how != "inner" && how != "left" && how != "right" && how != "outer") {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "join 'how' must be 'inner', 'left', 'right', or 'outer'."
    );
  }

  auto l_df_res = ensure_collected(**l_raw_res);
  if(!l_df_res)
    return std::unexpected(std::move(l_df_res.error()));
  auto r_df_res = ensure_collected(**r_raw_res);
  if(!r_df_res)
    return std::unexpected(std::move(r_df_res.error()));

  auto const& left_df = *l_df_res;
  auto const& right_df = *r_df_res;
  auto const& on_col = **on_res;

  auto l_key_res = left_df->get_column(on_col);
  if(!l_key_res)
    return std::unexpected(std::move(l_key_res.error()));
  auto r_key_res = right_df->get_column(on_col);
  if(!r_key_res)
    return std::unexpected(std::move(r_key_res.error()));

  auto const& l_keys = l_key_res.value();
  auto const& r_keys = r_key_res.value();

  // build hash index on right_df
  std::unordered_map<std::string, std::vector<std::size_t>> right_index;
  for(auto r = 0UZ; r < r_keys.size(); ++r) {
    if(!std::holds_alternative<NaType>(r_keys[r])) {
      right_index[serialize_key(r_keys[r])].push_back(r);
    }
  }

  constexpr auto NO_MATCH = std::numeric_limits<std::size_t>::max();
  std::vector<std::pair<std::size_t, std::size_t>> row_pairs;
  std::vector<bool> right_matched(r_keys.size(), false);

  for(auto l = 0UZ; l < l_keys.size(); ++l) {
    bool matched{false};
    if(!std::holds_alternative<NaType>(l_keys[l])) {
      if(
        auto it = right_index.find(serialize_key(l_keys[l]));
        it != right_index.end()
      ) {
        matched = true;
        for(auto const r_idx : it->second) {
          row_pairs.emplace_back(l, r_idx);
          right_matched[r_idx] = true;
        }
      }
    }
    if(!matched && (how == "left" || how == "outer")) {
      row_pairs.emplace_back(l, NO_MATCH);
    }
  }

  if(how == "right" || how == "outer") {
    for(auto r = 0UZ; r < r_keys.size(); ++r) {
      if(!right_matched[r]) {
        row_pairs.emplace_back(NO_MATCH, r);
      }
    }
  }

  auto out_df = std::make_shared<DataFrame>();

  // populate left columns
  for(auto const& l_col_name : left_df->get_col_names()) {
    auto l_span = left_df->get_column(l_col_name).value();
    std::vector<RuntimeValue> col_data;
    col_data.reserve(row_pairs.size());

    for(auto const& [l_idx, r_idx] : row_pairs) {
      if(l_idx != NO_MATCH) {
        col_data.push_back(l_span[l_idx]);
      } else if(l_col_name == on_col && r_idx != NO_MATCH) {
        col_data.push_back(r_keys[r_idx]);
      } else {
        col_data.emplace_back(NaType{});
      }
    }
    (void)out_df->add_column(l_col_name, std::move(col_data));
  }

  // populate right columns (excluding 'on' key)
  for(auto const& r_col_name : right_df->get_col_names()) {
    if(r_col_name == on_col)
      continue;
    auto r_span = right_df->get_column(r_col_name).value();
    std::vector<RuntimeValue> col_data;
    col_data.reserve(row_pairs.size());

    for(auto const& [l_idx, r_idx] : row_pairs) {
      if(r_idx != NO_MATCH)
        col_data.push_back(r_span[r_idx]);
      else
        col_data.emplace_back(NaType{});
    }
    std::string out_name =
      left_df->has_column(r_col_name) ? (r_col_name + "_right") : r_col_name;
    (void)out_df->add_column(out_name, std::move(col_data));
  }

  return RuntimeValue{std::move(out_df)};
}

[[nodiscard]] auto bind_rows_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const top_raw_res = get_req_typed<DataFrameType>(args, "top");
  if(!top_raw_res)
    return std::unexpected(std::move(top_raw_res.error()));
  auto const bot_raw_res = get_req_typed<DataFrameType>(args, "bottom");
  if(!bot_raw_res)
    return std::unexpected(std::move(bot_raw_res.error()));

  auto top_res = ensure_collected(**top_raw_res);
  if(!top_res)
    return std::unexpected(std::move(top_res.error()));
  auto bot_res = ensure_collected(**bot_raw_res);
  if(!bot_res)
    return std::unexpected(std::move(bot_res.error()));

  auto const& top_df = *top_res;
  auto const& bot_df = *bot_res;

  if(top_df->get_col_names() != bot_df->get_col_names()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "bind_rows requires both dataframes to have identical column names."
    );
  }

  auto out_df = std::make_shared<DataFrame>();
  for(auto const& cn : top_df->get_col_names()) {
    auto t_span = top_df->get_column(cn).value();
    auto b_span = bot_df->get_column(cn).value();
    std::vector<RuntimeValue> merged;
    merged.reserve(t_span.size() + b_span.size());
    merged.insert(merged.end(), t_span.begin(), t_span.end());
    merged.insert(merged.end(), b_span.begin(), b_span.end());
    (void)out_df->add_column(cn, std::move(merged));
  }

  return RuntimeValue{std::move(out_df)};
}

[[nodiscard]] auto bind_cols_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const l_raw_res = get_req_typed<DataFrameType>(args, "left");
  if(!l_raw_res)
    return std::unexpected(std::move(l_raw_res.error()));
  auto const r_raw_res = get_req_typed<DataFrameType>(args, "right");
  if(!r_raw_res)
    return std::unexpected(std::move(r_raw_res.error()));

  auto l_res = ensure_collected(**l_raw_res);
  if(!l_res)
    return std::unexpected(std::move(l_res.error()));
  auto r_res = ensure_collected(**r_raw_res);
  if(!r_res)
    return std::unexpected(std::move(r_res.error()));

  auto const& l_df = *l_res;
  auto const& r_df = *r_res;

  if(l_df->get_row_count() != r_df->get_row_count()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "bind_cols requires both dataframes to have the same number of rows ({} "
      "vs {}).",
      l_df->get_row_count(),
      r_df->get_row_count()
    );
  }

  auto out_df = l_df->clone();
  for(auto const& cn : r_df->get_col_names()) {
    auto r_span = r_df->get_column(cn).value();
    std::vector<RuntimeValue> col_vec(r_span.begin(), r_span.end());
    std::string out_name = out_df->has_column(cn) ? (cn + "_right") : cn;
    if(
      auto add_res = out_df->add_column(out_name, std::move(col_vec)); !add_res
    )
      return std::unexpected(std::move(add_res.error()));
  }

  return RuntimeValue{std::move(out_df)};
}

[[nodiscard]] auto one_hot_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const df_raw_res = get_req_typed<DataFrameType>(args, "input");
  if(!df_raw_res)
    return std::unexpected(std::move(df_raw_res.error()));
  auto const cols_arg = get_req_arg(args, "cols");
  if(!cols_arg)
    return std::unexpected(std::move(cols_arg.error()));
  auto const drop_first_res =
    get_opt_typed<BooleanType>(args, "drop_first", true);
  if(!drop_first_res)
    return std::unexpected(std::move(drop_first_res.error()));

  auto col_df_res = ensure_collected(**df_raw_res);
  if(!col_df_res)
    return std::unexpected(std::move(col_df_res.error()));
  auto const& df = *col_df_res;

  std::unordered_set<std::string> target_cols;
  if(auto const* s = std::get_if<StringType>(*cols_arg)) {
    if(!df->has_column(*s)) {
      return make_error(
        ErrorCode::ColumnNotFound,
        "column '{}' not found in dataframe for one_hot.",
        *s
      );
    }
    target_cols.insert(*s);
  } else if(auto const* arr = std::get_if<ArrayType>(*cols_arg)) {
    for(auto const& item : (*arr)->get_vec()) {
      auto const* col_s = std::get_if<StringType>(&item);
      if(!col_s) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "one_hot 'cols' array must contain column name strings."
        );
      }
      if(!df->has_column(*col_s)) {
        return make_error(
          ErrorCode::ColumnNotFound,
          "column '{}' not found in dataframe for one_hot.",
          *col_s
        );
      }
      target_cols.insert(*col_s);
    }
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "one_hot 'cols' must be a column name string or array of strings."
    );
  }

  auto out_df = std::make_shared<DataFrame>();
  bool const drop_first = *drop_first_res;

  for(auto const& cn : df->get_col_names()) {
    auto const span = df->get_column(cn).value();
    if(!target_cols.contains(cn)) {
      std::vector<RuntimeValue> copied(span.begin(), span.end());
      if(auto add_res = out_df->add_column(cn, std::move(copied)); !add_res)
        return std::unexpected(std::move(add_res.error()));
      continue;
    }

    std::vector<std::string> categories;
    std::unordered_set<std::string> seen;
    for(auto const& v : span) {
      if(std::holds_alternative<NaType>(v))
        continue;
      std::string key = to_string(v);
      if(seen.insert(key).second)
        categories.push_back(std::move(key));
    }
    std::ranges::sort(categories);

    std::size_t const start_idx =
      (drop_first && categories.size() > 1UZ) ? 1UZ : 0UZ;
    for(std::size_t k = start_idx; k < categories.size(); ++k) {
      std::string const& cat = categories[k];
      std::string const dummy_col_name = std::format("{}_{}", cn, cat);
      std::vector<RuntimeValue> dummy_col(span.size());
      for(std::size_t r = 0UZ; r < span.size(); ++r) {
        if(std::holds_alternative<NaType>(span[r])) {
          dummy_col[r] = RuntimeValue{NaType{}};
        } else {
          dummy_col[r] =
            RuntimeValue{to_string(span[r]) == cat ? 1.0 : 0.0};
        }
      }
      if(
        auto add_res = out_df->add_column(dummy_col_name, std::move(dummy_col));
        !add_res
      )
        return std::unexpected(std::move(add_res.error()));
    }
  }

  return RuntimeValue{std::move(out_df)};
}

} // namespace state::builtins::utils