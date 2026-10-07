// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module state:data_structs;

import std;
import :types;
import :runtime_value;

using namespace state::runtime_value;

namespace state::data_structs::detail {
auto mean(DataFrame const* df, std::string const& col_name) -> NumericType;
} // namespace state::data_structs::detail

export namespace state::data_structs {
[[nodiscard]] auto to_string(RuntimeValue const& val) -> std::string {
  return std::visit(
    []<typename T0>(T0&& arg) -> std::string {
      using T = std::decay_t<T0>;
      if constexpr(std::is_same_v<T, NaType>)
        return "na";
      else if constexpr(std::is_same_v<T, NumericType>)
        return std::format("{:g}", arg);
      else if constexpr(std::is_same_v<T, StringType>)
        return arg;
      else if constexpr(std::is_same_v<T, BooleanType>)
        return arg ? "true" : "false";
      else
        return "[Object]";
    },
    val
  );
}

class DataFrame {
  struct Storage {
    std::vector<std::string> column_names;
    // clang-format off
    std::unordered_map<
      std::string,
      std::vector<RuntimeValue>,
      StringHash,
      std::equal_to<>
    > columns;
    // clang-format on
    std::size_t row_count{0UZ};
  };

  std::shared_ptr<Storage> data_;
  std::vector<std::shared_ptr<Callable>> lazy_filters_;

 public:
  DataFrame() : data_(std::make_shared<Storage>()) {}
  DataFrame(
    std::shared_ptr<Storage> d, std::vector<std::shared_ptr<Callable>> filters
  )
      : data_(std::move(d)), lazy_filters_(std::move(filters)) {}

  [[nodiscard]] auto clone() const -> std::shared_ptr<DataFrame> {
    return std::make_shared<DataFrame>(*this);
  }

  auto add_column(std::string const& name, std::vector<RuntimeValue> col)
    -> void {
    if(!data_->columns.contains(name))
      data_->column_names.push_back(name);
    if(data_->row_count == 0)
      data_->row_count = col.size();
    else if(data_->row_count != col.size())
      throw std::runtime_error("column length mismatch.");
    data_->columns[name] = std::move(col);
  }

  // creates a new lazy filter and a DataFrame which points to same memory.
  [[nodiscard]] auto lazy_filter(std::shared_ptr<Callable> lambda) const
    -> std::shared_ptr<DataFrame> {
    auto new_filters = lazy_filters_;
    new_filters.push_back(std::move(lambda));
    return std::make_shared<DataFrame>(data_, new_filters);
  }

  [[nodiscard]] auto select_columns(std::vector<std::string> const& cols) const
    -> std::shared_ptr<DataFrame> {
    auto new_data = std::make_shared<Storage>();
    new_data->row_count = data_->row_count;
    for(auto const& c : cols) {
      if(!data_->columns.contains(c))
        throw std::runtime_error(std::format("column '{}' not found", c));
      new_data->column_names.push_back(c);
      new_data->columns[c] = data_->columns[c];
    }
    return std::make_shared<DataFrame>(new_data, lazy_filters_);
  }

  [[nodiscard]] auto mean(std::string_view col_name) const -> NumericType {
    if(!has_column(col_name))
      throw std::runtime_error(std::format("column '{}' not found", col_name));

    if(!has_collected())
      throw std::runtime_error(
        std::format(
          "cannot call mean({}) on dataframe because it has not collected the "
          "filters applied on.",
          col_name
        )
      );

    NumericType sum{0.0};
    auto valid_count{0UZ};

    for(auto const& val : get_column(col_name)) {
      if(auto const* const d = std::get_if<NumericType>(&val)) {
        sum += *d;
        valid_count++;
      }
    }
    return valid_count == 0 ? 0.0 : sum / static_cast<NumericType>(valid_count);
  }

  [[nodiscard]] auto collect() const -> std::shared_ptr<DataFrame> {
    if(lazy_filters_.empty())
      return std::make_shared<DataFrame>(*this);
    auto new_data = std::make_shared<Storage>();
    new_data->column_names = data_->column_names;
    for(auto const& name : data_->column_names)
      new_data->columns[name] = {};

    for(size_t i = 0; i < data_->row_count; ++i) {
      auto keep_row{true};
      ArgsMap row_args;
      for(auto const& name : data_->column_names)
        row_args[name] = data_->columns[name][i];

      for(auto const& filter_fn : lazy_filters_) {
        RuntimeValue const res = filter_fn->call(row_args);
        auto const* b = std::get_if<BooleanType>(&res);

        if(!b) {
          throw std::runtime_error(
            std::format(
              "filter lambda '{}' must return a bool!", filter_fn->name()
            )
          );
        }

        if(!(*b)) {
          keep_row = false;
          break;
        }
      }
      if(keep_row) {
        for(auto const& name : data_->column_names)
          new_data->columns[name].push_back(row_args[name]);
        new_data->row_count++;
      }
    }
    return std::make_shared<DataFrame>(
      new_data, std::vector<std::shared_ptr<Callable>>{}
    );
  }

  [[nodiscard]] auto get_column(std::string_view col_name) const
    -> std::vector<RuntimeValue> const& {
    if(
      auto const it = data_->columns.find(col_name); it != data_->columns.end()
    ) {
      return it->second;
    }
    // FIXME: just added for a workaround, will be fixed later.
    throw std::runtime_error(std::format("cannot find column '{}'", col_name));
  }

  [[nodiscard]] auto has_collected() const noexcept -> bool {
    return lazy_filters_.empty();
  }

  [[nodiscard]] auto has_column(std::string_view col_name) const -> bool {
    return std::ranges::contains(data_->column_names, col_name);
  }

  auto print() const -> void {
    std::println(
      "\nDataFrame ({} rows, {} columns):",
      data_->row_count,
      data_->column_names.size()
    );
    if(data_->row_count == 0)
      return;
    std::print("  {:<5} ", "INDEX");
    for(auto const& name : data_->column_names)
      std::print("{:<15} ", name);
    std::println("");
    for(auto i = 0UZ; i < data_->row_count; ++i) {
      std::print("  {:<5} ", i);
      for(auto const& name : data_->column_names)
        std::print("{:<15} ", to_string(data_->columns.at(name)[i]));
      std::println("");
    }
    std::println("");
  }
};

class Dict {
  // clang-format off
  std::unordered_map<
    std::string,
    RuntimeValue,
    StringHash,
    std::equal_to<>
  > data_;
  // clang-format on
 public:
  [[nodiscard]] auto clone() const -> std::shared_ptr<Dict> {
    return std::make_shared<Dict>(*this);
  }

  auto set(std::string const& key, RuntimeValue val) -> void {
    data_[key] = std::move(val);
  }

  [[nodiscard]] auto get(std::string const& key) const -> RuntimeValue {
    return data_.contains(key) ? data_.at(key) : NaType{};
  }

  auto print() const -> void {
    std::println("Dict ({} keys):", data_.size());
    for(auto const& [k, v] : data_) {
      std::println("  \"{}\": {}", k, to_string(v));
    }
  }

  [[nodiscard]] auto operator[](std::string const& col_name) -> RuntimeValue& {
    return data_[col_name];
  }

  [[nodiscard]] auto operator[](std::string const& col_name) const
    -> RuntimeValue const& {
    if(auto const it = data_.find(col_name); it != data_.end())
      return it->second;
    throw std::runtime_error(std::format("dict has no column {}!", col_name));
  }
};

class Array {
  std::vector<RuntimeValue> elements_;

 public:
  [[nodiscard]] auto clone() const -> std::shared_ptr<Array> {
    return std::make_shared<Array>(*this);
  }

  auto push(RuntimeValue val) -> void { elements_.push_back(std::move(val)); }

  [[nodiscard]] auto get_vec() const noexcept
    -> std::vector<RuntimeValue> const& {
    return elements_;
  }

  [[nodiscard]] auto get(size_t index) const -> RuntimeValue {
    return index < elements_.size() ? elements_[index] : NaType{};
  }

  auto print() const -> void {
    std::print("Array [ ");
    for(auto const& e : elements_)
      std::print("{} ", to_string(e));
    std::println("]");
  }
};
} // namespace state::data_structs