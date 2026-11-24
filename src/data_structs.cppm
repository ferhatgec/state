// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Core>
export module state:data_structs;

import std;
import :types;
import :runtime_value;

using namespace state::runtime_value;

export namespace state::data_structs {
[[nodiscard]] auto to_string(RuntimeValue const& val) -> std::string;
[[nodiscard]] auto clone_value(RuntimeValue const& val) -> RuntimeValue;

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
    auto new_storage = std::make_shared<Storage>();
    new_storage->column_names = data_->column_names;
    new_storage->row_count = data_->row_count;
    for(auto const& [col_name, col_vec] : data_->columns) {
      std::vector<RuntimeValue> cloned_col;
      cloned_col.reserve(col_vec.size());
      for(auto const& elem : col_vec) {
        cloned_col.push_back(clone_value(elem));
      }
      new_storage->columns.emplace(col_name, std::move(cloned_col));
    }
    return std::make_shared<DataFrame>(std::move(new_storage), lazy_filters_);
  }

  auto assign_storage_from(DataFrame const& other) const noexcept -> void {
    *data_ = *other.data_;
  }

  [[nodiscard]] auto add_column(
    std::string const& name, std::vector<RuntimeValue> col
  ) const -> Expected<void> {
    if(!data_->columns.contains(name))
      data_->column_names.push_back(name);
    if(data_->row_count == 0 && data_->columns.size() <= 1) {
      data_->row_count = col.size();
    } else if(data_->row_count != col.size()) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "column length mismatch for '{}'; expected {}, got {}.",
        name,
        data_->row_count,
        col.size()
      );
    }
    data_->columns[name] = std::move(col);
    return {};
  }

  [[nodiscard]] auto rename_column_inplace(
    std::string const& old_name, std::string const& new_name
  ) const -> Expected<void> {
    auto it = data_->columns.find(old_name);
    if(it == data_->columns.end()) {
      return make_error(
        ErrorCode::ColumnNotFound, "column '{}' not found.", old_name
      );
    }
    if(old_name == new_name)
      return {};
    if(data_->columns.contains(new_name)) {
      return make_error(
        ErrorCode::InvalidArgumentValue, "column '{}' already exists.", new_name
      );
    }
    auto node = data_->columns.extract(it);
    node.key() = new_name;
    data_->columns.insert(std::move(node));

    for(auto& col : data_->column_names) {
      if(col == old_name) {
        col = new_name;
        break;
      }
    }
    return {};
  }

  // creates a new lazy filter and a DataFrame which points to same memory.
  [[nodiscard]] auto lazy_filter(std::shared_ptr<Callable> lambda) const
    -> std::shared_ptr<DataFrame> {
    auto new_filters = lazy_filters_;
    new_filters.push_back(std::move(lambda));
    return std::make_shared<DataFrame>(data_, std::move(new_filters));
  }

  [[nodiscard]] auto select_copy(std::vector<std::string> const& cols) const
    -> Expected<std::shared_ptr<DataFrame>> {
    auto new_data = std::make_shared<Storage>();
    new_data->row_count = data_->row_count;

    for(auto const& c : cols) {
      if(!has_column(c)) {
        return make_error(
          ErrorCode::ColumnNotFound, "select error: column '{}' not found.", c
        );
      }
      new_data->column_names.push_back(c);
      new_data->columns[c] = data_->columns[c];
    }
    return std::make_shared<DataFrame>(new_data, lazy_filters_);
  }

  [[nodiscard]] auto select_inplace(std::vector<std::string> const& cols) const
    -> Expected<void> {
    std::unordered_set const columns_to_keep(cols.begin(), cols.end());

    for(auto const& c : cols) {
      if(!has_column(c)) {
        return make_error(
          ErrorCode::ColumnNotFound, "select error: column '{}' not found.", c
        );
      }
    }
    for(
      auto it = data_->column_names.begin(); it != data_->column_names.end();
    ) {
      if(!columns_to_keep.contains(*it)) {
        data_->columns.erase(*it);
        it = data_->column_names.erase(it);
      } else {
        ++it;
      }
    }
    data_->column_names = cols;
    return {};
  }

  [[nodiscard]] auto mean(std::string_view col_name) const
    -> Expected<NumericType> {
    if(!has_column(col_name)) {
      return make_error(
        ErrorCode::ColumnNotFound, "column '{}' not found.", col_name
      );
    }

    if(!has_collected()) {
      return make_error(
        ErrorCode::UncollectedDataFrame,
        "cannot call mean({}) on dataframe because it has uncollected filters.",
        col_name
      );
    }

    NumericType sum{0.0};
    auto valid_count = 0UZ;

    auto column = get_column(col_name);
    if(!column.has_value()) {
      return std::unexpected(std::move(column.error()));
    }

    for(auto const& val : column.value()) {
      if(auto const* const d = std::get_if<NumericType>(&val)) {
        sum += *d;
        valid_count++;
      }
    }
    return valid_count == 0 ? 0.0 : sum / static_cast<NumericType>(valid_count);
  }

  [[nodiscard]] auto collect() const -> Expected<std::shared_ptr<DataFrame>> {
    if(lazy_filters_.empty())
      return std::make_shared<DataFrame>(*this);
    auto new_data = std::make_shared<Storage>();
    new_data->column_names = data_->column_names;
    for(auto const& name : data_->column_names)
      new_data->columns[name] = {};

    for(auto i = 0UZ; i < data_->row_count; ++i) {
      bool keep_row{true};
      ArgsMap row_args;
      for(auto const& name : data_->column_names)
        row_args[name] = data_->columns[name][i];

      for(auto const& filter_fn : lazy_filters_) {
        auto res = filter_fn->call(row_args);
        if(!res.has_value()) {
          return std::unexpected(std::move(res.error()));
        }
        auto const* b = std::get_if<BooleanType>(&res.value());
        if(!b) {
          return make_error(
            ErrorCode::TypeMismatch,
            "filter lambda '{}' must return a bool.",
            filter_fn->name()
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
    -> Expected<std::span<RuntimeValue const>> {
    if(
      auto const it = data_->columns.find(col_name); it != data_->columns.end()
    ) {
      return it->second;
    }
    return make_error(
      ErrorCode::ColumnNotFound, "cannot find column '{}'.", col_name
    );
  }

  [[nodiscard]] auto get_column_mut(std::string_view col_name) const
    -> Expected<std::vector<RuntimeValue>*> {
    if(auto it = data_->columns.find(col_name); it != data_->columns.end()) {
      return &it->second;
    }
    return make_error(
      ErrorCode::ColumnNotFound, "cannot find column '{}'.", col_name
    );
  }

  [[nodiscard]] auto has_collected() const noexcept -> bool {
    return lazy_filters_.empty();
  }

  [[nodiscard]] auto has_column(std::string_view col_name) const -> bool {
    return data_->columns.contains(col_name);
  }

  [[nodiscard]] auto get_row_count() const -> std::size_t {
    return data_->row_count;
  }
  [[nodiscard]] auto get_col_count() const -> std::size_t {
    return data_->column_names.size();
  }
  [[nodiscard]] auto get_col_names() const -> std::vector<StringType> const& {
    return data_->column_names;
  }

  [[nodiscard]] auto to_string() const -> std::string {
    std::string res;
    res.reserve((data_->row_count * data_->column_names.size() * 15) + 100);
    auto out = std::back_inserter(res);

    std::format_to(
      out,
      "\nDataFrame ({} rows, {} columns):\n",
      data_->row_count,
      data_->column_names.size()
    );

    if(data_->row_count == 0 && data_->column_names.empty())
      return res;

    std::format_to(out, "  {:<5} ", "INDEX");
    for(auto const& name : data_->column_names) {
      std::format_to(out, "{:<15} ", name);
    }
    std::format_to(out, "\n");

    for(auto i = 0UZ; i < data_->row_count; ++i) {
      std::format_to(out, "  {:<5} ", i);
      for(auto const& name : data_->column_names) {
        std::format_to(
          out,
          "{:<15} ",
          state::data_structs::to_string(data_->columns.at(name)[i])
        );
      }
      std::format_to(out, "\n");
    }

    return res;
  }

  auto print() const -> void { std::println("{}", to_string()); }

  auto drop_na_inplace(bool drop_if_any = true) const -> void {
    if(data_->column_names.empty())
      return;

    auto write_idx = 0UZ;
    auto const col_count = data_->column_names.size();

    for(auto read_idx = 0UZ; read_idx < data_->row_count; ++read_idx) {
      auto na_count = 0UZ;

      for(auto const& name : data_->column_names) {
        if(std::holds_alternative<NaType>(data_->columns.at(name)[read_idx])) {
          na_count++;
          if(drop_if_any)
            break;
        }
      }
      bool keep_row{true};
      if(drop_if_any && na_count > 0)
        keep_row = false;
      if(!drop_if_any && na_count == col_count)
        keep_row = false;

      if(keep_row) {
        if(write_idx != read_idx) {
          for(auto const& name : data_->column_names) {
            data_->columns.at(name)[write_idx] =
              std::move(data_->columns.at(name)[read_idx]);
          }
        }
        write_idx++;
      }
    }
    for(auto const& name : data_->column_names) {
      data_->columns.at(name).resize(write_idx);
    }
    data_->row_count = write_idx;
  }

  [[nodiscard]] auto drop_na_copy(bool drop_if_any = true) const
    -> std::shared_ptr<DataFrame> {
    auto new_data = std::make_shared<Storage>();
    new_data->column_names = data_->column_names;
    for(auto const& name : data_->column_names)
      new_data->columns[name] = {};

    auto const col_count = data_->column_names.size();

    for(auto i = 0UZ; i < data_->row_count; ++i) {
      auto na_count = 0UZ;
      for(auto const& name : data_->column_names) {
        if(std::holds_alternative<NaType>(data_->columns.at(name)[i])) {
          na_count++;
          if(drop_if_any)
            break;
        }
      }

      bool keep_row{true};
      if(drop_if_any && na_count > 0)
        keep_row = false;
      if(!drop_if_any && na_count == col_count && col_count > 0)
        keep_row = false;

      if(keep_row) {
        for(auto const& name : data_->column_names)
          new_data->columns.at(name).push_back(data_->columns.at(name)[i]);
        new_data->row_count++;
      }
    }
    return std::make_shared<DataFrame>(new_data, lazy_filters_);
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
    auto res = std::make_shared<Dict>();
    for(auto const& [k, v] : data_) {
      res->set(k, clone_value(v));
    }
    return res;
  }

  auto set(std::string const& key, RuntimeValue val) -> void {
    data_[key] = std::move(val);
  }

  [[nodiscard]] auto get(std::string const& key) const -> RuntimeValue {
    if(auto const it = data_.find(key); it != data_.end())
      return it->second;
    return NaType{};
  }

  [[nodiscard]] auto size() const -> std::size_t { return data_.size(); }
  [[nodiscard]] auto get_map() const -> auto const& { return data_; }

  [[nodiscard]] auto to_string() const -> std::string {
    std::string res;
    res.reserve(data_.size() * 30);
    auto out = std::back_inserter(res);

    std::format_to(out, "Dict ({} keys):\n", data_.size());
    for(auto const& [k, v] : data_) {
      std::format_to(
        out, "  \"{}\": {}\n", k, state::data_structs::to_string(v)
      );
    }

    if(!res.empty() && res.back() == '\n')
      res.pop_back();
    return res;
  }

  [[nodiscard]] auto operator[](std::string const& col_name) -> RuntimeValue& {
    return data_[col_name];
  }

  [[nodiscard]] auto operator[](std::string const& col_name) const
    -> Expected<std::reference_wrapper<RuntimeValue const>> {
    if(auto const it = data_.find(col_name); it != data_.end())
      return it->second;
    return make_error(
      ErrorCode::ColumnNotFound, "dict has no key '{}'!", col_name
    );
  }

  auto print() const -> void { std::println("{}", to_string()); }
};

class Array {
  std::vector<RuntimeValue> elements_;

 public:
  Array() = default;
  explicit Array(std::vector<RuntimeValue> elems)
      : elements_{std::move(elems)} {}

  [[nodiscard]] auto clone() const -> std::shared_ptr<Array> {
    std::vector<RuntimeValue> cloned;
    cloned.reserve(elements_.size());
    for(auto const& elem : elements_) {
      cloned.push_back(clone_value(elem));
    }
    return std::make_shared<Array>(std::move(cloned));
  }

  auto push(RuntimeValue val) -> void { elements_.push_back(std::move(val)); }

  [[nodiscard]] auto get_vec() const noexcept
    -> std::vector<RuntimeValue> const& {
    return elements_;
  }

  [[nodiscard]] auto get_vec_mut() noexcept -> std::vector<RuntimeValue>& {
    return elements_;
  }

  [[nodiscard]] auto get(std::size_t index) const -> RuntimeValue {
    return index < elements_.size() ? elements_[index] : NaType{};
  }

  auto set(std::size_t index, RuntimeValue val) -> void {
    if(index >= elements_.size()) {
      elements_.resize(index + 1, NaType{});
    }
    elements_[index] = std::move(val);
  }

  [[nodiscard]] auto to_string() const -> std::string {
    std::string res;
    res.reserve((elements_.size() * 10) + 4);

    auto out = std::back_inserter(res);
    std::format_to(out, "[ ");

    for(auto const& e : elements_) {
      std::format_to(out, "{} ", state::data_structs::to_string(e));
    }

    std::format_to(out, "]");
    return res;
  }

  auto print() const -> void { std::println("{}", to_string()); }

  auto drop_na_inplace() -> void {
    auto it = std::ranges::remove_if(elements_, [](RuntimeValue const& val) {
                return std::holds_alternative<NaType>(val);
              }).begin();
    elements_.erase(it, elements_.end());
  }

  [[nodiscard]] auto drop_na_copy() const -> std::shared_ptr<Array> {
    auto res = std::make_shared<Array>();
    for(auto const& e : elements_) {
      if(!std::holds_alternative<NaType>(e)) {
        res->push(e);
      }
    }
    return res;
  }
};

[[nodiscard]] auto to_string(RuntimeValue const& val) -> std::string {
  return std::visit(
    []<typename T0>(T0&& arg) -> std::string {
      using T = std::decay_t<T0>;
      if constexpr(std::is_same_v<T, NaType>) {
        return "na";
      } else if constexpr(std::is_same_v<T, NumericType>) {
        return std::format("{:g}", arg);
      } else if constexpr(std::is_same_v<T, StringType>) {
        return arg;
      } else if constexpr(std::is_same_v<T, BooleanType>) {
        return arg ? "true" : "false";
      } else if constexpr(std::is_same_v<T, MatrixType>) {
        std::string res;
        res.reserve((arg->size() * 12) + (arg->rows() * 4) + 2);
        auto out = std::back_inserter(res);

        std::format_to(out, "\n");
        for(long r = 0; r < arg->rows(); ++r) {
          std::format_to(out, "  ");
          for(long c = 0; c < arg->cols(); ++c) {
            std::format_to(out, "{:>10g} ", (*arg)(r, c));
          }
          std::format_to(out, "\n");
        }
        return res;
      } else if constexpr(
        std::is_same_v<T, ArrayType> || std::is_same_v<T, DictType> ||
        std::is_same_v<T, DataFrameType>
      ) {
        return arg->to_string();
      } else if constexpr(std::is_same_v<T, LambdaType>) {
        return std::format("<func: {}>", arg->name());
      } else {
        return "[Object]";
      }
    },
    val
  );
}

[[nodiscard]] auto clone_value(RuntimeValue const& val) -> RuntimeValue {
  return std::visit(
    []<typename T0>(T0 const& v) -> RuntimeValue {
      using T = std::decay_t<T0>;
      if constexpr(
        std::is_same_v<T, DataFrameType> || std::is_same_v<T, DictType> ||
        std::is_same_v<T, ArrayType>
      ) {
        return v ? RuntimeValue{v->clone()} : RuntimeValue{v};
      } else if constexpr(std::is_same_v<T, MatrixType>) {
        return v ? RuntimeValue{std::make_shared<Eigen::MatrixXd>(*v)}
                 : RuntimeValue{v};
      } else {
        return RuntimeValue{v};
      }
    },
    val
  );
}
} // namespace state::data_structs
