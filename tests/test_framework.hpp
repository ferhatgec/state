// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Lightweight C++23 unit-test framework and execution helpers for statE.
#pragma once

namespace state::test {

struct Failure : std::exception {
  std::string message;
  explicit Failure(std::string msg) : message{std::move(msg)} {}
  [[nodiscard]] auto what() const noexcept -> char const* override {
    return message.c_str();
  }
};

struct TestCase {
  std::string_view suite;
  std::string_view name;
  void (*fn)();
};

inline auto assertion_counter() noexcept -> std::size_t& {
  static std::size_t count = 0UZ;
  return count;
}

inline auto registry() -> std::vector<TestCase>& {
  static std::vector<TestCase> cases;
  return cases;
}

struct Registrar {
  Registrar(std::string_view suite, std::string_view name, void (*fn)()) {
    registry().push_back(TestCase{suite, name, fn});
  }
};

inline auto last_error() -> std::string& {
  static std::string err;
  return err;
}

// Executes a full statE program through Tokenizer -> Parser -> SemanticValidator
// -> Interpreter and returns the pipeline variable `out_var` (default "Out").
[[nodiscard]] inline auto run_program(
  std::string_view code, std::string_view out_var = "Out"
) -> state::runtime_value::Expected<state::runtime_value::RuntimeValue> {
  using namespace state;
  using namespace state::runtime_value;

  tokenizer::Tokenizer lex{code};
  parser::Parser par{lex};
  auto const ast = par.parse_program();
  if(par.has_errors()) {
    last_error() = std::format(
      "ParseError at {}:{}: {}",
      par.errors().front().line(),
      par.errors().front().column(),
      par.errors().front().message()
    );
    return std::unexpected(par.errors().front());
  }

  validator::SemanticValidator sem{};
  if(auto val_res = sem.validate(ast, code); !val_res) {
    last_error() = std::format(
      "SemanticError at {}:{}: {}",
      val_res.error().front().line(),
      val_res.error().front().column(),
      val_res.error().front().message()
    );
    return std::unexpected(val_res.error().front());
  }

  interpreter::Interpreter interp{code};
  if(auto exec_res = interp.execute(ast); !exec_res) {
    last_error() = std::format(
      "RuntimeError at {}:{}: {}",
      exec_res.error().line(),
      exec_res.error().column(),
      exec_res.error().message()
    );
    return std::unexpected(std::move(exec_res.error()));
  }

  last_error().clear();
  if(auto const* val = interp.get_pipeline_var(out_var)) {
    return *val;
  }
  return RuntimeValue{NaType{}};
}

// Executes a program directly in the Interpreter without SemanticValidator
// (used to test runtime-only error paths that SemanticValidator would catch
// statically).
[[nodiscard]] inline auto run_program_unvalidated(
  std::string_view code, std::string_view out_var = "Out"
) -> state::runtime_value::Expected<state::runtime_value::RuntimeValue> {
  using namespace state;
  using namespace state::runtime_value;

  tokenizer::Tokenizer lex{code};
  parser::Parser par{lex};
  auto const ast = par.parse_program();
  if(par.has_errors()) {
    last_error() = std::string{par.errors().front().message()};
    return std::unexpected(par.errors().front());
  }

  interpreter::Interpreter interp{code};
  if(auto exec_res = interp.execute(ast); !exec_res) {
    last_error() = std::string{exec_res.error().message()};
    return std::unexpected(std::move(exec_res.error()));
  }

  last_error().clear();
  if(auto const* val = interp.get_pipeline_var(out_var)) {
    return *val;
  }
  return RuntimeValue{NaType{}};
}

// Wraps statement body inside a single state + pipeline and returns the result.
[[nodiscard]] inline auto eval_body(std::string_view body_stmts)
  -> state::runtime_value::Expected<state::runtime_value::RuntimeValue> {
  std::string const full = std::format(
    "state EvalState(seed_in: bool) @ any {{\n{}\n}};\n"
    "pipeline EvalPipe {{\n  Out <- true -> EvalState -> Return;\n}};\n",
    body_stmts
  );
  return run_program(full, "Out");
}

// Wraps a single expression inside a state + pipeline and returns its value.
[[nodiscard]] inline auto eval_expr(std::string_view expr_str)
  -> state::runtime_value::Expected<state::runtime_value::RuntimeValue> {
  return eval_body(std::format("return {};", expr_str));
}

// Runs Tokenizer -> Parser -> SemanticValidator and returns all semantic errors.
[[nodiscard]] inline auto validate_only(std::string_view code)
  -> std::vector<state::runtime_value::SemanticError> {
  using namespace state;
  tokenizer::Tokenizer lex{code};
  parser::Parser par{lex};
  auto const ast = par.parse_program();
  validator::SemanticValidator sem{};
  if(auto res = sem.validate(ast, code); !res) {
    return {res.error().begin(), res.error().end()};
  }
  return {};
}

// Safe RuntimeValue extractors for concise test assertions.
[[nodiscard]] inline auto is_na_val(
  state::runtime_value::RuntimeValue const& v
) noexcept -> bool {
  return std::holds_alternative<state::NaType>(v);
}

[[nodiscard]] inline auto as_num(state::runtime_value::RuntimeValue const& v)
  -> double {
  if(auto const* p = std::get_if<state::NumericType>(&v))
    return *p;
  throw Failure{std::format(
    "Expected NumericType, got '{}'", state::data_structs::to_string(v)
  )};
}

[[nodiscard]] inline auto as_bool(state::runtime_value::RuntimeValue const& v)
  -> bool {
  if(auto const* p = std::get_if<state::BooleanType>(&v))
    return *p;
  throw Failure{std::format(
    "Expected BooleanType, got '{}'", state::data_structs::to_string(v)
  )};
}

[[nodiscard]] inline auto as_str(state::runtime_value::RuntimeValue const& v)
  -> std::string {
  if(auto const* p = std::get_if<state::StringType>(&v))
    return *p;
  throw Failure{std::format(
    "Expected StringType, got '{}'", state::data_structs::to_string(v)
  )};
}

[[nodiscard]] inline auto as_arr(state::runtime_value::RuntimeValue const& v)
  -> state::ArrayType {
  if(auto const* p = std::get_if<state::ArrayType>(&v))
    return *p;
  throw Failure{"Expected ArrayType"};
}

[[nodiscard]] inline auto as_dict(state::runtime_value::RuntimeValue const& v)
  -> state::DictType {
  if(auto const* p = std::get_if<state::DictType>(&v))
    return *p;
  throw Failure{"Expected DictType"};
}

[[nodiscard]] inline auto as_mat(state::runtime_value::RuntimeValue const& v)
  -> state::MatrixType {
  if(auto const* p = std::get_if<state::MatrixType>(&v))
    return *p;
  throw Failure{"Expected MatrixType"};
}

[[nodiscard]] inline auto as_df(state::runtime_value::RuntimeValue const& v)
  -> state::DataFrameType {
  if(auto const* p = std::get_if<state::DataFrameType>(&v))
    return *p;
  throw Failure{"Expected DataFrameType"};
}

// RAII temporary file guard that deletes the file on scope exit (even on exception).
struct ScopedTempFile {
  std::string path;
  explicit ScopedTempFile(std::string p) : path{std::move(p)} {}
  ScopedTempFile(ScopedTempFile const&) = delete;
  auto operator=(ScopedTempFile const&) -> ScopedTempFile& = delete;
  ~ScopedTempFile() noexcept {
    std::error_code ec{};
    std::filesystem::remove(path, ec);
  }
};

template <typename T>
[[nodiscard]] auto debug_value_str(T const& val) -> std::string {
  if constexpr(std::formattable<T, char>) {
    return std::format("{}", val);
  } else if constexpr(std::is_enum_v<T>) {
    return std::format("{}", std::to_underlying(val));
  } else {
    return "<unformattable>";
  }
}

} // namespace state::test

#define STATE_CONCAT_INNER(a, b) a##b
#define STATE_CONCAT(a, b) STATE_CONCAT_INNER(a, b)

#define TEST_CASE(suite_name, test_name)                                      \
  static void STATE_CONCAT(test_fn_, __LINE__)();                             \
  static ::state::test::Registrar STATE_CONCAT(reg_, __LINE__)(               \
    suite_name, test_name, &STATE_CONCAT(test_fn_, __LINE__)                  \
  );                                                                          \
  static void STATE_CONCAT(test_fn_, __LINE__)()

#define EXPECT_TRUE(cond)                                                     \
  do {                                                                        \
    ++::state::test::assertion_counter();                                     \
    if(!(cond)) {                                                             \
      throw ::state::test::Failure(std::format(                               \
        "[{}:{}] EXPECT_TRUE({}) failed ({})",                                \
        __FILE__,                                                             \
        __LINE__,                                                             \
        #cond,                                                                \
        ::state::test::last_error()                                           \
      ));                                                                     \
    }                                                                         \
  } while(false)

#define EXPECT_FALSE(cond)                                                    \
  do {                                                                        \
    ++::state::test::assertion_counter();                                     \
    if(cond) {                                                                \
      throw ::state::test::Failure(                                           \
        std::format("[{}:{}] EXPECT_FALSE({}) failed", __FILE__, __LINE__, #cond) \
      );                                                                      \
    }                                                                         \
  } while(false)

#define EXPECT_EQ(lhs, rhs)                                                   \
  do {                                                                        \
    ++::state::test::assertion_counter();                                     \
    auto const l_val_ = (lhs);                                                \
    auto const r_val_ = (rhs);                                                \
    if(!(l_val_ == r_val_)) {                                                 \
      throw ::state::test::Failure(std::format(                               \
        "[{}:{}] EXPECT_EQ({}, {}) failed: {} vs {}",                         \
        __FILE__,                                                             \
        __LINE__,                                                             \
        #lhs,                                                                 \
        #rhs,                                                                 \
        ::state::test::debug_value_str(l_val_),                               \
        ::state::test::debug_value_str(r_val_)                                \
      ));                                                                     \
    }                                                                         \
  } while(false)

#define EXPECT_NEAR(lhs, rhs, tol)                                            \
  do {                                                                        \
    ++::state::test::assertion_counter();                                     \
    auto const l_num_ = static_cast<double>(lhs);                             \
    auto const r_num_ = static_cast<double>(rhs);                             \
    auto const tol_num_ = static_cast<double>(tol);                           \
    if(std::isnan(l_num_) || std::isnan(r_num_) ||                            \
       std::abs(l_num_ - r_num_) > tol_num_) {                                \
      throw ::state::test::Failure(std::format(                               \
        "[{}:{}] EXPECT_NEAR({}, {}, {}) failed: {} vs {}",                   \
        __FILE__,                                                             \
        __LINE__,                                                             \
        #lhs,                                                                 \
        #rhs,                                                                 \
        #tol,                                                                 \
        l_num_,                                                               \
        r_num_                                                                \
      ));                                                                     \
    }                                                                         \
  } while(false)

#define EXPECT_STR_CONTAINS(haystack, needle)                                 \
  do {                                                                        \
    ++::state::test::assertion_counter();                                     \
    std::string const h_str_{haystack};                                       \
    std::string const n_str_{needle};                                         \
    if(!h_str_.contains(n_str_)) {                                            \
      throw ::state::test::Failure(std::format(                               \
        "[{}:{}] Expected '{}' to contain '{}'", __FILE__, __LINE__, h_str_, n_str_ \
      ));                                                                     \
    }                                                                         \
  } while(false)
