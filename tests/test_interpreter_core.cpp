// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for Interpreter runtime execution, Kleene logic, broadcasting,
// closures, recursion, mutable default cloning, and Error diagnostics.
#include <Eigen/Dense>
import std;
import token_type;
import tokenizer;
import type_flag;
import state;
import parser;
import unparser;
import pretty_printer;
import semantic_validator;
import builtins;
import interpreter;

#include "test_framework.hpp"

using namespace state;
using namespace state::runtime_value;
using namespace state::test;

// Verifies arithmetic, right-associative power, division/modulo by zero -> na, and string ops.
TEST_CASE("interpreter", "ArithmeticDivisionByZeroAndStrings") {
  auto const res = eval_body(R"(
    let p: numeric = 2.0 ** 3.0 ** 2.0;
    let m: numeric = 17.5 % 5.0;
    let d_zero: numeric|na = 10.0 / 0.0;
    let m_zero: numeric|na = 10.0 % 0.0;
    let s_cat: string = "stat" + "E";
    let s_lt: bool = "alpha" < "beta";
    let s_ge: bool = "zeta" >= "beta";
    return dict(
      p = p,
      m = m,
      d_zero = is_na(d_zero),
      m_zero = is_na(m_zero),
      s_cat = s_cat,
      s_lt = s_lt,
      s_ge = s_ge
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("p")), 512.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("m")), 2.5, 1e-12);
  EXPECT_TRUE(as_bool(d->get("d_zero")));
  EXPECT_TRUE(as_bool(d->get("m_zero")));
  EXPECT_EQ(as_str(d->get("s_cat")), "statE");
  EXPECT_TRUE(as_bool(d->get("s_lt")));
  EXPECT_TRUE(as_bool(d->get("s_ge")));
}

// Verifies Kleene three-valued logic with NA and NA propagation across operators.
TEST_CASE("interpreter", "KleeneThreeValuedLogicAndNaPropagation") {
  auto const res = eval_body(R"(
    let n: na = na();
    let f_and_na: bool|na = false and n;
    let n_and_f: bool|na  = n and false;
    let t_and_na: bool|na = true and n;
    let t_or_na: bool|na  = true or n;
    let n_or_t: bool|na   = n or true;
    let f_or_na: bool|na  = false or n;
    let not_na: bool|na   = not n;
    let neg_na: numeric|na = -n;
    let add_na: numeric|na = 42.0 + n;
    let eq_na: bool|na     = ("abc" == n);
    return dict(
      f_and_na = f_and_na,
      n_and_f  = n_and_f,
      t_and_na = is_na(t_and_na),
      t_or_na  = t_or_na,
      n_or_t   = n_or_t,
      f_or_na  = is_na(f_or_na),
      not_na   = is_na(not_na),
      neg_na   = is_na(neg_na),
      add_na   = is_na(add_na),
      eq_na    = is_na(eq_na)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_FALSE(as_bool(d->get("f_and_na")));
  EXPECT_FALSE(as_bool(d->get("n_and_f")));
  EXPECT_TRUE(as_bool(d->get("t_and_na")));
  EXPECT_TRUE(as_bool(d->get("t_or_na")));
  EXPECT_TRUE(as_bool(d->get("n_or_t")));
  EXPECT_TRUE(as_bool(d->get("f_or_na")));
  EXPECT_TRUE(as_bool(d->get("not_na")));
  EXPECT_TRUE(as_bool(d->get("neg_na")));
  EXPECT_TRUE(as_bool(d->get("add_na")));
  EXPECT_TRUE(as_bool(d->get("eq_na")));
}

// Verifies vector (array) and matrix element-wise broadcasting and dimension mismatch errors.
TEST_CASE("interpreter", "ArrayAndMatrixBroadcasting") {
  auto const res = eval_body(R"(
    let a: array = array(1.0, 2.0, 3.0);
    let b: array = array(10.0, 20.0, 30.0);
    let c: array = -(a * 2.0 + b / 10.0);
    let mask: array = not (a >= 2.0);

    let M1: matrix = matrix(input = array(1.0, 2.0, 3.0, 4.0), rows = 2.0, cols = 2.0);
    let M2: matrix = (M1 * 2.0 + 1.0) - M1;
    let m_eq: bool = (M2 == (M1 + 1.0));
    return dict(c = c, mask = mask, m_eq = m_eq, m00 = get(M2, r = 0.0, c = 0.0));
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  auto const& c_arr = as_arr(d->get("c"))->get_vec();
  EXPECT_EQ(c_arr.size(), 3UZ);
  EXPECT_NEAR(as_num(c_arr[0]), -3.0, 1e-12);
  EXPECT_NEAR(as_num(c_arr[1]), -6.0, 1e-12);
  EXPECT_NEAR(as_num(c_arr[2]), -9.0, 1e-12);

  auto const& m_arr = as_arr(d->get("mask"))->get_vec();
  EXPECT_TRUE(as_bool(m_arr[0]));
  EXPECT_FALSE(as_bool(m_arr[1]));
  EXPECT_FALSE(as_bool(m_arr[2]));

  EXPECT_TRUE(as_bool(d->get("m_eq")));
  EXPECT_NEAR(as_num(d->get("m00")), 2.0, 1e-12);

  // Dimension mismatch on array + array of different lengths.
  auto const bad_arr = eval_expr("array(1.0, 2.0) + array(1.0, 2.0, 3.0)");
  EXPECT_FALSE(bad_arr.has_value());
  EXPECT_EQ(bad_arr.error().code(), ErrorCode::DimensionMismatch);

  // Dimension mismatch on matrix + matrix of different shapes.
  auto const bad_mat = eval_expr(
    "matrix(rows = 2.0, cols = 2.0) + matrix(rows = 2.0, cols = 3.0)"
  );
  EXPECT_FALSE(bad_mat.has_value());
  EXPECT_EQ(bad_mat.error().code(), ErrorCode::DimensionMismatch);
}

// Verifies closures, recursion, out-of-order default parameters, and deep-cloning of mutable defaults.
TEST_CASE("interpreter", "ClosuresRecursionAndMutableDefaultCloning") {
  std::string_view const code = R"(
    func Fact(n: numeric) @ numeric {
      return if_else(
        condition = n <= 1.0,
        true_fn   = func() @ numeric { return 1.0; },
        false_fn  = func() @ numeric { return n * Fact(n - 1.0); }
      );
    };

    # Mutable default array must be cloned on each call so mutations do not leak across calls.
    func MutateDefault(val: numeric, buf: array = array(10.0, 20.0)) @ array {
      set(input = buf, indices = 0.0, to = val);
      return buf;
    };

    # Out-of-order default parameters.
    func ScaleShift(a: numeric = 2.0, x: numeric, b: numeric = 5.0) @ numeric {
      return a * x + b;
    };

    state RunCore(start: numeric) @ dict {
      let factor: numeric = 3.0;
      let closure_fn: func = func(v: numeric) @ numeric {
        return (v + start) * factor;
      };

      let call1: array = MutateDefault(999.0);
      let call2: array = MutateDefault(111.0);

      # Verify call1[0] remained 999.0 after call2 mutated its own default copy.
      return dict(
        fact5   = Fact(5.0),
        clos    = closure_fn(7.0),
        ss      = ScaleShift(x = 10.0),
        c1_0    = get(call1, indices = 0.0),
        c2_0    = get(call2, indices = 0.0)
      );
    };

    pipeline CorePipe {
      Step1 <- 10.0 -> RunCore;
      Out   <- Step1 -> Return;
    };
  )";

  auto const res = run_program(code, "Out");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("fact5")), 120.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("clos")), 51.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("ss")), 25.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("c1_0")), 999.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("c2_0")), 111.0, 1e-12);
}

// Verifies Error formatting, source snippet extraction, and clean_cpp_func_name.
TEST_CASE("interpreter", "ErrorDiagnosticsAndCleanCppFuncName") {
  static_assert(
    clean_cpp_func_name(
      "class std::expected<struct state::runtime_value::RuntimeValue,class "
      "state::runtime_value::Error> __cdecl "
      "state::builtins::io::read_csv_fn(const class std::unordered_map<...> &)"
    ) == "read_csv"
  );

  // Trigger a runtime type mismatch on an 'any'-typed expression assigned to a 'numeric' variable.
  std::string_view const bad_runtime = R"(
    state FailState(x: numeric) @ numeric {
      let d: dict = dict(a = "not_a_num");
      let bad_num: numeric = get(d, keys = "a");
      return bad_num;
    };
    pipeline P {
      Out <- 1.0 -> FailState -> Return;
    };
  )";

  auto const res = run_program(bad_runtime, "Out");
  EXPECT_FALSE(res.has_value());
  EXPECT_EQ(res.error().code(), ErrorCode::TypeMismatch);
  EXPECT_EQ(res.error().line(), 4U);
  std::string const formatted = res.error().format();
  EXPECT_STR_CONTAINS(formatted, "[E010: TypeMismatch] at line 4");
  EXPECT_STR_CONTAINS(formatted, "let bad_num: numeric = get(d, keys = \"a\");");
  EXPECT_STR_CONTAINS(formatted, "^~~~~~~");
}

// Verifies recursive deep cloning of nested mutable default parameters and runtime-only error paths.
TEST_CASE("interpreter", "NestedDefaultDeepCloneAndUnvalidatedRuntimeErrors") {
  // 1. Nested array in default parameter (`array(array(10.0, 20.0))`) is recursively deep-cloned.
  std::string_view const nested_code = R"(
    func MutateNested(new_val: numeric, outer: array = array(array(10.0, 20.0))) @ numeric {
      let inner: array = get(outer, indices = 0.0);
      let prev: numeric = get(inner, indices = 0.0);
      set(inner, indices = 0.0, value = new_val);
      return prev;
    };

    state S(x: numeric) @ dict {
      let p1: numeric = MutateNested(999.0);
      let p2: numeric = MutateNested(888.0);
      return dict(p1 = p1, p2 = p2);
    };

    pipeline P { Out <- 1.0 -> S -> Return; };
  )";

  auto const nested_res = run_program(nested_code, "Out");
  EXPECT_TRUE(nested_res.has_value());
  auto const& d = as_dict(*nested_res);
  EXPECT_NEAR(as_num(d->get("p1")), 10.0, 1e-12);
  // Because inner array was deep-cloned, the second call still sees 10.0 as the original default!
  EXPECT_NEAR(as_num(d->get("p2")), 10.0, 1e-12);

  // 2. Runtime-only error paths via run_program_unvalidated (bypassing static validator):
  // Calling a non-callable variable at runtime -> ErrorCode::NotInvocable.
  {
    auto const err = run_program_unvalidated(R"(
      state S(x: numeric) @ numeric {
        let not_fn: numeric = 42.0;
        return not_fn(1.0);
      };
      pipeline P { Out <- 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(err.has_value());
    EXPECT_EQ(err.error().code(), ErrorCode::NotInvocable);
  }

  // Calling a dynamic 'func' variable with a missing required argument -> ErrorCode::MissingArgument.
  {
    auto const err = run_program_unvalidated(R"(
      state S(x: numeric) @ numeric {
        let dyn_fn: func = func(a: numeric, b: numeric) @ numeric { return a + b; };
        return dyn_fn(1.0);
      };
      pipeline P { Out <- 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(err.has_value());
    EXPECT_EQ(err.error().code(), ErrorCode::MissingArgument);
  }
}

// Verifies every built-in function has help documentation, default representations,
// and fuzzy "Did you mean" suggestions for misspelled names.
TEST_CASE("interpreter", "BuiltinDocsCoverageAndSuggestions") {
  auto const& reg = builtins::Registry::instance();
  for(auto const name : builtin_functions::builtin_func_kws) {
    auto const it = reg.find(name);
    EXPECT_TRUE(it != reg.end());
    auto const* doc = reg.doc(name);
    EXPECT_TRUE(doc != nullptr);
    EXPECT_FALSE(doc->summary.empty());
    for(auto const& spec : it->second->param_specs()) {
      if(spec.has_default) {
        EXPECT_FALSE(spec.default_value.empty());
      }
    }
  }

  auto const s1 = reg.suggest("ttest");
  EXPECT_FALSE(s1.empty());
  EXPECT_EQ(s1[0], "t_test");

  auto const s2 = reg.suggest("plotscatter");
  EXPECT_FALSE(s2.empty());
  EXPECT_EQ(s2[0], "plot_scatter");

  auto const s3 = reg.suggest("norm_test");
  EXPECT_FALSE(s3.empty());
  EXPECT_EQ(s3[0], "normality_test");

  auto const s4 = reg.suggest("zzz_nonexistent_999");
  EXPECT_TRUE(s4.empty());
}
