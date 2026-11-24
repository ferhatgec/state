// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for builtins:cast, builtins:check, and builtins:math.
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

// Verifies numeric(), string(), bool(), na(), array(), and dict() conversions and edge cases.
TEST_CASE("math_cast_check", "CastFunctionsAndConversionErrors") {
  auto const res = eval_body(R"(
    return dict(
      n_from_num  = numeric(42.5),
      n_from_true = numeric(true),
      n_from_fls  = numeric(false),
      n_from_str  = numeric("  -125.75   "),
      s_empty     = string(),
      s_from_num  = string(3.5),
      s_from_bool = string(true),
      s_from_na   = string(na()),
      b_from_num1 = bool(-0.5),
      b_from_num0 = bool(0.0),
      b_from_strt = bool("true"),
      b_from_str1 = bool("1"),
      b_from_strf = bool("false"),
      b_from_na   = bool(na())
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("n_from_num")), 42.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("n_from_true")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("n_from_fls")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("n_from_str")), -125.75, 1e-12);
  EXPECT_EQ(as_str(d->get("s_empty")), "");
  EXPECT_EQ(as_str(d->get("s_from_num")), "3.5");
  EXPECT_EQ(as_str(d->get("s_from_bool")), "true");
  EXPECT_EQ(as_str(d->get("s_from_na")), "na");
  EXPECT_TRUE(as_bool(d->get("b_from_num1")));
  EXPECT_FALSE(as_bool(d->get("b_from_num0")));
  EXPECT_TRUE(as_bool(d->get("b_from_strt")));
  EXPECT_TRUE(as_bool(d->get("b_from_str1")));
  EXPECT_FALSE(as_bool(d->get("b_from_strf")));
  EXPECT_FALSE(as_bool(d->get("b_from_na")));

  // Invalid string conversions must fail with CannotConvertType.
  EXPECT_EQ(eval_expr("numeric(\"\")").error().code(), ErrorCode::CannotConvertType);
  EXPECT_EQ(eval_expr("numeric(\"   \")").error().code(), ErrorCode::CannotConvertType);
  EXPECT_EQ(eval_expr("numeric(\"12abc\")").error().code(), ErrorCode::CannotConvertType);
  EXPECT_EQ(eval_expr("numeric(array(1.0))").error().code(), ErrorCode::CannotConvertType);
  EXPECT_EQ(eval_expr("string(array(1.0))").error().code(), ErrorCode::CannotConvertType);
  EXPECT_EQ(eval_expr("bool(array(1.0))").error().code(), ErrorCode::CannotConvertType);
}

// Verifies is_numeric, is_string, is_bool, is_na, is_array, is_dict, and type_of.
TEST_CASE("math_cast_check", "TypeCheckPredicatesAndTypeOf") {
  auto const res = eval_body(R"(
    let fn_val: func = func(x: numeric) @ numeric { return x; };
    let mat_val: matrix = matrix(rows = 1.0, cols = 1.0);
    let df_val: dataframe = read_csv(file = "synthetic_data.csv");
    return dict(
      chk_num  = is_numeric(3.14) and not is_numeric("3.14"),
      chk_str  = is_string("abc") and not is_string(1.0),
      chk_bool = is_bool(false) and not is_bool(0.0),
      chk_na   = is_na(na()) and not is_na(0.0),
      chk_arr  = is_array(array(1.0)) and not is_array(1.0),
      chk_dict = is_dict(dict(a = 1.0)) and not is_dict(array(1.0)),
      t_num    = type_of(1.0),
      t_str    = type_of("s"),
      t_bool   = type_of(true),
      t_na     = type_of(na()),
      t_arr    = type_of(array()),
      t_dict   = type_of(dict()),
      t_mat    = type_of(mat_val),
      t_df     = type_of(df_val),
      t_func   = type_of(fn_val)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_TRUE(as_bool(d->get("chk_num")));
  EXPECT_TRUE(as_bool(d->get("chk_str")));
  EXPECT_TRUE(as_bool(d->get("chk_bool")));
  EXPECT_TRUE(as_bool(d->get("chk_na")));
  EXPECT_TRUE(as_bool(d->get("chk_arr")));
  EXPECT_TRUE(as_bool(d->get("chk_dict")));
  EXPECT_EQ(as_str(d->get("t_num")), "numeric");
  EXPECT_EQ(as_str(d->get("t_str")), "string");
  EXPECT_EQ(as_str(d->get("t_bool")), "bool");
  EXPECT_EQ(as_str(d->get("t_na")), "na");
  EXPECT_EQ(as_str(d->get("t_arr")), "array");
  EXPECT_EQ(as_str(d->get("t_dict")), "dict");
  EXPECT_EQ(as_str(d->get("t_mat")), "matrix");
  EXPECT_EQ(as_str(d->get("t_df")), "dataframe");
  EXPECT_EQ(as_str(d->get("t_func")), "func");
}

// Verifies all 26 mathematical functions and NaN/Inf -> na() domain safety.
TEST_CASE("math_cast_check", "AllMathFunctionsAndDomainEdgeCases") {
  auto const res = eval_body(R"(
    return dict(
      v_abs    = abs(-15.5),
      v_sqrt   = sqrt(144.0),
      v_cbrt   = cbrt(-27.0),
      v_log10  = log10(1000.0),
      v_log2   = log2(32.0),
      v_ln     = ln(exp(2.5)),
      v_log1p  = log1p(0.0),
      v_exp    = exp(0.0),
      v_exp2   = exp2(4.0),
      v_ceil   = ceil(2.1),
      v_floor  = floor(2.9),
      v_round  = round(2.5),
      v_trunc  = trunc(-2.9),
      v_sin    = sin(0.0),
      v_cos    = cos(0.0),
      v_tan    = tan(0.0),
      v_asin   = asin(1.0),
      v_acos   = acos(1.0),
      v_atan   = atan(1.0),
      v_sinh   = sinh(0.0),
      v_cosh   = cosh(0.0),
      v_tanh   = tanh(0.0),
      v_erf    = erf(0.0),
      v_erfc   = erfc(0.0),
      v_tgamma = tgamma(6.0),
      v_lgamma = lgamma(6.0),
      # Domain errors and NA propagation must yield na()
      bad_sqrt   = is_na(sqrt(-1.0)),
      bad_ln0    = is_na(ln(0.0)),
      bad_ln_neg = is_na(ln(-5.0)),
      bad_asin   = is_na(asin(2.0)),
      bad_acos   = is_na(acos(-2.0)),
      bad_tgamma = is_na(tgamma(0.0)),
      na_prop    = is_na(cos(na()))
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("v_abs")), 15.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_sqrt")), 12.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_cbrt")), -3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_log10")), 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_log2")), 5.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_ln")), 2.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_log1p")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_exp")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_exp2")), 16.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_ceil")), 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_floor")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_round")), 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_trunc")), -2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_sin")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_cos")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_tan")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_asin")), std::numbers::pi / 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_acos")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_atan")), std::numbers::pi / 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_sinh")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_cosh")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_tanh")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_erf")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_erfc")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_tgamma")), 120.0, 1e-10);
  EXPECT_NEAR(as_num(d->get("v_lgamma")), std::lgamma(6.0), 1e-12);

  EXPECT_TRUE(as_bool(d->get("bad_sqrt")));
  EXPECT_TRUE(as_bool(d->get("bad_ln0")));
  EXPECT_TRUE(as_bool(d->get("bad_ln_neg")));
  EXPECT_TRUE(as_bool(d->get("bad_asin")));
  EXPECT_TRUE(as_bool(d->get("bad_acos")));
  EXPECT_TRUE(as_bool(d->get("bad_tgamma")));
  EXPECT_TRUE(as_bool(d->get("na_prop")));
}
