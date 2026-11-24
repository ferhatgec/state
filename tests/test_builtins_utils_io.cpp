// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for builtins:utils (containers, DataFrame relational/manipulation ops)
// and builtins:io (read_csv / write_csv).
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

// Verifies get(), set(), copy(), len(), seq(), map(), and for_each() across all container types.
TEST_CASE("utils_io", "GetSetCopyLenSeqMapForEach") {
  auto const res = eval_body(R"(
    # 1. Array indexing, boolean mask indexing, and out-of-bounds expansion
    let arr: array = array(10.0, 20.0, 30.0, 40.0);
    let sub_idx: array = get(arr, indices = array(3.0, 0.0));
    let sub_msk: array = get(arr, indices = arr > 20.0);
    let oob_get: any   = get(arr, indices = 99.0);
    set(input = arr, indices = arr <= 20.0, to = -1.0);
    set(input = arr, indices = 5.0, to = 99.0);

    # 2. Deep copy independence
    let arr_copy: array = copy(arr);
    set(input = arr_copy, indices = 0.0, to = 777.0);

    # 3. Dict get/set (single & multi-key)
    let d: dict = dict(a = 1.0, b = 2.0);
    set(input = d, keys = array("b", "c"), to = array(20.0, 30.0));
    let d_vals: array = get(d, keys = array("a", "b", "c", "missing"));

    # 4. String character get/set
    let s: string = "hello";
    let s_mod: string = set(input = s, indices = 0.0, to = "H");
    let s_sub: string = get(input = s_mod, indices = array(0.0, 1.0, 2.0));

    # 5. seq, map, for_each
    let sq_asc: array  = seq(1.0, end = 5.0, step = 2.0);
    let sq_desc: array = seq(5.0, end = 1.0, step = -2.0);
    let mapped: array  = map(sq_asc, fn = func(x: numeric) @ numeric { return x * 10.0; });
    for_each(sq_asc, fn = func(x: numeric) @ na { return; });

    return dict(
      sub_idx  = sub_idx,
      sub_msk  = sub_msk,
      oob_na   = is_na(oob_get),
      arr_len  = len(arr),
      arr_4_na = is_na(get(arr, indices = 4.0)),
      arr_5    = get(arr, indices = 5.0),
      orig_0   = get(arr, indices = 0.0),
      copy_0   = get(arr_copy, indices = 0.0),
      d_vals   = d_vals,
      s_sub    = s_sub,
      sq_desc  = sq_desc,
      mapped   = mapped
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);

  auto const& sub_idx = as_arr(d->get("sub_idx"))->get_vec();
  EXPECT_NEAR(as_num(sub_idx[0]), 40.0, 1e-12);
  EXPECT_NEAR(as_num(sub_idx[1]), 10.0, 1e-12);

  auto const& sub_msk = as_arr(d->get("sub_msk"))->get_vec();
  EXPECT_EQ(sub_msk.size(), 2UZ);
  EXPECT_NEAR(as_num(sub_msk[0]), 30.0, 1e-12);
  EXPECT_NEAR(as_num(sub_msk[1]), 40.0, 1e-12);

  EXPECT_TRUE(as_bool(d->get("oob_na")));
  EXPECT_NEAR(as_num(d->get("arr_len")), 6.0, 1e-12);
  EXPECT_TRUE(as_bool(d->get("arr_4_na")));
  EXPECT_NEAR(as_num(d->get("arr_5")), 99.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("orig_0")), -1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("copy_0")), 777.0, 1e-12);

  auto const& d_vals = as_arr(d->get("d_vals"))->get_vec();
  EXPECT_NEAR(as_num(d_vals[0]), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d_vals[1]), 20.0, 1e-12);
  EXPECT_NEAR(as_num(d_vals[2]), 30.0, 1e-12);
  EXPECT_TRUE(is_na_val(d_vals[3]));

  EXPECT_EQ(as_str(d->get("s_sub")), "Hel");

  auto const& sq_desc = as_arr(d->get("sq_desc"))->get_vec();
  EXPECT_EQ(sq_desc.size(), 3UZ);
  EXPECT_NEAR(as_num(sq_desc[0]), 5.0, 1e-12);
  EXPECT_NEAR(as_num(sq_desc[2]), 1.0, 1e-12);

  auto const& mapped = as_arr(d->get("mapped"))->get_vec();
  EXPECT_NEAR(as_num(mapped[0]), 10.0, 1e-12);
  EXPECT_NEAR(as_num(mapped[1]), 30.0, 1e-12);
  EXPECT_NEAR(as_num(mapped[2]), 50.0, 1e-12);

  // seq() edge cases: step = 0 fails; opposite sign step returns empty array.
  auto const seq_zero = eval_expr("seq(1.0, end = 5.0, step = 0.0)");
  EXPECT_FALSE(seq_zero.has_value());
  EXPECT_EQ(seq_zero.error().code(), ErrorCode::InvalidArgumentValue);

  auto const seq_empty = eval_expr("seq(1.0, end = 5.0, step = -1.0)");
  EXPECT_TRUE(seq_empty.has_value());
  EXPECT_EQ(as_arr(*seq_empty)->get_vec().size(), 0UZ);
}

// Verifies DataFrame lazy filter + collect, fill_na strategies, select, mutate, rename, drop_cols, sort, unique.
TEST_CASE("utils_io", "DataFrameManipulationAndFillNaStrategies") {
  auto const res = eval_body(R"(
    # Construct a custom DataFrame from scratch via read_csv + slice + mutate
    let base_df: dataframe = head(read_csv(file = "synthetic_data.csv"), n = 5.0);
    let df1: dataframe = select(base_df, cols = "TV_Budget");
    let df2: dataframe = mutate(
      df1,
      col   = "Val",
      value = array(10.0, na(), 30.0, na(), 50.0)
    );

    # Test fill_na strategies: constant, mean, median, min, max, ffill, bfill
    let f_const: array = fill_na(array(1.0, na(), 3.0), value = 99.0, strategy = "constant");
    let f_mean: array  = fill_na(array(10.0, na(), 20.0), strategy = "mean");
    let f_med: array   = fill_na(array(10.0, na(), 20.0, 90.0), strategy = "median");
    let f_min: array   = fill_na(array(10.0, na(), 20.0), strategy = "min");
    let f_max: array   = fill_na(array(10.0, na(), 20.0), strategy = "max");
    let f_ffill: array = fill_na(array(na(), 5.0, na(), na(), 8.0), strategy = "ffill");
    let f_bfill: array = fill_na(array(na(), 5.0, na(), 8.0, na()), strategy = "bfill");

    # Lazy filter + collect, sort with NA last, unique, value_counts
    let lazy_df: dataframe = filter(
      df2,
      fn = func(Val: numeric|na) @ bool {
        return if_else(
          condition = is_na(Val),
          true_fn   = func() @ bool { return false; },
          false_fn  = func() @ bool { return Val >= 20.0; }
        );
      }
    );
    let col_df: dataframe = collect(lazy_df);

    let sorted_arr: array = sort(array(30.0, na(), 10.0, 20.0), desc = false);
    let uniq_arr: array   = unique(array(1.0, 2.0, 1.0, 3.0, 2.0));
    let vc_df: dataframe  = value_counts(array("A", "B", "A", "A", "B"));

    # rename, drop_cols, tail, slice, describe
    let ren_df: dataframe  = rename(col_df, old_name = "Val", new_name = "Score");
    let drp_df: dataframe  = drop_cols(ren_df, cols = "TV_Budget");
    let desc_df: dataframe = describe(col_df);

    return dict(
      fc_1      = get(f_const, indices = 1.0),
      fmean_1   = get(f_mean, indices = 1.0),
      fmed_1    = get(f_med, indices = 1.0),
      fmin_1    = get(f_min, indices = 1.0),
      fmax_1    = get(f_max, indices = 1.0),
      ffill_0   = is_na(get(f_ffill, indices = 0.0)),
      ffill_2   = get(f_ffill, indices = 2.0),
      bfill_0   = get(f_bfill, indices = 0.0),
      bfill_4   = is_na(get(f_bfill, indices = 4.0)),
      col_rows  = nrow(col_df),
      sort_0    = get(sorted_arr, indices = 0.0),
      sort_last = is_na(get(sorted_arr, indices = 3.0)),
      uniq_len  = len(uniq_arr),
      vc_rows   = nrow(vc_df),
      drp_cols  = colnames(drp_df),
      desc_rows = nrow(desc_df)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("fc_1")), 99.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("fmean_1")), 15.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("fmed_1")), 20.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("fmin_1")), 10.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("fmax_1")), 20.0, 1e-12);
  EXPECT_TRUE(as_bool(d->get("ffill_0")));
  EXPECT_NEAR(as_num(d->get("ffill_2")), 5.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("bfill_0")), 5.0, 1e-12);
  EXPECT_TRUE(as_bool(d->get("bfill_4")));
  EXPECT_NEAR(as_num(d->get("col_rows")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("sort_0")), 10.0, 1e-12);
  EXPECT_TRUE(as_bool(d->get("sort_last")));
  EXPECT_NEAR(as_num(d->get("uniq_len")), 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("vc_rows")), 2.0, 1e-12);
  EXPECT_EQ(as_arr(d->get("drp_cols"))->get_vec().size(), 1UZ);
  EXPECT_EQ(as_str(as_arr(d->get("drp_cols"))->get_vec()[0]), "Score");
  EXPECT_NEAR(as_num(d->get("desc_rows")), 2.0, 1e-12);
}

// Verifies DataFrame relational operations: agg, join (inner/left/right/outer), bind_rows, bind_cols, one_hot.
TEST_CASE("utils_io", "DataFrameAggJoinBindAndOneHot") {
  auto const res = eval_body(R"(
    let raw: dataframe = head(read_csv(file = "synthetic_data.csv"), n = 4.0);
    let base: dataframe = select(raw, cols = "TV_Budget");
    let df_left: dataframe = mutate(
      mutate(base, col = "Key", value = array("K1", "K2", "K1", "K3")),
      col = "Score",
      value = array(10.0, 20.0, 30.0, 40.0)
    );
    let df_left_clean: dataframe = drop_cols(df_left, cols = "TV_Budget");

    # Group aggregation with multiple operations
    let agg_df: dataframe = agg(
      df_left_clean,
      by     = "Key",
      target = "Score",
      op     = array("count", "sum", "mean", "min", "max", "median")
    );

    # Build right DataFrame for joins
    let raw2: dataframe = head(raw, n = 2.0);
    let df_right: dataframe = drop_cols(
      mutate(
        mutate(select(raw2, cols = "TV_Budget"), col = "Key", value = array("K1", "K4")),
        col = "Bonus",
        value = array(100.0, 400.0)
      ),
      cols = "TV_Budget"
    );

    let j_inner: dataframe = join(left = df_left_clean, right = df_right, on = "Key", how = "inner");
    let j_left: dataframe  = join(left = df_left_clean, right = df_right, on = "Key", how = "left");
    let j_right: dataframe = join(left = df_left_clean, right = df_right, on = "Key", how = "right");
    let j_outer: dataframe = join(left = df_left_clean, right = df_right, on = "Key", how = "outer");

    # bind_rows, bind_cols, and one_hot (drop_first = true and false)
    let bound_r: dataframe = bind_rows(top = df_right, bottom = df_right);
    let bound_c: dataframe = bind_cols(
      left  = select(df_right, cols = "Key"),
      right = select(df_right, cols = "Bonus")
    );
    let oh_drop: dataframe = one_hot(df_left_clean, cols = "Key", drop_first = true);
    let oh_full: dataframe = one_hot(df_left_clean, cols = "Key", drop_first = false);

    return dict(
      agg_rows   = nrow(agg_df),
      agg_sums   = get(agg_df, cols = "Score_sum"),
      in_rows    = nrow(j_inner),
      lf_rows    = nrow(j_left),
      rt_rows    = nrow(j_right),
      ou_rows    = nrow(j_outer),
      br_rows    = nrow(bound_r),
      bc_cols    = ncol(bound_c),
      oh_d_cols  = ncol(oh_drop),
      oh_f_cols  = ncol(oh_full)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("agg_rows")), 3.0, 1e-12);
  auto const& sums = as_arr(d->get("agg_sums"))->get_vec();
  EXPECT_NEAR(as_num(sums[0]), 40.0, 1e-12); // K1: 10 + 30 = 40
  EXPECT_NEAR(as_num(sums[1]), 20.0, 1e-12); // K2: 20
  EXPECT_NEAR(as_num(sums[2]), 40.0, 1e-12); // K3: 40

  EXPECT_NEAR(as_num(d->get("in_rows")), 2.0, 1e-12); // Two K1 rows match
  EXPECT_NEAR(as_num(d->get("lf_rows")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("rt_rows")), 3.0, 1e-12); // Two K1 rows + one K4 row
  EXPECT_NEAR(as_num(d->get("ou_rows")), 5.0, 1e-12); // 4 left rows + 1 unmatched K4 row
  EXPECT_NEAR(as_num(d->get("br_rows")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("bc_cols")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("oh_d_cols")), 3.0, 1e-12); // Score + 2 dummy cols
  EXPECT_NEAR(as_num(d->get("oh_f_cols")), 4.0, 1e-12); // Score + 3 dummy cols
}

// Verifies CSV I/O round-trip (DataFrame with NA and quoted commas, Matrix CSV export, IoError).
TEST_CASE("utils_io", "CsvReadWriteRoundTripAndMatrixExport") {
  state::test::ScopedTempFile const tmp_df{"unit_test_roundtrip.csv"};
  state::test::ScopedTempFile const tmp_mat{"unit_test_mat.csv"};

  auto const res = eval_body(R"(
    let base: dataframe = select(head(read_csv(file = "synthetic_data.csv"), n = 3.0), cols = "TV_Budget");
    let df_out: dataframe = mutate(
      mutate(base, col = "Note", value = array("hello, world", "normal", na())),
      col = "Num",
      value = array(1.5, na(), 3.5)
    );
    let ok_df: bool = write_csv(df_out, file = "unit_test_roundtrip.csv");
    let df_in: dataframe = read_csv(file = "unit_test_roundtrip.csv");

    let M: matrix = matrix(input = array(1.0, 2.0, 3.0, 4.0), rows = 2.0, cols = 2.0);
    let ok_mat: bool = write_csv(M, file = "unit_test_mat.csv");
    let mat_df: dataframe = read_csv(file = "unit_test_mat.csv");

    return dict(
      ok_df   = ok_df,
      ok_mat  = ok_mat,
      rows    = nrow(df_in),
      notes   = get(df_in, cols = "Note"),
      nums    = get(df_in, cols = "Num"),
      m_rows  = nrow(mat_df),
      m_cols  = ncol(mat_df)
    );
  )");

  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_TRUE(as_bool(d->get("ok_df")));
  EXPECT_TRUE(as_bool(d->get("ok_mat")));
  EXPECT_NEAR(as_num(d->get("rows")), 3.0, 1e-12);

  auto const& notes = as_arr(d->get("notes"))->get_vec();
  EXPECT_EQ(as_str(notes[0]), "hello, world");
  EXPECT_EQ(as_str(notes[1]), "normal");
  EXPECT_TRUE(is_na_val(notes[2]));

  auto const& nums = as_arr(d->get("nums"))->get_vec();
  EXPECT_NEAR(as_num(nums[0]), 1.5, 1e-12);
  EXPECT_TRUE(is_na_val(nums[1]));
  EXPECT_NEAR(as_num(nums[2]), 3.5, 1e-12);

  EXPECT_NEAR(as_num(d->get("m_rows")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("m_cols")), 2.0, 1e-12);

  // Non-existent file must return IoError.
  auto const bad_io = eval_expr("read_csv(file = \"non_existent_file_12345.csv\")");
  EXPECT_FALSE(bad_io.has_value());
  EXPECT_EQ(bad_io.error().code(), ErrorCode::IoError);
}

// Verifies DataFrame fill_na, row-wise mutate with func, deep copy of nested containers, and map/for_each errors.
TEST_CASE("utils_io", "DataFrameFillNaLambdaMutateDeepCopyAndHOFErrors") {
  auto const res = eval_body(R"(
    let base: dataframe = select(head(read_csv(file = "synthetic_data.csv"), n = 3.0), cols = "TV_Budget");
    let df_na: dataframe = mutate(base, col = "V", value = array(10.0, na(), 30.0));
    let df_filled: dataframe = fill_na(df_na, strategy = "mean");
    let df_mut_fn: dataframe = mutate(
      df_filled,
      col   = "V2",
      value = func(V: numeric) @ numeric { return V * 2.0; }
    );

    # Deep copy of nested containers (Array containing Dict)
    let orig_nested: array = array(dict(k = 10.0));
    let copy_nested: array = copy(orig_nested);
    let inner_copy: dict   = get(copy_nested, indices = 0.0);
    set(inner_copy, keys = "k", value = 99.0);
    let inner_orig: dict   = get(orig_nested, indices = 0.0);

    return dict(
      v_1    = get(get(df_filled, cols = "V"), indices = 1.0),
      v2_1   = get(get(df_mut_fn, cols = "V2"), indices = 1.0),
      orig_k = get(inner_orig, keys = "k"),
      copy_k = get(inner_copy, keys = "k")
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("v_1")), 20.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v2_1")), 40.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("orig_k")), 10.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("copy_k")), 99.0, 1e-12);

  // map() with inconsistent return types across elements fails at runtime.
  auto const bad_map = eval_body(R"(
    return map(
      array(1.0, 2.0),
      fn = func(x: numeric) @ any {
        return if_else(
          condition = x > 1.5,
          true_fn   = func() @ string { return "str"; },
          false_fn  = func() @ numeric { return 10.0; }
        );
      }
    );
  )");
  EXPECT_FALSE(bad_map.has_value());
  EXPECT_EQ(bad_map.error().code(), ErrorCode::TypeMismatch);

  // for_each() with a lambda returning non-na fails at runtime.
  auto const bad_fe = eval_body(R"(
    for_each(array(1.0, 2.0), fn = func(x: numeric) @ any { return x; });
    return 0.0;
  )");
  EXPECT_FALSE(bad_fe.has_value());
  EXPECT_EQ(bad_fe.error().code(), ErrorCode::TypeMismatch);
}
