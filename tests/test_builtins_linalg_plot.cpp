// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for builtins:linalg (matrix algebra, decompositions, regression/ML models,
// econometric summary) and builtins:plot (TUI/SVG plotting and ROC analysis).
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

// Verifies matrix construction, transpose, trace, matmul, inverse (including singular -> na),
// solve, submatrix, eigen, and svd decompositions.
TEST_CASE("linalg_plot", "MatrixAlgebraAndDecompositions") {
  auto const res = eval_body(R"(
    # Column-major 2x2 matrix: [[4, 2], [1, 3]]
    let A: matrix = matrix(input = array(4.0, 1.0, 2.0, 3.0), rows = 2.0, cols = 2.0);
    let A_inv: matrix|na = inverse(A);
    let I_chk: matrix = matmul(a = A, b = A_inv);

    # Transpose & element-wise verification
    let A_T: matrix = transpose(A);

    # Linear system solve: A * x = b where b = [10, 7]^T -> x = [2, 1]^T
    let b_vec: matrix = matrix(input = array(10.0, 7.0), rows = 2.0, cols = 1.0);
    let x_sol: matrix = solve(a = A, b = b_vec);

    let sub_A: matrix = submatrix(A, r = 0.0, c = 1.0, rows = 2.0, cols = 1.0);
    let eig_res: dict = eigen(A);
    let svd_res: dict = svd(A);

    # Reconstruct singular values vector from SVD
    let S_vec: matrix = get(svd_res, keys = "d");

    # Singular 2x2 matrix [[1, 2], [2, 4]] -> inverse returns na()
    let Sing: matrix = matrix(input = array(1.0, 2.0, 2.0, 4.0), rows = 2.0, cols = 2.0);
    let Sing_inv: matrix|na = inverse(Sing);

    return dict(
      tr_A      = trace(A),
      i00       = get(I_chk, r = 0.0, c = 0.0),
      i01       = get(I_chk, r = 0.0, c = 1.0),
      i11       = get(I_chk, r = 1.0, c = 1.0),
      at_01     = get(A_T, r = 0.0, c = 1.0),
      x0        = get(x_sol, r = 0.0, c = 0.0),
      x1        = get(x_sol, r = 1.0, c = 0.0),
      sub_r0    = get(sub_A, r = 0.0, c = 0.0),
      sub_r1    = get(sub_A, r = 1.0, c = 0.0),
      eig_rows  = nrow(get(eig_res, keys = "values")),
      svd_s0    = get(S_vec, r = 0.0, c = 0.0),
      sing_na   = is_na(Sing_inv)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("tr_A")), 7.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("i00")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("i01")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("i11")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("at_01")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("x0")), 1.6, 1e-12);
  EXPECT_NEAR(as_num(d->get("x1")), 1.8, 1e-12);
  EXPECT_NEAR(as_num(d->get("sub_r0")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("sub_r1")), 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("eig_rows")), 2.0, 1e-12);
  EXPECT_TRUE(as_num(d->get("svd_s0")) > 0.0);
  EXPECT_TRUE(as_bool(d->get("sing_na")));
}

// Verifies lm, glm (binomial IRLS), ridge, vif, pca, kmeans, predict, and summary.
TEST_CASE("linalg_plot", "StatisticalModelsPredictAndSummary") {
  auto const res = eval_body(R"(
    # 1. OLS (lm) + summary
    let x_ols: array = array(
      10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
       5.0, 12.0,  8.0, 18.0, 15.0, 25.0, 22.0, 30.0, 28.0,  35.0
    );
    let X_ols: matrix = matrix(input = x_ols, rows = 10.0, cols = 2.0);
    let Y_ols: matrix = matrix(
      input = array(28.5, 51.2, 63.8, 92.1, 108.4, 136.0, 151.7, 178.9, 194.2, 221.5),
      rows  = 10.0,
      cols  = 1.0
    );
    let lm_mod: dict = lm(x = X_ols, y = Y_ols, intercept = true);
    let lm_sum: dict = summary(lm_mod, labels = array("TV", "Radio"), show = false);
    let lm_ci_lo: matrix = get(lm_sum, keys = "conf_low");
    let lm_ci_hi: matrix = get(lm_sum, keys = "conf_high");

    # 2. GLM Binomial + predict (response, link, class) + summary
    let X_log: matrix = matrix(
      input = array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
      rows  = 10.0,
      cols  = 1.0
    );
    let y_log: array = array(0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0);
    let glm_mod: dict = glm(x = X_log, y = y_log, family = "binomial", intercept = true);
    let glm_sum: dict = summary(glm_mod, show = false);
    let p_resp: matrix = predict(model = glm_mod, x = X_log, type = "response");
    let p_link: matrix = predict(model = glm_mod, x = X_log, type = "link");
    let p_cls: matrix  = predict(model = glm_mod, x = X_log, type = "class", threshold = 0.5);

    # 3. VIF + Ridge + PCA + K-Means
    let vif_res: dict = vif(X_ols);
    let rdg_mod: dict = ridge(x = X_ols, y = Y_ols, lambda = 1.0, intercept = true);
    let rdg_sum: dict = summary(rdg_mod, show = false);
    let pca_mod: dict = pca(X_ols, scale = true, center = true);
    let pca_sum: dict = summary(pca_mod, show = false);

    let km_mat: matrix = matrix(
      input = array(1.0, 1.2, 0.8, 10.0, 10.2, 9.8, 1.0, 1.1, 0.9, 10.0, 10.1, 9.9),
      rows  = 6.0,
      cols  = 2.0
    );
    let km_mod: dict = kmeans(km_mat, k = 2.0);
    let km_sum: dict = summary(km_mod, show = false);

    # 4. GLM Gaussian family + DataFrame input to pca/ridge/kmeans
    let glm_g: dict = glm(x = X_ols, y = Y_ols, family = "gaussian", intercept = true);
    let raw_df: dataframe = select(
      head(read_csv(file = "synthetic_data.csv"), n = 10.0),
      cols = array("TV_Budget", "Radio_Budget")
    );
    let pca_df: dict = pca(raw_df, scale = true, center = true);
    let vif_vals: array = get(vif_res, keys = "vif");

    return dict(
      lm_rse    = get(lm_sum, keys = "residual_se"),
      lm_dw     = get(lm_sum, keys = "durbin_watson"),
      lm_b1_lo  = get(lm_ci_lo, r = 1.0, c = 0.0),
      lm_b1_hi  = get(lm_ci_hi, r = 1.0, c = 0.0),
      glm_mcf   = get(glm_mod, keys = "pseudo_r_squared"),
      glm_g_b0  = get(get(glm_g, keys = "coefficients"), r = 0.0, c = 0.0),
      lm_b0     = get(get(lm_mod, keys = "coefficients"), r = 0.0, c = 0.0),
      pr_0      = get(p_resp, r = 0.0, c = 0.0),
      pl_0      = get(p_link, r = 0.0, c = 0.0),
      pc_9      = get(p_cls, r = 9.0, c = 0.0),
      vif_0     = get(vif_vals, indices = 0.0),
      vif_1     = get(vif_vals, indices = 1.0),
      rdg_r2    = get(rdg_sum, keys = "r_squared"),
      pca_evr   = sum(get(pca_sum, keys = "explained_variance_ratio")),
      pca_df_ev = sum(get(pca_df, keys = "explained_variance_ratio")),
      km_tss_ok = abs((get(km_sum, keys = "tot_withinss") + get(km_sum, keys = "betweenss")) - get(km_sum, keys = "totss"))
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("lm_rse")), 1.490640, 1e-5);
  EXPECT_NEAR(as_num(d->get("lm_dw")), 1.087572, 1e-5);
  EXPECT_NEAR(as_num(d->get("lm_b1_lo")), 1.679091, 1e-5);
  EXPECT_NEAR(as_num(d->get("lm_b1_hi")), 1.938062, 1e-5);
  EXPECT_NEAR(as_num(d->get("glm_mcf")), 0.6275, 1e-3);
  // Gaussian GLM with identity link matches OLS intercept:
  EXPECT_NEAR(as_num(d->get("glm_g_b0")), as_num(d->get("lm_b0")), 1e-6);
  // Verify logit link vs response relationship: p = 1 / (1 + exp(-eta))
  double const eta0 = as_num(d->get("pl_0"));
  double const prob0 = as_num(d->get("pr_0"));
  EXPECT_NEAR(prob0, 1.0 / (1.0 + std::exp(-eta0)), 1e-12);
  EXPECT_NEAR(as_num(d->get("pc_9")), 1.0, 1e-12);
  // For 2 predictors, VIF_1 == VIF_2 == 1 / (1 - R^2_12) > 1.0:
  EXPECT_TRUE(as_num(d->get("vif_0")) > 1.0);
  EXPECT_NEAR(as_num(d->get("vif_0")), as_num(d->get("vif_1")), 1e-9);
  EXPECT_TRUE(as_num(d->get("rdg_r2")) > 0.99);
  EXPECT_NEAR(as_num(d->get("pca_evr")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("pca_df_ev")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("km_tss_ok")), 0.0, 1e-9);
}

// Verifies all 9 plotting functions (plot_hist, plot_scatter, plot_line, plot_bar,
// plot_box single & grouped, plot_heatmap, plot_qq, plot_residuals, plot_roc) and SVG generation.
TEST_CASE("linalg_plot", "PlottingFunctionsAndSvgExport") {
  auto const res = eval_body(R"(
    let x: array = array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);
    let y: array = array(2.1, 3.9, 6.2, 8.0, 9.9, 12.1, 14.0, 15.9);

    let ok_hist: bool = plot_hist(x, bins = 4.0, show = false, file = "ut_hist.svg");
    let ok_scat: bool = plot_scatter(x = x, y = y, show = false, file = "ut_scat.svg");
    let ok_line: bool = plot_line(y = y, x = x, show = false, file = "ut_line.svg");
    let ok_bar: bool  = plot_bar(
      categories = array("A", "B"),
      values     = array(10.0, 20.0),
      show       = false,
      file       = "ut_bar.svg"
    );
    let ok_box1: bool = plot_box(x, show = false, file = "ut_box1.svg");
    let ok_box2: bool = plot_box(
      array(x, y),
      labels = array("G1", "G2"),
      show   = false,
      file   = "ut_box2.svg"
    );

    let M: matrix = matrix(input = array(1.0, 0.5, 0.5, 1.0), rows = 2.0, cols = 2.0);
    let ok_heat: bool = plot_heatmap(M, labels = array("X", "Y"), show = false, file = "ut_heat.svg");
    let ok_qq: bool   = plot_qq(x, show = false, file = "ut_qq.svg");

    let X_mat: matrix = matrix(input = x, rows = 8.0, cols = 1.0);
    let Y_mat: matrix = matrix(input = y, rows = 8.0, cols = 1.0);
    let mod: dict     = lm(x = X_mat, y = Y_mat);
    let ok_res: bool  = plot_residuals(model = mod, show = false, file = "ut_res.svg");

    let roc_d: dict = plot_roc(
      actual    = array(0.0, 0.0, 1.0, 1.0),
      predicted = array(0.1, 0.3, 0.7, 0.9),
      show      = false,
      file      = "ut_roc.svg"
    );

    return dict(
      all_ok  = ok_hist and ok_scat and ok_line and ok_bar and ok_box1 and ok_box2 and ok_heat and ok_qq and ok_res,
      roc_auc = get(roc_d, keys = "auc"),
      roc_j   = get(roc_d, keys = "youden_j")
    );
  )");

  std::array<char const*, 10> const svg_files{
    "ut_hist.svg",
    "ut_scat.svg",
    "ut_line.svg",
    "ut_bar.svg",
    "ut_box1.svg",
    "ut_box2.svg",
    "ut_heat.svg",
    "ut_qq.svg",
    "ut_res.svg",
    "ut_roc.svg",
  };
  for(auto const* f : svg_files) {
    state::test::ScopedTempFile const guard{f};
    EXPECT_TRUE(std::filesystem::exists(f));
    EXPECT_TRUE(std::filesystem::file_size(f) > 100UZ);
    std::ifstream ifs{f};
    std::string const svg_content{
      std::istreambuf_iterator<char>{ifs}, std::istreambuf_iterator<char>{}
    };
    ifs.close();
    EXPECT_STR_CONTAINS(svg_content, "<svg");
    EXPECT_STR_CONTAINS(svg_content, "</svg>");
    EXPECT_FALSE(svg_content.contains("nan"));
  }

  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_TRUE(as_bool(d->get("all_ok")));
  EXPECT_NEAR(as_num(d->get("roc_auc")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("roc_j")), 1.0, 1e-12);
}

// Verifies dimension mismatch, out-of-bounds, and invalid model parameter edge cases in linalg & plot.
TEST_CASE("linalg_plot", "LinalgAndPlotEdgeCasesAndErrors") {
  auto const e_mat_dim = eval_expr("matrix(input = array(1.0, 2.0, 3.0), rows = 2.0, cols = 2.0)");
  EXPECT_FALSE(e_mat_dim.has_value());
  EXPECT_EQ(e_mat_dim.error().code(), ErrorCode::DimensionMismatch);

  auto const e_inv_nsq = eval_expr("inverse(matrix(rows = 2.0, cols = 3.0))");
  EXPECT_FALSE(e_inv_nsq.has_value());
  EXPECT_EQ(e_inv_nsq.error().code(), ErrorCode::DimensionMismatch);

  auto const e_mm_dim = eval_expr("matmul(a = matrix(rows = 2.0, cols = 3.0), b = matrix(rows = 2.0, cols = 2.0))");
  EXPECT_FALSE(e_mm_dim.has_value());
  EXPECT_EQ(e_mm_dim.error().code(), ErrorCode::DimensionMismatch);

  auto const e_sub_oob = eval_expr("submatrix(matrix(rows = 2.0, cols = 2.0), r = 1.0, c = 1.0, rows = 2.0, cols = 2.0)");
  EXPECT_FALSE(e_sub_oob.has_value());
  EXPECT_EQ(e_sub_oob.error().code(), ErrorCode::OutOfBounds);

  auto const e_lm_under = eval_expr("lm(x = matrix(rows = 2.0, cols = 2.0), y = matrix(rows = 2.0, cols = 1.0))");
  EXPECT_FALSE(e_lm_under.has_value());
  EXPECT_EQ(e_lm_under.error().code(), ErrorCode::DimensionMismatch);

  auto const e_glm_fam = eval_expr("glm(x = matrix(rows = 4.0, cols = 1.0), y = array(0.0, 1.0, 0.0, 1.0), family = \"poisson\")");
  EXPECT_FALSE(e_glm_fam.has_value());
  EXPECT_EQ(e_glm_fam.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_rdg_lam = eval_expr("ridge(x = matrix(rows = 4.0, cols = 1.0), y = array(1.0, 2.0, 3.0, 4.0), lambda = -1.0)");
  EXPECT_FALSE(e_rdg_lam.has_value());
  EXPECT_EQ(e_rdg_lam.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_km_k = eval_expr("kmeans(matrix(rows = 4.0, cols = 2.0), k = 0.0)");
  EXPECT_FALSE(e_km_k.has_value());
  EXPECT_EQ(e_km_k.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_scat_dim = eval_expr("plot_scatter(x = array(1.0, 2.0), y = array(1.0, 2.0, 3.0), show = false)");
  EXPECT_FALSE(e_scat_dim.has_value());
  EXPECT_EQ(e_scat_dim.error().code(), ErrorCode::DimensionMismatch);
}
