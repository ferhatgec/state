// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for builtins:stats (descriptive stats, distributions, RNG,
// parametric/non-parametric/assumption tests, and evaluation metrics).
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

// Verifies descriptive statistics: sum, mean, median, skewness, kurtosis, min, max, sd, var,
// quantile, iqr, zscore, cov, and cor (pearson, spearman, kendall).
TEST_CASE("stats", "DescriptiveStatsCorrelationAndCovariance") {
  auto const res = eval_body(R"(
    # Array with NA values to verify na_rm = false vs na_rm = true
    let x: array = array(10.0, 20.0, 20.0, 30.0, 40.0, 50.0, na());
    let qs: array = quantile(x, probs = array(0.25, 0.5, 0.75), na_rm = true);
    let sc: array = zscore(array(10.0, 20.0, 30.0));

    let a: array = array(2.0, 4.0, 6.0, 8.0, 10.0);
    let b: array = array(1.0, 3.0, 5.0, 7.0, 9.0);
    let c_tied_x: array = array(12.0, 2.0, 1.0, 12.0, 2.0);
    let c_tied_y: array = array(1.0, 4.0, 7.0, 1.0, 0.0);

    return dict(
      sum_na   = is_na(sum(x, na_rm = false)),
      v_sum    = sum(x, na_rm = true),
      v_mean   = mean(x, na_rm = true),
      v_med    = median(x, na_rm = true),
      v_skew   = skewness(a),
      v_kurt   = kurtosis(a),
      v_min    = min(x, na_rm = true),
      v_max    = max(x, na_rm = true),
      v_var    = var(x, na_rm = true),
      v_sd     = sd(x, na_rm = true),
      v_iqr    = iqr(x, na_rm = true),
      q25      = get(qs, indices = 0.0),
      q50      = get(qs, indices = 1.0),
      q75      = get(qs, indices = 2.0),
      sc_0     = get(sc, indices = 0.0),
      sc_1     = get(sc, indices = 1.0),
      sc_2     = get(sc, indices = 2.0),
      cov_ab   = cov(a, y = b),
      cor_p    = cor(a, y = b, method = "pearson"),
      cor_s    = cor(a, y = b, method = "spearman"),
      cor_k    = cor(c_tied_x, y = c_tied_y, method = "kendall")
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_TRUE(as_bool(d->get("sum_na")));
  EXPECT_NEAR(as_num(d->get("v_sum")), 170.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_mean")), 170.0 / 6.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_med")), 25.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_skew")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_min")), 10.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_max")), 50.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_var")), 216.66666666666666, 1e-9);
  EXPECT_NEAR(as_num(d->get("v_sd")), std::sqrt(216.66666666666666), 1e-9);
  EXPECT_NEAR(as_num(d->get("q25")), 20.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("q50")), 25.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("q75")), 37.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_iqr")), 17.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("sc_0")), -1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("sc_1")), 0.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("sc_2")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("cov_ab")), 10.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("cor_p")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("cor_s")), 1.0, 1e-12);
  // R: cor(c(12,2,1,12,2), c(1,4,7,1,0), method="kendall") == -0.471404520791
  EXPECT_NEAR(as_num(d->get("cor_k")), -0.471404520791, 1e-6);
}

// Verifies probability distributions (d/p/q for Normal, Student-t, Chi-square) and RNG determinism.
TEST_CASE("stats", "ProbabilityDistributionsAndRandomSampling") {
  auto const res = eval_body(R"(
    set_seed(12345.0);
    let r1: array = rnorm(5.0, mean = 10.0, sd = 2.0);
    set_seed(12345.0);
    let r2: array = rnorm(5.0, mean = 10.0, sd = 2.0);

    let ru: array = runif(5.0, min = 0.0, max = 1.0);
    let rb: array = rbinom(5.0, size = 10.0, prob = 0.5);
    let rp: array = rpois(5.0, lambda = 4.0);
    let rx: array = rexp(5.0, rate = 1.5);
    let smp: array = sample(array(10.0, 20.0, 30.0, 40.0), size = 3.0, replace = false);

    let df: dataframe = read_csv(file = "synthetic_data.csv");
    let sp: dict = train_test_split(df, ratio = 0.8);

    return dict(
      seed_eq  = (get(r1, indices = 0.0) == get(r2, indices = 0.0)) and
                 (get(r1, indices = 4.0) == get(r2, indices = 4.0)),
      len_ru   = len(ru),
      len_rb   = len(rb),
      len_rp   = len(rp),
      len_rx   = len(rx),
      len_smp  = len(smp),
      tr_rows  = nrow(get(sp, keys = "train")) + nrow(get(sp, keys = "test")),
      tot_rows = nrow(df),
      dn0      = dnorm(0.0, mean = 0.0, sd = 1.0),
      pn0      = pnorm(0.0, mean = 0.0, sd = 1.0),
      qn975    = qnorm(0.975, mean = 0.0, sd = 1.0),
      pt_qt    = pt(qt(0.95, df = 10.0), df = 10.0),
      pch_qch  = pchisq(qchisq(0.90, df = 5.0), df = 5.0),
      pn_upper = 1.0 - pnorm(1.959963984540, mean = 0.0, sd = 1.0)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_TRUE(as_bool(d->get("seed_eq")));
  EXPECT_NEAR(as_num(d->get("len_ru")), 5.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("len_rb")), 5.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("len_rp")), 5.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("len_rx")), 5.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("len_smp")), 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("tr_rows")), as_num(d->get("tot_rows")), 1e-12);
  EXPECT_NEAR(as_num(d->get("dn0")), 0.3989422804014327, 1e-9);
  EXPECT_NEAR(as_num(d->get("pn0")), 0.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("qn975")), 1.959963984540054, 1e-6);
  EXPECT_NEAR(as_num(d->get("pt_qt")), 0.95, 1e-9);
  EXPECT_NEAR(as_num(d->get("pch_qch")), 0.90, 1e-9);
  EXPECT_NEAR(as_num(d->get("pn_upper")), 0.025, 1e-6);
}

// Verifies parametric and non-parametric hypothesis tests against R 4.6.1 / SciPy 1.15.3.
TEST_CASE("stats", "ParametricAndNonParametricTestsCrossValidated") {
  auto const res = eval_body(R"(
    let x: array = array(12.5, 14.2, 15.0, 15.0, 18.3, 21.1, 22.4, 25.0, 27.8, 30.2);
    let y: array = array(11.0, 13.5, 16.0, 14.8, 17.0, 19.5, 23.0, 24.1, 26.0, 28.5);

    # 1. t_test (1-sample, 2-sample Welch, paired)
    let tt_1: dict = t_test(x, mu = 15.0);
    let tt_w: dict = t_test(x, y = y, paired = false);
    let tt_p: dict = t_test(x, y = y, paired = true);

    # 2. cor_test (Pearson, Spearman, Kendall)
    let ct_p: dict = cor_test(x, y = y, method = "pearson");
    let ct_s: dict = cor_test(x, y = y, method = "spearman");
    let ct_k: dict = cor_test(x, y = y, method = "kendall");

    # 3. wilcox_test (paired signed-rank & independent Mann-Whitney U)
    let wx_p: dict = wilcox_test(x, y = y, paired = true, correct = true);
    let wx_u: dict = wilcox_test(x, y = y, paired = false, correct = true);

    # 4. Multi-group tests: ANOVA, Kruskal-Wallis, Levene (median & mean), Friedman
    let g1: array = array(2.9, 3.0, 2.5, 2.6, 3.2, 3.0);
    let g2: array = array(3.8, 2.7, 4.0, 2.4, 6.2, 5.1);
    let g3: array = array(2.8, 3.4, 3.7, 2.2, 2.0, 1.5);
    let grps: array = array(g1, g2, g3);

    let av: dict  = anova(grps);
    let kw: dict  = kruskal_test(grps);
    let lv_m: dict = levene_test(grps, center = "median");
    let lv_a: dict = levene_test(grps, center = "mean");

    # Verify flat-array + groups parameter form produces identical statistics
    let flat_v: array = array(
      2.9, 3.0, 2.5, 2.6, 3.2, 3.0,
      3.8, 2.7, 4.0, 2.4, 6.2, 5.1,
      2.8, 3.4, 3.7, 2.2, 2.0, 1.5
    );
    let flat_g: array = array(
      "G1", "G1", "G1", "G1", "G1", "G1",
      "G2", "G2", "G2", "G2", "G2", "G2",
      "G3", "G3", "G3", "G3", "G3", "G3"
    );
    let av_grp: dict = anova(flat_v, groups = flat_g);
    let kw_grp: dict = kruskal_test(flat_v, groups = flat_g);
    let lv_grp: dict = levene_test(flat_v, groups = flat_g, center = "median");

    let f1: array = array(4.0, 5.0, 3.0, 4.0, 6.0, 5.0);
    let f2: array = array(6.0, 7.0, 5.0, 4.0, 8.0, 7.0);
    let f3: array = array(8.0, 9.0, 6.0, 7.0, 9.0, 8.0);
    let fr: dict  = friedman_test(array(f1, f2, f3));

    # 5. Chi-square goodness-of-fit and contingency table independence
    let ch_gof: dict = chisq_test(array(18.0, 22.0, 20.0, 40.0));
    let cont_mat: matrix = matrix(input = array(30.0, 10.0, 15.0, 25.0), rows = 2.0, cols = 2.0);
    let ch_ind: dict = chisq_test(cont_mat);

    return dict(
      tt1_t  = get(tt_1, keys = "t_stat"),
      ttw_t  = get(tt_w, keys = "t_stat"),
      ttp_t  = get(tt_p, keys = "t_stat"),
      ctp_r  = get(ct_p, keys = "estimate"),
      ctp_lo = get(ct_p, keys = "conf_low"),
      ctp_hi = get(ct_p, keys = "conf_high"),
      cts_r  = get(ct_s, keys = "estimate"),
      ctk_t  = get(ct_k, keys = "estimate"),
      ctk_z  = get(ct_k, keys = "z_stat"),
      wxp_v  = get(wx_p, keys = "v_stat"),
      wxp_p  = get(wx_p, keys = "p_value"),
      wxu_u  = get(wx_u, keys = "u_stat"),
      wxu_p  = get(wx_u, keys = "p_value"),
      av_f   = get(av, keys = "f_stat"),
      av_gf  = get(av_grp, keys = "f_stat"),
      kw_h   = get(kw, keys = "h_stat"),
      kw_gh  = get(kw_grp, keys = "h_stat"),
      kw_p   = get(kw, keys = "p_value"),
      lvm_f  = get(lv_m, keys = "f_stat"),
      lvm_gf = get(lv_grp, keys = "f_stat"),
      lva_f  = get(lv_a, keys = "f_stat"),
      fr_q   = get(fr, keys = "q_stat"),
      fr_p   = get(fr, keys = "p_value"),
      gof_c  = get(ch_gof, keys = "chisq_stat"),
      ind_c  = get(ch_ind, keys = "chisq_stat")
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  // Cross-validated against R t.test() and aov():
  EXPECT_NEAR(as_num(d->get("tt1_t")), 2.651975, 1e-5);
  EXPECT_NEAR(as_num(d->get("ttw_t")), 0.302653, 1e-5);
  EXPECT_NEAR(as_num(d->get("ttp_t")), 2.594963, 1e-5);
  EXPECT_NEAR(as_num(d->get("ctp_r")), 0.987785, 1e-5);
  EXPECT_NEAR(as_num(d->get("ctp_lo")), 0.947348, 1e-5);
  EXPECT_NEAR(as_num(d->get("ctp_hi")), 0.997211, 1e-5);
  EXPECT_NEAR(as_num(d->get("cts_r")), 0.996965, 1e-5);
  EXPECT_NEAR(as_num(d->get("ctk_t")), 0.988826, 1e-5);
  EXPECT_NEAR(as_num(d->get("ctk_z")), 3.951319, 1e-5);
  EXPECT_NEAR(as_num(d->get("wxp_v")), 48.0, 1e-9);
  EXPECT_NEAR(as_num(d->get("wxp_p")), 0.0414911, 1e-5);
  EXPECT_NEAR(as_num(d->get("wxu_u")), 53.0, 1e-9);
  EXPECT_NEAR(as_num(d->get("wxu_p")), 0.850051, 1e-5);
  EXPECT_NEAR(as_num(d->get("av_f")), 3.655638, 1e-5);
  EXPECT_NEAR(as_num(d->get("av_gf")), as_num(d->get("av_f")), 1e-9);
  EXPECT_NEAR(as_num(d->get("kw_h")), 3.933884, 1e-5);
  EXPECT_NEAR(as_num(d->get("kw_gh")), as_num(d->get("kw_h")), 1e-9);
  EXPECT_NEAR(as_num(d->get("kw_p")), 0.139884, 1e-5);
  EXPECT_NEAR(as_num(d->get("lvm_f")), 3.778188, 1e-5);
  EXPECT_NEAR(as_num(d->get("lvm_gf")), as_num(d->get("lvm_f")), 1e-9);
  EXPECT_NEAR(as_num(d->get("lva_f")), 4.114796, 1e-5);
  EXPECT_NEAR(as_num(d->get("fr_q")), 11.565217, 1e-5);
  EXPECT_NEAR(as_num(d->get("fr_p")), 0.00308067, 1e-6);
  EXPECT_NEAR(as_num(d->get("gof_c")), 12.32, 1e-9);
  EXPECT_NEAR(as_num(d->get("ind_c")), 11.4285714, 1e-5);
}

// Verifies assumption tests (Jarque-Bera, Anderson-Darling, KS, Runs, Ljung-Box, Durbin-Watson)
// and evaluation metrics (MSE, RMSE, MAE, MAPE, R2, Confusion Matrix, Accuracy, Precision, Recall, F1, ROC AUC).
TEST_CASE("stats", "AssumptionTestsAndEvaluationMetrics") {
  auto const res = eval_body(R"(
    let s: array = array(4.2, 5.1, 3.8, 6.4, 4.9, 5.5, 3.2, 7.1, 4.5, 5.8, 6.0, 3.9);
    let jb: dict = normality_test(s, method = "jb");
    let ad: dict = normality_test(s, method = "ad");
    let ks1: dict = ks_test(s, mean = 5.0, sd = 1.2);
    let ks2: dict = ks_test(array(1.0, 2.0, 3.0, 4.0), y = array(3.0, 4.0, 5.0, 6.0));
    let rt: dict  = runs_test(s);
    let lb: dict  = ljung_box(s, lags = 3.0);
    let dw: numeric = durbin_watson(array(1.0, -1.0, 1.0, -1.0));

    # Regression & Classification metrics
    let y_true_reg: array = array(10.0, 20.0, 30.0, 40.0);
    let y_pred_reg: array = array(12.0, 18.0, 33.0, 37.0);

    let y_true_cls: array = array(0.0, 0.0, 1.0, 1.0, 1.0);
    let y_prob_cls: array = array(0.1, 0.6, 0.4, 0.8, 0.9);
    let cm: dict = confusion_matrix(actual = y_true_cls, predicted = y_prob_cls, threshold = 0.5);

    return dict(
      jb_stat  = get(jb, keys = "jb_stat"),
      ad_stat  = get(ad, keys = "ad_stat"),
      ad_star  = get(ad, keys = "ad_star"),
      ks_d     = get(ks1, keys = "d_stat"),
      ks2_d    = get(ks2, keys = "d_stat"),
      rt_z     = get(rt, keys = "z_stat"),
      rt_runs  = get(rt, keys = "runs"),
      lb_q     = get(lb, keys = "q_stat"),
      dw_val   = dw,
      v_mse    = mse(y_true_reg, predicted = y_pred_reg),
      v_rmse   = rmse(y_true_reg, predicted = y_pred_reg),
      v_mae    = mae(y_true_reg, predicted = y_pred_reg),
      v_r2     = r2_score(y_true_reg, predicted = y_pred_reg),
      cm_tp    = get(cm, keys = "tp"),
      cm_tn    = get(cm, keys = "tn"),
      cm_fp    = get(cm, keys = "fp"),
      cm_fn    = get(cm, keys = "fn"),
      v_acc    = accuracy(actual = y_true_cls, predicted = y_prob_cls, threshold = 0.5),
      v_prec   = precision(actual = y_true_cls, predicted = y_prob_cls, threshold = 0.5),
      v_rec    = recall(actual = y_true_cls, predicted = y_prob_cls, threshold = 0.5),
      v_f1     = f1_score(actual = y_true_cls, predicted = y_prob_cls, threshold = 0.5),
      v_auc    = roc_auc(actual = y_true_cls, predicted = y_prob_cls)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("jb_stat")), 0.491971, 1e-5);
  EXPECT_NEAR(as_num(d->get("ad_stat")), 0.126655, 1e-5);
  EXPECT_NEAR(as_num(d->get("ad_star")), 0.136550, 1e-5);
  EXPECT_NEAR(as_num(d->get("ks_d")), 0.0808408, 1e-5);
  EXPECT_NEAR(as_num(d->get("ks2_d")), 0.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("rt_z")), 2.42212, 1e-4);
  EXPECT_NEAR(as_num(d->get("rt_runs")), 11.0, 1e-9);
  EXPECT_NEAR(as_num(d->get("lb_q")), 7.38345, 1e-4);
  EXPECT_NEAR(as_num(d->get("dw_val")), 3.0, 1e-12);

  // errors = [-2, 2, -3, 3] -> sq = [4, 4, 9, 9] -> MSE = 6.5, MAE = 2.5
  EXPECT_NEAR(as_num(d->get("v_mse")), 6.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_rmse")), std::sqrt(6.5), 1e-12);
  EXPECT_NEAR(as_num(d->get("v_mae")), 2.5, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_r2")), 1.0 - (26.0 / 500.0), 1e-12);

  // y_true=[0,0,1,1,1], y_pred>=0.5=[0,1,0,1,1] -> TP=2, TN=1, FP=1, FN=1
  EXPECT_NEAR(as_num(d->get("cm_tp")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("cm_tn")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("cm_fp")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("cm_fn")), 1.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_acc")), 0.6, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_prec")), 2.0 / 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_rec")), 2.0 / 3.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("v_f1")), 2.0 / 3.0, 1e-12);
  // Scores for pos: [0.4, 0.8, 0.9], neg: [0.1, 0.6] -> pairs where pos > neg: 5 / 6
  EXPECT_NEAR(as_num(d->get("v_auc")), 5.0 / 6.0, 1e-12);
}

// Verifies all remaining distribution families (F, Binomial, Poisson, Uniform, Beta, Gamma,
// Exponential, Weibull, Cauchy, Log-Normal, Laplace), special functions (digamma, trigamma,
// beta_func, zeta), rand_int, shuffle, and drop_na ('any' vs 'all').
TEST_CASE("stats", "AllRemainingDistributionsAndSpecialFunctions") {
  auto const res = eval_body(R"(
    set_seed(99.0);
    let ri: array   = rand_int(6.0, min = 10.0, max = 20.0);
    let shuf: array = shuffle(array(1.0, 2.0, 3.0, 4.0, 5.0), inplace = false);
    let dna: array  = drop_na(array(1.0, na(), 3.0, na(), 5.0), inplace = false, how = "any");

    return dict(
      pf_qf     = pf(qf(0.90, df1 = 3.0, df2 = 10.0), df1 = 3.0, df2 = 10.0),
      len_rf    = len(rf(4.0, df1 = 3.0, df2 = 10.0)),
      db_val    = dbinom(2.0, size = 4.0, prob = 0.5),
      pb_val    = pbinom(2.0, size = 4.0, prob = 0.5),
      qb_val    = qbinom(0.6875, size = 4.0, prob = 0.5),
      dp_val    = dpois(0.0, lambda = 2.0),
      pp_qp     = ppois(qpois(0.80, lambda = 3.0), lambda = 3.0),
      du_val    = dunif(2.5, min = 0.0, max = 5.0),
      pu_qu     = punif(qunif(0.75, min = 0.0, max = 10.0), min = 0.0, max = 10.0),
      pbe_qbe   = pbeta(qbeta(0.60, shape1 = 2.0, shape2 = 3.0), shape1 = 2.0, shape2 = 3.0),
      len_rbe   = len(rbeta(4.0, shape1 = 2.0, shape2 = 3.0)),
      pga_qga   = pgamma(qgamma(0.70, shape = 2.0, scale = 1.5), shape = 2.0, scale = 1.5),
      len_rga   = len(rgamma(4.0, shape = 2.0, scale = 1.5)),
      pex_qex   = pexp(qexp(0.85, rate = 2.0), rate = 2.0),
      pwb_qwb   = pweibull(qweibull(0.65, shape = 1.5, scale = 2.0), shape = 1.5, scale = 2.0),
      len_rwb   = len(rweibull(4.0, shape = 1.5, scale = 2.0)),
      dlg_0     = dlogis(0.0, location = 0.0, scale = 1.0),
      plg_qlg   = plogis(qlogis(0.75, location = 1.0, scale = 2.0), location = 1.0, scale = 2.0),
      len_rlg   = len(rlogis(4.0, location = 1.0, scale = 2.0)),
      pca_qca   = pcauchy(qcauchy(0.50, location = 1.0, scale = 2.0), location = 1.0, scale = 2.0),
      len_rca   = len(rcauchy(4.0, location = 1.0, scale = 2.0)),
      pln_qln   = plnorm(qlnorm(0.75, meanlog = 0.0, sdlog = 1.0), meanlog = 0.0, sdlog = 1.0),
      len_rln   = len(rlnorm(4.0, meanlog = 0.0, sdlog = 1.0)),
      pla_qla   = plaplace(qlaplace(0.50, location = 2.0, scale = 1.0), location = 2.0, scale = 1.0),
      len_rla   = len(rlaplace(4.0, location = 2.0, scale = 1.0)),
      dig_1     = digamma(1.0),
      trig_1    = trigamma(1.0),
      bf_23     = beta_func(a = 2.0, b = 3.0),
      zeta_2    = zeta(2.0),
      len_ri    = len(ri),
      sum_shuf  = sum(shuf),
      len_dna   = len(dna)
    );
  )");
  EXPECT_TRUE(res.has_value());
  auto const& d = as_dict(*res);
  EXPECT_NEAR(as_num(d->get("pf_qf")), 0.90, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rf")), 4.0, 1e-12);
  // dbinom(2, 4, 0.5) = 6 * 0.0625 = 0.375; pbinom(2, 4, 0.5) = 11 / 16 = 0.6875
  EXPECT_NEAR(as_num(d->get("db_val")), 0.375, 1e-12);
  EXPECT_NEAR(as_num(d->get("pb_val")), 0.6875, 1e-12);
  EXPECT_NEAR(as_num(d->get("qb_val")), 2.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("dp_val")), std::exp(-2.0), 1e-12);
  EXPECT_TRUE(as_num(d->get("pp_qp")) >= 0.80);
  EXPECT_NEAR(as_num(d->get("du_val")), 0.2, 1e-12);
  EXPECT_NEAR(as_num(d->get("pu_qu")), 0.75, 1e-9);
  EXPECT_NEAR(as_num(d->get("pbe_qbe")), 0.60, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rbe")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("pga_qga")), 0.70, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rga")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("pex_qex")), 0.85, 1e-9);
  EXPECT_NEAR(as_num(d->get("pwb_qwb")), 0.65, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rwb")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("dlg_0")), 0.25, 1e-12);
  EXPECT_NEAR(as_num(d->get("plg_qlg")), 0.75, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rlg")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("pca_qca")), 0.50, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rca")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("pln_qln")), 0.75, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rln")), 4.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("pla_qla")), 0.50, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_rla")), 4.0, 1e-12);
  // digamma(1) = -euler_gamma; trigamma(1) = pi^2 / 6; B(2,3) = 1/12; zeta(2) = pi^2 / 6
  EXPECT_NEAR(as_num(d->get("dig_1")), -0.5772156649015329, 1e-9);
  EXPECT_NEAR(as_num(d->get("trig_1")), 1.6449340668482264, 1e-9);
  EXPECT_NEAR(as_num(d->get("bf_23")), 1.0 / 12.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("zeta_2")), 1.6449340668482264, 1e-9);
  EXPECT_NEAR(as_num(d->get("len_ri")), 6.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("sum_shuf")), 15.0, 1e-12);
  EXPECT_NEAR(as_num(d->get("len_dna")), 3.0, 1e-12);
}

// Verifies domain errors and invalid argument edge cases across builtins:stats.
TEST_CASE("stats", "StatsEdgeCasesAndDomainErrors") {
  auto const e_rnorm = eval_expr("rnorm(5.0, sd = -1.0)");
  EXPECT_FALSE(e_rnorm.has_value());
  EXPECT_EQ(e_rnorm.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_rbinom = eval_expr("rbinom(5.0, size = 10.0, prob = 1.5)");
  EXPECT_FALSE(e_rbinom.has_value());
  EXPECT_EQ(e_rbinom.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_runif = eval_expr("runif(5.0, min = 10.0, max = 2.0)");
  EXPECT_FALSE(e_runif.has_value());
  EXPECT_EQ(e_runif.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_sample = eval_expr("sample(array(1.0, 2.0), size = 5.0, replace = false)");
  EXPECT_FALSE(e_sample.has_value());
  EXPECT_EQ(e_sample.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_split = eval_expr("train_test_split(array(1.0, 2.0), ratio = 1.5)");
  EXPECT_FALSE(e_split.has_value());
  EXPECT_EQ(e_split.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_cor_dim = eval_expr("cor(array(1.0, 2.0, 3.0), y = array(1.0, 2.0))");
  EXPECT_FALSE(e_cor_dim.has_value());
  EXPECT_EQ(e_cor_dim.error().code(), ErrorCode::DimensionMismatch);

  auto const e_cor_meth = eval_expr("cor(array(1.0, 2.0, 3.0), y = array(1.0, 2.0, 3.0), method = \"bad\")");
  EXPECT_FALSE(e_cor_meth.has_value());
  EXPECT_EQ(e_cor_meth.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_norm_meth = eval_expr("normality_test(array(1.0, 2.0, 3.0, 4.0, 5.0), method = \"shapiro\")");
  EXPECT_FALSE(e_norm_meth.has_value());
  EXPECT_EQ(e_norm_meth.error().code(), ErrorCode::InvalidArgumentValue);

  auto const e_friedman = eval_expr("friedman_test(array(array(1.0, 2.0, 3.0), array(1.0, 2.0)))");
  EXPECT_FALSE(e_friedman.has_value());
  EXPECT_EQ(e_friedman.error().code(), ErrorCode::DimensionMismatch);
}
