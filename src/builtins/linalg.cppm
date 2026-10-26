// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <boost/math/distributions/fisher_f.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <cerrno>
export module builtins:linalg;

import state;
import std;

using namespace state::runtime_value;

namespace state::builtins::linalg {
namespace {
using NoThrowPolicy = boost::math::policies::policy<
  boost::math::policies::domain_error<boost::math::policies::errno_on_error>,
  boost::math::policies::pole_error<boost::math::policies::errno_on_error>,
  boost::math::policies::overflow_error<boost::math::policies::errno_on_error>,
  boost::math::policies::evaluation_error<
    boost::math::policies::errno_on_error>>;
} // namespace
} // namespace state::builtins::linalg

export namespace state::builtins::linalg {

[[nodiscard]] auto matrix_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_it = args.find("input");
  auto const has_input = input_it != args.end();
  auto const has_dims = args.contains("rows") && args.contains("cols");

  // matrix() as a cast function.
  if(has_input && !has_dims) {
    auto const& val = input_it->second;

    if(std::holds_alternative<MatrixType>(val))
      return val;

    // array -> nx1 column matrix
    if(auto const* arr_ptr = std::get_if<ArrayType>(&val)) {
      auto const& vec = (*arr_ptr)->get_vec();
      auto const rows = static_cast<Eigen::Index>(vec.size());
      auto mat = std::make_shared<Eigen::MatrixXd>(rows, 1);
      for(Eigen::Index i = 0; i < rows; ++i) {
        if(
          auto const* num =
            std::get_if<NumericType>(&vec[static_cast<std::size_t>(i)])
        )
          (*mat)(i, 0) = *num;
        else
          return make_error(
            ErrorCode::InvalidArgumentType,
            "array must contain only numeric values to cast to matrix."
          );
      }
      return RuntimeValue{std::move(mat)};
    }

    // dataframe -> nxm matrix
    if(auto const* df_ptr = std::get_if<DataFrameType>(&val)) {
      auto const col_df_res = (*df_ptr)->has_collected()
                                ? Expected<DataFrameType>{*df_ptr}
                                : (*df_ptr)->collect();
      if(!col_df_res)
        return std::unexpected(std::move(col_df_res.error()));
      auto const& df = *col_df_res;

      auto const rows = static_cast<Eigen::Index>(df->get_row_count());
      auto const cols = static_cast<Eigen::Index>(df->get_col_count());
      auto mat = std::make_shared<Eigen::MatrixXd>(rows, cols);
      auto const& col_names = df->get_col_names();

      for(Eigen::Index c = 0; c < cols; ++c) {
        auto const column_data_res =
          df->get_column(col_names[static_cast<std::size_t>(c)]);
        if(!column_data_res)
          return std::unexpected(column_data_res.error());

        auto const& column_data = column_data_res.value();
        for(Eigen::Index r = 0; r < rows; ++r) {
          if(
            auto const* num = std::get_if<NumericType>(
              &column_data[static_cast<std::size_t>(r)]
            )
          )
            (*mat)(r, c) = *num;
          else
            return make_error(
              ErrorCode::InvalidArgumentType,
              "DataFrame contains non-numeric value in column '{}'.",
              col_names[static_cast<std::size_t>(c)]
            );
        }
      }
      return RuntimeValue{std::move(mat)};
    }

    return make_error(
      ErrorCode::CannotConvertType,
      "input must be a numeric array or dataframe to cast to matrix."
    );
  }

  // matrix create or reshape
  if(!has_dims) {
    return make_error(
      ErrorCode::MissingArgument,
      "'rows' and 'cols' are required when not casting."
    );
  }

  auto const rows_res = get_req_typed<NumericType>(args, "rows");
  if(!rows_res)
    return std::unexpected(std::move(rows_res.error()));
  auto const cols_res = get_req_typed<NumericType>(args, "cols");
  if(!cols_res)
    return std::unexpected(std::move(cols_res.error()));

  auto const rows = static_cast<Eigen::Index>(**rows_res);
  auto const cols = static_cast<Eigen::Index>(**cols_res);

  if(rows <= 0 || cols <= 0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "'rows' and 'cols' must be positive integers."
    );
  }

  auto mat = std::make_shared<Eigen::MatrixXd>(rows, cols);

  // array -> matrix (reshape)
  if(has_input) {
    if(auto const* arr_ptr = std::get_if<ArrayType>(&input_it->second)) {
      auto const& vec = (*arr_ptr)->get_vec();
      if(vec.size() != static_cast<std::size_t>(rows * cols)) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "array size ({}) does not match rows * cols ({}).",
          vec.size(),
          rows * cols
        );
      }
      auto idx = 0UZ;
      for(Eigen::Index c = 0; c < cols; ++c) {
        for(Eigen::Index r = 0; r < rows; ++r) {
          if(auto const* num = std::get_if<NumericType>(&vec[idx++]))
            (*mat)(r, c) = *num;
          else
            return make_error(
              ErrorCode::InvalidArgumentType, "array elements must be numeric."
            );
        }
      }
      return RuntimeValue{std::move(mat)};
    }
    return make_error(
      ErrorCode::InvalidArgumentType, "input must be an array for reshaping."
    );
  }

  auto const val_init_res = get_opt_typed<NumericType>(args, "value", 0.0);
  if(!val_init_res)
    return std::unexpected(std::move(val_init_res.error()));

  mat->setConstant(*val_init_res);
  return RuntimeValue{std::move(mat)};
}

[[nodiscard]] auto mat_copy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_typed<MatrixType>(args, "input")
    .transform([](MatrixType const* mat_ptr) {
      return RuntimeValue{std::make_shared<Eigen::MatrixXd>(**mat_ptr)};
    });
}

[[nodiscard]] auto mat_sub_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const mat_res = get_req_typed<MatrixType>(args, "input");
  if(!mat_res)
    return std::unexpected(std::move(mat_res.error()));
  auto const r_res = get_req_typed<NumericType>(args, "r");
  if(!r_res)
    return std::unexpected(std::move(r_res.error()));
  auto const c_res = get_req_typed<NumericType>(args, "c");
  if(!c_res)
    return std::unexpected(std::move(c_res.error()));
  auto const rows_res = get_req_typed<NumericType>(args, "rows");
  if(!rows_res)
    return std::unexpected(std::move(rows_res.error()));
  auto const cols_res = get_req_typed<NumericType>(args, "cols");
  if(!cols_res)
    return std::unexpected(std::move(cols_res.error()));

  auto const& mat_ptr = **mat_res;
  auto const r = static_cast<Eigen::Index>(**r_res);
  auto const c = static_cast<Eigen::Index>(**c_res);
  auto const rows = static_cast<Eigen::Index>(**rows_res);
  auto const cols = static_cast<Eigen::Index>(**cols_res);

  if(
    r < 0 || c < 0 || rows < 0 || cols < 0 || r + rows > mat_ptr->rows() ||
    c + cols > mat_ptr->cols()
  ) {
    return make_error(
      ErrorCode::OutOfBounds, "submatrix dimensions out of bounds."
    );
  }
  Eigen::MatrixXd sub = mat_ptr->block(r, c, rows, cols);
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(sub))};
}

[[nodiscard]] auto transpose_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_typed<MatrixType>(args, "input")
    .transform([](MatrixType const* mat_ptr) {
      return RuntimeValue{
        std::make_shared<Eigen::MatrixXd>((*mat_ptr)->transpose())};
    });
}

[[nodiscard]] auto inverse_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const mat_res = get_req_typed<MatrixType>(args, "input");
  if(!mat_res)
    return std::unexpected(std::move(mat_res.error()));
  auto const& mat_ptr = **mat_res;

  if(mat_ptr->rows() != mat_ptr->cols()) {
    return make_error(
      ErrorCode::DimensionMismatch, "matrix must be square to compute inverse."
    );
  }
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(mat_ptr->inverse())};
}

[[nodiscard]] auto matmul_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const a_res = get_req_typed<MatrixType>(args, "a");
  if(!a_res)
    return std::unexpected(std::move(a_res.error()));
  auto const b_res = get_req_typed<MatrixType>(args, "b");
  if(!b_res)
    return std::unexpected(std::move(b_res.error()));

  auto const& a_ptr = **a_res;
  auto const& b_ptr = **b_res;
  if(a_ptr->cols() != b_ptr->rows()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "matrix inner dimensions must agree ({}x{} vs {}x{}).",
      a_ptr->rows(),
      a_ptr->cols(),
      b_ptr->rows(),
      b_ptr->cols()
    );
  }
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>((*a_ptr) * (*b_ptr))};
}

[[nodiscard]] auto solve_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const a_res = get_req_typed<MatrixType>(args, "a");
  if(!a_res)
    return std::unexpected(std::move(a_res.error()));
  auto const b_res = get_req_typed<MatrixType>(args, "b");
  if(!b_res)
    return std::unexpected(std::move(b_res.error()));

  auto const& a_ptr = **a_res;
  auto const& b_ptr = **b_res;
  if(a_ptr->rows() != b_ptr->rows()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "row dimensions of 'a' ({}) and 'b' ({}) must match.",
      a_ptr->rows(),
      b_ptr->rows()
    );
  }

  Eigen::MatrixXd x = a_ptr->colPivHouseholderQr().solve(*b_ptr);
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(x))};
}

[[nodiscard]] auto eigen_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const mat_res = get_req_typed<MatrixType>(args, "input");
  if(!mat_res)
    return std::unexpected(std::move(mat_res.error()));
  auto const& mat_ptr = **mat_res;

  if(mat_ptr->rows() != mat_ptr->cols()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "matrix must be square for eigen decomposition."
    );
  }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(*mat_ptr);
  if(es.info() != Eigen::Success) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "eigen decomposition failed (matrix might not be symmetric)."
    );
  }
  auto dict = std::make_shared<data_structs::Dict>();
  dict->set(
    "values",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(es.eigenvalues().real())}
  );
  dict->set(
    "vectors",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(es.eigenvectors().real())}
  );
  return RuntimeValue{std::move(dict)};
}

[[nodiscard]] auto svd_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const mat_res = get_req_typed<MatrixType>(args, "input");
  if(!mat_res)
    return std::unexpected(std::move(mat_res.error()));

  Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(
    ***mat_res
  );

  auto dict = std::make_shared<data_structs::Dict>();
  dict->set(
    "u", RuntimeValue{std::make_shared<Eigen::MatrixXd>(svd.matrixU())}
  );
  dict->set(
    "v", RuntimeValue{std::make_shared<Eigen::MatrixXd>(svd.matrixV())}
  );
  dict->set(
    "d", RuntimeValue{std::make_shared<Eigen::MatrixXd>(svd.singularValues())}
  );
  return RuntimeValue{std::move(dict)};
}

// OLS regression model with full econometric diagnostics
[[nodiscard]] auto lm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const x_res = get_req_typed<MatrixType>(args, "x");
  if(!x_res)
    return std::unexpected(std::move(x_res.error()));
  auto const y_res = get_req_typed<MatrixType>(args, "y");
  if(!y_res)
    return std::unexpected(std::move(y_res.error()));
  auto const intercept_res =
    get_opt_typed<BooleanType>(args, "intercept", true);
  if(!intercept_res)
    return std::unexpected(std::move(intercept_res.error()));

  auto const& x_raw_ptr = **x_res;
  auto const& y_ptr = **y_res;
  auto const intercept = *intercept_res;

  if(x_raw_ptr->rows() != y_ptr->rows()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "X ({}) and Y ({}) must have the same number of rows.",
      x_raw_ptr->rows(),
      y_ptr->rows()
    );
  }

  Eigen::MatrixXd x;
  if(intercept) {
    x.resize(x_raw_ptr->rows(), x_raw_ptr->cols() + 1);
    x << Eigen::MatrixXd::Ones(x_raw_ptr->rows(), 1), *x_raw_ptr;
  } else {
    x = *x_raw_ptr;
  }

  auto const n = x.rows();
  auto const k = x.cols();

  if(n <= k) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "not enough observations (n={}) for number of parameters (k={}).",
      n,
      k
    );
  }

  Eigen::MatrixXd beta =
    x.bdcSvd<Eigen::ComputeThinU | Eigen::ComputeThinV>().solve(*y_ptr);

  Eigen::MatrixXd y_hat = x * beta;
  Eigen::MatrixXd residuals = (*y_ptr) - y_hat;

  auto const n_d = static_cast<double>(n);
  auto const k_d = static_cast<double>(k);
  double const df_resid = n_d - k_d;

  double const ss_res = residuals.squaredNorm();
  double const y_mean = y_ptr->mean();
  double const ss_tot = (y_ptr->array() - y_mean).square().sum();
  double const r_squared = (ss_tot > 0.0) ? (1.0 - (ss_res / ss_tot)) : 1.0;
  double const adj_r_squared =
    1.0 - ((1.0 - r_squared) * (n_d - 1.0) / df_resid);

  Eigen::MatrixXd xt_x_inv =
    (x.transpose() * x).completeOrthogonalDecomposition().pseudoInverse();
  double const s_squared = ss_res / df_resid;
  Eigen::MatrixXd se_beta =
    (s_squared * xt_x_inv).diagonal().cwiseMax(0.0).cwiseSqrt();

  // t-statistics and two-sided p-values for each coefficient
  Eigen::MatrixXd t_stats(k, 1);
  Eigen::MatrixXd p_values(k, 1);
  boost::math::students_t_distribution<double, NoThrowPolicy> t_dist(df_resid);

  for(Eigen::Index j = 0; j < k; ++j) {
    double const se = se_beta(j, 0);
    double const b = beta(j, 0);
    if(se > 0.0) {
      double const t_val = b / se;
      t_stats(j, 0) = t_val;
      errno = 0;
      double const p_val =
        2.0 *
        boost::math::cdf(boost::math::complement(t_dist, std::abs(t_val)));
      p_values(j, 0) = (errno == 0) ? p_val : 0.0;
      errno = 0;
    } else {
      t_stats(j, 0) = 0.0;
      p_values(j, 0) = 0.0;
    }
  }

  // overall F-statistic and p-value
  double const df_model = intercept ? (k_d - 1.0) : k_d;
  double f_stat{0.0};
  double f_p_value = 1.0;
  if(df_model > 0.0 && s_squared > 0.0) {
    double const ss_reg = std::max(0.0, ss_tot - ss_res);
    f_stat = (ss_reg / df_model) / s_squared;
    boost::math::fisher_f_distribution<double, NoThrowPolicy> f_dist(
      df_model, df_resid
    );
    errno = 0;
    f_p_value = boost::math::cdf(boost::math::complement(f_dist, f_stat));
    if(errno != 0)
      f_p_value = 0.0;
    errno = 0;
  }

  // information criteria
  constexpr double two_pi_e = 2.0 * std::numbers::pi * std::numbers::e;
  double const sigma2_mle = std::max(1e-300, ss_res / n_d);
  double const log_lik = -0.5 * n_d * std::log(two_pi_e * sigma2_mle);
  double const num_params = k_d + 1.0; // beta + error variance
  double const aic = (2.0 * num_params) - (2.0 * log_lik);
  double const bic = (std::log(n_d) * num_params) - (2.0 * log_lik);

  auto result = std::make_shared<state::data_structs::Dict>();
  result->set(
    "coefficients",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(beta))}
  );
  result->set(
    "standard_errors",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(se_beta))}
  );
  result->set(
    "t_stats",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(t_stats))}
  );
  result->set(
    "p_values",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(p_values))}
  );
  result->set(
    "fitted", RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(y_hat))}
  );
  result->set(
    "residuals",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(residuals))}
  );
  result->set("r_squared", RuntimeValue{r_squared});
  result->set("adj_r_squared", RuntimeValue{adj_r_squared});
  result->set("f_stat", RuntimeValue{f_stat});
  result->set("f_p_value", RuntimeValue{f_p_value});
  result->set("aic", RuntimeValue{aic});
  result->set("bic", RuntimeValue{bic});
  result->set("df_residual", RuntimeValue{df_resid});
  result->set("intercept", RuntimeValue{BooleanType{intercept}});
  return RuntimeValue{std::move(result)};
}

// predicts target values given a trained model dict and feature matrix X
[[nodiscard]] auto predict_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const model_key = args.contains("model") ? std::string_view{"model"}
                                                : std::string_view{"input"};
  auto const model_res = get_req_typed<DictType>(args, model_key);
  if(!model_res)
    return std::unexpected(std::move(model_res.error()));
  auto const x_res = get_req_typed<MatrixType>(args, "x");
  if(!x_res)
    return std::unexpected(std::move(x_res.error()));

  auto const& model = **model_res;
  auto const& x_raw = ***x_res;

  auto const coef_val = model->get("coefficients");
  auto const* beta_ptr = std::get_if<MatrixType>(&coef_val);
  if(!beta_ptr) {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "model dict does not contain a valid 'coefficients' matrix."
    );
  }
  auto const& beta = **beta_ptr;

  bool has_intercept{false};
  if(
    auto const int_val = model->get("intercept");
    auto const* b = std::get_if<BooleanType>(&int_val)
  ) {
    has_intercept = *b;
  } else if(x_raw.cols() + 1 == beta.rows()) {
    has_intercept = true;
  }

  Eigen::MatrixXd x_design;
  if(has_intercept && x_raw.cols() + 1 == beta.rows()) {
    x_design.resize(x_raw.rows(), x_raw.cols() + 1);
    x_design << Eigen::MatrixXd::Ones(x_raw.rows(), 1), x_raw;
  } else {
    x_design = x_raw;
  }

  if(x_design.cols() != beta.rows()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "feature matrix columns ({}) do not match model coefficients ({}).",
      x_design.cols(),
      beta.rows()
    );
  }

  Eigen::MatrixXd y_pred = x_design * beta;
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(y_pred))};
}

[[nodiscard]] auto trace_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_typed<MatrixType>(args, "input")
    .transform([](MatrixType const* mat_ptr) {
      return RuntimeValue{static_cast<NumericType>((*mat_ptr)->trace())};
    });
}

[[nodiscard]] auto nrow_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  if(auto const* mat = std::get_if<MatrixType>(*input_res))
    return RuntimeValue{static_cast<NumericType>((*mat)->rows())};
  if(auto const* df = std::get_if<DataFrameType>(*input_res))
    return RuntimeValue{static_cast<NumericType>((*df)->get_row_count())};

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be a matrix or dataframe."
  );
}

[[nodiscard]] auto ncol_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  if(auto const* mat = std::get_if<MatrixType>(*input_res))
    return RuntimeValue{static_cast<NumericType>((*mat)->cols())};
  if(auto const* df = std::get_if<DataFrameType>(*input_res))
    return RuntimeValue{static_cast<NumericType>((*df)->get_col_count())};

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be a matrix or dataframe."
  );
}
} // namespace state::builtins::linalg