// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <boost/math/distributions/fisher_f.hpp>
#include <boost/math/distributions/chi_squared.hpp>
#include <boost/math/distributions/normal.hpp>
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

struct ExtractedMatrix {
  Eigen::MatrixXd mat;
  std::vector<std::string> col_names;
};

[[nodiscard]] auto extract_numeric_matrix(
  RuntimeValue const& val,
  std::string_view fn_name,
  std::source_location loc = std::source_location::current()
) -> Expected<ExtractedMatrix> {
  if(auto const* m_ptr = std::get_if<MatrixType>(&val)) {
    return ExtractedMatrix{.mat = **m_ptr, .col_names = {}};
  }
  if(auto const* arr_ptr = std::get_if<ArrayType>(&val)) {
    auto const& vec = (*arr_ptr)->get_vec();
    Eigen::MatrixXd mat(static_cast<Eigen::Index>(vec.size()), 1);
    for(std::size_t i = 0UZ; i < vec.size(); ++i) {
      if(auto const* n = std::get_if<NumericType>(&vec[i])) {
        mat(static_cast<Eigen::Index>(i), 0) = *n;
      } else {
        return make_error(
          loc,
          ErrorCode::InvalidArgumentType,
          "array passed to {} must contain only numeric values.",
          fn_name
        );
      }
    }
    return ExtractedMatrix{.mat = std::move(mat), .col_names = {}};
  }
  if(auto const* df_ptr = std::get_if<DataFrameType>(&val)) {
    auto const col_df_res = (*df_ptr)->has_collected()
                              ? Expected<DataFrameType>{*df_ptr}
                              : (*df_ptr)->collect();
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    std::vector<std::vector<double>> num_cols;
    std::vector<std::string> names;
    for(auto const& cn : df->get_col_names()) {
      auto span_res = df->get_column(cn);
      if(!span_res)
        continue;
      auto const& span = span_res.value();
      std::vector<double> col_vals;
      col_vals.reserve(span.size());
      bool ok{true};
      for(auto const& v : span) {
        if(auto const* n = std::get_if<NumericType>(&v)) {
          col_vals.push_back(*n);
        } else {
          ok = false;
          break;
        }
      }
      if(ok && !col_vals.empty()) {
        num_cols.push_back(std::move(col_vals));
        names.push_back(cn);
      }
    }
    if(num_cols.empty()) {
      return make_error(
        loc,
        ErrorCode::InvalidArgumentType,
        "DataFrame passed to {} contains no purely numeric columns.",
        fn_name
      );
    }
    Eigen::MatrixXd mat(
      static_cast<Eigen::Index>(num_cols[0].size()),
      static_cast<Eigen::Index>(num_cols.size())
    );
    for(std::size_t c = 0UZ; c < num_cols.size(); ++c) {
      for(std::size_t r = 0UZ; r < num_cols[c].size(); ++r) {
        mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
          num_cols[c][r];
      }
    }
    return ExtractedMatrix{
      .mat = std::move(mat), .col_names = std::move(names)
    };
  }
  return make_error(
    loc,
    ErrorCode::InvalidArgumentType,
    "{} requires a numeric matrix or dataframe.",
    fn_name
  );
}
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
  double f_p_value{1.0};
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

  auto const type_res = get_opt_typed<StringType>(args, "type", "response");
  if(!type_res)
    return std::unexpected(std::move(type_res.error()));
  auto const thresh_res = get_opt_typed<NumericType>(args, "threshold", 0.5);
  if(!thresh_res)
    return std::unexpected(std::move(thresh_res.error()));

  if(
    *type_res != "response" && *type_res != "link" && *type_res != "class"
  ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "predict 'type' must be 'response', 'link', or 'class'."
    );
  }

  Eigen::MatrixXd y_pred = x_design * beta;
  bool is_binomial_glm{false};
  if(
    auto const mt_val = model->get("model_type");
    auto const* mt_str = std::get_if<StringType>(&mt_val)
  ) {
    is_binomial_glm = (*mt_str == "glm_binomial");
  }

  if(is_binomial_glm) {
    if(*type_res == "response" || *type_res == "class") {
      for(Eigen::Index i = 0; i < y_pred.rows(); ++i) {
        for(Eigen::Index j = 0; j < y_pred.cols(); ++j) {
          double const eta = y_pred(i, j);
          double const prob =
            (eta >= 0.0)
              ? (1.0 / (1.0 + std::exp(-eta)))
              : (std::exp(eta) / (1.0 + std::exp(eta)));
          y_pred(i, j) =
            (*type_res == "class") ? ((prob >= *thresh_res) ? 1.0 : 0.0) : prob;
        }
      }
    }
  } else if(*type_res == "class") {
    for(Eigen::Index i = 0; i < y_pred.rows(); ++i) {
      for(Eigen::Index j = 0; j < y_pred.cols(); ++j) {
        y_pred(i, j) = (y_pred(i, j) >= *thresh_res) ? 1.0 : 0.0;
      }
    }
  }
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

// Generalized Linear Model (IRLS for binomial logistic regression; gaussian -> OLS)
[[nodiscard]] auto glm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const family_res =
    get_opt_typed<StringType>(args, "family", "binomial");
  if(!family_res)
    return std::unexpected(std::move(family_res.error()));

  if(*family_res != "binomial" && *family_res != "gaussian") {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "glm 'family' must be 'binomial' or 'gaussian'."
    );
  }
  if(*family_res == "gaussian") {
    return lm_fn(args);
  }

  auto const x_arg = get_req_arg(args, "x");
  if(!x_arg)
    return std::unexpected(std::move(x_arg.error()));
  auto const y_arg = get_req_arg(args, "y");
  if(!y_arg)
    return std::unexpected(std::move(y_arg.error()));

  auto x_ext = extract_numeric_matrix(**x_arg, "glm");
  if(!x_ext)
    return std::unexpected(std::move(x_ext.error()));
  auto y_ext = extract_numeric_matrix(**y_arg, "glm");
  if(!y_ext)
    return std::unexpected(std::move(y_ext.error()));

  auto const intercept_res =
    get_opt_typed<BooleanType>(args, "intercept", true);
  if(!intercept_res)
    return std::unexpected(std::move(intercept_res.error()));
  auto const max_iter_res =
    get_opt_typed<NumericType>(args, "max_iter", 100.0);
  if(!max_iter_res)
    return std::unexpected(std::move(max_iter_res.error()));
  auto const tol_res = get_opt_typed<NumericType>(args, "tol", 1e-8);
  if(!tol_res)
    return std::unexpected(std::move(tol_res.error()));

  auto const& x_raw = x_ext->mat;
  auto const& y_mat = y_ext->mat;
  bool const intercept = *intercept_res;
  int const max_iter = std::max(1, static_cast<int>(*max_iter_res));
  double const tol = std::max(1e-15, *tol_res);

  if(x_raw.rows() != y_mat.rows() || y_mat.cols() != 1) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "glm requires 'x' ({} rows) and 'y' ({}x{}) to have matching row counts and 1 target column.",
      x_raw.rows(),
      y_mat.rows(),
      y_mat.cols()
    );
  }

  Eigen::VectorXd y = y_mat.col(0);
  for(Eigen::Index i = 0; i < y.size(); ++i) {
    if(y(i) < 0.0 || y(i) > 1.0) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "binomial glm response 'y' values must be in [0, 1] (got {} at row {}).",
        y(i),
        i
      );
    }
  }

  Eigen::MatrixXd x;
  if(intercept) {
    x.resize(x_raw.rows(), x_raw.cols() + 1);
    x << Eigen::MatrixXd::Ones(x_raw.rows(), 1), x_raw;
  } else {
    x = x_raw;
  }

  auto const n = x.rows();
  auto const k = x.cols();
  if(n <= k) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "not enough observations (n={}) for number of parameters (k={}) in glm.",
      n,
      k
    );
  }

  auto binomial_deviance = [&](Eigen::VectorXd const& mu_vec) -> double {
    double dev{0.0};
    for(Eigen::Index i = 0; i < n; ++i) {
      double const yi = y(i);
      double const mi = std::clamp(mu_vec(i), 1e-15, 1.0 - 1e-15);
      if(yi > 0.0)
        dev += 2.0 * yi * std::log(yi / mi);
      if(yi < 1.0)
        dev += 2.0 * (1.0 - yi) * std::log((1.0 - yi) / (1.0 - mi));
    }
    return dev;
  };

  // R binomial()$initialize: mu = (y + 0.5) / 2, eta = log(mu / (1 - mu))
  Eigen::VectorXd mu(n);
  Eigen::VectorXd eta(n);
  for(Eigen::Index i = 0; i < n; ++i) {
    mu(i) = (y(i) + 0.5) * 0.5;
    eta(i) = std::log(mu(i) / (1.0 - mu(i)));
  }

  Eigen::VectorXd beta = Eigen::VectorXd::Zero(k);
  Eigen::VectorXd w(n);
  Eigen::VectorXd z(n);
  double dev_old = binomial_deviance(mu);
  bool converged{false};
  int iter_used{0};

  for(int iter = 1; iter <= max_iter; ++iter) {
    iter_used = iter;
    for(Eigen::Index i = 0; i < n; ++i) {
      double const wi = std::max(1e-12, mu(i) * (1.0 - mu(i)));
      w(i) = wi;
      z(i) = eta(i) + ((y(i) - mu(i)) / wi);
    }

    Eigen::MatrixXd xtwx = x.transpose() * w.asDiagonal() * x;
    Eigen::VectorXd xtwz = x.transpose() * w.cwiseProduct(z);
    beta = xtwx.completeOrthogonalDecomposition().solve(xtwz);

    eta = x * beta;
    for(Eigen::Index i = 0; i < n; ++i) {
      double const ei = eta(i);
      double const p =
        (ei >= 0.0) ? (1.0 / (1.0 + std::exp(-ei)))
                    : (std::exp(ei) / (1.0 + std::exp(ei)));
      mu(i) = std::clamp(p, 1e-15, 1.0 - 1e-15);
    }

    double const dev_new = binomial_deviance(mu);
    if((std::abs(dev_new - dev_old) / (0.1 + std::abs(dev_new))) < tol) {
      dev_old = dev_new;
      converged = true;
      break;
    }
    dev_old = dev_new;
  }

  for(Eigen::Index i = 0; i < n; ++i) {
    w(i) = std::max(1e-12, mu(i) * (1.0 - mu(i)));
  }
  Eigen::MatrixXd cov_beta =
    (x.transpose() * w.asDiagonal() * x)
      .completeOrthogonalDecomposition()
      .pseudoInverse();
  Eigen::MatrixXd se_beta = cov_beta.diagonal().cwiseMax(0.0).cwiseSqrt();

  Eigen::MatrixXd z_stats(k, 1);
  Eigen::MatrixXd p_values(k, 1);
  Eigen::MatrixXd odds_ratios(k, 1);
  boost::math::normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);

  for(Eigen::Index j = 0; j < k; ++j) {
    double const b = beta(j);
    double const se = se_beta(j, 0);
    odds_ratios(j, 0) = std::exp(b);
    if(se > 0.0) {
      double const zv = b / se;
      z_stats(j, 0) = zv;
      errno = 0;
      double const pv =
        2.0 * boost::math::cdf(boost::math::complement(norm_dist, std::abs(zv)));
      p_values(j, 0) = (errno == 0) ? pv : 0.0;
      errno = 0;
    } else {
      z_stats(j, 0) = 0.0;
      p_values(j, 0) = 1.0;
    }
  }

  auto const n_d = static_cast<double>(n);
  auto const k_d = static_cast<double>(k);
  double const df_resid = n_d - k_d;
  double const df_null = intercept ? (n_d - 1.0) : n_d;
  double const mu_null_scalar =
    intercept ? std::clamp(y.mean(), 1e-15, 1.0 - 1e-15) : 0.5;
  Eigen::VectorXd const mu_null =
    Eigen::VectorXd::Constant(n, mu_null_scalar);
  double const null_dev = binomial_deviance(mu_null);
  double const res_dev = dev_old;
  double const pseudo_r2 =
    (null_dev > 0.0) ? (1.0 - (res_dev / null_dev)) : 0.0;

  double const lr_stat = std::max(0.0, null_dev - res_dev);
  double const lr_df = std::max(1.0, df_null - df_resid);
  boost::math::chi_squared_distribution<double, NoThrowPolicy> chi_dist(lr_df);
  errno = 0;
  double const lr_p =
    boost::math::cdf(boost::math::complement(chi_dist, lr_stat));
  errno = 0;

  double const aic = res_dev + (2.0 * k_d);
  double const bic = res_dev + (std::log(n_d) * k_d);

  Eigen::MatrixXd beta_mat = beta;
  Eigen::MatrixXd fitted_mat = mu;
  Eigen::MatrixXd resid_mat = y - mu;

  auto result = std::make_shared<state::data_structs::Dict>();
  result->set("model_type", RuntimeValue{StringType{"glm_binomial"}});
  result->set(
    "coefficients",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(beta_mat))}
  );
  result->set(
    "standard_errors",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(se_beta))}
  );
  result->set(
    "z_stats",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(z_stats))}
  );
  result->set(
    "p_values",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(p_values))}
  );
  result->set(
    "odds_ratios",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(odds_ratios))}
  );
  result->set(
    "fitted",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(fitted_mat))}
  );
  result->set(
    "residuals",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(resid_mat))}
  );
  result->set("null_deviance", RuntimeValue{null_dev});
  result->set("residual_deviance", RuntimeValue{res_dev});
  result->set("pseudo_r_squared", RuntimeValue{pseudo_r2});
  result->set("lr_stat", RuntimeValue{lr_stat});
  result->set("lr_p_value", RuntimeValue{lr_p});
  result->set("aic", RuntimeValue{aic});
  result->set("bic", RuntimeValue{bic});
  result->set("df_null", RuntimeValue{df_null});
  result->set("df_residual", RuntimeValue{df_resid});
  result->set("iterations", RuntimeValue{static_cast<double>(iter_used)});
  result->set("converged", RuntimeValue{BooleanType{converged}});
  result->set("intercept", RuntimeValue{BooleanType{intercept}});
  return RuntimeValue{std::move(result)};
}

// L2-penalized Ridge Regression
[[nodiscard]] auto ridge_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const x_arg = get_req_arg(args, "x");
  if(!x_arg)
    return std::unexpected(std::move(x_arg.error()));
  auto const y_arg = get_req_arg(args, "y");
  if(!y_arg)
    return std::unexpected(std::move(y_arg.error()));

  auto x_ext = extract_numeric_matrix(**x_arg, "ridge");
  if(!x_ext)
    return std::unexpected(std::move(x_ext.error()));
  auto y_ext = extract_numeric_matrix(**y_arg, "ridge");
  if(!y_ext)
    return std::unexpected(std::move(y_ext.error()));

  auto const lambda_res = get_opt_typed<NumericType>(args, "lambda", 1.0);
  if(!lambda_res)
    return std::unexpected(std::move(lambda_res.error()));
  auto const intercept_res =
    get_opt_typed<BooleanType>(args, "intercept", true);
  if(!intercept_res)
    return std::unexpected(std::move(intercept_res.error()));

  double const lambda = *lambda_res;
  if(lambda < 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "ridge 'lambda' penalty must be non-negative."
    );
  }

  auto const& x_raw = x_ext->mat;
  auto const& y_mat = y_ext->mat;
  bool const intercept = *intercept_res;

  if(x_raw.rows() != y_mat.rows()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "X ({}) and Y ({}) must have the same number of rows in ridge.",
      x_raw.rows(),
      y_mat.rows()
    );
  }

  Eigen::MatrixXd x;
  if(intercept) {
    x.resize(x_raw.rows(), x_raw.cols() + 1);
    x << Eigen::MatrixXd::Ones(x_raw.rows(), 1), x_raw;
  } else {
    x = x_raw;
  }

  auto const n = x.rows();
  auto const k = x.cols();
  if(n <= 1) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "ridge requires at least 2 observations."
    );
  }

  Eigen::MatrixXd pen = Eigen::MatrixXd::Identity(k, k) * lambda;
  if(intercept) {
    pen(0, 0) = 0.0; // do not penalize intercept
  }

  Eigen::MatrixXd xtx = x.transpose() * x;
  Eigen::MatrixXd xtx_pen_inv =
    (xtx + pen).completeOrthogonalDecomposition().pseudoInverse();
  Eigen::MatrixXd beta = xtx_pen_inv * (x.transpose() * y_mat);

  Eigen::MatrixXd y_hat = x * beta;
  Eigen::MatrixXd residuals = y_mat - y_hat;

  auto const n_d = static_cast<double>(n);
  double const eff_df = (xtx_pen_inv * xtx).trace();
  double const df_resid = std::max(1.0, n_d - eff_df);

  double const ss_res = residuals.squaredNorm();
  double const y_mean = y_mat.mean();
  double const ss_tot = (y_mat.array() - y_mean).square().sum();
  double const r_squared = (ss_tot > 0.0) ? (1.0 - (ss_res / ss_tot)) : 1.0;
  double const adj_r_squared =
    1.0 - ((1.0 - r_squared) * (n_d - 1.0) / df_resid);

  double const s_squared = ss_res / df_resid;
  Eigen::MatrixXd cov_beta = s_squared * (xtx_pen_inv * xtx * xtx_pen_inv);
  Eigen::MatrixXd se_beta = cov_beta.diagonal().cwiseMax(0.0).cwiseSqrt();

  auto result = std::make_shared<state::data_structs::Dict>();
  result->set("model_type", RuntimeValue{StringType{"ridge"}});
  result->set(
    "coefficients",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(beta))}
  );
  result->set(
    "standard_errors",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(se_beta))}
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
  result->set("effective_df", RuntimeValue{eff_df});
  result->set("df_residual", RuntimeValue{df_resid});
  result->set("lambda", RuntimeValue{lambda});
  result->set("intercept", RuntimeValue{BooleanType{intercept}});
  return RuntimeValue{std::move(result)};
}

// Variance Inflation Factor (VIF) for multicollinearity diagnostics
[[nodiscard]] auto vif_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  auto ext = extract_numeric_matrix(**input_res, "vif");
  if(!ext)
    return std::unexpected(std::move(ext.error()));

  auto const& mat = ext->mat;
  auto const n = mat.rows();
  auto const p = mat.cols();
  if(p < 2 || n <= p) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "vif requires at least 2 predictor columns and n > p (got {}x{}).",
      n,
      p
    );
  }

  auto vif_arr = std::make_shared<state::data_structs::Array>();
  auto r2_arr = std::make_shared<state::data_structs::Array>();
  auto tol_arr = std::make_shared<state::data_structs::Array>();
  double max_vif{0.0};

  for(Eigen::Index j = 0; j < p; ++j) {
    Eigen::VectorXd y_j = mat.col(j);
    Eigen::MatrixXd x_others(n, p);
    x_others.col(0).setOnes();
    Eigen::Index col_idx = 1;
    for(Eigen::Index c = 0; c < p; ++c) {
      if(c == j)
        continue;
      x_others.col(col_idx++) = mat.col(c);
    }

    Eigen::VectorXd beta_j =
      x_others.bdcSvd<Eigen::ComputeThinU | Eigen::ComputeThinV>().solve(y_j);
    Eigen::VectorXd resid_j = y_j - (x_others * beta_j);
    double const ss_res = resid_j.squaredNorm();
    double const y_mean = y_j.mean();
    double const ss_tot = (y_j.array() - y_mean).square().sum();
    double const r2 =
      (ss_tot > 0.0) ? std::clamp(1.0 - (ss_res / ss_tot), 0.0, 1.0) : 0.0;
    double const tolerance = 1.0 - r2;
    double const vif_val =
      (tolerance > 1e-12) ? (1.0 / tolerance)
                          : std::numeric_limits<double>::infinity();

    vif_arr->push(RuntimeValue{vif_val});
    r2_arr->push(RuntimeValue{r2});
    tol_arr->push(RuntimeValue{tolerance});
    max_vif = std::max(max_vif, vif_val);
  }

  auto res = std::make_shared<state::data_structs::Dict>();
  if(!ext->col_names.empty()) {
    auto cols_arr = std::make_shared<state::data_structs::Array>();
    for(std::size_t j = 0UZ; j < ext->col_names.size(); ++j) {
      cols_arr->push(RuntimeValue{ext->col_names[j]});
      res->set(ext->col_names[j], vif_arr->get_vec()[j]);
    }
    res->set("columns", RuntimeValue{std::move(cols_arr)});
  }
  res->set("vif", RuntimeValue{std::move(vif_arr)});
  res->set("r_squared", RuntimeValue{std::move(r2_arr)});
  res->set("tolerance", RuntimeValue{std::move(tol_arr)});
  res->set("max_vif", RuntimeValue{max_vif});
  res->set(
    "has_multicollinearity", RuntimeValue{BooleanType{max_vif >= 5.0}}
  );
  return RuntimeValue{std::move(res)};
}

// Principal Component Analysis (PCA) via SVD
[[nodiscard]] auto pca_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  auto ext = extract_numeric_matrix(**input_res, "pca");
  if(!ext)
    return std::unexpected(std::move(ext.error()));

  auto const center_res = get_opt_typed<BooleanType>(args, "center", true);
  if(!center_res)
    return std::unexpected(std::move(center_res.error()));
  auto const scale_res = get_opt_typed<BooleanType>(args, "scale", true);
  if(!scale_res)
    return std::unexpected(std::move(scale_res.error()));
  auto const ncomp_res =
    get_opt_typed<NumericType>(args, "n_components", -1.0);
  if(!ncomp_res)
    return std::unexpected(std::move(ncomp_res.error()));

  Eigen::MatrixXd x = ext->mat;
  auto const n = x.rows();
  auto const p = x.cols();
  if(n < 2 || p < 1) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "pca requires at least 2 observations and 1 feature."
    );
  }

  auto const n_d = static_cast<double>(n);
  if(*center_res) {
    Eigen::RowVectorXd means = x.colwise().mean();
    x.rowwise() -= means;
  }
  if(*scale_res) {
    for(Eigen::Index c = 0; c < p; ++c) {
      double const mean_c = *center_res ? 0.0 : x.col(c).mean();
      double const sq = (x.col(c).array() - mean_c).square().sum();
      double const sd_c = std::sqrt(sq / (n_d - 1.0));
      if(sd_c <= 0.0) {
        return make_error(
          ErrorCode::InvalidArgumentValue,
          "pca cannot scale constant column {} (standard deviation is 0).",
          c
        );
      }
      x.col(c) /= sd_c;
    }
  }

  Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(
    x
  );
  Eigen::MatrixXd u = svd.matrixU();
  Eigen::MatrixXd v = svd.matrixV();
  Eigen::VectorXd s = svd.singularValues();

  auto const max_k = std::min(n, p);
  // Deterministic sign convention (matches scikit-learn PCA):
  // make largest-magnitude loading in each column of V positive
  for(Eigen::Index k = 0; k < max_k; ++k) {
    Eigen::Index max_row = 0;
    v.col(k).cwiseAbs().maxCoeff(&max_row);
    if(v(max_row, k) < 0.0) {
      v.col(k) = -v.col(k);
      u.col(k) = -u.col(k);
    }
  }

  Eigen::Index n_comp = max_k;
  if(*ncomp_res > 0.0) {
    n_comp = std::clamp(
      static_cast<Eigen::Index>(*ncomp_res), Eigen::Index{1}, max_k
    );
  }

  Eigen::VectorXd eig_vals = s.array().square() / (n_d - 1.0);
  double const total_var = eig_vals.sum();

  auto sdev_arr = std::make_shared<state::data_structs::Array>();
  auto var_arr = std::make_shared<state::data_structs::Array>();
  auto ratio_arr = std::make_shared<state::data_structs::Array>();
  auto cum_arr = std::make_shared<state::data_structs::Array>();
  double cum_ratio{0.0};

  for(Eigen::Index k = 0; k < n_comp; ++k) {
    double const ev = eig_vals(k);
    double const ratio = (total_var > 0.0) ? (ev / total_var) : 0.0;
    cum_ratio += ratio;
    sdev_arr->push(RuntimeValue{std::sqrt(ev)});
    var_arr->push(RuntimeValue{ev});
    ratio_arr->push(RuntimeValue{ratio});
    cum_arr->push(RuntimeValue{cum_ratio});
  }

  Eigen::MatrixXd loadings = v.leftCols(n_comp);
  Eigen::MatrixXd scores = x * loadings;

  auto res = std::make_shared<state::data_structs::Dict>();
  res->set(
    "scores", RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(scores))}
  );
  res->set(
    "loadings",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(loadings))}
  );
  res->set("sdev", RuntimeValue{std::move(sdev_arr)});
  res->set("explained_variance", RuntimeValue{std::move(var_arr)});
  res->set("explained_variance_ratio", RuntimeValue{std::move(ratio_arr)});
  res->set("cumulative_variance_ratio", RuntimeValue{std::move(cum_arr)});
  res->set("n_components", RuntimeValue{static_cast<double>(n_comp)});
  return RuntimeValue{std::move(res)};
}

// K-Means clustering with deterministic quantile / farthest-first initialization
[[nodiscard]] auto kmeans_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const k_res = get_req_typed<NumericType>(args, "k");
  if(!k_res)
    return std::unexpected(std::move(k_res.error()));
  auto const max_iter_res =
    get_opt_typed<NumericType>(args, "max_iter", 100.0);
  if(!max_iter_res)
    return std::unexpected(std::move(max_iter_res.error()));
  auto const tol_res = get_opt_typed<NumericType>(args, "tol", 1e-6);
  if(!tol_res)
    return std::unexpected(std::move(tol_res.error()));

  auto ext = extract_numeric_matrix(**input_res, "kmeans");
  if(!ext)
    return std::unexpected(std::move(ext.error()));

  auto const& mat = ext->mat;
  auto const n = mat.rows();
  auto const p = mat.cols();
  auto const k = static_cast<Eigen::Index>(**k_res);
  int const max_iter = std::max(1, static_cast<int>(*max_iter_res));
  double const tol = std::max(1e-12, *tol_res);

  if(k < 2 || k > n) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "kmeans 'k' ({}) must be between 2 and number of observations ({}).",
      k,
      n
    );
  }

  // Sort row indices along first feature for deterministic quantile seeding
  std::vector<Eigen::Index> sorted_idx(static_cast<std::size_t>(n));
  std::iota(sorted_idx.begin(), sorted_idx.end(), Eigen::Index{0});
  std::ranges::sort(sorted_idx, [&](Eigen::Index a, Eigen::Index b) {
    for(Eigen::Index c = 0; c < p; ++c) {
      if(mat(a, c) != mat(b, c))
        return mat(a, c) < mat(b, c);
    }
    return a < b;
  });

  auto run_lloyd = [&](Eigen::MatrixXd centroids)
    -> std::tuple<Eigen::MatrixXd, std::vector<Eigen::Index>, double, int> {
    std::vector<Eigen::Index> labels(static_cast<std::size_t>(n), 0);
    int iters{0};
    for(int iter = 1; iter <= max_iter; ++iter) {
      iters = iter;
      for(Eigen::Index i = 0; i < n; ++i) {
        auto best_dist = std::numeric_limits<double>::infinity();
        Eigen::Index best_c = 0;
        for(Eigen::Index c = 0; c < k; ++c) {
          double const d = (mat.row(i) - centroids.row(c)).squaredNorm();
          if(d < best_dist) {
            best_dist = d;
            best_c = c;
          }
        }
        labels[static_cast<std::size_t>(i)] = best_c;
      }

      Eigen::MatrixXd new_centroids = Eigen::MatrixXd::Zero(k, p);
      std::vector<Eigen::Index> counts(static_cast<std::size_t>(k), 0);
      for(Eigen::Index i = 0; i < n; ++i) {
        auto const cid = labels[static_cast<std::size_t>(i)];
        new_centroids.row(cid) += mat.row(i);
        ++counts[static_cast<std::size_t>(cid)];
      }
      for(Eigen::Index c = 0; c < k; ++c) {
        if(counts[static_cast<std::size_t>(c)] > 0) {
          new_centroids.row(c) /=
            static_cast<double>(counts[static_cast<std::size_t>(c)]);
        } else {
          new_centroids.row(c) = centroids.row(c);
        }
      }

      double const shift = (new_centroids - centroids).norm();
      centroids = std::move(new_centroids);
      if(shift <= tol)
        break;
    }

    double inertia{0.0};
    for(Eigen::Index i = 0; i < n; ++i) {
      auto const cid = labels[static_cast<std::size_t>(i)];
      inertia += (mat.row(i) - centroids.row(cid)).squaredNorm();
    }
    return {std::move(centroids), std::move(labels), inertia, iters};
  };

  // Quantile centers along sorted observations
  Eigen::MatrixXd init_q(k, p);
  for(Eigen::Index c = 0; c < k; ++c) {
    auto const pos = static_cast<std::size_t>(((2 * c) + 1) * n) /
                     static_cast<std::size_t>(2 * k);
    init_q.row(c) = mat.row(sorted_idx[std::min(pos, sorted_idx.size() - 1UZ)]);
  }
  auto [best_centroids, best_labels, best_inertia, best_iters] =
    run_lloyd(std::move(init_q));

  // Farthest-first traversal from minimum & median points
  for(Eigen::Index start_seed : {sorted_idx.front(), sorted_idx[sorted_idx.size() / 2UZ]}) {
    Eigen::MatrixXd init_ff(k, p);
    init_ff.row(0) = mat.row(start_seed);
    std::vector<double> min_dist(
      static_cast<std::size_t>(n), std::numeric_limits<double>::infinity()
    );
    for(Eigen::Index c = 1; c < k; ++c) {
      Eigen::Index farthest_idx = 0;
      double max_d{-1.0};
      for(Eigen::Index i = 0; i < n; ++i) {
        double const d = (mat.row(i) - init_ff.row(c - 1)).squaredNorm();
        min_dist[static_cast<std::size_t>(i)] =
          std::min(min_dist[static_cast<std::size_t>(i)], d);
        if(min_dist[static_cast<std::size_t>(i)] > max_d) {
          max_d = min_dist[static_cast<std::size_t>(i)];
          farthest_idx = i;
        }
      }
      init_ff.row(c) = mat.row(farthest_idx);
    }
    auto [c_ff, l_ff, in_ff, it_ff] = run_lloyd(std::move(init_ff));
    if(in_ff + 1e-12 < best_inertia) {
      best_centroids = std::move(c_ff);
      best_labels = std::move(l_ff);
      best_inertia = in_ff;
      best_iters = it_ff;
    }
  }

  // Canonicalize cluster ordering by ascending centroid coordinates
  std::vector<Eigen::Index> c_order(static_cast<std::size_t>(k));
  std::iota(c_order.begin(), c_order.end(), Eigen::Index{0});
  std::ranges::sort(c_order, [&](Eigen::Index a, Eigen::Index b) {
    for(Eigen::Index col = 0; col < p; ++col) {
      if(best_centroids(a, col) != best_centroids(b, col))
        return best_centroids(a, col) < best_centroids(b, col);
    }
    return a < b;
  });

  std::vector<Eigen::Index> old_to_new(static_cast<std::size_t>(k));
  Eigen::MatrixXd canon_centroids(k, p);
  for(Eigen::Index new_c = 0; new_c < k; ++new_c) {
    Eigen::Index const old_c = c_order[static_cast<std::size_t>(new_c)];
    old_to_new[static_cast<std::size_t>(old_c)] = new_c;
    canon_centroids.row(new_c) = best_centroids.row(old_c);
  }

  auto clusters_arr = std::make_shared<state::data_structs::Array>();
  std::vector<double> cluster_counts(static_cast<std::size_t>(k), 0.0);
  for(Eigen::Index i = 0; i < n; ++i) {
    Eigen::Index const new_c =
      old_to_new[static_cast<std::size_t>(best_labels[static_cast<std::size_t>(i)])];
    clusters_arr->push(RuntimeValue{static_cast<double>(new_c)});
    cluster_counts[static_cast<std::size_t>(new_c)] += 1.0;
  }

  auto counts_arr = std::make_shared<state::data_structs::Array>();
  for(double const cnt : cluster_counts)
    counts_arr->push(RuntimeValue{cnt});

  Eigen::RowVectorXd grand_mean = mat.colwise().mean();
  double const totss = (mat.rowwise() - grand_mean).squaredNorm();
  double const betweenss = std::max(0.0, totss - best_inertia);
  double const r_sq = (totss > 0.0) ? (betweenss / totss) : 1.0;

  auto res = std::make_shared<state::data_structs::Dict>();
  res->set("clusters", RuntimeValue{std::move(clusters_arr)});
  res->set(
    "centroids",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(canon_centroids))}
  );
  res->set("inertia", RuntimeValue{best_inertia});
  res->set("tot_withinss", RuntimeValue{best_inertia});
  res->set("betweenss", RuntimeValue{betweenss});
  res->set("totss", RuntimeValue{totss});
  res->set("r_squared", RuntimeValue{r_sq});
  res->set("counts", RuntimeValue{std::move(counts_arr)});
  res->set("iterations", RuntimeValue{static_cast<double>(best_iters)});
  return RuntimeValue{std::move(res)};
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