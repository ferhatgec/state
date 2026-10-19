// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
#include <Eigen/SVD>
export module builtins:linalg;

import state;
import std;

using namespace state::runtime_value;

namespace state::builtins::linalg {

namespace {
[[nodiscard]] auto get_opt_bool(
  ArgsMap const& args, std::string_view key, bool default_val
) -> bool {
  if(auto it = args.find(std::string(key)); it != args.end()) {
    if(auto const* val = std::get_if<BooleanType>(&it->second))
      return *val;
  }
  return default_val;
}

[[nodiscard]] auto get_req_matrix_ptr(
  ArgsMap const& args, std::string_view key, std::string_view fn_name
) -> std::shared_ptr<Eigen::MatrixXd> {
  if(auto it = args.find(std::string(key)); it != args.end()) {
    if(auto const* val = std::get_if<MatrixType>(&it->second))
      return *val;
    throw std::runtime_error(
      std::format("{} error: argument '{}' must be a matrix.", fn_name, key)
    );
  }
  throw std::runtime_error(
    std::format("{} error: missing required argument '{}'.", fn_name, key)
  );
}
} // namespace
} // namespace state::builtins::linalg

export namespace state::builtins::linalg {

[[nodiscard]] auto matrix_fn(ArgsMap const& args) -> RuntimeValue {
  auto const has_input = args.contains("input");
  auto const has_dims = args.contains("rows") && args.contains("cols");

  // matrix() as a cast function.
  if(has_input && !has_dims) {
    auto const& val = args.at("input");

    if(std::holds_alternative<MatrixType>(val))
      return val;

    // array -> nx1 column matrix
    if(auto const* arr_ptr = std::get_if<ArrayType>(&val)) {
      auto const& vec = (*arr_ptr)->get_vec();
      auto const rows = static_cast<long>(vec.size());
      auto mat = std::make_shared<Eigen::MatrixXd>(rows, 1);
      for(auto i{0UZ}; i < rows; ++i) {
        if(auto const* num = std::get_if<NumericType>(&vec[i]))
          (*mat)(i, 0) = *num;
        else
          throw std::runtime_error(
            "matrix error: Array must contain only numeric values."
          );
      }
      return RuntimeValue{mat};
    }

    // dataframe -> nxm matrix
    if(auto const* df_ptr = std::get_if<DataFrameType>(&val)) {
      auto const df = *df_ptr;
      auto const rows = static_cast<long>(df->get_row_count());
      auto const cols = static_cast<long>(df->get_col_count());
      auto mat = std::make_shared<Eigen::MatrixXd>(rows, cols);
      auto const& col_names = df->get_col_names();

      for(auto c{0UZ}; c < cols; ++c) {
        auto const& column_data = df->get_column(col_names[c]);
        for(auto r{0UZ}; r < rows; ++r) {
          if(auto const* num = std::get_if<NumericType>(&column_data[r]))
            (*mat)(r, c) = *num;
          else
            throw std::runtime_error(
              std::format(
                "matrix error: DataFrame non-numeric value in '{}'.",
                col_names[c]
              )
            );
        }
      }
      return RuntimeValue{mat};
    }

    throw std::runtime_error(
      "matrix error: input must be numeric array or dataframe to cast."
    );
  }

  // matrix create or reshape
  if(!has_dims) {
    throw std::runtime_error(
      "matrix error: 'rows' and 'cols' are required if not casting."
    );
  }

  auto const rows = static_cast<long>(std::get<NumericType>(args.at("rows")));
  auto const cols = static_cast<long>(std::get<NumericType>(args.at("cols")));
  auto mat = std::make_shared<Eigen::MatrixXd>(rows, cols);

  // array -> matrix (reshape)
  if(has_input) {
    if(auto const* arr_ptr = std::get_if<ArrayType>(&args.at("input"))) {
      auto const& vec = (*arr_ptr)->get_vec();
      if(vec.size() != static_cast<size_t>(rows * cols)) {
        throw std::runtime_error(
          "matrix error: array size does not match rows * cols."
        );
      }
      auto idx{0UZ};
      for(auto c{0UZ}; c < cols; ++c) {
        for(auto r{0UZ}; r < rows; ++r) {
          if(auto const* num = std::get_if<NumericType>(&vec[idx++]))
            (*mat)(r, c) = *num;
          else
            throw std::runtime_error("matrix error: Array must be numeric.");
        }
      }
      return RuntimeValue{mat};
    }
    throw std::runtime_error(
      "matrix error: input must be an array for reshaping."
    );
  }
  // matrix creation. defaults to NumericType{0.0}
  NumericType val_init{0.0};
  if(
    args.contains("value") &&
    std::holds_alternative<NumericType>(args.at("value"))
  ) {
    val_init = std::get<NumericType>(args.at("value"));
  }
  mat->setConstant(val_init);
  return RuntimeValue{mat};
}

[[nodiscard]] auto mat_copy_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "mat_copy");
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(*mat_ptr)};
}

[[nodiscard]] auto mat_sub_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "mat_sub");
  auto const r = static_cast<long>(std::get<NumericType>(args.at("r")));
  auto const c = static_cast<long>(std::get<NumericType>(args.at("c")));
  auto const rows = static_cast<long>(std::get<NumericType>(args.at("rows")));
  auto const cols = static_cast<long>(std::get<NumericType>(args.at("cols")));

  if(
    r < 0 || c < 0 || r + rows > mat_ptr->rows() || c + cols > mat_ptr->cols()
  ) {
    throw std::runtime_error(
      "mat_sub error: submatrix dimensions out of bounds."
    );
  }
  Eigen::MatrixXd sub = mat_ptr->block(r, c, rows, cols);
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(sub))};
}

[[nodiscard]] auto transpose_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "transpose");
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(mat_ptr->transpose())};
}

[[nodiscard]] auto inverse_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "inverse");
  if(mat_ptr->rows() != mat_ptr->cols()) {
    throw std::runtime_error("inverse error: matrix must be square.");
  }
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(mat_ptr->inverse())};
}

[[nodiscard]] auto matmul_fn(ArgsMap const& args) -> RuntimeValue {
  auto const a_ptr = get_req_matrix_ptr(args, "a", "matmul");
  auto const b_ptr = get_req_matrix_ptr(args, "b", "matmul");
  if(a_ptr->cols() != b_ptr->rows()) {
    throw std::runtime_error(
      "matmul error: matrix inner dimensions must agree."
    );
  }
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>((*a_ptr) * (*b_ptr))};
}

[[nodiscard]] auto solve_fn(ArgsMap const& args) -> RuntimeValue {
  auto const a_ptr = get_req_matrix_ptr(args, "a", "solve");
  auto const b_ptr = get_req_matrix_ptr(args, "b", "solve");
  Eigen::MatrixXd x = a_ptr->colPivHouseholderQr().solve(*b_ptr);
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(x)};
}

[[nodiscard]] auto eigen_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "eigen");
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(*mat_ptr);

  if(es.info() != Eigen::Success) {
    throw std::runtime_error(
      "eigen error: decomposition failed (matrix might not be symmetric)."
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
  return RuntimeValue{dict};
}

[[nodiscard]] auto svd_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "svd");
  Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(
    *mat_ptr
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
  return RuntimeValue{dict};
}

// OLS regression model
[[nodiscard]] auto lm_fn(ArgsMap const& args) -> RuntimeValue {
  auto const x_raw_ptr = get_req_matrix_ptr(args, "x", "lm");
  auto const y_ptr = get_req_matrix_ptr(args, "y", "lm");
  auto const intercept = get_opt_bool(args, "intercept", true);

  if(x_raw_ptr->rows() != y_ptr->rows()) {
    throw std::runtime_error(
      "lm error: X and Y must have the same number of rows."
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

  Eigen::MatrixXd beta =
    x.bdcSvd<Eigen::ComputeThinU | Eigen::ComputeThinV>().solve(*y_ptr);

  Eigen::MatrixXd y_hat = x * beta;
  Eigen::MatrixXd residuals = (*y_ptr) - y_hat;

  // R^2 and adj R^2
  double const ss_res = residuals.squaredNorm();
  double const y_mean = y_ptr->mean();
  double const ss_tot = (y_ptr->array() - y_mean).square().sum();
  double r_squared = (ss_tot > 0) ? (1.0 - (ss_res / ss_tot)) : 1.0;
  double adj_r_squared = 1.0 - ((1.0 - r_squared) * (n - 1) / (n - k));

  Eigen::MatrixXd xt_x_inv = (x.transpose() * x).inverse();
  double const s_squared = ss_res / (n - k);
  Eigen::MatrixXd se_beta = (s_squared * xt_x_inv).diagonal().cwiseSqrt();

  auto result = std::make_shared<state::data_structs::Dict>();
  result->set(
    "coefficients", RuntimeValue{std::make_shared<Eigen::MatrixXd>(beta)}
  );
  result->set(
    "standard_errors", RuntimeValue{std::make_shared<Eigen::MatrixXd>(se_beta)}
  );
  result->set(
    "residuals", RuntimeValue{std::make_shared<Eigen::MatrixXd>(residuals)}
  );
  result->set("r_squared", RuntimeValue{r_squared});
  result->set("adj_r_squared", RuntimeValue{adj_r_squared});
  return RuntimeValue{result};
}

[[nodiscard]] auto trace_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "trace");
  return RuntimeValue{static_cast<NumericType>(mat_ptr->trace())};
}

[[nodiscard]] auto nrow_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "nrow");
  return RuntimeValue{static_cast<NumericType>(mat_ptr->rows())};
}

[[nodiscard]] auto ncol_fn(ArgsMap const& args) -> RuntimeValue {
  auto const mat_ptr = get_req_matrix_ptr(args, "input", "ncol");
  return RuntimeValue{static_cast<NumericType>(mat_ptr->cols())};
}
} // namespace state::builtins::linalg