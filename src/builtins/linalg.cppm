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
      auto const& df = *df_ptr;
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
      for(Eigen::Index c{0}; c < cols; ++c) {
        for(Eigen::Index r{0}; r < rows; ++r) {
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

// OLS regression model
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

  double const ss_res = residuals.squaredNorm();
  double const y_mean = y_ptr->mean();
  double const ss_tot = (y_ptr->array() - y_mean).square().sum();
  double const r_squared = (ss_tot > 0.0) ? (1.0 - (ss_res / ss_tot)) : 1.0;
  double const adj_r_squared =
    1.0 - ((1.0 - r_squared) * static_cast<double>(n - 1) /
           static_cast<double>(n - k));

  Eigen::MatrixXd xt_x_inv = (x.transpose() * x).inverse();
  double const s_squared = ss_res / static_cast<double>(n - k);
  Eigen::MatrixXd se_beta = (s_squared * xt_x_inv).diagonal().cwiseSqrt();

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
    "residuals",
    RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(residuals))}
  );
  result->set("r_squared", RuntimeValue{r_squared});
  result->set("adj_r_squared", RuntimeValue{adj_r_squared});
  return RuntimeValue{std::move(result)};
}

[[nodiscard]] auto trace_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_typed<MatrixType>(args, "input")
    .transform([](MatrixType const* mat_ptr) {
      return RuntimeValue{static_cast<NumericType>((*mat_ptr)->trace())};
    });
}

[[nodiscard]] auto nrow_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_typed<MatrixType>(args, "input")
    .transform([](MatrixType const* mat_ptr) {
      return RuntimeValue{static_cast<NumericType>((*mat_ptr)->rows())};
    });
}

[[nodiscard]] auto ncol_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return get_req_typed<MatrixType>(args, "input")
    .transform([](MatrixType const* mat_ptr) {
      return RuntimeValue{static_cast<NumericType>((*mat_ptr)->cols())};
    });
}
} // namespace state::builtins::linalg