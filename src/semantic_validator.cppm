// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module semantic_validator;

import std;
import parser;
import type_flag;
import token_type;
import builtins;

using namespace state::parser;

export namespace state::validator {
struct SemanticError {
  std::string message;
};

class SemanticValidator {
  struct FuncSignature {
    std::vector<Param> const* ordered_params{nullptr};
    std::unordered_map<std::string_view, MaskType> required_params;
    std::unordered_map<std::string_view, MaskType> default_params;
    MaskType return_type_mask{std::to_underlying(TypeFlag::Any)};
    bool has_explicit_input{false};
  };

  std::unordered_map<std::string_view, FuncSignature> declared_states_;
  std::unordered_map<std::string_view, FuncSignature> declared_funcs_;
  std::unordered_set<std::string_view> declared_pipelines_;
  std::vector<std::unordered_map<std::string_view, MaskType>> scopes_;
  std::vector<SemanticError> errors_;

  bool inside_state_{false};

 public:
  // flush() then use same SemanticValidator instance for different AST.
  auto flush() noexcept -> void {
    declared_states_.clear();
    declared_funcs_.clear();
    declared_pipelines_.clear();
    scopes_.clear();
    errors_.clear();
    inside_state_ = false;
  }

  [[nodiscard]] auto validate(std::vector<Decl> const& ast)
    -> std::expected<void, std::span<SemanticError const>> {
    errors_.clear();
    scopes_.clear();

    for(auto const& decl : ast) {
      if(auto const* st = std::get_if<StateDecl>(&decl)) {
        auto sig = build_signature(st->name, st->lambda);
        if(!declared_states_.emplace(st->name, std::move(sig)).second) {
          record_error("state named '{}' has already been declared.", st->name);
        }
      } else if(auto const* fn = std::get_if<FuncDecl>(&decl)) {
        auto sig = build_signature(fn->name, fn->lambda);
        if(!declared_funcs_.emplace(fn->name, std::move(sig)).second) {
          record_error(
            "function named '{}' has already been declared.", fn->name
          );
        }
      } else if(auto const* pipe = std::get_if<PipelineDecl>(&decl)) {
        if(!declared_pipelines_.insert(pipe->name).second) {
          record_error(
            "pipeline named '{}' has already been declared.", pipe->name
          );
        }
      }
    }

    if(declared_pipelines_.empty()) {
      record_error("program must contain at least one pipeline.");
    }

    for(auto const& decl : ast) {
      std::visit([this](auto&& d) -> void { validate_decl(d); }, decl);
    }

    if(!errors_.empty()) {
      return std::unexpected(std::span<SemanticError const>{errors_});
    }
    return {};
  }

 private:
  template <typename... Args>
  auto record_error(std::format_string<Args...> fmt, Args&&... args) -> void {
    errors_.push_back(
      SemanticError{
        .message = std::format(fmt, std::forward<Args>(args)...),
      }
    );
  }

  [[nodiscard]] auto build_signature(
    std::string_view decl_name, LambdaExpr const& lambda
  ) -> FuncSignature {
    FuncSignature sig{
      .ordered_params = &lambda.params,
      .required_params = {},
      .default_params = {},
      .return_type_mask = lambda.return_type_mask,
      .has_explicit_input = false,
    };

    for(auto const& param : lambda.params) {
      if(
        sig.required_params.contains(param.name) ||
        sig.default_params.contains(param.name)
      ) {
        record_error(
          "at {}:{}: duplicate parameter '{}' in '{}'.",
          param.line,
          param.column,
          param.name,
          decl_name
        );
        continue;
      }

      if(param.name == "input") {
        sig.has_explicit_input = true;
      }

      if(param.has_default()) {
        sig.default_params.emplace(param.name, param.type_mask);
      } else {
        sig.required_params.emplace(param.name, param.type_mask);
      }
    }
    return sig;
  }

  auto validate_lambda_params_and_body(
    std::string_view decl_name, LambdaExpr const& lambda
  ) -> void {
    for(auto const& param : lambda.params) {
      if(!param.has_default())
        continue;

      validate_expr(param.default_value);

      MaskType const def_mask = infer_expr_type(param.default_value);
      if((param.type_mask & def_mask) == 0) {
        record_error(
          "at {}:{}: default value for parameter '{}' in '{}' has incompatible "
          "type '{}' (expected '{}').",
          param.line,
          param.column,
          param.name,
          decl_name,
          mask_to_string(def_mask),
          mask_to_string(param.type_mask)
        );
      }
    }

    std::unordered_map<std::string_view, MaskType> local_scope;
    local_scope.reserve(lambda.params.size());
    for(auto const& param : lambda.params) {
      local_scope[param.name] = param.type_mask;
    }

    scopes_.push_back(std::move(local_scope));
    for(auto const& stmt : lambda.body) {
      validate_stmt(*stmt);
    }
    scopes_.pop_back();
  }

  auto validate_decl(StateDecl const& state) -> void {
    if(state.lambda.params.empty()) {
      record_error("state '{}' must have at least one argument.", state.name);
    }
    if(state.lambda.return_type_mask == std::to_underlying(TypeFlag::Na)) {
      record_error("state '{}' cannot return 'na'.", state.name);
    }

    inside_state_ = true;
    validate_lambda_params_and_body(state.name, state.lambda);
    inside_state_ = false;
  }

  auto validate_decl(FuncDecl const& func) -> void {
    inside_state_ = false;
    validate_lambda_params_and_body(func.name, func.lambda);
  }

  auto validate_decl(PipelineDecl const& pipeline) -> void {
    for(auto const& trans : pipeline.transitions) {
      for(auto const& arg : trans.initial_args) {
        validate_expr(arg);
      }
      for(auto const& call : trans.function_chain) {
        if(call != "Return" && !declared_states_.contains(call)) {
          record_error(
            "pipeline '{}' calls '{}', but pipelines can only call states.",
            pipeline.name,
            call
          );
        }
      }
    }
  }

  auto validate_stmt(Stmt const& stmt) -> void {
    std::visit([this](auto&& s) -> void { validate_stmt_impl(s); }, stmt);
  }

  auto validate_stmt_impl(LetStmt const& stmt) -> void {
    validate_expr(stmt.value);
    MaskType const val_mask = infer_expr_type(stmt.value);
    if((stmt.type_mask & val_mask) == 0) {
      record_error(
        "at {}:{}: variable '{}' expects type '{}', but initialized with '{}'.",
        stmt.line,
        stmt.column,
        stmt.name,
        mask_to_string(stmt.type_mask),
        mask_to_string(val_mask)
      );
    }
    if(!scopes_.empty()) {
      scopes_.back()[stmt.name] = stmt.type_mask;
    }
  }

  auto validate_stmt_impl(ReturnStmt const& stmt) -> void {
    validate_expr(stmt.value);
  }

  auto validate_stmt_impl(ExprStmt const& stmt) -> void {
    validate_expr(stmt.expr);
  }

  auto validate_expr(Expr const& expr) -> void {
    std::visit([this](auto&& e) -> void { validate_expr_impl(e); }, expr);
  }

  auto validate_expr_impl(std::monostate const&) -> void {}
  auto validate_expr_impl(LiteralExpr const&) -> void {}
  auto validate_expr_impl(VariableExpr const&) -> void {}

  auto validate_expr_impl(std::unique_ptr<BinaryExpr> const& expr) -> void {
    validate_expr(expr->left);
    validate_expr(expr->right);
  }

  auto validate_expr_impl(std::unique_ptr<UnaryExpr> const& expr) -> void {
    validate_expr(expr->right);
  }

  auto validate_expr_impl(std::unique_ptr<LambdaExpr> const& expr) -> void {
    (void)build_signature("anonymous", *expr);
    validate_lambda_params_and_body("anonymous", *expr);
  }

  auto validate_expr_impl(std::unique_ptr<CallExpr> const& expr) -> void {
    for(auto const& [name, value] : expr->arguments) {
      validate_expr(value);
    }

    if(declared_states_.contains(expr->function_name)) {
      record_error(
        "at {}:{}: cannot call state '{}' from inside a function/state.",
        expr->line,
        expr->column,
        expr->function_name
      );
      return;
    }

    if(
      std::ranges::contains(
        builtin_functions::builtin_func_kws, expr->function_name
      )
    ) {
      return;
    }

    auto const it = declared_funcs_.find(expr->function_name);
    if(it == declared_funcs_.end()) {
      if(auto const var_mask = lookup_var_type(expr->function_name)) {
        if((*var_mask & std::to_underlying(TypeFlag::Func)) != 0) {
          return;
        }
      }
      record_error(
        "at {}:{}: undefined function '{}'.",
        expr->line,
        expr->column,
        expr->function_name
      );
      return;
    }

    auto const& sig = it->second;
    std::unordered_set<std::string_view> provided_params;
    provided_params.reserve(expr->arguments.size());

    for(auto const& arg : expr->arguments) {
      std::string_view target_name = arg.name;
      if(
        target_name == "input" && !sig.has_explicit_input &&
        sig.ordered_params && !sig.ordered_params->empty()
      ) {
        target_name = (*sig.ordered_params)[0].name;
      }

      MaskType expected_mask{0};
      if(
        auto const req_it = sig.required_params.find(target_name);
        req_it != sig.required_params.end()
      ) {
        expected_mask = req_it->second;
      } else if(
        auto const def_it = sig.default_params.find(target_name);
        def_it != sig.default_params.end()
      ) {
        expected_mask = def_it->second;
      } else {
        record_error(
          "at {}:{}: function '{}' has no parameter named '{}'.",
          expr->line,
          expr->column,
          expr->function_name,
          arg.name
        );
        continue;
      }

      if(!provided_params.insert(target_name).second) {
        record_error(
          "at {}:{}: parameter '{}' is provided multiple times in call to "
          "'{}'.",
          expr->line,
          expr->column,
          target_name,
          expr->function_name
        );
        continue;
      }

      MaskType const arg_mask = infer_expr_type(arg.value);
      if((expected_mask & arg_mask) == 0) {
        record_error(
          "at {}:{}: argument '{}' in call to '{}' expects type '{}', but "
          "given '{}'.",
          expr->line,
          expr->column,
          target_name,
          expr->function_name,
          mask_to_string(expected_mask),
          mask_to_string(arg_mask)
        );
      }
    }

    for(auto const& param : *sig.ordered_params) {
      if(!param.has_default() && !provided_params.contains(param.name)) {
        record_error(
          "at {}:{}: missing required argument '{}' in call to function '{}'.",
          expr->line,
          expr->column,
          param.name,
          expr->function_name
        );
      }
    }
  }

  [[nodiscard]] auto lookup_var_type(std::string_view name) const noexcept
    -> std::optional<MaskType> {
    for(auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
      if(auto const found = it->find(name); found != it->end()) {
        return found->second;
      }
    }
    return std::nullopt;
  }

  // TODO: this should be replaced with something that builds itself
  //       automatically right after we call Registry ctor.
  [[nodiscard]] static constexpr auto builtin_return_type(
    std::string_view name
  ) noexcept -> MaskType {
    using enum TypeFlag;
    auto const M = [](TypeFlag f) consteval { return std::to_underlying(f); };

    if(
      name == "na" || name == "set_seed" || name == "for_each" ||
      name == "print"
    ) {
      return M(Na);
    }
    if(
      name == "numeric" || name == "trace" || name == "nrow" ||
      name == "ncol" || name == "beta_func" || name == "mse" ||
      name == "rmse" || name == "mae" || name == "r2_score" || name == "len"
    ) {
      return M(Numeric);
    }
    if(name == "string" || name == "type_of") {
      return M(String);
    }
    if(
      name == "bool" || name == "is_array" || name == "is_dict" ||
      name == "is_na" || name == "is_numeric" || name == "is_string" ||
      name == "is_bool" || name == "write_csv" || name.starts_with("plot_")
    ) {
      return M(Bool);
    }
    if(
      name == "array" || name == "rnorm" || name == "rt" || name == "rchisq" ||
      name == "rf" || name == "rbinom" || name == "rpois" || name == "runif" ||
      name == "rbeta" || name == "rgamma" || name == "rexp" ||
      name == "rweibull" || name == "rlogis" || name == "rcauchy" ||
      name == "rlnorm" || name == "rlaplace" || name == "rand_int" ||
      name == "zscore" || name == "seq" || name == "map" || name == "colnames"
    ) {
      return M(Array);
    }
    if(
      name == "dict" || name == "train_test_split" || name == "t_test" ||
      name == "chisq_test" || name == "anova" || name == "normality_test" ||
      name == "eigen" || name == "svd" || name == "lm"
    ) {
      return M(Dict);
    }
    if(
      name == "matrix" || name == "transpose" || name == "matmul" ||
      name == "solve" || name == "predict" || name == "submatrix"
    ) {
      return M(Matrix);
    }
    if(name == "inverse") {
      return M(Matrix) | M(Na);
    }
    if(
      name == "read_csv" || name == "filter" || name == "collect" ||
      name == "select" || name == "describe" || name == "mutate" ||
      name == "rename" || name == "drop_cols" || name == "value_counts" ||
      name == "agg" || name == "join" || name == "bind_rows" ||
      name == "bind_cols"
    ) {
      return M(Dataframe);
    }
    if(
      name == "sample" || name == "shuffle" || name == "drop_na" ||
      name == "head" || name == "tail" || name == "slice" ||
      name == "fill_na" || name == "sort" || name == "unique"
    ) {
      return M(Dataframe) | M(Array);
    }
    if(name == "quantile") {
      return M(Numeric) | M(Array) | M(Na);
    }
    if(name == "cov" || name == "cor") {
      return M(Numeric) | M(Matrix) | M(Na);
    }
    if(name == "copy" || name == "get" || name == "set" || name == "if_else") {
      return M(Any);
    }
    return M(Numeric) | M(Na);
  }

  [[nodiscard]] auto infer_expr_type(Expr const& expr) const -> MaskType {
    return std::visit(
      [this](auto const& e) -> MaskType { return infer_expr_type_impl(e); },
      expr
    );
  }

  [[nodiscard]] auto infer_expr_type_impl(std::monostate const&) const noexcept
    -> MaskType {
    return std::to_underlying(TypeFlag::Na);
  }

  [[nodiscard]] auto infer_expr_type_impl(
    LiteralExpr const& expr
  ) const noexcept -> MaskType {
    if(std::holds_alternative<double>(expr.value))
      return std::to_underlying(TypeFlag::Numeric);
    if(std::holds_alternative<std::string>(expr.value))
      return std::to_underlying(TypeFlag::String);
    return std::to_underlying(TypeFlag::Bool);
  }

  [[nodiscard]] auto infer_expr_type_impl(
    VariableExpr const& expr
  ) const noexcept -> MaskType {
    if(auto const mask = lookup_var_type(expr.name))
      return *mask;
    if(
      declared_funcs_.contains(expr.name) ||
      std::ranges::contains(builtin_functions::builtin_func_kws, expr.name)
    ) {
      return std::to_underlying(TypeFlag::Func);
    }
    return std::to_underlying(TypeFlag::Any);
  }

  [[nodiscard]] auto infer_expr_type_impl(
    std::unique_ptr<LambdaExpr> const&
  ) const noexcept -> MaskType {
    return std::to_underlying(TypeFlag::Func);
  }

  [[nodiscard]] auto infer_expr_type_impl(
    std::unique_ptr<UnaryExpr> const& expr
  ) const -> MaskType {
    MaskType const r_mask = infer_expr_type(expr->right);
    if(expr->op.type == TokenType::KwNot) {
      if((r_mask & std::to_underlying(TypeFlag::Array)) != 0)
        return std::to_underlying(TypeFlag::Array);
      return std::to_underlying(TypeFlag::Bool);
    }
    return r_mask;
  }

  [[nodiscard]] auto infer_expr_type_impl(
    std::unique_ptr<BinaryExpr> const& expr
  ) const -> MaskType {
    MaskType const l_mask = infer_expr_type(expr->left);
    MaskType const r_mask = infer_expr_type(expr->right);

    if(
      (l_mask & std::to_underlying(TypeFlag::Array)) != 0 ||
      (r_mask & std::to_underlying(TypeFlag::Array)) != 0
    ) {
      return std::to_underlying(TypeFlag::Array);
    }

    switch(expr->op.type) {
      case TokenType::KwAnd:
      case TokenType::KwOr:
      case TokenType::OpEqual:
      case TokenType::OpNotEqual:
      case TokenType::OpLess:
      case TokenType::OpGreater:
      case TokenType::OpLessEqual:
      case TokenType::OpGreaterEqual:
        return std::to_underlying(TypeFlag::Bool);
      default:
        break;
    }

    if(
      (l_mask & std::to_underlying(TypeFlag::Matrix)) != 0 ||
      (r_mask & std::to_underlying(TypeFlag::Matrix)) != 0
    ) {
      return std::to_underlying(TypeFlag::Matrix);
    }
    if(
      expr->op.type == TokenType::OpPlus &&
      l_mask == std::to_underlying(TypeFlag::String) &&
      r_mask == std::to_underlying(TypeFlag::String)
    ) {
      return std::to_underlying(TypeFlag::String);
    }
    return std::to_underlying(TypeFlag::Numeric);
  }

  [[nodiscard]] auto infer_expr_type_impl(
    std::unique_ptr<CallExpr> const& expr
  ) const -> MaskType {
    if(
      auto const it = declared_funcs_.find(expr->function_name);
      it != declared_funcs_.end()
    ) {
      return it->second.return_type_mask;
    }
    if(
      std::ranges::contains(
        builtin_functions::builtin_func_kws, expr->function_name
      )
    ) {
      return builtin_return_type(expr->function_name);
    }
    return std::to_underlying(TypeFlag::Any);
  }
};
} // namespace state::validator