// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module semantic_validator;

import std;
import parser;
import type_flag;
import builtin_functions;

using namespace state::parser;

// TODO: instead of throwing exceptions at first error
//       collect them inside an info POD struct and return it from
//       auto validate(std::vector<Decl> const& ast)
//        -> std::expected<void, std::vector<SemanticError>>.
export namespace state::validator {
class SemanticValidator {
  std::unordered_set<std::string_view> declared_states_;
  std::unordered_map<std::string_view, std::size_t> declared_funcs_;
  std::unordered_set<std::string_view> declared_pipelines_;

  // traversal context
  bool inside_state_{false};

 public:
  // flush() then use same SemanticValidator instance for different AST.
  auto flush() -> void {
    declared_states_.clear();
    declared_funcs_.clear();
    declared_pipelines_.clear();
    inside_state_ = false;
  }

  auto validate(std::vector<Decl> const& ast) -> void {
    for(auto const& decl : ast) {
      if(std::holds_alternative<StateDecl>(decl)) {
        auto name = std::get<StateDecl>(decl).name;
        check_contains(
          declared_states_, name, "state named '{}' has already declared!", name
        );
        declared_states_.insert(name);
      }

      if(std::holds_alternative<FuncDecl>(decl)) {
        auto const& fn_decl = std::get<FuncDecl>(decl);
        auto name = fn_decl.name;
        auto const param_size = fn_decl.lambda.params.size();
        check_contains(
          declared_funcs_,
          name,
          "function named '{}' has already declared!",
          name
        );
        declared_funcs_.emplace(name, param_size);
      }

      if(std::holds_alternative<PipelineDecl>(decl)) {
        auto name = std::get<PipelineDecl>(decl).name;
        check_contains(
          declared_pipelines_,
          name,
          "pipeline named '{}' has already declared!",
          name
        );
        declared_pipelines_.insert(name);
      }
    }

    if(declared_pipelines_.empty())
      throw std::runtime_error(
        "semantic error: program must contain at least one pipeline."
      );

    for(auto const& decl : ast)
      std::visit([this](auto&& d) -> auto { validate_decl(d); }, decl);
  }

 private:
  template <typename T, typename... Args>
  static auto check_contains(
    std::unordered_set<T> const& uo_set,
    T const& look,
    std::format_string<Args...> if_error,
    Args&&... format_args
  ) -> void {
    if(uo_set.contains(look)) {
      throw std::runtime_error(
        std::format(if_error, std::forward<Args>(format_args)...)
      );
    }
  }

  template <typename T, typename U, typename... Args>
  static auto check_contains(
    std::unordered_map<T, U> const& uo_set,
    T const& look,
    std::format_string<Args...> if_error,
    Args&&... format_args
  ) -> void {
    if(uo_set.contains(look)) {
      throw std::runtime_error(
        std::format(if_error, std::forward<Args>(format_args)...)
      );
    }
  }

  auto validate_decl(StateDecl const& state) -> void {
    if(state.lambda.params.empty())
      throw std::runtime_error(
        std::format("state '{}' must have at least one argument.", state.name)
      );

    if(state.lambda.return_type_mask == std::to_underlying(TypeFlag::Na))
      throw std::runtime_error(
        std::format("state '{}' cannot return 'na'.", state.name)
      );

    inside_state_ = true;
    for(auto const& stmt : state.lambda.body)
      validate_stmt(*stmt);
    inside_state_ = false;
  }

  auto validate_decl(FuncDecl const& func) -> void {
    inside_state_ = false;
    for(auto const& stmt : func.lambda.body)
      validate_stmt(*stmt);
  }

  auto validate_decl(PipelineDecl const& pipeline) const -> void {
    for(auto const& trans : pipeline.transitions) {
      for(auto const& call : trans.function_chain) {
        if(call != "Return" && !declared_states_.contains(call)) {
          throw std::runtime_error(
            std::format(
              "pipeline calls '{}', but pipelines can only call states.", call
            )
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

  // base types. nothing to validate here.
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
    for(auto const& s : expr->body)
      validate_stmt(*s);
  }

  auto validate_expr_impl(std::unique_ptr<CallExpr> const& expr) -> void {
    if(declared_states_.contains(expr->function_name)) {
      throw std::runtime_error(
        std::format(
          "cannot call state '{}' from inside a function/state.",
          expr->function_name
        )
      );
    }

    if(
      std::ranges::contains(
        builtin_functions::builtin_func_kws, expr->function_name
      )
    ) {
      for(auto const& [name, value] : expr->arguments)
        validate_expr(value);
      return;
    }

    auto it = declared_funcs_.find(expr->function_name);

    if(it == declared_funcs_.end()) {
      throw std::runtime_error(
        std::format(
          "there is no such function named '{}', yet calling it is impossible.",
          expr->function_name
        )
      );
    }
    if(expr->arguments.size() != it->second) {
      throw std::runtime_error(
        std::format(
          "function named '{}' expects {} arguments but {} given.",
          expr->function_name,
          it->second,
          expr->arguments.size()
        )
      );
    }
    for(auto const& [name, value] : expr->arguments)
      validate_expr(value);
  }
};
} // namespace state::validator