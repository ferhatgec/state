// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module semantic_validator;

import std;
import parser;
import type_flag;
import builtins;

using namespace state::parser;

export namespace state::validator {
struct SemanticError {
  std::string message;
};

class SemanticValidator {
  std::unordered_set<std::string_view> declared_states_;
  std::unordered_map<std::string_view, std::size_t> declared_funcs_;
  std::unordered_set<std::string_view> declared_pipelines_;
  std::vector<SemanticError> errors_;

  bool inside_state_{false};

 public:
  // flush() then use same SemanticValidator instance for different AST.
  auto flush() noexcept -> void {
    declared_states_.clear();
    declared_funcs_.clear();
    declared_pipelines_.clear();
    errors_.clear();
    inside_state_ = false;
  }

  [[nodiscard]] auto validate(std::vector<Decl> const& ast)
    -> std::expected<void, std::span<SemanticError const>> {
    errors_.clear();

    for(auto const& decl : ast) {
      if(auto const* st = std::get_if<StateDecl>(&decl)) {
        if(!declared_states_.insert(st->name).second) {
          record_error("state named '{}' has already been declared.", st->name);
        }
      } else if(auto const* fn = std::get_if<FuncDecl>(&decl)) {
        if(!declared_funcs_.emplace(fn->name, fn->lambda.params.size())
              .second) {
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

  auto validate_decl(StateDecl const& state) -> void {
    if(state.lambda.params.empty()) {
      record_error("state '{}' must have at least one argument.", state.name);
    }
    if(state.lambda.return_type_mask == std::to_underlying(TypeFlag::Na)) {
      record_error("state '{}' cannot return 'na'.", state.name);
    }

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

  auto validate_decl(PipelineDecl const& pipeline) -> void {
    for(auto const& trans : pipeline.transitions) {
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
    for(auto const& s : expr->body)
      validate_stmt(*s);
  }

  auto validate_expr_impl(std::unique_ptr<CallExpr> const& expr) -> void {
    if(declared_states_.contains(expr->function_name)) {
      record_error(
        "at {}:{}: cannot call state '{}' from inside a function/state.",
        expr->line,
        expr->column,
        expr->function_name
      );
    } else if(!std::ranges::contains(
                builtin_functions::builtin_func_kws, expr->function_name
              )) {
      auto const it = declared_funcs_.find(expr->function_name);
      if(it == declared_funcs_.end()) {
        record_error(
          "at {}:{}: undefined function '{}'.",
          expr->line,
          expr->column,
          expr->function_name
        );
      } else if(expr->arguments.size() != it->second) {
        record_error(
          "at {}:{}: function '{}' expects {} arguments, but {} given.",
          expr->line,
          expr->column,
          expr->function_name,
          it->second,
          expr->arguments.size()
        );
      }
    }

    for(auto const& [name, value] : expr->arguments)
      validate_expr(value);
  }
};
} // namespace state::validator