// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <cstdio> // stdout
export module pretty_printer;

import std;
import tokenizer;
import parser;

using namespace state::tokenizer;
using namespace state::parser;

export namespace state::pretty_printer {
template <typename Fn = decltype([](std::FILE*) -> void {})>
  requires std::invocable<std::remove_cvref_t<Fn>, std::FILE*>
class PrettyPrinter {
  std::size_t indent_level_{0};
  using DeleterType = std::remove_cvref_t<Fn>;
  std::unique_ptr<std::FILE, DeleterType> stream_;

 public:
  explicit PrettyPrinter(
    std::FILE* stream = stdout, DeleterType&& deleter_fn = DeleterType{}
  ) noexcept
      : stream_{
          stream ? stream : stdout,
          std::forward<DeleterType>(deleter_fn),
        } {
    if(!stream) {
      std::println(stderr, "FILE* stream is nullptr! Falling back to stdout.");
    }
  }

  auto print(std::vector<Decl> const& declarations) -> void {
    for(auto const& decl : declarations) {
      print_decl(decl);
      std::println(stream_.get(), ""); // empty line between declarations
    }
  }

 private:
  auto print_indent() const -> void {
    if(indent_level_ > 0) {
      std::print(stream_.get(), "{:>{}}", "", indent_level_);
    }
  }

  auto print_decl(Decl const& decl) -> void {
    std::visit([this](auto&& d) -> auto { (*this)(d); }, decl);
  }

  auto print_stmt(Stmt const& stmt) -> void {
    std::visit([this](auto&& s) -> auto { (*this)(s); }, stmt);
  }

  auto print_expr(Expr const& expr) -> void {
    std::visit([this](auto&& e) -> auto { (*this)(e); }, expr);
  }

  auto operator()(FuncDecl const& decl) -> void {
    print_indent();
    std::println(stream_.get(), "FuncDecl: {}", decl.name);
    indent_level_++;
    (*this)(decl.lambda);
    indent_level_--;
  }

  auto operator()(StateDecl const& decl) -> void {
    print_indent();
    std::println(stream_.get(), "StateDecl: {}", decl.name);
    indent_level_++;
    (*this)(decl.lambda);
    indent_level_--;
  }

  auto operator()(PipelineDecl const& decl) -> void {
    print_indent();
    std::println(stream_.get(), "PipelineDecl: {}", decl.name);
    indent_level_++;
    for(
      auto const& [target_var, initial_args, function_chain] : decl.transitions
    ) {
      print_indent();
      std::print(
        stream_.get(),
        "Transition: Target={} <- Args=[",
        target_var.empty() ? "<empty>" : target_var
      );
      for(auto const& arg : initial_args) {
        print_expr(arg);
        std::print(stream_.get(), ", ");
      }
      std::print(stream_.get(), "] -> Chain=[");
      for(auto const& func : function_chain) {
        std::print(stream_.get(), "{} ", func);
      }
      std::print(stream_.get(), "]");
    }
    indent_level_--;
  }

  auto operator()(LetStmt const& stmt) -> void {
    print_indent();
    std::println(
      stream_.get(),
      "LetStmt: {} (TypeMask: {:016b})",
      stmt.name,
      stmt.type_mask
    );
    indent_level_++;
    print_indent();
    std::print(stream_.get(), "Value: ");
    print_expr(stmt.value);
    std::println(stream_.get(), "");
    indent_level_--;
  }

  auto operator()(ReturnStmt const& stmt) -> void {
    print_indent();
    std::print(stream_.get(), "ReturnStmt: ");
    print_expr(stmt.value);
    std::println(stream_.get(), "");
  }

  auto operator()(ExprStmt const& stmt) -> void {
    print_indent();
    std::print(stream_.get(), "ExprStmt: ");
    print_expr(stmt.expr);
    std::println(stream_.get(), "");
  }

  auto operator()(std::monostate const&) -> void {
    std::print(stream_.get(), "<empty>");
  }

  auto operator()(LiteralExpr const& expr) -> void {
    std::visit(
      [this](auto&& val) -> void { std::print(stream_.get(), "{}", val); },
      expr.value
    );
  }

  auto operator()(VariableExpr const& expr) -> void {
    std::print(stream_.get(), "{}", expr.name);
  }

  auto operator()(std::unique_ptr<BinaryExpr> const& expr) -> void {
    std::print(stream_.get(), "({} ", expr->op.spelling);
    print_expr(expr->left);
    std::print(stream_.get(), " ");
    print_expr(expr->right);
    std::print(stream_.get(), ")");
  }

  auto operator()(std::unique_ptr<UnaryExpr> const& expr) -> void {
    std::print(stream_.get(), "({}", expr->op.spelling);
    print_expr(expr->right);
    std::print(stream_.get(), ")");
  }

  auto operator()(std::unique_ptr<CallExpr> const& expr) -> void {
    std::print(
      stream_.get(),
      "Call({} args: {}",
      expr->function_name,
      expr->arguments.empty() ? "<empty>" : ""
    );
    for(auto const& arg : expr->arguments) {
      if(!arg.name.empty())
        std::print(stream_.get(), "{}=", arg.name);
      print_expr(arg.value);
      std::print(stream_.get(), ", ");
    }
    std::print(stream_.get(), ")");
  }

  auto operator()(std::unique_ptr<LambdaExpr> const& expr) -> void {
    print_indent();
    std::print(stream_.get(), "Params: ");
    for(auto const& p : expr->params) {
      std::print(stream_.get(), "{}({:016b}", p.name, p.type_mask);
      if(p.has_default()) {
        std::print(stream_.get(), " = ");
        print_expr(p.default_value);
      }
      std::print(stream_.get(), ") ");
    }
    std::println(stream_.get(), "");
  }

  auto operator()(LambdaExpr const& expr) -> void {
    print_indent();
    std::println(
      stream_.get(), "Lambda (ReturnMask: {:016b})", expr.return_type_mask
    );
    indent_level_++;

    print_indent();
    std::print(stream_.get(), "Params: ");
    for(auto const& p : expr.params) {
      std::print(stream_.get(), "{}({:016b}) ", p.name, p.type_mask);
    }
    std::println(stream_.get(), "");

    print_indent();
    std::println(stream_.get(), "Body:");
    indent_level_++;
    if(expr.body.empty()) {
      print_indent();
      std::print(stream_.get(), "<empty>");
    }
    for(auto const& stmt : expr.body) {
      print_stmt(*stmt);
    }
    indent_level_ -= 2;
  }
};
template <typename Fn>
PrettyPrinter(std::FILE*, Fn&&) -> PrettyPrinter<std::remove_cvref_t<Fn>>;
} // namespace state::pretty_printer