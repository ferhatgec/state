// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <cstdio> // stdout
export module pretty_printer;

import std;
import token_type;
import tokenizer;
import parser;

using namespace state::tokenizer;
using namespace state::parser;

export namespace state::pretty_printer {
template <typename Fn = decltype([](std::FILE*) -> void {})>
  requires std::invocable<std::remove_cvref_t<Fn>, std::FILE*>
class PrettyPrinter {
  std::size_t indent_level_{0};
  AstArena const* ast_{nullptr};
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

  auto print(AstArena const& ast) -> void {
    ast_ = &ast;
    for(auto const& decl : ast.decls()) {
      print_decl(decl);
      std::println(stream_.get(), ""); // empty line between declarations
    }
    ast_ = nullptr;
  }

 private:
  auto print_indent() const -> void {
    if(indent_level_ > 0) {
      std::print(stream_.get(), "{:>{}}", "", indent_level_);
    }
  }

  auto print_decl(Decl const& decl) -> void {
    std::visit([this](auto&& d) -> void { (*this)(d); }, decl);
  }

  auto print_stmt(Stmt const& stmt) -> void {
    std::visit([this](auto&& s) -> void { (*this)(s); }, stmt);
  }

  auto print_expr(ExprIndex idx) -> void {
    switch(idx.kind()) {
      case ExprKind::Empty:
        std::print(stream_.get(), "<empty>");
        return;
      case ExprKind::Number:
        std::print(stream_.get(), "{}", ast_->number(idx));
        return;
      case ExprKind::String:
        std::print(stream_.get(), "{}", ast_->string(idx));
        return;
      case ExprKind::BoolFalse:
        std::print(stream_.get(), "false");
        return;
      case ExprKind::BoolTrue:
        std::print(stream_.get(), "true");
        return;
      case ExprKind::Variable:
        std::print(stream_.get(), "{}", ast_->variable(idx).name);
        return;
      case ExprKind::Binary: {
        auto const& expr = ast_->binary(idx);
        std::print(stream_.get(), "({} ", expr.op);
        print_expr(expr.left);
        std::print(stream_.get(), " ");
        print_expr(expr.right);
        std::print(stream_.get(), ")");
        return;
      }
      case ExprKind::Unary: {
        auto const& expr = ast_->unary(idx);
        std::print(stream_.get(), "({}", expr.op);
        print_expr(expr.right);
        std::print(stream_.get(), ")");
        return;
      }
      case ExprKind::Call: {
        auto const& expr = ast_->call(idx);
        auto const args = ast_->arguments(expr);
        std::print(
          stream_.get(),
          "Call({} args: {}",
          expr.function_name,
          args.empty() ? "<empty>" : ""
        );
        for(auto const& arg : args) {
          if(!arg.name.empty())
            std::print(stream_.get(), "{}=", arg.name);
          print_expr(arg.value);
          std::print(stream_.get(), ", ");
        }
        std::print(stream_.get(), ")");
        return;
      }
      case ExprKind::Lambda:
        (*this)(AstArena::lambda_index(idx));
        return;
    }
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
    for(auto const& trans : ast_->transitions(decl)) {
      print_indent();
      std::print(
        stream_.get(),
        "Transition: Target={} <- Args=[",
        trans.target_var.empty() ? "<empty>" : trans.target_var
      );
      for(auto const arg_idx : ast_->initial_args(trans)) {
        print_expr(arg_idx);
        std::print(stream_.get(), ", ");
      }
      std::print(stream_.get(), "] -> Chain=[");
      for(auto const& func : ast_->function_chain(trans)) {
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

  auto operator()(LambdaExprIndex idx) -> void {
    auto const& expr = ast_->lambda(idx);
    auto const params = ast_->params(expr);
    auto const body = ast_->body(expr);

    print_indent();
    std::println(
      stream_.get(), "Lambda (ReturnMask: {:016b})", expr.return_type_mask
    );
    indent_level_++;

    print_indent();
    std::print(stream_.get(), "Params: ");
    for(auto const& p : params) {
      std::print(stream_.get(), "{}({:016b}", p.name, p.type_mask);
      if(p.has_default()) {
        std::print(stream_.get(), " = ");
        print_expr(p.default_value);
      }
      std::print(stream_.get(), ") ");
    }
    std::println(stream_.get(), "");

    print_indent();
    std::println(stream_.get(), "Body:");
    indent_level_++;
    if(body.empty()) {
      print_indent();
      std::print(stream_.get(), "<empty>");
    }
    for(auto const& stmt : body) {
      print_stmt(stmt);
    }
    indent_level_ -= 2;
  }
};
template <typename Fn>
PrettyPrinter(std::FILE*, Fn&&) -> PrettyPrinter<std::remove_cvref_t<Fn>>;
} // namespace state::pretty_printer
