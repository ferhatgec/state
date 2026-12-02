// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module unparser;

import std;
import token_type;
import tokenizer;
import parser;
import type_flag;

using namespace state::tokenizer;
using namespace state::parser;

namespace state::unparser {
template <typename T>
concept BackInsertable =
  requires(T&& t, typename std::remove_cvref_t<T>::value_type&& val_type) {
    std::forward<T>(t).push_back(
      std::forward<typename std::remove_cvref_t<T>::value_type>(val_type)
    );
  };
} // namespace state::unparser

export namespace state::unparser {
class Unparser {
  static constexpr auto AVERAGE_BYTES_PER_DECL = 150UZ;
  static constexpr auto EXPECTED_PAGE_SIZE = 4096UZ;
  static constexpr auto DEFAULT_INDENTATION_WIDTH = 2;

  std::string output_;
  AstArena const* ast_{nullptr};
  int indent_level_{0};
  int indentation_width_{DEFAULT_INDENTATION_WIDTH};

  template <BackInsertable Iter, typename... Args>
  auto write_to(Iter& it, std::format_string<Args...> fmt_str, Args&&... args)
    -> void {
    std::format_to(
      std::back_inserter(it), fmt_str, std::forward<Args>(args)...
    );
  }

  template <typename... Args>
  auto write(std::format_string<Args...> fmt_str, Args&&... args) -> void {
    write_to(output_, fmt_str, std::forward<Args>(args)...);
  }

  auto print_indent(std::string& target_out) -> void {
    if(indent_level_ > 0) {
      write_to(target_out, "{:>{}}", "", indentation_width_ * indent_level_);
    }
  }

 public:
  [[nodiscard]] auto generate(
    AstArena const& ast, int indentation_width = DEFAULT_INDENTATION_WIDTH
  ) -> std::string {
    output_.clear();
    ast_ = &ast;
    // 1 page size or 150 bytes expected for each declaration on average.
    output_.reserve(
      std::max(EXPECTED_PAGE_SIZE, ast.decl_count() * AVERAGE_BYTES_PER_DECL)
    );
    if(indentation_width < 0) {
      std::println(
        "Cannot have {} as indentation width. Falling back to default: {}",
        indentation_width,
        DEFAULT_INDENTATION_WIDTH
      );
      indentation_width_ = DEFAULT_INDENTATION_WIDTH;
    } else {
      indentation_width_ = indentation_width;
    }

    for(auto const& decl : ast.decls()) {
      generate_decl(decl);
      write("\n\n");
    }
    ast_ = nullptr;
    return output_;
  }

 private:
  auto generate_decl(Decl const& decl) -> void {
    std::visit([this](auto&& d) -> void { (*this)(d); }, decl);
  }

  auto generate_stmt(std::string& target_out, Stmt const& stmt) -> void {
    std::visit(
      [this, &target_out](auto&& s) -> void { (*this)(target_out, s); }, stmt
    );
  }

  auto append_expr(std::string& target_out, ExprIndex idx) -> void {
    switch(idx.kind()) {
      case ExprKind::Empty:
        return;
      case ExprKind::Number:
        write_to(target_out, "{:g}", ast_->number(idx));
        return;
      case ExprKind::String:
        target_out.push_back('"');
        append_escaped_string(target_out, ast_->string(idx));
        target_out.push_back('"');
        return;
      case ExprKind::BoolFalse:
        target_out.append("false");
        return;
      case ExprKind::BoolTrue:
        target_out.append("true");
        return;
      case ExprKind::Variable:
        target_out.append(ast_->variable(idx).name);
        return;
      case ExprKind::Binary: {
        auto const& expr = ast_->binary(idx);
        target_out.push_back('(');
        append_expr(target_out, expr.left);
        target_out.push_back(' ');
        target_out.append(to_string(expr.op));
        target_out.push_back(' ');
        append_expr(target_out, expr.right);
        target_out.push_back(')');
        return;
      }
      case ExprKind::Unary: {
        auto const& expr = ast_->unary(idx);
        target_out.push_back('(');
        if(expr.op == TokenType::KwNot) {
          target_out.append("not ");
        } else {
          target_out.append(to_string(expr.op));
        }
        append_expr(target_out, expr.right);
        target_out.push_back(')');
        return;
      }
      case ExprKind::Call: {
        auto const& expr = ast_->call(idx);
        auto const args = ast_->arguments(expr);
        target_out.append(expr.function_name);
        target_out.push_back('(');
        for(auto i = 0UZ; i < args.size(); ++i) {
          auto const& arg = args[i];
          if(!arg.name.empty() && arg.name != "input") {
            target_out.append(arg.name);
            target_out.append(" = ");
          }
          append_expr(target_out, arg.value);
          if(i < args.size() - 1)
            target_out.append(", ");
        }
        target_out.push_back(')');
        return;
      }
      case ExprKind::Lambda: {
        auto const& expr = ast_->lambda(idx);
        auto const params = ast_->params(expr);
        auto const body = ast_->body(expr);

        target_out.append("func(");
        for(auto i = 0UZ; i < params.size(); ++i) {
          auto const& param = params[i];
          write_to(
            target_out, "{}: {}", param.name, mask_to_string(param.type_mask)
          );
          if(param.has_default()) {
            target_out.append(" = ");
            append_expr(target_out, param.default_value);
          }
          if(i < params.size() - 1)
            target_out.append(", ");
        }
        write_to(
          target_out, ") @ {} {{\n", mask_to_string(expr.return_type_mask)
        );
        indent_level_++;
        for(auto const& stmt : body) {
          print_indent(target_out);
          generate_stmt(target_out, stmt);
        }
        indent_level_--;
        print_indent(target_out);
        target_out.push_back('}');
        return;
      }
    }
  }

  static auto append_escaped_string(std::string& res, std::string_view s)
    -> void {
    for(char const ch : s) {
      switch(ch) {
        case '\n':
          res.append("\\n");
          break;
        case '\t':
          res.append("\\t");
          break;
        case '\r':
          res.append("\\r");
          break;
        case '\\':
          res.append("\\\\");
          break;
        case '"':
          res.append("\\\"");
          break;
        default:
          res.push_back(ch);
          break;
      }
    }
  }

  auto operator()(FuncDecl const& decl) -> void {
    write("func {}(", decl.name);
    generate_lambda_signature_and_body(decl.lambda);
  }

  auto operator()(StateDecl const& decl) -> void {
    write("state {}(", decl.name);
    generate_lambda_signature_and_body(decl.lambda);
  }

  auto generate_lambda_signature_and_body(LambdaExprIndex idx) -> void {
    auto const& lambda = ast_->lambda(idx);
    auto const params = ast_->params(lambda);
    auto const body = ast_->body(lambda);

    for(auto i = 0UZ; i < params.size(); i++) {
      auto const& param = params[i];
      write("{}: {}", param.name, mask_to_string(param.type_mask));
      if(param.has_default()) {
        output_.append(" = ");
        append_expr(output_, param.default_value);
      }
      if(i < params.size() - 1)
        write(", ");
    }
    write(") @ {} {{\n", mask_to_string(lambda.return_type_mask));

    indent_level_++;
    for(auto const& stmt : body) {
      print_indent(output_);
      generate_stmt(output_, stmt);
    }
    indent_level_--;

    print_indent(output_);
    write("}};");
  }

  auto operator()(PipelineDecl const& decl) -> void {
    write("pipeline {} {{\n", decl.name);
    indent_level_++;

    for(auto const& trans : ast_->transitions(decl)) {
      print_indent(output_);
      if(!trans.target_var.empty()) {
        write("{} <- ", trans.target_var);
      }

      auto const init_args = ast_->initial_args(trans);
      for(auto i = 0UZ; i < init_args.size(); ++i) {
        append_expr(output_, init_args[i]);
        if(i < init_args.size() - 1)
          write(", ");
      }

      for(auto const& func : ast_->function_chain(trans)) {
        write(" -> {}", func);
      }
      write(";\n");
    }

    indent_level_--;
    print_indent(output_);
    write("}};");
  }

  auto operator()(std::string& target_out, LetStmt const& stmt) -> void {
    if(stmt.has_explicit_type) {
      write_to(
        target_out, "let {}: {} = ", stmt.name, mask_to_string(stmt.type_mask)
      );
    } else {
      write_to(target_out, "let {} = ", stmt.name);
    }
    append_expr(target_out, stmt.value);
    target_out.append(";\n");
  }

  auto operator()(std::string& target_out, ReturnStmt const& stmt) -> void {
    if(AstArena::is_empty_expr(stmt.value)) {
      target_out.append("return;\n");
    } else {
      target_out.append("return ");
      append_expr(target_out, stmt.value);
      target_out.append(";\n");
    }
  }

  auto operator()(std::string& target_out, ExprStmt const& stmt) -> void {
    append_expr(target_out, stmt.expr);
    target_out.append(";\n");
  }
};
} // namespace state::unparser
