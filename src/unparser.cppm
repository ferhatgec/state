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
    std::vector<Decl> const& declarations,
    int indentation_width = DEFAULT_INDENTATION_WIDTH
  ) -> std::string {
    output_.clear();
    // 1 page size or 150 bytes expected for each declaration on average.
    output_.reserve(
      std::max(EXPECTED_PAGE_SIZE, declarations.size() * AVERAGE_BYTES_PER_DECL)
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

    for(auto const& decl : declarations) {
      generate_decl(decl);
      write("\n\n");
    }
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
  // expressions evaluate to strings instead of mutating the buffer directly
  [[nodiscard]] auto generate_expr(Expr const& expr) -> std::string {
    return std::visit(
      [this](auto&& e) -> std::string { return (*this)(e); }, expr
    );
  }

  auto operator()(FuncDecl const& decl) -> void {
    write("func {}(", decl.name);
    generate_lambda_signature_and_body(decl.lambda);
  }

  auto operator()(StateDecl const& decl) -> void {
    write("state {}(", decl.name);
    generate_lambda_signature_and_body(decl.lambda);
  }

  auto generate_lambda_signature_and_body(LambdaExpr const& lambda) -> void {
    for(auto i = 0UZ; i < lambda.params.size(); i++) {
      auto const& param = lambda.params[i];
      write("{}: {}", param.name, mask_to_string(param.type_mask));
      if(param.has_default()) {
        write(" = {}", generate_expr(param.default_value));
      }
      if(i < lambda.params.size() - 1)
        write(", ");
    }
    write(") @ {} {{\n", mask_to_string(lambda.return_type_mask));

    indent_level_++;
    for(auto const& stmt : lambda.body) {
      print_indent(output_);
      generate_stmt(output_, *stmt);
    }
    indent_level_--;

    print_indent(output_);
    write("}};");
  }

  auto operator()(PipelineDecl const& decl) -> void {
    write("pipeline {} {{\n", decl.name);
    indent_level_++;

    for(auto const& trans : decl.transitions) {
      print_indent(output_);
      if(!trans.target_var.empty()) {
        write("{} <- ", trans.target_var);
      }

      for(auto i = 0UZ; i < trans.initial_args.size(); ++i) {
        output_.append(generate_expr(trans.initial_args[i]));
        if(i < trans.initial_args.size() - 1)
          write(", ");
      }

      for(auto const& func : trans.function_chain) {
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
        target_out,
        "let {}: {} = {};\n",
        stmt.name,
        mask_to_string(stmt.type_mask),
        generate_expr(stmt.value)
      );
    } else {
      write_to(
        target_out, "let {} = {};\n", stmt.name, generate_expr(stmt.value)
      );
    }
  }

  auto operator()(std::string& target_out, ReturnStmt const& stmt) -> void {
    if(std::holds_alternative<std::monostate>(stmt.value)) {
      write_to(target_out, "return;\n");
    } else {
      write_to(target_out, "return {};\n", generate_expr(stmt.value));
    }
  }

  auto operator()(std::string& target_out, ExprStmt const& stmt) -> void {
    write_to(target_out, "{};\n", generate_expr(stmt.expr));
  }

  [[nodiscard]] auto operator()(std::monostate const&) -> std::string {
    return "";
  }

  [[nodiscard]] static auto escape_string(std::string_view s) -> std::string {
    std::string res{};
    res.reserve(s.length());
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
    return res;
  }

  [[nodiscard]] auto operator()(LiteralExpr const& expr) -> std::string {
    if(std::holds_alternative<double>(expr.value)) {
      return std::format("{:g}", std::get<double>(expr.value));
    }
    if(std::holds_alternative<std::string_view>(expr.value)) {
      return std::format(
        "\"{}\"", escape_string(std::get<std::string_view>(expr.value))
      );
    }
    return std::get<bool>(expr.value) ? "true" : "false";
  }

  [[nodiscard]] auto operator()(VariableExpr const& expr) -> std::string {
    return std::string(expr.name);
  }

  [[nodiscard]] auto operator()(std::unique_ptr<BinaryExpr> const& expr)
    -> std::string {
    // add parentheses around math so we don't lose the AST grouping
    return std::format(
      "({} {} {})",
      generate_expr(expr->left),
      expr->op.spelling,
      generate_expr(expr->right)
    );
  }

  [[nodiscard]] auto operator()(std::unique_ptr<UnaryExpr> const& expr)
    -> std::string {
    if(expr->op.type == TokenType::KwNot) {
      return std::format("(not {})", generate_expr(expr->right));
    }
    return std::format("({}{})", expr->op.spelling, generate_expr(expr->right));
  }

  [[nodiscard]] auto operator()(std::unique_ptr<CallExpr> const& expr)
    -> std::string {
    std::string res = std::string(expr->function_name) + "(";
    for(auto i = 0UZ; i < expr->arguments.size(); ++i) {
      auto const& arg = expr->arguments[i];
      if(!arg.name.empty() && arg.name != "input") {
        // hide default 'input' for cleaner code
        write_to(res, "{} = ", arg.name);
      }
      write_to(res, "{}", generate_expr(arg.value));
      if(i < expr->arguments.size() - 1)
        write_to(res, ", ");
    }
    write_to(res, ")");
    return res;
  }

  [[nodiscard]] auto operator()(std::unique_ptr<LambdaExpr> const& expr)
    -> std::string {
    std::string res = "func(";
    for(auto i = 0UZ; i < expr->params.size(); ++i) {
      auto const& param = expr->params[i];
      write_to(res, "{}: {}", param.name, mask_to_string(param.type_mask));
      if(param.has_default()) {
        write_to(res, " = {}", generate_expr(param.default_value));
      }
      if(i < expr->params.size() - 1)
        write_to(res, ", ");
    }
    write_to(res, ") @ {} {{\n", mask_to_string(expr->return_type_mask));
    indent_level_++;
    for(auto const& stmt : expr->body) {
      print_indent(res);
      generate_stmt(res, *stmt);
    }
    indent_level_--;
    print_indent(res);
    write_to(res, "}}");
    return res; // inline lambda body visualization
  }
};
} // namespace state::unparser