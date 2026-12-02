// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for Parser, flat AST arena construction, type expressions, and error recovery.
#include <Eigen/Dense>
import std;
import token_type;
import tokenizer;
import type_flag;
import state;
import parser;
import unparser;
import pretty_printer;
import semantic_validator;
import builtins;
import interpreter;

#include "test_framework.hpp"

using namespace state;
using namespace state::tokenizer;
using namespace state::parser;
using namespace state::runtime_value;

// Verifies comma-separated multi-func and multi-state declaration lists.
TEST_CASE("parser", "MultiFuncAndMultiStateDeclLists") {
  std::string_view const src = R"(
    func Add(a: numeric, b: numeric = 1.0) @ numeric {
      return a + b;
    }, Sub(a: numeric, b: numeric) @ numeric {
      return a - b;
    };

    state StepOne(x: numeric) @ numeric {
      return Add(x, b = 2.0);
    }, StepTwo(x: numeric) @ numeric {
      return Sub(x, b = 1.0);
    };

    pipeline MainFlow {
      Out <- 10.0 -> StepOne -> StepTwo -> Return;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  auto const decls = ast.decls();

  EXPECT_FALSE(par.has_errors());
  EXPECT_EQ(decls.size(), 5UZ);
  EXPECT_TRUE(std::holds_alternative<FuncDecl>(decls[0]));
  EXPECT_TRUE(std::holds_alternative<FuncDecl>(decls[1]));
  EXPECT_TRUE(std::holds_alternative<StateDecl>(decls[2]));
  EXPECT_TRUE(std::holds_alternative<StateDecl>(decls[3]));
  EXPECT_TRUE(std::holds_alternative<PipelineDecl>(decls[4]));

  auto const& f0 = std::get<FuncDecl>(decls[0]);
  EXPECT_EQ(f0.name, "Add");
  auto const f0_params = ast.params(f0.lambda);
  EXPECT_EQ(f0_params.size(), 2UZ);
  EXPECT_FALSE(f0_params[0].has_default());
  EXPECT_TRUE(f0_params[1].has_default());
}

// Verifies compile-time type algebra ('|', '+', '-', nested parentheses) and mask_to_string().
TEST_CASE("parser", "TypeExpressionAlgebra") {
  std::string_view const src = R"(
    func TypeTest(
      a: numeric | string,
      b: numeric + bool,
      c: any - string,
      d: any - (string | numeric | na),
      e: (numeric | string | bool) - bool
    ) @ any - na {
      let inferred = 42.0;
      let explicit_t: matrix | dataframe = matrix(rows = 1.0, cols = 1.0);
      return inferred;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  auto const decls = ast.decls();
  EXPECT_FALSE(par.has_errors());
  EXPECT_EQ(decls.size(), 1UZ);

  auto const& fn = std::get<FuncDecl>(decls[0]);
  auto const params = ast.params(fn.lambda);
  EXPECT_EQ(params.size(), 5UZ);

  EXPECT_EQ(params[0].type_mask, TypeFlag::Numeric | TypeFlag::String);
  EXPECT_EQ(params[1].type_mask, TypeFlag::Numeric | TypeFlag::Bool);

  MaskType const expected_c =
    std::to_underlying(TypeFlag::Any) &
    static_cast<MaskType>(~std::to_underlying(TypeFlag::String));
  EXPECT_EQ(params[2].type_mask, expected_c);

  MaskType const removed_d =
    TypeFlag::String | TypeFlag::Numeric | TypeFlag::Na;
  MaskType const expected_d =
    std::to_underlying(TypeFlag::Any) & static_cast<MaskType>(~removed_d);
  EXPECT_EQ(params[3].type_mask, expected_d);

  EXPECT_EQ(params[4].type_mask, TypeFlag::Numeric | TypeFlag::String);

  // Verify LetStmt explicit vs inferred type flags.
  auto const body = ast.body(fn.lambda);
  EXPECT_EQ(body.size(), 3UZ);
  auto const& let0 = std::get<LetStmt>(body[0]);
  auto const& let1 = std::get<LetStmt>(body[1]);
  EXPECT_FALSE(let0.has_explicit_type);
  EXPECT_EQ(let0.type_mask, std::to_underlying(TypeFlag::Any));
  EXPECT_TRUE(let1.has_explicit_type);
  EXPECT_EQ(let1.type_mask, TypeFlag::Matrix | TypeFlag::Dataframe);

  // Verify mask_to_string edge cases.
  EXPECT_EQ(mask_to_string(std::to_underlying(TypeFlag::Any)), "any");
  EXPECT_EQ(mask_to_string(std::to_underlying(TypeFlag::Na)), "na");
  EXPECT_EQ(mask_to_string(std::to_underlying(TypeFlag::None)), "unknown_type");
  EXPECT_EQ(
    mask_to_string(TypeFlag::Numeric | TypeFlag::String), "numeric|string"
  );
}

// Verifies operator precedence and right-associativity of '**'.
TEST_CASE("parser", "OperatorPrecedenceAndRightAssociativePower") {
  std::string_view const src = R"(
    func MathPrec() @ na {
      let a = 2 ** 3 ** 2;
      let b = 1 + 2 * 3 - 4 / 2 % 3;
      let c = not true or false and true;
      let d = -2 ** 2;
      return;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());

  auto const body = ast.body(std::get<FuncDecl>(ast.decls()[0]).lambda);
  EXPECT_EQ(body.size(), 5UZ);

  // a = 2 ** (3 ** 2): top-level binary op is '**', left is 2, right is (3 ** 2).
  auto const& let_a = std::get<LetStmt>(body[0]);
  auto const* pow_outer = ast.get_expr_if<BinaryExpr>(let_a.value);
  EXPECT_TRUE(pow_outer != nullptr);
  EXPECT_EQ(pow_outer->op, TokenType::OpPower);
  EXPECT_TRUE(ast.holds_expr<LiteralExpr>(pow_outer->left));
  EXPECT_TRUE(ast.holds_expr<BinaryExpr>(pow_outer->right));

  // c = (not true) or (false and true): top-level op is 'or'.
  auto const& let_c = std::get<LetStmt>(body[2]);
  auto const* or_expr = ast.get_expr_if<BinaryExpr>(let_c.value);
  EXPECT_TRUE(or_expr != nullptr);
  EXPECT_EQ(or_expr->op, TokenType::KwOr);
  EXPECT_TRUE(ast.holds_expr<UnaryExpr>(or_expr->left));
  EXPECT_TRUE(ast.holds_expr<BinaryExpr>(or_expr->right));

  // Empty return statement has an invalid ExprIndex sentinel (empty expression).
  auto const& ret_stmt = std::get<ReturnStmt>(body[4]);
  EXPECT_FALSE(ret_stmt.has_value());
  EXPECT_TRUE(ast.is_empty_expr(ret_stmt.value));
}

// Verifies function call argument rules: 1st arg defaults to 'input', array/dict allow positional.
TEST_CASE("parser", "FunctionCallArgumentRules") {
  std::string_view const src = R"(
    func Calls() @ na {
      let a = array(10.0, 20.0, 30.0);
      let d = dict(k1 = 1.0, 2.0, k3 = "three");
      let m = mean(a);
      let s = seq(1.0, end = 5.0, step = 1.0);
      return;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());

  auto const body = ast.body(std::get<FuncDecl>(ast.decls()[0]).lambda);

  // array(10, 20, 30) keeps empty argument names for positional indexing.
  auto const* call_arr =
    ast.get_expr_if<CallExpr>(std::get<LetStmt>(body[0]).value);
  EXPECT_TRUE(call_arr != nullptr);
  EXPECT_EQ(call_arr->function_name, "array");
  auto const arr_args = ast.arguments(*call_arr);
  EXPECT_EQ(arr_args.size(), 3UZ);
  EXPECT_TRUE(arr_args[0].name.empty());
  EXPECT_TRUE(arr_args[1].name.empty());
  EXPECT_TRUE(arr_args[2].name.empty());

  // dict(k1 = 1.0, 2.0, k3 = "three") mixes named and positional arguments.
  auto const* call_dict =
    ast.get_expr_if<CallExpr>(std::get<LetStmt>(body[1]).value);
  EXPECT_TRUE(call_dict != nullptr);
  auto const dict_args = ast.arguments(*call_dict);
  EXPECT_EQ(dict_args[0].name, "k1");
  EXPECT_TRUE(dict_args[1].name.empty());
  EXPECT_EQ(dict_args[2].name, "k3");

  // mean(a) maps the first unnamed argument to "input".
  auto const* call_mean =
    ast.get_expr_if<CallExpr>(std::get<LetStmt>(body[2]).value);
  EXPECT_TRUE(call_mean != nullptr);
  auto const mean_args = ast.arguments(*call_mean);
  EXPECT_EQ(mean_args.size(), 1UZ);
  EXPECT_EQ(mean_args[0].name, "input");

  // seq(1.0, end = 5.0, step = 1.0) maps first arg to "input" and keeps named args.
  auto const* call_seq =
    ast.get_expr_if<CallExpr>(std::get<LetStmt>(body[3]).value);
  EXPECT_TRUE(call_seq != nullptr);
  auto const seq_args = ast.arguments(*call_seq);
  EXPECT_EQ(seq_args.size(), 3UZ);
  EXPECT_EQ(seq_args[0].name, "input");
  EXPECT_EQ(seq_args[1].name, "end");
  EXPECT_EQ(seq_args[2].name, "step");
}

// Verifies pipeline transition syntax variations (grouped args, outer parens, multi-step chains).
TEST_CASE("parser", "PipelineTransitionVariations") {
  std::string_view const src = R"(
    pipeline ComplexPipe {
      Loaded <- ("synthetic_data.csv", true) -> LoadData -> CleanData;
      (Loaded -> AnalyzeData -> Return);
      42.0 -> SingleStep;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());
  EXPECT_EQ(ast.decl_count(), 1UZ);

  auto const& pipe = std::get<PipelineDecl>(ast.decls()[0]);
  EXPECT_EQ(pipe.name, "ComplexPipe");
  auto const transitions = ast.transitions(pipe);
  EXPECT_EQ(transitions.size(), 3UZ);

  EXPECT_EQ(transitions[0].target_var, "Loaded");
  EXPECT_EQ(ast.initial_args(transitions[0]).size(), 2UZ);
  auto const chain0 = ast.function_chain(transitions[0]);
  EXPECT_EQ(chain0.size(), 2UZ);
  EXPECT_EQ(chain0[0], "LoadData");
  EXPECT_EQ(chain0[1], "CleanData");

  EXPECT_TRUE(transitions[1].target_var.empty());
  EXPECT_EQ(ast.initial_args(transitions[1]).size(), 1UZ);
  auto const chain1 = ast.function_chain(transitions[1]);
  EXPECT_EQ(chain1.size(), 2UZ);
  EXPECT_EQ(chain1[1], "Return");
}

// Verifies parser syntax error reporting and panic-mode synchronization across declarations.
TEST_CASE("parser", "SyntaxErrorsAndSynchronization") {
  // 1. Top-level statement outside func/state/pipeline + valid subsequent func.
  {
    std::string_view const src = R"(
      let illegal_global: numeric = 10.0;
      func ValidAfterRecovery() @ numeric {
        return 1.0;
      };
    )";
    Tokenizer lex{src};
    Parser par{lex};
    auto const ast = par.parse_program();
    EXPECT_TRUE(par.has_errors());
    EXPECT_EQ(par.errors()[0].code(), ErrorCode::SyntaxError);
    // Synchronize recovers at 'func' after ';'.
    EXPECT_EQ(ast.decl_count(), 1UZ);
    EXPECT_EQ(std::get<FuncDecl>(ast.decls()[0]).name, "ValidAfterRecovery");
  }

  // 2. Unnamed 2nd argument in regular function call triggers SyntaxError.
  {
    std::string_view const src = R"(
      func BadCall() @ numeric {
        return seq(1.0, 10.0);
      };
    )";
    Tokenizer lex{src};
    Parser par{lex};
    (void)par.parse_program();
    EXPECT_TRUE(par.has_errors());
    EXPECT_STR_CONTAINS(
      par.errors()[0].message(),
      "all arguments except the first must be named"
    );
  }

  // 3. Invalid type keyword in let statement.
  {
    std::string_view const src = R"(
      func BadType() @ na {
        let x: 123 = 10.0;
        return;
      };
    )";
    Tokenizer lex{src};
    Parser par{lex};
    (void)par.parse_program();
    EXPECT_TRUE(par.has_errors());
    EXPECT_STR_CONTAINS(
      par.errors()[0].message(), "expected a valid type keyword"
    );
  }

  // 4. Missing closing parenthesis in grouped expression.
  {
    std::string_view const src = R"(
      func UnclosedParen() @ numeric {
        let x: numeric = (1.0 + 2.0;
        return x;
      };
    )";
    Tokenizer lex{src};
    Parser par{lex};
    (void)par.parse_program();
    EXPECT_TRUE(par.has_errors());
    EXPECT_STR_CONTAINS(par.errors()[0].message(), "expected ')'");
  }

  // 5. Numeric literal overflow triggers invalid numeric literal error.
  {
    std::string const huge_num = "1" + std::string(400, '0') + ".0";
    std::string const src = std::format(
      "func OverflowNum() @ numeric {{ let x = {}; return x; }};", huge_num
    );
    Tokenizer lex{src};
    Parser par{lex};
    (void)par.parse_program();
    EXPECT_TRUE(par.has_errors());
    EXPECT_STR_CONTAINS(par.errors()[0].message(), "invalid numeric literal");
  }
}

// Verifies string escape resolution (\n, \t, \r, \\, \") and string interning at parse time.
TEST_CASE("parser", "StringUnescapeAndInterning") {
  std::string_view const src = R"(
    func StrTest() @ string {
      let s1 = "line1\nline2\ttab\\slash\"quote\rret";
      let s2 = "line1\nline2\ttab\\slash\"quote\rret";
      return s1;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());
  EXPECT_EQ(ast.decl_count(), 1UZ);

  auto const body = ast.body(std::get<FuncDecl>(ast.decls()[0]).lambda);
  auto const* sv1 =
    ast.get_expr_if<std::string_view>(std::get<LetStmt>(body[0]).value);
  auto const* sv2 =
    ast.get_expr_if<std::string_view>(std::get<LetStmt>(body[1]).value);
  EXPECT_TRUE(sv1 != nullptr);
  EXPECT_TRUE(sv2 != nullptr);

  EXPECT_EQ(*sv1, "line1\nline2\ttab\\slash\"quote\rret");
  EXPECT_EQ(*sv2, "line1\nline2\ttab\\slash\"quote\rret");
  // Interned string_views point to the exact same underlying buffer in the intern pool.
  EXPECT_EQ(sv1->data(), sv2->data());
}

// Verifies flat AstArena contiguous ranges under deeply nested calls and nested lambdas.
TEST_CASE("parser", "FlatAstArenaNestedSlicesAndHelpers") {
  std::string_view const src = R"(
    func Outer(
      x: numeric,
      f: func = func(a: numeric, b: numeric = 2.0) @ numeric {
        let inner_sum = a + b;
        return inner_sum;
      }
    ) @ numeric {
      let nested = func(k: numeric) @ numeric {
        let t = k * 3.0;
        return t;
      };
      let r = sum(array(nested(x), f(x, b = 4.0)));
      return r;
    };
  )";

  Tokenizer lex{src};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());

  EXPECT_EQ(ast.decl_count(), 1U);
  EXPECT_EQ(ast.lambda_count(), 3U); // Outer, default-param lambda, nested lambda
  EXPECT_EQ(ast.param_count(), 5U);  // x, f, a, b, k
  EXPECT_EQ(ast.stmt_count(), 7U);   // 2 + 2 + 3 statements
  EXPECT_EQ(ast.call_count(), 4U);   // sum, array, nested, f
  EXPECT_TRUE(ast.used_bytes() > 0UZ);
  EXPECT_TRUE(ast.capacity_bytes() >= ast.used_bytes());

  auto const& outer = std::get<FuncDecl>(ast.decl(DeclIndex{0U}));
  EXPECT_EQ(outer.name, "Outer");
  EXPECT_TRUE(outer.lambda.is_valid());

  // Outer params stay contiguous despite inner default-value lambda having its own params.
  auto const outer_params = ast.params(outer.lambda);
  EXPECT_EQ(outer_params.size(), 2UZ);
  EXPECT_EQ(outer_params[0].name, "x");
  EXPECT_EQ(outer_params[1].name, "f");
  EXPECT_TRUE(outer_params[1].has_default());

  auto const* default_lam = ast.get_expr_if<LambdaExpr>(outer_params[1].default_value);
  EXPECT_TRUE(default_lam != nullptr);
  auto const def_params = ast.params(*default_lam);
  EXPECT_EQ(def_params.size(), 2UZ);
  EXPECT_EQ(def_params[0].name, "a");
  EXPECT_EQ(def_params[1].name, "b");
  EXPECT_EQ(ast.body(*default_lam).size(), 2UZ);

  // Outer body statements stay contiguous despite nested lambda statements inside let.
  auto const outer_body = ast.body(outer.lambda);
  EXPECT_EQ(outer_body.size(), 3UZ);
  EXPECT_EQ(std::get<LetStmt>(outer_body[0]).name, "nested");
  EXPECT_EQ(std::get<LetStmt>(outer_body[1]).name, "r");
  EXPECT_TRUE(std::holds_alternative<ReturnStmt>(outer_body[2]));

  // Nested call arguments stay contiguous inside each CallExpr.
  auto const* sum_call =
    ast.get_expr_if<CallExpr>(std::get<LetStmt>(outer_body[1]).value);
  EXPECT_TRUE(sum_call != nullptr);
  EXPECT_EQ(sum_call->function_name, "sum");
  auto const sum_args = ast.arguments(*sum_call);
  EXPECT_EQ(sum_args.size(), 1UZ);

  auto const* arr_call = ast.get_expr_if<CallExpr>(sum_args[0].value);
  EXPECT_TRUE(arr_call != nullptr);
  EXPECT_EQ(arr_call->function_name, "array");
  auto const arr_args = ast.arguments(*arr_call);
  EXPECT_EQ(arr_args.size(), 2UZ);

  auto const* f_call = ast.get_expr_if<CallExpr>(arr_args[1].value);
  EXPECT_TRUE(f_call != nullptr);
  EXPECT_EQ(f_call->function_name, "f");
  auto const f_args = ast.arguments(*f_call);
  EXPECT_EQ(f_args.size(), 2UZ);
  EXPECT_EQ(f_args[0].name, "input");
  EXPECT_EQ(f_args[1].name, "b");

  // Invalid / out-of-bounds ExprIndex checks return safe null/empty results.
  EXPECT_TRUE(ast.get_expr_if<BinaryExpr>(ExprIndex{}) == nullptr);
  EXPECT_TRUE(
    ast.get_expr_if<BinaryExpr>(ExprIndex::make(ExprKind::Binary, 99999U)) ==
    nullptr
  );
  EXPECT_TRUE(AstArena::is_empty_expr(ExprIndex{}));

  // AstArena is value-copyable without pointer aliasing.
  AstArena const ast_copy = ast;
  EXPECT_EQ(ast_copy.decl_count(), ast.decl_count());
  EXPECT_EQ(ast_copy.used_bytes(), ast.used_bytes());
  EXPECT_EQ(
    std::get<FuncDecl>(ast_copy.decl(DeclIndex{0U})).name, "Outer"
  );
}
