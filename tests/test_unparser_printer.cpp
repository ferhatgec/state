// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for Unparser (AST -> source round-trip) and PrettyPrinter.
#include <cstdio>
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
using namespace state::unparser;
using namespace state::pretty_printer;

// Verifies AST -> Unparser::generate() -> Parser -> Unparser::generate() idempotence
// and semantic execution equivalence before and after unparsing.
TEST_CASE("unparser", "RoundTripIdempotenceAndExecutionEquivalence") {
  std::string_view const original_code = R"(
    func EmptyRet(v: any - (string | na)) @ na {
      return;
    };

    func Compute(x: numeric, scale: numeric = 2.5, tag: string = "a\nb\t\"c\\d") @ numeric {
      let inferred = (x * scale) + 10.0;
      let grouped_unary = (-x) ** 2.0;
      let fn: func = func(v: numeric = 1.0) @ numeric {
        return (-v) + inferred + (grouped_unary * 0.0);
      };
      let flag: bool = not false and (x > 0.0);
      EmptyRet(inferred);
      return if_else(
        condition = flag,
        true_fn = func() @ numeric { return fn(3.0); },
        false_fn = func() @ numeric { return 0.0; }
      );
    };

    state RunStep(start_val: numeric) @ numeric {
      let arr: array = array(1.0, 2.0, 3.0);
      let s: numeric = sum(arr);
      return Compute(start_val + s, scale = 3.0);
    };

    pipeline TestRoundTrip {
      Out <- 4.0 -> RunStep -> Return;
    };
  )";

  Tokenizer lex1{original_code};
  Parser par1{lex1};
  auto const ast1 = par1.parse_program();
  EXPECT_FALSE(par1.has_errors());

  Unparser unp{};
  std::string const regen1 = unp.generate(ast1, 2);
  EXPECT_STR_CONTAINS(regen1, "func Compute(");
  EXPECT_STR_CONTAINS(regen1, "state RunStep(");
  EXPECT_STR_CONTAINS(regen1, "pipeline TestRoundTrip");
  // Default 'input' argument name is hidden by Unparser for cleaner output.
  EXPECT_STR_CONTAINS(regen1, "sum(arr)");
  // Empty return statement formats cleanly as "return;\n" without extra space.
  EXPECT_STR_CONTAINS(regen1, "return;\n");
  // Unary expression inside binary power retains parentheses: ((-x) ** 2).
  EXPECT_STR_CONTAINS(regen1, "((-x) ** 2)");
  // Escaped string literal re-escapes special characters on unparse.
  EXPECT_STR_CONTAINS(regen1, R"("a\nb\t\"c\\d")");

  // Re-parse the unparsed code and unparse a second time: must be byte-for-byte identical.
  Tokenizer lex2{regen1};
  Parser par2{lex2};
  auto const ast2 = par2.parse_program();
  EXPECT_FALSE(par2.has_errors());

  std::string const regen2 = unp.generate(ast2, 2);
  EXPECT_EQ(regen1, regen2);

  // Execute both original and regenerated programs and verify identical numerical output.
  auto const res1 = state::test::run_program(original_code, "Out");
  auto const res2 = state::test::run_program(regen1, "Out");
  EXPECT_TRUE(res1.has_value());
  EXPECT_TRUE(res2.has_value());
  EXPECT_NEAR(state::test::as_num(*res1), state::test::as_num(*res2), 1e-12);
  // start_val=4, sum(arr)=6 -> x=10, scale=3 -> inferred=40 -> fn(3) = -3 + 40 = 37
  EXPECT_NEAR(state::test::as_num(*res1), 37.0, 1e-12);
}

// Verifies custom indentation widths and negative indentation fallback in Unparser.
TEST_CASE("unparser", "CustomAndNegativeIndentationWidth") {
  std::string_view const code = R"(
    func Ident(x: numeric) @ numeric {
      return x;
    };
  )";
  Tokenizer lex{code};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());

  Unparser unp{};
  std::string const indent4 = unp.generate(ast, 4);
  EXPECT_STR_CONTAINS(indent4, "\n    return x;\n");

  // Negative indentation falls back to DEFAULT_INDENTATION_WIDTH (2 spaces).
  std::string const indent_neg = unp.generate(ast, -5);
  EXPECT_STR_CONTAINS(indent_neg, "\n  return x;\n");
}

// Verifies PrettyPrinter formats all AST node types into a custom FILE* stream.
TEST_CASE("unparser", "PrettyPrinterFileStreamOutput") {
  std::string_view const code = R"(
    func EmptyFn() @ na {};
    state Work(x: numeric = 5.0) @ numeric {
      let y: numeric = -x + 1.0;
      print("y=%", formats = array(y));
      return y;
    };
    pipeline Flow {
      Out <- 10.0 -> Work -> Return;
    };
  )";

  Tokenizer lex{code};
  Parser par{lex};
  auto const ast = par.parse_program();
  EXPECT_FALSE(par.has_errors());

  state::test::ScopedTempFile const tmp_guard{"test_pretty_printer_out.tmp"};
  {
    std::FILE* fp = std::fopen(tmp_guard.path.c_str(), "w");
    EXPECT_TRUE(fp != nullptr);
    PrettyPrinter printer{fp, [](std::FILE* f) {
                            if(f)
                              std::fclose(f);
                          }};
    printer.print(ast);
  }

  std::ifstream ifs{tmp_guard.path};
  std::string const printed{
    std::istreambuf_iterator<char>{ifs}, std::istreambuf_iterator<char>{}
  };
  ifs.close();

  EXPECT_STR_CONTAINS(printed, "FuncDecl: EmptyFn");
  EXPECT_STR_CONTAINS(printed, "<empty>");
  EXPECT_STR_CONTAINS(printed, "StateDecl: Work");
  EXPECT_STR_CONTAINS(printed, "LetStmt: y");
  EXPECT_STR_CONTAINS(printed, "ExprStmt: Call(print");
  EXPECT_STR_CONTAINS(printed, "ReturnStmt: y");
  EXPECT_STR_CONTAINS(printed, "PipelineDecl: Flow");
  EXPECT_STR_CONTAINS(printed, "Transition: Target=Out");
}
