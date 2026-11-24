// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for Tokenizer and TokenType.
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

// Verifies empty and whitespace-only input produces EndOfFile.
TEST_CASE("tokenizer", "EmptyAndWhitespaceInput") {
  {
    Tokenizer lex{std::string_view{""}};
    auto const tok = lex.next_token();
    EXPECT_EQ(tok.type, TokenType::EndOfFile);
    EXPECT_EQ(tok.line, 1U);
    EXPECT_EQ(tok.column, 1U);
    // Repeated calls at EOF remain at EndOfFile.
    EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
  }
  {
    Tokenizer lex{std::string_view{"   \t\r\n  \n\t  "}};
    auto const tok = lex.next_token();
    EXPECT_EQ(tok.type, TokenType::EndOfFile);
    EXPECT_EQ(tok.line, 3U);
  }
}

// Verifies single-line '#' comments are skipped and line numbers advance.
TEST_CASE("tokenizer", "SingleLineComments") {
  std::string_view const src =
    "# leading comment\n"
    "let # inline comment\n"
    "# comment at EOF without newline";
  Tokenizer lex{src};

  auto const t1 = lex.next_token();
  EXPECT_EQ(t1.type, TokenType::KwLet);
  EXPECT_EQ(t1.line, 2U);
  EXPECT_EQ(t1.column, 1U);

  auto const t2 = lex.next_token();
  EXPECT_EQ(t2.type, TokenType::EndOfFile);
}

// Verifies all language keywords and type keywords resolve to their exact TokenType.
TEST_CASE("tokenizer", "KeywordsAndTypeKeywords") {
  std::string_view const src =
    "func state pipeline let return and or not "
    "any numeric string bool dataframe dict array matrix na true false";
  Tokenizer lex{src};

  std::array<TokenType, 19> const expected{
    TokenType::KwFunc,
    TokenType::KwState,
    TokenType::KwPipeline,
    TokenType::KwLet,
    TokenType::KwReturn,
    TokenType::KwAnd,
    TokenType::KwOr,
    TokenType::KwNot,
    TokenType::TypeAny,
    TokenType::TypeNumeric,
    TokenType::TypeString,
    TokenType::TypeBool,
    TokenType::TypeDataframe,
    TokenType::TypeDict,
    TokenType::TypeArray,
    TokenType::TypeMatrix,
    TokenType::TypeNa,
    TokenType::LitTrue,
    TokenType::LitFalse,
  };

  for(auto const exp : expected) {
    auto const tok = lex.next_token();
    EXPECT_EQ(tok.type, exp);
  }
  EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
}

// Verifies identifiers with keyword prefixes/suffixes or same length do not false-match keywords.
TEST_CASE("tokenizer", "IdentifierVsKeywordBoundaries") {
  std::string_view const src =
    "or_val na_1 andy not_x any_type let1 func_a bools dicts truer "
    "states arrays falsy returns strings matrix2 numerics pipelines dataframes "
    "_leading_underscore a1_b2_C3";
  Tokenizer lex{src};

  for(auto i = 0UZ; i < 21UZ; ++i) {
    auto const tok = lex.next_token();
    EXPECT_EQ(tok.type, TokenType::Identifier);
  }
  EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
}

// Verifies all single-character and multi-character operators and delimiters.
TEST_CASE("tokenizer", "OperatorsAndDelimiters") {
  std::string_view const src =
    "( ) { } , ; : @ | % + / * ** = == != < <= <- > >= - ->";
  Tokenizer lex{src};

  std::array<TokenType, 24> const expected{
    TokenType::LParen,
    TokenType::RParen,
    TokenType::LBrace,
    TokenType::RBrace,
    TokenType::Comma,
    TokenType::Semicolon,
    TokenType::Colon,
    TokenType::OpAt,
    TokenType::OpUnion,
    TokenType::OpModulo,
    TokenType::OpPlus,
    TokenType::OpDivide,
    TokenType::OpMultiply,
    TokenType::OpPower,
    TokenType::OpAssign,
    TokenType::OpEqual,
    TokenType::OpNotEqual,
    TokenType::OpLess,
    TokenType::OpLessEqual,
    TokenType::OpArrowLeft,
    TokenType::OpGreater,
    TokenType::OpGreaterEqual,
    TokenType::OpMinus,
    TokenType::OpArrowRight,
  };

  for(auto const exp : expected) {
    auto const tok = lex.next_token();
    EXPECT_EQ(tok.type, exp);
  }
  EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
}

// Verifies adjacent operator disambiguation without spaces (e.g. a<-10->b, x***y, a!=b).
TEST_CASE("tokenizer", "AdjacentOperatorsWithoutWhitespace") {
  Tokenizer lex{std::string_view{"a<-10->b***c!=d<=e>=f==g"}};

  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::OpArrowLeft);
  EXPECT_EQ(lex.next_token().type, TokenType::LitNumber);
  EXPECT_EQ(lex.next_token().type, TokenType::OpArrowRight);
  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::OpPower);
  EXPECT_EQ(lex.next_token().type, TokenType::OpMultiply);
  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::OpNotEqual);
  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::OpLessEqual);
  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::OpGreaterEqual);
  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::OpEqual);
  EXPECT_EQ(lex.next_token().type, TokenType::Identifier);
  EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
}

// Verifies numeric literal scanning including integers, decimals, leading/trailing/multiple dots.
TEST_CASE("tokenizer", "NumericLiteralsAndTrailingDot") {
  Tokenizer lex{std::string_view{"0 42 3.14159 0.0001 10. .5 1.2.3"}};

  auto const t0 = lex.next_token();
  EXPECT_EQ(t0.type, TokenType::LitNumber);
  EXPECT_EQ(t0.spelling, "0");

  auto const t1 = lex.next_token();
  EXPECT_EQ(t1.type, TokenType::LitNumber);
  EXPECT_EQ(t1.spelling, "42");

  auto const t2 = lex.next_token();
  EXPECT_EQ(t2.type, TokenType::LitNumber);
  EXPECT_EQ(t2.spelling, "3.14159");

  auto const t3 = lex.next_token();
  EXPECT_EQ(t3.type, TokenType::LitNumber);
  EXPECT_EQ(t3.spelling, "0.0001");

  // '10.' without following digit scans '10' as number and '.' as Illegal.
  auto const t4 = lex.next_token();
  EXPECT_EQ(t4.type, TokenType::LitNumber);
  EXPECT_EQ(t4.spelling, "10");

  auto const t5 = lex.next_token();
  EXPECT_EQ(t5.type, TokenType::Illegal);
  EXPECT_EQ(t5.spelling, ".");

  // '.5' scans '.' as Illegal and '5' as LitNumber.
  auto const t6 = lex.next_token();
  EXPECT_EQ(t6.type, TokenType::Illegal);
  EXPECT_EQ(t6.spelling, ".");

  auto const t7 = lex.next_token();
  EXPECT_EQ(t7.type, TokenType::LitNumber);
  EXPECT_EQ(t7.spelling, "5");

  // '1.2.3' scans '1.2' as LitNumber, '.' as Illegal, and '3' as LitNumber.
  auto const t8 = lex.next_token();
  EXPECT_EQ(t8.type, TokenType::LitNumber);
  EXPECT_EQ(t8.spelling, "1.2");

  auto const t9 = lex.next_token();
  EXPECT_EQ(t9.type, TokenType::Illegal);
  EXPECT_EQ(t9.spelling, ".");

  auto const t10 = lex.next_token();
  EXPECT_EQ(t10.type, TokenType::LitNumber);
  EXPECT_EQ(t10.spelling, "3");
}

// Verifies string literals, escape sequences, and unterminated string errors.
TEST_CASE("tokenizer", "StringLiteralsAndEscapes") {
  {
    Tokenizer lex{std::string_view{R"("hello" "" "with \"escaped\" quotes" "line\n\ttab")"}};
    auto const s1 = lex.next_token();
    EXPECT_EQ(s1.type, TokenType::LitString);
    EXPECT_EQ(s1.spelling, "\"hello\"");

    auto const s2 = lex.next_token();
    EXPECT_EQ(s2.type, TokenType::LitString);
    EXPECT_EQ(s2.spelling, "\"\"");

    auto const s3 = lex.next_token();
    EXPECT_EQ(s3.type, TokenType::LitString);
    EXPECT_EQ(s3.spelling, R"("with \"escaped\" quotes")");

    auto const s4 = lex.next_token();
    EXPECT_EQ(s4.type, TokenType::LitString);
    EXPECT_EQ(s4.spelling, R"("line\n\ttab")");
    EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
  }
  {
    // Unterminated string literal returns TokenType::Illegal.
    Tokenizer lex{std::string_view{"\"unterminated string"}};
    EXPECT_EQ(lex.next_token().type, TokenType::Illegal);
  }
  {
    // Unterminated string ending with trailing backslash returns TokenType::Illegal.
    Tokenizer lex{std::string_view{"\"trailing backslash\\"}};
    EXPECT_EQ(lex.next_token().type, TokenType::Illegal);
  }
}

// Verifies illegal characters ('!', '$', '?', '~') produce TokenType::Illegal.
TEST_CASE("tokenizer", "IllegalCharacters") {
  Tokenizer lex{std::string_view{"! $ ? ~"}};
  EXPECT_EQ(lex.next_token().type, TokenType::Illegal);
  EXPECT_EQ(lex.next_token().type, TokenType::Illegal);
  EXPECT_EQ(lex.next_token().type, TokenType::Illegal);
  EXPECT_EQ(lex.next_token().type, TokenType::Illegal);
  EXPECT_EQ(lex.next_token().type, TokenType::EndOfFile);
}

// Verifies peek_token() caches without advancing and matches subsequent next_token().
TEST_CASE("tokenizer", "PeekTokenIdempotenceAndLineColumnTracking") {
  std::string_view const src = "let x: numeric = 10;\nreturn x;";
  Tokenizer lex{src};

  auto const p1 = lex.peek_token();
  auto const p2 = lex.peek_token();
  EXPECT_EQ(p1.type, TokenType::KwLet);
  EXPECT_EQ(p2.type, TokenType::KwLet);
  EXPECT_EQ(p1.line, 1U);
  EXPECT_EQ(p1.column, 1U);

  auto const n1 = lex.next_token();
  EXPECT_EQ(n1.type, TokenType::KwLet);

  auto const id = lex.next_token();
  EXPECT_EQ(id.type, TokenType::Identifier);
  EXPECT_EQ(id.spelling, "x");
  EXPECT_EQ(id.line, 1U);
  EXPECT_EQ(id.column, 5U);

  // Consume remaining tokens on line 1.
  EXPECT_EQ(lex.next_token().type, TokenType::Colon);
  EXPECT_EQ(lex.next_token().type, TokenType::TypeNumeric);
  EXPECT_EQ(lex.next_token().type, TokenType::OpAssign);
  EXPECT_EQ(lex.next_token().type, TokenType::LitNumber);
  EXPECT_EQ(lex.next_token().type, TokenType::Semicolon);

  // Line 2 token positions.
  auto const ret_tok = lex.peek_token();
  EXPECT_EQ(ret_tok.type, TokenType::KwReturn);
  EXPECT_EQ(ret_tok.line, 2U);
  EXPECT_EQ(ret_tok.column, 1U);
  EXPECT_EQ(lex.next_token().type, TokenType::KwReturn);

  auto const x2_tok = lex.next_token();
  EXPECT_EQ(x2_tok.type, TokenType::Identifier);
  EXPECT_EQ(x2_tok.line, 2U);
  EXPECT_EQ(x2_tok.column, 8U);

  // Verify std::formatter specializations for TokenType and Token.
  EXPECT_EQ(std::format("{}", TokenType::KwPipeline), "pipeline");
  EXPECT_STR_CONTAINS(std::format("{}", x2_tok), "'x' at 2:8");
}
