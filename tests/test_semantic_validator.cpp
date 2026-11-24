// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
// Unit tests for SemanticValidator covering all static analysis rules and ErrorCodes.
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
using namespace state::runtime_value;
using namespace state::test;

// Verifies MissingPipeline when a program declares no pipeline.
TEST_CASE("validator", "MissingPipelineError") {
  auto const errs = validate_only(R"(
    func Helper(x: numeric) @ numeric {
      return x * 2.0;
    };
  )");
  EXPECT_FALSE(errs.empty());
  EXPECT_EQ(errs[0].code(), ErrorCode::MissingPipeline);
}

// Verifies DuplicateDeclaration for functions, states, pipelines, builtins, and parameters.
TEST_CASE("validator", "DuplicateDeclarationsAndBuiltinShadowing") {
  // 1. Shadowing built-in function with func or state.
  {
    auto const errs = validate_only(R"(
      func mean(x: array) @ numeric { return 0.0; };
      state S(x: numeric) @ numeric { return x; };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::DuplicateDeclaration);
    EXPECT_STR_CONTAINS(errs[0].message(), "cannot shadow built-in function");
  }
  {
    auto const errs = validate_only(R"(
      state pca(x: matrix) @ dict { return dict(); };
      pipeline P { matrix(rows=1.0, cols=1.0) -> pca -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::DuplicateDeclaration);
  }

  // 2. Duplicate func, duplicate state, duplicate pipeline, and func/state collision.
  {
    auto const errs = validate_only(R"(
      func DupFn(x: numeric) @ numeric { return x; };
      func DupFn(x: numeric) @ numeric { return x; };
      state DupFn(x: numeric) @ numeric { return x; };
      state DupSt(x: numeric) @ numeric { return x; };
      state DupSt(x: numeric) @ numeric { return x; };
      pipeline DupPipe { 1.0 -> DupSt -> Return; };
      pipeline DupPipe { 1.0 -> DupSt -> Return; };
    )");
    EXPECT_EQ(errs.size(), 4UZ);
    for(auto const& e : errs) {
      EXPECT_EQ(e.code(), ErrorCode::DuplicateDeclaration);
    }
  }

  // 3. Duplicate parameter name in function signature.
  {
    auto const errs = validate_only(R"(
      func BadParams(a: numeric, a: string = "dup") @ numeric {
        return a;
      };
      state S(x: numeric) @ numeric { return x; };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::DuplicateDeclaration);
    EXPECT_STR_CONTAINS(errs[0].message(), "duplicate parameter 'a'");
  }
}

// Verifies state restrictions: >= 1 param, non-na return type, no direct state calls, pipeline state-only calls.
TEST_CASE("validator", "StateAndPipelineRestrictions") {
  // 1. State with zero parameters or returning 'na'.
  {
    auto const errs = validate_only(R"(
      state ZeroParamState() @ na {
        return;
      };
      pipeline P { ZeroParamState -> Return; };
    )");
    EXPECT_TRUE(errs.size() >= 2UZ);
    EXPECT_EQ(errs[0].code(), ErrorCode::InvalidStateCall);
    EXPECT_EQ(errs[1].code(), ErrorCode::InvalidStateCall);
  }

  // 2. Calling a state from inside a function or another state is forbidden.
  {
    auto const errs = validate_only(R"(
      state Worker(x: numeric) @ numeric {
        return x + 1.0;
      };
      state Caller(x: numeric) @ numeric {
        return Worker(x);
      };
      pipeline P { 1.0 -> Caller -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::InvalidStateCall);
    EXPECT_STR_CONTAINS(
      errs[0].message(), "cannot call state 'Worker' from inside"
    );
  }

  // 3. Pipeline attempting to call a regular function instead of a state.
  {
    auto const errs = validate_only(R"(
      func PureFn(x: numeric) @ numeric {
        return x * 2.0;
      };
      pipeline P {
        1.0 -> PureFn -> Return;
      };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::InvalidStateCall);
    EXPECT_STR_CONTAINS(errs[0].message(), "pipelines can only call states");
  }
}

// Verifies type checking for let statements, return statements, missing returns, and default params.
TEST_CASE("validator", "VariableReturnAndDefaultParamTypeMismatches") {
  // 1. Let initializer type mismatch.
  {
    auto const errs = validate_only(R"(
      state S(x: numeric) @ numeric {
        let bad: numeric = "not a number";
        return x;
      };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::TypeMismatch);
    EXPECT_STR_CONTAINS(errs[0].message(), "variable 'bad' expects type 'numeric'");
  }

  // 2. Return value type mismatch.
  {
    auto const errs = validate_only(R"(
      state S(x: numeric) @ string {
        return x + 1.0;
      };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::TypeMismatch);
    EXPECT_STR_CONTAINS(errs[0].message(), "return type mismatch");
  }

  // 3. Missing return statement when return type does not include 'na'.
  {
    auto const errs = validate_only(R"(
      func NoReturn(x: numeric) @ numeric {
        let y: numeric = x + 1.0;
      };
      state S(x: numeric) @ numeric { return x; };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::TypeMismatch);
    EXPECT_STR_CONTAINS(errs[0].message(), "has no return statement");
  }

  // 4. Default parameter value incompatible with declared parameter type.
  {
    auto const errs = validate_only(R"(
      func BadDefault(x: numeric = "wrong") @ numeric {
        return x;
      };
      state S(x: numeric) @ numeric { return x; };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_FALSE(errs.empty());
    EXPECT_EQ(errs[0].code(), ErrorCode::TypeMismatch);
    EXPECT_STR_CONTAINS(errs[0].message(), "default value for parameter 'x'");
  }
}

// Verifies binary and unary operator type checking and pipeline argument validation.
TEST_CASE("validator", "OperatorAndPipelineArgumentTypeChecking") {
  // 1. Invalid binary and unary operators.
  {
    auto const errs = validate_only(R"(
      state S(x: numeric) @ numeric {
        let b1 = "hello" - "world";
        let b2 = "hello" + 5.0;
        let b3 = true + 1.0;
        let u1 = -"hello";
        let u2 = not 42.0;
        return x;
      };
      pipeline P { 1.0 -> S -> Return; };
    )");
    EXPECT_EQ(errs.size(), 5UZ);
    for(auto const& e : errs) {
      EXPECT_EQ(e.code(), ErrorCode::TypeMismatch);
    }
  }

  // 2. Pipeline argument count and type mismatch (including non-defaulted parameter matching).
  {
    auto const errs = validate_only(R"(
      state MultiArg(a: numeric = 1.0, b: string, c: bool = true) @ numeric {
        return a;
      };
      pipeline P {
        # Passing numeric where required parameter 'b' expects 'string'
        10.0 -> MultiArg -> Return;
        # Passing too many arguments (4 > 3)
        (1.0, "ok", true, 99.0) -> MultiArg -> Return;
      };
    )");
    EXPECT_EQ(errs.size(), 2UZ);
    EXPECT_EQ(errs[0].code(), ErrorCode::TypeMismatch);
    EXPECT_EQ(errs[1].code(), ErrorCode::MissingArgument);
  }
}

// Verifies call validation: UndefinedSymbol, NotInvocable, UnknownArgument, DuplicateArgument, MissingArgument.
TEST_CASE("validator", "FunctionAndBuiltinCallValidation") {
  auto const errs = validate_only(R"(
    func TargetFn(a: numeric, b: string, c: bool = false) @ numeric {
      return a;
    };

    state S(x: numeric) @ numeric {
      let u = undefined_var + 1.0;
      let f = UndefinedFunc(1.0);
      let not_fn: numeric = 10.0;
      let bad_inv = not_fn(1.0);

      # User function argument errors
      let u1 = TargetFn(1.0, b = "ok", unknown_param = 2.0);
      let u2 = TargetFn(1.0, a = 2.0, b = "ok");
      let u3 = TargetFn(1.0);
      let u4 = TargetFn(1.0, b = 999.0);

      # Built-in function argument errors
      let b1 = seq(1.0, end = 5.0, bogus = 1.0);
      let b2 = seq(1.0, start = 2.0, end = 5.0);
      let b3 = seq(1.0);
      let b4 = seq(1.0, end = "five");

      return x;
    };

    pipeline P { 1.0 -> S -> Return; };
  )");

  EXPECT_EQ(errs.size(), 11UZ);
  EXPECT_EQ(errs[0].code(), ErrorCode::UndefinedSymbol);
  EXPECT_EQ(errs[1].code(), ErrorCode::UndefinedSymbol);
  EXPECT_EQ(errs[2].code(), ErrorCode::NotInvocable);
  EXPECT_EQ(errs[3].code(), ErrorCode::UnknownArgument);
  EXPECT_EQ(errs[4].code(), ErrorCode::DuplicateArgument);
  EXPECT_EQ(errs[5].code(), ErrorCode::MissingArgument);
  EXPECT_EQ(errs[6].code(), ErrorCode::TypeMismatch);
  EXPECT_EQ(errs[7].code(), ErrorCode::UnknownArgument);
  EXPECT_EQ(errs[8].code(), ErrorCode::DuplicateArgument);
  EXPECT_EQ(errs[9].code(), ErrorCode::MissingArgument);
  EXPECT_EQ(errs[10].code(), ErrorCode::TypeMismatch);
}

// Verifies pipeline state-to-state return/param type mismatch and SemanticValidator reuse via flush().
TEST_CASE("validator", "PipelineChainTypeMismatchAndValidatorReuse") {
  // 1. StateA returns string, StateB expects numeric -> TypeMismatch in pipeline chain.
  auto const chain_errs = validate_only(R"(
    state StateA(x: numeric) @ string {
      return string(x);
    }, StateB(y: numeric) @ numeric {
      return y + 1.0;
    };

    pipeline BadChain {
      Out <- 10.0 -> StateA -> StateB -> Return;
    };
  )");
  EXPECT_EQ(chain_errs.size(), 1UZ);
  EXPECT_EQ(chain_errs[0].code(), ErrorCode::TypeMismatch);
  EXPECT_STR_CONTAINS(chain_errs[0].message(), "StateB");

  // 2. Reusing the same SemanticValidator instance across two programs clears state properly.
  validator::SemanticValidator reusable_sem{};
  {
    std::string_view const bad_src = R"(
      func Bad() @ numeric { return "wrong"; };
    )";
    tokenizer::Tokenizer lex{bad_src};
    parser::Parser par{lex};
    auto const ast = par.parse_program();
    auto const res = reusable_sem.validate(ast, bad_src);
    EXPECT_FALSE(res.has_value());
  }
  {
    std::string_view const good_src = R"(
      state Good(x: numeric) @ numeric { return x * 2.0; };
      pipeline P { Out <- 5.0 -> Good -> Return; };
    )";
    tokenizer::Tokenizer lex{good_src};
    parser::Parser par{lex};
    auto const ast = par.parse_program();
    auto const res = reusable_sem.validate(ast, good_src);
    EXPECT_TRUE(res.has_value());
  }
}
