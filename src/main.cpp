// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
import std;
import tokenizer;
import token_type;
import parser;
import type_flag;

#ifdef _WIN32
#  include <windows.h>
#endif

auto main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) -> int {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
#endif
  std::string_view code = R"(
    func FuncTest(input: any-(string|numeric), age: numeric) @ na {
      return 40 * 2 + 10;
    };

    state DataLoad(df: dataframe, header: bool) @ dataframe {
      return df;
    }, DataPreprocess(df: dataframe) @ dataframe {
      return df;
    }, DataAnalyze(df: dataframe) @ dict {
      return df;
    };

    pipeline PipelineTest {
      Data <- ("test.csv", true) -> DataLoad -> DataPreprocess;
      Data -> DataAnalyze -> Return;
    };
  )";
  using namespace state;

  tokenizer::Tokenizer tokenizer(code);
  parser::Parser parser(tokenizer);

  auto const decl_vec = parser.parse_program();
  // prints arguments and return type (for func and state)
  auto fn = [](parser::LambdaExpr const& lambda) -> void {
    for(auto const& [index, param] : lambda.params | std::views::enumerate) {
      std::print(
        "{}: {}{}",
        param.name,
        mask_to_string(param.type_mask),
        index + 1 < lambda.params.size() ? ", " : ""
      );
    }
    std::println(") @ {} {{ .... }}", mask_to_string(lambda.return_type_mask));
  };
  // TODO: pretty-print AST.
  for(auto const& decl : decl_vec) {
    std::visit(
      [&fn]<typename T>(T const& arg) {
        if constexpr(std::is_same_v<T, parser::FuncDecl>) {
          std::print("func {}(", arg.name);
          fn(arg.lambda);
        } else if constexpr(std::is_same_v<T, parser::StateDecl>) {
          std::print("state {}(", arg.name);
          fn(arg.lambda);
        } else if constexpr(std::is_same_v<T, parser::PipelineDecl>) {
          std::println("pipeline {} {{ ... }}", arg.name);
        } else {
          std::unreachable();
        }
      },
      decl
    );
  }
  return 0;
}