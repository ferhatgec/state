// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
import std;
import tokenizer;
import token_type;

#ifdef _WIN32
# include <windows.h>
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
  for(
    auto token = tokenizer.next_token();
    token.type != TokenType::EndOfFile && token.type != TokenType::Illegal;
    token = tokenizer.next_token()
  ) {
    std::println("{}", token);
  }
  return 0;
}