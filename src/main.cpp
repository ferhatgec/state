// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
import std;
import tokenizer;
import token_type;
import parser;
import type_flag;
import semantic_validator;
import pretty_printer;
import unparser;
import state;
import interpreter;
import ccssvv;

#ifdef _WIN32
#  include <windows.h>
#endif

namespace {
auto run(std::string_view code) -> void {
  using namespace state;

  tokenizer::Tokenizer tokenizer(code);
  parser::Parser parser(tokenizer);
  validator::SemanticValidator sem_val{};
  auto const ast = parser.parse_program();
  try {
    sem_val.validate(ast);
  } catch(std::exception const& e) {
    std::println("statE error: {}", e.what());
  }
  interpreter::Interpreter interpreter{};
  try {
    interpreter.execute(ast);
  } catch(std::runtime_error& err) {
    std::println("{}", err.what());
  }
}
} // namespace

auto main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) -> int {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
#endif

  using namespace ccssvv;
  std::println(
    "AVX2 supported: {}", DefaultScanner::scanner_type() == ScannerType::AVX2
  );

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
  validator::SemanticValidator sem_val{};
  auto const decl_vec = parser.parse_program();

  // TODO: this will return std::expected<void, std::vector<SemanticError>>
  sem_val.validate(decl_vec);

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
      [&fn]<typename T>(T const& arg) -> void {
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
  sem_val.flush();
  {
    // semantic validator test code
    std::string_view sem_val_test_code = R"(
    func FuncTest(name: string, age: numeric) @ any {
      let data: any = (3.1415) * 2 ** 2;
      let fn: func = func(age_param: numeric) @ numeric {
        return age_param + data ** 2;
      };
      return data;
    };

    state Test(input: string) @ dataframe {
      FuncTest(); # it will throw here so 2nd example will not work for now.
      FunctionTests();
    };

    pipeline TestPipeline {
      Data <- "test" -> Test -> Return;
    };
  )";

    tokenizer::Tokenizer sem_val_tokenizer(sem_val_test_code);
    parser::Parser sem_val_parser(sem_val_tokenizer);
    auto const sem_val_decl_vec = sem_val_parser.parse_program();
    try {
      sem_val.validate(sem_val_decl_vec);
    } catch(std::exception const& e) {
      std::println("statE error: {}", e.what());
    }
    pretty_printer::PrettyPrinter pretty_printer{};
    pretty_printer.print(sem_val_decl_vec);
    unparser::Unparser unparser{};
    std::println("regenerated AST: \n{}", unparser.generate(sem_val_decl_vec));
  }
  sem_val.flush();

  data_structs::DataFrame df;
  df.add_column(
    "age",
    std::vector<runtime_value::RuntimeValue>{
      10.0, 20.0, 15.0, 14.0, 29.0, 31.0, state::NaType{}}
  );
  df.print();
  data_structs::Dict dict;
  dict["name"] = "John Doe";
  dict.print();
  {
    std::string_view interpreter_test_code = R"(
    func FuncTest(name: string, age: numeric) @ any {
      let data: any = (3.1415) * 2 ** 2;
      let fn: func = func(age_param: numeric) @ numeric {
        return age_param + data ** 2;
      };
      return data;
    };

    state Test(input: string) @ numeric|string {
      let x: any = FuncTest(name = input, age = 10);
      print("%", formats=array(x));
      return x;
    };

    pipeline TestPipeline {
      Data <- "Hello" -> Test -> Return;
    };
  )";

    run(interpreter_test_code);
  }

  // math example code
  {
    std::string_view math_code = R"(
        func TestMath() @ dict {
          let val: numeric = 10.5;
          print("original val    : %", formats=array(val));
          print("round           : %", formats=array(round(val)));
          print("floor           : %", formats=array(floor(val)));
          print("ceil            : %", formats=array(ceil(val)));

          print("log10(100)      : %", formats=array(log10(input = 100)));
          print("exp(1)          : %", formats=array(exp(input = 1)));

          print("erf(1.0)        : %", formats=array(erf(input = 1.0)));

          print("gamma(6) (5!)   : %", formats=array(tgamma(input = 6)));

          return dict(success = true);
        };

        func TestNASafety(val: numeric|na) @ numeric|na {
          let result: numeric|na = sqrt(input = val);

          if_else(
            condition = is_na(input = result),
            true_fn = func() @ na {
              print("Warning: Cannot calculate square root of NA!");
              return;
             },
            false_fn = func() @ na {
              print("Successful Sqrt : %", formats=array(result));
              return;
            }
          );

          return result;
        };

        func TestTrigonometry() @ dict {
          let pi: numeric = 3.14159265;

          print("sin(PI / 2)     : %", formats=array(sin(input = pi / 2)));
          print("cos(PI)         : %", formats=array(cos(input = pi)));
          print("tanh(0)         : %", formats=array(tanh(input = 0)));

          return dict(status = "OK");
      };

      state RunAllTests(start_flag: bool) @ dict {
        TestMath();
        TestTrigonometry();

        TestNASafety(val = 144);
        TestNASafety(val = na());

        return dict(tests_finished = true);
      };

      pipeline SystemTest {
        Results <- true -> RunAllTests -> Return;
      };
      )";

    run(math_code);
  }
  // matrix test code
  {
    std::string_view matrix_code = R"(
    func TestLinearAlgebra() @ dict {
      let A: matrix = matrix(rows=2.0, cols=2.0, value=2.0);
      let B: matrix = matrix(rows=2.0, cols=2.0, value=3.0);

      set(input=A, r=0.0, c=1.0, to=5.0);
      set(input=A, r=1.0, c=0.0, to=7.0);

      let a_01: numeric = get(input=A, r=0.0, c=1.0);
      print("A(0,1): (expected 5): %", formats=array(a_01));

      let A_T: matrix   = transpose(input=A);
      let A_inv: matrix = inverse(input=A);
      let tr: numeric   = trace(input=A);
      let C: matrix     = matmul(a=A, b=B);

      print("A * B:\n%", formats=array(C));

      return dict(status="OK");
    };

    func TestRegression() @ dict {
      let X: matrix = matrix(rows=3.0, cols=1.0, value=0.0);
      set(input=X, r=0.0, c=0.0, to=1.0);
      set(input=X, r=1.0, c=0.0, to=2.0);
      set(input=X, r=2.0, c=0.0, to=3.0);

      let Y: matrix = matrix(rows=3.0, cols=1.0, value=0.0);
      set(input=Y, r=0.0, c=0.0, to=3.0);
      set(input=Y, r=1.0, c=0.0, to=5.0);
      set(input=Y, r=2.0, c=0.0, to=7.0);

      let model: dict = lm(x=X, y=Y, intercept=true);

      print("R^2: %", formats=array(get(input=model, keys="r_squared")));

      print("Coeff matrix (Beta):\n%", formats=array(get(input=model, keys="coefficients")));

      print("Standard errors:\n%", formats=array(get(input=model, keys="standard_errors")));

      return model;
    };

    state RunMatrixTests(start: bool) @ dict {
      TestLinearAlgebra();
      TestRegression();
      return dict(success=true);
    };

    pipeline ML_Flow {
      Results <- true -> RunMatrixTests -> Return;
    };
    )";

    run(matrix_code);
  }

  {
    std::string_view utils_code = R"(
    func ProcessArray(arr: array) @ array {
      let mapped: array = map(input=arr, fn=func(x: numeric) @ numeric {
        return x * x;
      });

      for_each(input=mapped, fn=func(x: numeric) @ na {
        print("Val: %", formats=array(x));
        return na();
      });

      return mapped;
    };

    state RunUtilsTests(start: bool) @ dict {
      let s: array = seq(start=1.0, end=5.0, step=1.0);
      let mat: any = matrix(s);
      print("Array -> Matrix cast, no row/column spec.: %", formats=array(mat));

      let len_s: numeric = len(input=s);
      print("Seq len: %. Seq: %", formats=array(len_s, s));

      let type_s: string = type_of(input=s);
      print("Type of s: %", formats=array(type_s));

      let copied: array = copy(input=s);
      set(input=copied, indices=0, to=99.0);

      print("Original [0]: %", formats=array(get(input=s, indices=0.0)));
      print("Copied [0]: %", formats=array(get(input=copied, indices=0.0)));

      ProcessArray(arr=s);

      return dict(success=true);
    };

    pipeline Utils_Flow {
      Res <- true -> RunUtilsTests -> Return;
    };
    )";

    run(utils_code);
  }
  return 0;
}