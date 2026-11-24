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
auto run(std::string_view code) -> bool {
  using namespace state;

  tokenizer::Tokenizer tokenizer(code);
  parser::Parser parser(tokenizer);
  validator::SemanticValidator sem_val{};
  auto const ast = parser.parse_program();

  if(parser.has_errors()) {
    for(auto const& err : parser.errors()) {
      std::println("{}", err);
    }
    return false;
  }

  if(auto val_res = sem_val.validate(ast, code); !val_res) {
    for(auto const& err : val_res.error()) {
      std::println("{}", err);
    }
    return false;
  }

  interpreter::Interpreter interpreter{code};
  if(auto res = interpreter.execute(ast); !res) {
    std::println("{}", res.error());
    return false;
  }
  return true;
}
} // namespace

auto main(int argc, char* argv[]) -> int {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  if(HANDLE const h_out = GetStdHandle(STD_OUTPUT_HANDLE);
     h_out != INVALID_HANDLE_VALUE) {
    DWORD mode = 0;
    if(GetConsoleMode(h_out, &mode)) {
      SetConsoleMode(h_out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
  }
#endif

  if(argc > 1) {
    std::filesystem::path const script_path{argv[1]};
    std::ifstream ifs{script_path};
    if(!ifs) {
      std::println(
        std::cerr, "error: cannot open script file '{}'.", script_path.string()
      );
      return 1;
    }
    std::string const script_code{
      std::istreambuf_iterator<char>{ifs}, std::istreambuf_iterator<char>{}
    };
    return run(script_code) ? 0 : 1;
  }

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

  (void)sem_val.validate(decl_vec);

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
      FuncTest();
      FunctionTests();
    };

    pipeline TestPipeline {
      Data <- "test" -> Test -> Return;
    };
  )";

    tokenizer::Tokenizer sem_val_tokenizer(sem_val_test_code);
    parser::Parser sem_val_parser(sem_val_tokenizer);
    auto const sem_val_decl_vec = sem_val_parser.parse_program();
    if(
      auto val_res = sem_val.validate(sem_val_decl_vec, sem_val_test_code);
      !val_res
    ) {
      for(auto const& err : val_res.error()) {
        std::println("{}", err);
      }
    }
    pretty_printer::PrettyPrinter pretty_printer{};
    pretty_printer.print(sem_val_decl_vec);
    unparser::Unparser unparser{};
    std::println("regenerated AST: \n{}", unparser.generate(sem_val_decl_vec));
  }
  sem_val.flush();

  data_structs::DataFrame df;
  (void)df.add_column(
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

  {
    std::string_view vectorization_code = R"(
    state TestVectorization(start: bool) @ dict {
      let x: array = seq(start = -2.0, end = 5.0, step = 1.0);
      print("x                  : %", formats=array(x));

      # scalar - array arithmetic
      let y: array = (x * 2.0) + 10.0;
      print("2*x + 10           : %", formats=array(y));

      # array + array
      print("x + y              : %", formats=array(x + y));

      # boolean mask and combined filtering
      let mask: array = (x > 0.0) and (x <= 3.0);
      print("0 < x <= 3 mask    : %", formats=array(mask));

      # filtered array from boolean mask
      let filtered: array = get(input = x, indices = mask);
      print("Filtered x         : %", formats=array(filtered));

      let clamped: array = copy(input = x);
      set(input = clamped, indices = clamped < 0.0, to = 0.0);
      print("Clamped (x < 0 -> 0): %", formats=array(clamped));

      # string vectorization
      let cities: array = array("Ankara", "Istanbul", "Izmir");
      print("Prefixed cities    : %", formats=array("TR_" + cities));
      print("Is Istanbul?       : %", formats=array(cities == "Istanbul"));

      let M: matrix = matrix(rows = 2.0, cols = 2.0, value = 4.0);
      print("M * 3 + 1:\n%", formats=array((M * 3.0) + 1.0));

      return dict(ok = true);
    };

    pipeline VectorFlow {
      Out <- true -> TestVectorization -> Return;
    };
    )";

    run(vectorization_code);
  }
  {
    std::string_view wrangling_code = R"(
    state TestWrangling(start: bool) @ dict {
      let df: dataframe = read_csv(file = "synthetic_data.csv");
      print("Columns: %", formats=array(colnames(input = df)));

      print("First 3 rows:%", formats=array(head(input = df, n = 3)));
      print("Describe Summary:%", formats=array(describe(input = df)));

      # mean imputation instead of dropping NA rows
      let filled: dataframe = fill_na(input = df, strategy = "mean");

      let tv: array    = get(input = filled, cols = "TV_Budget");
      let radio: array = get(input = filled, cols = "Radio_Budget");
      let with_total: dataframe = mutate(
        input = filled,
        col   = "Total_Budget",
        value = tv + radio
      );

      let categorized: dataframe = mutate(
        input = with_total,
        col   = "Tier",
        value = func(Total_Budget: numeric) @ string {
          return if_else(
            condition = Total_Budget > 200.0,
            true_fn   = func() @ string { return "High"; },
            false_fn  = func() @ string { return "Standard"; }
          );
        }
      );

      print("Tier Value Counts:%", formats=array(value_counts(input = categorized, col = "Tier")));

      let grouped: dataframe = agg(
        input  = categorized,
        by     = "Tier",
        target = "Sales",
        op     = array("count", "mean", "sd", "max")
      );
      print("Sales by Budget Tier:%", formats=array(grouped));

      let sorted_groups: dataframe = sort(input = grouped, by = "Sales_mean", desc = true);
      print("Sorted Groups:%", formats=array(sorted_groups));

      return dict(status = "Wrangling_OK");
    };

    pipeline WranglingFlow {
      Out <- true -> TestWrangling -> Return;
    };
    )";

    run(wrangling_code);
  }
  {
    std::string_view simulation_code = R"(
    state TestSimulationAndSplit(seed_val: numeric) @ dict {
      set_seed(seed_val);

      # synthetic data generation from probability distributions
      # Y = 5 + 3*X + noise
      let x_arr: array     = runif(input = 10, min = 1.0, max = 10.0);
      let noise: array     = rnorm(input = 10, mean = 0.0, sd = 0.5);
      let y_arr: array     = 5.0 + (3.0 * x_arr) + noise;
      let coin_flips: array = rbinom(input = 10, size = 1.0, prob = 0.5);

      print("Simulated X        : %", formats=array(head(x_arr, n = 5)));
      print("Simulated Y        : %", formats=array(head(y_arr, n = 5)));
      print("Binomial flips     : %", formats=array(coin_flips));

      # bootstrap sampling (replace = true)
      let boot_sample: array = sample(input = x_arr, size = 5, replace = true);
      print("Bootstrap sample(5): %", formats=array(boot_sample));

      # train (80%) - test (20%)
      let raw_df: dataframe   = drop_na(read_csv(file = "synthetic_data.csv"));
      let split: dict         = train_test_split(input = raw_df, ratio = 0.8, shuffle = true);
      let train_df: dataframe = get(input = split, keys = "train");
      let test_df: dataframe  = get(input = split, keys = "test");

      print("Total rows: %, Train rows: %, Test rows: %",
            formats=array(len(raw_df), len(train_df), len(test_df)));

      let X_train: matrix = matrix(select(input = train_df, cols = array("TV_Budget", "Radio_Budget")));
      let Y_train: matrix = matrix(select(input = train_df, cols = "Sales"));
      let model           =  lm(x = X_train, y = Y_train, intercept = true);

      print("Train R^2          : %", formats=array(get(input = model, keys = "r_squared")));


      let LnMinusOne = ln(-1.0);
      print("LnMinusOne: %\nis_na(LnMinusOne): %", formats=array(LnMinusOne, is_na(LnMinusOne)));
      return model;
    };

    pipeline SimulationFlow {
      Out <- 42.0 -> TestSimulationAndSplit -> Return;
    };
    )";

    run(simulation_code);
  }
  {
    std::string_view inferential_code = R"(
    state TestInferentialStats(seed_val: numeric) @ dict {
      set_seed(seed_val);

      let df: dataframe = drop_na(read_csv(file = "synthetic_data.csv"));

      print("Pearson Correlation Matrix:\n%", formats=array(cor(input = df, method = "pearson")));

      let tv: array    = get(input = df, cols = "TV_Budget");
      let sales: array = get(input = df, cols = "Sales");
      print("Cor(TV, Sales)     : %", formats=array(cor(input = tv, y = sales)));

      let qs: array = quantile(input = sales, probs = array(0.1, 0.25, 0.5, 0.75, 0.9));
      print("Sales Quantiles    : % | IQR: %", formats=array(qs, iqr(sales)));

      # 2 sample Welch t-test (High vs Standard TV Budget)
      let high_sales: array = get(input = sales, indices = tv > median(tv));
      let low_sales: array  = get(input = sales, indices = tv <= median(tv));
      let tt: dict          = t_test(input = high_sales, y = low_sales);
      print("Welch t-test       : t=%, df=%, p=%",
            formats=array(get(tt, keys="t_stat"), get(tt, keys="df"), get(tt, keys="p_value")));

      # ANOVA ve normality test
      let anova_res: dict = anova(input = array(high_sales, low_sales));
      print("ANOVA F-test       : F=%, p=%",
            formats=array(get(anova_res, keys="f_stat"), get(anova_res, keys="p_value")));

      let norm_res: dict = normality_test(input = rnorm(100, mean = 0.0, sd = 1.0));
      print("Normality Test(N)  : JB=%, p=%, is_normal=%",
            formats=array(get(norm_res, keys="jb_stat"), get(norm_res, keys="p_value"), get(norm_res, keys="is_normal")));

      # train/test split + OLS + predict + RMSE check
      let split: dict         = train_test_split(input = df, ratio = 0.8);
      let train_df: dataframe = get(split, keys = "train");
      let test_df: dataframe  = get(split, keys = "test");

      let X_train: matrix = matrix(select(train_df, cols = array("TV_Budget", "Radio_Budget")));
      let Y_train: matrix = matrix(select(train_df, cols = "Sales"));
      let model: dict     = lm(x = X_train, y = Y_train, intercept = true);

      print("LM t-stats:\n%", formats=array(get(model, keys = "t_stats")));
      print("LM p-values:\n%", formats=array(get(model, keys = "p_values")));
      print("LM F-stat: % (p=%), AIC: %, BIC: %",
            formats=array(get(model, keys="f_stat"), get(model, keys="f_p_value"),
                          get(model, keys="aic"), get(model, keys="bic")));

      let X_test: matrix = matrix(select(test_df, cols = array("TV_Budget", "Radio_Budget")));
      let Y_test: matrix = matrix(select(test_df, cols = "Sales"));
      let Y_pred: matrix = predict(input = model, x = X_test);

      print("Test RMSE: %, Test MAE: %, Test R^2: %",
            formats=array(rmse(Y_test, predicted = Y_pred),
                          mae(Y_test, predicted = Y_pred),
                          r2_score(Y_test, predicted = Y_pred)));

      return model;
    };

    pipeline InferentialFlow {
      Out <- 42.0 -> TestInferentialStats -> Return;
    };
    )";

    run(inferential_code);
  }

  {
    std::string_view plotting_example = R"(
      state TestPlotAndExport(seed_val: numeric) @ dict {
        set_seed(seed_val);

        let df: dataframe = drop_na(read_csv(file = "synthetic_data.csv"));
        let tv: array     = get(df, cols = "TV_Budget");
        let sales: array  = get(df, cols = "Sales");

        # scatter plot with OLS regression (console print + svg generation)
        plot_scatter(
          x         = tv,
          y         = sales,
          title     = "TV Budget vs Sales",
          xlabel    = "TV Budget ($) ",
          ylabel    = "Sales (Units) ",
          trendline = true,
          file      = "tv_vs_sales.svg"
        );

        # normal distribution histogram (n = 200)
        let samples: array = rnorm(input = 200, mean = 50.0, sd = 12.0);
        plot_hist(
          input = samples,
          bins  = 8.0,
          title = "Normal Distribution (mu=50, sd=12) ",
          file  = "norm_hist.svg"
        );

        plot_box(input = sales, title = "Sales Distribution BoxPlot");
        plot_bar(
          categories = array("TV", "Radio", "Newspaper"),
          values     = array(mean(tv), mean(get(df, cols="Radio_Budget")), mean(get(df, cols="Newspaper_Budget"))),
          title      = "Average Advertising Spend by Channel"
        );

        let cor_mat: matrix = cor(input = df, method = "pearson");
        plot_heatmap(
          input  = cor_mat,
          labels = colnames(df),
          title  = "Correlation Heatmap (Pearson) ",
          file   = "corr_heatmap.svg"
        );

        plot_qq(
          input = samples,
          title = "Normal Q-Q Plot (n=200) ",
          file = "qq_plot.svg",
          color = false
        );

        let X: matrix   = matrix(select(df, cols = array("TV_Budget", "Radio_Budget")));
        let Y: matrix   = matrix(select(df, cols = "Sales"));
        let model: dict = lm(x = X, y = Y, intercept = true);
        plot_residuals(input = model, title = "OLS Residuals vs Fitted", file = "residuals.svg");

        write_csv(input = df, file = "cleaned_output.csv");

        return dict(exported = true);
      };

      pipeline VisualizationFlow {
        Out <- 42.0 -> TestPlotAndExport -> Return;
      };
    )";
    run(plotting_example);
  }
  {
    std::string_view default_params = R"(
      # you can give default values to params any order!
      func ScaleAndShift(
        input: numeric = 10.0,
        scale: numeric,
        offset: numeric = 5.0
      ) @ numeric {
        return (input * scale) + offset;
      };

      func AreaOfACircle(
        pi: numeric = 3.1415926535,
        radius: numeric = 2
      ) @ numeric|na {
        # TODO: maybe let if_else automatically generates lambda funcs.
        return if_else(
          condition = radius >= 0,
          true_fn = func() @ numeric { return pi * radius ** 2; },
          false_fn = func() @ na { return na(); }
        );
      };

      state RunTest(start: bool) @ numeric {
        # input = 2.0, scale = 3.0, offset = 5.0
        let a: numeric = ScaleAndShift(2.0, scale = 3.0); # (2 * 3) + 5 = 11

        # input = 10.0, scale = 4.0, offset = 4.0
        let b: numeric = ScaleAndShift(scale = 4.0);      # (10 * 4) + 5 = 45
        print("a: % b: % a+b %", formats=array(a, b, a + b));

        let area_circle = AreaOfACircle();
        let area_circle4 = AreaOfACircle(radius = 4);
        let area_circleNA = AreaOfACircle(radius = -5);
        print(
          "area_circle: % area_circle4: % area_circleNA: %",
          formats=array(area_circle, area_circle4, is_na(area_circleNA))
        );

        return a + b;
      };

      pipeline DefaultParams {
        Out <- true -> RunTest -> Return;
      };
    )";
    run(default_params);
  }

  {
    std::string_view fibonacci_test = R"(
      func Fibonacci(n: numeric) @ numeric {
        return if_else(
          condition = n == 0 or n == 1,
          true_fn = func() @ numeric { return 1; },
          false_fn = func() @ numeric { return Fibonacci(n - 1) + Fibonacci(n - 2); }
        );
      };

      state Test(n: numeric) @ numeric {
        let fib = Fibonacci(n);
        print("%th fibonacci = %", formats=array(n + 1, fib));
        return fib;
      };

      # 11th = 89
      pipeline FibonacciPipeline89 {
        10 -> Test -> Return;
      };

      # 26th = 121393 (FIXME: slow due to heap allocations and
      # evaluating condition func of both sides)
      pipeline FibonacciPipeline {
        25 -> Test -> Return;
      };
    )";
    run(fibonacci_test);
  }

  {
    std::string_view nonparam_and_assumptions_test = R"(
      state RunNonParametricTests(start: bool) @ dict {
        let x: array = array(12.5, 14.2, 15.0, 15.0, 18.3, 21.1, 22.4, 25.0, 27.8, 30.2);
        let y: array = array(11.0, 13.5, 16.0, 14.8, 17.0, 19.5, 23.0, 24.1, 26.0, 28.5);

        let ct_p: dict = cor_test(input = x, y = y, method = "pearson");
        print("cor_test(pearson)  -> r: %, t: %, df: %, p: %, CI: [%, %]",
          formats = array(
            get(ct_p, keys = "estimate"),
            get(ct_p, keys = "t_stat"),
            get(ct_p, keys = "df"),
            get(ct_p, keys = "p_value"),
            get(ct_p, keys = "conf_low"),
            get(ct_p, keys = "conf_high")
          )
        );

        let ct_s: dict = cor_test(input = x, y = y, method = "spearman");
        print("cor_test(spearman) -> rho: %, t: %, S: %, p: %",
          formats = array(
            get(ct_s, keys = "estimate"),
            get(ct_s, keys = "t_stat"),
            get(ct_s, keys = "s_stat"),
            get(ct_s, keys = "p_value")
          )
        );

        let ct_k: dict = cor_test(input = x, y = y, method = "kendall");
        print("cor_test(kendall)  -> tau_b: %, z: %, p: %",
          formats = array(
            get(ct_k, keys = "estimate"),
            get(ct_k, keys = "z_stat"),
            get(ct_k, keys = "p_value")
          )
        );

        let wx_paired: dict = wilcox_test(input = x, y = y, paired = true, correct = true);
        print("wilcox_test(paired)-> V: %, W: %, z: %, p: %",
          formats = array(
            get(wx_paired, keys = "v_stat"),
            get(wx_paired, keys = "w_stat"),
            get(wx_paired, keys = "z_stat"),
            get(wx_paired, keys = "p_value")
          )
        );

        let wx_indep: dict = wilcox_test(input = x, y = y, paired = false, correct = true);
        print("wilcox_test(indep) -> U1: %, W: %, z: %, p: %",
          formats = array(
            get(wx_indep, keys = "u_stat"),
            get(wx_indep, keys = "w_stat"),
            get(wx_indep, keys = "z_stat"),
            get(wx_indep, keys = "p_value")
          )
        );

        let g1: array = array(2.9, 3.0, 2.5, 2.6, 3.2, 3.0);
        let g2: array = array(3.8, 2.7, 4.0, 2.4, 6.2, 5.1);
        let g3: array = array(2.8, 3.4, 3.7, 2.2, 2.0, 1.5);
        let groups_arr: array = array(g1, g2, g3);

        let kw: dict = kruskal_test(input = groups_arr);
        print("kruskal_test       -> H: %, df: %, p: %",
          formats = array(
            get(kw, keys = "h_stat"),
            get(kw, keys = "df"),
            get(kw, keys = "p_value")
          )
        );

        let lev_med: dict = levene_test(input = groups_arr, center = "median");
        print("levene(median/BF)  -> F: %, df1: %, df2: %, p: %",
          formats = array(
            get(lev_med, keys = "f_stat"),
            get(lev_med, keys = "df_between"),
            get(lev_med, keys = "df_within"),
            get(lev_med, keys = "p_value")
          )
        );

        let lev_mean: dict = levene_test(input = groups_arr, center = "mean");
        print("levene(mean)       -> F: %, df1: %, df2: %, p: %",
          formats = array(
            get(lev_mean, keys = "f_stat"),
            get(lev_mean, keys = "df_between"),
            get(lev_mean, keys = "df_within"),
            get(lev_mean, keys = "p_value")
          )
        );

        let t1: array = array(4.0, 5.0, 3.0, 4.0, 6.0, 5.0);
        let t2: array = array(6.0, 7.0, 5.0, 4.0, 8.0, 7.0);
        let t3: array = array(8.0, 9.0, 6.0, 7.0, 9.0, 8.0);
        let fr: dict = friedman_test(input = array(t1, t2, t3));
        print("friedman_test      -> Q: %, df: %, p: %",
          formats = array(
            get(fr, keys = "q_stat"),
            get(fr, keys = "df"),
            get(fr, keys = "p_value")
          )
        );

        let s: array = array(4.2, 5.1, 3.8, 6.4, 4.9, 5.5, 3.2, 7.1, 4.5, 5.8, 6.0, 3.9);
        let nt_jb: dict = normality_test(input = s, method = "jb");
        print("normality_test(jb) -> JB: %, p: %, skew: %, kurt: %",
          formats = array(
            get(nt_jb, keys = "jb_stat"),
            get(nt_jb, keys = "p_value"),
            get(nt_jb, keys = "skewness"),
            get(nt_jb, keys = "excess_kurtosis")
          )
        );

        let nt_ad: dict = normality_test(input = s, method = "ad");
        print("normality_test(ad) -> A2: %, A*2: %, p: %",
          formats = array(
            get(nt_ad, keys = "ad_stat"),
            get(nt_ad, keys = "ad_star"),
            get(nt_ad, keys = "p_value")
          )
        );

        let ks1: dict = ks_test(input = s, mean = 5.0, sd = 1.2);
        print("ks_test(1-sample)  -> D: %, p: %",
          formats = array(
            get(ks1, keys = "d_stat"),
            get(ks1, keys = "p_value")
          )
        );

        let ks2: dict = ks_test(input = x, y = y);
        print("ks_test(2-sample)  -> D: %, p: %",
          formats = array(
            get(ks2, keys = "d_stat"),
            get(ks2, keys = "p_value")
          )
        );

        let rt: dict = runs_test(input = s);
        print("runs_test          -> z: %, p: %, runs: %, E[R]: %, med: %",
          formats = array(
            get(rt, keys = "z_stat"),
            get(rt, keys = "p_value"),
            get(rt, keys = "runs"),
            get(rt, keys = "expected_runs"),
            get(rt, keys = "threshold")
          )
        );

        let lb: dict = ljung_box(input = s, lags = 3.0);
        print("ljung_box(lags=3)  -> Q: %, df: %, p: %",
          formats = array(
            get(lb, keys = "q_stat"),
            get(lb, keys = "df"),
            get(lb, keys = "p_value")
          )
        );

        return dict(ok = true);
      };

      pipeline NonParametricSuite {
        true -> RunNonParametricTests -> Return;
      };
    )";
    run(nonparam_and_assumptions_test);
  }

  {
    std::string_view modeling_suite_code = R"(
      state RunModelingSuite(start: bool) @ dict {
        # 1. Binary Logistic Regression (glm binomial via IRLS)
        let x_vec: array = array(
          1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 5.0, 3.5, 6.0, 5.5,
          0.5, 1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 3.5, 4.5, 5.0
        );
        let X_log: matrix = matrix(input = x_vec, rows = 10.0, cols = 2.0);
        let y_log: array = array(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0);

        let logit: dict = glm(x = X_log, y = y_log, family = "binomial", intercept = true);
        let b_log: matrix = get(logit, keys = "coefficients");
        let se_log: matrix = get(logit, keys = "standard_errors");
        let z_log: matrix = get(logit, keys = "z_stats");
        let p_log: matrix = get(logit, keys = "p_values");
        print("glm(binomial) beta -> b0: %, b1: %, b2: %",
          formats = array(
            get(b_log, r = 0.0, c = 0.0),
            get(b_log, r = 1.0, c = 0.0),
            get(b_log, r = 2.0, c = 0.0)
          )
        );
        print("glm(binomial) SE   -> se0: %, se1: %, se2: %",
          formats = array(
            get(se_log, r = 0.0, c = 0.0),
            get(se_log, r = 1.0, c = 0.0),
            get(se_log, r = 2.0, c = 0.0)
          )
        );
        print("glm(binomial) z/p  -> z1: %, p1: %, z2: %, p2: %",
          formats = array(
            get(z_log, r = 1.0, c = 0.0),
            get(p_log, r = 1.0, c = 0.0),
            get(z_log, r = 2.0, c = 0.0),
            get(p_log, r = 2.0, c = 0.0)
          )
        );
        print("glm(binomial) fit  -> null_dev: %, res_dev: %, R2_McF: %, AIC: %, BIC: %",
          formats = array(
            get(logit, keys = "null_deviance"),
            get(logit, keys = "residual_deviance"),
            get(logit, keys = "pseudo_r_squared"),
            get(logit, keys = "aic"),
            get(logit, keys = "bic")
          )
        );

        let pred_prob: matrix = predict(model = logit, x = X_log, type = "response");
        let pred_cls: matrix  = predict(model = logit, x = X_log, type = "class", threshold = 0.5);
        let cm: dict = confusion_matrix(actual = y_log, predicted = pred_prob, threshold = 0.5);
        print("classification     -> TP: %, TN: %, FP: %, FN: %, acc: %, prec: %, rec: %, f1: %",
          formats = array(
            get(cm, keys = "tp"),
            get(cm, keys = "tn"),
            get(cm, keys = "fp"),
            get(cm, keys = "fn"),
            accuracy(actual = y_log, predicted = pred_cls),
            precision(actual = y_log, predicted = pred_cls),
            recall(actual = y_log, predicted = pred_cls),
            f1_score(actual = y_log, predicted = pred_cls)
          )
        );

        # 2. VIF & Ridge Regression
        let xr_vec: array = array(
          1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
          2.1, 3.9, 6.2, 8.0, 9.9, 12.1, 14.0, 15.8
        );
        let X_reg: matrix = matrix(input = xr_vec, rows = 8.0, cols = 2.0);
        let y_reg: array = array(3.5, 6.2, 9.1, 11.8, 15.0, 17.9, 21.1, 23.8);

        let vif_res: dict = vif(input = X_reg);
        let vif_arr: array = get(vif_res, keys = "vif");
        print("vif(X_reg)         -> VIF1: %, VIF2: %, collin: %",
          formats = array(
            get(vif_arr, indices = 0.0),
            get(vif_arr, indices = 1.0),
            get(vif_res, keys = "has_multicollinearity")
          )
        );

        let rdg: dict = ridge(x = X_reg, y = y_reg, lambda = 0.5, intercept = true);
        let b_rdg: matrix = get(rdg, keys = "coefficients");
        print("ridge(lambda=0.5)  -> b0: %, b1: %, b2: %, R2: %, eff_df: %",
          formats = array(
            get(b_rdg, r = 0.0, c = 0.0),
            get(b_rdg, r = 1.0, c = 0.0),
            get(b_rdg, r = 2.0, c = 0.0),
            get(rdg, keys = "r_squared"),
            get(rdg, keys = "effective_df")
          )
        );

        # 3. PCA
        let pca_vec: array = array(
          1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
          2.1, 3.9, 6.2, 8.0, 9.9, 12.1, 14.0, 15.8,
          3.5, 6.2, 9.1, 11.8, 15.0, 17.9, 21.1, 23.8
        );
        let M_pca: matrix = matrix(input = pca_vec, rows = 8.0, cols = 3.0);
        let pca_res: dict = pca(input = M_pca, scale = true, center = true);
        let sdev: array = get(pca_res, keys = "sdev");
        let evr: array  = get(pca_res, keys = "explained_variance_ratio");
        print("pca(3 cols)        -> sdev: [%, %, %], var_ratio: [%, %, %]",
          formats = array(
            get(sdev, indices = 0.0),
            get(sdev, indices = 1.0),
            get(sdev, indices = 2.0),
            get(evr, indices = 0.0),
            get(evr, indices = 1.0),
            get(evr, indices = 2.0)
          )
        );

        # 4. K-Means Clustering
        let km_vec: array = array(
          1.0, 1.4, 0.9, 5.0, 5.4, 4.9, 9.0, 9.4, 8.9,
          1.2, 0.8, 1.0, 5.2, 4.8, 5.0, 9.2, 8.8, 9.0
        );
        let M_km: matrix = matrix(input = km_vec, rows = 9.0, cols = 2.0);
        let km_res: dict = kmeans(input = M_km, k = 3.0);
        let c_mat: matrix = get(km_res, keys = "centroids");
        print("kmeans(k=3)        -> C0: (%, %), C1: (%, %), C2: (%, %), WCSS: %, BCSS: %, TSS: %",
          formats = array(
            get(c_mat, r = 0.0, c = 0.0),
            get(c_mat, r = 0.0, c = 1.0),
            get(c_mat, r = 1.0, c = 0.0),
            get(c_mat, r = 1.0, c = 1.0),
            get(c_mat, r = 2.0, c = 0.0),
            get(c_mat, r = 2.0, c = 1.0),
            get(km_res, keys = "tot_withinss"),
            get(km_res, keys = "betweenss"),
            get(km_res, keys = "totss")
          )
        );

        # 5. One-Hot Encoding on DataFrame
        let raw_df: dataframe = read_csv(file = "synthetic_data.csv");
        let sub_df: dataframe = mutate(
          input = select(input = head(raw_df, n = 6.0), cols = "TV_Budget"),
          col   = "Tier",
          value = array("High", "Low", "Low", "Medium", "High", "Medium")
        );
        let oh_df: dataframe  = one_hot(input = sub_df, cols = "Tier", drop_first = true);
        print("one_hot(Tier) cols -> %", formats = array(colnames(oh_df)));

        return dict(ok = true);
      };

      pipeline ModelingSuite {
        true -> RunModelingSuite -> Return;
      };
    )";
    run(modeling_suite_code);
  }
  {
    std::string_view reporting_and_plotting_code = R"(
      state RunReportingAndPlotting(dummy: bool) @ dict {
        # 1. OLS Model Summary + Confidence Intervals + Durbin-Watson
        let x_ols_vec: array = array(
          10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
           5.0, 12.0,  8.0, 18.0, 15.0, 25.0, 22.0, 30.0, 28.0,  35.0
        );
        let X_ols: matrix = matrix(input = x_ols_vec, rows = 10.0, cols = 2.0);
        let y_ols_vec: array = array(28.5, 51.2, 63.8, 92.1, 108.4, 136.0, 151.7, 178.9, 194.2, 221.5);
        let Y_ols: matrix = matrix(input = y_ols_vec, rows = 10.0, cols = 1.0);

        let ols_mod: dict = lm(x = X_ols, y = Y_ols, intercept = true);
        let ols_sum: dict = summary(input = ols_mod, labels = array("TV_Spend", "Radio_Spend"));
        let ci_lo: matrix = get(ols_sum, keys = "conf_low");
        let ci_hi: matrix = get(ols_sum, keys = "conf_high");
        let dw_stat: numeric = durbin_watson(input = ols_mod);
        print("OLS Summary Check  -> RSE: %, DW: %, B1 CI: [%, %], B2 CI: [%, %]",
          formats = array(
            get(ols_sum, keys = "residual_se"),
            dw_stat,
            get(ci_lo, r = 1.0, c = 0.0),
            get(ci_hi, r = 1.0, c = 0.0),
            get(ci_lo, r = 2.0, c = 0.0),
            get(ci_hi, r = 2.0, c = 0.0)
          )
        );

        # 2. Logistic Regression Summary + ROC Curve + AUC
        let x_log_vec: array = array(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0);
        let X_log: matrix = matrix(input = x_log_vec, rows = 10.0, cols = 1.0);
        let y_log: array  = array(0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0);
        let logit_mod: dict = glm(x = X_log, y = y_log, family = "binomial", intercept = true);
        let logit_sum: dict = summary(input = logit_mod, labels = array("Dosage"));
        let log_ci_lo: matrix = get(logit_sum, keys = "conf_low");
        let log_ci_hi: matrix = get(logit_sum, keys = "conf_high");

        let pred_prob: matrix = predict(model = logit_mod, x = X_log, type = "response");
        let auc_val: numeric  = roc_auc(actual = y_log, predicted = pred_prob);
        let roc_info: dict    = plot_roc(
          actual    = y_log,
          predicted = pred_prob,
          title     = "Logistic Regression ROC Curve",
          file      = "roc_curve.svg"
        );
        print("ROC & GLM Check    -> AUC: %, OptThr: %, YoudenJ: %, B1 CI: [%, %]",
          formats = array(
            auc_val,
            get(roc_info, keys = "optimal_threshold"),
            get(roc_info, keys = "youden_j"),
            get(log_ci_lo, r = 1.0, c = 0.0),
            get(log_ci_hi, r = 1.0, c = 0.0)
          )
        );

        # 3. Multi-Group Box Plot (TUI + SVG)
        let grp_ctrl: array = array(12.1, 14.5, 13.8, 15.2, 11.9, 14.0, 13.4, 24.5);
        let grp_trtA: array = array(18.2, 20.1, 19.5, 21.8, 17.9, 20.4, 19.0, 22.1);
        let grp_trtB: array = array(24.0, 26.5, 25.1, 28.3, 23.4, 27.0, 25.8, 29.1);
        plot_box(
          input  = array(grp_ctrl, grp_trtA, grp_trtB),
          labels = array("Control", "Treatment A", "Treatment B"),
          title  = "Clinical Trial Response by Group",
          file   = "grouped_box.svg"
        );

        # 4. PCA & K-Means Summary Tables
        let pca_vec: array = array(
          1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
          2.1, 3.9, 6.2, 8.0, 9.9, 12.1, 14.0, 15.8,
          3.5, 6.2, 9.1, 11.8, 15.0, 17.9, 21.1, 23.8
        );
        let M_pca: matrix = matrix(input = pca_vec, rows = 8.0, cols = 3.0);
        summary(input = pca(input = M_pca, scale = true, center = true));

        let km_vec: array = array(
          1.0, 1.4, 0.9, 5.0, 5.4, 4.9, 9.0, 9.4, 8.9,
          1.2, 0.8, 1.0, 5.2, 4.8, 5.0, 9.2, 8.8, 9.0
        );
        let M_km: matrix = matrix(input = km_vec, rows = 9.0, cols = 2.0);
        summary(input = kmeans(input = M_km, k = 3.0));

        return dict(ok = true);
      };

      pipeline ReportingAndPlottingSuite {
        true -> RunReportingAndPlotting -> Return;
      };
    )";
    run(reporting_and_plotting_code);
  }
  return 0;
}