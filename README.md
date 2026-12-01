<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/statE-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/statE-wordmark-light.svg">
    <img alt="statE" src="./assets/statE-wordmark-light.svg" width="280">
  </picture>
</p>

<p align="center">
  <strong>English</strong> | <a href="./README_tr.md">Türkçe</a>
</p>

`statE` is a statically-validated, pipeline-driven statistical programming language written in **C++23** (using C++23 modules and `import std`). It ships with 205 built-in functions covering probability distributions, hypothesis testing, econometric modeling, data wrangling, and built-in terminal + vector SVG plotting.

```text
Source (.state) -> Tokenizer -> Parser (AST) -> SemanticValidator -> Interpreter
                                     |                  |
                                     v                  +- Parse-time bitmask type algebra,
                            PrettyPrinter /                named-arg & arity checks, return-type
                              Unparser                     and pipeline transition validation
```

## Why statE?

R and Python are flexible and well established. `statE` takes the opposite trade-off: it deliberately restricts flexibility to make statistical scripts stricter and easier to reproduce.

- **Explicit types and `na` handling:** In R, `c(1, "a")` silently coerces numbers to strings. In Python, Pandas `mean()` skips `NaN` while NumPy returns `nan`, and adding a missing value silently turns an integer column into float. In `statE`, implicit conversions are disallowed and `na` is a first-class type (`numeric|na`), so whether a function accepts or returns missing values is visible from its signature.
- **No hidden global state:** In notebook workflows, running cells out of order can quietly change results through global variables. `statE` has no top-level mutable state; every program is composed strictly of `func`, `state`, and `pipeline` blocks.
- **Language-level pipelines:** Pipeline tools exist as libraries in R (`targets`, `dplyr`) and Python (`scikit-learn`, `Kedro`), but they remain optional. In `statE`, analyses can only be expressed as state transitions, and state signatures are checked statically before any data is loaded.
- **Readable calls:** Every argument after the first must be named (`param = value`), enforced by the parser.
- **Self-contained plotting:** Charts render directly to the terminal (Unicode Braille + ANSI) and export to standalone `.svg` files without depending on Python, R, or browser runtimes.

### Implementation vs. Libraries

- **Written in `statE` (C++23):** Tokenizer, recursive-descent/Pratt parser, AST pretty-printer and unparser, static `SemanticValidator`, tree-walking interpreter, columnar `DataFrame` (with lazy `filter()` / `collect()`), statistical tests, econometric estimators (`lm`, `glm`, `ridge`, `vif`, `pca`, `kmeans`), and the TUI/SVG plotting engine.
- **External C++ libraries:** [Eigen](https://eigen.tuxfamily.org/) (matrix operations, SVD, eigen-decomposition), [Boost.Math](https://github.com/boostorg/math) (15 probability distributions, special functions, exact CDF/quantile calculations), and [ccssvv](https://github.com/ferhatgec/ccssvv) (AVX2 SIMD CSV parser).

---

## Language Guide & Examples

### 1. Program Structure: `func`, `state`, and `pipeline`

Top-level declarations are limited to `func`, `state`, and `pipeline` (comma-separated multi-declarations are allowed for `func` and `state`).

- `func`: helper functions. May take 0 or more parameters, accept default values in any order, and return `na`.
- `state`: isolated pipeline stages. Must take at least one parameter, cannot return pure `na`, and can only be invoked from a `pipeline` (states cannot call other states).
- `pipeline`: connects initial inputs (`<-`), state chains (`->`), named intermediate outputs, and terminal returns (`-> Return`).

```state
# Default parameter values can appear in any order
func ScaleAndShift(
  input: numeric = 10.0,
  scale: numeric,
  offset: numeric = 5.0
) @ numeric {
  return (input * scale) + offset;
};

state ComputeMetrics(factor: numeric) @ dict {
  # Local type inference (explicit annotation on let is optional)
  let a = ScaleAndShift(2.0, scale = factor);   # (2 * factor) + 5
  let b = ScaleAndShift(scale = factor);        # (10 * factor) + 5

  print("a = %, b = %, sum = %", formats = array(a, b, a + b));
  return dict(a = a, b = b, total = a + b);
};

pipeline IntroFlow {
  Result <- 3.0 -> ComputeMetrics -> Return;
};
```

The first argument in a call may be positional (bound to `input` or the function's first parameter). All subsequent arguments must be named, except in variadic constructors `array(...)` and `dict(...)`. Mutable defaults are deep-copied on each call.

---

### 2. Type Algebra & Pre-Execution Validation

Types are evaluated at parse time as 16-bit masks over 9 core types (`numeric`, `string`, `bool`, `dataframe`, `dict`, `array`, `matrix`, `func`, `na`) plus `any`.

| Operator | Meaning | Example |
| :--- | :--- | :--- |
| `\|` or `+` | Union | `numeric\|na`, `matrix\|dataframe` |
| `-` | Exclusion (set difference) | `any-na`, `any-(string\|bool)` |
| `(...)` | Grouping | `(numeric\|array)-na` |

Type mismatches, unknown/missing arguments, invalid state calls, and broken pipeline chains are caught before the interpreter starts:

```state
func AddPositive(a: numeric, b: any-(string|bool)) @ numeric {
  return a + b;
};

state BadStage(x: numeric) @ numeric {
  let bad: numeric = "oops";
  return AddPositive(a = x, b = "not_allowed");
};

pipeline CheckTypes {
  10.0 -> BadStage -> Return;
};
```

Output when running the file above:

```text
[E010: TypeMismatch] at line 6, col 7 (in 'bad'):
   6 |   let bad: numeric = "oops";
     |       ^~~
  -> variable 'bad' expects type 'numeric', but initialized with 'string'.
[E010: TypeMismatch] at line 7, col 10 (in 'AddPositive'):
   7 |   return AddPositive(a = x, b = "not_allowed");
     |          ^~~~~~~~~~~
  -> argument 'b' in call to 'AddPositive' expects type 'numeric|dataframe|dict|array|na|func|matrix', but given 'string'.
```

---

### 3. Vectorization, Boolean Masking & `na` Propagation

Arithmetic, comparison, and logical operators broadcast across arrays, matrices, and scalars. Out-of-domain operations such as division by zero or `ln(-1.0)` evaluate to `na` instead of throwing an error.

```state
state VectorAndNaDemo(start: bool) @ dict {
  let x: array = seq(start = -2.0, end = 5.0, step = 1.0);
  let y: array = (x * 2.0) + 10.0;

  # Boolean mask filtering and conditional assignment on a copy
  let mask: array     = (x > 0.0) and (x <= 3.0);
  let filtered: array = get(x, indices = mask);

  let clamped: array = copy(x);
  set(clamped, indices = clamped < 0.0, to = 0.0);

  # String broadcasting
  let cities: array = array("Ankara", "Istanbul", "Izmir");
  print("Prefixed : %", formats = array("TR_" + cities));
  print("Filtered : % | Clamped: %", formats = array(filtered, clamped));

  # Domain errors yield na
  let div_zero: numeric|na = 10.0 / 0.0;
  let bad_log: numeric|na  = ln(-1.0);
  let safe_val: numeric = if_else(
    condition = is_na(bad_log),
    true_fn   = func() @ numeric { return 0.0; },
    false_fn  = func() @ numeric { return numeric(bad_log); }
  );
  print("is_na(10/0) = %, is_na(ln(-1)) = %, fallback = %",
        formats = array(is_na(div_zero), is_na(bad_log), safe_val));

  return dict(filtered = filtered, clamped = clamped);
};

pipeline VectorFlow {
  true -> VectorAndNaDemo -> Return;
};
```

---

### 4. DataFrames, Lazy `filter()` / `collect()` & Aggregation

`read_csv` uses AVX2 SIMD scanning (`ccssvv`) and converts empty cells as well as `NA`/`na` tokens into `na`. DataFrame mutations default to `inplace = false`, and `filter()` predicates are deferred until `collect()` executes them in a single pass.

```state
state WrangleSales(filepath: string) @ dataframe {
  let raw: dataframe    = read_csv(file = filepath);
  let filled: dataframe = fill_na(raw, strategy = "mean");

  # Vectorized derived column
  let total: array = get(filled, cols = "TV_Budget") + get(filled, cols = "Radio_Budget");
  let with_total: dataframe = mutate(filled, col = "Total_Budget", value = total);

  # Row-wise lambda categorization
  let tiered: dataframe = mutate(
    with_total,
    col   = "Tier",
    value = func(Total_Budget: numeric) @ string {
      return if_else(
        condition = Total_Budget > 200.0,
        true_fn   = func() @ string { return "High"; },
        false_fn  = func() @ string { return "Standard"; }
      );
    }
  );

  # Lazy filter + collect
  let active: dataframe = collect(filter(
    tiered,
    fn = func(Sales: numeric) @ bool { return Sales >= 8.0; }
  ));

  # Group-by aggregation and descending sort
  let summary_df: dataframe = sort(
    agg(active, by = "Tier", target = "Sales", op = array("count", "mean", "sd", "max")),
    by   = "Sales_mean",
    desc = true
  );
  print(summary_df);
  return summary_df;
};

pipeline WranglingFlow {
  Out <- "synthetic_data.csv" -> WrangleSales -> Return;
};
```

---

### 5. Distributions, Simulation & Hypothesis Testing

The 15 built-in distributions follow the R naming scheme: `d*` (PDF/PMF), `p*` (CDF), `q*` (quantile), and `r*` (random sample).

```state
state StatisticalTests(seed_val: numeric) @ dict {
  set_seed(seed_val);

  let grp_a: array = rnorm(50.0, mean = 10.0, sd = 2.0);
  let grp_b: array = rnorm(50.0, mean = 11.8, sd = 2.4);

  # Normality tests: "jb" (Jarque-Bera), "ad" (Anderson-Darling), "lilliefors"
  let norm_ad: dict   = normality_test(grp_a, method = "ad");
  let norm_lill: dict = normality_test(grp_a, method = "lilliefors");

  # Parametric and non-parametric group comparisons
  let welch: dict  = t_test(grp_a, y = grp_b, var_equal = false);
  let mw: dict     = wilcox_test(grp_a, y = grp_b, paired = false, correct = true);
  let levene: dict = levene_test(array(grp_a, grp_b), center = "median");

  let z_975: numeric = qnorm(0.975, mean = 0.0, sd = 1.0);
  let p_chi: numeric = 1.0 - pchisq(5.991, df = 2.0);

  print("Anderson-Darling p = % | Lilliefors p = %",
        formats = array(get(norm_ad, keys = "p_value"), get(norm_lill, keys = "p_value")));
  print("Welch t = % (p = %) | Mann-Whitney U = % (p = %)",
        formats = array(get(welch, keys = "t_stat"), get(welch, keys = "p_value"),
                        get(mw, keys = "u_stat"), get(mw, keys = "p_value")));
  print("Levene F = % (p = %) | z_0.975 = % | P(Chi2_2 > 5.991) = %",
        formats = array(get(levene, keys = "f_stat"), get(levene, keys = "p_value"),
                        z_975, p_chi));

  return dict(welch = welch, mw = mw, levene = levene);
};

pipeline InferenceFlow {
  42.0 -> StatisticalTests -> Return;
};
```

---

### 6. Modeling, Diagnostics & Plotting

`lm`, `glm` (binomial via IRLS or Gaussian), `ridge`, `vif`, `pca`, and `kmeans` (k-means++ multi-start with Rousseeuw silhouette) work directly with `summary()`, `predict()`, `durbin_watson()`, and the plotting functions. Both `lm` and `glm` also accept an optional `cluster` array for cluster-robust standard errors.

```state
state ModelAndPlot(filepath: string) @ dict {
  let df: dataframe = drop_na(read_csv(file = filepath));
  let X: matrix     = matrix(select(df, cols = array("TV_Budget", "Radio_Budget")));
  let Y: matrix     = matrix(select(df, cols = "Sales"));

  # OLS regression + summary table + VIF and Durbin-Watson checks
  let ols: dict = lm(x = X, y = Y, intercept = true);
  summary(ols, labels = array("TV_Budget", "Radio_Budget"));

  let vif_res: dict = vif(X);
  let dw: numeric   = durbin_watson(ols);
  print("Max VIF = % | Durbin-Watson = %",
        formats = array(get(vif_res, keys = "max_vif"), dw));

  # PCA and K-Means++
  let channels: dataframe = select(df, cols = array("TV_Budget", "Radio_Budget", "Newspaper_Budget"));
  let pca_mod: dict = pca(channels, scale = true, center = true);
  summary(pca_mod);

  let km_mod: dict = kmeans(channels, k = 2.0, nstart = 25.0, seed = 42.0);
  summary(km_mod);

  # Renders Braille charts in the terminal and writes vector SVGs (pass show = false for SVG only)
  plot_scatter(
    x         = get(df, cols = "TV_Budget"),
    y         = get(df, cols = "Sales"),
    title     = "TV Budget vs Sales",
    xlabel    = "TV Budget ($)",
    ylabel    = "Sales (Units)",
    trendline = true,
    file      = "tv_vs_sales.svg"
  );
  plot_residuals(model = ols, title = "OLS Residuals vs Fitted", file = "ols_residuals.svg");
  plot_qq(get(ols, keys = "residuals"), title = "Residuals Normal Q-Q", file = "ols_qq.svg");

  return dict(ols = ols, pca = pca_mod, kmeans = km_mod);
};

pipeline ModelingFlow {
  Out <- "synthetic_data.csv" -> ModelAndPlot -> Return;
};
```

---

### 7. Branching Pipelines

Intermediate pipeline results can be bound to a name and reused across multiple downstream branches. A full end-to-end example is in [`examples/demo.state`](./examples/demo.state):

```state
pipeline MarketingMixDemo {
  CleanData <- "synthetic_data.csv" -> PrepareData;
  Explore   <- CleanData -> ExploreAndTest -> Return;
  OLS       <- CleanData -> RegressionAndDiagnostics -> Return;
  ML        <- CleanData -> ClassificationAndUnsupervised -> Return;
};
```

Excerpt from running `examples/demo.state`:

```text
LM (df = 6.00, R^2 = 0.906017, Adj. R^2 = 0.874689):
  VARIABLE        ESTIMATE   STD.ERROR    T VALUE    PR(>|T|)     95% CONF.INT
  (Intercept)      2.28373     1.52157     1.5009  1.8405e-01 [-1.439,  6.007]
  TV_Budget        0.05145     0.00776     6.6328  5.6641e-04 [ 0.032,  0.070] ***
  Radio_Budget     0.17686     0.03735     4.7358  3.2052e-03 [ 0.085,  0.268] **
  RSE: 1.799436 | DW: 1.979296 | RMSE: 1.469233 | MAE: 1.362607 | F: 28.9205 (p = 8.3014e-04) | AIC: 40.4662 | BIC: 41.2551

K-Means (TSS = 62975.4844, BCSS = 46730.5554, WCSS = 16244.9290, BCSS/TSS = 74.20%, Silhouette = 0.5522):
  CLUSTER  SIZE   CENTROID
  0        4      [   31.9500   30.0250   34.7250 ]
  1        5      [  176.4800   22.4200   43.7800 ]
```

---

## Built-in Functions (205)

| Category | Count | Functions |
| :--- | :---: | :--- |
| **Core** | 2 | `print`, `if_else` |
| **Constructors & Casts** | 7 | `array`, `dict`, `na`, `numeric`, `string`, `bool`, `matrix` |
| **Type Checks** | 6 | `is_array`, `is_dict`, `is_na`, `is_numeric`, `is_string`, `is_bool` |
| **Math & Special** | 30 | `abs`, `sqrt`, `cbrt`, `log10`, `log2`, `ln`, `ceil`, `floor`, `round`, `trunc`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `exp2`, `log1p`, `erf`, `erfc`, `tgamma`, `lgamma`, `digamma`, `trigamma`, `beta_func`, `zeta` |
| **Distributions (`d/p/q/r`)** | 60 | `norm`, `t`, `chisq`, `f`, `binom`, `pois`, `unif`, `beta`, `gamma`, `exp`, `weibull`, `logis`, `cauchy`, `lnorm`, `laplace` *(each with `d*`, `p*`, `q*`, `r*`)* |
| **Sampling & Splits** | 5 | `set_seed`, `rand_int`, `sample`, `shuffle`, `train_test_split` |
| **Descriptive & Correlation** | 15 | `drop_na`, `mean`, `median`, `var`, `sd`, `min`, `max`, `sum`, `quantile`, `iqr`, `skewness`, `kurtosis`, `zscore`, `cov`, `cor` |
| **Hypothesis & Diagnostic Tests** | 12 | `cor_test` *(pearson/spearman/kendall)*, `t_test` *(1-sample/Welch/Student/paired)*, `chisq_test`, `anova`, `normality_test` *(jb/ad/lilliefors)*, `wilcox_test` *(signed-rank / Mann-Whitney U)*, `kruskal_test`, `friedman_test`, `levene_test` *(mean/median Brown-Forsythe)*, `ks_test` *(1- and 2-sample)*, `runs_test`, `ljung_box` |
| **Metrics** | 11 | `mse`, `rmse`, `mae`, `r2_score`, `confusion_matrix`, `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, `durbin_watson` |
| **Linear Algebra & Models** | 18 | `transpose`, `inverse`, `trace`, `matmul`, `solve`, `eigen`, `svd`, `lm` *(optional `cluster` SEs)*, `glm` *(binomial IRLS / gaussian, optional `cluster` SEs)*, `ridge`, `vif`, `pca`, `kmeans` *(k-means++ & silhouette)*, `summary`, `predict`, `nrow`, `ncol`, `submatrix` |
| **DataFrame & Array Utils** | 28 | `copy`, `get`, `set`, `len`, `type_of`, `seq`, `for_each`, `map`, `filter`, `collect`, `select`, `head`, `tail`, `slice`, `colnames`, `describe`, `fill_na` *(constant/mean/median/min/max/ffill/bfill)*, `mutate`, `rename`, `drop_cols`, `sort`, `unique`, `value_counts`, `agg` *(count/mean/sum/min/max/median/var/sd)*, `join` *(inner/left/right/outer)*, `bind_rows`, `bind_cols`, `one_hot` |
| **CSV I/O** | 2 | `read_csv`, `write_csv` |
| **Plotting (TUI + SVG)** | 9 | `plot_hist`, `plot_scatter`, `plot_line`, `plot_bar`, `plot_box`, `plot_heatmap`, `plot_qq`, `plot_residuals`, `plot_roc` |

---

## Project Structure

```text
.
├── CMakeLists.txt
├── assets/                       # Light/dark SVG logos and banners
├── src/
│   ├── main.cpp                  # CLI entry point
│   ├── token_type.cppm           # Token definitions
│   ├── tokenizer.cppm            # Lexer with line/column tracking
│   ├── type_flag.cppm            # 16-bit type algebra bitmasks
│   ├── parser.cppm               # Recursive-descent + Pratt parser & AST
│   ├── semantic_validator.cppm   # Static type, argument & pipeline validator
│   ├── interpreter.cppm          # AST interpreter, closures & pipeline runner
│   ├── state.cppm                # Core runtime module aggregator
│   ├── types.cppm                # Underlying C++ types
│   ├── runtime_value.cppm        # RuntimeValue variant & source-mapped errors
│   ├── data_structs.cppm         # Columnar DataFrame (lazy filters), Dict, Array
│   ├── pretty_printer.cppm       # AST printer
│   ├── unparser.cppm             # AST-to-source regenerator
│   ├── builtins.cppm             # Built-in registry with static ParamSpec checks
│   └── builtins/
│       ├── functions.cppm        # Built-in function list
│       ├── cast.cppm             # Constructors & type casts
│       ├── check.cppm            # Type predicates
│       ├── math.cppm             # Scalar math functions
│       ├── stats.cppm            # Distributions, descriptive stats, tests & metrics
│       ├── linalg.cppm           # Matrix ops, OLS, GLM, Ridge, VIF, PCA, K-Means, summary
│       ├── utils.cppm            # DataFrame/Array helpers, joins & aggregations
│       ├── io.cppm               # CSV reader (ccssvv) & writer
│       └── plot.cppm             # Braille TUI renderer & SVG exporter
├── tests/                        # 51 unit tests across 9 CTest suites
├── examples/demo.state           # End-to-end marketing-mix demo
├── res/synthetic_data.csv        # Sample dataset for demos and tests
└── vscode-state/                 # VS Code syntax highlighting & snippets
```

---

## Building, Running & Testing

### Requirements

- C++23 compiler with C++ modules and `import std` support (MSVC 19.40+ / VS 2022+, Clang 20+ with `libc++`, or GCC 15+)
- CMake 3.30+ and Ninja
- x86-64 (AVX2 enabled by default) or ARM64 (SWAR CSV scanner fallback)

Dependencies (`Eigen 5.0.1`, `Boost.Math 1.92.0` standalone, `ccssvv`, and `cmake-experimental-uuids`) are fetched automatically via CMake `FetchContent`.

### Build

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Useful CMake options:
- `STATE_STATIC_MSVC_RUNTIME` (`ON` by default on Windows/MSVC): links `/MT` so `state.exe` only depends on `KERNEL32.dll`.
- `STATE_ENABLE_AVX2` (`ON` on x86-64, `OFF` on ARM64): enables AVX2 instructions and SIMD CSV scanning.
- `STATE_ENABLE_NATIVE` (`OFF` by default): enables `-march=native` on GCC/Clang for local-only builds.
- `STATE_BUILD_TESTS` (`ON` by default): builds the `state_tests` unit test runner.

### CLI Usage

```bash
# Validate and run a script
./build/state examples/demo.state
./build/state run examples/demo.state

# Statically validate without executing
./build/state check examples/demo.state

# Format via Unparser, inspect AST or tokens, list all 205 built-ins
./build/state fmt examples/demo.state --indent 2
./build/state ast examples/demo.state
./build/state tokens examples/demo.state
./build/state builtins
./build/state info

# Run inline code or read from stdin ('-')
./build/state -e 'state S(x: numeric) @ numeric { print(x * 2); return x * 2; }; pipeline P { 21 -> S -> Return; };'
cat examples/demo.state | ./build/state check -
```

On Windows PowerShell, invoke `.\build\state.exe` instead of `./build/state`. The build copies `res/synthetic_data.csv` next to the `state` executable, so run `examples/demo.state` from a directory containing `synthetic_data.csv` (such as `build/`).

### Run Tests

There are **51 unit test cases** split into **9 suites** (`tokenizer`, `parser`, `unparser`, `validator`, `interpreter`, `math_cast_check`, `utils_io`, `stats`, `linalg_plot`):

```bash
# Via CTest
ctest --test-dir build --output-on-failure

# Directly (with an optional suite filter)
./build/state_tests
./build/state_tests validator
./build/state_tests stats
```

---

## VS Code Extension

[`vscode-state/`](./vscode-state/README.md) provides TextMate syntax highlighting for all 205 built-in functions, type-algebra expressions, pipeline arrows, and 30+ snippets.

Install on Windows, Linux, or macOS (Python 3 standard library only):

```bash
# Linux / macOS
python3 vscode-state/install.py

# Windows
python vscode-state\install.py
```

Or on Windows via PowerShell (without Python):

```powershell
powershell -ExecutionPolicy Bypass -File .\vscode-state\install.ps1
```

Then run **`Developer: Reload Window`** from the VS Code Command Palette (`Ctrl+Shift+P` / `Cmd+Shift+P`).

---

## License

[MIT License](./LICENSE). Copyright (c) 2026 Ferhat Geçdoğan.
