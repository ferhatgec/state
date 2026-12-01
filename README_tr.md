<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/statE-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/statE-wordmark-light.svg">
    <img alt="statE" src="./assets/statE-wordmark-light.svg" width="280">
  </picture>
</p>

<p align="center">
  <a href="./README.md">English</a> | <strong>Türkçe</strong>
</p>

`statE`, **C++23** (+modüller ve `import std`) ile sıfırdan yazılmış, statik tip denetimli ve boru hattı (`pipeline`) tabanlı bir istatistiksel programlama dilidir. Olasılık dağılımları, hipotez testleri, regresyon/ekonometri modelleri, DataFrame işlemleri ve yerleşik terminal + vektörel SVG grafikleri dahil 205 yerleşik fonksiyon içerir.

```text
Kaynak (.state) -> Tokenizer -> Parser (AST) -> SemanticValidator -> Interpreter
                                     |                  |
                                     v                  +- Ayrıştırma zamanı bit-maskesi tip cebiri,
                            PrettyPrinter /                adlandırılmış argüman & parametre sayısı denetimi,
                              Unparser                     dönüş tipi ve pipeline geçiş doğrulaması
```

## Neden statE?

R ve Python güçlü ve esnek araçlar. `statE`, bu esnekliği bilinçli olarak kısıtlayıp veri analizinde tip güvenliği ve tekrarlanabilirlik kazanmayı hedefler:

- **Açık tür bildirimi ve eksik değer (`na`):** R'da `c(1, "a")` sessizce karakter vektörüne dönüşür. Python'da Pandas `mean()` `NaN` değerlerini atlarken NumPy `nan` döndürür; tamsayı bir sütuna eksik değer geldiğinde sütun otomatik float olur. `statE`'de örtük tür dönüşümü (implicit conversion) yoktur ve `na` ayrı bir türdür (`numeric|na`); bir fonksiyonun eksik değer kabul edip etmediği imzasından okunur.
- **Gizli durum (hidden state) olmaması:** Notebook ortamlarında hücrelerin farklı sırayla çalıştırılması global değişkenler üzerinden sonuçları tekrarlanamaz hale getirebilir. `statE`'de global değişken yoktur; her program yalnızca `func`, `state` ve `pipeline` bloklarından oluşur.
- **Dil düzeyinde boru hattı (`pipeline`):** R (`dplyr`, `targets`) ve Python'da (`scikit-learn`, `Kedro`) benzer yapılar kütüphane olarak vardır fakat opsiyoneldir. `statE`'de analiz yalnızca durum geçişleriyle yazılır ve `state` imzalarının uyumu veri okunmadan önce statik olarak denetlenir.
- **Okunabilir fonksiyon çağrıları:** İlk argüman dışındaki tüm argümanlar isimlendirilmek zorundadır (`param = değer`); bunu ayrıştırıcı (parser) zorunlu kılar.
- **Harici bağımlılıksız görselleştirme:** Grafikler hem doğrudan terminalde (Unicode Braille + ANSI) çizilir hem de Python, R veya tarayıcı gerektirmeden bağımsız `.svg` dosyası olarak kaydedilir.

### Neler Sıfırdan Yazıldı, Neler Kütüphaneden?

- **Sıfırdan yazılanlar (C++23):** Sözcüksel çözümleyici (lexer), ayrıştırıcı (parser), AST yazdırıcı/geri üretici (`PrettyPrinter`, `Unparser`), statik anlamsal doğrulayıcı (`SemanticValidator`), yorumlayıcı (`Interpreter`), sütun tabanlı `DataFrame` (tembel `filter()` / `collect()` dahil), hipotez testleri, ekonometri/ML tahmincileri (`lm`, `glm`, `ridge`, `vif`, `pca`, `kmeans`) ve TUI/SVG grafik katmanı.
- **Kullanılan C++ kütüphaneleri:** [Eigen](https://eigen.tuxfamily.org/) (matris işlemleri, SVD, özdeğer ayrışımı), [Boost.Math](https://github.com/boostorg/math) (15 olasılık dağılımı, özel fonksiyonlar, CDF/kantil hesapları) ve [ccssvv](https://github.com/ferhatgec/ccssvv) (AVX2 SIMD CSV okuyucu).

---

## Dil Rehberi ve Örnek Kodlar

### 1. Program Yapısı: `func`, `state` ve `pipeline`

Üst düzeyde yalnızca `func`, `state` ve `pipeline` bildirimi yapılabilir (`func` ve `state` için virgülle ayrılmış çoklu tanım da geçerlidir).

- `func`: yardımcı hesaplama fonksiyonları. 0 veya daha fazla parametre alabilir, herhangi bir sırada varsayılan değer tanımlayabilir ve `na` döndürebilir.
- `state`: analizin yalıtılmış bir aşaması. En az bir parametre almak zorundadır, saf `na` döndüremez ve yalnızca bir `pipeline` içinden çağrılabilir (state'ler birbirini çağıramaz).
- `pipeline`: başlangıç girdilerini (`<-`), durum zincirlerini (`->`), adlandırılmış ara çıktıları ve sonuçları (`-> Return`) birbirine bağlar.

```state
# Varsayılan parametre değerleri herhangi bir sırada tanımlanabilir
func ScaleAndShift(
  input: numeric = 10.0,
  scale: numeric,
  offset: numeric = 5.0
) @ numeric {
  return (input * scale) + offset;
};

state ComputeMetrics(factor: numeric) @ dict {
  # Yerel tip çıkarımı (let bildiriminde açık tip belirtimi isteğe bağlıdır)
  let a = ScaleAndShift(2.0, scale = factor);   # (2 * factor) + 5
  let b = ScaleAndShift(scale = factor);        # (10 * factor) + 5

  print("a = %, b = %, toplam = %", formats = array(a, b, a + b));
  return dict(a = a, b = b, total = a + b);
};

pipeline IntroFlow {
  Result <- 3.0 -> ComputeMetrics -> Return;
};
```

Bir çağrıda ilk argüman konumsal verilebilir (`input` veya ilk parametreye bağlanır). `array(...)` ve `dict(...)` dışında ilk argümandan sonraki tüm argümanlar isimlendirilmelidir. Değiştirilebilir (mutable) varsayılan parametre değerleri her çağrıda derin kopyalanır.

---

### 2. Tip Cebiri ve Çalıştırma Öncesi Statik Doğrulama

Tür ifadeleri, 9 temel tür (`numeric`, `string`, `bool`, `dataframe`, `dict`, `array`, `matrix`, `func`, `na`) ve `any` üzerinde ayrıştırma zamanında 16-bit maske olarak hesaplanır.

| Operatör | Anlamı | Örnek |
| :--- | :--- | :--- |
| `\|` veya `+` | Birleşim | `numeric\|na`, `matrix\|dataframe` |
| `-` | Çıkarma (küme farkı) | `any-na`, `any-(string\|bool)` |
| `(...)` | Gruplama | `(numeric\|array)-na` |

Tip uyuşmazlıkları, eksik/bilinmeyen argümanlar, geçersiz `state` çağrıları ve uyumsuz `pipeline` bağlantıları yorumlayıcı çalışmadan önce yakalanır:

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

Bu dosya çalıştırıldığında üretilen çıktı:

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

### 3. Vektörizasyon, Mantıksal Maskeleme ve `na` Yayılımı

Aritmetik, karşılaştırma ve mantık operatörleri diziler, matrisler ve skalerler üzerinde eleman bazında çalışır. Sıfıra bölme veya `ln(-1.0)` gibi tanım kümesi dışı işlemler hata fırlatmak yerine `na` üretir.

```state
state VectorAndNaDemo(start: bool) @ dict {
  let x: array = seq(start = -2.0, end = 5.0, step = 1.0);
  let y: array = (x * 2.0) + 10.0;

  # Mantıksal maske ile filtreleme ve kopya üzerinde koşullu güncelleme
  let mask: array     = (x > 0.0) and (x <= 3.0);
  let filtered: array = get(x, indices = mask);

  let clamped: array = copy(x);
  set(clamped, indices = clamped < 0.0, to = 0.0);

  # Metin (string) vektörizasyonu
  let cities: array = array("Ankara", "Istanbul", "Izmir");
  print("On ekli   : %", formats = array("TR_" + cities));
  print("Filtreli  : % | Kirpilmis: %", formats = array(filtered, clamped));

  # Tanım kümesi dışı işlemler na döndürür
  let div_zero: numeric|na = 10.0 / 0.0;
  let bad_log: numeric|na  = ln(-1.0);
  let safe_val: numeric = if_else(
    condition = is_na(bad_log),
    true_fn   = func() @ numeric { return 0.0; },
    false_fn  = func() @ numeric { return numeric(bad_log); }
  );
  print("is_na(10/0) = %, is_na(ln(-1)) = %, varsayilan = %",
        formats = array(is_na(div_zero), is_na(bad_log), safe_val));

  return dict(filtered = filtered, clamped = clamped);
};

pipeline VectorFlow {
  true -> VectorAndNaDemo -> Return;
};
```

---

### 4. DataFrame İşlemleri, Tembel `filter()` / `collect()` ve Gruplama

`read_csv`, AVX2 SIMD tarama (`ccssvv`) ile CSV dosyalarını okur; boş hücreleri ve `NA`/`na` ifadelerini `na` değerine çevirir. DataFrame dönüşümleri varsayılan olarak `inplace = false` çalışır; `filter()` işlemleri ise `collect()` çağrılana kadar bekletilir ve tek geçişte uygulanır.

```state
state WrangleSales(filepath: string) @ dataframe {
  let raw: dataframe    = read_csv(file = filepath);
  let filled: dataframe = fill_na(raw, strategy = "mean");

  # Vektörize yeni sütun
  let total: array = get(filled, cols = "TV_Budget") + get(filled, cols = "Radio_Budget");
  let with_total: dataframe = mutate(filled, col = "Total_Budget", value = total);

  # Satır bazlı anonim fonksiyon (lambda) ile sınıflandırma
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

  # Tembel filtreleme + collect
  let active: dataframe = collect(filter(
    tiered,
    fn = func(Sales: numeric) @ bool { return Sales >= 8.0; }
  ));

  # Grup bazlı özetleme ve azalan sıralama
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

### 5. Olasılık Dağılımları, Simülasyon ve Hipotez Testleri

15 yerleşik dağılım R adlandırma düzenini izler: `d*` (yoğunluk/kütle), `p*` (birikimli dağılım), `q*` (kantil) ve `r*` (rastgele örneklem).

```state
state StatisticalTests(seed_val: numeric) @ dict {
  set_seed(seed_val);

  let grp_a: array = rnorm(50.0, mean = 10.0, sd = 2.0);
  let grp_b: array = rnorm(50.0, mean = 11.8, sd = 2.4);

  # Normallik testleri: "jb" (Jarque-Bera), "ad" (Anderson-Darling), "lilliefors"
  let norm_ad: dict   = normality_test(grp_a, method = "ad");
  let norm_lill: dict = normality_test(grp_a, method = "lilliefors");

  # Parametrik ve parametrik olmayan grup karşılaştırmaları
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

### 6. Modelleme, Tanısal Kontroller ve Grafikler

`lm`, `glm` (IRLS ile binom lojistik veya Gaussian), `ridge`, `vif`, `pca` ve `kmeans` (Rousseeuw silhouette skorlu k-means++); `summary()`, `predict()`, `durbin_watson()` ve yerleşik grafik fonksiyonlarıyla doğrudan çalışır. `lm` ve `glm` ayrıca isteğe bağlı `cluster` dizisiyle kümelemeli dirençli standart hataları (cluster-robust SE) destekler.

```state
state ModelAndPlot(filepath: string) @ dict {
  let df: dataframe = drop_na(read_csv(file = filepath));
  let X: matrix     = matrix(select(df, cols = array("TV_Budget", "Radio_Budget")));
  let Y: matrix     = matrix(select(df, cols = "Sales"));

  # OLS regresyonu + özet tablo + VIF ve Durbin-Watson kontrolleri
  let ols: dict = lm(x = X, y = Y, intercept = true);
  summary(ols, labels = array("TV_Budget", "Radio_Budget"));

  let vif_res: dict = vif(X);
  let dw: numeric   = durbin_watson(ols);
  print("Maks. VIF = % | Durbin-Watson = %",
        formats = array(get(vif_res, keys = "max_vif"), dw));

  # PCA ve K-Means++
  let channels: dataframe = select(df, cols = array("TV_Budget", "Radio_Budget", "Newspaper_Budget"));
  let pca_mod: dict = pca(channels, scale = true, center = true);
  summary(pca_mod);

  let km_mod: dict = kmeans(channels, k = 2.0, nstart = 25.0, seed = 42.0);
  summary(km_mod);

  # Terminalde Braille grafik çizer ve vektörel SVG kaydeder (sadece SVG için show = false)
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

### 7. Dallanan Boru Hatları

Bir ara aşamanın çıktısı adlandırılıp birden fazla bağımsız kola verilebilir. Tam uçtan uca örnek [`examples/demo.state`](./examples/demo.state) dosyasında yer alır:

```state
pipeline MarketingMixDemo {
  CleanData <- "synthetic_data.csv" -> PrepareData;
  Explore   <- CleanData -> ExploreAndTest -> Return;
  OLS       <- CleanData -> RegressionAndDiagnostics -> Return;
  ML        <- CleanData -> ClassificationAndUnsupervised -> Return;
};
```

`examples/demo.state` çalıştırıldığında alınan çıktının bir kesiti:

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

## Yerleşik Fonksiyonlar (205)

| Kategori | Adet | Fonksiyonlar |
| :--- | :---: | :--- |
| **Temel** | 2 | `print`, `if_else` |
| **Yapıcılar ve Dönüşümler** | 7 | `array`, `dict`, `na`, `numeric`, `string`, `bool`, `matrix` |
| **Tip Kontrolleri** | 6 | `is_array`, `is_dict`, `is_na`, `is_numeric`, `is_string`, `is_bool` |
| **Matematik ve Özel** | 30 | `abs`, `sqrt`, `cbrt`, `log10`, `log2`, `ln`, `ceil`, `floor`, `round`, `trunc`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `exp2`, `log1p`, `erf`, `erfc`, `tgamma`, `lgamma`, `digamma`, `trigamma`, `beta_func`, `zeta` |
| **Dağılımlar (`d/p/q/r`)** | 60 | `norm`, `t`, `chisq`, `f`, `binom`, `pois`, `unif`, `beta`, `gamma`, `exp`, `weibull`, `logis`, `cauchy`, `lnorm`, `laplace` *(her biri için `d*`, `p*`, `q*`, `r*`)* |
| **Örnekleme ve Bölme** | 5 | `set_seed`, `rand_int`, `sample`, `shuffle`, `train_test_split` |
| **Betimsel ve Korelasyon** | 15 | `drop_na`, `mean`, `median`, `var`, `sd`, `min`, `max`, `sum`, `quantile`, `iqr`, `skewness`, `kurtosis`, `zscore`, `cov`, `cor` |
| **Hipotez ve Varsayım Testleri** | 12 | `cor_test` *(pearson/spearman/kendall)*, `t_test` *(tek örneklem/Welch/Student/eşli)*, `chisq_test`, `anova`, `normality_test` *(jb/ad/lilliefors)*, `wilcox_test` *(işaretli sıra / Mann-Whitney U)*, `kruskal_test`, `friedman_test`, `levene_test` *(mean/median Brown-Forsythe)*, `ks_test` *(1 ve 2 örneklem)*, `runs_test`, `ljung_box` |
| **Metrikler** | 11 | `mse`, `rmse`, `mae`, `r2_score`, `confusion_matrix`, `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, `durbin_watson` |
| **Lineer Cebir ve Modeller** | 18 | `transpose`, `inverse`, `trace`, `matmul`, `solve`, `eigen`, `svd`, `lm` *(isteğe bağlı `cluster` SE)*, `glm` *(binom IRLS / gaussian, isteğe bağlı `cluster` SE)*, `ridge`, `vif`, `pca`, `kmeans` *(k-means++ & silhouette)*, `summary`, `predict`, `nrow`, `ncol`, `submatrix` |
| **DataFrame ve Dizi Araçları** | 28 | `copy`, `get`, `set`, `len`, `type_of`, `seq`, `for_each`, `map`, `filter`, `collect`, `select`, `head`, `tail`, `slice`, `colnames`, `describe`, `fill_na` *(constant/mean/median/min/max/ffill/bfill)*, `mutate`, `rename`, `drop_cols`, `sort`, `unique`, `value_counts`, `agg` *(count/mean/sum/min/max/median/var/sd)*, `join` *(inner/left/right/outer)*, `bind_rows`, `bind_cols`, `one_hot` |
| **CSV Girdi/Çıktı** | 2 | `read_csv`, `write_csv` |
| **Grafikler (TUI + SVG)** | 9 | `plot_hist`, `plot_scatter`, `plot_line`, `plot_bar`, `plot_box`, `plot_heatmap`, `plot_qq`, `plot_residuals`, `plot_roc` |

---

## Proje Yapısı

```text
.
├── CMakeLists.txt
├── assets/                       # Açık/koyu SVG logolar ve banner'lar
├── src/
│   ├── main.cpp                  # CLI giriş noktası
│   ├── token_type.cppm           # Token tanımları
│   ├── tokenizer.cppm            # Satır/sütun izlemeli sözcüksel çözümleyici
│   ├── type_flag.cppm            # 16-bit tip cebiri bit maskeleri
│   ├── parser.cppm               # Özyinelemeli iniş + Pratt ayrıştırıcısı ve AST
│   ├── semantic_validator.cppm   # Statik tip, argüman ve pipeline doğrulayıcısı
│   ├── interpreter.cppm          # AST yorumlayıcısı, kapanışlar ve pipeline yürütücüsü
│   ├── state.cppm                # Çekirdek çalışma zamanı modül toplayıcısı
│   ├── types.cppm                # Alttaki C++ tipleri
│   ├── runtime_value.cppm        # RuntimeValue varyantı ve konum izlemeli hatalar
│   ├── data_structs.cppm         # Sütun tabanlı DataFrame (tembel filtreler), Dict, Array
│   ├── pretty_printer.cppm       # AST yazdırıcı
│   ├── unparser.cppm             # AST'den kaynak kod geri üreticisi
│   ├── builtins.cppm             # Statik ParamSpec kontrollü yerleşik fonksiyon kaydı
│   └── builtins/
│       ├── functions.cppm        # Yerleşik fonksiyon listesi
│       ├── cast.cppm             # Yapıcılar ve tip dönüşümleri
│       ├── check.cppm            # Tip kontrol fonksiyonları
│       ├── math.cppm             # Skaler matematik fonksiyonları
│       ├── stats.cppm            # Dağılımlar, betimsel istatistik, testler ve metrikler
│       ├── linalg.cppm           # Matris işlemleri, OLS, GLM, Ridge, VIF, PCA, K-Means, summary
│       ├── utils.cppm            # DataFrame/Dizi araçları, join ve gruplama
│       ├── io.cppm               # CSV okuyucu (ccssvv) ve yazıcı
│       └── plot.cppm             # Braille TUI ve SVG grafik üreticisi
├── tests/                        # 9 CTest paketinde 51 birim testi
├── examples/demo.state           # Uçtan uca pazarlama karması demosu
├── res/synthetic_data.csv        # Demo ve testlerde kullanılan örnek veri seti
└── vscode-state/                 # VS Code sözdizimi renklendirme ve snippet eklentisi
```

---

## Derleme, Çalıştırma ve Testler

### Gereksinimler

- C++23 modülleri ve `import std` destekli derleyici (MSVC 19.40+ / VS 2022+, `libc++` ile Clang 20+ veya GCC 15+)
- CMake 3.30+ ve Ninja
- x86-64 (AVX2 varsayılan olarak açık) veya ARM64 (SWAR CSV tarayıcı)

Bağımlılıklar (`Eigen 5.0.1`, `Boost.Math 1.92.0` standalone, `ccssvv` ve `cmake-experimental-uuids`) CMake `FetchContent` ile otomatik indirilir.

### Derleme

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

CMake seçenekleri:
- `STATE_STATIC_MSVC_RUNTIME` (Windows/MSVC üzerinde varsayılan `ON`): `/MT` ile bağlar; üretilen `state.exe` yalnızca `KERNEL32.dll`'e bağlıdır.
- `STATE_ENABLE_AVX2` (x86-64 üzerinde `ON`, ARM64 üzerinde `OFF`): AVX2 komutlarını ve SIMD CSV taramasını etkinleştirir.
- `STATE_ENABLE_NATIVE` (varsayılan `OFF`): yalnızca yerel derlemeler için GCC/Clang'da `-march=native` ekler.
- `STATE_BUILD_TESTS` (varsayılan `ON`): `state_tests` birim test çalıştırıcısını derler.

### CLI Kullanımı

```bash
# Betiği doğrula ve çalıştır
./build/state examples/demo.state
./build/state run examples/demo.state

# Çalıştırmadan yalnızca statik tip ve söz dizimi doğrulaması yap
./build/state check examples/demo.state

# Unparser ile biçimlendir, AST/token incele, 205 yerleşik fonksiyonu listele
./build/state fmt examples/demo.state --indent 2
./build/state ast examples/demo.state
./build/state tokens examples/demo.state
./build/state builtins
./build/state info

# Satır içi kod çalıştır veya standart girdiden ('-') oku
./build/state -e 'state S(x: numeric) @ numeric { print(x * 2); return x * 2; }; pipeline P { 21 -> S -> Return; };'
cat examples/demo.state | ./build/state check -
```

Windows PowerShell'de `./build/state` yerine `.\build\state.exe` kullanın. Derleme sırasında `res/synthetic_data.csv` dosyası `state` yürütülebilir dosyasının yanına kopyalanır; `examples/demo.state` çalıştırılırken `synthetic_data.csv` dosyasının bulunduğu dizinden (örn. `build/`) çalıştırılması gerekir.

### Birim Testleri

**9 test paketine** ayrılmış **51 birim testi** vardır (`tokenizer`, `parser`, `unparser`, `validator`, `interpreter`, `math_cast_check`, `utils_io`, `stats`, `linalg_plot`):

```bash
# CTest ile
ctest --test-dir build --output-on-failure

# Doğrudan (isteğe bağlı paket filtresiyle)
./build/state_tests
./build/state_tests validator
./build/state_tests stats
```

---

## VS Code Eklentisi

[`vscode-state/`](./vscode-state/README.md) eklentisi 205 yerleşik fonksiyonun tamamı, tip cebiri ifadeleri, pipeline okları ve 30+ kod parçacığı için destek sağlar.

Windows, Linux veya macOS üzerinde kurulum (yalnızca Python 3 standart kütüphanesi gerekir):

```bash
# Linux / macOS
python3 vscode-state/install.py

# Windows
python vscode-state\install.py
```

Python olmadan Windows PowerShell üzerinden kurulum:

```powershell
powershell -ExecutionPolicy Bypass -File .\vscode-state\install.ps1
```

Ardından VS Code Komut Paleti'nden (`Ctrl+Shift+P` / `Cmd+Shift+P`) **`Developer: Reload Window`** komutunu çalıştırın.

---

## Lisans

[MIT Lisansı](./LICENSE). Telif Hakkı (c) 2026 Ferhat Geçdoğan.
