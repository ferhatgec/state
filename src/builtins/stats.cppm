// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;

#include <Eigen/Dense>
#include <boost/math/distributions/beta.hpp>
#include <boost/math/distributions/binomial.hpp>
#include <boost/math/distributions/cauchy.hpp>
#include <boost/math/distributions/chi_squared.hpp>
#include <boost/math/distributions/exponential.hpp>
#include <boost/math/distributions/fisher_f.hpp>
#include <boost/math/distributions/gamma.hpp>
#include <boost/math/distributions/hypergeometric.hpp>
#include <boost/math/distributions/laplace.hpp>
#include <boost/math/distributions/logistic.hpp>
#include <boost/math/distributions/lognormal.hpp>
#include <boost/math/distributions/negative_binomial.hpp>
#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/pareto.hpp>
#include <boost/math/distributions/poisson.hpp>
#include <boost/math/distributions/rayleigh.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <boost/math/distributions/uniform.hpp>
#include <boost/math/distributions/weibull.hpp>
#include <cerrno>

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/trigamma.hpp>
#include <boost/math/special_functions/zeta.hpp>

export module builtins:stats;

import std;
import state;

using namespace state::runtime_value;
using namespace state::data_structs;
using namespace boost::math;

namespace state::builtins::stats {
namespace {
// used to prevent Boost.Math from throwing C++ exceptions on invalid domains
using NoThrowPolicy = policies::policy<
  policies::domain_error<policies::errno_on_error>,
  policies::pole_error<policies::errno_on_error>,
  policies::overflow_error<policies::errno_on_error>,
  policies::evaluation_error<policies::errno_on_error>>;

// Mersenne Twister 64-bit PRNG for reproducible statistical analysis
[[nodiscard]] auto get_rng() noexcept -> std::mt19937_64& {
  static std::mt19937_64 rng{std::random_device{}()};
  return rng;
}

template <typename Fn>
[[nodiscard]] auto eval_boost_noexcept(
  Fn&& fn, std::source_location loc = std::source_location::current()
) -> Expected<RuntimeValue> {
  errno = 0;
  NumericType const res = std::invoke(std::forward<Fn>(fn));
  if(errno != 0 || std::isnan(res)) {
    errno = 0;
    return make_error(
      loc,
      ErrorCode::InvalidArgumentValue,
      "invalid domain or parameter value in statistical function."
    );
  }
  return RuntimeValue{res};
}

// extracts sample count 'n' or 'input' for random variate generators (r*)
[[nodiscard]] auto get_sample_count(
  ArgsMap const& args,
  std::source_location loc = std::source_location::current()
) -> Expected<std::size_t> {
  auto const key =
    args.contains("n") ? std::string_view{"n"} : std::string_view{"input"};
  auto const n_res = get_req_typed<NumericType>(args, key, loc);
  if(!n_res)
    return std::unexpected(std::move(n_res.error()));

  if(**n_res < 0.0) {
    return make_error(
      loc,
      ErrorCode::InvalidArgumentValue,
      "sample count 'n' cannot be negative."
    );
  }
  return static_cast<std::size_t>(**n_res);
}

template <typename GenFn>
[[nodiscard]] auto generate_random_array(std::size_t n, GenFn&& gen)
  -> RuntimeValue {
  std::vector<RuntimeValue> out;
  out.reserve(n);
  auto& rng = get_rng();
  for(auto i = 0UZ; i < n; ++i) {
    out.emplace_back(static_cast<NumericType>(gen(rng)));
  }
  return RuntimeValue{std::make_shared<Array>(std::move(out))};
}

[[nodiscard]] auto subset_df_rows_stats(
  DataFrameType const& df, std::span<std::size_t const> row_indices
) -> Expected<DataFrameType> {
  auto out_df = std::make_shared<DataFrame>();
  for(auto const& col_name : df->get_col_names()) {
    auto col_res = df->get_column(col_name);
    if(!col_res)
      return std::unexpected(std::move(col_res.error()));
    auto const& src_col = col_res.value();

    std::vector<RuntimeValue> new_col;
    new_col.reserve(row_indices.size());
    for(auto const idx : row_indices) {
      new_col.push_back(
        idx < src_col.size() ? src_col[idx] : RuntimeValue{NaType{}}
      );
    }
    if(
      auto add_res = out_df->add_column(col_name, std::move(new_col)); !add_res
    )
      return std::unexpected(std::move(add_res.error()));
  }
  return out_df;
}

// optional numeric target:
// returns std::nullopt if argument is NaType,
// or RuntimeError if invalid type
[[nodiscard]] auto get_target(
  ArgsMap const& args,
  std::string_view target_name = "input",
  std::source_location loc = std::source_location::current()
) -> Expected<std::optional<NumericType>> {
  auto const key =
    args.contains(target_name) ? target_name : std::string_view{"input"};
  auto const it = args.find(key);
  if(it == args.end()) {
    return make_error(
      loc, ErrorCode::MissingArgument, "missing required argument '{}'.", key
    );
  }
  if(std::holds_alternative<NaType>(it->second)) {
    return std::optional<NumericType>{std::nullopt};
  }
  if(auto const* num = std::get_if<NumericType>(&it->second)) {
    return std::optional<NumericType>{*num};
  }
  return make_error(
    loc,
    ErrorCode::InvalidArgumentType,
    "argument '{}' must be numeric or na.",
    key
  );
}

struct NumericArrayExtract {
  std::vector<NumericType> values;
  bool poisoned_by_na{false};
};

[[nodiscard]] auto get_numeric_array(
  ArgsMap const& args,
  std::source_location loc = std::source_location::current()
) -> Expected<NumericArrayExtract> {
  auto const arr_res = get_req_typed<ArrayType>(args, "input", loc);
  if(!arr_res)
    return std::unexpected(std::move(arr_res.error()));

  auto const na_rm_res = get_opt_typed<BooleanType>(args, "na_rm", false, loc);
  if(!na_rm_res)
    return std::unexpected(std::move(na_rm_res.error()));
  bool const na_rm = *na_rm_res;

  NumericArrayExtract out;
  auto const& vec = (**arr_res)->get_vec();
  out.values.reserve(vec.size());

  for(auto const& val : vec) {
    if(std::holds_alternative<NaType>(val)) {
      if(!na_rm) {
        out.values.clear();
        out.poisoned_by_na = true;
        return out;
      }
    } else if(auto const* num = std::get_if<NumericType>(&val)) {
      out.values.push_back(*num);
    } else {
      return make_error(
        loc, ErrorCode::InvalidArgumentType, "array elements must be numeric."
      );
    }
  }
  return out;
}
} // namespace
} // namespace state::builtins::stats

export namespace state::builtins::stats {
// normal (Gaussian) distribution
[[nodiscard]] auto dnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto mean = get_opt_typed<NumericType>(args, "mean", 0.0);
  if(!mean)
    return std::unexpected(std::move(mean.error()));
  auto sd = get_opt_typed<NumericType>(args, "sd", 1.0);
  if(!sd)
    return std::unexpected(std::move(sd.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      normal_distribution<NumericType, NoThrowPolicy>(*mean, *sd), **t
    );
  });
}
[[nodiscard]] auto pnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto mean = get_opt_typed<NumericType>(args, "mean", 0.0);
  if(!mean)
    return std::unexpected(std::move(mean.error()));
  auto sd = get_opt_typed<NumericType>(args, "sd", 1.0);
  if(!sd)
    return std::unexpected(std::move(sd.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      normal_distribution<NumericType, NoThrowPolicy>(*mean, *sd), **t
    );
  });
}
[[nodiscard]] auto qnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto mean = get_opt_typed<NumericType>(args, "mean", 0.0);
  if(!mean)
    return std::unexpected(std::move(mean.error()));
  auto sd = get_opt_typed<NumericType>(args, "sd", 1.0);
  if(!sd)
    return std::unexpected(std::move(sd.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      normal_distribution<NumericType, NoThrowPolicy>(*mean, *sd), **t
    );
  });
}
[[nodiscard]] auto rnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto mean = get_opt_typed<NumericType>(args, "mean", 0.0);
  if(!mean)
    return std::unexpected(std::move(mean.error()));
  auto sd = get_opt_typed<NumericType>(args, "sd", 1.0);
  if(!sd)
    return std::unexpected(std::move(sd.error()));
  if(*sd < 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'sd' must be non-negative."
    );
  }
  if(*sd == 0.0) {
    return generate_random_array(*n, [m = *mean](auto&) { return m; });
  }
  std::normal_distribution<NumericType> dist(*mean, *sd);
  return generate_random_array(*n, dist);
}

// Student's t distribution
[[nodiscard]] auto dt_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  return eval_boost_noexcept([&] {
    return pdf(students_t_distribution<NumericType, NoThrowPolicy>(**df), **t);
  });
}
[[nodiscard]] auto pt_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  return eval_boost_noexcept([&] {
    return cdf(students_t_distribution<NumericType, NoThrowPolicy>(**df), **t);
  });
}
[[nodiscard]] auto qt_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      students_t_distribution<NumericType, NoThrowPolicy>(**df), **t
    );
  });
}
[[nodiscard]] auto rt_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  if(**df <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'df' must be positive."
    );
  }
  std::student_t_distribution<NumericType> dist(**df);
  return generate_random_array(*n, dist);
}

// chi-squared distribution
[[nodiscard]] auto dchisq_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  return eval_boost_noexcept([&] {
    return pdf(chi_squared_distribution<NumericType, NoThrowPolicy>(**df), **t);
  });
}
[[nodiscard]] auto pchisq_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  return eval_boost_noexcept([&] {
    return cdf(chi_squared_distribution<NumericType, NoThrowPolicy>(**df), **t);
  });
}
[[nodiscard]] auto qchisq_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      chi_squared_distribution<NumericType, NoThrowPolicy>(**df), **t
    );
  });
}
[[nodiscard]] auto rchisq_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto df = get_req_typed<NumericType>(args, "df");
  if(!df)
    return std::unexpected(std::move(df.error()));
  if(**df <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'df' must be positive."
    );
  }
  std::chi_squared_distribution<NumericType> dist(**df);
  return generate_random_array(*n, dist);
}

// Fisher's F distribution
[[nodiscard]] auto df_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df1 = get_req_typed<NumericType>(args, "df1");
  if(!df1)
    return std::unexpected(std::move(df1.error()));
  auto df2 = get_req_typed<NumericType>(args, "df2");
  if(!df2)
    return std::unexpected(std::move(df2.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      fisher_f_distribution<NumericType, NoThrowPolicy>(**df1, **df2), **t
    );
  });
}
[[nodiscard]] auto pf_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df1 = get_req_typed<NumericType>(args, "df1");
  if(!df1)
    return std::unexpected(std::move(df1.error()));
  auto df2 = get_req_typed<NumericType>(args, "df2");
  if(!df2)
    return std::unexpected(std::move(df2.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      fisher_f_distribution<NumericType, NoThrowPolicy>(**df1, **df2), **t
    );
  });
}
[[nodiscard]] auto qf_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto df1 = get_req_typed<NumericType>(args, "df1");
  if(!df1)
    return std::unexpected(std::move(df1.error()));
  auto df2 = get_req_typed<NumericType>(args, "df2");
  if(!df2)
    return std::unexpected(std::move(df2.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      fisher_f_distribution<NumericType, NoThrowPolicy>(**df1, **df2), **t
    );
  });
}
[[nodiscard]] auto rf_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto df1 = get_req_typed<NumericType>(args, "df1");
  if(!df1)
    return std::unexpected(std::move(df1.error()));
  auto df2 = get_req_typed<NumericType>(args, "df2");
  if(!df2)
    return std::unexpected(std::move(df2.error()));
  if(**df1 <= 0.0 || **df2 <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'df1' and 'df2' must be positive."
    );
  }
  std::fisher_f_distribution<NumericType> dist(**df1, **df2);
  return generate_random_array(*n, dist);
}

// binomial distribution
[[nodiscard]] auto dbinom_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto size = get_req_typed<NumericType>(args, "size");
  if(!size)
    return std::unexpected(std::move(size.error()));
  auto prob = get_req_typed<NumericType>(args, "prob");
  if(!prob)
    return std::unexpected(std::move(prob.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      binomial_distribution<NumericType, NoThrowPolicy>(**size, **prob), **t
    );
  });
}
[[nodiscard]] auto pbinom_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto size = get_req_typed<NumericType>(args, "size");
  if(!size)
    return std::unexpected(std::move(size.error()));
  auto prob = get_req_typed<NumericType>(args, "prob");
  if(!prob)
    return std::unexpected(std::move(prob.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      binomial_distribution<NumericType, NoThrowPolicy>(**size, **prob), **t
    );
  });
}
[[nodiscard]] auto qbinom_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto size = get_req_typed<NumericType>(args, "size");
  if(!size)
    return std::unexpected(std::move(size.error()));
  auto prob = get_req_typed<NumericType>(args, "prob");
  if(!prob)
    return std::unexpected(std::move(prob.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      binomial_distribution<NumericType, NoThrowPolicy>(**size, **prob), **t
    );
  });
}
[[nodiscard]] auto rbinom_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto size = get_req_typed<NumericType>(args, "size");
  if(!size)
    return std::unexpected(std::move(size.error()));
  auto prob = get_req_typed<NumericType>(args, "prob");
  if(!prob)
    return std::unexpected(std::move(prob.error()));
  if(**size < 0.0 || **prob < 0.0 || **prob > 1.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "'size' must be >= 0 and 'prob' must be in [0, 1]."
    );
  }
  std::binomial_distribution<long long> dist(
    static_cast<long long>(**size), **prob
  );
  return generate_random_array(*n, dist);
}

// Poisson distribution
[[nodiscard]] auto dpois_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto lambda = get_req_typed<NumericType>(args, "lambda");
  if(!lambda)
    return std::unexpected(std::move(lambda.error()));
  return eval_boost_noexcept([&] {
    return pdf(poisson_distribution<NumericType, NoThrowPolicy>(**lambda), **t);
  });
}
[[nodiscard]] auto ppois_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto lambda = get_req_typed<NumericType>(args, "lambda");
  if(!lambda)
    return std::unexpected(std::move(lambda.error()));
  return eval_boost_noexcept([&] {
    return cdf(poisson_distribution<NumericType, NoThrowPolicy>(**lambda), **t);
  });
}
[[nodiscard]] auto qpois_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto lambda = get_req_typed<NumericType>(args, "lambda");
  if(!lambda)
    return std::unexpected(std::move(lambda.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      poisson_distribution<NumericType, NoThrowPolicy>(**lambda), **t
    );
  });
}
[[nodiscard]] auto rpois_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto lambda = get_req_typed<NumericType>(args, "lambda");
  if(!lambda)
    return std::unexpected(std::move(lambda.error()));
  if(**lambda < 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'lambda' must be non-negative."
    );
  }
  if(**lambda == 0.0) {
    return generate_random_array(*n, [](auto&) { return 0.0; });
  }
  std::poisson_distribution<long long> dist(**lambda);
  return generate_random_array(*n, dist);
}

// uniform distribution
[[nodiscard]] auto dunif_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto min = get_opt_typed<NumericType>(args, "min", 0.0);
  if(!min)
    return std::unexpected(std::move(min.error()));
  auto max = get_opt_typed<NumericType>(args, "max", 1.0);
  if(!max)
    return std::unexpected(std::move(max.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      uniform_distribution<NumericType, NoThrowPolicy>(*min, *max), **t
    );
  });
}
[[nodiscard]] auto punif_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto min = get_opt_typed<NumericType>(args, "min", 0.0);
  if(!min)
    return std::unexpected(std::move(min.error()));
  auto max = get_opt_typed<NumericType>(args, "max", 1.0);
  if(!max)
    return std::unexpected(std::move(max.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      uniform_distribution<NumericType, NoThrowPolicy>(*min, *max), **t
    );
  });
}
[[nodiscard]] auto qunif_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto min = get_opt_typed<NumericType>(args, "min", 0.0);
  if(!min)
    return std::unexpected(std::move(min.error()));
  auto max = get_opt_typed<NumericType>(args, "max", 1.0);
  if(!max)
    return std::unexpected(std::move(max.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      uniform_distribution<NumericType, NoThrowPolicy>(*min, *max), **t
    );
  });
}
[[nodiscard]] auto runif_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto min = get_opt_typed<NumericType>(args, "min", 0.0);
  if(!min)
    return std::unexpected(std::move(min.error()));
  auto max = get_opt_typed<NumericType>(args, "max", 1.0);
  if(!max)
    return std::unexpected(std::move(max.error()));
  if(*min > *max) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'min' must be <= 'max'."
    );
  }
  std::uniform_real_distribution<NumericType> dist(*min, *max);
  return generate_random_array(*n, dist);
}

// beta distribution
[[nodiscard]] auto dbeta_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto s1 = get_req_typed<NumericType>(args, "shape1");
  if(!s1)
    return std::unexpected(std::move(s1.error()));
  auto s2 = get_req_typed<NumericType>(args, "shape2");
  if(!s2)
    return std::unexpected(std::move(s2.error()));
  return eval_boost_noexcept([&] {
    return pdf(beta_distribution<NumericType, NoThrowPolicy>(**s1, **s2), **t);
  });
}
[[nodiscard]] auto pbeta_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto s1 = get_req_typed<NumericType>(args, "shape1");
  if(!s1)
    return std::unexpected(std::move(s1.error()));
  auto s2 = get_req_typed<NumericType>(args, "shape2");
  if(!s2)
    return std::unexpected(std::move(s2.error()));
  return eval_boost_noexcept([&] {
    return cdf(beta_distribution<NumericType, NoThrowPolicy>(**s1, **s2), **t);
  });
}
[[nodiscard]] auto qbeta_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto s1 = get_req_typed<NumericType>(args, "shape1");
  if(!s1)
    return std::unexpected(std::move(s1.error()));
  auto s2 = get_req_typed<NumericType>(args, "shape2");
  if(!s2)
    return std::unexpected(std::move(s2.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      beta_distribution<NumericType, NoThrowPolicy>(**s1, **s2), **t
    );
  });
}
[[nodiscard]] auto rbeta_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto s1 = get_req_typed<NumericType>(args, "shape1");
  if(!s1)
    return std::unexpected(std::move(s1.error()));
  auto s2 = get_req_typed<NumericType>(args, "shape2");
  if(!s2)
    return std::unexpected(std::move(s2.error()));
  if(**s1 <= 0.0 || **s2 <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'shape1' and 'shape2' must be positive."
    );
  }
  std::gamma_distribution<NumericType> g1(**s1, 1.0);
  std::gamma_distribution<NumericType> g2(**s2, 1.0);
  return generate_random_array(*n, [&](auto& rng) {
    NumericType const x = g1(rng);
    NumericType const y = g2(rng);
    return (x + y == 0.0) ? 0.0 : (x / (x + y));
  });
}

// gamma distribution
[[nodiscard]] auto dgamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      gamma_distribution<NumericType, NoThrowPolicy>(**shape, *scale), **t
    );
  });
}
[[nodiscard]] auto pgamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      gamma_distribution<NumericType, NoThrowPolicy>(**shape, *scale), **t
    );
  });
}
[[nodiscard]] auto qgamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      gamma_distribution<NumericType, NoThrowPolicy>(**shape, *scale), **t
    );
  });
}
[[nodiscard]] auto rgamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  if(**shape <= 0.0 || *scale <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'shape' and 'scale' must be positive."
    );
  }
  std::gamma_distribution<NumericType> dist(**shape, *scale);
  return generate_random_array(*n, dist);
}

// exponential distribution
[[nodiscard]] auto dexp_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto rate = get_opt_typed<NumericType>(args, "rate", 1.0);
  if(!rate)
    return std::unexpected(std::move(rate.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      exponential_distribution<NumericType, NoThrowPolicy>(*rate), **t
    );
  });
}
[[nodiscard]] auto pexp_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto rate = get_opt_typed<NumericType>(args, "rate", 1.0);
  if(!rate)
    return std::unexpected(std::move(rate.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      exponential_distribution<NumericType, NoThrowPolicy>(*rate), **t
    );
  });
}
[[nodiscard]] auto qexp_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto rate = get_opt_typed<NumericType>(args, "rate", 1.0);
  if(!rate)
    return std::unexpected(std::move(rate.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      exponential_distribution<NumericType, NoThrowPolicy>(*rate), **t
    );
  });
}
[[nodiscard]] auto rexp_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto rate = get_opt_typed<NumericType>(args, "rate", 1.0);
  if(!rate)
    return std::unexpected(std::move(rate.error()));
  if(*rate <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'rate' must be positive."
    );
  }
  std::exponential_distribution<NumericType> dist(*rate);
  return generate_random_array(*n, dist);
}

// Weibull distribution
[[nodiscard]] auto dweibull_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      weibull_distribution<NumericType, NoThrowPolicy>(**shape, *scale), **t
    );
  });
}
[[nodiscard]] auto pweibull_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      weibull_distribution<NumericType, NoThrowPolicy>(**shape, *scale), **t
    );
  });
}
[[nodiscard]] auto qweibull_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      weibull_distribution<NumericType, NoThrowPolicy>(**shape, *scale), **t
    );
  });
}
[[nodiscard]] auto rweibull_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto shape = get_req_typed<NumericType>(args, "shape");
  if(!shape)
    return std::unexpected(std::move(shape.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  if(**shape <= 0.0 || *scale <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'shape' and 'scale' must be positive."
    );
  }
  std::weibull_distribution<NumericType> dist(**shape, *scale);
  return generate_random_array(*n, dist);
}

// logistic distribution
[[nodiscard]] auto dlogis_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      logistic_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto plogis_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      logistic_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto qlogis_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      logistic_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto rlogis_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  if(*scale <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'scale' must be positive."
    );
  }
  std::uniform_real_distribution<NumericType> unif(1e-15, 1.0 - 1e-15);
  return generate_random_array(*n, [&](auto& rng) {
    NumericType const u = unif(rng);
    return *loc + (*scale * std::log(u / (1.0 - u)));
  });
}

// Cauchy distribution
[[nodiscard]] auto dcauchy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      cauchy_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto pcauchy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      cauchy_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto qcauchy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      cauchy_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto rcauchy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  if(*scale <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'scale' must be positive."
    );
  }
  std::cauchy_distribution<NumericType> dist(*loc, *scale);
  return generate_random_array(*n, dist);
}

// log-normal distribution
[[nodiscard]] auto dlnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto meanlog = get_opt_typed<NumericType>(args, "meanlog", 0.0);
  if(!meanlog)
    return std::unexpected(std::move(meanlog.error()));
  auto sdlog = get_opt_typed<NumericType>(args, "sdlog", 1.0);
  if(!sdlog)
    return std::unexpected(std::move(sdlog.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      lognormal_distribution<NumericType, NoThrowPolicy>(*meanlog, *sdlog), **t
    );
  });
}
[[nodiscard]] auto plnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto meanlog = get_opt_typed<NumericType>(args, "meanlog", 0.0);
  if(!meanlog)
    return std::unexpected(std::move(meanlog.error()));
  auto sdlog = get_opt_typed<NumericType>(args, "sdlog", 1.0);
  if(!sdlog)
    return std::unexpected(std::move(sdlog.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      lognormal_distribution<NumericType, NoThrowPolicy>(*meanlog, *sdlog), **t
    );
  });
}
[[nodiscard]] auto qlnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto meanlog = get_opt_typed<NumericType>(args, "meanlog", 0.0);
  if(!meanlog)
    return std::unexpected(std::move(meanlog.error()));
  auto sdlog = get_opt_typed<NumericType>(args, "sdlog", 1.0);
  if(!sdlog)
    return std::unexpected(std::move(sdlog.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      lognormal_distribution<NumericType, NoThrowPolicy>(*meanlog, *sdlog), **t
    );
  });
}
[[nodiscard]] auto rlnorm_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto meanlog = get_opt_typed<NumericType>(args, "meanlog", 0.0);
  if(!meanlog)
    return std::unexpected(std::move(meanlog.error()));
  auto sdlog = get_opt_typed<NumericType>(args, "sdlog", 1.0);
  if(!sdlog)
    return std::unexpected(std::move(sdlog.error()));
  if(*sdlog < 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'sdlog' must be non-negative."
    );
  }
  if(*sdlog == 0.0) {
    NumericType const val = std::exp(*meanlog);
    return generate_random_array(*n, [val](auto&) { return val; });
  }
  std::lognormal_distribution<NumericType> dist(*meanlog, *sdlog);
  return generate_random_array(*n, dist);
}

// Laplace distribution
[[nodiscard]] auto dlaplace_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return pdf(
      laplace_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto plaplace_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return cdf(
      laplace_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto qlaplace_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  return eval_boost_noexcept([&] {
    return quantile(
      laplace_distribution<NumericType, NoThrowPolicy>(*loc, *scale), **t
    );
  });
}
[[nodiscard]] auto rlaplace_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto loc = get_opt_typed<NumericType>(args, "location", 0.0);
  if(!loc)
    return std::unexpected(std::move(loc.error()));
  auto scale = get_opt_typed<NumericType>(args, "scale", 1.0);
  if(!scale)
    return std::unexpected(std::move(scale.error()));
  if(*scale <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'scale' must be positive."
    );
  }
  std::uniform_real_distribution<NumericType> unif(-0.5 + 1e-15, 0.5 - 1e-15);
  return generate_random_array(*n, [&](auto& rng) {
    NumericType const u = unif(rng);
    NumericType const sgn = (u < 0.0) ? -1.0 : 1.0;
    return *loc - (*scale * sgn * std::log(1.0 - (2.0 * std::abs(u))));
  });
}

[[nodiscard]] auto set_seed_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const key = args.contains("seed") ? std::string_view{"seed"}
                                         : std::string_view{"input"};
  auto const seed_res = get_req_typed<NumericType>(args, key);
  if(!seed_res)
    return std::unexpected(std::move(seed_res.error()));

  get_rng().seed(static_cast<std::uint64_t>(**seed_res));
  return RuntimeValue{NaType{}};
}

[[nodiscard]] auto rand_int_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto n = get_sample_count(args);
  if(!n)
    return std::unexpected(std::move(n.error()));
  auto min = get_opt_typed<NumericType>(args, "min", 0.0);
  if(!min)
    return std::unexpected(std::move(min.error()));
  auto max = get_opt_typed<NumericType>(args, "max", 100.0);
  if(!max)
    return std::unexpected(std::move(max.error()));

  auto const low = static_cast<long long>(std::ceil(*min));
  auto const high = static_cast<long long>(std::floor(*max));
  if(low > high) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'min' must be <= 'max'."
    );
  }
  std::uniform_int_distribution<long long> dist(low, high);
  return generate_random_array(*n, dist);
}

[[nodiscard]] auto sample_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const size_res = get_req_typed<NumericType>(args, "size");
  if(!size_res)
    return std::unexpected(std::move(size_res.error()));
  auto const rep_res = get_opt_typed<BooleanType>(args, "replace", false);
  if(!rep_res)
    return std::unexpected(std::move(rep_res.error()));

  if(**size_res < 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "sample 'size' cannot be negative."
    );
  }
  auto const sample_size = static_cast<std::size_t>(**size_res);
  bool const replace = *rep_res;

  auto build_sample_indices =
    [&](std::size_t pop_size) -> Expected<std::vector<std::size_t>> {
    if(sample_size == 0UZ)
      return std::vector<std::size_t>{};
    if(pop_size == 0UZ) {
      return make_error(
        ErrorCode::InvalidArgumentValue, "cannot sample from an empty input."
      );
    }
    if(!replace && sample_size > pop_size) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "cannot take a sample ({}) larger than population ({}) when 'replace = "
        "false'.",
        sample_size,
        pop_size
      );
    }

    auto& rng = get_rng();
    std::vector<std::size_t> chosen;
    chosen.reserve(sample_size);

    if(replace) {
      std::uniform_int_distribution<std::size_t> dist(0UZ, pop_size - 1UZ);
      for(auto i = 0UZ; i < sample_size; ++i)
        chosen.push_back(dist(rng));
    } else {
      std::vector<std::size_t> pool(pop_size);
      std::iota(pool.begin(), pool.end(), 0UZ);
      // partial Fisher-Yates shuffle for O(sample_size)
      for(auto i = 0UZ; i < sample_size; ++i) {
        std::uniform_int_distribution<std::size_t> dist(i, pop_size - 1UZ);
        std::swap(pool[i], pool[dist(rng)]);
        chosen.push_back(pool[i]);
      }
    }
    return chosen;
  };

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto const& vec = (*arr_ptr)->get_vec();
    auto idx_res = build_sample_indices(vec.size());
    if(!idx_res)
      return std::unexpected(std::move(idx_res.error()));

    auto out = std::make_shared<Array>();
    for(auto const idx : *idx_res)
      out->push(vec[idx]);
    return RuntimeValue{std::move(out)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = (*df_ptr)->has_collected()
                        ? Expected<DataFrameType>{*df_ptr}
                        : (*df_ptr)->collect();
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto idx_res = build_sample_indices(df->get_row_count());
    if(!idx_res)
      return std::unexpected(std::move(idx_res.error()));

    return subset_df_rows_stats(df, *idx_res).transform([](DataFrameType d) {
      return RuntimeValue{std::move(d)};
    });
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto shuffle_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));

  bool const inplace = *inplace_res;
  auto& rng = get_rng();

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto target_arr = inplace ? *arr_ptr : (*arr_ptr)->clone();
    auto& vec = target_arr->get_vec_mut();
    std::shuffle(vec.begin(), vec.end(), rng);
    return RuntimeValue{std::move(target_arr)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = (*df_ptr)->has_collected()
                        ? Expected<DataFrameType>{*df_ptr}
                        : (*df_ptr)->collect();
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    std::vector<std::size_t> indices(df->get_row_count());
    std::iota(indices.begin(), indices.end(), 0UZ);
    std::shuffle(indices.begin(), indices.end(), rng);

    auto shuf_res = subset_df_rows_stats(df, indices);
    if(!shuf_res)
      return std::unexpected(std::move(shuf_res.error()));

    if(inplace) {
      (*df_ptr)->assign_storage_from(**shuf_res);
      return RuntimeValue{*df_ptr};
    }
    return RuntimeValue{std::move(*shuf_res)};
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto train_test_split_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const ratio_res = get_opt_typed<NumericType>(args, "ratio", 0.8);
  if(!ratio_res)
    return std::unexpected(std::move(ratio_res.error()));
  auto const shuf_res = get_opt_typed<BooleanType>(args, "shuffle", true);
  if(!shuf_res)
    return std::unexpected(std::move(shuf_res.error()));

  NumericType const ratio = *ratio_res;
  if(ratio <= 0.0 || ratio >= 1.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "'ratio' must be strictly between 0.0 and 1.0."
    );
  }
  bool const do_shuffle = *shuf_res;

  auto make_split_indices = [&](std::size_t total)
    -> std::pair<std::vector<std::size_t>, std::vector<std::size_t>> {
    std::vector<std::size_t> idx(total);
    std::iota(idx.begin(), idx.end(), 0UZ);
    if(do_shuffle && total > 1UZ) {
      std::shuffle(idx.begin(), idx.end(), get_rng());
    }
    auto train_n =
      static_cast<std::size_t>(std::round(static_cast<double>(total) * ratio));
    if(total >= 2UZ) {
      train_n = std::clamp(train_n, 1UZ, total - 1UZ);
    }
    std::vector<std::size_t> train_idx(
      idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(train_n)
    );
    std::vector<std::size_t> test_idx(
      idx.begin() + static_cast<std::ptrdiff_t>(train_n), idx.end()
    );
    return {std::move(train_idx), std::move(test_idx)};
  };

  auto out_dict = std::make_shared<Dict>();

  if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto const& vec = (*arr_ptr)->get_vec();
    auto const [train_idx, test_idx] = make_split_indices(vec.size());

    auto train_arr = std::make_shared<Array>();
    auto test_arr = std::make_shared<Array>();
    for(auto const i : train_idx)
      train_arr->push(vec[i]);
    for(auto const i : test_idx)
      test_arr->push(vec[i]);

    out_dict->set("train", RuntimeValue{std::move(train_arr)});
    out_dict->set("test", RuntimeValue{std::move(test_arr)});
    return RuntimeValue{std::move(out_dict)};
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = (*df_ptr)->has_collected()
                        ? Expected<DataFrameType>{*df_ptr}
                        : (*df_ptr)->collect();
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto const [train_idx, test_idx] = make_split_indices(df->get_row_count());
    auto train_df_res = subset_df_rows_stats(df, train_idx);
    if(!train_df_res)
      return std::unexpected(std::move(train_df_res.error()));
    auto test_df_res = subset_df_rows_stats(df, test_idx);
    if(!test_df_res)
      return std::unexpected(std::move(test_df_res.error()));

    out_dict->set("train", RuntimeValue{std::move(*train_df_res)});
    out_dict->set("test", RuntimeValue{std::move(*test_df_res)});
    return RuntimeValue{std::move(out_dict)};
  }

  if(auto const* mat_ptr = std::get_if<MatrixType>(*input_res)) {
    auto const& mat = **mat_ptr;
    auto const rows = static_cast<std::size_t>(mat.rows());
    auto const cols = mat.cols();
    auto const [train_idx, test_idx] = make_split_indices(rows);

    auto train_mat = std::make_shared<Eigen::MatrixXd>(
      static_cast<Eigen::Index>(train_idx.size()), cols
    );
    auto test_mat = std::make_shared<Eigen::MatrixXd>(
      static_cast<Eigen::Index>(test_idx.size()), cols
    );

    for(auto r = 0UZ; r < train_idx.size(); ++r) {
      train_mat->row(static_cast<Eigen::Index>(r)) =
        mat.row(static_cast<Eigen::Index>(train_idx[r]));
    }
    for(auto r = 0UZ; r < test_idx.size(); ++r) {
      test_mat->row(static_cast<Eigen::Index>(r)) =
        mat.row(static_cast<Eigen::Index>(test_idx[r]));
    }

    out_dict->set("train", RuntimeValue{std::move(train_mat)});
    out_dict->set("test", RuntimeValue{std::move(test_mat)});
    return RuntimeValue{std::move(out_dict)};
  }

  return make_error(
    ErrorCode::InvalidArgumentType,
    "'input' must be a dataframe, matrix, or array."
  );
}

[[nodiscard]] auto digamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  return eval_boost_noexcept([&] { return digamma(**t, NoThrowPolicy{}); });
}

[[nodiscard]] auto trigamma_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  return eval_boost_noexcept([&] { return trigamma(**t, NoThrowPolicy{}); });
}

[[nodiscard]] auto beta_func_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto a = get_req_typed<NumericType>(args, "a");
  if(!a)
    return std::unexpected(std::move(a.error()));
  auto b = get_req_typed<NumericType>(args, "b");
  if(!b)
    return std::unexpected(std::move(b.error()));
  return eval_boost_noexcept([&] { return beta(**a, **b, NoThrowPolicy{}); });
}

[[nodiscard]] auto zeta_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto t = get_target(args);
  if(!t)
    return std::unexpected(std::move(t.error()));
  if(!*t)
    return RuntimeValue{NaType{}};
  return eval_boost_noexcept([&] { return zeta(**t, NoThrowPolicy{}); });
}

[[nodiscard]] auto drop_na_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const& input_val = **input_res;

  auto const inplace_res = get_opt_typed<BooleanType>(args, "inplace", false);
  if(!inplace_res)
    return std::unexpected(std::move(inplace_res.error()));
  bool const inplace = *inplace_res;

  auto const how_res = get_opt_typed<StringType>(args, "how", "any");
  if(!how_res)
    return std::unexpected(std::move(how_res.error()));

  bool drop_if_any{true};
  if(*how_res == "any") {
    drop_if_any = true;
  } else if(*how_res == "all") {
    drop_if_any = false;
  } else {
    return make_error(
      ErrorCode::InvalidArgumentValue, "argument 'how' must be 'any' or 'all'."
    );
  }

  if(auto const* arr_ptr = std::get_if<ArrayType>(&input_val)) {
    if(inplace) {
      (*arr_ptr)->drop_na_inplace();
      return RuntimeValue{*arr_ptr};
    }
    return RuntimeValue{(*arr_ptr)->drop_na_copy()};
  }
  if(auto const* df_ptr = std::get_if<DataFrameType>(&input_val)) {
    if(inplace) {
      (*df_ptr)->drop_na_inplace(drop_if_any);
      return RuntimeValue{*df_ptr};
    }
    return RuntimeValue{(*df_ptr)->drop_na_copy(drop_if_any)};
  }

  return make_error(
    ErrorCode::InvalidArgumentType, "'input' must be an array or dataframe."
  );
}

[[nodiscard]] auto mean_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.empty())
    return RuntimeValue{NaType{}};

  NumericType const sum =
    std::accumulate(ext->values.begin(), ext->values.end(), 0.0);
  return RuntimeValue{sum / static_cast<NumericType>(ext->values.size())};
}

[[nodiscard]] auto median_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.empty())
    return RuntimeValue{NaType{}};

  auto& vec = ext->values;
  std::ranges::sort(vec);
  auto const n = vec.size();
  if(n % 2 == 0) {
    return RuntimeValue{(vec[n / 2 - 1] + vec[n / 2]) / 2.0};
  }
  return RuntimeValue{vec[n / 2]};
}

[[nodiscard]] auto var_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.size() < 2)
    return RuntimeValue{NaType{}};

  auto const& vec = ext->values;
  NumericType const mean = std::accumulate(vec.begin(), vec.end(), 0.0) /
                           static_cast<NumericType>(vec.size());
  NumericType const sq_sum = std::accumulate(
    vec.begin(), vec.end(), 0.0, [mean](double acc, double val) {
      return acc + (val - mean) * (val - mean);
    }
  );
  return RuntimeValue{sq_sum / static_cast<NumericType>(vec.size() - 1)};
}

[[nodiscard]] auto sd_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return var_fn(args).transform([](RuntimeValue const& var) -> RuntimeValue {
    if(std::holds_alternative<NaType>(var))
      return NaType{};
    return std::sqrt(std::get<NumericType>(var));
  });
}

[[nodiscard]] auto min_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.empty())
    return RuntimeValue{NaType{}};
  return RuntimeValue{*std::ranges::min_element(ext->values)};
}

[[nodiscard]] auto max_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.empty())
    return RuntimeValue{NaType{}};
  return RuntimeValue{*std::ranges::max_element(ext->values)};
}

[[nodiscard]] auto sum_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na)
    return RuntimeValue{NaType{}};
  if(ext->values.empty())
    return RuntimeValue{0.0};
  return RuntimeValue{
    std::accumulate(ext->values.begin(), ext->values.end(), 0.0)};
}
} // namespace state::builtins::stats