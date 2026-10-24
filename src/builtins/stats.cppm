// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;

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
// used for to prevent Boost.Math from throwing C++ exceptions on invalid
// domains etc.
using NoThrowPolicy = policies::policy<
  policies::domain_error<policies::errno_on_error>,
  policies::pole_error<policies::errno_on_error>,
  policies::overflow_error<policies::errno_on_error>,
  policies::evaluation_error<policies::errno_on_error>>;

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