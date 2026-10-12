// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;

#include <format>
#include <string>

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

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/trigamma.hpp>
#include <boost/math/special_functions/zeta.hpp>

export module builtins:stats;

import state;

using namespace state::runtime_value;
using namespace boost::math;

namespace state::builtins::stats {

namespace {
[[nodiscard]] auto get_opt_num(
  ArgsMap const& args, std::string_view key, NumericType default_val
) -> NumericType {
  if(auto it = args.find(key); it != args.end()) {
    if(auto const* val = std::get_if<NumericType>(&it->second))
      return *val;
  }
  return default_val;
}

[[nodiscard]] auto get_req_num(
  ArgsMap const& args, std::string_view key, std::string_view fn_name
) -> NumericType {
  if(auto it = args.find(key); it != args.end()) {
    if(auto const* val = std::get_if<NumericType>(&it->second))
      return *val;
    throw std::runtime_error(
      std::format("{} error: argument '{}' must be numeric.", fn_name, key)
    );
  }
  throw std::runtime_error(
    std::format("{} error: missing required argument '{}'.", fn_name, key)
  );
}

[[nodiscard]] auto get_target(ArgsMap const& args, std::string_view target_name)
  -> std::optional<NumericType> {
  auto const key = args.contains(target_name) ? target_name : "input";
  if(
    !args.contains(key) ||
    std::holds_alternative<NaType>(args.at(std::string(key)))
  ) {
    return std::nullopt;
  }
  return std::get<NumericType>(args.at(std::string(key)));
}
} // namespace
} // namespace state::builtins::stats

export namespace state::builtins::stats {
// normal (Gaussian) distribution
[[nodiscard]] auto dnorm_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const mean = get_opt_num(args, "mean", 0.0);
  NumericType const sd = get_opt_num(args, "sd", 1.0);
  return RuntimeValue{pdf(normal_distribution<NumericType>(mean, sd), *target)};
}
[[nodiscard]] auto pnorm_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const mean = get_opt_num(args, "mean", 0.0);
  NumericType const sd = get_opt_num(args, "sd", 1.0);
  return RuntimeValue{cdf(normal_distribution<NumericType>(mean, sd), *target)};
}
[[nodiscard]] auto qnorm_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const mean = get_opt_num(args, "mean", 0.0);
  NumericType const sd = get_opt_num(args, "sd", 1.0);
  return RuntimeValue{
    quantile(normal_distribution<NumericType>(mean, sd), *target)};
}

// Student's t distribution
[[nodiscard]] auto dt_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df = get_req_num(args, "df", "dt");
  return RuntimeValue{pdf(students_t_distribution<NumericType>(df), *target)};
}
[[nodiscard]] auto pt_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df = get_req_num(args, "df", "pt");
  return RuntimeValue{cdf(students_t_distribution<NumericType>(df), *target)};
}
[[nodiscard]] auto qt_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df = get_req_num(args, "df", "qt");
  return RuntimeValue{
    quantile(students_t_distribution<NumericType>(df), *target)};
}

// chi-squared distribution
[[nodiscard]] auto dchisq_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df = get_req_num(args, "df", "dchisq");
  return RuntimeValue{pdf(chi_squared_distribution<NumericType>(df), *target)};
}
[[nodiscard]] auto pchisq_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df = get_req_num(args, "df", "pchisq");
  return RuntimeValue{cdf(chi_squared_distribution<NumericType>(df), *target)};
}
[[nodiscard]] auto qchisq_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df = get_req_num(args, "df", "qchisq");
  return RuntimeValue{
    quantile(chi_squared_distribution<NumericType>(df), *target)};
}

// Fisher's f distribution
[[nodiscard]] auto df_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df1 = get_req_num(args, "df1", "df");
  NumericType const df2 = get_req_num(args, "df2", "df");
  return RuntimeValue{
    pdf(fisher_f_distribution<NumericType>(df1, df2), *target)};
}
[[nodiscard]] auto pf_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df1 = get_req_num(args, "df1", "pf");
  NumericType const df2 = get_req_num(args, "df2", "pf");
  return RuntimeValue{
    cdf(fisher_f_distribution<NumericType>(df1, df2), *target)};
}
[[nodiscard]] auto qf_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const df1 = get_req_num(args, "df1", "qf");
  NumericType const df2 = get_req_num(args, "df2", "qf");
  return RuntimeValue{
    quantile(fisher_f_distribution<NumericType>(df1, df2), *target)};
}

// binomial distribution
[[nodiscard]] auto dbinom_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const size = get_req_num(args, "size", "dbinom");
  NumericType const prob = get_req_num(args, "prob", "dbinom");
  return RuntimeValue{
    pdf(binomial_distribution<NumericType>(size, prob), *target)};
}
[[nodiscard]] auto pbinom_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const size = get_req_num(args, "size", "pbinom");
  NumericType const prob = get_req_num(args, "prob", "pbinom");
  return RuntimeValue{
    cdf(binomial_distribution<NumericType>(size, prob), *target)};
}
[[nodiscard]] auto qbinom_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const size = get_req_num(args, "size", "qbinom");
  NumericType const prob = get_req_num(args, "prob", "qbinom");
  return RuntimeValue{
    quantile(binomial_distribution<NumericType>(size, prob), *target)};
}

// Poisson distribution
[[nodiscard]] auto dpois_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const lambda = get_req_num(args, "lambda", "dpois");
  return RuntimeValue{pdf(poisson_distribution<NumericType>(lambda), *target)};
}
[[nodiscard]] auto ppois_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const lambda = get_req_num(args, "lambda", "ppois");
  return RuntimeValue{cdf(poisson_distribution<NumericType>(lambda), *target)};
}
[[nodiscard]] auto qpois_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const lambda = get_req_num(args, "lambda", "qpois");
  return RuntimeValue{
    quantile(poisson_distribution<NumericType>(lambda), *target)};
}

// uniform distribution
[[nodiscard]] auto dunif_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const min = get_opt_num(args, "min", 0.0);
  NumericType const max = get_opt_num(args, "max", 1.0);
  return RuntimeValue{
    pdf(uniform_distribution<NumericType>(min, max), *target)};
}
[[nodiscard]] auto punif_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const min = get_opt_num(args, "min", 0.0);
  NumericType const max = get_opt_num(args, "max", 1.0);
  return RuntimeValue{
    cdf(uniform_distribution<NumericType>(min, max), *target)};
}
[[nodiscard]] auto qunif_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const min = get_opt_num(args, "min", 0.0);
  NumericType const max = get_opt_num(args, "max", 1.0);
  return RuntimeValue{
    quantile(uniform_distribution<NumericType>(min, max), *target)};
}

// beta distribution
[[nodiscard]] auto dbeta_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape1 = get_req_num(args, "shape1", "dbeta");
  NumericType const shape2 = get_req_num(args, "shape2", "dbeta");
  return RuntimeValue{
    pdf(beta_distribution<NumericType>(shape1, shape2), *target)};
}
[[nodiscard]] auto pbeta_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape1 = get_req_num(args, "shape1", "pbeta");
  NumericType const shape2 = get_req_num(args, "shape2", "pbeta");
  return RuntimeValue{
    cdf(beta_distribution<NumericType>(shape1, shape2), *target)};
}
[[nodiscard]] auto qbeta_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape1 = get_req_num(args, "shape1", "qbeta");
  NumericType const shape2 = get_req_num(args, "shape2", "qbeta");
  return RuntimeValue{
    quantile(beta_distribution<NumericType>(shape1, shape2), *target)};
}

// gamma distribution
[[nodiscard]] auto dgamma_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape = get_req_num(args, "shape", "dgamma");
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    pdf(gamma_distribution<NumericType>(shape, scale), *target)};
}
[[nodiscard]] auto pgamma_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape = get_req_num(args, "shape", "pgamma");
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    cdf(gamma_distribution<NumericType>(shape, scale), *target)};
}
[[nodiscard]] auto qgamma_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape = get_req_num(args, "shape", "qgamma");
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    quantile(gamma_distribution<NumericType>(shape, scale), *target)};
}

// exponential distribution
[[nodiscard]] auto dexp_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const rate = get_opt_num(args, "rate", 1.0);
  return RuntimeValue{
    pdf(exponential_distribution<NumericType>(rate), *target)};
}
[[nodiscard]] auto pexp_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const rate = get_opt_num(args, "rate", 1.0);
  return RuntimeValue{
    cdf(exponential_distribution<NumericType>(rate), *target)};
}
[[nodiscard]] auto qexp_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const rate = get_opt_num(args, "rate", 1.0);
  return RuntimeValue{
    quantile(exponential_distribution<NumericType>(rate), *target)};
}

// Weibull distribution
[[nodiscard]] auto dweibull_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape = get_req_num(args, "shape", "dweibull");
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    pdf(weibull_distribution<NumericType>(shape, scale), *target)};
}
[[nodiscard]] auto pweibull_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape = get_req_num(args, "shape", "pweibull");
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    cdf(weibull_distribution<NumericType>(shape, scale), *target)};
}
[[nodiscard]] auto qweibull_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const shape = get_req_num(args, "shape", "qweibull");
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    quantile(weibull_distribution<NumericType>(shape, scale), *target)};
}

// logistic distribution
[[nodiscard]] auto dlogis_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    pdf(logistic_distribution<NumericType>(location, scale), *target)};
}
[[nodiscard]] auto plogis_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    cdf(logistic_distribution<NumericType>(location, scale), *target)};
}
[[nodiscard]] auto qlogis_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    quantile(logistic_distribution<NumericType>(location, scale), *target)};
}

// Cauchy distribution
[[nodiscard]] auto dcauchy_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    pdf(cauchy_distribution<NumericType>(location, scale), *target)};
}
[[nodiscard]] auto pcauchy_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    cdf(cauchy_distribution<NumericType>(location, scale), *target)};
}
[[nodiscard]] auto qcauchy_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    quantile(cauchy_distribution<NumericType>(location, scale), *target)};
}

// log-normal disstribution
[[nodiscard]] auto dlnorm_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const meanlog = get_opt_num(args, "meanlog", 0.0);
  NumericType const sdlog = get_opt_num(args, "sdlog", 1.0);
  return RuntimeValue{
    pdf(lognormal_distribution<NumericType>(meanlog, sdlog), *target)};
}
[[nodiscard]] auto plnorm_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const meanlog = get_opt_num(args, "meanlog", 0.0);
  NumericType const sdlog = get_opt_num(args, "sdlog", 1.0);
  return RuntimeValue{
    cdf(lognormal_distribution<NumericType>(meanlog, sdlog), *target)};
}
[[nodiscard]] auto qlnorm_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const meanlog = get_opt_num(args, "meanlog", 0.0);
  NumericType const sdlog = get_opt_num(args, "sdlog", 1.0);
  return RuntimeValue{
    quantile(lognormal_distribution<NumericType>(meanlog, sdlog), *target)};
}

// Laplace dsitribution
[[nodiscard]] auto dlaplace_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    pdf(laplace_distribution<NumericType>(location, scale), *target)};
}
[[nodiscard]] auto plaplace_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    cdf(laplace_distribution<NumericType>(location, scale), *target)};
}
[[nodiscard]] auto qlaplace_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  NumericType const location = get_opt_num(args, "location", 0.0);
  NumericType const scale = get_opt_num(args, "scale", 1.0);
  return RuntimeValue{
    quantile(laplace_distribution<NumericType>(location, scale), *target)};
}

// digamma function
[[nodiscard]] auto digamma_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  return RuntimeValue{digamma(*target)};
}

// trigamma function
[[nodiscard]] auto trigamma_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  return RuntimeValue{trigamma(*target)};
}

// beta function
[[nodiscard]] auto beta_func_fn(ArgsMap const& args) -> RuntimeValue {
  NumericType const a = get_req_num(args, "a", "beta_func");
  NumericType const b = get_req_num(args, "b", "beta_func");
  return RuntimeValue{beta(a, b)};
}

// Riemann zeta function
[[nodiscard]] auto zeta_fn(ArgsMap const& args) -> RuntimeValue {
  auto target = get_target(args, "input");
  if(!target)
    return NaType{};
  return RuntimeValue{zeta(*target)};
}
} // namespace state::builtins::stats