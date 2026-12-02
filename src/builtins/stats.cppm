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
#include <boost/math/distributions/kolmogorov_smirnov.hpp>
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

[[nodiscard]] auto extract_metric_pairs(ArgsMap const& args)
  -> Expected<std::pair<std::vector<double>, std::vector<double>>> {
  auto const act_key = args.contains("actual") ? std::string_view{"actual"}
                                               : std::string_view{"input"};
  auto const act_res = get_req_arg(args, act_key);
  if(!act_res)
    return std::unexpected(std::move(act_res.error()));
  auto const pred_res = get_req_arg(args, "predicted");
  if(!pred_res)
    return std::unexpected(std::move(pred_res.error()));

  auto to_vec = [](RuntimeValue const& val) -> Expected<std::vector<double>> {
    if(auto const* m = std::get_if<MatrixType>(&val)) {
      std::vector<double> out(static_cast<std::size_t>((*m)->size()));
      for(Eigen::Index i = 0; i < (*m)->size(); ++i)
        out[static_cast<std::size_t>(i)] = (**m)(i);
      return out;
    }
    if(auto const* a = std::get_if<ArrayType>(&val)) {
      std::vector<double> out;
      out.reserve((*a)->get_vec().size());
      for(auto const& elem : (*a)->get_vec()) {
        if(auto const* n = std::get_if<NumericType>(&elem))
          out.push_back(*n);
        else
          return make_error(
            ErrorCode::InvalidArgumentType,
            "metric array elements must be numeric."
          );
      }
      return out;
    }
    return make_error(
      ErrorCode::InvalidArgumentType,
      "metric arguments must be numeric arrays or matrices."
    );
  };

  auto y_true = to_vec(**act_res);
  if(!y_true)
    return std::unexpected(std::move(y_true.error()));
  auto y_pred = to_vec(**pred_res);
  if(!y_pred)
    return std::unexpected(std::move(y_pred.error()));

  if(y_true->size() != y_pred->size() || y_true->empty()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "actual ({}) and predicted ({}) lengths must match and be non-empty.",
      y_true->size(),
      y_pred->size()
    );
  }
  return std::pair{std::move(*y_true), std::move(*y_pred)};
}

struct RankResult {
  std::vector<double> ranks;
  double tie_sum_t3_minus_t{0.0};
  std::vector<std::size_t> tie_counts;
};

// 1-based mid-ranks with tie-group count tracking (for Wilcoxon,
// Kruskal-Wallis, Friedman, Spearman)
[[nodiscard]] auto compute_ranks_with_ties(std::span<double const> v)
  -> RankResult {
  auto const n = v.size();
  std::vector<std::size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0UZ);
  std::ranges::sort(idx, [&](std::size_t i, std::size_t j) {
    return v[i] < v[j];
  });

  RankResult out{};
  out.ranks.resize(n);
  auto i = 0UZ;
  while(i < n) {
    std::size_t j = i;
    while(j + 1UZ < n && v[idx[j + 1UZ]] == v[idx[i]])
      ++j;
    double const avg_rank = (0.5 * static_cast<double>(i + j)) + 1.0;
    for(std::size_t k = i; k <= j; ++k)
      out.ranks[idx[k]] = avg_rank;
    auto const t = (j - i) + 1UZ;
    if(t > 1UZ) {
      out.tie_counts.push_back(t);
      auto const td = static_cast<double>(t);
      out.tie_sum_t3_minus_t += (td * td * td) - td;
    }
    i = j + 1UZ;
  }
  return out;
}

// extracts k >= 2 numeric group vectors from either array-of-arrays or
// (input, groups)
[[nodiscard]] auto extract_group_samples(
  ArgsMap const& args,
  std::string_view fn_name,
  std::source_location loc = std::source_location::current()
) -> Expected<std::vector<std::vector<double>>> {
  auto const input_res = get_req_typed<ArrayType>(args, "input", loc);
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  std::vector<std::vector<double>> group_samples;
  auto const& in_vec = (**input_res)->get_vec();

  if(
    auto const grp_it = args.find("groups");
    grp_it != args.end() && !std::holds_alternative<NaType>(grp_it->second)
  ) {
    auto const* grp_arr = std::get_if<ArrayType>(&grp_it->second);
    if(!grp_arr || (*grp_arr)->get_vec().size() != in_vec.size()) {
      return make_error(
        loc,
        ErrorCode::DimensionMismatch,
        "'groups' must be an array of the same length as 'input'."
      );
    }
    auto const& g_vec = (*grp_arr)->get_vec();
    std::unordered_map<std::string, std::size_t> grp_map;
    for(auto i = 0UZ; i < in_vec.size(); ++i) {
      if(
        std::holds_alternative<NaType>(in_vec[i]) ||
        std::holds_alternative<NaType>(g_vec[i])
      )
        continue;
      auto const* n = std::get_if<NumericType>(&in_vec[i]);
      if(!n) {
        return make_error(
          loc,
          ErrorCode::InvalidArgumentType,
          "'input' values in {} must be numeric.",
          fn_name
        );
      }
      std::string const key = to_string(g_vec[i]);
      if(auto it = grp_map.find(key); it != grp_map.end()) {
        group_samples[it->second].push_back(*n);
      } else {
        grp_map.emplace(key, group_samples.size());
        group_samples.push_back({*n});
      }
    }
  } else {
    for(auto const& item : in_vec) {
      auto const* sub_arr = std::get_if<ArrayType>(&item);
      if(!sub_arr) {
        return make_error(
          loc,
          ErrorCode::InvalidArgumentType,
          "{} expects either an array of arrays or 'input' + 'groups' arrays.",
          fn_name
        );
      }
      std::vector<double> g;
      for(auto const& v : (*sub_arr)->get_vec()) {
        if(auto const* n = std::get_if<NumericType>(&v))
          g.push_back(*n);
      }
      if(!g.empty())
        group_samples.push_back(std::move(g));
    }
  }

  if(group_samples.size() < 2UZ) {
    return make_error(
      loc,
      ErrorCode::DimensionMismatch,
      "{} requires at least 2 non-empty groups.",
      fn_name
    );
  }
  return group_samples;
}

struct KendallResult {
  double tau_b{0.0};
  double z_stat{0.0};
  double p_value{1.0};
  bool valid{false};
};

// Kendall's tau-b with tie adjustments and exact Hollander-Wolfe asymptotic
// variance
[[nodiscard]] auto compute_kendall_tau_b(
  std::span<double const> x, std::span<double const> y
) noexcept -> KendallResult {
  auto const n = x.size();
  if(n < 2UZ || x.size() != y.size())
    return {};

  double concordant{0.0};
  double discordant{0.0};
  double extra_x{0.0};
  double extra_y{0.0};

  for(auto i = 0UZ; i < n; ++i) {
    for(auto j = i + 1UZ; j < n; ++j) {
      double const dx = x[i] - x[j];
      double const dy = y[i] - y[j];
      if(dx == 0.0 && dy == 0.0)
        continue;
      if(dx == 0.0) {
        extra_y += 1.0;
      } else if(dy == 0.0) {
        extra_x += 1.0;
      } else if((dx > 0.0 && dy > 0.0) || (dx < 0.0 && dy < 0.0)) {
        concordant += 1.0;
      } else {
        discordant += 1.0;
      }
    }
  }

  double const s = concordant - discordant;
  double const denom = std::sqrt(
    (concordant + discordant + extra_x) * (concordant + discordant + extra_y)
  );
  if(denom <= 0.0)
    return {};

  double const tau = s / denom;
  auto const rx = compute_ranks_with_ties(x);
  auto const ry = compute_ranks_with_ties(y);

  auto const nd = static_cast<double>(n);
  double const v0 = nd * (nd - 1.0) * ((2.0 * nd) + 5.0);
  double vt{0.0};
  double v1_x{0.0};
  double v2_x{0.0};
  for(auto const tc : rx.tie_counts) {
    auto const t = static_cast<double>(tc);
    vt += t * (t - 1.0) * ((2.0 * t) + 5.0);
    v1_x += t * (t - 1.0);
    v2_x += t * (t - 1.0) * (t - 2.0);
  }
  double vu{0.0};
  double v1_y{0.0};
  double v2_y{0.0};
  for(auto const tc : ry.tie_counts) {
    auto const u = static_cast<double>(tc);
    vu += u * (u - 1.0) * ((2.0 * u) + 5.0);
    v1_y += u * (u - 1.0);
    v2_y += u * (u - 1.0) * (u - 2.0);
  }

  double const v1 = (v1_x * v1_y) / (2.0 * nd * (nd - 1.0));
  double const v2 =
    (n > 2UZ) ? ((v2_x * v2_y) / (9.0 * nd * (nd - 1.0) * (nd - 2.0))) : 0.0;
  double const var_s = ((v0 - vt - vu) / 18.0) + v1 + v2;

  double const z = (var_s > 0.0) ? (s / std::sqrt(var_s)) : 0.0;
  normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);
  errno = 0;
  double const p_val =
    (var_s > 0.0) ? (2.0 * cdf(complement(norm_dist, std::abs(z)))) : 1.0;
  errno = 0;

  return KendallResult{
    .tau_b = tau,
    .z_stat = z,
    .p_value = std::min(1.0, p_val),
    .valid = true,
  };
}
namespace {}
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

[[nodiscard]] auto quantile_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));

  auto& vec = ext->values;
  std::ranges::sort(vec);

  auto compute_q = [&](NumericType p) -> Expected<RuntimeValue> {
    if(p < 0.0 || p > 1.0) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "quantile probability 'probs' must be in [0, 1], got {}.",
        p
      );
    }
    if(ext->poisoned_by_na || vec.empty())
      return RuntimeValue{NaType{}};
    if(vec.size() == 1UZ)
      return RuntimeValue{vec.front()};

    double const pos = p * static_cast<double>(vec.size() - 1UZ);
    auto const lower = static_cast<std::size_t>(std::floor(pos));
    auto const upper = static_cast<std::size_t>(std::ceil(pos));
    double const weight = pos - static_cast<double>(lower);
    return RuntimeValue{(vec[lower] * (1.0 - weight)) + (vec[upper] * weight)};
  };

  if(auto const it = args.find("probs"); it != args.end()) {
    if(auto const* single_p = std::get_if<NumericType>(&it->second)) {
      return compute_q(*single_p);
    }
    if(auto const* arr_p = std::get_if<ArrayType>(&it->second)) {
      auto out_arr = std::make_shared<Array>();
      for(auto const& item : (*arr_p)->get_vec()) {
        if(auto const* p = std::get_if<NumericType>(&item)) {
          auto q_res = compute_q(*p);
          if(!q_res)
            return q_res;
          out_arr->push(std::move(*q_res));
        } else {
          return make_error(
            ErrorCode::InvalidArgumentType,
            "'probs' array must contain only numeric values."
          );
        }
      }
      return RuntimeValue{std::move(out_arr)};
    }
    return make_error(
      ErrorCode::InvalidArgumentType, "'probs' must be numeric or array."
    );
  }

  return compute_q(0.5);
}

[[nodiscard]] auto iqr_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.empty())
    return RuntimeValue{NaType{}};

  auto& vec = ext->values;
  std::ranges::sort(vec);
  auto q_at = [&](double p) -> double {
    if(vec.size() == 1UZ)
      return vec.front();
    double const pos = p * static_cast<double>(vec.size() - 1UZ);
    auto const lower = static_cast<std::size_t>(std::floor(pos));
    auto const upper = static_cast<std::size_t>(std::ceil(pos));
    double const w = pos - static_cast<double>(lower);
    return (vec[lower] * (1.0 - w)) + (vec[upper] * w);
  };
  return RuntimeValue{q_at(0.75) - q_at(0.25)};
}

[[nodiscard]] auto skewness_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.size() < 3UZ)
    return RuntimeValue{NaType{}};

  auto const& vec = ext->values;
  auto const n = static_cast<double>(vec.size());
  double const mean = std::accumulate(vec.begin(), vec.end(), 0.0) / n;

  double m2{0.0};
  double m3{0.0};
  for(double const x : vec) {
    double const d = x - mean;
    double const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
  }
  m2 /= n;
  m3 /= n;
  if(m2 <= 0.0)
    return RuntimeValue{NaType{}};

  return RuntimeValue{m3 / std::pow(m2, 1.5)};
}

[[nodiscard]] auto kurtosis_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  auto const excess_res = get_opt_typed<BooleanType>(args, "excess", true);
  if(!excess_res)
    return std::unexpected(std::move(excess_res.error()));

  if(ext->poisoned_by_na || ext->values.size() < 4UZ)
    return RuntimeValue{NaType{}};

  auto const& vec = ext->values;
  auto const n = static_cast<double>(vec.size());
  double const mean = std::accumulate(vec.begin(), vec.end(), 0.0) / n;

  double m2{0.0};
  double m4{0.0};
  for(double const x : vec) {
    double const d = x - mean;
    double const d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  m2 /= n;
  m4 /= n;
  if(m2 <= 0.0)
    return RuntimeValue{NaType{}};

  double const kurt = m4 / (m2 * m2);
  return RuntimeValue{*excess_res ? (kurt - 3.0) : kurt};
}

[[nodiscard]] auto zscore_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const arr_res = get_req_typed<ArrayType>(args, "input");
  if(!arr_res)
    return std::unexpected(std::move(arr_res.error()));
  auto const na_rm_res = get_opt_typed<BooleanType>(args, "na_rm", false);
  if(!na_rm_res)
    return std::unexpected(std::move(na_rm_res.error()));

  auto const& vec = (**arr_res)->get_vec();
  std::vector<double> valid;
  valid.reserve(vec.size());

  for(auto const& v : vec) {
    if(std::holds_alternative<NaType>(v)) {
      if(!*na_rm_res) {
        std::vector<RuntimeValue> all_na(vec.size(), NaType{});
        return RuntimeValue{std::make_shared<Array>(std::move(all_na))};
      }
    } else if(auto const* n = std::get_if<NumericType>(&v)) {
      valid.push_back(*n);
    } else {
      return make_error(
        ErrorCode::InvalidArgumentType, "array elements must be numeric."
      );
    }
  }

  if(valid.size() < 2UZ) {
    std::vector<RuntimeValue> all_na(vec.size(), NaType{});
    return RuntimeValue{std::make_shared<Array>(std::move(all_na))};
  }

  double const mean = std::accumulate(valid.begin(), valid.end(), 0.0) /
                      static_cast<double>(valid.size());
  double sq{0.0};
  for(double const x : valid)
    sq += (x - mean) * (x - mean);
  double const sd = std::sqrt(sq / static_cast<double>(valid.size() - 1UZ));

  auto out = std::make_shared<Array>();
  for(auto const& v : vec) {
    if(auto const* n = std::get_if<NumericType>(&v)) {
      out->push(
        sd > 0.0 ? RuntimeValue{(*n - mean) / sd} : RuntimeValue{NaType{}}
      );
    } else {
      out->push(NaType{});
    }
  }
  return RuntimeValue{std::move(out)};
}

[[nodiscard]] auto cov_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  // cov(x_array, y = y_array) -> scalar covariance
  if(auto const* x_arr = std::get_if<ArrayType>(*input_res)) {
    auto const y_res = get_req_typed<ArrayType>(args, "y");
    if(!y_res)
      return std::unexpected(std::move(y_res.error()));

    auto const& xv = (*x_arr)->get_vec();
    auto const& yv = (**y_res)->get_vec();
    if(xv.size() != yv.size()) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "arrays 'input' ({}) and 'y' ({}) must have the same length.",
        xv.size(),
        yv.size()
      );
    }

    std::vector<double> x_clean{};
    std::vector<double> y_clean{};
    for(auto i = 0UZ; i < xv.size(); ++i) {
      if(
        std::holds_alternative<NaType>(xv[i]) ||
        std::holds_alternative<NaType>(yv[i])
      )
        continue;
      auto const* xn = std::get_if<NumericType>(&xv[i]);
      auto const* yn = std::get_if<NumericType>(&yv[i]);
      if(!xn || !yn) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "cov arrays must contain numeric values."
        );
      }
      x_clean.push_back(*xn);
      y_clean.push_back(*yn);
    }

    if(x_clean.size() < 2UZ)
      return RuntimeValue{NaType{}};

    auto const n = static_cast<double>(x_clean.size());
    double const mx = std::accumulate(x_clean.begin(), x_clean.end(), 0.0) / n;
    double const my = std::accumulate(y_clean.begin(), y_clean.end(), 0.0) / n;
    double cov_sum{0.0};
    for(auto i = 0UZ; i < x_clean.size(); ++i)
      cov_sum += (x_clean[i] - mx) * (y_clean[i] - my);

    return RuntimeValue{cov_sum / (n - 1.0)};
  }

  // matrix or dataframe -> pxp covariance matrix
  Eigen::MatrixXd mat;
  if(auto const* m_ptr = std::get_if<MatrixType>(*input_res)) {
    mat = **m_ptr;
  } else if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df_res = (*df_ptr)->has_collected()
                        ? Expected<DataFrameType>{*df_ptr}
                        : (*df_ptr)->collect();
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    std::vector<std::vector<double>> num_cols;
    for(auto const& cn : df->get_col_names()) {
      auto span = df->get_column(cn).value();
      std::vector<double> col_vals;
      col_vals.reserve(span.size());
      bool is_num_col{true};
      for(auto const& v : span) {
        if(auto const* n = std::get_if<NumericType>(&v)) {
          col_vals.push_back(*n);
        } else {
          is_num_col = false;
          break;
        }
      }
      if(is_num_col && !col_vals.empty())
        num_cols.push_back(std::move(col_vals));
    }
    if(num_cols.empty()) {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "dataframe has no complete numeric columns for covariance matrix."
      );
    }
    mat.resize(
      static_cast<Eigen::Index>(num_cols[0].size()),
      static_cast<Eigen::Index>(num_cols.size())
    );
    for(auto c = 0UZ; c < num_cols.size(); ++c) {
      for(auto r = 0UZ; r < num_cols[c].size(); ++r) {
        mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
          num_cols[c][r];
      }
    }
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "'input' must be an array, matrix, or dataframe."
    );
  }

  if(mat.rows() < 2) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "at least 2 observations are required to compute covariance matrix."
    );
  }

  Eigen::MatrixXd centered = mat.rowwise() - mat.colwise().mean();
  Eigen::MatrixXd cov_mat =
    (centered.adjoint() * centered) / static_cast<double>(mat.rows() - 1);
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(cov_mat))};
}

[[nodiscard]] auto cor_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const method_res = get_opt_typed<StringType>(args, "method", "pearson");
  if(!method_res)
    return std::unexpected(std::move(method_res.error()));

  if(
    *method_res != "pearson" && *method_res != "spearman" &&
    *method_res != "kendall"
  ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "correlation 'method' must be 'pearson', 'spearman', or 'kendall'."
    );
  }
  bool const is_spearman = (*method_res == "spearman");
  bool const is_kendall = (*method_res == "kendall");

  auto compute_ranks = [](std::span<double const> v) -> std::vector<double> {
    auto const n = v.size();
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0UZ);
    std::ranges::sort(idx, [&](std::size_t i, std::size_t j) {
      return v[i] < v[j];
    });
    std::vector<double> ranks(n);
    auto i = 0UZ;
    while(i < n) {
      std::size_t j = i;
      while(j + 1UZ < n && v[idx[j + 1UZ]] == v[idx[i]])
        ++j;
      double const avg_rank = 0.5 * static_cast<double>(i + j) + 1.0;
      for(std::size_t k = i; k <= j; ++k)
        ranks[idx[k]] = avg_rank;
      i = j + 1UZ;
    }
    return ranks;
  };

  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  // two arrays -> scalar correlation r
  if(auto const* x_arr = std::get_if<ArrayType>(*input_res)) {
    auto const y_res = get_req_typed<ArrayType>(args, "y");
    if(!y_res)
      return std::unexpected(std::move(y_res.error()));

    auto const& xv = (*x_arr)->get_vec();
    auto const& yv = (**y_res)->get_vec();
    if(xv.size() != yv.size()) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "arrays 'input' ({}) and 'y' ({}) must have the same length.",
        xv.size(),
        yv.size()
      );
    }

    std::vector<double> x_clean{};
    std::vector<double> y_clean{};
    for(auto i = 0UZ; i < xv.size(); ++i) {
      if(
        std::holds_alternative<NaType>(xv[i]) ||
        std::holds_alternative<NaType>(yv[i])
      )
        continue;
      auto const* xn = std::get_if<NumericType>(&xv[i]);
      auto const* yn = std::get_if<NumericType>(&yv[i]);
      if(!xn || !yn) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "cor arrays must contain numeric values."
        );
      }
      x_clean.push_back(*xn);
      y_clean.push_back(*yn);
    }

    if(x_clean.size() < 2UZ)
      return RuntimeValue{NaType{}};

    if(is_kendall) {
      auto const kr = compute_kendall_tau_b(x_clean, y_clean);
      return kr.valid ? RuntimeValue{kr.tau_b} : RuntimeValue{NaType{}};
    }
    if(is_spearman) {
      x_clean = compute_ranks(x_clean);
      y_clean = compute_ranks(y_clean);
    }

    auto const n = static_cast<double>(x_clean.size());
    double const mx = std::accumulate(x_clean.begin(), x_clean.end(), 0.0) / n;
    double const my = std::accumulate(y_clean.begin(), y_clean.end(), 0.0) / n;
    double num{0.0};
    double dx2{0.0};
    double dy2{0.0};
    for(auto i = 0UZ; i < x_clean.size(); ++i) {
      double const dx = x_clean[i] - mx;
      double const dy = y_clean[i] - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
    double const denom = std::sqrt(dx2 * dy2);
    return denom > 0.0 ? RuntimeValue{num / denom} : RuntimeValue{NaType{}};
  }

  // matrix or dataframe -> pxp correlation matrix
  if(is_kendall) {
    Eigen::MatrixXd raw_mat;
    if(auto const* m_ptr = std::get_if<MatrixType>(*input_res)) {
      raw_mat = **m_ptr;
    } else if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
      auto col_df =
        (*df_ptr)->has_collected() ? *df_ptr : (*df_ptr)->collect().value();
      std::vector<std::vector<double>> num_cols;
      for(auto const& cn : col_df->get_col_names()) {
        auto span = col_df->get_column(cn).value();
        std::vector<double> col_vals;
        bool ok{true};
        for(auto const& v : span) {
          if(auto const* n = std::get_if<NumericType>(&v))
            col_vals.push_back(*n);
          else {
            ok = false;
            break;
          }
        }
        if(ok && !col_vals.empty())
          num_cols.push_back(std::move(col_vals));
      }
      if(num_cols.empty()) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "dataframe contains no purely numeric columns for correlation."
        );
      }
      raw_mat.resize(
        static_cast<Eigen::Index>(num_cols[0].size()),
        static_cast<Eigen::Index>(num_cols.size())
      );
      for(auto c = 0UZ; c < num_cols.size(); ++c)
        for(auto r = 0UZ; r < num_cols[c].size(); ++r)
          raw_mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
            num_cols[c][r];
    } else {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "cor requires two arrays, a matrix, or a dataframe."
      );
    }
    auto const p = raw_mat.cols();
    auto const n_rows = static_cast<std::size_t>(raw_mat.rows());
    Eigen::MatrixXd cor_mat = Eigen::MatrixXd::Identity(p, p);
    std::vector<std::vector<double>> cols(static_cast<std::size_t>(p));
    for(Eigen::Index c = 0; c < p; ++c) {
      cols[static_cast<std::size_t>(c)].resize(n_rows);
      for(std::size_t r = 0UZ; r < n_rows; ++r)
        cols[static_cast<std::size_t>(c)][r] =
          raw_mat(static_cast<Eigen::Index>(r), c);
    }
    for(Eigen::Index i = 0; i < p; ++i) {
      for(Eigen::Index j = i + 1; j < p; ++j) {
        auto const kr = compute_kendall_tau_b(
          cols[static_cast<std::size_t>(i)], cols[static_cast<std::size_t>(j)]
        );
        double const val = kr.valid ? kr.tau_b : 0.0;
        cor_mat(i, j) = val;
        cor_mat(j, i) = val;
      }
    }
    return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(cor_mat))};
  }
  auto cov_res = cov_fn(args);
  if(!cov_res)
    return cov_res;
  auto const* cov_mat_ptr = std::get_if<MatrixType>(&*cov_res);
  if(!cov_mat_ptr)
    return cov_res;

  Eigen::MatrixXd cov_mat = **cov_mat_ptr;
  if(is_spearman) {
    // recompute covariance on column-wise ranks
    Eigen::MatrixXd raw_mat;
    if(auto const* m_ptr = std::get_if<MatrixType>(*input_res)) {
      raw_mat = **m_ptr;
    } else if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
      auto col_df =
        (*df_ptr)->has_collected() ? *df_ptr : (*df_ptr)->collect().value();
      std::vector<std::vector<double>> num_cols;
      for(auto const& cn : col_df->get_col_names()) {
        auto span = col_df->get_column(cn).value();
        std::vector<double> col_vals;
        bool ok{true};
        for(auto const& v : span) {
          if(auto const* n = std::get_if<NumericType>(&v))
            col_vals.push_back(*n);
          else {
            ok = false;
            break;
          }
        }
        if(ok && !col_vals.empty())
          num_cols.push_back(compute_ranks(col_vals));
      }
      raw_mat.resize(
        static_cast<Eigen::Index>(num_cols[0].size()),
        static_cast<Eigen::Index>(num_cols.size())
      );
      for(auto c = 0UZ; c < num_cols.size(); ++c)
        for(auto r = 0UZ; r < num_cols[c].size(); ++r)
          raw_mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
            num_cols[c][r];
    } else {
      raw_mat = cov_mat;
    }
    if(auto const* m_ptr = std::get_if<MatrixType>(*input_res)) {
      for(Eigen::Index c{0}; c < raw_mat.cols(); ++c) {
        std::vector<double> col_v(static_cast<std::size_t>(raw_mat.rows()));
        for(Eigen::Index r = 0; r < raw_mat.rows(); ++r)
          col_v[static_cast<std::size_t>(r)] = raw_mat(r, c);
        auto ranked = compute_ranks(col_v);
        for(Eigen::Index r = 0; r < raw_mat.rows(); ++r)
          raw_mat(r, c) = ranked[static_cast<std::size_t>(r)];
      }
    }
    Eigen::MatrixXd centered = raw_mat.rowwise() - raw_mat.colwise().mean();
    cov_mat =
      (centered.adjoint() * centered) / static_cast<double>(raw_mat.rows() - 1);
  }

  auto const p = cov_mat.rows();
  Eigen::MatrixXd cor_mat = Eigen::MatrixXd::Identity(p, p);
  Eigen::VectorXd sds = cov_mat.diagonal().cwiseMax(0.0).cwiseSqrt();

  for(Eigen::Index i = 0; i < p; ++i) {
    for(Eigen::Index j = 0; j < p; ++j) {
      if(i == j) {
        cor_mat(i, j) = 1.0;
      } else if(sds(i) > 0.0 && sds(j) > 0.0) {
        cor_mat(i, j) = cov_mat(i, j) / (sds(i) * sds(j));
      } else {
        cor_mat(i, j) = 0.0;
      }
    }
  }
  return RuntimeValue{std::make_shared<Eigen::MatrixXd>(std::move(cor_mat))};
}

[[nodiscard]] auto t_test_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const x_arr_res = get_req_typed<ArrayType>(args, "input");
  if(!x_arr_res)
    return std::unexpected(std::move(x_arr_res.error()));
  auto const mu_res = get_opt_typed<NumericType>(args, "mu", 0.0);
  if(!mu_res)
    return std::unexpected(std::move(mu_res.error()));
  auto const paired_res = get_opt_typed<BooleanType>(args, "paired", false);
  if(!paired_res)
    return std::unexpected(std::move(paired_res.error()));
  auto const veq_res = get_opt_typed<BooleanType>(args, "var_equal", false);
  if(!veq_res)
    return std::unexpected(std::move(veq_res.error()));
  auto const conf_res = get_opt_typed<NumericType>(args, "conf_level", 0.95);
  if(!conf_res)
    return std::unexpected(std::move(conf_res.error()));

  double const mu = *mu_res;
  double const conf_level = *conf_res;
  if(conf_level <= 0.0 || conf_level >= 1.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'conf_level' must be in (0, 1)."
    );
  }

  auto extract_clean =
    [](ArrayType const& arr) -> Expected<std::vector<double>> {
    std::vector<double> out;
    for(auto const& v : arr->get_vec()) {
      if(std::holds_alternative<NaType>(v))
        continue;
      if(auto const* n = std::get_if<NumericType>(&v))
        out.push_back(*n);
      else
        return make_error(
          ErrorCode::InvalidArgumentType, "t_test array must be numeric."
        );
    }
    return out;
  };

  auto x_clean_res = extract_clean(**x_arr_res);
  if(!x_clean_res)
    return std::unexpected(std::move(x_clean_res.error()));
  auto const& x = *x_clean_res;

  bool has_y{false};
  std::vector<double> y;
  if(
    auto const it = args.find("y");
    it != args.end() && !std::holds_alternative<NaType>(it->second)
  ) {
    if(auto const* y_arr = std::get_if<ArrayType>(&it->second)) {
      auto y_clean_res = extract_clean(*y_arr);
      if(!y_clean_res)
        return std::unexpected(std::move(y_clean_res.error()));
      y = std::move(*y_clean_res);
      has_y = true;
    } else {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "argument 'y' in t_test must be an array."
      );
    }
  }

  double t_stat{0.0};
  double df{0.0};
  double se{0.0};
  double estimate{0.0};

  if(!has_y || *paired_res) {
    std::vector<double> diffs;
    if(*paired_res) {
      if(!has_y || x.size() != y.size()) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "paired t_test requires 'input' and 'y' arrays of equal length."
        );
      }
      diffs.resize(x.size());
      for(auto i = 0UZ; i < x.size(); ++i)
        diffs[i] = x[i] - y[i];
    } else {
      diffs = x;
    }

    if(diffs.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch, "t_test requires at least 2 observations."
      );
    }

    auto const n = static_cast<double>(diffs.size());
    estimate = std::accumulate(diffs.begin(), diffs.end(), 0.0) / n;
    double sq{0.0};
    for(double const v : diffs)
      sq += (v - estimate) * (v - estimate);
    double const var = sq / (n - 1.0);
    se = std::sqrt(var / n);
    df = n - 1.0;
    t_stat = (se > 0.0) ? ((estimate - mu) / se) : 0.0;
  } else {
    if(x.size() < 2UZ || y.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "two-sample t_test requires at least 2 observations per group."
      );
    }
    auto const n1 = static_cast<double>(x.size());
    auto const n2 = static_cast<double>(y.size());
    double const m1 = std::accumulate(x.begin(), x.end(), 0.0) / n1;
    double const m2 = std::accumulate(y.begin(), y.end(), 0.0) / n2;
    estimate = m1 - m2;

    double sq1 = 0.0, sq2{0.0};
    for(double const v : x)
      sq1 += (v - m1) * (v - m1);
    for(double const v : y)
      sq2 += (v - m2) * (v - m2);
    double const v1 = sq1 / (n1 - 1.0);
    double const v2 = sq2 / (n2 - 1.0);

    if(*veq_res) {
      df = n1 + n2 - 2.0;
      double const sp2 = (((n1 - 1.0) * v1) + ((n2 - 1.0) * v2)) / df;
      se = std::sqrt(sp2 * ((1.0 / n1) + (1.0 / n2)));
    } else {
      // Welch-Satterthwaite two-sample t-test
      double const vn1 = v1 / n1;
      double const vn2 = v2 / n2;
      se = std::sqrt(vn1 + vn2);
      double const num = (vn1 + vn2) * (vn1 + vn2);
      double const den =
        ((vn1 * vn1) / (n1 - 1.0)) + ((vn2 * vn2) / (n2 - 1.0));
      df = (den > 0.0) ? (num / den) : (n1 + n2 - 2.0);
    }
    t_stat = (se > 0.0) ? ((estimate - mu) / se) : 0.0;
  }

  students_t_distribution<double, NoThrowPolicy> dist(df);
  errno = 0;
  double const p_val = 2.0 * cdf(complement(dist, std::abs(t_stat)));
  double const alpha = 1.0 - conf_level;
  double const t_crit = quantile(complement(dist, alpha * 0.5));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("t_stat", RuntimeValue{t_stat});
  res->set("df", RuntimeValue{df});
  res->set("p_value", RuntimeValue{p_val});
  res->set("estimate", RuntimeValue{estimate});
  res->set("conf_low", RuntimeValue{estimate - (t_crit * se)});
  res->set("conf_high", RuntimeValue{estimate + (t_crit * se)});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto chisq_test_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  double chisq_stat{0.0};
  double df{0.0};

  // 1D goodness-of-fit test on array
  if(auto const* obs_arr = std::get_if<ArrayType>(*input_res)) {
    std::vector<double> obs;
    for(auto const& v : (*obs_arr)->get_vec()) {
      if(auto const* n = std::get_if<NumericType>(&v)) {
        if(*n < 0.0) {
          return make_error(
            ErrorCode::InvalidArgumentValue,
            "observed counts must be non-negative."
          );
        }
        obs.push_back(*n);
      } else {
        return make_error(
          ErrorCode::InvalidArgumentType, "observed array must be numeric."
        );
      }
    }
    if(obs.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "chisq_test requires at least 2 categories."
      );
    }

    double const total_obs = std::accumulate(obs.begin(), obs.end(), 0.0);
    std::vector<double> exp_counts(
      obs.size(), total_obs / static_cast<double>(obs.size())
    );

    if(
      auto const it = args.find("expected");
      it != args.end() && !std::holds_alternative<NaType>(it->second)
    ) {
      auto const* exp_arr = std::get_if<ArrayType>(&it->second);
      if(!exp_arr || (*exp_arr)->get_vec().size() != obs.size()) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "'expected' must be a numeric array of the same length as 'input'."
        );
      }
      double total_exp{0.0};
      for(auto i = 0UZ; i < obs.size(); ++i) {
        auto const* en = std::get_if<NumericType>(&(*exp_arr)->get_vec()[i]);
        if(!en || *en <= 0.0) {
          return make_error(
            ErrorCode::InvalidArgumentValue,
            "expected counts/probabilities must be positive."
          );
        }
        exp_counts[i] = *en;
        total_exp += *en;
      }
      // rescale expected to match total observed count
      for(double& e : exp_counts)
        e = (e / total_exp) * total_obs;
    }

    for(auto i = 0UZ; i < obs.size(); ++i) {
      double const d = obs[i] - exp_counts[i];
      chisq_stat += (d * d) / exp_counts[i];
    }
    df = static_cast<double>(obs.size() - 1UZ);
  }
  // 2D contingency table independence test on matrix
  else if(auto const* mat_ptr = std::get_if<MatrixType>(*input_res)) {
    auto const& mat = **mat_ptr;
    if(mat.rows() < 2 || mat.cols() < 2) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "contingency table matrix must be at least 2x2."
      );
    }
    double const grand_total = mat.sum();
    if(grand_total <= 0.0) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "contingency table sum must be positive."
      );
    }
    Eigen::VectorXd row_sums = mat.rowwise().sum();
    Eigen::VectorXd col_sums = mat.colwise().sum();

    for(Eigen::Index r = 0; r < mat.rows(); ++r) {
      for(Eigen::Index c = 0; c < mat.cols(); ++c) {
        double const e = (row_sums(r) * col_sums(c)) / grand_total;
        if(e > 0.0) {
          double const d = mat(r, c) - e;
          chisq_stat += (d * d) / e;
        }
      }
    }
    df = static_cast<double>((mat.rows() - 1) * (mat.cols() - 1));
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType, "'input' must be an array or matrix."
    );
  }

  chi_squared_distribution<double, NoThrowPolicy> dist(df);
  errno = 0;
  double const p_val = cdf(complement(dist, chisq_stat));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("chisq_stat", RuntimeValue{chisq_stat});
  res->set("df", RuntimeValue{df});
  res->set("p_value", RuntimeValue{p_val});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto anova_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_typed<ArrayType>(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  std::vector<std::vector<double>> group_samples;
  auto const& in_vec = (**input_res)->get_vec();

  if(
    auto const grp_it = args.find("groups");
    grp_it != args.end() && !std::holds_alternative<NaType>(grp_it->second)
  ) {
    auto const* grp_arr = std::get_if<ArrayType>(&grp_it->second);
    if(!grp_arr || (*grp_arr)->get_vec().size() != in_vec.size()) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "'groups' must be an array of the same length as 'input'."
      );
    }
    auto const& g_vec = (*grp_arr)->get_vec();
    std::unordered_map<std::string, std::size_t> grp_map;
    for(auto i = 0UZ; i < in_vec.size(); ++i) {
      if(
        std::holds_alternative<NaType>(in_vec[i]) ||
        std::holds_alternative<NaType>(g_vec[i])
      )
        continue;
      auto const* n = std::get_if<NumericType>(&in_vec[i]);
      if(!n) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "'input' values in anova must be numeric."
        );
      }
      std::string const key = to_string(g_vec[i]);
      if(auto it = grp_map.find(key); it != grp_map.end()) {
        group_samples[it->second].push_back(*n);
      } else {
        grp_map.emplace(key, group_samples.size());
        group_samples.push_back({*n});
      }
    }
  } else {
    // anova(array(g1, g2, g3))
    for(auto const& item : in_vec) {
      auto const* sub_arr = std::get_if<ArrayType>(&item);
      if(!sub_arr) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "anova expects either an array of arrays or 'input' + 'groups' "
          "arrays."
        );
      }
      std::vector<double> g;
      for(auto const& v : (*sub_arr)->get_vec()) {
        if(auto const* n = std::get_if<NumericType>(&v))
          g.push_back(*n);
      }
      if(!g.empty())
        group_samples.push_back(std::move(g));
    }
  }

  if(group_samples.size() < 2UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "anova requires at least 2 non-empty groups."
    );
  }

  auto total_n = 0UZ;
  double grand_sum{0.0};
  for(auto const& g : group_samples) {
    total_n += g.size();
    grand_sum += std::accumulate(g.begin(), g.end(), 0.0);
  }

  if(total_n <= group_samples.size()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "not enough total observations ({}) for {} groups.",
      total_n,
      group_samples.size()
    );
  }

  double const grand_mean = grand_sum / static_cast<double>(total_n);
  double ss_between{0.0};
  double ss_within{0.0};

  for(auto const& g : group_samples) {
    auto const gn = static_cast<double>(g.size());
    double const gm = std::accumulate(g.begin(), g.end(), 0.0) / gn;
    ss_between += gn * (gm - grand_mean) * (gm - grand_mean);
    for(double const x : g)
      ss_within += (x - gm) * (x - gm);
  }

  auto const df_between = static_cast<double>(group_samples.size() - 1UZ);
  auto const df_within = static_cast<double>(total_n - group_samples.size());
  double const ms_between = ss_between / df_between;
  double const ms_within = ss_within / df_within;
  double const f_stat = (ms_within > 0.0) ? (ms_between / ms_within) : 0.0;

  fisher_f_distribution<double, NoThrowPolicy> f_dist(df_between, df_within);
  errno = 0;
  double const p_val = cdf(complement(f_dist, f_stat));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("f_stat", RuntimeValue{f_stat});
  res->set("df_between", RuntimeValue{df_between});
  res->set("df_within", RuntimeValue{df_within});
  res->set("ss_between", RuntimeValue{ss_between});
  res->set("ss_within", RuntimeValue{ss_within});
  res->set("p_value", RuntimeValue{p_val});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto normality_test_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.size() < 4UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "normality_test requires at least 4 valid numeric observations."
    );
  }

  auto const& vec = ext->values;
  auto const n = static_cast<double>(vec.size());
  double const mean = std::accumulate(vec.begin(), vec.end(), 0.0) / n;

  double m2 = 0.0, m3 = 0.0, m4{0.0};
  for(double const x : vec) {
    double const d = x - mean;
    double const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;

  double const skew = (m2 > 0.0) ? (m3 / std::pow(m2, 1.5)) : 0.0;
  double const ex_kurt = (m2 > 0.0) ? ((m4 / (m2 * m2)) - 3.0) : 0.0;
  double const jb_stat =
    (n / 6.0) * ((skew * skew) + (0.25 * ex_kurt * ex_kurt));

  chi_squared_distribution<double, NoThrowPolicy> dist(2.0);
  errno = 0;
  double const p_val = cdf(complement(dist, jb_stat));
  errno = 0;

  auto res = std::make_shared<Dict>();
  auto const method_res = get_opt_typed<StringType>(args, "method", "jb");
  if(!method_res)
    return std::unexpected(std::move(method_res.error()));
  if(
    *method_res != "jb" && *method_res != "ad" && *method_res != "lilliefors"
  ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "normality_test 'method' must be 'jb', 'ad', or 'lilliefors'."
    );
  }

  if(*method_res == "lilliefors") {
    if(vec.size() < 5UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "Lilliefors normality_test requires at least 5 valid numeric "
        "observations."
      );
    }
    std::vector<double> sorted = vec;
    std::ranges::sort(sorted);
    auto const n_sz = sorted.size();
    double const sd = std::sqrt((m2 * n) / (n - 1.0));
    if(sd <= 0.0) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "Lilliefors normality_test requires non-zero sample variance."
      );
    }
    normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);
    errno = 0;
    double d_max{0.0};
    for(auto i = 0UZ; i < n_sz; ++i) {
      double const z = (sorted[i] - mean) / sd;
      double const p = cdf(norm_dist, z);
      double const fn_hi = static_cast<double>(i + 1UZ) / n;
      double const fn_lo = static_cast<double>(i) / n;
      d_max = std::max({d_max, fn_hi - p, p - fn_lo});
    }
    errno = 0;
    double kd = d_max;
    double nd = n;
    if(n > 100.0) {
      kd = d_max * std::pow(n / 100.0, 0.49);
      nd = 100.0;
    }
    double lillie_p = std::exp(
      (-7.01256 * kd * kd * (nd + 2.78019)) +
      (2.99587 * kd * std::sqrt(nd + 2.78019)) - 0.122119 +
      (0.974598 / std::sqrt(nd)) + (1.67997 / nd)
    );
    if(lillie_p > 0.1) {
      double const kk = (std::sqrt(n) - 0.01 + (0.85 / std::sqrt(n))) * d_max;
      if(kk <= 0.302) {
        lillie_p = 1.0;
      } else if(kk <= 0.5) {
        lillie_p = 2.76773 - (19.828315 * kk) + (80.709644 * kk * kk) -
                   (138.55152 * kk * kk * kk) + (81.218052 * kk * kk * kk * kk);
      } else if(kk <= 0.9) {
        lillie_p = -4.901232 + (40.662806 * kk) - (97.490286 * kk * kk) +
                   (94.029866 * kk * kk * kk) - (32.355711 * kk * kk * kk * kk);
      } else if(kk <= 1.31) {
        lillie_p = 6.198765 - (19.558097 * kk) + (23.186922 * kk * kk) -
                   (12.234627 * kk * kk * kk) + (2.423045 * kk * kk * kk * kk);
      }
    }
    lillie_p = std::clamp(lillie_p, 0.0, 1.0);
    res->set("d_stat", RuntimeValue{d_max});
    res->set("p_value", RuntimeValue{lillie_p});
    res->set("skewness", RuntimeValue{skew});
    res->set("excess_kurtosis", RuntimeValue{ex_kurt});
    res->set("is_normal", RuntimeValue{BooleanType{lillie_p >= 0.05}});
    return RuntimeValue{std::move(res)};
  }

  if(*method_res == "ad") {
    if(vec.size() < 8UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "Anderson-Darling normality_test requires at least 8 valid numeric "
        "observations."
      );
    }
    std::vector<double> sorted = vec;
    std::ranges::sort(sorted);
    auto const n_sz = sorted.size();
    double const sd = std::sqrt((m2 * n) / (n - 1.0));
    if(sd <= 0.0) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "Anderson-Darling normality_test requires non-zero sample variance."
      );
    }

    normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);
    errno = 0;
    std::vector<double> logp1(n_sz);
    std::vector<double> logp2(n_sz);
    constexpr double eps = 1e-15;
    for(auto i = 0UZ; i < n_sz; ++i) {
      double const z = (sorted[i] - mean) / sd;
      double const p1 = std::clamp(cdf(norm_dist, z), eps, 1.0 - eps);
      double const p2 =
        std::clamp(cdf(complement(norm_dist, z)), eps, 1.0 - eps);
      logp1[i] = std::log(p1);
      logp2[i] = std::log(p2);
    }
    errno = 0;

    double h_sum{0.0};
    for(auto i = 0UZ; i < n_sz; ++i) {
      double const weight = (2.0 * static_cast<double>(i)) + 1.0;
      h_sum += weight * (logp1[i] + logp2[n_sz - 1UZ - i]);
    }
    double const a2 = -n - (h_sum / n);
    double const aa = (1.0 + (0.75 / n) + (2.25 / (n * n))) * a2;

    // D'Agostino & Stephens (1986), Table 4.9 / R nortest::ad.test
    double ad_p{0.0};
    if(aa < 0.2) {
      ad_p = 1.0 - std::exp(-13.436 + (101.14 * aa) - (223.73 * aa * aa));
    } else if(aa < 0.34) {
      ad_p = 1.0 - std::exp(-8.318 + (42.796 * aa) - (59.938 * aa * aa));
    } else if(aa < 0.6) {
      ad_p = std::exp(0.9177 - (4.279 * aa) - (1.38 * aa * aa));
    } else if(aa < 10.0) {
      ad_p = std::exp(1.2937 - (5.709 * aa) + (0.0186 * aa * aa));
    } else {
      ad_p = 3.7e-24;
    }
    ad_p = std::clamp(ad_p, 0.0, 1.0);

    res->set("ad_stat", RuntimeValue{a2});
    res->set("ad_star", RuntimeValue{aa});
    res->set("p_value", RuntimeValue{ad_p});
    res->set("skewness", RuntimeValue{skew});
    res->set("excess_kurtosis", RuntimeValue{ex_kurt});
    res->set("is_normal", RuntimeValue{BooleanType{ad_p >= 0.05}});
    return RuntimeValue{std::move(res)};
  }

  res->set("jb_stat", RuntimeValue{jb_stat});
  res->set("p_value", RuntimeValue{p_val});
  res->set("skewness", RuntimeValue{skew});
  res->set("excess_kurtosis", RuntimeValue{ex_kurt});
  res->set("is_normal", RuntimeValue{BooleanType{p_val >= 0.05}});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto mse_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto pairs = extract_metric_pairs(args);
  if(!pairs)
    return std::unexpected(std::move(pairs.error()));
  auto const& [y_true, y_pred] = *pairs;

  double sum_sq{0.0};
  for(auto i = 0UZ; i < y_true.size(); ++i) {
    double const d = y_true[i] - y_pred[i];
    sum_sq += d * d;
  }
  return RuntimeValue{sum_sq / static_cast<double>(y_true.size())};
}

[[nodiscard]] auto rmse_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return mse_fn(args).transform([](RuntimeValue const& v) {
    return RuntimeValue{std::sqrt(std::get<NumericType>(v))};
  });
}

[[nodiscard]] auto mae_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto pairs = extract_metric_pairs(args);
  if(!pairs)
    return std::unexpected(std::move(pairs.error()));
  auto const& [y_true, y_pred] = *pairs;

  double sum_abs{0.0};
  for(auto i = 0UZ; i < y_true.size(); ++i)
    sum_abs += std::abs(y_true[i] - y_pred[i]);
  return RuntimeValue{sum_abs / static_cast<double>(y_true.size())};
}

[[nodiscard]] auto r2_score_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto pairs = extract_metric_pairs(args);
  if(!pairs)
    return std::unexpected(std::move(pairs.error()));
  auto const& [y_true, y_pred] = *pairs;

  double const mean_y = std::accumulate(y_true.begin(), y_true.end(), 0.0) /
                        static_cast<double>(y_true.size());
  double ss_res{0.0};
  double ss_tot{0.0};
  for(auto i = 0UZ; i < y_true.size(); ++i) {
    double const r = y_true[i] - y_pred[i];
    double const t = y_true[i] - mean_y;
    ss_res += r * r;
    ss_tot += t * t;
  }
  return RuntimeValue{(ss_tot > 0.0) ? (1.0 - (ss_res / ss_tot)) : 1.0};
}

[[nodiscard]] auto cor_test_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const x_arr_res = get_req_typed<ArrayType>(args, "input");
  if(!x_arr_res)
    return std::unexpected(std::move(x_arr_res.error()));
  auto const y_arr_res = get_req_typed<ArrayType>(args, "y");
  if(!y_arr_res)
    return std::unexpected(std::move(y_arr_res.error()));
  auto const method_res = get_opt_typed<StringType>(args, "method", "pearson");
  if(!method_res)
    return std::unexpected(std::move(method_res.error()));
  auto const conf_res = get_opt_typed<NumericType>(args, "conf_level", 0.95);
  if(!conf_res)
    return std::unexpected(std::move(conf_res.error()));

  if(
    *method_res != "pearson" && *method_res != "spearman" &&
    *method_res != "kendall"
  ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "cor_test 'method' must be 'pearson', 'spearman', or 'kendall'."
    );
  }
  double const conf_level = *conf_res;
  if(conf_level <= 0.0 || conf_level >= 1.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "'conf_level' must be in (0, 1)."
    );
  }

  auto const& xv = (**x_arr_res)->get_vec();
  auto const& yv = (**y_arr_res)->get_vec();
  if(xv.size() != yv.size()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "arrays 'input' ({}) and 'y' ({}) must have the same length.",
      xv.size(),
      yv.size()
    );
  }

  std::vector<double> x_clean{};
  std::vector<double> y_clean{};
  for(auto i = 0UZ; i < xv.size(); ++i) {
    if(
      std::holds_alternative<NaType>(xv[i]) ||
      std::holds_alternative<NaType>(yv[i])
    )
      continue;
    auto const* xn = std::get_if<NumericType>(&xv[i]);
    auto const* yn = std::get_if<NumericType>(&yv[i]);
    if(!xn || !yn) {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "cor_test arrays must contain numeric values."
      );
    }
    x_clean.push_back(*xn);
    y_clean.push_back(*yn);
  }

  if(x_clean.size() < 3UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "cor_test requires at least 3 complete paired observations."
    );
  }

  auto res = std::make_shared<Dict>();
  if(*method_res == "kendall") {
    auto const kr = compute_kendall_tau_b(x_clean, y_clean);
    if(!kr.valid) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "cannot compute Kendall correlation on constant data."
      );
    }
    res->set("estimate", RuntimeValue{kr.tau_b});
    res->set("stat", RuntimeValue{kr.z_stat});
    res->set("z_stat", RuntimeValue{kr.z_stat});
    res->set("p_value", RuntimeValue{kr.p_value});
    res->set("method", RuntimeValue{StringType{"kendall"}});
    return RuntimeValue{std::move(res)};
  }

  bool const is_spearman = (*method_res == "spearman");
  double s_stat{0.0};
  if(is_spearman) {
    x_clean = compute_ranks_with_ties(x_clean).ranks;
    y_clean = compute_ranks_with_ties(y_clean).ranks;
    for(auto i = 0UZ; i < x_clean.size(); ++i) {
      double const d = x_clean[i] - y_clean[i];
      s_stat += d * d;
    }
  }

  auto const n = static_cast<double>(x_clean.size());
  double const mx = std::accumulate(x_clean.begin(), x_clean.end(), 0.0) / n;
  double const my = std::accumulate(y_clean.begin(), y_clean.end(), 0.0) / n;
  double num{0.0};
  double dx2{0.0};
  double dy2{0.0};
  for(auto i = 0UZ; i < x_clean.size(); ++i) {
    double const dx = x_clean[i] - mx;
    double const dy = y_clean[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  double const denom = std::sqrt(dx2 * dy2);
  if(denom <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "cannot compute correlation test when variance is zero."
    );
  }

  double const r = std::clamp(num / denom, -1.0, 1.0);
  double const df = n - 2.0;
  double const one_minus_r2 = std::max(0.0, 1.0 - (r * r));
  double const t_stat =
    (one_minus_r2 > 0.0)
      ? (r * std::sqrt(df / one_minus_r2))
      : std::copysign(std::numeric_limits<double>::infinity(), r);

  students_t_distribution<double, NoThrowPolicy> t_dist(df);
  errno = 0;
  double const p_val = std::isfinite(t_stat)
                         ? (2.0 * cdf(complement(t_dist, std::abs(t_stat))))
                         : 0.0;
  errno = 0;

  res->set("estimate", RuntimeValue{r});
  res->set("stat", RuntimeValue{t_stat});
  res->set("t_stat", RuntimeValue{t_stat});
  res->set("df", RuntimeValue{df});
  res->set("p_value", RuntimeValue{p_val});
  res->set("method", RuntimeValue{*method_res});

  if(is_spearman) {
    res->set("s_stat", RuntimeValue{s_stat});
  } else if(x_clean.size() >= 4UZ && std::abs(r) < 1.0) {
    normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);
    errno = 0;
    double const z_crit =
      quantile(complement(norm_dist, (1.0 - conf_level) * 0.5));
    errno = 0;
    double const z = std::atanh(r);
    double const se_z = 1.0 / std::sqrt(n - 3.0);
    res->set("conf_low", RuntimeValue{std::tanh(z - (z_crit * se_z))});
    res->set("conf_high", RuntimeValue{std::tanh(z + (z_crit * se_z))});
  }
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto wilcox_test_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const x_arr_res = get_req_typed<ArrayType>(args, "input");
  if(!x_arr_res)
    return std::unexpected(std::move(x_arr_res.error()));
  auto const mu_res = get_opt_typed<NumericType>(args, "mu", 0.0);
  if(!mu_res)
    return std::unexpected(std::move(mu_res.error()));
  auto const paired_res = get_opt_typed<BooleanType>(args, "paired", false);
  if(!paired_res)
    return std::unexpected(std::move(paired_res.error()));
  auto const correct_res = get_opt_typed<BooleanType>(args, "correct", true);
  if(!correct_res)
    return std::unexpected(std::move(correct_res.error()));

  auto extract_clean =
    [](ArrayType const& arr) -> Expected<std::vector<double>> {
    std::vector<double> out;
    for(auto const& v : arr->get_vec()) {
      if(std::holds_alternative<NaType>(v))
        continue;
      if(auto const* n = std::get_if<NumericType>(&v))
        out.push_back(*n);
      else
        return make_error(
          ErrorCode::InvalidArgumentType, "wilcox_test array must be numeric."
        );
    }
    return out;
  };

  auto x_clean_res = extract_clean(**x_arr_res);
  if(!x_clean_res)
    return std::unexpected(std::move(x_clean_res.error()));
  auto const& x = *x_clean_res;

  bool has_y{false};
  std::vector<double> y;
  if(
    auto const it = args.find("y");
    it != args.end() && !std::holds_alternative<NaType>(it->second)
  ) {
    if(auto const* y_arr = std::get_if<ArrayType>(&it->second)) {
      auto y_clean_res = extract_clean(*y_arr);
      if(!y_clean_res)
        return std::unexpected(std::move(y_clean_res.error()));
      y = std::move(*y_clean_res);
      has_y = true;
    } else {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "argument 'y' in wilcox_test must be an array."
      );
    }
  }

  double const mu = *mu_res;
  bool const correct = *correct_res;
  normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);

  // Wilcoxon Signed-Rank Test (1-sample or paired)
  if(!has_y || *paired_res) {
    std::vector<double> diffs;
    if(*paired_res) {
      if(!has_y || x.size() != y.size()) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "paired wilcox_test requires 'input' and 'y' arrays of equal length."
        );
      }
      for(auto i = 0UZ; i < x.size(); ++i) {
        double const d = (x[i] - y[i]) - mu;
        if(d != 0.0)
          diffs.push_back(d);
      }
    } else {
      for(double const v : x) {
        double const d = v - mu;
        if(d != 0.0)
          diffs.push_back(d);
      }
    }

    if(diffs.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "wilcox_test requires at least 2 non-zero differences."
      );
    }

    auto const n_r = diffs.size();
    std::vector<double> abs_diffs(n_r);
    for(auto i = 0UZ; i < n_r; ++i)
      abs_diffs[i] = std::abs(diffs[i]);

    auto const rk = compute_ranks_with_ties(abs_diffs);
    double w_plus{0.0};
    double w_minus{0.0};
    for(auto i = 0UZ; i < n_r; ++i) {
      if(diffs[i] > 0.0)
        w_plus += rk.ranks[i];
      else
        w_minus += rk.ranks[i];
    }

    auto const nd = static_cast<double>(n_r);
    double const mean_v = (nd * (nd + 1.0)) / 4.0;
    double const var_v = ((nd * (nd + 1.0) * ((2.0 * nd) + 1.0)) / 24.0) -
                         (rk.tie_sum_t3_minus_t / 48.0);
    double const diff = w_plus - mean_v;
    double const cc = (correct && diff != 0.0) ? std::copysign(0.5, diff) : 0.0;
    double const z_stat =
      (var_v > 0.0) ? ((diff - cc) / std::sqrt(var_v)) : 0.0;

    errno = 0;
    double const p_val =
      (var_v > 0.0) ? (2.0 * cdf(complement(norm_dist, std::abs(z_stat))))
                    : 1.0;
    errno = 0;

    auto res = std::make_shared<Dict>();
    res->set("v_stat", RuntimeValue{w_plus});
    res->set("w_stat", RuntimeValue{std::min(w_plus, w_minus)});
    res->set("z_stat", RuntimeValue{z_stat});
    res->set("p_value", RuntimeValue{std::min(1.0, p_val)});
    return RuntimeValue{std::move(res)};
  }

  // Mann-Whitney U / Wilcoxon Rank-Sum Test (2 independent samples)
  if(x.size() < 2UZ || y.size() < 2UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "two-sample wilcox_test requires at least 2 observations per group."
    );
  }

  auto const n1 = x.size();
  auto const n2 = y.size();
  auto const n_tot = n1 + n2;
  std::vector<double> combined;
  combined.reserve(n_tot);
  for(double const v : x)
    combined.push_back(v - mu);
  for(double const v : y)
    combined.push_back(v);

  auto const rk = compute_ranks_with_ties(combined);
  double r1{0.0};
  for(auto i = 0UZ; i < n1; ++i)
    r1 += rk.ranks[i];

  auto const n1d = static_cast<double>(n1);
  auto const n2d = static_cast<double>(n2);
  auto const nd = static_cast<double>(n_tot);
  double const u1 = r1 - ((n1d * (n1d + 1.0)) * 0.5);
  double const u2 = (n1d * n2d) - u1;
  double const mean_u = (n1d * n2d) * 0.5;
  double const var_u =
    ((n1d * n2d) / 12.0) *
    ((nd + 1.0) - (rk.tie_sum_t3_minus_t / (nd * (nd - 1.0))));
  double const diff = u1 - mean_u;
  double const cc = (correct && diff != 0.0) ? std::copysign(0.5, diff) : 0.0;
  double const z_stat = (var_u > 0.0) ? ((diff - cc) / std::sqrt(var_u)) : 0.0;

  errno = 0;
  double const p_val =
    (var_u > 0.0) ? (2.0 * cdf(complement(norm_dist, std::abs(z_stat)))) : 1.0;
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("u_stat", RuntimeValue{u1});
  res->set("u2_stat", RuntimeValue{u2});
  res->set("w_stat", RuntimeValue{r1});
  res->set("z_stat", RuntimeValue{z_stat});
  res->set("p_value", RuntimeValue{std::min(1.0, p_val)});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto kruskal_test_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto groups_res = extract_group_samples(args, "kruskal_test");
  if(!groups_res)
    return std::unexpected(std::move(groups_res.error()));
  auto const& group_samples = *groups_res;

  std::vector<double> pooled;
  for(auto const& g : group_samples)
    pooled.insert(pooled.end(), g.begin(), g.end());

  if(pooled.size() <= group_samples.size()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "not enough total observations ({}) for {} groups in kruskal_test.",
      pooled.size(),
      group_samples.size()
    );
  }

  auto const rk = compute_ranks_with_ties(pooled);
  auto const n = static_cast<double>(pooled.size());
  double sum_r2_over_ni{0.0};
  auto offset = 0UZ;
  for(auto const& g : group_samples) {
    double r_sum{0.0};
    for(auto i = 0UZ; i < g.size(); ++i)
      r_sum += rk.ranks[offset + i];
    offset += g.size();
    sum_r2_over_ni += (r_sum * r_sum) / static_cast<double>(g.size());
  }

  double const h_raw =
    ((12.0 / (n * (n + 1.0))) * sum_r2_over_ni) - (3.0 * (n + 1.0));
  double const tie_corr = 1.0 - (rk.tie_sum_t3_minus_t / ((n * n * n) - n));
  double const h_stat = (tie_corr > 0.0) ? (h_raw / tie_corr) : 0.0;
  auto const df = static_cast<double>(group_samples.size() - 1UZ);

  chi_squared_distribution<double, NoThrowPolicy> dist(df);
  errno = 0;
  double const p_val = cdf(complement(dist, std::max(0.0, h_stat)));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("h_stat", RuntimeValue{h_stat});
  res->set("df", RuntimeValue{df});
  res->set("p_value", RuntimeValue{p_val});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto friedman_test_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  Eigen::MatrixXd mat;
  if(auto const* m_ptr = std::get_if<MatrixType>(*input_res)) {
    mat = **m_ptr;
  } else if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto col_df =
      (*df_ptr)->has_collected() ? *df_ptr : (*df_ptr)->collect().value();
    std::vector<std::vector<double>> num_cols;
    for(auto const& cn : col_df->get_col_names()) {
      auto span = col_df->get_column(cn).value();
      std::vector<double> col_vals;
      bool ok{true};
      for(auto const& v : span) {
        if(auto const* n = std::get_if<NumericType>(&v))
          col_vals.push_back(*n);
        else {
          ok = false;
          break;
        }
      }
      if(ok && !col_vals.empty())
        num_cols.push_back(std::move(col_vals));
    }
    if(num_cols.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "friedman_test dataframe requires at least 2 numeric treatment columns."
      );
    }
    mat.resize(
      static_cast<Eigen::Index>(num_cols[0].size()),
      static_cast<Eigen::Index>(num_cols.size())
    );
    for(auto c = 0UZ; c < num_cols.size(); ++c)
      for(auto r = 0UZ; r < num_cols[c].size(); ++r)
        mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
          num_cols[c][r];
  } else if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    auto const& outer = (*arr_ptr)->get_vec();
    if(outer.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "friedman_test requires at least 2 treatment arrays."
      );
    }
    std::vector<std::vector<double>> cols;
    for(auto const& item : outer) {
      auto const* sub = std::get_if<ArrayType>(&item);
      if(!sub) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "friedman_test array input must be an array of treatment arrays."
        );
      }
      std::vector<double> col;
      for(auto const& v : (*sub)->get_vec()) {
        auto const* n = std::get_if<NumericType>(&v);
        if(!n) {
          return make_error(
            ErrorCode::InvalidArgumentType,
            "friedman_test treatment arrays must contain only numeric values."
          );
        }
        col.push_back(*n);
      }
      if(!cols.empty() && col.size() != cols[0].size()) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "all treatment arrays in friedman_test must have equal block length."
        );
      }
      cols.push_back(std::move(col));
    }
    mat.resize(
      static_cast<Eigen::Index>(cols[0].size()),
      static_cast<Eigen::Index>(cols.size())
    );
    for(auto c = 0UZ; c < cols.size(); ++c)
      for(auto r = 0UZ; r < cols[c].size(); ++r)
        mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
          cols[c][r];
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "friedman_test 'input' must be a matrix, dataframe, or array of arrays."
    );
  }

  auto const n_blocks = static_cast<std::size_t>(mat.rows());
  auto const k_treat = static_cast<std::size_t>(mat.cols());
  if(n_blocks < 2UZ || k_treat < 2UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "friedman_test requires at least 2 blocks (rows) and 2 treatments (cols)."
    );
  }

  std::vector<double> col_rank_sums(k_treat, 0.0);
  double total_tie_sum{0.0};
  std::vector<double> row_vals(k_treat);

  for(std::size_t i = 0UZ; i < n_blocks; ++i) {
    for(std::size_t j = 0UZ; j < k_treat; ++j)
      row_vals[j] =
        mat(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
    auto const rk = compute_ranks_with_ties(row_vals);
    total_tie_sum += rk.tie_sum_t3_minus_t;
    for(std::size_t j = 0UZ; j < k_treat; ++j)
      col_rank_sums[j] += rk.ranks[j];
  }

  auto const n = static_cast<double>(n_blocks);
  auto const k = static_cast<double>(k_treat);
  double const expected_r = (n * (k + 1.0)) * 0.5;
  double ss_r{0.0};
  for(double const r_j : col_rank_sums) {
    double const d = r_j - expected_r;
    ss_r += d * d;
  }

  double const q_raw = (12.0 / (n * k * (k + 1.0))) * ss_r;
  double const tie_corr = 1.0 - (total_tie_sum / (n * k * ((k * k) - 1.0)));
  double const q_stat = (tie_corr > 0.0) ? (q_raw / tie_corr) : 0.0;
  double const df = k - 1.0;

  chi_squared_distribution<double, NoThrowPolicy> dist(df);
  errno = 0;
  double const p_val = cdf(complement(dist, std::max(0.0, q_stat)));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("q_stat", RuntimeValue{q_stat});
  res->set("df", RuntimeValue{df});
  res->set("p_value", RuntimeValue{p_val});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto levene_test_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const center_res = get_opt_typed<StringType>(args, "center", "median");
  if(!center_res)
    return std::unexpected(std::move(center_res.error()));
  if(
    *center_res != "median" && *center_res != "mean" && *center_res != "trimmed"
  ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "levene_test 'center' must be 'median', 'mean', or 'trimmed'."
    );
  }

  auto groups_res = extract_group_samples(args, "levene_test");
  if(!groups_res)
    return std::unexpected(std::move(groups_res.error()));
  auto const& group_samples = *groups_res;

  auto total_n = 0UZ;
  for(auto const& g : group_samples)
    total_n += g.size();
  if(total_n <= group_samples.size()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "not enough total observations ({}) for {} groups in levene_test.",
      total_n,
      group_samples.size()
    );
  }

  std::vector<std::vector<double>> z_groups;
  z_groups.reserve(group_samples.size());
  double grand_z_sum{0.0};

  for(auto const& g : group_samples) {
    double center_val{0.0};
    if(*center_res == "mean") {
      center_val = std::accumulate(g.begin(), g.end(), 0.0) /
                   static_cast<double>(g.size());
    } else if(*center_res == "median") {
      std::vector<double> sorted = g;
      std::ranges::sort(sorted);
      auto const m = sorted.size();
      center_val = (m % 2UZ == 1UZ)
                     ? sorted[m / 2UZ]
                     : (0.5 * (sorted[(m / 2UZ) - 1UZ] + sorted[m / 2UZ]));
    } else {
      std::vector<double> sorted = g;
      std::ranges::sort(sorted);
      auto const m = sorted.size();
      auto const cut =
        static_cast<std::size_t>(std::floor(0.1 * static_cast<double>(m)));
      auto const rem = m - (2UZ * cut);
      center_val = std::accumulate(
                     sorted.begin() + static_cast<std::ptrdiff_t>(cut),
                     sorted.end() - static_cast<std::ptrdiff_t>(cut),
                     0.0
                   ) /
                   static_cast<double>(rem);
    }

    std::vector<double> zg(g.size());
    for(auto i = 0UZ; i < g.size(); ++i) {
      zg[i] = std::abs(g[i] - center_val);
      grand_z_sum += zg[i];
    }
    z_groups.push_back(std::move(zg));
  }

  double const grand_mean = grand_z_sum / static_cast<double>(total_n);
  double ss_between{0.0};
  double ss_within{0.0};
  for(auto const& zg : z_groups) {
    auto const gn = static_cast<double>(zg.size());
    double const gm = std::accumulate(zg.begin(), zg.end(), 0.0) / gn;
    ss_between += gn * (gm - grand_mean) * (gm - grand_mean);
    for(double const z : zg)
      ss_within += (z - gm) * (z - gm);
  }

  auto const df_between = static_cast<double>(z_groups.size() - 1UZ);
  auto const df_within = static_cast<double>(total_n - z_groups.size());
  double const ms_between = ss_between / df_between;
  double const ms_within = ss_within / df_within;
  double const f_stat = (ms_within > 0.0) ? (ms_between / ms_within) : 0.0;

  fisher_f_distribution<double, NoThrowPolicy> f_dist(df_between, df_within);
  errno = 0;
  double const p_val = cdf(complement(f_dist, f_stat));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("f_stat", RuntimeValue{f_stat});
  res->set("df_between", RuntimeValue{df_between});
  res->set("df_within", RuntimeValue{df_within});
  res->set("p_value", RuntimeValue{p_val});
  res->set("homoscedastic", RuntimeValue{BooleanType{p_val >= 0.05}});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto ks_test_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const x_arr_res = get_req_typed<ArrayType>(args, "input");
  if(!x_arr_res)
    return std::unexpected(std::move(x_arr_res.error()));

  auto extract_clean =
    [](ArrayType const& arr) -> Expected<std::vector<double>> {
    std::vector<double> out;
    for(auto const& v : arr->get_vec()) {
      if(std::holds_alternative<NaType>(v))
        continue;
      if(auto const* n = std::get_if<NumericType>(&v))
        out.push_back(*n);
      else
        return make_error(
          ErrorCode::InvalidArgumentType, "ks_test array must be numeric."
        );
    }
    return out;
  };

  auto x_res = extract_clean(**x_arr_res);
  if(!x_res)
    return std::unexpected(std::move(x_res.error()));
  std::vector<double> x = std::move(*x_res);
  if(x.size() < 2UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "ks_test requires at least 2 valid observations."
    );
  }
  std::ranges::sort(x);

  // Two-sample Smirnov test if 'y' is provided
  if(
    auto const it = args.find("y");
    it != args.end() && !std::holds_alternative<NaType>(it->second)
  ) {
    auto const* y_arr = std::get_if<ArrayType>(&it->second);
    if(!y_arr) {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "argument 'y' in ks_test must be an array."
      );
    }
    auto y_res = extract_clean(*y_arr);
    if(!y_res)
      return std::unexpected(std::move(y_res.error()));
    std::vector<double> y = std::move(*y_res);
    if(y.size() < 2UZ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "two-sample ks_test requires at least 2 observations in 'y'."
      );
    }
    std::ranges::sort(y);

    auto const n1 = static_cast<double>(x.size());
    auto const n2 = static_cast<double>(y.size());
    double d_max{0.0};

    for(double const v : x) {
      double const f1 =
        static_cast<double>(std::ranges::upper_bound(x, v) - x.begin()) / n1;
      double const f2 =
        static_cast<double>(std::ranges::upper_bound(y, v) - y.begin()) / n2;
      d_max = std::max(d_max, std::abs(f1 - f2));
    }
    for(double const v : y) {
      double const f1 =
        static_cast<double>(std::ranges::upper_bound(x, v) - x.begin()) / n1;
      double const f2 =
        static_cast<double>(std::ranges::upper_bound(y, v) - y.begin()) / n2;
      d_max = std::max(d_max, std::abs(f1 - f2));
    }

    double const n_eff = (n1 * n2) / (n1 + n2);
    kolmogorov_smirnov_distribution<double, NoThrowPolicy> ks_dist(n_eff);
    errno = 0;
    double const p_val =
      (d_max > 0.0) ? std::clamp(cdf(complement(ks_dist, d_max)), 0.0, 1.0)
                    : 1.0;
    errno = 0;

    auto res = std::make_shared<Dict>();
    res->set("d_stat", RuntimeValue{d_max});
    res->set("p_value", RuntimeValue{p_val});
    return RuntimeValue{std::move(res)};
  }

  // One-sample Kolmogorov-Smirnov test against Normal(mean, sd)
  auto const mean_res = get_opt_typed<NumericType>(args, "mean", 0.0);
  if(!mean_res)
    return std::unexpected(std::move(mean_res.error()));
  auto const sd_res = get_opt_typed<NumericType>(args, "sd", 1.0);
  if(!sd_res)
    return std::unexpected(std::move(sd_res.error()));
  if(*sd_res <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue, "ks_test 'sd' must be positive."
    );
  }

  normal_distribution<double, NoThrowPolicy> norm_dist(*mean_res, *sd_res);
  auto const n = static_cast<double>(x.size());
  double d_max{0.0};
  errno = 0;
  for(auto i = 0UZ; i < x.size(); ++i) {
    auto const fn_hi = static_cast<double>(i + 1UZ) / n;
    auto const fn_lo = static_cast<double>(i) / n;
    double const f0 = cdf(norm_dist, x[i]);
    d_max = std::max({d_max, std::abs(fn_hi - f0), std::abs(f0 - fn_lo)});
  }
  kolmogorov_smirnov_distribution<double, NoThrowPolicy> ks_dist(n);
  double const p_val =
    (d_max > 0.0) ? std::clamp(cdf(complement(ks_dist, d_max)), 0.0, 1.0) : 1.0;
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("d_stat", RuntimeValue{d_max});
  res->set("p_value", RuntimeValue{p_val});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto runs_test_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.size() < 4UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "runs_test requires at least 4 valid numeric observations."
    );
  }

  auto const& vec = ext->values;
  double threshold{0.0};
  if(
    auto const it = args.find("threshold");
    it != args.end() && !std::holds_alternative<NaType>(it->second)
  ) {
    auto const* tn = std::get_if<NumericType>(&it->second);
    if(!tn) {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "runs_test 'threshold' must be numeric or NA."
      );
    }
    threshold = *tn;
  } else {
    std::vector<double> sorted = vec;
    std::ranges::sort(sorted);
    auto const m = sorted.size();
    threshold = (m % 2UZ == 1UZ)
                  ? sorted[m / 2UZ]
                  : (0.5 * (sorted[(m / 2UZ) - 1UZ] + sorted[m / 2UZ]));
  }

  std::size_t n_above{0UZ};
  std::size_t n_below{0UZ};
  std::size_t runs{0UZ};
  int last_sign{0};

  for(double const v : vec) {
    if(v == threshold)
      continue;
    int const sign = (v > threshold) ? 1 : -1;
    if(sign > 0)
      ++n_above;
    else
      ++n_below;
    if(sign != last_sign) {
      ++runs;
      last_sign = sign;
    }
  }

  if(n_above == 0UZ || n_below == 0UZ || (n_above + n_below) < 2UZ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "runs_test requires observations both strictly above and below threshold."
    );
  }

  auto const na = static_cast<double>(n_above);
  auto const nb = static_cast<double>(n_below);
  double const n = na + nb;
  auto const r = static_cast<double>(runs);
  double const expected_r = 1.0 + ((2.0 * na * nb) / n);
  double const var_r =
    (2.0 * na * nb * ((2.0 * na * nb) - n)) / (n * n * (n - 1.0));
  double const z_stat =
    (var_r > 0.0) ? ((r - expected_r) / std::sqrt(var_r)) : 0.0;

  normal_distribution<double, NoThrowPolicy> norm_dist(0.0, 1.0);
  errno = 0;
  double const p_val =
    (var_r > 0.0) ? (2.0 * cdf(complement(norm_dist, std::abs(z_stat)))) : 1.0;
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("z_stat", RuntimeValue{z_stat});
  res->set("p_value", RuntimeValue{std::min(1.0, p_val)});
  res->set("runs", RuntimeValue{r});
  res->set("expected_runs", RuntimeValue{expected_r});
  res->set("n_above", RuntimeValue{na});
  res->set("n_below", RuntimeValue{nb});
  res->set("threshold", RuntimeValue{threshold});
  res->set("is_random", RuntimeValue{BooleanType{p_val >= 0.05}});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto ljung_box_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto ext = get_numeric_array(args);
  if(!ext)
    return std::unexpected(std::move(ext.error()));
  if(ext->poisoned_by_na || ext->values.size() < 3UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "ljung_box requires at least 3 valid numeric observations."
    );
  }

  auto const lags_res = get_opt_typed<NumericType>(args, "lags", -1.0);
  if(!lags_res)
    return std::unexpected(std::move(lags_res.error()));
  auto const dof_res = get_opt_typed<NumericType>(args, "fit_dof", 0.0);
  if(!dof_res)
    return std::unexpected(std::move(dof_res.error()));

  auto const& v = ext->values;
  auto const n_sz = v.size();
  auto const n = static_cast<double>(n_sz);

  std::size_t lags{1UZ};
  if(*lags_res <= 0.0) {
    lags = std::max(1UZ, static_cast<std::size_t>(std::ceil(std::log(n))));
  } else {
    lags = static_cast<std::size_t>(*lags_res);
  }

  if(lags == 0UZ || lags >= n_sz) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "ljung_box 'lags' ({}) must be in [1, n-1 ({})].",
      lags,
      n_sz - 1UZ
    );
  }

  double const fit_dof = *dof_res;
  auto const df = static_cast<double>(lags) - fit_dof;
  if(df <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "ljung_box degrees of freedom (lags - fit_dof = {}) must be positive.",
      df
    );
  }

  double const mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
  std::vector<double> u(n_sz);
  double c0{0.0};
  for(auto i = 0UZ; i < n_sz; ++i) {
    u[i] = v[i] - mean;
    c0 += u[i] * u[i];
  }
  if(c0 <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "ljung_box requires non-zero series variance."
    );
  }

  double q_sum{0.0};
  for(std::size_t k = 1UZ; k <= lags; ++k) {
    double ck{0.0};
    for(std::size_t t = k; t < n_sz; ++t)
      ck += u[t] * u[t - k];
    double const rk = ck / c0;
    q_sum += (rk * rk) / (n - static_cast<double>(k));
  }
  double const q_stat = n * (n + 2.0) * q_sum;

  chi_squared_distribution<double, NoThrowPolicy> dist(df);
  errno = 0;
  double const p_val = cdf(complement(dist, std::max(0.0, q_stat)));
  errno = 0;

  auto res = std::make_shared<Dict>();
  res->set("q_stat", RuntimeValue{q_stat});
  res->set("df", RuntimeValue{df});
  res->set("lags", RuntimeValue{static_cast<double>(lags)});
  res->set("p_value", RuntimeValue{p_val});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto confusion_matrix_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto pairs = extract_metric_pairs(args);
  if(!pairs)
    return std::unexpected(std::move(pairs.error()));
  auto const thresh_res = get_opt_typed<NumericType>(args, "threshold", 0.5);
  if(!thresh_res)
    return std::unexpected(std::move(thresh_res.error()));

  auto const& [y_true, y_pred] = *pairs;
  double const threshold = *thresh_res;

  double tp{0.0};
  double tn{0.0};
  double fp{0.0};
  double fn{0.0};
  for(auto i = 0UZ; i < y_true.size(); ++i) {
    bool const act = y_true[i] >= 0.5;
    bool const prd = y_pred[i] >= threshold;
    if(act && prd)
      tp += 1.0;
    else if(!act && !prd)
      tn += 1.0;
    else if(!act && prd)
      fp += 1.0;
    else
      fn += 1.0;
  }

  double const total = tp + tn + fp + fn;
  double const acc = (total > 0.0) ? ((tp + tn) / total) : 0.0;
  double const prec = ((tp + fp) > 0.0) ? (tp / (tp + fp)) : 0.0;
  double const rec = ((tp + fn) > 0.0) ? (tp / (tp + fn)) : 0.0;
  double const spec = ((tn + fp) > 0.0) ? (tn / (tn + fp)) : 0.0;
  double const f1 =
    ((prec + rec) > 0.0) ? ((2.0 * prec * rec) / (prec + rec)) : 0.0;

  auto cm = std::make_shared<Eigen::MatrixXd>(2, 2);
  (*cm)(0, 0) = tn;
  (*cm)(0, 1) = fp;
  (*cm)(1, 0) = fn;
  (*cm)(1, 1) = tp;

  auto res = std::make_shared<Dict>();
  res->set("matrix", RuntimeValue{std::move(cm)});
  res->set("tp", RuntimeValue{tp});
  res->set("tn", RuntimeValue{tn});
  res->set("fp", RuntimeValue{fp});
  res->set("fn", RuntimeValue{fn});
  res->set("accuracy", RuntimeValue{acc});
  res->set("precision", RuntimeValue{prec});
  res->set("recall", RuntimeValue{rec});
  res->set("specificity", RuntimeValue{spec});
  res->set("f1_score", RuntimeValue{f1});
  return RuntimeValue{std::move(res)};
}

[[nodiscard]] auto accuracy_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return confusion_matrix_fn(args).transform([](RuntimeValue const& v) {
    return std::get<DictType>(v)->get("accuracy");
  });
}

[[nodiscard]] auto precision_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return confusion_matrix_fn(args).transform([](RuntimeValue const& v) {
    return std::get<DictType>(v)->get("precision");
  });
}

[[nodiscard]] auto recall_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return confusion_matrix_fn(args).transform([](RuntimeValue const& v) {
    return std::get<DictType>(v)->get("recall");
  });
}

[[nodiscard]] auto f1_score_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  return confusion_matrix_fn(args).transform([](RuntimeValue const& v) {
    return std::get<DictType>(v)->get("f1_score");
  });
}

[[nodiscard]] auto roc_auc_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto pairs = extract_metric_pairs(args);
  if(!pairs)
    return std::unexpected(std::move(pairs.error()));
  auto const& [y_true, y_pred] = *pairs;

  auto const rk = compute_ranks_with_ties(y_pred);
  double r_pos{0.0};
  std::size_t n_pos{0UZ};
  std::size_t n_neg{0UZ};

  for(auto i = 0UZ; i < y_true.size(); ++i) {
    if(y_true[i] >= 0.5) {
      r_pos += rk.ranks[i];
      ++n_pos;
    } else {
      ++n_neg;
    }
  }

  if(n_pos == 0UZ || n_neg == 0UZ) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "roc_auc requires both positive (>= 0.5) and negative (< 0.5) actual "
      "classes."
    );
  }

  auto const np = static_cast<double>(n_pos);
  auto const nn = static_cast<double>(n_neg);
  double const u_pos = r_pos - ((np * (np + 1.0)) * 0.5);
  double const auc = std::clamp(u_pos / (np * nn), 0.0, 1.0);
  return RuntimeValue{auc};
}

[[nodiscard]] auto durbin_watson_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));

  std::vector<double> resid{};
  if(auto const* dict_ptr = std::get_if<DictType>(*input_res)) {
    auto const res_val = (*dict_ptr)->get("residuals");
    if(auto const* res_mat = std::get_if<MatrixType>(&res_val)) {
      auto const& m = **res_mat;
      resid.reserve(static_cast<std::size_t>(m.size()));
      for(Eigen::Index i = 0; i < m.size(); ++i)
        resid.push_back(m(i));
    } else {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "durbin_watson model dict must contain a 'residuals' matrix."
      );
    }
  } else if(auto const* mat_ptr = std::get_if<MatrixType>(*input_res)) {
    auto const& m = **mat_ptr;
    resid.reserve(static_cast<std::size_t>(m.size()));
    for(Eigen::Index i = 0; i < m.size(); ++i)
      resid.push_back(m(i));
  } else if(auto const* arr_ptr = std::get_if<ArrayType>(*input_res)) {
    for(auto const& v : (*arr_ptr)->get_vec()) {
      if(std::holds_alternative<NaType>(v))
        continue;
      if(auto const* n = std::get_if<NumericType>(&v))
        resid.push_back(*n);
      else
        return make_error(
          ErrorCode::InvalidArgumentType,
          "durbin_watson array must contain numeric values."
        );
    }
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "durbin_watson 'input' must be a model dict, matrix, or array."
    );
  }

  if(resid.size() < 2UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "durbin_watson requires at least 2 residual observations."
    );
  }

  double diff_sq{0.0};
  double sum_sq{resid[0] * resid[0]};
  for(auto i = 1UZ; i < resid.size(); ++i) {
    double const d = resid[i] - resid[i - 1UZ];
    diff_sq += d * d;
    sum_sq += resid[i] * resid[i];
  }

  if(sum_sq <= 0.0)
    return RuntimeValue{0.0};
  return Expected<RuntimeValue>{RuntimeValue{diff_sq / sum_sq}}.transform(
    [](RuntimeValue v) { return v; }
  );
}
} // namespace state::builtins::stats