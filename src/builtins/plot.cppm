// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:plot;

import std;
import state;

using namespace state::runtime_value;
using namespace state::data_structs;

namespace state::builtins::plot {
namespace {
[[nodiscard]] auto xml_escape(std::string_view sv) -> std::string {
  std::string out;
  out.reserve(sv.size());
  for(char const c : sv) {
    switch(c) {
      case '&':
        out += "&amp;";
        break;
      case '<':
        out += "&lt;";
        break;
      case '>':
        out += "&gt;";
        break;
      case '"':
        out += "&quot;";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  return out;
}

[[nodiscard]] auto extract_clean_nums(
  ArgsMap const& args,
  std::string_view primary_key,
  std::string_view fallback_key = "",
  std::source_location const& loc = std::source_location::current()
) -> Expected<std::vector<double>> {
  auto const key =
    args.contains(primary_key)
      ? primary_key
      : (!fallback_key.empty() && args.contains(fallback_key) ? fallback_key
                                                              : primary_key);
  auto const arr_res = get_req_typed<ArrayType>(args, key, loc);
  if(!arr_res)
    return std::unexpected(std::move(arr_res.error()));

  std::vector<double> nums;
  auto const& vec = (**arr_res)->get_vec();
  nums.reserve(vec.size());
  for(auto const& v : vec) {
    if(std::holds_alternative<NaType>(v))
      continue;
    if(auto const* n = std::get_if<NumericType>(&v))
      nums.push_back(*n);
    else
      return make_error(
        loc,
        ErrorCode::InvalidArgumentType,
        "array '{}' must contain numeric values for plotting.",
        key
      );
  }
  if(nums.empty()) {
    return make_error(
      loc,
      ErrorCode::InvalidArgumentValue,
      "array '{}' has no valid numeric observations to plot.",
      key
    );
  }
  return nums;
}

[[nodiscard]] auto write_svg_file(
  std::string const& filepath, std::string_view svg_content
) -> Expected<void> {
  if(filepath.empty())
    return {};
  std::ofstream ofs(filepath, std::ios::out | std::ios::trunc);
  if(!ofs.is_open()) {
    return make_error(
      ErrorCode::IoError, "failed to open SVG file '{}' for writing.", filepath
    );
  }
  ofs.write(
    svg_content.data(), static_cast<std::streamsize>(svg_content.size())
  );
  if(!ofs.good()) {
    return make_error(
      ErrorCode::IoError,
      "error occurred while writing SVG file '{}'.",
      filepath
    );
  }
  return {};
}

[[nodiscard]] auto sorted_q(std::span<double const> s, double p) noexcept
  -> double {
  if(s.empty())
    return 0.0;
  if(s.size() == 1UZ || p <= 0.0)
    return s.front();
  if(p >= 1.0)
    return s.back();
  double const pos = p * static_cast<double>(s.size() - 1UZ);
  auto const lo = static_cast<std::size_t>(std::floor(pos));
  auto const hi = static_cast<std::size_t>(std::ceil(pos));
  double const w = pos - static_cast<double>(lo);
  return (s[lo] * (1.0 - w)) + (s[hi] * w);
}
} // namespace
} // namespace state::builtins::plot

export namespace state::builtins::plot {
[[nodiscard]] auto plot_hist_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto nums_res = extract_clean_nums(args, "input");
  if(!nums_res)
    return std::unexpected(std::move(nums_res.error()));
  auto const& nums = *nums_res;

  auto const bins_res = get_opt_typed<NumericType>(args, "bins", 10.0);
  if(!bins_res)
    return std::unexpected(std::move(bins_res.error()));
  auto const title_res = get_opt_typed<StringType>(args, "title", "Histogram");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));

  auto const n_bins =
    static_cast<std::size_t>(std::clamp(*bins_res, 2.0, 100.0));
  auto const [min_it, max_it] = std::ranges::minmax_element(nums);
  double min_v = *min_it;
  double max_v = *max_it;
  if(min_v == max_v) {
    min_v -= 0.5;
    max_v += 0.5;
  }

  double const bin_w = (max_v - min_v) / static_cast<double>(n_bins);
  std::vector<std::size_t> counts(n_bins, 0UZ);
  for(double const x : nums) {
    auto idx = static_cast<std::size_t>((x - min_v) / bin_w);
    if(idx >= n_bins)
      idx = n_bins - 1UZ;
    counts[idx]++;
  }

  auto const max_cnt = *std::ranges::max_element(counts);
  constexpr auto bar_max_w = 36UZ;

  std::println("\n{} (n={})", *title_res, nums.size());
  for(auto i = 0UZ; i < n_bins; ++i) {
    double const b_lo = min_v + (static_cast<double>(i) * bin_w);
    double const b_hi = b_lo + bin_w;
    auto const len =
      max_cnt > 0UZ
        ? static_cast<std::size_t>(std::round(
            (static_cast<double>(counts[i]) / static_cast<double>(max_cnt)) *
            static_cast<double>(bar_max_w)
          ))
        : 0UZ;
    std::string bar;
    for(auto k = 0UZ; k < len; ++k)
      bar += "█";
    std::println(
      "  [{:>7.2f}, {:>7.2f}) │ {:<36} ({})", b_lo, b_hi, bar, counts[i]
    );
  }
  std::println("");

  if(!file_res->empty()) {
    constexpr double W = 800.0;
    constexpr double H = 500.0;
    constexpr double pad_l = 70.0;
    constexpr double pad_r = 40.0;
    constexpr double pad_t = 60.0;
    constexpr double pad_b = 60.0;
    constexpr double plot_w = W - pad_l - pad_r;
    constexpr double plot_h = H - pad_t - pad_b;
    double const svg_bar_w = plot_w / static_cast<double>(n_bins);

    std::string svg;
    svg.reserve(4096);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"36\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"18\" font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      xml_escape(*title_res)
    );

    for(int g = 0; g <= 4; ++g) {
      double const frac = static_cast<double>(g) / 4.0;
      double const y = (pad_t + plot_h) - (frac * plot_h);
      double const val = frac * static_cast<double>(max_cnt);
      std::format_to(
        out,
        "  <line x1=\"{}\" y1=\"{:.1f}\" x2=\"{}\" y2=\"{:.1f}\" "
        "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
        "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"monospace\" font-size=\"11\" "
        "fill=\"#64748b\">{:.0f}</text>\n",
        pad_l,
        y,
        W - pad_r,
        y,
        pad_l - 8.0,
        y + 4.0,
        val
      );
    }

    for(auto i = 0UZ; i < n_bins; ++i) {
      double const ratio =
        max_cnt > 0UZ
          ? (static_cast<double>(counts[i]) / static_cast<double>(max_cnt))
          : 0.0;
      double const bh = ratio * plot_h;
      double const bx = pad_l + (static_cast<double>(i) * svg_bar_w);
      double const by = (pad_t + plot_h) - bh;
      double const b_lo = min_v + (static_cast<double>(i) * bin_w);
      std::format_to(
        out,
        "  <rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"{:.1f}\" "
        "fill=\"#ff3b30\" fill-opacity=\"0.85\" stroke=\"#111111\" "
        "stroke-width=\"1\" rx=\"2\">\n"
        "    <title>[{:.2f}, {:.2f}): {}</title>\n"
        "  </rect>\n"
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
        "font-family=\"monospace\" font-size=\"10\" "
        "fill=\"#475569\">{:.1f}</text>\n",
        bx + 2.0,
        by,
        std::max(1.0, svg_bar_w - 4.0),
        bh,
        b_lo,
        b_lo + bin_w,
        counts[i],
        bx + (svg_bar_w * 0.5),
        pad_t + plot_h + 18.0,
        b_lo
      );
    }

    std::format_to(
      out,
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "</svg>\n",
      pad_l,
      pad_t,
      pad_l,
      pad_t + plot_h,
      pad_l,
      pad_t + plot_h,
      W - pad_r,
      pad_t + plot_h
    );

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

[[nodiscard]] auto plot_scatter_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto x_res = extract_clean_nums(args, "x", "input");
  if(!x_res)
    return std::unexpected(std::move(x_res.error()));
  auto y_res = extract_clean_nums(args, "y");
  if(!y_res)
    return std::unexpected(std::move(y_res.error()));

  auto const& xv = *x_res;
  auto const& yv = *y_res;
  if(xv.size() != yv.size()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "scatter plot 'x' ({}) and 'y' ({}) must have identical lengths.",
      xv.size(),
      yv.size()
    );
  }

  auto const title_res =
    get_opt_typed<StringType>(args, "title", "Scatter Plot");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const xlab_res = get_opt_typed<StringType>(args, "xlabel", "X");
  if(!xlab_res)
    return std::unexpected(std::move(xlab_res.error()));
  auto const ylab_res = get_opt_typed<StringType>(args, "ylabel", "Y");
  if(!ylab_res)
    return std::unexpected(std::move(ylab_res.error()));
  auto const trend_res = get_opt_typed<BooleanType>(args, "trendline", true);
  if(!trend_res)
    return std::unexpected(std::move(trend_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));

  auto const [xmin_it, xmax_it] = std::ranges::minmax_element(xv);
  auto const [ymin_it, ymax_it] = std::ranges::minmax_element(yv);
  double x_min = *xmin_it;
  double x_max = *xmax_it;
  double y_min = *ymin_it;
  double y_max = *ymax_it;
  if(x_min == x_max) {
    x_min -= 1.0;
    x_max += 1.0;
  }
  if(y_min == y_max) {
    y_min -= 1.0;
    y_max += 1.0;
  }

  auto const n_d = static_cast<double>(xv.size());
  double const mx = std::accumulate(xv.begin(), xv.end(), 0.0) / n_d;
  double const my = std::accumulate(yv.begin(), yv.end(), 0.0) / n_d;
  double sxy = 0.0;
  double sxx = 0.0;
  double syy = 0.0;
  for(auto i = 0UZ; i < xv.size(); ++i) {
    double const dx = xv[i] - mx;
    double const dy = yv[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  double const b1 = (sxx > 0.0) ? (sxy / sxx) : 0.0;
  double const b0 = my - (b1 * mx);
  double const r2 =
    (sxx > 0.0 && syy > 0.0) ? ((sxy * sxy) / (sxx * syy)) : 0.0;

  constexpr auto GW = 52UZ;
  constexpr auto GH = 15UZ;
  std::vector<std::string> grid(GH, std::string(GW, ' '));

  if(*trend_res && sxx > 0.0) {
    for(auto c = 0UZ; c < GW; ++c) {
      double const x_val =
        x_min + ((static_cast<double>(c) / static_cast<double>(GW - 1UZ)) *
                 (x_max - x_min));
      double const y_hat = b0 + (b1 * x_val);
      double const norm_y = (y_hat - y_min) / (y_max - y_min);
      if(norm_y >= 0.0 && norm_y <= 1.0) {
        auto const r =
          (GH - 1UZ) - static_cast<std::size_t>(
                         std::round(norm_y * static_cast<double>(GH - 1UZ))
                       );
        grid[r][c] = '.';
      }
    }
  }

  for(auto i = 0UZ; i < xv.size(); ++i) {
    auto const c = static_cast<std::size_t>(std::round(
      ((xv[i] - x_min) / (x_max - x_min)) * static_cast<double>(GW - 1UZ)
    ));
    auto const r =
      (GH - 1UZ) -
      static_cast<std::size_t>(std::round(
        ((yv[i] - y_min) / (y_max - y_min)) * static_cast<double>(GH - 1UZ)
      ));
    grid[std::min(r, GH - 1UZ)][std::min(c, GW - 1UZ)] = '*';
  }

  std::println("\n{} ({} vs {})", *title_res, *xlab_res, *ylab_res);
  for(auto r = 0UZ; r < GH; ++r) {
    double const y_tick =
      y_max - ((static_cast<double>(r) / static_cast<double>(GH - 1UZ)) *
               (y_max - y_min));
    if(r == 0UZ || r == GH / 2UZ || r == GH - 1UZ)
      std::println("  {:>8.2f} ┤{}", y_tick, grid[r]);
    else
      std::println("           │{}", grid[r]);
  }
  std::println("           └{:─<{}}┘", "", GW);
  std::println("            {:<10.2f}{:>{}.2f}\n", x_min, x_max, GW - 10UZ);

  if(!file_res->empty()) {
    constexpr double W = 800.0;
    constexpr double H = 500.0;
    constexpr double pad_l = 75.0;
    constexpr double pad_r = 40.0;
    constexpr double pad_t = 60.0;
    constexpr double pad_b = 65.0;
    constexpr double plot_w = W - pad_l - pad_r;
    constexpr double plot_h = H - pad_t - pad_b;

    auto map_x = [&](double x) {
      return pad_l + (((x - x_min) / (x_max - x_min)) * plot_w);
    };
    auto map_y = [&](double y) {
      return (pad_t + plot_h) - (((y - y_min) / (y_max - y_min)) * plot_h);
    };

    std::string svg;
    svg.reserve(4096);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"34\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"18\" font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      xml_escape(*title_res)
    );

    for(int g = 0; g <= 4; ++g) {
      double const frac = static_cast<double>(g) / 4.0;
      double const gy = (pad_t + plot_h) - (frac * plot_h);
      double const gx = pad_l + (frac * plot_w);
      double const y_val = y_min + (frac * (y_max - y_min));
      double const x_val = x_min + (frac * (x_max - x_min));
      std::format_to(
        out,
        "  <line x1=\"{}\" y1=\"{:.1f}\" x2=\"{}\" y2=\"{:.1f}\" "
        "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
        "  <line x1=\"{:.1f}\" y1=\"{}\" x2=\"{:.1f}\" y2=\"{}\" "
        "stroke=\"#f1f5f9\"/>\n"
        "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"monospace\" font-size=\"11\" "
        "fill=\"#64748b\">{:.2f}</text>\n"
        "  <text x=\"{:.1f}\" y=\"{}\" text-anchor=\"middle\" "
        "font-family=\"monospace\" font-size=\"11\" "
        "fill=\"#64748b\">{:.2f}</text>\n",
        pad_l,
        gy,
        W - pad_r,
        gy,
        gx,
        pad_t,
        gx,
        pad_t + plot_h,
        pad_l - 8.0,
        gy + 4.0,
        y_val,
        gx,
        pad_t + plot_h + 20.0,
        x_val
      );
    }

    if(*trend_res && sxx > 0.0) {
      double const y1 = b0 + (b1 * x_min);
      double const y2 = b0 + (b1 * x_max);
      std::format_to(
        out,
        "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
        "stroke=\"#ff3b30\" stroke-width=\"2.5\" stroke-dasharray=\"6,4\"/>\n"
        "  <text x=\"{}\" y=\"{}\" text-anchor=\"end\" "
        "font-family=\"monospace\" font-size=\"12\" fill=\"#ff3b30\">OLS: y = "
        "{:.2f} + {:.2f}x (R²={:.3f})</text>\n",
        map_x(x_min),
        map_y(y1),
        map_x(x_max),
        map_y(y2),
        W - pad_r - 6.0,
        pad_t + 18.0,
        b0,
        b1,
        r2
      );
    }

    for(auto i = 0UZ; i < xv.size(); ++i) {
      std::format_to(
        out,
        "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"5\" fill=\"#111111\" "
        "stroke=\"#ffffff\" stroke-width=\"1.5\">\n"
        "    <title>({:.3f}, {:.3f})</title>\n"
        "  </circle>\n",
        map_x(xv[i]),
        map_y(yv[i]),
        xv[i],
        yv[i]
      );
    }

    std::format_to(
      out,
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n"
      "  <text x=\"22\" y=\"{}\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\" "
      "fill=\"#111111\" transform=\"rotate(-90 22 {})\">{}</text>\n"
      "</svg>\n",
      pad_l,
      pad_t,
      pad_l,
      pad_t + plot_h,
      pad_l,
      pad_t + plot_h,
      W - pad_r,
      pad_t + plot_h,
      pad_l + (plot_w * 0.5),
      H - 14.0,
      xml_escape(*xlab_res),
      pad_t + (plot_h * 0.5),
      pad_t + (plot_h * 0.5),
      xml_escape(*ylab_res)
    );

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

[[nodiscard]] auto plot_line_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto y_res = extract_clean_nums(args, "y", "input");
  if(!y_res)
    return std::unexpected(std::move(y_res.error()));
  auto const& yv = *y_res;

  std::vector<double> xv;
  if(
    auto const it = args.find("x");
    it != args.end() && !std::holds_alternative<NaType>(it->second)
  ) {
    auto x_res = extract_clean_nums(args, "x");
    if(!x_res)
      return std::unexpected(std::move(x_res.error()));
    xv = std::move(*x_res);
    if(xv.size() != yv.size()) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "plot_line 'x' ({}) and 'y' ({}) lengths must match.",
        xv.size(),
        yv.size()
      );
    }
  } else {
    xv.resize(yv.size());
    for(auto i = 0UZ; i < yv.size(); ++i)
      xv[i] = static_cast<double>(i);
  }

  auto const title_res = get_opt_typed<StringType>(args, "title", "Line Plot");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const xlab_res = get_opt_typed<StringType>(args, "xlabel", "Index");
  if(!xlab_res)
    return std::unexpected(std::move(xlab_res.error()));
  auto const ylab_res = get_opt_typed<StringType>(args, "ylabel", "Value");
  if(!ylab_res)
    return std::unexpected(std::move(ylab_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));

  auto const [xmin_it, xmax_it] = std::ranges::minmax_element(xv);
  auto const [ymin_it, ymax_it] = std::ranges::minmax_element(yv);
  double x_min = *xmin_it;
  double x_max = *xmax_it;
  double y_min = *ymin_it;
  double y_max = *ymax_it;
  if(x_min == x_max) {
    x_min -= 1.0;
    x_max += 1.0;
  }
  if(y_min == y_max) {
    y_min -= 1.0;
    y_max += 1.0;
  }

  constexpr auto GW = 52UZ;
  constexpr auto GH = 12UZ;
  std::vector<std::string> grid(GH, std::string(GW, ' '));

  for(auto i = 0UZ; i < xv.size(); ++i) {
    auto const c = static_cast<std::size_t>(std::round(
      ((xv[i] - x_min) / (x_max - x_min)) * static_cast<double>(GW - 1UZ)
    ));
    auto const r =
      (GH - 1UZ) -
      static_cast<std::size_t>(std::round(
        ((yv[i] - y_min) / (y_max - y_min)) * static_cast<double>(GH - 1UZ)
      ));
    grid[std::min(r, GH - 1UZ)][std::min(c, GW - 1UZ)] = 'o';
  }

  std::println("\n{}", *title_res);
  for(auto r = 0UZ; r < GH; ++r) {
    double const y_tick =
      y_max - ((static_cast<double>(r) / static_cast<double>(GH - 1UZ)) *
               (y_max - y_min));
    if(r == 0UZ || r == GH - 1UZ)
      std::println("  {:>8.2f} ┤{}", y_tick, grid[r]);
    else
      std::println("           │{}", grid[r]);
  }
  std::println("           └{:─<{}}┘\n", "", GW);

  if(!file_res->empty()) {
    constexpr double W = 800.0;
    constexpr double H = 500.0;
    constexpr double pad_l = 75.0;
    constexpr double pad_r = 40.0;
    constexpr double pad_t = 60.0;
    constexpr double pad_b = 65.0;
    constexpr double plot_w = W - pad_l - pad_r;
    constexpr double plot_h = H - pad_t - pad_b;

    auto map_x = [&](double x) {
      return pad_l + (((x - x_min) / (x_max - x_min)) * plot_w);
    };
    auto map_y = [&](double y) {
      return (pad_t + plot_h) - (((y - y_min) / (y_max - y_min)) * plot_h);
    };

    std::string svg;
    svg.reserve(4096);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"34\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"18\" font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      xml_escape(*title_res)
    );

    std::string points_attr;
    for(auto i = 0UZ; i < xv.size(); ++i) {
      std::format_to(
        std::back_inserter(points_attr),
        "{:.1f},{:.1f} ",
        map_x(xv[i]),
        map_y(yv[i])
      );
    }

    std::format_to(
      out,
      "  <polyline fill=\"none\" stroke=\"#ff3b30\" stroke-width=\"2.5\" "
      "points=\"{}\"/>\n",
      points_attr
    );

    for(auto i = 0UZ; i < xv.size(); ++i) {
      std::format_to(
        out,
        "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"4\" fill=\"#111111\"/>\n",
        map_x(xv[i]),
        map_y(yv[i])
      );
    }

    std::format_to(
      out,
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "</svg>\n",
      pad_l,
      pad_t,
      pad_l,
      pad_t + plot_h,
      pad_l,
      pad_t + plot_h,
      W - pad_r,
      pad_t + plot_h
    );

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

[[nodiscard]] auto plot_bar_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const cat_key = args.contains("categories")
                         ? std::string_view{"categories"}
                         : std::string_view{"input"};
  auto const cat_res = get_req_typed<ArrayType>(args, cat_key);
  if(!cat_res)
    return std::unexpected(std::move(cat_res.error()));
  auto const val_res = extract_clean_nums(args, "values");
  if(!val_res)
    return std::unexpected(std::move(val_res.error()));

  auto const& cat_vec = (**cat_res)->get_vec();
  auto const& val_vec = *val_res;
  if(cat_vec.size() != val_vec.size()) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "plot_bar 'categories' ({}) and 'values' ({}) lengths must match.",
      cat_vec.size(),
      val_vec.size()
    );
  }

  auto const title_res = get_opt_typed<StringType>(args, "title", "Bar Chart");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));

  double const max_v = std::max(1e-12, *std::ranges::max_element(val_vec));
  constexpr auto bar_max_w = 34UZ;

  std::println("\n{}", *title_res);
  for(auto i = 0UZ; i < cat_vec.size(); ++i) {
    std::string const label = to_string(cat_vec[i]);
    auto const len = static_cast<std::size_t>(std::round(
      std::max(0.0, val_vec[i] / max_v) * static_cast<double>(bar_max_w)
    ));
    std::string bar;
    for(auto k = 0UZ; k < len; ++k)
      bar += "█";
    std::println("  {:>14} │ {:<34} {:g}", label, bar, val_vec[i]);
  }
  std::println("");

  if(!file_res->empty()) {
    constexpr double W = 800.0;
    constexpr double H = 500.0;
    constexpr double pad_l = 70.0;
    constexpr double pad_r = 40.0;
    constexpr double pad_t = 60.0;
    constexpr double pad_b = 65.0;
    constexpr double plot_w = W - pad_l - pad_r;
    constexpr double plot_h = H - pad_t - pad_b;
    double const slot_w = plot_w / static_cast<double>(cat_vec.size());

    std::string svg;
    svg.reserve(4096);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"34\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"18\" font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      xml_escape(*title_res)
    );

    for(auto i = 0UZ; i < cat_vec.size(); ++i) {
      double const bh = std::max(0.0, (val_vec[i] / max_v) * plot_h);
      double const bx =
        pad_l + (static_cast<double>(i) * slot_w) + (slot_w * 0.15);
      double const bw = slot_w * 0.7;
      double const by = (pad_t + plot_h) - bh;
      std::string const lbl = xml_escape(to_string(cat_vec[i]));
      std::format_to(
        out,
        "  <rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"{:.1f}\" "
        "fill=\"#ff3b30\" rx=\"3\"/>\n"
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
        "font-family=\"monospace\" font-size=\"11\" "
        "fill=\"#111111\">{:g}</text>\n"
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
        "font-family=\"monospace\" font-size=\"12\" font-weight=\"bold\" "
        "fill=\"#334155\">{}</text>\n",
        bx,
        by,
        bw,
        bh,
        bx + (bw * 0.5),
        by - 6.0,
        val_vec[i],
        bx + (bw * 0.5),
        pad_t + plot_h + 22.0,
        lbl
      );
    }

    std::format_to(
      out,
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "</svg>\n",
      pad_l,
      pad_t,
      pad_l,
      pad_t + plot_h,
      pad_l,
      pad_t + plot_h,
      W - pad_r,
      pad_t + plot_h
    );

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

[[nodiscard]] auto plot_box_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto nums_res = extract_clean_nums(args, "input");
  if(!nums_res)
    return std::unexpected(std::move(nums_res.error()));
  auto& nums = *nums_res;
  std::ranges::sort(nums);

  auto const title_res = get_opt_typed<StringType>(args, "title", "Box Plot");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));

  double const v_min = nums.front();
  double const q25 = sorted_q(nums, 0.25);
  double const med = sorted_q(nums, 0.50);
  double const q75 = sorted_q(nums, 0.75);
  double const v_max = nums.back();

  constexpr auto W_CHARS = 50UZ;
  double const span = (v_max > v_min) ? (v_max - v_min) : 1.0;
  auto pos_of = [&](double v) {
    return static_cast<std::size_t>(
      std::round(((v - v_min) / span) * static_cast<double>(W_CHARS - 1UZ))
    );
  };

  auto const p_min = pos_of(v_min);
  auto const p_q25 = pos_of(q25);
  auto const p_med = pos_of(med);
  auto const p_q75 = pos_of(q75);
  auto const p_max = pos_of(v_max);

  std::string line(W_CHARS, ' ');
  for(auto i = p_min; i <= p_max && i < W_CHARS; ++i)
    line[i] = '-';
  for(auto i = p_q25; i <= p_q75 && i < W_CHARS; ++i)
    line[i] = '=';
  line[p_min] = '|';
  line[p_max] = '|';
  line[p_q25] = '[';
  line[p_q75] = ']';
  line[p_med] = '#';

  std::println("\n{}", *title_res);
  std::println("    {}", line);
  std::println(
    "    Min: {:g} | Q25: {:g} | Median: {:g} | Q75: {:g} | Max: {:g}\n",
    v_min,
    q25,
    med,
    q75,
    v_max
  );

  if(!file_res->empty()) {
    constexpr double W = 800.0;
    constexpr double H = 300.0;
    constexpr double pad_l = 70.0;
    constexpr double pad_r = 70.0;
    double const plot_w = W - pad_l - pad_r;
    auto map_x = [&](double v) {
      return pad_l + (((v - v_min) / span) * plot_w);
    };

    std::string svg = std::format(
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"36\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"18\" font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n"
      "  <line x1=\"{:.1f}\" y1=\"150\" x2=\"{:.1f}\" y2=\"150\" "
      "stroke=\"#111111\" stroke-width=\"2\"/>\n"
      "  <line x1=\"{:.1f}\" y1=\"120\" x2=\"{:.1f}\" y2=\"180\" "
      "stroke=\"#111111\" stroke-width=\"2\"/>\n"
      "  <line x1=\"{:.1f}\" y1=\"120\" x2=\"{:.1f}\" y2=\"180\" "
      "stroke=\"#111111\" stroke-width=\"2\"/>\n"
      "  <rect x=\"{:.1f}\" y=\"105\" width=\"{:.1f}\" height=\"90\" "
      "fill=\"#f8fafc\" stroke=\"#111111\" stroke-width=\"2\" rx=\"4\"/>\n"
      "  <line x1=\"{:.1f}\" y1=\"105\" x2=\"{:.1f}\" y2=\"195\" "
      "stroke=\"#ff3b30\" stroke-width=\"3.5\"/>\n"
      "  <text x=\"{:.1f}\" y=\"230\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"12\" fill=\"#475569\">Min "
      "({:g})</text>\n"
      "  <text x=\"{:.1f}\" y=\"92\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"12\" fill=\"#475569\">Q25 "
      "({:g})</text>\n"
      "  <text x=\"{:.1f}\" y=\"230\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"12\" font-weight=\"bold\" "
      "fill=\"#ff3b30\">Med ({:g})</text>\n"
      "  <text x=\"{:.1f}\" y=\"92\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"12\" fill=\"#475569\">Q75 "
      "({:g})</text>\n"
      "  <text x=\"{:.1f}\" y=\"230\" text-anchor=\"middle\" "
      "font-family=\"monospace\" font-size=\"12\" fill=\"#475569\">Max "
      "({:g})</text>\n"
      "</svg>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      xml_escape(*title_res),
      map_x(v_min),
      map_x(v_max),
      map_x(v_min),
      map_x(v_min),
      map_x(v_max),
      map_x(v_max),
      map_x(q25),
      std::max(2.0, map_x(q75) - map_x(q25)),
      map_x(med),
      map_x(med),
      map_x(v_min),
      v_min,
      map_x(q25),
      q25,
      map_x(med),
      med,
      map_x(q75),
      q75,
      map_x(v_max),
      v_max
    );

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

} // namespace state::builtins::plot