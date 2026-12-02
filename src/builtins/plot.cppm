// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
#include <boost/math/distributions/normal.hpp>
export module builtins:plot;

import std;
import state;

using namespace state::runtime_value;
using namespace state::data_structs;

namespace state::builtins::plot {
namespace {
constexpr std::string_view ANSI_RESET = "\033[0m";
constexpr std::string_view ANSI_BOLD = "\033[1m";
constexpr std::string_view ANSI_DIM = "\033[2m";
constexpr std::string_view ANSI_BLUE = "\033[38;2;59;130;246m";  // #3b82f6
constexpr std::string_view ANSI_RED = "\033[38;2;255;59;48m";    // #ff3b30
constexpr std::string_view ANSI_GREEN = "\033[38;2;16;185;129m"; // #10b981
constexpr std::string_view ANSI_AMBER = "\033[38;2;245;158;11m"; // #f59e0b

constexpr auto SVG_PALETTE = std::to_array<std::string_view>(
  {"#2563eb", "#ff3b30", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899"}
);

// prevents printing "-0.00" due to IEEE-754 signed zero
[[nodiscard]] constexpr auto clean_zero(double v) noexcept -> double {
  return std::abs(v) < 1e-12 ? 0.0 : v;
}

// clean, borderless space-centered header for TUI charts
auto print_centered_header(
  std::string_view title,
  std::string_view subtitle,
  std::size_t total_width,
  bool use_color
) -> void {
  std::println("");
  std::string_view bold_code = use_color ? ANSI_BOLD : "";
  std::string_view dim_code = use_color ? ANSI_DIM : "";
  std::string_view rst_code = use_color ? ANSI_RESET : "";

  if(!title.empty()) {
    auto const pad =
      total_width > title.size() ? (total_width - title.size()) / 2UZ : 2UZ;
    std::println("{:>{}}{}{}{}", "", pad, bold_code, title, rst_code);
  }
  if(!subtitle.empty()) {
    auto const pad = total_width > subtitle.size()
                       ? (total_width - subtitle.size()) / 2UZ
                       : 2UZ;
    std::println("{:>{}}{}{}{}", "", pad, dim_code, subtitle, rst_code);
  }
}

// high-resolution sub-pixel Unicode Braille canvas
class BrailleCanvas {
  std::size_t char_w_{};
  std::size_t char_h_{};
  std::vector<std::uint8_t> masks_;
  std::vector<std::uint8_t> colors_;

 public:
  BrailleCanvas(std::size_t char_w, std::size_t char_h)
      : char_w_{char_w},
        char_h_{char_h},
        masks_(char_w * char_h, 0U),
        colors_(char_w * char_h, 0U) {}

  [[nodiscard]] auto pixel_width() const noexcept -> std::size_t {
    return char_w_ * 2UZ;
  }
  [[nodiscard]] auto pixel_height() const noexcept -> std::size_t {
    return char_h_ * 4UZ;
  }

  auto set_pixel(int px, int py, std::uint8_t color = 1U) noexcept -> void {
    if(
      px < 0 || py < 0 || static_cast<std::size_t>(px) >= pixel_width() ||
      static_cast<std::size_t>(py) >= pixel_height()
    ) {
      return;
    }
    auto const cx = static_cast<std::size_t>(px) / 2UZ;
    auto const cy = static_cast<std::size_t>(py) / 4UZ;
    auto const dx = static_cast<std::size_t>(px) % 2UZ;
    auto const dy = static_cast<std::size_t>(py) % 4UZ;

    static constexpr std::uint8_t bit_map[2][4]{
      {0x01, 0x02, 0x04, 0x40},
      {0x08, 0x10, 0x20, 0x80},
    };

    auto const idx = (cy * char_w_) + cx;
    masks_[idx] |= bit_map[dx][dy];
    if(colors_[idx] == 0U || color < colors_[idx]) {
      colors_[idx] = color;
    }
  }

  auto draw_line(
    int x0, int y0, int x1, int y1, std::uint8_t color = 2U
  ) noexcept -> void {
    int const dx{std::abs(x1 - x0)};
    int const sx{x0 < x1 ? 1 : -1};
    int const dy{-std::abs(y1 - y0)};
    int const sy{y0 < y1 ? 1 : -1};
    int err{dx + dy};

    while(true) {
      set_pixel(x0, y0, color);
      if(x0 == x1 && y0 == y1)
        break;
      int const e2{2 * err};
      if(e2 >= dy) {
        err += dy;
        x0 += sx;
      }
      if(e2 <= dx) {
        err += dx;
        y0 += sy;
      }
    }
  }

  [[nodiscard]] auto render_row(std::size_t cy, bool use_color) const
    -> std::string {
    std::string out{};
    out.reserve(char_w_ * 12UZ);
    for(auto cx = 0UZ; cx < char_w_; ++cx) {
      auto const idx = (cy * char_w_) + cx;
      std::uint8_t const m{masks_[idx]};
      if(m == 0U) {
        out.push_back(' ');
        continue;
      }
      std::uint8_t const col{colors_[idx]};
      if(use_color) {
        switch(col) {
          case 1U:
            out += ANSI_BLUE;
            break;
          case 2U:
            out += ANSI_RED;
            break;
          case 3U:
            out += ANSI_GREEN;
            break;
          case 4U:
            out += ANSI_AMBER;
            break;
          case 5U:
            out += ANSI_DIM;
            break;
          default:
            break;
        }
      }

      out.push_back(static_cast<char>(0xE2));
      out.push_back(static_cast<char>(0xA0 | ((m >> 6U) & 0x03U)));
      out.push_back(static_cast<char>(0x80 | (m & 0x3FU)));

      if(use_color && col != 0U)
        out += ANSI_RESET;
    }
    return out;
  }
};

[[nodiscard]] auto make_smooth_bar(double ratio, std::size_t max_width)
  -> std::string {
  static constexpr std::array<std::string_view, 8> partials = {
    "", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
  double const clamped{std::clamp(ratio, 0.0, 1.0)};
  auto const total_eighths = static_cast<std::size_t>(
    std::round(clamped * static_cast<double>(max_width * 8UZ))
  );
  auto const full_blocks = total_eighths / 8UZ;
  auto const rem = total_eighths % 8UZ;

  std::string bar{};
  bar.reserve((full_blocks + 2UZ) * 3UZ);
  for(auto i = 0UZ; i < full_blocks; ++i)
    bar += "█";
  if(rem > 0UZ)
    bar += partials[rem];

  auto const used_chars = full_blocks + (rem > 0UZ ? 1UZ : 0UZ);
  if(used_chars < max_width) {
    bar.append(max_width - used_chars, ' ');
  }
  return bar;
}

[[nodiscard]] auto xml_escape(std::string_view sv) -> std::string {
  std::string out{};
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

[[nodiscard]] auto svg_title_size(std::string_view title, double w) noexcept
  -> double {
  auto const approx_chars = std::max(1.0, static_cast<double>(title.size()));
  return std::clamp((w - 48.0) / (approx_chars * 0.56), 12.5, 18.5);
}

[[nodiscard]] auto extract_clean_nums(
  ArgsMap const& args,
  std::string_view primary_key,
  std::string_view fallback_key = "",
  std::source_location const& loc = std::source_location::current()
) -> Expected<std::vector<double>> {
  std::string_view key =
    args.contains(primary_key)
      ? primary_key
      : (!fallback_key.empty() && args.contains(fallback_key) ? fallback_key
                                                              : primary_key);
  auto const arg_res = get_req_arg(args, key, loc);
  if(!arg_res)
    return std::unexpected(std::move(arg_res.error()));

  std::vector<double> nums{};
  if(auto const* arr_ptr = std::get_if<ArrayType>(*arg_res)) {
    auto const& vec = (*arr_ptr)->get_vec();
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
  } else if(auto const* mat_ptr = std::get_if<MatrixType>(*arg_res)) {
    auto const& mat = **mat_ptr;
    nums.reserve(static_cast<std::size_t>(mat.size()));
    for(Eigen::Index i = 0; i < mat.size(); ++i) {
      double const v{mat(i)};
      if(!std::isnan(v) && !std::isinf(v))
        nums.push_back(v);
    }
  } else {
    return make_error(
      loc,
      ErrorCode::InvalidArgumentType,
      "argument '{}' must be a numeric array or matrix.",
      key
    );
  }

  if(nums.empty()) {
    return make_error(
      loc,
      ErrorCode::InvalidArgumentValue,
      "'{}' has no valid numeric observations to plot.",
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
  std::ofstream ofs{filepath, std::ios::out | std::ios::trunc};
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
  double const pos{p * static_cast<double>(s.size() - 1UZ)};
  auto const lo = static_cast<std::size_t>(std::floor(pos));
  auto const hi = static_cast<std::size_t>(std::ceil(pos));
  double const w{pos - static_cast<double>(lo)};
  return (s[lo] * (1.0 - w)) + (s[hi] * w);
}

auto print_braille_frame(
  BrailleCanvas const& canvas,
  std::size_t char_w,
  std::size_t char_h,
  double x_min,
  double x_max,
  double y_min,
  double y_max,
  std::string_view title,
  std::string_view xlab,
  std::string_view ylab,
  std::string_view subtitle,
  bool use_color
) -> void {
  std::string const full_title{std::format("{} ({} vs {})", title, xlab, ylab)};
  print_centered_header(full_title, subtitle, char_w + 12UZ, use_color);

  for(auto r = 0UZ; r < char_h; ++r) {
    double const y_tick{clean_zero(
      y_max - ((static_cast<double>(r) / static_cast<double>(char_h - 1UZ)) *
               (y_max - y_min))
    )};
    if(r == 0UZ || r == char_h / 2UZ || r == char_h - 1UZ) {
      std::println("  {:>8.2f} ┤{}", y_tick, canvas.render_row(r, use_color));
    } else {
      std::println("           │{}", canvas.render_row(r, use_color));
    }
  }
  std::println("           └{:─<{}}", "", char_w);
  std::println(
    "            {:<10.2f}{:^{}}{:>10.2f}\n",
    clean_zero(x_min),
    xlab,
    char_w > 20UZ ? char_w - 20UZ : 1UZ,
    clean_zero(x_max)
  );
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
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  auto const n_bins =
    static_cast<std::size_t>(std::clamp(*bins_res, 2.0, 100.0));
  auto const [min_it, max_it] = std::ranges::minmax_element(nums);
  double min_v{*min_it};
  double max_v{*max_it};
  if(min_v == max_v) {
    min_v -= 0.5;
    max_v += 0.5;
  }

  auto const n_d = static_cast<double>(nums.size());
  double const mean{std::accumulate(nums.begin(), nums.end(), 0.0) / n_d};
  double sq{0.0};
  for(double const x : nums)
    sq += (x - mean) * (x - mean);
  double const sd{(nums.size() > 1UZ) ? std::sqrt(sq / (n_d - 1.0)) : 0.0};

  double const bin_w{(max_v - min_v) / static_cast<double>(n_bins)};
  std::vector<std::size_t> counts(n_bins, 0UZ);
  for(double const x : nums) {
    auto idx = static_cast<std::size_t>((x - min_v) / bin_w);
    if(idx >= n_bins)
      idx = n_bins - 1UZ;
    counts[idx]++;
  }

  auto const max_cnt = *std::ranges::max_element(counts);
  constexpr auto bar_max_w = 36UZ;

  if(*show_res) {
    bool const use_color{*color_res};
    std::string_view bar_col = use_color ? ANSI_RED : "";
    std::string_view rst_col = use_color ? ANSI_RESET : "";
    std::string const sub{std::format(
      "n = {} | mean = {:.2f} | sd = {:.2f}", nums.size(), mean, sd
    )};
    print_centered_header(*title_res, sub, 68UZ, use_color);

    for(auto i = 0UZ; i < n_bins; ++i) {
      double const b_lo{min_v + (static_cast<double>(i) * bin_w)};
      double const b_hi{b_lo + bin_w};
      double const ratio{max_cnt > 0UZ ? (static_cast<double>(counts[i]) /
                                          static_cast<double>(max_cnt))
                                       : 0.0};
      double const pct{(static_cast<double>(counts[i]) / n_d) * 100.0};
      std::println(
        "  [{:>7.2f}, {:>7.2f}) │ {}{}{} {:>4} ({:>4.1f}%)",
        b_lo,
        b_hi,
        bar_col,
        make_smooth_bar(ratio, bar_max_w),
        rst_col,
        counts[i],
        pct
      );
    }
    std::println("");
  }

  if(!file_res->empty()) {
    constexpr double W{800.0};
    constexpr double H{500.0};
    constexpr double pad_l{70.0};
    constexpr double pad_r{40.0};
    constexpr double pad_t{65.0};
    constexpr double pad_b{65.0};
    constexpr double plot_w{W - pad_l - pad_r};
    constexpr double plot_h{H - pad_t - pad_b};
    double const svg_bar_w{plot_w / static_cast<double>(n_bins)};

    std::string svg{};
    svg.reserve(6144);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"32\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"{:.1f}\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n"
      "  <text x=\"{}\" y=\"52\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
      "fill=\"#475569\">n = {} | "
      "mean = {:.2f} | sd = {:.2f}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      svg_title_size(*title_res, W),
      xml_escape(*title_res),
      W * 0.5,
      nums.size(),
      mean,
      sd
    );

    for(int g{0}; g <= 4; ++g) {
      auto const frac = static_cast<double>(g) / 4.0;
      double const y{(pad_t + plot_h) - (frac * plot_h)};
      double const val{frac * static_cast<double>(max_cnt)};
      std::format_to(
        out,
        "  <line x1=\"{}\" y1=\"{:.1f}\" x2=\"{}\" y2=\"{:.1f}\" "
        "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
        "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "fill=\"#475569\">{:.1f}</text>\n",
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
      double const ratio{max_cnt > 0UZ ? (static_cast<double>(counts[i]) /
                                          static_cast<double>(max_cnt))
                                       : 0.0};
      double const bh{ratio * plot_h};
      double const bx{pad_l + (static_cast<double>(i) * svg_bar_w)};
      double const by{(pad_t + plot_h) - bh};
      double const b_lo{min_v + (static_cast<double>(i) * bin_w)};
      std::format_to(
        out,
        "  <rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"{:.1f}\" "
        "fill=\"#3b82f6\" fill-opacity=\"0.78\" stroke=\"#1e3a8a\" "
        "stroke-width=\"1\" rx=\"2\">\n"
        "    <title>[{:.2f}, {:.2f}): {} ({:.1f}%)</title>\n"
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
        (static_cast<double>(counts[i]) / n_d) * 100.0,
        bx + (svg_bar_w * 0.5),
        pad_t + plot_h + 20.0,
        b_lo
      );
    }

    if(sd > 0.0 && max_cnt > 0UZ) {
      std::string pdf_pts{};
      constexpr int steps{80};
      for(int s{0}; s <= steps; ++s) {
        auto const frac = static_cast<double>(s) / static_cast<double>(steps);
        double const x_val{min_v + (frac * (max_v - min_v))};
        double const z{(x_val - mean) / sd};
        double const pdf{(1.0 / (sd * std::sqrt(2.0 * std::numbers::pi))) *
                         std::exp(-0.5 * z * z)};
        double const expected_cnt{pdf * n_d * bin_w};
        double const px{pad_l + (frac * plot_w)};
        double const py{
          (pad_t + plot_h) -
          (std::min(1.15, expected_cnt / static_cast<double>(max_cnt)) *
           plot_h)};
        std::format_to(std::back_inserter(pdf_pts), "{:.1f},{:.1f} ", px, py);
      }
      std::format_to(
        out,
        "  <polyline fill=\"none\" stroke=\"#ff3b30\" stroke-width=\"2.8\" "
        "points=\"{}\"/>\n",
        pdf_pts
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

  std::vector<std::size_t> group_ids(xv.size(), 0UZ);
  if(
    auto const g_it = args.find("group");
    g_it != args.end() && !std::holds_alternative<NaType>(g_it->second)
  ) {
    auto g_res = extract_clean_nums(args, "group");
    if(g_res && g_res->size() == xv.size()) {
      for(auto i = 0UZ; i < xv.size(); ++i) {
        group_ids[i] =
          static_cast<std::size_t>(std::max(0.0, std::round((*g_res)[i])));
      }
    }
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
  auto const sub_override_res = get_opt_typed<StringType>(args, "subtitle", "");
  if(!sub_override_res)
    return std::unexpected(std::move(sub_override_res.error()));
  auto const trend_res = get_opt_typed<BooleanType>(args, "trendline", true);
  if(!trend_res)
    return std::unexpected(std::move(trend_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  auto const [xmin_it, xmax_it] = std::ranges::minmax_element(xv);
  auto const [ymin_it, ymax_it] = std::ranges::minmax_element(yv);
  double x_min{*xmin_it};
  double x_max{*xmax_it};
  double y_min{*ymin_it};
  double y_max{*ymax_it};
  if(x_min == x_max) {
    x_min -= 1.0;
    x_max += 1.0;
  }
  if(y_min == y_max) {
    y_min -= 1.0;
    y_max += 1.0;
  }

  auto const n_d = static_cast<double>(xv.size());
  double const mx{std::accumulate(xv.begin(), xv.end(), 0.0) / n_d};
  double const my{std::accumulate(yv.begin(), yv.end(), 0.0) / n_d};
  double sxy{0.0};
  double sxx{0.0};
  double syy{0.0};
  for(auto i = 0UZ; i < xv.size(); ++i) {
    double const dx{xv[i] - mx};
    double const dy{yv[i] - my};
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  double const b1{clean_zero((sxx > 0.0) ? (sxy / sxx) : 0.0)};
  double const b0{clean_zero(my - (b1 * mx))};
  double const r2{
    clean_zero((sxx > 0.0 && syy > 0.0) ? ((sxy * sxy) / (sxx * syy)) : 0.0)};

  std::string const sub_text{
    !sub_override_res->empty()
      ? *sub_override_res
      : (*trend_res ? std::format(
                        "OLS: y = {:.2f} + {:.2f}*x | R^2 = {:.3f}", b0, b1, r2
                      )
                    : std::string{})};

  if(*show_res) {
    constexpr auto CW = 56UZ;
    constexpr auto CH = 15UZ;
    BrailleCanvas canvas{CW, CH};
    auto const pw = static_cast<int>(canvas.pixel_width() - 1UZ);
    auto const ph = static_cast<int>(canvas.pixel_height() - 1UZ);

    auto to_px = [&](double x) {
      return static_cast<int>(std::round(((x - x_min) / (x_max - x_min)) * pw));
    };
    auto to_py = [&](double y) {
      return ph -
             static_cast<int>(std::round(((y - y_min) / (y_max - y_min)) * ph));
    };

    if(*trend_res && sxx > 0.0) {
      canvas.draw_line(
        to_px(x_min),
        to_py(b0 + (b1 * x_min)),
        to_px(x_max),
        to_py(b0 + (b1 * x_max)),
        2U
      );
    }

    for(auto i = 0UZ; i < xv.size(); ++i) {
      int const px{to_px(xv[i])};
      int const py{to_py(yv[i])};
      auto const c_id = static_cast<std::uint8_t>((group_ids[i] % 4UZ) + 1UZ);
      canvas.set_pixel(px, py, c_id);
      canvas.set_pixel(px + 1, py, c_id);
      canvas.set_pixel(px, py + 1, c_id);
      canvas.set_pixel(px + 1, py + 1, c_id);
    }

    print_braille_frame(
      canvas,
      CW,
      CH,
      x_min,
      x_max,
      y_min,
      y_max,
      *title_res,
      *xlab_res,
      *ylab_res,
      sub_text,
      *color_res
    );
  }

  if(!file_res->empty()) {
    constexpr double W{800.0};
    constexpr double H{515.0};
    constexpr double pad_l{75.0};
    constexpr double pad_r{40.0};
    constexpr double pad_t{72.0};
    constexpr double pad_b{68.0};
    constexpr double plot_w{W - pad_l - pad_r};
    constexpr double plot_h{H - pad_t - pad_b};

    auto map_x = [&](double x) {
      return pad_l + (((x - x_min) / (x_max - x_min)) * plot_w);
    };
    auto map_y = [&](double y) {
      return (pad_t + plot_h) - (((y - y_min) / (y_max - y_min)) * plot_h);
    };

    std::string svg{};
    svg.reserve(4096);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"32\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"{:.1f}\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      svg_title_size(*title_res, W),
      xml_escape(*title_res)
    );
    if(!sub_text.empty()) {
      std::format_to(
        out,
        "  <text x=\"{}\" y=\"54\" text-anchor=\"middle\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "font-weight=\"bold\" "
        "fill=\"#dc2626\">{}</text>\n",
        W * 0.5,
        xml_escape(sub_text)
      );
    }

    for(int g{0}; g <= 4; ++g) {
      auto const frac = static_cast<double>(g) / 4.0;
      double const gy{(pad_t + plot_h) - (frac * plot_h)};
      double const gx{pad_l + (frac * plot_w)};
      double const y_val{clean_zero(y_min + (frac * (y_max - y_min)))};
      double const x_val{clean_zero(x_min + (frac * (x_max - x_min)))};
      std::format_to(
        out,
        "  <line x1=\"{}\" y1=\"{:.1f}\" x2=\"{}\" y2=\"{:.1f}\" "
        "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
        "  <line x1=\"{:.1f}\" y1=\"{}\" x2=\"{:.1f}\" y2=\"{}\" "
        "stroke=\"#f1f5f9\"/>\n"
        "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "fill=\"#475569\">{:.2f}</text>\n"
        "  <text x=\"{:.1f}\" y=\"{}\" text-anchor=\"middle\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "fill=\"#475569\">{:.2f}</text>\n",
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
        pad_t + plot_h + 22.0,
        x_val
      );
    }

    if(*trend_res && sxx > 0.0) {
      double const y1{b0 + (b1 * x_min)};
      double const y2{b0 + (b1 * x_max)};
      std::format_to(
        out,
        "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
        "stroke=\"#ff3b30\" stroke-width=\"2.5\" stroke-dasharray=\"6,4\"/>\n",
        map_x(x_min),
        map_y(y1),
        map_x(x_max),
        map_y(y2)
      );
    }

    for(auto i = 0UZ; i < xv.size(); ++i) {
      std::string_view col_hex = SVG_PALETTE[group_ids[i] % SVG_PALETTE.size()];
      std::format_to(
        out,
        "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"5.5\" fill=\"{}\" "
        "stroke=\"#ffffff\" stroke-width=\"1.5\">\n"
        "    <title>({:.3f}, {:.3f})</title>\n"
        "  </circle>\n",
        map_x(xv[i]),
        map_y(yv[i]),
        col_hex,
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
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"15\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n"
      "  <text x=\"20\" y=\"{}\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"15\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\" transform=\"rotate(-90 20 {})\">{}</text>\n"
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

  bool has_y2{false};
  std::vector<double> y2v{};
  if(
    auto const it2 = args.find("y2");
    it2 != args.end() && !std::holds_alternative<NaType>(it2->second)
  ) {
    auto y2_res = extract_clean_nums(args, "y2");
    if(!y2_res)
      return std::unexpected(std::move(y2_res.error()));
    if(y2_res->size() != yv.size()) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "plot_line 'y' ({}) and 'y2' ({}) lengths must match.",
        yv.size(),
        y2_res->size()
      );
    }
    y2v = std::move(*y2_res);
    has_y2 = true;
  }

  std::vector<double> xv{};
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
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  auto const [xmin_it, xmax_it] = std::ranges::minmax_element(xv);
  auto const [ymin_it, ymax_it] = std::ranges::minmax_element(yv);
  double x_min{*xmin_it};
  double x_max{*xmax_it};
  double y_min{*ymin_it};
  double y_max{*ymax_it};
  if(has_y2) {
    auto const [y2min_it, y2max_it] = std::ranges::minmax_element(y2v);
    y_min = std::min(y_min, *y2min_it);
    y_max = std::max(y_max, *y2max_it);
  }
  if(x_min == x_max) {
    x_min -= 1.0;
    x_max += 1.0;
  }
  if(y_min == y_max) {
    y_min -= 1.0;
    y_max += 1.0;
  }

  if(*show_res) {
    constexpr auto CW = 56UZ;
    constexpr auto CH = 14UZ;
    BrailleCanvas canvas{CW, CH};
    auto const pw = static_cast<int>(canvas.pixel_width() - 1UZ);
    auto const ph = static_cast<int>(canvas.pixel_height() - 1UZ);

    auto to_px = [&](double x) {
      return static_cast<int>(std::round(((x - x_min) / (x_max - x_min)) * pw));
    };
    auto to_py = [&](double y) {
      return ph -
             static_cast<int>(std::round(((y - y_min) / (y_max - y_min)) * ph));
    };

    for(auto i = 0UZ; i + 1UZ < xv.size(); ++i) {
      canvas.draw_line(
        to_px(xv[i]), to_py(yv[i]), to_px(xv[i + 1UZ]), to_py(yv[i + 1UZ]), 1U
      );
      if(has_y2) {
        canvas.draw_line(
          to_px(xv[i]),
          to_py(y2v[i]),
          to_px(xv[i + 1UZ]),
          to_py(y2v[i + 1UZ]),
          2U
        );
      }
    }

    std::string_view sub = has_y2 ? "Series 1 (Blue) vs Series 2 (Red)" : "";
    print_braille_frame(
      canvas,
      CW,
      CH,
      x_min,
      x_max,
      y_min,
      y_max,
      *title_res,
      *xlab_res,
      *ylab_res,
      sub,
      *color_res
    );
  }

  if(!file_res->empty()) {
    constexpr double W{800.0};
    constexpr double H{500.0};
    constexpr double pad_l{75.0};
    constexpr double pad_r{40.0};
    constexpr double pad_t{60.0};
    constexpr double pad_b{65.0};
    constexpr double plot_w{W - pad_l - pad_r};
    constexpr double plot_h{H - pad_t - pad_b};

    auto map_x = [&](double x) {
      return pad_l + (((x - x_min) / (x_max - x_min)) * plot_w);
    };
    auto map_y = [&](double y) {
      return (pad_t + plot_h) - (((y - y_min) / (y_max - y_min)) * plot_h);
    };

    std::string svg{};
    svg.reserve(6144);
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

    for(int g{0}; g <= 4; ++g) {
      auto const frac = static_cast<double>(g) / 4.0;
      double const gy{(pad_t + plot_h) - (frac * plot_h)};
      double const gx{pad_l + (frac * plot_w)};
      double const y_val{clean_zero(y_min + (frac * (y_max - y_min)))};
      double const x_val{clean_zero(x_min + (frac * (x_max - x_min)))};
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

    std::string points1{};
    for(auto i = 0UZ; i < xv.size(); ++i) {
      std::format_to(
        std::back_inserter(points1),
        "{:.1f},{:.1f} ",
        map_x(xv[i]),
        map_y(yv[i])
      );
    }

    std::string const area_pts{std::format(
      "{:.1f},{:.1f} {}{:.1f},{:.1f}",
      map_x(xv.front()),
      pad_t + plot_h,
      points1,
      map_x(xv.back()),
      pad_t + plot_h
    )};

    std::format_to(
      out,
      "  <polygon fill=\"#2563eb\" fill-opacity=\"0.10\" points=\"{}\"/>\n"
      "  <polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.5\" "
      "points=\"{}\"/>\n",
      area_pts,
      points1
    );

    if(has_y2) {
      std::string points2{};
      for(auto i = 0UZ; i < xv.size(); ++i) {
        std::format_to(
          std::back_inserter(points2),
          "{:.1f},{:.1f} ",
          map_x(xv[i]),
          map_y(y2v[i])
        );
      }
      std::format_to(
        out,
        "  <polyline fill=\"none\" stroke=\"#ff3b30\" stroke-width=\"2.5\" "
        "stroke-dasharray=\"6,4\" points=\"{}\"/>\n",
        points2
      );
    }

    for(auto i = 0UZ; i < xv.size(); ++i) {
      std::format_to(
        out,
        "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"4\" fill=\"#2563eb\" "
        "stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n",
        map_x(xv[i]),
        map_y(yv[i])
      );
      if(has_y2) {
        std::format_to(
          out,
          "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"4\" fill=\"#ff3b30\" "
          "stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n",
          map_x(xv[i]),
          map_y(y2v[i])
        );
      }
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

[[nodiscard]] auto plot_bar_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  std::string_view cat_key =
    args.contains("categories") ? "categories" : "input";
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
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  double const max_v{std::max(1e-12, *std::ranges::max_element(val_vec))};
  constexpr auto bar_max_w = 36UZ;

  if(*show_res) {
    bool const use_color{*color_res};
    std::string_view bar_col = use_color ? ANSI_BLUE : "";
    std::string_view rst_col = use_color ? ANSI_RESET : "";
    print_centered_header(*title_res, "", 60UZ, use_color);
    for(auto i = 0UZ; i < cat_vec.size(); ++i) {
      std::string const label{to_string(cat_vec[i])};
      double const ratio{std::max(0.0, val_vec[i] / max_v)};
      std::println(
        "  {:>14} │ {}{}{} {:g}",
        label,
        bar_col,
        make_smooth_bar(ratio, bar_max_w),
        rst_col,
        val_vec[i]
      );
    }
    std::println("");
  }

  if(!file_res->empty()) {
    constexpr double W{800.0};
    constexpr double H{500.0};
    constexpr double pad_l{70.0};
    constexpr double pad_r{40.0};
    constexpr double pad_t{60.0};
    constexpr double pad_b{65.0};
    constexpr double plot_w{W - pad_l - pad_r};
    constexpr double plot_h{H - pad_t - pad_b};
    double const slot_w{plot_w / static_cast<double>(cat_vec.size())};

    std::string svg{};
    svg.reserve(4096);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"34\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"{:.1f}\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      svg_title_size(*title_res, W),
      xml_escape(*title_res)
    );

    for(int g{0}; g <= 4; ++g) {
      auto const frac = static_cast<double>(g) / 4.0;
      double const gy{(pad_t + plot_h) - (frac * plot_h)};
      std::format_to(
        out,
        "  <line x1=\"{}\" y1=\"{:.1f}\" x2=\"{}\" y2=\"{:.1f}\" "
        "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
        "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "fill=\"#475569\">{:.1f}</text>\n",
        pad_l,
        gy,
        W - pad_r,
        gy,
        pad_l - 8.0,
        gy + 4.0,
        frac * max_v
      );
    }

    for(auto i = 0UZ; i < cat_vec.size(); ++i) {
      double const bh{std::max(0.0, (val_vec[i] / max_v) * plot_h)};
      double const bx{pad_l + (static_cast<double>(i) * slot_w) +
                      (slot_w * 0.15)};
      double const bw{slot_w * 0.7};
      double const by{(pad_t + plot_h) - bh};
      std::string const lbl{xml_escape(to_string(cat_vec[i]))};
      std::format_to(
        out,
        "  <rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"{:.1f}\" "
        "fill=\"#ff3b30\" rx=\"3\"/>\n"
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "font-weight=\"bold\" "
        "fill=\"#111111\">{:.2f}</text>\n"
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "font-weight=\"bold\" "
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
  auto const title_res = get_opt_typed<StringType>(args, "title", "Box Plot");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  // Check if multi-group box plot is requested via 'groups' or array-of-arrays
  auto const input_arg = get_req_arg(args, "input");
  if(!input_arg)
    return std::unexpected(std::move(input_arg.error()));

  bool is_grouped{false};
  std::vector<std::string> grp_names{};
  std::vector<std::vector<double>> grp_data{};

  if(
    auto const grp_it = args.find("groups");
    grp_it != args.end() && !std::holds_alternative<NaType>(grp_it->second)
  ) {
    auto const* in_arr = std::get_if<ArrayType>(*input_arg);
    auto const* grp_arr = std::get_if<ArrayType>(&grp_it->second);
    if(
      !in_arr || !grp_arr ||
      (*in_arr)->get_vec().size() != (*grp_arr)->get_vec().size()
    ) {
      return make_error(
        ErrorCode::DimensionMismatch,
        "plot_box 'input' and 'groups' must be arrays of equal length."
      );
    }
    is_grouped = true;
    auto const& iv = (*in_arr)->get_vec();
    auto const& gv = (*grp_arr)->get_vec();
    std::unordered_map<std::string, std::size_t> name_to_idx{};
    for(auto i = 0UZ; i < iv.size(); ++i) {
      if(
        std::holds_alternative<NaType>(iv[i]) ||
        std::holds_alternative<NaType>(gv[i])
      )
        continue;
      auto const* n = std::get_if<NumericType>(&iv[i]);
      if(!n) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "plot_box 'input' must contain numeric values."
        );
      }
      std::string const g_name = to_string(gv[i]);
      if(auto it = name_to_idx.find(g_name); it != name_to_idx.end()) {
        grp_data[it->second].push_back(*n);
      } else {
        name_to_idx.emplace(g_name, grp_data.size());
        grp_names.push_back(g_name);
        grp_data.push_back({*n});
      }
    }
  } else if(auto const* in_arr = std::get_if<ArrayType>(*input_arg)) {
    auto const& outer = (*in_arr)->get_vec();
    if(!outer.empty() && std::holds_alternative<ArrayType>(outer.front())) {
      is_grouped = true;
      for(auto g_idx = 0UZ; g_idx < outer.size(); ++g_idx) {
        auto const* sub = std::get_if<ArrayType>(&outer[g_idx]);
        if(!sub) {
          return make_error(
            ErrorCode::InvalidArgumentType,
            "plot_box nested input must be an array of numeric arrays."
          );
        }
        std::vector<double> g_vals{};
        for(auto const& v : (*sub)->get_vec()) {
          if(std::holds_alternative<NaType>(v))
            continue;
          if(auto const* n = std::get_if<NumericType>(&v))
            g_vals.push_back(*n);
          else
            return make_error(
              ErrorCode::InvalidArgumentType,
              "plot_box sub-arrays must contain numeric values."
            );
        }
        if(!g_vals.empty()) {
          grp_names.push_back(std::format("Group {}", g_idx + 1UZ));
          grp_data.push_back(std::move(g_vals));
        }
      }
    }
  }

  if(is_grouped) {
    if(grp_data.empty()) {
      return make_error(
        ErrorCode::InvalidArgumentValue,
        "plot_box has no non-empty groups to plot."
      );
    }
    if(
      auto const lbl_it = args.find("labels");
      lbl_it != args.end() && !std::holds_alternative<NaType>(lbl_it->second)
    ) {
      if(auto const* l_arr = std::get_if<ArrayType>(&lbl_it->second)) {
        auto const& lv = (*l_arr)->get_vec();
        for(auto i = 0UZ; i < std::min(lv.size(), grp_names.size()); ++i)
          grp_names[i] = to_string(lv[i]);
      }
    }

    struct BoxStats {
      std::string name;
      std::size_t n{};
      double v_min{};
      double q25{};
      double med{};
      double mean{};
      double q75{};
      double v_max{};
    };

    std::vector<BoxStats> stats{};
    stats.reserve(grp_data.size());
    double global_min = std::numeric_limits<double>::infinity();
    double global_max = -std::numeric_limits<double>::infinity();

    for(auto i = 0UZ; i < grp_data.size(); ++i) {
      auto& g = grp_data[i];
      std::ranges::sort(g);
      double const vmin = g.front();
      double const vmax = g.back();
      global_min = std::min(global_min, vmin);
      global_max = std::max(global_max, vmax);
      double const gm = std::accumulate(g.begin(), g.end(), 0.0) /
                        static_cast<double>(g.size());
      stats.push_back(
        BoxStats{
          .name = grp_names[i],
          .n = g.size(),
          .v_min = vmin,
          .q25 = sorted_q(g, 0.25),
          .med = sorted_q(g, 0.50),
          .mean = gm,
          .q75 = sorted_q(g, 0.75),
          .v_max = vmax,
        }
      );
    }

    constexpr auto W_CHARS = 48UZ;
    double const g_span =
      (global_max > global_min) ? (global_max - global_min) : 1.0;
    auto pos_of_g = [&](double v) {
      return static_cast<std::size_t>(std::round(
        ((v - global_min) / g_span) * static_cast<double>(W_CHARS - 1UZ)
      ));
    };

    if(*show_res) {
      bool const use_color = *color_res;
      static constexpr auto ANSI_PAL = std::to_array<std::string_view>(
        {ANSI_BLUE, ANSI_GREEN, ANSI_AMBER, ANSI_RED}
      );
      std::string_view rst_col = use_color ? ANSI_RESET : "";
      print_centered_header(*title_res, "", W_CHARS + 20UZ, use_color);

      for(auto i = 0UZ; i < stats.size(); ++i) {
        auto const& st = stats[i];
        auto const p_min = pos_of_g(st.v_min);
        auto const p_q25 = pos_of_g(st.q25);
        auto const p_med = pos_of_g(st.med);
        auto const p_q75 = pos_of_g(st.q75);
        auto const p_max = pos_of_g(st.v_max);

        std::string line(W_CHARS, ' ');
        for(auto c = p_min; c <= p_max && c < W_CHARS; ++c)
          line[c] = '-';
        for(auto c = p_q25; c <= p_q75 && c < W_CHARS; ++c)
          line[c] = '=';
        line[p_min] = '|';
        line[p_max] = '|';
        line[p_q25] = '[';
        line[p_q75] = ']';
        line[p_med] = '#';

        std::string lbl = st.name;
        if(lbl.size() > 12UZ)
          lbl.resize(12UZ);
        std::string_view col_code =
          use_color ? ANSI_PAL[i % ANSI_PAL.size()] : "";
        std::println(
          "  {:>12} | {}{}{} | Med: {:>6.2f} (IQR: {:>6.2f}, n={})",
          lbl,
          col_code,
          line,
          rst_col,
          st.med,
          st.q75 - st.q25,
          st.n
        );
      }
      std::println(
        "  {:>12}   {:<24.2f}{:>24.2f}\n", "", global_min, global_max
      );
    }

    if(!file_res->empty()) {
      constexpr double W{860.0};
      auto const n_grp = static_cast<double>(stats.size());
      double const H{140.0 + (n_grp * 65.0)};
      constexpr double pad_l{190.0};
      constexpr double pad_r{50.0};
      constexpr double plot_w{W - pad_l - pad_r};
      auto map_x = [&](double v) {
        return pad_l + (((v - global_min) / g_span) * plot_w);
      };

      std::string svg{};
      svg.reserve(4096);
      auto out = std::back_inserter(svg);
      std::format_to(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
        "width=\"{}\" height=\"{}\">\n"
        "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
        "  <text x=\"{}\" y=\"36\" text-anchor=\"middle\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"{:.1f}\" "
        "font-weight=\"bold\" "
        "fill=\"#111111\">{}</text>\n",
        W,
        H,
        W,
        H,
        W * 0.5,
        svg_title_size(*title_res, W),
        xml_escape(*title_res)
      );

      double const axis_y = 65.0 + (n_grp * 65.0);
      for(int g{0}; g <= 4; ++g) {
        double const frac = static_cast<double>(g) / 4.0;
        double const gx = pad_l + (frac * plot_w);
        double const gv = clean_zero(global_min + (frac * g_span));
        std::format_to(
          out,
          "  <line x1=\"{:.1f}\" y1=\"55\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
          "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
          "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
          "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
          "fill=\"#475569\">{:.1f}</text>\n",
          gx,
          gx,
          axis_y,
          gx,
          axis_y + 22.0,
          gv
        );
      }

      for(auto i = 0UZ; i < stats.size(); ++i) {
        auto const& st = stats[i];
        double const cy = 85.0 + (static_cast<double>(i) * 65.0);
        std::string_view hex = SVG_PALETTE[i % SVG_PALETTE.size()];
        std::format_to(
          out,
          "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
          "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"14\" "
          "font-weight=\"bold\" "
          "fill=\"#1e293b\">{}</text>\n"
          "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
          "stroke=\"#334155\" stroke-width=\"2\"/>\n"
          "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
          "stroke=\"#334155\" stroke-width=\"2\"/>\n"
          "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
          "stroke=\"#334155\" stroke-width=\"2\"/>\n"
          "  <rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" height=\"36\" "
          "fill=\"{}\" fill-opacity=\"0.22\" stroke=\"{}\" stroke-width=\"2\" "
          "rx=\"3\"/>\n"
          "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
          "stroke=\"#ff3b30\" stroke-width=\"3\"/>\n"
          "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"4\" fill=\"#111111\"/>\n",
          pad_l - 12.0,
          cy + 5.0,
          xml_escape(st.name),
          map_x(st.v_min),
          cy,
          map_x(st.v_max),
          cy,
          map_x(st.v_min),
          cy - 12.0,
          map_x(st.v_min),
          cy + 12.0,
          map_x(st.v_max),
          cy - 12.0,
          map_x(st.v_max),
          cy + 12.0,
          map_x(st.q25),
          cy - 18.0,
          std::max(2.0, map_x(st.q75) - map_x(st.q25)),
          hex,
          hex,
          map_x(st.med),
          cy - 18.0,
          map_x(st.med),
          cy + 18.0,
          map_x(st.mean),
          cy
        );
      }
      std::format_to(
        out,
        "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
        "stroke=\"#111111\" stroke-width=\"2\"/>\n"
        "</svg>\n",
        pad_l,
        axis_y,
        W - pad_r,
        axis_y
      );
      if(auto res = write_svg_file(*file_res, svg); !res)
        return std::unexpected(std::move(res.error()));
    }
    return RuntimeValue{true};
  }

  auto nums_res = extract_clean_nums(args, "input");
  if(!nums_res)
    return std::unexpected(std::move(nums_res.error()));
  auto& nums = *nums_res;
  std::ranges::sort(nums);

  double const v_min{nums.front()};
  double const q25{sorted_q(nums, 0.25)};
  double const med{sorted_q(nums, 0.50)};
  double const q75{sorted_q(nums, 0.75)};
  double const v_max{nums.back()};
  double const mean{std::accumulate(nums.begin(), nums.end(), 0.0) /
                    static_cast<double>(nums.size())};

  constexpr auto W_CHARS = 52UZ;
  double const span{(v_max > v_min) ? (v_max - v_min) : 1.0};
  auto pos_of = [&](double v) {
    return static_cast<std::size_t>(
      std::round(((v - v_min) / span) * static_cast<double>(W_CHARS - 1UZ))
    );
  };

  if(*show_res) {
    bool const use_color{*color_res};
    std::string_view box_col = use_color ? ANSI_BLUE : "";
    std::string_view med_col = use_color ? ANSI_RED : "";
    std::string_view rst_col = use_color ? ANSI_RESET : "";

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

    print_centered_header(*title_res, "", W_CHARS + 8UZ, use_color);
    std::println("    {}{}{}", box_col, line, rst_col);
    std::println(
      "    Min: {:g} | Q25: {:g} | {}Median: {:g}{} | Mean: {:.2f} | Q75: {:g} "
      "| Max: {:g}\n",
      v_min,
      q25,
      med_col,
      med,
      rst_col,
      mean,
      q75,
      v_max
    );
  }

  if(!file_res->empty()) {
    constexpr double W{800.0};
    constexpr double H{300.0};
    constexpr double pad_l{70.0};
    constexpr double pad_r{70.0};
    constexpr double plot_w{W - pad_l - pad_r};
    auto map_x = [&](double v) {
      return pad_l + (((v - v_min) / span) * plot_w);
    };

    std::string const svg{std::format(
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
      "fill=\"#eff6ff\" stroke=\"#111111\" stroke-width=\"2\" rx=\"4\"/>\n"
      "  <line x1=\"{:.1f}\" y1=\"105\" x2=\"{:.1f}\" y2=\"195\" "
      "stroke=\"#ff3b30\" stroke-width=\"3.5\"/>\n"
      "  <circle cx=\"{:.1f}\" cy=\"150\" r=\"4.5\" fill=\"#111111\"/>\n"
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
      map_x(mean),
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
    )};

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

[[nodiscard]] auto plot_heatmap_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const title_res = get_opt_typed<StringType>(args, "title", "Heatmap");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  Eigen::MatrixXd mat{};
  std::vector<std::string> labels{};

  if(auto const* m_ptr = std::get_if<MatrixType>(*input_res)) {
    mat = **m_ptr;
  } else if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto const col_df =
      (*df_ptr)->has_collected() ? *df_ptr : (*df_ptr)->collect().value();
    auto const& cnames = col_df->get_col_names();
    auto const rows = static_cast<Eigen::Index>(col_df->get_row_count());
    auto const cols = static_cast<Eigen::Index>(col_df->get_col_count());
    mat.resize(rows, cols);
    for(Eigen::Index c = 0; c < cols; ++c) {
      labels.push_back(cnames[static_cast<std::size_t>(c)]);
      auto span =
        col_df->get_column(cnames[static_cast<std::size_t>(c)]).value();
      for(Eigen::Index r = 0; r < rows; ++r) {
        if(
          auto const* n =
            std::get_if<NumericType>(&span[static_cast<std::size_t>(r)])
        )
          mat(r, c) = *n;
        else
          return make_error(
            ErrorCode::InvalidArgumentType,
            "plot_heatmap dataframe must contain only numeric columns."
          );
      }
    }
  } else {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "plot_heatmap 'input' must be a matrix or dataframe."
    );
  }

  if(
    auto const lbl_it = args.find("labels");
    lbl_it != args.end() && !std::holds_alternative<NaType>(lbl_it->second)
  ) {
    if(auto const* arr = std::get_if<ArrayType>(&lbl_it->second)) {
      labels.clear();
      for(auto const& item : (*arr)->get_vec())
        labels.push_back(to_string(item));
    }
  }

  auto const rows = mat.rows();
  auto const cols = mat.cols();
  double v_min{mat.minCoeff()};
  double v_max{mat.maxCoeff()};
  if(v_min >= -1.0 && v_max <= 1.0 && v_min < 0.0) {
    v_min = -1.0;
    v_max = 1.0;
  } else if(v_min == v_max) {
    v_min -= 1.0;
    v_max += 1.0;
  }

  auto val_to_rgb = [&](double v) -> std::tuple<int, int, int> {
    double const t{std::clamp((v - v_min) / (v_max - v_min), 0.0, 1.0)};
    if(t < 0.5) {
      double const u{t * 2.0};
      auto const r = static_cast<int>(std::round(37.0 + (u * (248.0 - 37.0))));
      auto const g = static_cast<int>(std::round(99.0 + (u * (250.0 - 99.0))));
      auto const b =
        static_cast<int>(std::round(235.0 + (u * (252.0 - 235.0))));
      return {r, g, b};
    }
    double const u{(t - 0.5) * 2.0};
    auto const r = static_cast<int>(std::round(248.0 + (u * (255.0 - 248.0))));
    auto const g = static_cast<int>(std::round(250.0 + (u * (59.0 - 250.0))));
    auto const b = static_cast<int>(std::round(252.0 + (u * (48.0 - 252.0))));
    return {r, g, b};
  };

  if(*show_res) {
    bool const use_color{*color_res};
    auto const table_w = 14UZ + (static_cast<std::size_t>(cols) * 10UZ);
    std::string const h_title{
      std::format("{} ({}x{})", *title_res, rows, cols)};
    print_centered_header(h_title, "", table_w, use_color);

    if(!labels.empty()) {
      std::print("  {:>12} ", "");
      for(Eigen::Index c = 0; c < cols; ++c) {
        std::string lbl{static_cast<std::size_t>(c) < labels.size()
                          ? labels[static_cast<std::size_t>(c)]
                          : std::format("C{}", c)};
        if(lbl.size() > 8UZ)
          lbl.resize(8UZ);
        std::print("{:>9} ", lbl);
      }
      std::println("");
    }
    for(Eigen::Index r = 0; r < rows; ++r) {
      std::string r_lbl{static_cast<std::size_t>(r) < labels.size()
                          ? labels[static_cast<std::size_t>(r)]
                          : std::format("R{}", r)};
      if(r_lbl.size() > 11UZ)
        r_lbl.resize(11UZ);
      std::print("  {:>12} ", r_lbl);
      for(Eigen::Index c = 0; c < cols; ++c) {
        double const v{clean_zero(mat(r, c))};
        if(use_color) {
          auto const [cr, cg, cb] = val_to_rgb(v);
          double const lum{(0.299 * cr) + (0.587 * cg) + (0.114 * cb)};
          std::string_view fg =
            (lum > 150.0) ? "\033[38;2;17;17;17m" : "\033[38;2;255;255;255m";
          std::print(
            "\033[48;2;{};{};{}m{}{:>8.3f} {} ", cr, cg, cb, fg, v, ANSI_RESET
          );
        } else {
          std::print("{:>8.3f}  ", v);
        }
      }
      std::println("");
    }
    std::println("");
  }

  if(!file_res->empty()) {
    constexpr double W{760.0};
    constexpr double H{650.0};
    constexpr double pad_l{120.0};
    constexpr double pad_r{40.0};
    constexpr double pad_t{70.0};
    constexpr double pad_b{80.0};
    constexpr double plot_w{W - pad_l - pad_r};
    constexpr double plot_h{H - pad_t - pad_b};
    double const cell_w{plot_w / static_cast<double>(cols)};
    double const cell_h{plot_h / static_cast<double>(rows)};

    std::string svg{};
    svg.reserve(8192);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"36\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"{:.1f}\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      svg_title_size(*title_res, W),
      xml_escape(*title_res)
    );

    for(Eigen::Index r = 0; r < rows; ++r) {
      std::string const r_lbl{
        static_cast<std::size_t>(r) < labels.size()
          ? xml_escape(labels[static_cast<std::size_t>(r)])
          : std::format("R{}", r)};
      double const cy{pad_t + (static_cast<double>(r) * cell_h)};
      std::format_to(
        out,
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "font-weight=\"bold\" "
        "fill=\"#1e293b\">{}</text>\n",
        pad_l - 10.0,
        cy + (cell_h * 0.5) + 4.0,
        r_lbl
      );

      for(Eigen::Index c = 0; c < cols; ++c) {
        double const cx{pad_l + (static_cast<double>(c) * cell_w)};
        double const v{clean_zero(mat(r, c))};
        auto const [cr, cg, cb] = val_to_rgb(v);
        double const lum{(0.299 * cr) + (0.587 * cg) + (0.114 * cb)};
        std::string_view text_col = (lum > 150.0) ? "#111111" : "#ffffff";

        std::format_to(
          out,
          "  <rect x=\"{:.1f}\" y=\"{:.1f}\" width=\"{:.1f}\" "
          "height=\"{:.1f}\" fill=\"rgb({},{},{})\" stroke=\"#ffffff\" "
          "stroke-width=\"2\" rx=\"4\"/>\n"
          "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
          "font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\" "
          "fill=\"{}\">{:.3f}</text>\n",
          cx,
          cy,
          cell_w,
          cell_h,
          cr,
          cg,
          cb,
          cx + (cell_w * 0.5),
          cy + (cell_h * 0.5) + 5.0,
          text_col,
          v
        );
      }
    }

    for(Eigen::Index c = 0; c < cols; ++c) {
      std::string const c_lbl{
        static_cast<std::size_t>(c) < labels.size()
          ? xml_escape(labels[static_cast<std::size_t>(c)])
          : std::format("C{}", c)};
      double const cx{pad_l + (static_cast<double>(c) * cell_w) +
                      (cell_w * 0.5)};
      std::format_to(
        out,
        "  <text x=\"{:.1f}\" y=\"{:.1f}\" text-anchor=\"middle\" "
        "font-family=\"monospace\" font-size=\"12\" font-weight=\"bold\" "
        "fill=\"#1e293b\">{}</text>\n",
        cx,
        pad_t + plot_h + 26.0,
        c_lbl
      );
    }

    std::format_to(out, "</svg>\n");
    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  return RuntimeValue{true};
}

[[nodiscard]] auto plot_qq_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto nums_res = extract_clean_nums(args, "input");
  if(!nums_res)
    return std::unexpected(std::move(nums_res.error()));
  auto& sample = *nums_res;
  std::ranges::sort(sample);

  auto const title_res =
    get_opt_typed<StringType>(args, "title", "Normal Q-Q Plot");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  auto const xlab_res =
    get_opt_typed<StringType>(args, "xlabel", "Theoretical Quantiles (Z)");
  if(!xlab_res)
    return std::unexpected(std::move(xlab_res.error()));
  auto const ylab_res =
    get_opt_typed<StringType>(args, "ylabel", "Standardized Sample Quantiles");
  if(!ylab_res)
    return std::unexpected(std::move(ylab_res.error()));

  auto const n = sample.size();
  auto const n_d = static_cast<double>(n);
  double const mean{std::accumulate(sample.begin(), sample.end(), 0.0) / n_d};
  double sq{0.0};
  for(double const x : sample)
    sq += (x - mean) * (x - mean);
  double const sd{(n > 1UZ) ? std::sqrt(sq / (n_d - 1.0)) : 1.0};

  boost::math::normal_distribution<double> const std_norm{0.0, 1.0};
  auto theo_arr = std::make_shared<Array>();
  auto samp_arr = std::make_shared<Array>();

  for(auto i = 0UZ; i < n; ++i) {
    double const p{(static_cast<double>(i) + 0.5) / n_d};
    double const z{boost::math::quantile(std_norm, p)};
    theo_arr->push(RuntimeValue{z});
    samp_arr->push(RuntimeValue{sd > 0.0 ? ((sample[i] - mean) / sd) : 0.0});
  }

  ArgsMap scatter_args{};
  scatter_args["x"] = RuntimeValue{std::move(theo_arr)};
  scatter_args["y"] = RuntimeValue{std::move(samp_arr)};
  scatter_args["title"] = RuntimeValue{*title_res};
  scatter_args["xlabel"] = RuntimeValue{*xlab_res};
  scatter_args["ylabel"] = RuntimeValue{*ylab_res};
  scatter_args["trendline"] = RuntimeValue{true};
  scatter_args["file"] = RuntimeValue{*file_res};
  scatter_args["show"] = RuntimeValue{*show_res};
  scatter_args["color"] = RuntimeValue{*color_res};
  return plot_scatter_fn(scatter_args);
}

[[nodiscard]] auto plot_residuals_fn(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  std::string_view model_key = args.contains("model") ? "model" : "input";
  auto const model_res = get_req_typed<DictType>(args, model_key);
  if(!model_res)
    return std::unexpected(std::move(model_res.error()));
  auto const title_res =
    get_opt_typed<StringType>(args, "title", "Residuals vs Fitted");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const xlab_res =
    get_opt_typed<StringType>(args, "xlabel", "Fitted Values (Y_hat)");
  if(!xlab_res)
    return std::unexpected(std::move(xlab_res.error()));
  auto const ylab_res =
    get_opt_typed<StringType>(args, "ylabel", "Residuals (e)");
  if(!ylab_res)
    return std::unexpected(std::move(ylab_res.error()));
  auto const sub_res = get_opt_typed<StringType>(
    args, "subtitle", "Zero-Error Reference Line: e = 0.00"
  );
  if(!sub_res)
    return std::unexpected(std::move(sub_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  auto const& model = **model_res;
  auto const fit_val = model->get("fitted");
  auto const res_val = model->get("residuals");
  auto const* fit_mat = std::get_if<MatrixType>(&fit_val);
  auto const* res_mat = std::get_if<MatrixType>(&res_val);

  if(!fit_mat || !res_mat || (*fit_mat)->rows() != (*res_mat)->rows()) {
    return make_error(
      ErrorCode::InvalidArgumentType,
      "model dict must contain 'fitted' and 'residuals' matrices."
    );
  }

  auto fit_arr = std::make_shared<Array>();
  auto res_arr = std::make_shared<Array>();
  for(Eigen::Index i = 0; i < (*fit_mat)->rows(); ++i) {
    fit_arr->push(RuntimeValue{(**fit_mat)(i, 0)});
    res_arr->push(RuntimeValue{(**res_mat)(i, 0)});
  }

  ArgsMap scatter_args{};
  scatter_args["x"] = RuntimeValue{std::move(fit_arr)};
  scatter_args["y"] = RuntimeValue{std::move(res_arr)};
  scatter_args["title"] = RuntimeValue{*title_res};
  scatter_args["xlabel"] = RuntimeValue{*xlab_res};
  scatter_args["ylabel"] = RuntimeValue{*ylab_res};
  scatter_args["subtitle"] = RuntimeValue{*sub_res};
  scatter_args["trendline"] = RuntimeValue{true};
  scatter_args["file"] = RuntimeValue{*file_res};
  scatter_args["show"] = RuntimeValue{*show_res};
  scatter_args["color"] = RuntimeValue{*color_res};
  return plot_scatter_fn(scatter_args);
}

[[nodiscard]] auto plot_roc_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const act_res = extract_clean_nums(args, "actual");
  if(!act_res)
    return std::unexpected(std::move(act_res.error()));
  auto const prd_res = extract_clean_nums(args, "predicted");
  if(!prd_res)
    return std::unexpected(std::move(prd_res.error()));
  auto const title_res = get_opt_typed<StringType>(args, "title", "ROC Curve");
  if(!title_res)
    return std::unexpected(std::move(title_res.error()));
  auto const xlab_res =
    get_opt_typed<StringType>(args, "xlabel", "1 - Specificity (FPR)");
  if(!xlab_res)
    return std::unexpected(std::move(xlab_res.error()));
  auto const ylab_res =
    get_opt_typed<StringType>(args, "ylabel", "Sensitivity (TPR)");
  if(!ylab_res)
    return std::unexpected(std::move(ylab_res.error()));
  auto const file_res = get_opt_typed<StringType>(args, "file", "");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));
  auto const show_res = get_opt_typed<BooleanType>(args, "show", true);
  if(!show_res)
    return std::unexpected(std::move(show_res.error()));
  auto const color_res = get_opt_typed<BooleanType>(args, "color", true);
  if(!color_res)
    return std::unexpected(std::move(color_res.error()));

  auto const& y_true = *act_res;
  auto const& y_score = *prd_res;
  if(y_true.size() != y_score.size() || y_true.size() < 2UZ) {
    return make_error(
      ErrorCode::DimensionMismatch,
      "plot_roc 'actual' ({}) and 'predicted' ({}) must have equal length >= "
      "2.",
      y_true.size(),
      y_score.size()
    );
  }

  auto const n = y_true.size();
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0UZ);
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
    return y_score[a] > y_score[b];
  });

  double total_pos{0.0};
  double total_neg{0.0};
  for(double const y : y_true) {
    if(y >= 0.5)
      total_pos += 1.0;
    else
      total_neg += 1.0;
  }
  if(total_pos <= 0.0 || total_neg <= 0.0) {
    return make_error(
      ErrorCode::InvalidArgumentValue,
      "plot_roc requires both positive and negative actual labels."
    );
  }

  std::vector<double> fpr_vec{0.0};
  std::vector<double> tpr_vec{0.0};
  std::vector<double> thr_vec{y_score[order.front()] + 1.0};

  double tp{0.0};
  double fp{0.0};
  auto i = 0UZ;
  while(i < n) {
    double const curr_score = y_score[order[i]];
    while(i < n && y_score[order[i]] == curr_score) {
      if(y_true[order[i]] >= 0.5)
        tp += 1.0;
      else
        fp += 1.0;
      ++i;
    }
    fpr_vec.push_back(fp / total_neg);
    tpr_vec.push_back(tp / total_pos);
    thr_vec.push_back(curr_score);
  }

  double auc{0.0};
  double best_j{-1.0};
  double best_thr{0.5};
  double best_fpr{0.0};
  double best_tpr{0.0};

  for(auto k = 0UZ; k < fpr_vec.size(); ++k) {
    if(k > 0UZ) {
      double const dx = fpr_vec[k] - fpr_vec[k - 1UZ];
      double const avg_y = 0.5 * (tpr_vec[k] + tpr_vec[k - 1UZ]);
      auc += dx * avg_y;
    }
    double const j_stat = tpr_vec[k] - fpr_vec[k];
    if(j_stat > best_j) {
      best_j = j_stat;
      best_thr = thr_vec[k];
      best_fpr = fpr_vec[k];
      best_tpr = tpr_vec[k];
    }
  }

  std::string const sub_text = std::format(
    "AUC = {:.4f} | Optimal Threshold = {:.4f} (Youden J = {:.4f})",
    auc,
    best_thr,
    best_j
  );

  if(*show_res) {
    bool const use_color = *color_res;
    constexpr auto CW = 56UZ;
    constexpr auto CH = 16UZ;
    BrailleCanvas canvas(CW, CH);
    auto const pw = static_cast<int>(canvas.pixel_width() - 1UZ);
    auto const ph = static_cast<int>(canvas.pixel_height() - 1UZ);

    // Random guess diagonal (TPR = FPR)
    canvas.draw_line(0, ph, pw, 0, 5U);

    // ROC Curve segments
    for(auto k = 1UZ; k < fpr_vec.size(); ++k) {
      auto const x0 = static_cast<int>(std::round(fpr_vec[k - 1UZ] * pw));
      auto const y0 = ph - static_cast<int>(std::round(tpr_vec[k - 1UZ] * ph));
      auto const x1 = static_cast<int>(std::round(fpr_vec[k] * pw));
      auto const y1 = ph - static_cast<int>(std::round(tpr_vec[k] * ph));
      canvas.draw_line(x0, y0, x1, y1, 1U);
    }

    print_centered_header(*title_res, sub_text, CW + 12UZ, use_color);
    for(auto r = 0UZ; r < CH; ++r) {
      if(r == 0UZ)
        std::print("  {:>8.2f} ┤", 1.0);
      else if(r == CH / 2UZ)
        std::print("  {:>8.2f} ┤", 0.5);
      else if(r + 1UZ == CH)
        std::print("  {:>8.2f} ┤", 0.0);
      else
        std::print("           │");
      std::println("{}", canvas.render_row(r, use_color));
    }
    std::println("           └{:─<{}}┘", "", CW);
    std::println("            {:<26}{:>30}\n", "0.00 (FPR)", "1.00");
  }

  if(!file_res->empty()) {
    constexpr double W{780.0};
    constexpr double H{540.0};
    constexpr double pad_l{85.0};
    constexpr double pad_r{45.0};
    constexpr double pad_t{78.0};
    constexpr double pad_b{75.0};
    constexpr double plot_w{W - pad_l - pad_r};
    constexpr double plot_h{H - pad_t - pad_b};

    auto map_x = [&](double x) { return pad_l + (x * plot_w); };
    auto map_y = [&](double y) { return (pad_t + plot_h) - (y * plot_h); };

    std::string svg{};
    svg.reserve(6144);
    auto out = std::back_inserter(svg);
    std::format_to(
      out,
      "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" "
      "width=\"{}\" height=\"{}\">\n"
      "  <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\" rx=\"8\"/>\n"
      "  <text x=\"{}\" y=\"32\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"{:.1f}\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n"
      "  <text x=\"{}\" y=\"54\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
      "fill=\"#475569\">{}</text>\n",
      W,
      H,
      W,
      H,
      W * 0.5,
      svg_title_size(*title_res, W),
      xml_escape(*title_res),
      W * 0.5,
      xml_escape(sub_text)
    );

    for(int g{0}; g <= 4; ++g) {
      double const frac = static_cast<double>(g) / 4.0;
      double const gx = map_x(frac);
      double const gy = map_y(frac);
      std::format_to(
        out,
        "  <line x1=\"{}\" y1=\"{:.1f}\" x2=\"{}\" y2=\"{:.1f}\" "
        "stroke=\"#e2e8f0\" stroke-dasharray=\"4,4\"/>\n"
        "  <line x1=\"{:.1f}\" y1=\"{}\" x2=\"{:.1f}\" y2=\"{}\" "
        "stroke=\"#f1f5f9\"/>\n"
        "  <text x=\"{}\" y=\"{:.1f}\" text-anchor=\"end\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "fill=\"#475569\">{:.2f}</text>\n"
        "  <text x=\"{:.1f}\" y=\"{}\" text-anchor=\"middle\" "
        "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"13\" "
        "fill=\"#475569\">{:.2f}</text>\n",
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
        frac,
        gx,
        pad_t + plot_h + 22.0,
        frac
      );
    }

    std::format_to(
      out,
      "  <line x1=\"{:.1f}\" y1=\"{:.1f}\" x2=\"{:.1f}\" y2=\"{:.1f}\" "
      "stroke=\"#94a3b8\" stroke-width=\"2\" stroke-dasharray=\"6,4\"/>\n",
      map_x(0.0),
      map_y(0.0),
      map_x(1.0),
      map_y(1.0)
    );

    std::string poly_pts{};
    for(auto k = 0UZ; k < fpr_vec.size(); ++k) {
      poly_pts +=
        std::format("{:.1f},{:.1f} ", map_x(fpr_vec[k]), map_y(tpr_vec[k]));
    }
    std::format_to(
      out,
      "  <polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"3\" "
      "points=\"{}\"/>\n"
      "  <circle cx=\"{:.1f}\" cy=\"{:.1f}\" r=\"5.5\" fill=\"#ff3b30\" "
      "stroke=\"#ffffff\" stroke-width=\"1.5\"/>\n"
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#111111\" "
      "stroke-width=\"2\"/>\n"
      "  <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"15\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\">{}</text>\n"
      "  <text x=\"22\" y=\"{}\" text-anchor=\"middle\" "
      "font-family=\"Segoe UI, Arial, sans-serif\" font-size=\"15\" "
      "font-weight=\"bold\" "
      "fill=\"#111111\" transform=\"rotate(-90 22 {})\">{}</text>\n"
      "</svg>\n",
      poly_pts,
      map_x(best_fpr),
      map_y(best_tpr),
      pad_l,
      pad_t,
      pad_l,
      pad_t + plot_h,
      pad_l,
      pad_t + plot_h,
      W - pad_r,
      pad_t + plot_h,
      pad_l + (plot_w * 0.5),
      H - 16.0,
      xml_escape(*xlab_res),
      pad_t + (plot_h * 0.5),
      pad_t + (plot_h * 0.5),
      xml_escape(*ylab_res)
    );

    if(auto res = write_svg_file(*file_res, svg); !res)
      return std::unexpected(std::move(res.error()));
  }

  auto fpr_arr = std::make_shared<Array>();
  auto tpr_arr = std::make_shared<Array>();
  auto thr_arr = std::make_shared<Array>();
  for(auto k = 0UZ; k < fpr_vec.size(); ++k) {
    fpr_arr->push(RuntimeValue{fpr_vec[k]});
    tpr_arr->push(RuntimeValue{tpr_vec[k]});
    thr_arr->push(RuntimeValue{thr_vec[k]});
  }

  auto res = std::make_shared<Dict>();
  res->set("auc", RuntimeValue{auc});
  res->set("optimal_threshold", RuntimeValue{best_thr});
  res->set("youden_j", RuntimeValue{best_j});
  res->set("fpr", RuntimeValue{std::move(fpr_arr)});
  res->set("tpr", RuntimeValue{std::move(tpr_arr)});
  res->set("thresholds", RuntimeValue{std::move(thr_arr)});
  return RuntimeValue{std::move(res)};
}

} // namespace state::builtins::plot