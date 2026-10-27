// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
export module builtins:io;

import std;
import state;
import ccssvv;

using namespace state::runtime_value;
using namespace state::data_structs;

namespace state::builtins::io {
namespace {
[[nodiscard]] auto csv_escape(std::string_view s) -> std::string {
  if(s.find_first_of(",\"\r\n") == std::string_view::npos) {
    return std::string{s};
  }
  std::string out = "\"";
  for(char const c : s) {
    if(c == '"')
      out += "\"\"";
    else
      out.push_back(c);
  }
  out.push_back('"');
  return out;
}
} // namespace
} // namespace state::builtins::io

export namespace state::builtins::io {

[[nodiscard]] auto read_csv_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto filepath_res = get_req_typed<StringType>(args, "file");
  if(!filepath_res)
    return std::unexpected(std::move(filepath_res.error()));
  auto const& filepath = **filepath_res;

  auto table_res = ccssvv::open_table(std::filesystem::path(filepath));
  if(!table_res.has_value()) {
    return make_error(
      ErrorCode::IoError, "failed to open/parse CSV file '{}'.", filepath
    );
  }

  auto& table = table_res.value();
  auto df = std::make_shared<DataFrame>();

  std::vector<std::string> headers;
  std::string scratch;
  for(auto const field : table.headers()) {
    headers.emplace_back(field.unescape_into(scratch));
  }
  if(headers.empty()) {
    return RuntimeValue{std::move(df)};
  }

  std::vector<std::vector<RuntimeValue>> columns_data(headers.size());

  for(auto const& row_res : table.rows()) {
    if(!row_res.has_value()) {
      continue;
    }

    auto const& row = row_res.value();

    for(auto col_idx = 0UZ; col_idx < headers.size(); ++col_idx) {
      auto const field_opt = row.field(col_idx);

      if(!field_opt.has_value()) {
        columns_data[col_idx].emplace_back(NaType{});
        continue;
      }

      std::string_view cell_sv = field_opt->unescape_into(scratch);
      // zero-allocation trim on string_view
      auto const first = cell_sv.find_first_not_of(" \r\n\t");
      if(first == std::string_view::npos) {
        columns_data[col_idx].emplace_back(NaType{});
        continue;
      }
      auto const last = cell_sv.find_last_not_of(" \r\n\t");
      cell_sv = cell_sv.substr(first, last - first + 1);

      if(cell_sv == "NA" || cell_sv == "na") {
        columns_data[col_idx].emplace_back(NaType{});
      } else {
        double val{};
        auto const [ptr, ec] =
          std::from_chars(cell_sv.data(), cell_sv.data() + cell_sv.size(), val);
        if(ec == std::errc{} && ptr == cell_sv.data() + cell_sv.size()) {
          columns_data[col_idx].emplace_back(val);
        } else {
          // allocate std::string ONLY when the cell is genuinely a string
          columns_data[col_idx].emplace_back(StringType{cell_sv});
        }
      }
    }
  }

  for(auto i = 0UZ; i < headers.size(); ++i) {
    if(
      auto res = df->add_column(headers[i], std::move(columns_data[i])); !res
    ) {
      return std::unexpected(std::move(res.error()));
    }
  }

  return RuntimeValue{std::move(df)};
}

[[nodiscard]] auto write_csv_fn(ArgsMap const& args) -> Expected<RuntimeValue> {
  auto const input_res = get_req_arg(args, "input");
  if(!input_res)
    return std::unexpected(std::move(input_res.error()));
  auto const file_res = get_req_typed<StringType>(args, "file");
  if(!file_res)
    return std::unexpected(std::move(file_res.error()));

  auto const& filepath = **file_res;
  std::ofstream ofs(filepath, std::ios::out | std::ios::trunc);
  if(!ofs.is_open()) {
    return make_error(
      ErrorCode::IoError, "failed to open file '{}' for writing CSV.", filepath
    );
  }

  if(auto const* df_ptr = std::get_if<DataFrameType>(*input_res)) {
    auto const col_df_res = (*df_ptr)->has_collected()
                              ? Expected<DataFrameType>{*df_ptr}
                              : (*df_ptr)->collect();
    if(!col_df_res)
      return std::unexpected(std::move(col_df_res.error()));
    auto const& df = *col_df_res;

    auto const& col_names = df->get_col_names();
    for(auto c = 0UZ; c < col_names.size(); ++c) {
      ofs << csv_escape(col_names[c]);
      if(c + 1UZ < col_names.size())
        ofs << ',';
    }
    ofs << '\n';

    auto const rows = df->get_row_count();
    for(auto r = 0UZ; r < rows; ++r) {
      for(auto c = 0UZ; c < col_names.size(); ++c) {
        auto const& val = df->get_column(col_names[c]).value()[r];
        if(std::holds_alternative<NaType>(val)) {
          ofs << "NA";
        } else {
          ofs << csv_escape(to_string(val));
        }
        if(c + 1UZ < col_names.size())
          ofs << ',';
      }
      ofs << '\n';
    }
    return RuntimeValue{true};
  }

  if(auto const* mat_ptr = std::get_if<MatrixType>(*input_res)) {
    auto const& mat = **mat_ptr;
    for(Eigen::Index c = 0; c < mat.cols(); ++c) {
      ofs << "col_" << c;
      if(c + 1 < mat.cols())
        ofs << ',';
    }
    ofs << '\n';
    for(Eigen::Index r = 0; r < mat.rows(); ++r) {
      for(Eigen::Index c = 0; c < mat.cols(); ++c) {
        ofs << std::format("{:g}", mat(r, c));
        if(c + 1 < mat.cols())
          ofs << ',';
      }
      ofs << '\n';
    }
    return RuntimeValue{true};
  }

  return make_error(
    ErrorCode::InvalidArgumentType,
    "write_csv 'input' must be a dataframe or matrix."
  );
}

} // namespace state::builtins::io