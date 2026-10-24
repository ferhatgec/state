// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module builtins:io;

import std;
import state;
import ccssvv;

using namespace state::runtime_value;
using namespace state::data_structs;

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

} // namespace state::builtins::io