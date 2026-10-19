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

[[nodiscard]] auto read_csv_fn(ArgsMap const& args) -> RuntimeValue {
  if(!args.contains("file")) {
    throw std::runtime_error("read_csv error: 'file' path is required.");
  }
  auto const filepath = std::get<StringType>(args.at("file"));

  auto table_res = ccssvv::open_table(std::filesystem::path(filepath));
  if(!table_res.has_value()) {
    throw std::runtime_error(
      std::format("read_csv error: Failed to open/parse '{}'.", filepath)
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
    return RuntimeValue{df};
  }

  std::vector<std::vector<RuntimeValue>> columns_data(headers.size());

  for(auto const& row_res : table.rows()) {
    if(!row_res.has_value()) {
      continue;
    }

    auto const& row = row_res.value();

    for(auto col_idx{0UZ}; col_idx < headers.size(); ++col_idx) {
      auto const field_opt = row.field(col_idx);

      if(!field_opt.has_value()) {
        columns_data[col_idx].push_back(NaType{});
        continue;
      }
      auto cell_str = std::string{field_opt->unescape_into(scratch)};

      cell_str.erase(0, cell_str.find_first_not_of(" \r\n\t"));
      cell_str.erase(cell_str.find_last_not_of(" \r\n\t") + 1);

      if(cell_str.empty() || cell_str == "NA" || cell_str == "na") {
        columns_data[col_idx].push_back(NaType{});
      } else {
        try {
          std::size_t pos{};
          // TODO: use std::from_chars.
          auto val = std::stod(cell_str, &pos);
          if(pos == cell_str.length()) {
            columns_data[col_idx].push_back(val);
          } else {
            columns_data[col_idx].push_back(StringType{cell_str});
          }
        } catch(...) {
          columns_data[col_idx].push_back(StringType{cell_str});
        }
      }
    }
  }

  for(auto i{0UZ}; i < headers.size(); ++i) {
    df->add_column(headers[i], std::move(columns_data[i]));
  }

  return RuntimeValue{df};
}

} // namespace state::builtins::io