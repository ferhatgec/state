// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Core>
export module state:types;

import std;

export namespace state::runtime_value {
struct Callable;
} // namespace state::runtime_value

export namespace state::data_structs {
class DataFrame;
class Dict;
class Array;
} // namespace state::data_structs

export namespace state {
using NaType = std::monostate;
using NumericType = double;
using StringType = std::string;
using BooleanType = bool;
using DataFrameType = std::shared_ptr<data_structs::DataFrame>;
using DictType = std::shared_ptr<data_structs::Dict>;
using ArrayType = std::shared_ptr<data_structs::Array>;
using LambdaType = std::shared_ptr<runtime_value::Callable>;
using MatrixType = std::shared_ptr<Eigen::MatrixXd>;
} // namespace state