// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module types;

import std;

namespace state::runtime_value {
class DataFrame;
class Dict;
class Array;
struct Callable;
} // namespace state::runtime_value

export namespace state {
using NaType = std::monostate;
using NumericType = double;
using StringType = std::string;
using BooleanType = bool;
using DataFrameType = std::shared_ptr<runtime_value::DataFrame>;
using DictType = std::shared_ptr<runtime_value::Dict>;
using ArrayType = std::shared_ptr<runtime_value::Array>;
using LambdaType = std::shared_ptr<runtime_value::Callable>;
} // namespace state