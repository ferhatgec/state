// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module type_flag;
import std;

export namespace state {
using MaskType = std::uint16_t;

// all type information is stored as an unsigned 16-bit integer.
enum class TypeFlag : MaskType {
  None = 0,
  Numeric = 1U << 0U,
  String = 1U << 1U,
  Bool = 1U << 2U,
  Dataframe = 1U << 3U,
  Dict = 1U << 4U,
  Array = 1U << 5U,
  Na = 1U << 6U,
  Func = 1U << 7U,
  Matrix = 1U << 8U,
  Any = static_cast<MaskType>(Numeric) | static_cast<MaskType>(String) |
    static_cast<MaskType>(Bool) | static_cast<MaskType>(Dataframe) |
    static_cast<MaskType>(Dict) | static_cast<MaskType>(Array) |
    static_cast<MaskType>(Na) | static_cast<MaskType>(Func) |
    static_cast<MaskType>(Matrix),
};

struct TypeMapping {
  TypeFlag flag{TypeFlag::None};
  std::string_view name;
};

constexpr auto TYPE_NAMES = std::to_array<TypeMapping>(
  {{.flag = TypeFlag::Numeric, .name = "numeric"},
   {.flag = TypeFlag::String, .name = "string"},
   {.flag = TypeFlag::Bool, .name = "bool"},
   {.flag = TypeFlag::Dataframe, .name = "dataframe"},
   {.flag = TypeFlag::Dict, .name = "dict"},
   {.flag = TypeFlag::Array, .name = "array"},
   {.flag = TypeFlag::Na, .name = "na"},
   {.flag = TypeFlag::Func, .name = "func"},
   {.flag = TypeFlag::Matrix, .name = "matrix"}}
);

[[nodiscard]] consteval auto get_type_string(TypeFlag type) noexcept
  -> std::string_view {
  for(auto const& [flag, str] : TYPE_NAMES) {
    if(type == flag)
      return str;
  }
  return "unknown_type";
}

// calculates max possible value with all types combined.
// actually if all types combined it should be any,
// so size should be any-na which could be reduced by 2
[[nodiscard]] consteval auto max_possible_length() noexcept -> std::size_t {
  auto total_len = 0UZ;
  for(auto const& [flag, name] : TYPE_NAMES) {
    total_len += name.length() + 1; // '|' separator
  }
  return total_len > 0 ? total_len - 1 : 0; // remove the final extra '|'
}

[[nodiscard]] auto mask_to_string(MaskType mask) -> std::string {
  mask &= std::to_underlying(TypeFlag::Any);
  if(mask == std::to_underlying(TypeFlag::Any))
    return "any";
  if(mask == std::to_underlying(TypeFlag::Na))
    return "na";
  if(mask == std::to_underlying(TypeFlag::None))
    return "unknown_type";

  std::string result;
  result.reserve(max_possible_length());
  for(auto const& [flag, name] : TYPE_NAMES) {
    if(mask & std::to_underlying(flag)) {
      if(!result.empty())
        result += '|';
      result += name;
    }
  }
  return result.empty() ? "unknown_type" : result;
}

[[nodiscard]] constexpr auto operator|(TypeFlag lhs, TypeFlag rhs) noexcept
  -> MaskType {
  return std::to_underlying(lhs) | std::to_underlying(rhs);
}

[[nodiscard]] constexpr auto operator|(MaskType lhs, TypeFlag rhs) noexcept
  -> MaskType {
  return lhs | std::to_underlying(rhs);
}
} // namespace state
