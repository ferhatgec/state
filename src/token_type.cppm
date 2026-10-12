// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module token_type;

import std;

export namespace state {
enum class TokenType : std::uint8_t {
  KwFunc,
  KwState,
  KwPipeline,
  KwLet,
  KwReturn,
  KwAnd,
  KwOr,
  KwNot,

  TypeAny,
  TypeNumeric,
  TypeString,
  TypeBool,
  TypeDataframe,
  TypeDict,
  TypeArray,
  TypeMatrix,
  TypeNa,

  OpAt,
  OpUnion,
  OpArrowLeft,
  OpArrowRight,
  OpAssign,
  OpPlus,
  OpMinus,
  OpMultiply,
  OpDivide,
  OpModulo,
  OpPower,
  OpGreater,
  OpLess,
  OpGreaterEqual,
  OpLessEqual,
  OpEqual,
  OpNotEqual,

  Colon,
  Comma,
  Semicolon,
  LParen,
  RParen,
  LBrace,
  RBrace,

  LitTrue,
  LitFalse,
  LitNumber,
  LitString,
  Identifier,

  Comment,
  EndOfFile,
  Illegal, // < 47
};

[[nodiscard]] constexpr auto to_string(TokenType type) noexcept
  -> std::string_view {
  using enum TokenType;
  switch(type) {
    case KwFunc:
      return "func";
    case KwState:
      return "state";
    case KwPipeline:
      return "pipeline";
    case KwLet:
      return "let";
    case KwReturn:
      return "return";
    case KwAnd:
      return "and";
    case KwOr:
      return "or";
    case KwNot:
      return "not";

    case TypeAny:
      return "any";
    case TypeNumeric:
      return "numeric";
    case TypeString:
      return "string";
    case TypeBool:
      return "bool";
    case TypeDataframe:
      return "dataframe";
    case TypeDict:
      return "dict";
    case TypeArray:
      return "array";
    case TypeMatrix:
      return "matrix";
    case TypeNa:
      return "na";

    case OpAt:
      return "@";
    case OpUnion:
      return "|";
    case OpArrowLeft:
      return "<-";
    case OpArrowRight:
      return "->";
    case OpAssign:
      return "=";
    case OpPlus:
      return "+";
    case OpMinus:
      return "-";
    case OpMultiply:
      return "*";
    case OpDivide:
      return "/";
    case OpModulo:
      return "%";
    case OpPower:
      return "**";
    case OpGreater:
      return ">";
    case OpLess:
      return "<";
    case OpGreaterEqual:
      return ">=";
    case OpLessEqual:
      return "<=";
    case OpEqual:
      return "==";
    case OpNotEqual:
      return "!=";

    case Colon:
      return ":";
    case Comma:
      return ",";
    case Semicolon:
      return ";";
    case LParen:
      return "(";
    case RParen:
      return ")";
    case LBrace:
      return "{";
    case RBrace:
      return "}";

    case LitTrue:
      return "true";
    case LitFalse:
      return "false";
    case LitNumber:
      return "<number>";
    case LitString:
      return "<string>";
    case Identifier:
      return "<identifier>";

    case Comment:
      return "<comment>";
    case EndOfFile:
      return "<EOF>";
    case Illegal:
      return "<illegal>";
  }
  return "<unknown>";
}
} // namespace state

// std::formatter for enum TokenType
template <>
struct std::formatter<state::TokenType> : std::formatter<std::string_view> {
  auto format(state::TokenType type, std::format_context& ctx) const {
    return std::formatter<std::string_view>::format(
      state::to_string(type), ctx
    );
  }
};
