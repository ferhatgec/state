// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module tokenizer;

import std;
import token_type;

export namespace state::tokenizer {
struct Token {
  TokenType type{TokenType::Illegal};
  std::string_view spelling;
  std::uint32_t line{};
  std::uint32_t column{};
};

class Tokenizer {
  using enum TokenType;
  std::string_view source_;
  std::uint32_t current_{0};
  std::uint32_t line_{1};
  std::uint32_t column_{1};

  std::uint32_t start_idx_{0};
  std::uint32_t start_col_{1};
  std::uint32_t start_line_{1};

  bool has_peeked_{false};
  Token cached_token_{};

 public:
  explicit Tokenizer(std::string_view src) noexcept : source_{src} {}
  explicit Tokenizer(std::string&&) = delete;
  auto operator=(std::string&&) -> Tokenizer& = delete;
  auto operator=(std::string const&) -> Tokenizer& = delete;

  // consumes and returns the next token
  [[nodiscard]] auto next_token() noexcept -> Token {
    if(has_peeked_) {
      has_peeked_ = false;
      return cached_token_;
    }
    return scan_token();
  }

  // looks at the next token without consuming it
  [[nodiscard]] auto peek_token() noexcept -> Token {
    if(!has_peeked_) {
      cached_token_ = scan_token();
      has_peeked_ = true;
    }
    return cached_token_;
  }

  [[nodiscard]] auto source() const noexcept -> std::string_view {
    return source_;
  }

 private:
  // TODO: char32_t for supporting Unicode code points
  //       (regarding all char accessing funcs)
  [[nodiscard]] auto peek() const noexcept -> char {
    return is_at_end() ? '\0' : source_[current_];
  }

  [[nodiscard]] auto peek_next() const noexcept -> char {
    return current_ + 1 >= source_.length() ? '\0' : source_[current_ + 1];
  }

  [[nodiscard]] auto is_at_end() const noexcept -> bool {
    return current_ >= source_.length();
  }

  [[nodiscard]] auto scan_token() noexcept -> Token {
    skip_whitespace_and_comments();

    start_idx_ = current_;
    start_col_ = column_;
    start_line_ = line_;

    if(is_at_end())
      return make_token(EndOfFile, "<EOF>");

    auto const c = advance();

    if(is_alpha(c))
      return scan_identifier_or_keyword();
    if(is_digit(c))
      return scan_number();

    switch(c) {
      case '(':
        return make_token(LParen);
      case ')':
        return make_token(RParen);
      case '{':
        return make_token(LBrace);
      case '}':
        return make_token(RBrace);
      case ',':
        return make_token(Comma);
      case ';':
        return make_token(Semicolon);
      case ':':
        return make_token(Colon);
      case '@':
        return make_token(OpAt);
      case '|':
        return make_token(OpUnion);
      case '%':
        return make_token(OpModulo);
      case '+':
        return make_token(OpPlus);
      case '/':
        return make_token(OpDivide);

      case '*':
        return match('*') ? make_token(OpPower) : make_token(OpMultiply);
      case '=':
        return match('=') ? make_token(OpEqual) : make_token(OpAssign);
      case '!':
        return match('=') ? make_token(OpNotEqual) : make_token(Illegal);

      case '<':
        if(match('='))
          return make_token(OpLessEqual);
        if(match('-'))
          return make_token(OpArrowLeft);
        return make_token(OpLess);

      case '>':
        return match('=') ? make_token(OpGreaterEqual) : make_token(OpGreater);

      case '-':
        return match('>') ? make_token(OpArrowRight) : make_token(OpMinus);

      case '"':
        return scan_string();

      default:
        return make_token(Illegal);
    }
  }

  [[nodiscard]] auto scan_identifier_or_keyword() noexcept -> Token {
    while(is_alpha_numeric(peek()))
      advance();
    std::string_view text = source_.substr(start_idx_, current_ - start_idx_);
    return make_token(resolve_keyword(text));
  }

  [[nodiscard]] auto scan_number() noexcept -> Token {
    while(is_digit(peek()))
      advance();

    if(peek() == '.' && is_digit(peek_next())) {
      advance(); // consume '.'
      while(is_digit(peek()))
        advance();
    }
    return make_token(LitNumber);
  }

  [[nodiscard]] auto scan_string() noexcept -> Token {
    while(peek() != '"' && !is_at_end()) {
      if(peek() == '\\') {
        // skip escape sequences entirely,
        // some functions parse it at runtime when necessary
        advance();
        if(is_at_end())
          break;
      }
      advance();
    }
    // unterminated string
    if(is_at_end())
      return make_token(Illegal);

    advance(); // consume closing '"'
    return make_token(LitString);
  }

  [[nodiscard]] static constexpr auto resolve_keyword(
    std::string_view text
  ) noexcept -> TokenType {
    switch(text.length()) {
      case 2:
        if(text == "or")
          return KwOr;
        if(text == "na")
          return TypeNa;
        break;
      case 3:
        if(text == "and")
          return KwAnd;
        if(text == "not")
          return KwNot;
        if(text == "any")
          return TypeAny;
        if(text == "let")
          return KwLet;
        break;
      case 4:
        if(text == "func")
          return KwFunc;
        if(text == "bool")
          return TypeBool;
        if(text == "dict")
          return TypeDict;
        if(text == "true")
          return LitTrue;
        break;
      case 5:
        if(text == "state")
          return KwState;
        if(text == "array")
          return TypeArray;
        if(text == "false")
          return LitFalse;
        break;
      case 6:
        if(text == "return")
          return KwReturn;
        if(text == "string")
          return TypeString;
        if(text == "matrix")
          return TypeMatrix;
        break;
      case 7:
        if(text == "numeric")
          return TypeNumeric;
        break;
      case 8:
        if(text == "pipeline")
          return KwPipeline;
        break;
      case 9:
        if(text == "dataframe")
          return TypeDataframe;
        break;

      default:
        break;
    }
    return Identifier; // variable or function name
  }

  // TODO: no Unicode support for now. XID_Start/XID_Continue
  //       or UnicodeCharRanges.h/UnicodeCharSets.h from LLVM
  //       with some modifications
  [[nodiscard]] static constexpr auto is_alpha(char c) noexcept -> bool {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
  }
  [[nodiscard]] static constexpr auto is_digit(char c) noexcept -> bool {
    return c >= '0' && c <= '9';
  }
  [[nodiscard]] static constexpr auto is_alpha_numeric(char c) noexcept
    -> bool {
    return is_alpha(c) || is_digit(c);
  }

  // only single-line comments supported.
  auto skip_whitespace_and_comments() noexcept -> void {
    while(true) {
      if(
        auto const c = peek(); c == ' ' || c == '\r' || c == '\t' || c == '\n'
      ) {
        advance();
      } else if(c == '#') { // single line comment
        while(peek() != '\n' && !is_at_end())
          advance();
      } else {
        break;
      }
    }
  }

  auto advance() noexcept -> char {
    if(is_at_end())
      return '\0';
    char const c = source_[current_];
    current_++;
    if(c == '\n') {
      line_++;
      column_ = 1;
    } else {
      column_++;
    }
    return c;
  }

  [[nodiscard]] auto match(char expected) -> bool {
    if(is_at_end() || source_[current_] != expected)
      return false;
    advance();
    return true;
  }

  [[nodiscard]] auto make_token(TokenType type) const noexcept -> Token {
    return Token{
      .type = type,
      .spelling = source_.substr(start_idx_, current_ - start_idx_),
      .line = start_line_,
      .column = start_col_,
    };
  }

  [[nodiscard]] auto make_token(
    TokenType type, std::string_view manual_text
  ) const noexcept -> Token {
    return Token{
      .type = type,
      .spelling = manual_text,
      .line = start_line_,
      .column = start_col_,
    };
  }
};
} // namespace state::tokenizer

// std::formatter for Token class.
template <>
struct std::formatter<state::tokenizer::Token> {
  constexpr auto parse(std::format_parse_context& parse_ctx) {
    return parse_ctx.begin();
  }
  auto format(
    state::tokenizer::Token const& token, std::format_context& ctx
  ) const {
    using state::tokenizer::Token, state::TokenType;
    if(
      token.type == TokenType::Identifier ||
      token.type == TokenType::LitString || token.type == TokenType::LitNumber
    ) {
      return std::format_to(
        ctx.out(),
        "[{} '{}' at {}:{}]",
        token.type,
        token.spelling,
        token.line,
        token.column
      );
    }
    return std::format_to(
      ctx.out(), "['{}' at {}:{}]", token.type, token.line, token.column
    );
  }
};