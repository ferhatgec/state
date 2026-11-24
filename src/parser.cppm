// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module parser;

import std;
import tokenizer;
import type_flag;
import token_type;
import state;

using namespace state::tokenizer;
using namespace state::runtime_value;

export namespace state::parser {
struct BinaryExpr;
struct UnaryExpr;
struct CallExpr;
struct LambdaExpr;

struct LiteralExpr {
  std::variant<double, std::string_view, bool> value;
};

[[nodiscard]] inline auto intern_string(std::string&& s) -> std::string_view {
  static std::unordered_set<std::string, StringHash, std::equal_to<>> pool{};
  auto const [it, _] = pool.insert(std::move(s));
  return *it;
}

[[nodiscard]] inline auto unescape_string(std::string_view s) -> std::string {
  std::string res{};
  res.reserve(s.length());
  for(auto i = 0UZ; i < s.length(); ++i) {
    if(s[i] == '\\' && i + 1 < s.length()) {
      switch(s[i + 1]) {
        case 'n':
          res.push_back('\n');
          ++i;
          continue;
        case 't':
          res.push_back('\t');
          ++i;
          continue;
        case 'r':
          res.push_back('\r');
          ++i;
          continue;
        case '\\':
          res.push_back('\\');
          ++i;
          continue;
        case '"':
          res.push_back('"');
          ++i;
          continue;
        default:
          break;
      }
    }
    res.push_back(s[i]);
  }
  return res;
}

struct VariableExpr {
  std::string_view name;
  std::uint32_t line{};
  std::uint32_t column{};
};

// TODO: not a must but maybe flattening AST might be good approach.
//       also right now this uses 56-byte for every object.
//       also arena allocator could be implemented.
// clang-format off
using Expr = std::variant<
  std::monostate,
  LiteralExpr,
  VariableExpr,
  std::unique_ptr<BinaryExpr>,
  std::unique_ptr<UnaryExpr>,
  std::unique_ptr<CallExpr>,
  std::unique_ptr<LambdaExpr>
>;
// clang-format on

struct BinaryExpr {
  Token op{};
  Expr left;
  Expr right;
};

struct UnaryExpr {
  Token op{};
  Expr right;
};

struct Argument {
  std::string_view name; // empty if positional 'array()' element (_0, _1 etc.)
  Expr value;
};

struct CallExpr {
  std::string_view function_name;
  std::vector<Argument> arguments;
  std::uint32_t line{};
  std::uint32_t column{};
};

struct LetStmt;
struct ReturnStmt;
struct ExprStmt;

using Stmt = std::variant<LetStmt, ReturnStmt, ExprStmt>;

struct Param {
  std::string_view name;
  MaskType type_mask{};
  Expr default_value{};
  std::uint32_t line{};
  std::uint32_t column{};

  [[nodiscard]] constexpr auto has_default() const noexcept -> bool {
    return !std::holds_alternative<std::monostate>(default_value);
  }
};

struct LambdaExpr {
  std::vector<Param> params;
  MaskType return_type_mask{};
  std::vector<std::unique_ptr<Stmt>> body;
};

struct LetStmt {
  std::string_view name;
  MaskType type_mask{};
  Expr value;
  std::uint32_t line{};
  std::uint32_t column{};
  bool has_explicit_type{false};
};

struct ReturnStmt {
  Expr value;
  std::uint32_t line{};
  std::uint32_t column{};
};

struct ExprStmt {
  Expr expr;
};

// a function is just a named lambda here.
struct FuncDecl {
  std::string_view name;
  LambdaExpr lambda{};
  std::uint32_t line{};
  std::uint32_t column{};
};

// a state acts identically to a pure func in AST
// only difference is restrictions
// (at least 1 parameter + return type must be a type (no na) + cannot call
// other states)
struct StateDecl {
  std::string_view name;
  LambdaExpr lambda{};
  std::uint32_t line{};
  std::uint32_t column{};
};

struct PipelineTransition {
  std::string_view target_var;
  std::vector<Expr> initial_args; // e.g. "data.csv", true
  std::vector<std::string_view>
    function_chain; // e.g. ParseCSV -> Process -> ...
};

struct PipelineDecl {
  std::string_view name;
  std::vector<PipelineTransition> transitions;
  std::uint32_t line{};
  std::uint32_t column{};
};

using Decl = std::variant<FuncDecl, StateDecl, PipelineDecl>;

class Parser {
  Tokenizer& lexer_;
  Token current_{};
  Token previous_{};
  // do not skip when encounter an error;
  // instead, find a stop token and continue from there.
  bool panic_mode_{false};
  std::vector<ParseError> errors_;

 public:
  explicit Parser(Tokenizer& lexer) noexcept : lexer_(lexer) {
    advance(); // prime the first token
  }
  explicit Parser(Tokenizer const&) = delete;
  // Tokenizer& should live till the Parser lifetime.
  explicit Parser(Tokenizer&&) = delete;

  Parser(Parser const&) = delete;
  Parser(Parser&&) = delete;

  auto operator=(Parser const&) -> Parser& = delete;
  auto operator=(Parser&&) -> Parser& = delete;

  [[nodiscard]] auto has_errors() const noexcept -> bool {
    return !errors_.empty();
  }

  [[nodiscard]] auto errors() const noexcept -> std::span<ParseError const> {
    return errors_;
  }

  [[nodiscard]] auto parse_program() -> std::vector<Decl> {
    errors_.clear();
    panic_mode_ = false;
    std::vector<Decl> declarations;
    // no global state in statE.
    // everything must be defined inside func/state/pipeline
    while(current_.type != TokenType::EndOfFile) {
      if(current_.type == TokenType::KwFunc) {
        parse_func_decl_list(declarations);
      } else if(current_.type == TokenType::KwState) {
        parse_state_decl_list(declarations);
      } else if(current_.type == TokenType::KwPipeline) {
        declarations.push_back(parse_pipeline_decl());
      } else {
        error(
          current_, "expected 'func', 'state', or 'pipeline' at top level."
        );
        synchronize();
      }
    }
    return declarations;
  }

  auto parse_func_decl_list(std::vector<Decl>& declarations) -> void {
    advance(); // consume 'func'

    while(true) {
      auto const name_tok = current_;
      std::string_view name = current_.spelling;
      consume(TokenType::Identifier, "expected function name.");

      declarations.emplace_back(
        std::in_place_type<FuncDecl>,
        name,
        parse_lambda_signature_and_body(),
        name_tok.line,
        name_tok.column
      );
      // statE allows defining multiple functions using single 'func'.
      // e.g.
      // func Foo() @ numeric { }, Bar(foobar: any-string) @ string {};
      // func Foo() @ numeric {}; func Bar(foobar: any-string) @ string {};
      if(current_.type == TokenType::Comma) {
        advance(); // consume ',' and loop for the next function
      } else {
        break;
      }
    }
    consume(TokenType::Semicolon, "expected ';' after function declarations.");
  }

  auto parse_state_decl_list(std::vector<Decl>& declarations) -> void {
    advance(); // consume 'state'

    while(true) {
      auto const name_tok = current_;
      std::string_view name = current_.spelling;
      consume(TokenType::Identifier, "expected state name.");

      declarations.emplace_back(
        std::in_place_type<StateDecl>,
        name,
        parse_lambda_signature_and_body(),
        name_tok.line,
        name_tok.column
      );

      if(current_.type == TokenType::Comma) {
        advance(); // consume ',' and loop for the next state
      } else {
        break;
      }
    }
    consume(TokenType::Semicolon, "expected ';' after state declarations.");
  }

 private:
  [[nodiscard]] auto parse_pipeline_decl() -> Decl {
    advance(); // consume 'pipeline'
    auto const name_tok = current_;
    std::string_view name = current_.spelling;
    consume(TokenType::Identifier, "expected pipeline name.");
    consume(TokenType::LBrace, "expected '{' before pipeline body.");

    std::vector<PipelineTransition> transitions;

    while(
      current_.type != TokenType::RBrace &&
      current_.type != TokenType::EndOfFile
    ) {
      PipelineTransition trans{};
      bool has_outer_paren{false};

      // check for optional target (e.g. Data <- )
      // look ahead if it's an Identifier followed by '<-'
      if(
        current_.type == TokenType::Identifier &&
        lexer_.peek_token().type == TokenType::OpArrowLeft
      ) {
        trans.target_var = current_.spelling;
        advance(); // consume target name
        advance(); // consume '<-'
      }

      // optional grouping parenthesis (e.g. <- ( ... ) )
      if(current_.type == TokenType::LParen) {
        has_outer_paren = true;
        advance();
      }

      // parse inputs (e.g. "data.csv", true or Model1, Model2)
      // keep parsing expressions until we hit '->' or a closing ')'
      while(
        current_.type != TokenType::OpArrowRight &&
        current_.type != TokenType::RParen
      ) {
        trans.initial_args.push_back(parse_expression());
        if(current_.type == TokenType::Comma)
          advance();
        else
          break;
      }

      // if they grouped the arguments: (("data", true) -> State)
      if(current_.type == TokenType::RParen)
        advance();

      // parse function chain (e.g. -> State1 -> State2)
      while(current_.type == TokenType::OpArrowRight) {
        advance(); // consume '->'
        trans.function_chain.push_back(current_.spelling);
        consume(
          TokenType::Identifier, "expected function name in pipeline chain."
        );
      }

      // if the outer parenthesis closed the whole chain
      if(has_outer_paren && current_.type == TokenType::RParen)
        advance();

      consume(TokenType::Semicolon, "expected ';' after pipeline transition.");
      transitions.push_back(std::move(trans));
    }

    consume(TokenType::RBrace, "expected '}' after pipeline body.");
    if(current_.type == TokenType::Semicolon)
      advance();

    return PipelineDecl{
      .name = name,
      .transitions = std::move(transitions),
      .line = name_tok.line,
      .column = name_tok.column,
    };
  }

  [[nodiscard]] auto parse_statement() -> std::unique_ptr<Stmt> {
    if(current_.type == TokenType::KwLet)
      return std::make_unique<Stmt>(parse_let_stmt());
    if(current_.type == TokenType::KwReturn)
      return std::make_unique<Stmt>(parse_return_stmt());

    // expression statement (e.g. standalone function call)
    auto expr = parse_expression();
    consume(TokenType::Semicolon, "expected ';' after expression.");
    return std::make_unique<Stmt>(ExprStmt{std::move(expr)});
  }

  [[nodiscard]] auto parse_let_stmt() -> LetStmt {
    advance(); // consume 'let'
    auto const name_tok = current_;
    std::string_view name = current_.spelling;
    consume(TokenType::Identifier, "expected variable name.");

    MaskType type_mask{std::to_underlying(TypeFlag::Any)};
    bool has_explicit_type{false};
    if(current_.type == TokenType::Colon) {
      advance(); // consume ':'
      type_mask = parse_type_expression();
      has_explicit_type = true;
    }

    // no uninitialized variables supported.
    consume(TokenType::OpAssign, "expected '=' after type.");

    auto value = parse_expression();
    consume(TokenType::Semicolon, "expected ';' after variable declaration.");
    return LetStmt{
      .name = name,
      .type_mask = type_mask,
      .value = std::move(value),
      .line = name_tok.line,
      .column = name_tok.column,
      .has_explicit_type = has_explicit_type,
    };
  }

  [[nodiscard]] auto parse_return_stmt() -> ReturnStmt {
    auto const ret_tok = current_;
    advance(); // consume 'return'
    if(current_.type == TokenType::Semicolon) {
      advance(); // consume ';'
      // returns nan instance. equivalent of return nan();
      return ReturnStmt{
        .value = NaType{},
        .line = ret_tok.line,
        .column = ret_tok.column,
      };
    }
    auto value = parse_expression();
    consume(TokenType::Semicolon, "expected ';' after return value.");
    return ReturnStmt{
      .value = std::move(value),
      .line = ret_tok.line,
      .column = ret_tok.column,
    };
  }

  [[nodiscard]] auto parse_block() -> std::vector<std::unique_ptr<Stmt>> {
    consume(TokenType::LBrace, "expected '{' before block.");
    std::vector<std::unique_ptr<Stmt>> statements;
    while(
      current_.type != TokenType::RBrace &&
      current_.type != TokenType::EndOfFile
    ) {
      statements.push_back(parse_statement());
    }
    consume(TokenType::RBrace, "expected '}' after block.");
    return statements;
  }

  // calculated at parse time
  [[nodiscard]] auto parse_type_expression() -> MaskType {
    MaskType left_mask{0};

    // get the first type (or parenthesized group)
    if(current_.type == TokenType::LParen) {
      advance();
      left_mask = parse_type_expression(); // recursively evaluate inside parens
      consume(TokenType::RParen, "expected ')' after grouped type.");
    } else {
      left_mask = type_token_to_flag(current_.type);
      advance();
    }

    // process operators strictly L->R
    while(
      current_.type == TokenType::OpUnion ||
      current_.type == TokenType::OpMinus || //
      current_.type == TokenType::OpPlus
    ) {
      auto const op = current_;
      advance();

      MaskType right_mask{0};

      // get the next single type (or parenthesized group)
      if(current_.type == TokenType::LParen) {
        advance();
        right_mask = parse_type_expression();
        consume(TokenType::RParen, "expected ')' after grouped type.");
      } else {
        right_mask = type_token_to_flag(current_.type);
        advance();
      }

      if(op.type == TokenType::OpUnion || op.type == TokenType::OpPlus) {
        left_mask |= right_mask; // add allowed types
      } else if(op.type == TokenType::OpMinus) {
        left_mask &=
          static_cast<MaskType>(~right_mask) &
          std::to_underlying(TypeFlag::Any); // remove unallowed types
      }
    }
    return left_mask;
  }

  // TODO: use enum class for precedence instead of magic numbers (10, 20, etc.)
  [[nodiscard]] auto parse_expression(int precedence = 0) -> Expr {
    auto const prefix_token = current_;
    advance();
    auto left = parse_prefix(prefix_token);

    while(precedence < get_precedence(current_.type)) {
      auto const infix_token = current_;
      advance();
      left = parse_infix(infix_token, std::move(left));
    }
    return left;
  }

  [[nodiscard]] auto parse_prefix(Token const& token) -> Expr {
    switch(token.type) {
      case TokenType::LitNumber: {
        double val{};
        auto const sv = token.spelling;
        auto const [ptr, ec] =
          std::from_chars(sv.data(), sv.data() + sv.size(), val);
        if(ec != std::errc{}) {
          error(token, "invalid numeric literal.");
          return NaType{};
        }
        return LiteralExpr{val};
      }
      case TokenType::LitString: {
        std::string_view s = token.spelling;
        if(s.length() >= 2 && s.front() == '"' && s.back() == '"') {
          s = s.substr(1, s.length() - 2); // strip the surrounding quotes
        }
        return LiteralExpr{intern_string(unescape_string(s))};
      }
      case TokenType::LitTrue:
        return LiteralExpr{true};
      case TokenType::LitFalse:
        return LiteralExpr{false};
      case TokenType::KwFunc:
        return std::make_unique<LambdaExpr>(parse_lambda_signature_and_body());
      case TokenType::OpMinus:
      case TokenType::KwNot:
        return std::make_unique<UnaryExpr>(UnaryExpr{
          .op = token,
          .right = parse_expression(60),
        });
      case TokenType::LParen: {
        auto expr = parse_expression(0);
        consume(TokenType::RParen, "expected ')' after grouped expression.");
        return expr;
      }

      case TokenType::Identifier:
      case TokenType::TypeNumeric:   // numeric()
      case TokenType::TypeString:    // string()
      case TokenType::TypeBool:      // bool()
      case TokenType::TypeDataframe: // dataframe()
      case TokenType::TypeDict:      // dict()
      case TokenType::TypeArray:     // array()
      case TokenType::TypeMatrix:    // matrix()
      case TokenType::TypeNa:        // na()
      case TokenType::TypeAny: /* any() */ {
        // look ahead if next is '(', it's a function call
        // for types it's cast function.
        if(current_.type == TokenType::LParen) {
          return parse_function_call(token);
        }
        return VariableExpr{
          .name = token.spelling,
          .line = token.line,
          .column = token.column,
        };
      }

      default: {
        error(token, "expected expression.");
        return NaType{};
      }
    }
  }

  [[nodiscard]] auto parse_infix(Token const& op, Expr left) -> Expr {
    int const prec = get_precedence(op.type);
    auto right =
      parse_expression(op.type == TokenType::OpPower ? prec - 1 : prec);
    return std::make_unique<BinaryExpr>(BinaryExpr{
      .op = op,
      .left = std::move(left),
      .right = std::move(right),
    });
  }

  [[nodiscard]] auto parse_function_call(Token const& func_tok)
    -> std::unique_ptr<CallExpr> {
    std::string_view const func_name = func_tok.spelling;
    consume(TokenType::LParen, "expected '(' after function name.");
    auto call = std::make_unique<CallExpr>(CallExpr{
      .function_name = func_name,
      .arguments = {},
      .line = func_tok.line,
      .column = func_tok.column,
    });

    bool is_first_arg{true};

    while(
      current_.type != TokenType::RParen &&
      current_.type != TokenType::EndOfFile
    ) {
      auto val = parse_expression();
      std::string_view arg_name = "";

      if(
        current_.type == TokenType::OpAssign &&
        std::holds_alternative<VariableExpr>(val)
      ) {
        arg_name = std::get<VariableExpr>(val).name;
        advance(); // consume '='
        val = parse_expression();
      }

      if(arg_name.empty()) {
        if(func_name == "array" || func_name == "dict") {
          // arrays and dicts can have empty keys
          // (the interpreter auto-assigns _0, _1)
          call->arguments.emplace_back("", std::move(val));
        } else if(is_first_arg) {
          // 1st argument of regular functions defaults to 'input'
          call->arguments.emplace_back("input", std::move(val));
        } else {
          error(
            current_,
            "all arguments except the first must be named (e.g., name = value)."
          );
        }
      } else {
        call->arguments.emplace_back(arg_name, std::move(val));
      }

      is_first_arg = false;

      if(current_.type == TokenType::Comma)
        advance();
      else
        break;
    }

    consume(TokenType::RParen, "Expected ')' after arguments.");
    return call;
  }

  [[nodiscard]] auto parse_lambda_signature_and_body() -> LambdaExpr {
    LambdaExpr lambda{};
    consume(TokenType::LParen, "expected '(' for parameters.");

    while(
      current_.type != TokenType::RParen &&
      current_.type != TokenType::EndOfFile
    ) {
      auto const param_tok = current_;
      std::string_view param_name = current_.spelling;
      consume(TokenType::Identifier, "expected parameter name.");
      consume(TokenType::Colon, "expected ':' after parameter name.");

      MaskType param_type = parse_type_expression();
      Expr default_val{};
      if(current_.type == TokenType::OpAssign) {
        advance(); // consume '='
        default_val = parse_expression();
      }

      lambda.params.push_back(
        Param{
          .name = param_name,
          .type_mask = param_type,
          .default_value = std::move(default_val),
          .line = param_tok.line,
          .column = param_tok.column,
        }
      );

      if(current_.type == TokenType::Comma)
        advance();
      else
        break;
    }
    consume(TokenType::RParen, "expected ')' after parameters.");

    consume(TokenType::OpAt, "expected '@' before return type.");
    lambda.return_type_mask = parse_type_expression();
    lambda.body = parse_block();
    return lambda;
  }

  [[nodiscard]] static constexpr auto get_precedence(TokenType type) noexcept
    -> int {
    switch(type) {
      case TokenType::KwOr:
        return 10;
      case TokenType::KwAnd:
        return 20;

      case TokenType::OpEqual:
      case TokenType::OpNotEqual:
        return 30;

      case TokenType::OpLess:
      case TokenType::OpGreater:
      case TokenType::OpLessEqual:
      case TokenType::OpGreaterEqual:
        return 40;

      case TokenType::OpPlus:
      case TokenType::OpMinus:
        return 50;

      case TokenType::OpMultiply:
      case TokenType::OpDivide:
      case TokenType::OpModulo:
        return 60;

      case TokenType::OpPower:
        return 70;
      default:
        return 0;
    }
  }

  [[nodiscard]] auto type_token_to_flag(TokenType type) -> MaskType {
    return std::to_underlying([type, this] -> TypeFlag {
      switch(type) {
        case TokenType::TypeNumeric:
          return TypeFlag::Numeric;
        case TokenType::TypeString:
          return TypeFlag::String;
        case TokenType::TypeBool:
          return TypeFlag::Bool;
        case TokenType::TypeDataframe:
          return TypeFlag::Dataframe;
        case TokenType::TypeDict:
          return TypeFlag::Dict;
        case TokenType::TypeArray:
          return TypeFlag::Array;
        case TokenType::TypeMatrix:
          return TypeFlag::Matrix;
        case TokenType::KwFunc:
          return TypeFlag::Func;
        case TokenType::TypeNa:
          return TypeFlag::Na;
        case TokenType::TypeAny:
          return TypeFlag::Any;
        default: {
          error(current_, "expected a valid type keyword.");
          return TypeFlag::None;
        }
      }
    }());
  }

  auto advance() noexcept -> void {
    previous_ = current_;
    current_ = lexer_.next_token();
  }

  auto consume(TokenType type, std::string_view message) -> void {
    if(current_.type == type) {
      advance();
      return;
    }
    error(current_, message);
  }

  auto error(Token const& token, std::string_view message) -> void {
    if(panic_mode_)
      return; // to prevent cascade
    panic_mode_ = true;
    errors_.emplace_back(
      ErrorCode::SyntaxError,
      token.line,
      token.column,
      token.spelling.empty() ? "syntax" : token.spelling,
      lexer_.source(),
      std::string{message}
    );
  }

  auto synchronize() noexcept -> void {
    panic_mode_ = false;
    while(current_.type != TokenType::EndOfFile) {
      if(previous_.type == TokenType::Semicolon)
        return;
      switch(current_.type) {
        case TokenType::KwState:
        case TokenType::KwPipeline:
        case TokenType::KwFunc:
          return;
        default:
          advance();
      }
    }
  }
};
} // namespace state::parser
