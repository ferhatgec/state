// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module state:runtime_value;
import :types;
import type_flag;

import std;

export namespace state::runtime_value {
// transparent lookup
struct StringHash {
  using is_transparent = void;
  [[nodiscard]] auto operator()(std::string_view sv) const noexcept
    -> std::size_t {
    return std::hash<std::string_view>{}(sv);
  }
};

// clang-format off
using RuntimeValue = std::variant<
  NaType,
  NumericType,
  StringType,
  BooleanType,
  DataFrameType,
  DictType,
  ArrayType,
  LambdaType,
  MatrixType
>;

using ArgsMap = std::unordered_map<
  std::string,
  RuntimeValue,
  StringHash,
  std::equal_to<>
>;
// clang-format on

template <typename T>
[[nodiscard]] consteval auto type_name_of() noexcept -> std::string_view {
  if constexpr(std::is_same_v<T, NaType>)
    return "na";
  else if constexpr(std::is_same_v<T, NumericType>)
    return "numeric";
  else if constexpr(std::is_same_v<T, StringType>)
    return "string";
  else if constexpr(std::is_same_v<T, BooleanType>)
    return "bool";
  else if constexpr(std::is_same_v<T, DataFrameType>)
    return "dataframe";
  else if constexpr(std::is_same_v<T, DictType>)
    return "dict";
  else if constexpr(std::is_same_v<T, ArrayType>)
    return "array";
  else if constexpr(std::is_same_v<T, LambdaType>)
    return "func";
  else if constexpr(std::is_same_v<T, MatrixType>)
    return "matrix";
  else
    return "unknown";
}

enum class ErrorCode : std::uint16_t {
  MissingArgument,
  InvalidArgumentType,
  InvalidArgumentValue,
  CannotConvertType,
  DimensionMismatch,
  OutOfBounds,
  ColumnNotFound,
  UncollectedDataFrame,
  UndefinedSymbol,
  NotInvocable,
  TypeMismatch,
  UnsupportedOperator,
  InvalidStateCall,
  IoError,
  DuplicateDeclaration,
  MissingPipeline,
  UnknownArgument,
  DuplicateArgument,
  SyntaxError,
};

[[nodiscard]] constexpr auto error_code_name(ErrorCode code) noexcept
  -> std::string_view {
  using enum ErrorCode;
  switch(code) {
    case MissingArgument:
      return "MissingArgument";
    case InvalidArgumentType:
      return "InvalidArgumentType";
    case InvalidArgumentValue:
      return "InvalidArgumentValue";
    case CannotConvertType:
      return "CannotConvertType";
    case DimensionMismatch:
      return "DimensionMismatch";
    case OutOfBounds:
      return "OutOfBounds";
    case ColumnNotFound:
      return "ColumnNotFound";
    case UncollectedDataFrame:
      return "UncollectedDataFrame";
    case UndefinedSymbol:
      return "UndefinedSymbol";
    case NotInvocable:
      return "NotInvocable";
    case TypeMismatch:
      return "TypeMismatch";
    case UnsupportedOperator:
      return "UnsupportedOperator";
    case InvalidStateCall:
      return "InvalidStateCall";
    case IoError:
      return "IoError";
    case DuplicateDeclaration:
      return "DuplicateDeclaration";
    case MissingPipeline:
      return "MissingPipeline";
    case UnknownArgument:
      return "UnknownArgument";
    case DuplicateArgument:
      return "DuplicateArgument";
    case SyntaxError:
      return "SyntaxError";
  }
  return "Error";
}

// strips ugly MSVC/GCC/Clang template signatures from
// std::source_location::function_name() e.g. "class std::expected<...> __cdecl
// state::builtins::io::read_csv_fn(const ...)" -> "read_csv"
[[nodiscard]] constexpr auto clean_cpp_func_name(std::string_view raw) noexcept
  -> std::string_view {
  if(raw.empty())
    return "unknown";

  // find matching '(' of the outer function parameter list from the end
  auto paren_pos = std::string_view::npos;
  int depth = 0;
  for(auto i = raw.size(); i > 0UZ; --i) {
    char const c = raw[i - 1UZ];
    if(c == ')') {
      ++depth;
    } else if(c == '(') {
      --depth;
      if(depth == 0) {
        paren_pos = i - 1UZ;
        break;
      }
    }
  }

  if(paren_pos != std::string_view::npos) {
    raw = raw.substr(0UZ, paren_pos);
  }

  // strip template argument list '<...>' if present at the end of function name
  if(!raw.empty() && raw.back() == '>') {
    int angle_depth = 0;
    for(auto i = raw.size(); i > 0UZ; --i) {
      char const c = raw[i - 1UZ];
      if(c == '>') {
        ++angle_depth;
      } else if(c == '<') {
        --angle_depth;
        if(angle_depth == 0) {
          raw = raw.substr(0UZ, i - 1UZ);
          break;
        }
      }
    }
  }

  // strip module attachment like "[state]" if present
  if(auto const mod_pos = raw.rfind('['); mod_pos != std::string_view::npos) {
    raw = raw.substr(0UZ, mod_pos);
  }

  // extract identifier after last '::' or space
  auto const last_colon = raw.rfind("::");
  auto const last_space = raw.rfind(' ');
  auto start = 0UZ;
  if(
    last_colon != std::string_view::npos && last_space != std::string_view::npos
  ) {
    start = std::max(last_colon + 2UZ, last_space + 1UZ);
  } else if(last_colon != std::string_view::npos) {
    start = last_colon + 2UZ;
  } else if(last_space != std::string_view::npos) {
    start = last_space + 1UZ;
  }
  raw = raw.substr(start);

  if(raw.ends_with("_fn")) {
    raw.remove_suffix(3UZ);
  }
  return raw.empty() ? "runtime" : raw;
}

// uses a pointer so it will stay at a constant size (8 bytes) even with rich
// diagnostics
class Error {
  struct Payload {
    ErrorCode code{};
    std::string origin;
    std::string message;
    std::uint32_t line{0};
    std::uint32_t column{0};
    std::string source_line;
  };
  std::unique_ptr<Payload> payload_;

 public:
  Error(ErrorCode code, std::source_location loc, std::string message)
      : payload_{std::make_unique<Payload>(
          code,
          std::string{clean_cpp_func_name(loc.function_name())},
          std::move(message),
          0U,
          0U,
          std::string{}
        )} {}

  Error(
    ErrorCode code,
    std::uint32_t line,
    std::uint32_t column,
    std::string_view origin,
    std::string_view full_source,
    std::string message
  )
      : payload_{std::make_unique<Payload>(
          code, std::string{origin}, std::move(message), 0U, 0U, std::string{}
        )} {
    attach_location(line, column, origin, full_source);
  }

  Error(Error const& other)
      : payload_{other.payload_ ? std::make_unique<Payload>(*other.payload_)
                                : nullptr} {}

  auto operator=(Error const& other) -> Error& {
    if(this != &other) {
      payload_ =
        other.payload_ ? std::make_unique<Payload>(*other.payload_) : nullptr;
    }
    return *this;
  }

  Error(Error&&) noexcept = default;
  auto operator=(Error&&) noexcept -> Error& = default;
  ~Error() = default;

  // attaches user's statE script line, column, and source line snippet
  auto attach_location(
    std::uint32_t line,
    std::uint32_t column,
    std::string_view origin_override = "",
    std::string_view full_source = ""
  ) -> void {
    if(!payload_)
      return;

    if(payload_->line == 0U && line > 0U) {
      payload_->line = line;
      payload_->column = column;
      if(!origin_override.empty()) {
        payload_->origin = std::string{origin_override};
      }

      if(!full_source.empty()) {
        std::uint32_t cur_line = 1U;
        auto line_start = 0UZ;
        while(cur_line < line && line_start < full_source.size()) {
          auto const nl = full_source.find('\n', line_start);
          if(nl == std::string_view::npos) {
            line_start = full_source.size();
            break;
          }
          line_start = nl + 1UZ;
          ++cur_line;
        }
        if(cur_line == line && line_start < full_source.size()) {
          auto line_end = full_source.find('\n', line_start);
          if(line_end == std::string_view::npos)
            line_end = full_source.size();
          auto snippet = full_source.substr(line_start, line_end - line_start);
          if(!snippet.empty() && snippet.back() == '\r')
            snippet.remove_suffix(1UZ);
          payload_->source_line = std::string{snippet};
        }
      }
    }
  }

  [[nodiscard]] auto code() const noexcept -> ErrorCode {
    return payload_ ? payload_->code : ErrorCode::InvalidStateCall;
  }

  [[nodiscard]] auto message() const noexcept -> std::string_view {
    return payload_ ? std::string_view{payload_->message} : "";
  }

  [[nodiscard]] auto line() const noexcept -> std::uint32_t {
    return payload_ ? payload_->line : 0U;
  }

  [[nodiscard]] auto column() const noexcept -> std::uint32_t {
    return payload_ ? payload_->column : 0U;
  }

  [[nodiscard]] auto format() const -> std::string {
    if(!payload_)
      return "[E999] unknown error";

    auto const code_num = std::to_underlying(payload_->code);
    auto const code_str = error_code_name(payload_->code);

    if(payload_->line > 0U) {
      std::string out = std::format(
        "[E{:03d}: {}] at line {}, col {} (in '{}'):\n",
        code_num,
        code_str,
        payload_->line,
        payload_->column,
        payload_->origin
      );
      if(!payload_->source_line.empty()) {
        auto const line_num_str = std::format("{}", payload_->line);
        auto const pad_width = std::max<std::size_t>(3UZ, line_num_str.size());
        auto const caret_offset =
          payload_->column > 0U
            ? static_cast<std::size_t>(payload_->column - 1U)
            : 0UZ;
        auto const underline_len = std::min<std::size_t>(
          payload_->origin.size() > 1UZ ? payload_->origin.size() - 1UZ : 0UZ,
          payload_->source_line.size() > caret_offset
            ? payload_->source_line.size() - caret_offset - 1UZ
            : 0UZ
        );

        std::format_to(
          std::back_inserter(out),
          " {:>{}} | {}\n {:>{}} | {:>{}}^{}\n",
          payload_->line,
          pad_width,
          payload_->source_line,
          "",
          pad_width,
          "",
          caret_offset,
          std::string(underline_len, '~')
        );
      }
      std::format_to(std::back_inserter(out), "  -> {}", payload_->message);
      return out;
    }

    return std::format(
      "[E{:03d}: {}] (in '{}'): {}",
      code_num,
      code_str,
      payload_->origin,
      payload_->message
    );
  }
};

using RuntimeError = Error;
using SemanticError = Error;
using ParseError = Error;

struct ParamSpec {
  std::string_view name;
  MaskType type_mask{std::to_underlying(TypeFlag::Any)};
  bool has_default{false};
  std::string_view default_value{};

  constexpr ParamSpec(
    std::string_view n,
    MaskType m = std::to_underlying(TypeFlag::Any),
    bool def = false,
    std::string_view def_val = {}
  ) noexcept
      : name{n}, type_mask{m}, has_default{def}, default_value{def_val} {}

  constexpr ParamSpec(
    std::string_view n,
    TypeFlag f,
    bool def = false,
    std::string_view def_val = {}
  ) noexcept
      : name{n},
        type_mask{std::to_underlying(f)},
        has_default{def},
        default_value{def_val} {}
};

template <typename T>
using Expected = std::expected<T, Error>;

// captures std::source_location automatically
// at the call site without writing src()
template <typename... Args>
struct FormatWithLoc {
  std::format_string<Args...> fmt;
  std::source_location loc;

  template <typename S>
    requires std::convertible_to<S const&, std::string_view>
  consteval FormatWithLoc(
    S const& s, std::source_location l = std::source_location::current()
  )
      : fmt{s}, loc{l} {}
};

template <typename... Args>
[[nodiscard]] auto make_error(
  ErrorCode code,
  FormatWithLoc<std::type_identity_t<Args>...> fmt_loc,
  Args&&... fmt_args
) -> std::unexpected<Error> {
  return std::unexpected(
    Error{
      code,
      fmt_loc.loc,
      std::format(fmt_loc.fmt, std::forward<Args>(fmt_args)...),
    }
  );
}

// used when std::source_location is passed explicitly
template <typename... Args>
[[nodiscard]] auto make_error(
  std::source_location loc,
  ErrorCode code,
  std::format_string<Args...> fmt_str,
  Args&&... fmt_args
) -> std::unexpected<Error> {
  return std::unexpected(
    Error{
      code,
      loc,
      std::format(fmt_str, std::forward<Args>(fmt_args)...),
    }
  );
}

[[nodiscard]] constexpr auto src(
  std::source_location loc = std::source_location::current()
) noexcept -> std::source_location {
  return loc;
}

// interface for anything that can be called (built-in, lambda, func)
struct Callable {
  virtual ~Callable() = default;
  [[nodiscard]] virtual auto call(ArgsMap const& args)
    -> Expected<RuntimeValue> = 0;
  [[nodiscard]] virtual auto name() const -> std::string_view = 0;
  [[nodiscard]] virtual auto return_type_mask() const noexcept -> MaskType {
    return std::to_underlying(TypeFlag::Any);
  }
  [[nodiscard]] virtual auto has_param_specs() const noexcept -> bool {
    return false;
  }
  [[nodiscard]] virtual auto param_specs() const noexcept
    -> std::span<ParamSpec const> {
    return {};
  }
};

// safe alternative to ArgsMap::at()
[[nodiscard]] inline auto get_req_arg(
  ArgsMap const& args,
  std::string_view key,
  std::source_location loc = std::source_location::current()
) -> Expected<RuntimeValue const*> {
  if(auto const it = args.find(key); it != args.end()) {
    return &it->second;
  }
  return make_error(
    loc, ErrorCode::MissingArgument, "missing required argument '{}'.", key
  );
}

// safe alternative to std::get<T>(ArgsMap::at())
template <typename T>
[[nodiscard]] auto get_req_typed(
  ArgsMap const& args,
  std::string_view key,
  std::source_location loc = std::source_location::current()
) -> Expected<T const*> {
  auto arg_res = get_req_arg(args, key, loc);
  if(!arg_res)
    return std::unexpected(std::move(arg_res.error()));

  if(auto const* typed = std::get_if<T>(*arg_res)) {
    return typed;
  }
  return make_error(
    loc,
    ErrorCode::InvalidArgumentType,
    "argument '{}' must be of type '{}'.",
    key,
    type_name_of<T>()
  );
}

// safe alternative for optional typed arguments
template <typename T>
[[nodiscard]] auto get_opt_typed(
  ArgsMap const& args,
  std::string_view key,
  T default_val,
  std::source_location loc = std::source_location::current()
) -> Expected<T> {
  if(auto const it = args.find(key); it != args.end()) {
    if(auto const* typed = std::get_if<T>(&it->second)) {
      return *typed;
    }
    return make_error(
      loc,
      ErrorCode::InvalidArgumentType,
      "optional argument '{}' must be of type '{}'.",
      key,
      type_name_of<T>()
    );
  }
  return default_val;
}
} // namespace state::runtime_value

template <>
struct std::formatter<state::runtime_value::Error>
    : std::formatter<std::string> {
  auto format(
    state::runtime_value::Error const& err, std::format_context& ctx
  ) const {
    return std::formatter<std::string>::format(err.format(), ctx);
  }
};
