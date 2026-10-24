// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module state:runtime_value;
import :types;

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
};

// uses a pointer so it will stay at a constant size even if
// we extend RuntimeError information (cold-path boxing)
class RuntimeError {
  struct Payload {
    ErrorCode code{};
    std::source_location loc{};
    std::string message;
  };
  std::unique_ptr<Payload> payload_;

 public:
  RuntimeError(ErrorCode code, std::source_location loc, std::string message)
      : payload_{std::make_unique<Payload>(code, loc, std::move(message))} {}

  RuntimeError(RuntimeError const& other)
      : payload_{other.payload_ ? std::make_unique<Payload>(*other.payload_)
                                : nullptr} {}

  auto operator=(RuntimeError const& other) -> RuntimeError& {
    if(this != &other) {
      payload_ =
        other.payload_ ? std::make_unique<Payload>(*other.payload_) : nullptr;
    }
    return *this;
  }

  RuntimeError(RuntimeError&&) noexcept = default;
  auto operator=(RuntimeError&&) noexcept -> RuntimeError& = default;
  ~RuntimeError() = default;

  [[nodiscard]] auto code() const noexcept -> ErrorCode {
    return payload_ ? payload_->code : ErrorCode::InvalidStateCall;
  }

  [[nodiscard]] auto message() const noexcept -> std::string_view {
    return payload_ ? std::string_view{payload_->message} : "";
  }

  [[nodiscard]] auto location() const noexcept -> std::source_location {
    return payload_ ? payload_->loc : std::source_location{};
  }

  [[nodiscard]] auto format() const -> std::string {
    if(!payload_)
      return "[E999] unknown error";
    return std::format(
      "[E{:03d}] ({}:{}) error: {}",
      std::to_underlying(payload_->code),
      payload_->loc.function_name(),
      payload_->loc.line(),
      payload_->message
    );
  }
};

template <typename T>
using Expected = std::expected<T, RuntimeError>;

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
) -> std::unexpected<RuntimeError> {
  return std::unexpected(
    RuntimeError{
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
) -> std::unexpected<RuntimeError> {
  return std::unexpected(
    RuntimeError{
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
[[nodiscard]] inline auto get_req_typed(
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
[[nodiscard]] inline auto get_opt_typed(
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
struct std::formatter<state::runtime_value::RuntimeError>
    : std::formatter<std::string> {
  auto format(
    state::runtime_value::RuntimeError const& err, std::format_context& ctx
  ) const {
    return std::formatter<std::string>::format(err.format(), ctx);
  }
};