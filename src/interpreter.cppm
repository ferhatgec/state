// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module interpreter;

import std;
import type_flag;
import token_type;
import tokenizer;
import parser;
import builtins;
import state;

using namespace state::parser;
using namespace state::runtime_value;
using namespace state::builtins;

export namespace state::interpreter {
class Environment {
  // clang-format off
  std::unordered_map<
    std::string_view,
    RuntimeValue,
    StringHash,
    std::equal_to<>
  > variables_;
  // clang-format on
  std::shared_ptr<Environment> enclosing_;

 public:
  Environment(std::shared_ptr<Environment> enclosing = nullptr)
      : enclosing_{std::move(enclosing)} {}

  auto define(std::string_view name, RuntimeValue value) -> void {
    variables_[name] = std::move(value);
  }

  [[nodiscard]] auto get(std::string_view name) const noexcept
    -> std::optional<RuntimeValue> {
    if(auto const it = variables_.find(name); it != variables_.end())
      return it->second;

    if(enclosing_)
      return enclosing_->get(name);

    return std::nullopt;
  }
};

class UserCallable : public Callable {
  LambdaExpr const* lambda_{nullptr};
  std::string func_name_;
  std::shared_ptr<Environment> closure_;
  class Interpreter* interpreter_{nullptr};

 public:
  UserCallable(
    LambdaExpr const* lambda,
    std::string name,
    std::shared_ptr<Environment> closure,
    Interpreter* interpreter
  )
      : lambda_{lambda},
        func_name_{std::move(name)},
        closure_{std::move(closure)},
        interpreter_{interpreter} {}

  [[nodiscard]] auto get_lambda() const noexcept -> LambdaExpr const* {
    return lambda_;
  }

  [[nodiscard]] auto name() const noexcept -> std::string_view override {
    return func_name_;
  }

  [[nodiscard]] auto call(ArgsMap const& args)
    -> Expected<RuntimeValue> override;
};

class Interpreter {
  std::shared_ptr<Environment> globals_;
  Registry registry_;
  // clang-format off
  std::unordered_map<
    std::string_view,
    RuntimeValue,
    StringHash,
    std::equal_to<>
  > pipeline_memory_;
  // clang-format on

  using StmtResult = Expected<std::optional<RuntimeValue>>;

 public:
  Interpreter() : globals_{std::make_shared<Environment>()} {}

  [[nodiscard]] auto execute(std::vector<Decl> const& ast) -> Expected<void> {
    for(auto const& decl : ast) {
      if(auto const* state_decl = std::get_if<StateDecl>(&decl)) {
        globals_->define(
          state_decl->name,
          LambdaType{std::make_shared<UserCallable>(
            &state_decl->lambda, std::string(state_decl->name), globals_, this
          )}
        );
      } else if(auto const* fn_decl = std::get_if<FuncDecl>(&decl)) {
        globals_->define(
          fn_decl->name,
          LambdaType{std::make_shared<UserCallable>(
            &fn_decl->lambda, std::string(fn_decl->name), globals_, this
          )}
        );
      }
    }

    for(auto const& decl : ast) {
      if(auto const* pipe_decl = std::get_if<PipelineDecl>(&decl)) {
        if(auto res = execute_pipeline(*pipe_decl); !res)
          return res;
      }
    }
    return {};
  }

  [[nodiscard]] auto evaluate_block(
    std::vector<std::unique_ptr<Stmt>> const& body,
    std::shared_ptr<Environment> env
  ) -> Expected<RuntimeValue> {
    struct EnvGuard {
      Interpreter* interp{nullptr};
      std::shared_ptr<Environment> prev;
      EnvGuard(Interpreter* i, std::shared_ptr<Environment> e) noexcept
          : interp{i}, prev{i->globals_} {
        interp->globals_ = std::move(e);
      }
      ~EnvGuard() noexcept { interp->globals_ = std::move(prev); }
    };

    EnvGuard guard(this, std::move(env));

    for(auto const& stmt : body) {
      auto stmt_res = execute_stmt(*stmt);
      if(!stmt_res) {
        return std::unexpected(std::move(stmt_res.error()));
      }
      if(stmt_res->has_value()) {
        return std::move(**stmt_res);
      }
    }

    return RuntimeValue{NaType{}};
  }

  [[nodiscard]] auto check_type(
    std::string_view var_name,
    std::uint16_t expected_mask,
    RuntimeValue const& val
  ) -> Expected<void> {
    if(expected_mask == std::to_underlying(TypeFlag::Any))
      return {};

    std::uint16_t const actual_type = std::to_underlying([&val] -> TypeFlag {
      if(std::holds_alternative<NumericType>(val))
        return TypeFlag::Numeric;
      if(std::holds_alternative<StringType>(val))
        return TypeFlag::String;
      if(std::holds_alternative<BooleanType>(val))
        return TypeFlag::Bool;
      if(std::holds_alternative<DataFrameType>(val))
        return TypeFlag::Dataframe;
      if(std::holds_alternative<DictType>(val))
        return TypeFlag::Dict;
      if(std::holds_alternative<ArrayType>(val))
        return TypeFlag::Array;
      if(std::holds_alternative<MatrixType>(val))
        return TypeFlag::Matrix;
      if(std::holds_alternative<LambdaType>(val))
        return TypeFlag::Func;
      if(std::holds_alternative<NaType>(val))
        return TypeFlag::Na;
      return TypeFlag::None;
    }());

    if((expected_mask & actual_type) == 0) {
      return make_error(
        ErrorCode::TypeMismatch,
        "type mismatch for '{}': expected '{}', but given '{}'.",
        var_name,
        mask_to_string(expected_mask),
        mask_to_string(actual_type)
      );
    }
    return {};
  }

 private:
  [[nodiscard]] auto execute_pipeline(PipelineDecl const& pipeline)
    -> Expected<void> {
    std::println("\n[pipeline {}]", pipeline.name);

    for(auto const& trans : pipeline.transitions) {
      std::vector<RuntimeValue> current_data{};
      for(auto const& arg_expr : trans.initial_args) {
        if(auto const* var_expr = std::get_if<VariableExpr>(&arg_expr)) {
          if(
            auto const it = pipeline_memory_.find(var_expr->name);
            it != pipeline_memory_.end()
          ) {
            current_data.push_back(it->second);
            continue;
          }
        }
        auto eval_res = evaluate(arg_expr);
        if(!eval_res)
          return std::unexpected(std::move(eval_res.error()));
        current_data.push_back(std::move(*eval_res));
      }

      for(auto const& state_name : trans.function_chain) {
        if(state_name == "Return")
          break;

        auto callable_opt = globals_->get(state_name);
        if(!callable_opt) {
          return make_error(
            ErrorCode::UndefinedSymbol,
            "pipeline '{}': undefined state '{}'.",
            pipeline.name,
            state_name
          );
        }

        auto const* callable_ptr = std::get_if<LambdaType>(&*callable_opt);
        if(!callable_ptr) {
          return make_error(
            ErrorCode::NotInvocable,
            "pipeline '{}': '{}' is not invocable.",
            pipeline.name,
            state_name
          );
        }

        auto user_state =
          std::dynamic_pointer_cast<UserCallable>(*callable_ptr);
        if(!user_state) {
          return make_error(
            ErrorCode::InvalidStateCall,
            "pipeline '{}' tried to call '{}' which is not a user-defined state.",
            pipeline.name,
            state_name
          );
        }

        ArgsMap args{};
        auto const& ast_params = user_state->get_lambda()->params;

        if(current_data.size() != ast_params.size()) {
          return make_error(
            ErrorCode::MissingArgument,
            "state '{}' expects {} arguments, but pipeline provided {}.",
            state_name,
            ast_params.size(),
            current_data.size()
          );
        }

        for(auto i = 0UZ; i < ast_params.size(); ++i) {
          args[std::string(ast_params[i].name)] = current_data[i];
        }

        std::println("  -> transitioning into state {}", state_name);

        auto result = (*callable_ptr)->call(args);
        if(!result)
          return std::unexpected(std::move(result.error()));

        current_data = {std::move(*result)};
      }

      if(!trans.target_var.empty() && !current_data.empty()) {
        pipeline_memory_[trans.target_var] = current_data[0];
        std::println("  <- saved output to variable '{}'", trans.target_var);
      }
    }
    return {};
  }

  [[nodiscard]] auto execute_stmt(Stmt const& stmt) -> StmtResult {
    return std::visit(
      [this](auto&& s) -> StmtResult { return execute_stmt_impl(s); }, stmt
    );
  }

  [[nodiscard]] auto execute_stmt_impl(LetStmt const& stmt) -> StmtResult {
    auto val = evaluate(stmt.value);
    if(!val)
      return std::unexpected(std::move(val.error()));

    if(auto chk = check_type(stmt.name, stmt.type_mask, *val); !chk)
      return std::unexpected(std::move(chk.error()));

    globals_->define(stmt.name, std::move(*val));
    return std::nullopt;
  }

  [[nodiscard]] auto execute_stmt_impl(ReturnStmt const& stmt) -> StmtResult {
    auto val = evaluate(stmt.value);
    if(!val)
      return std::unexpected(std::move(val.error()));

    return std::optional<RuntimeValue>{std::move(*val)};
  }

  [[nodiscard]] auto execute_stmt_impl(ExprStmt const& stmt) -> StmtResult {
    auto val = evaluate(stmt.expr);
    if(!val)
      return std::unexpected(std::move(val.error()));

    return std::nullopt;
  }

  [[nodiscard]] auto evaluate(Expr const& expr) -> Expected<RuntimeValue> {
    return std::visit(
      [this](auto&& e) -> Expected<RuntimeValue> { return evaluate_impl(e); },
      expr
    );
  }

  [[nodiscard]] auto evaluate_impl(NaType const&) -> Expected<RuntimeValue> {
    return RuntimeValue{NaType{}};
  }

  [[nodiscard]] auto evaluate_impl(LiteralExpr const& expr)
    -> Expected<RuntimeValue> {
    return std::visit(
      [](auto const& v) -> Expected<RuntimeValue> { return RuntimeValue{v}; },
      expr.value
    );
  }

  [[nodiscard]] auto evaluate_impl(VariableExpr const& expr)
    -> Expected<RuntimeValue> {
    if(auto val = globals_->get(expr.name)) {
      return *std::move(val);
    }
    if(auto const it = registry_.find(expr.name); it != registry_.end()) {
      return RuntimeValue{LambdaType{it->second}};
    }
    return make_error(
      ErrorCode::UndefinedSymbol,
      "undefined variable or function: '{}'.",
      expr.name
    );
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<BinaryExpr> const& expr)
    -> Expected<RuntimeValue> {
    auto left_res = evaluate(expr->left);
    if(!left_res)
      return left_res;

    auto right_res = evaluate(expr->right);
    if(!right_res)
      return right_res;

    auto const& left = *left_res;
    auto const& right = *right_res;

    if(expr->op.type == TokenType::KwAnd || expr->op.type == TokenType::KwOr) {
      auto const* lb = std::get_if<BooleanType>(&left);
      auto const* rb = std::get_if<BooleanType>(&right);
      if(!lb || !rb) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "logical operator '{}' requires boolean operands.",
          expr->op.spelling
        );
      }
      return RuntimeValue{
        expr->op.type == TokenType::KwAnd ? (*lb && *rb) : (*lb || *rb)
      };
    }

    auto const* ln = std::get_if<NumericType>(&left);
    auto const* rn = std::get_if<NumericType>(&right);
    if(!ln || !rn) {
      return make_error(
        ErrorCode::InvalidArgumentType,
        "binary operator '{}' requires numeric operands.",
        expr->op.spelling
      );
    }

    switch(expr->op.type) {
      case TokenType::OpPlus:
        return RuntimeValue{*ln + *rn};
      case TokenType::OpMinus:
        return RuntimeValue{*ln - *rn};
      case TokenType::OpMultiply:
        return RuntimeValue{*ln * *rn};
      case TokenType::OpDivide:
        if(*rn == 0.0)
          return RuntimeValue{NaType{}};
        return RuntimeValue{*ln / *rn};
      case TokenType::OpModulo:
        if(*rn == 0.0)
          return RuntimeValue{NaType{}};
        return RuntimeValue{std::fmod(*ln, *rn)};
      case TokenType::OpPower:
        return RuntimeValue{std::pow(*ln, *rn)};

      case TokenType::OpGreater:
        return RuntimeValue{*ln > *rn};
      case TokenType::OpLess:
        return RuntimeValue{*ln < *rn};
      case TokenType::OpGreaterEqual:
        return RuntimeValue{*ln >= *rn};
      case TokenType::OpLessEqual:
        return RuntimeValue{*ln <= *rn};
      case TokenType::OpEqual:
        return RuntimeValue{*ln == *rn};
      case TokenType::OpNotEqual:
        return RuntimeValue{*ln != *rn};

      default:
        return make_error(
          ErrorCode::UnsupportedOperator,
          "unsupported binary operator '{}'.",
          expr->op.spelling
        );
    }
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<UnaryExpr> const& expr)
    -> Expected<RuntimeValue> {
    auto right_res = evaluate(expr->right);
    if(!right_res)
      return right_res;

    if(expr->op.type == TokenType::OpMinus) {
      if(auto const* n = std::get_if<NumericType>(&*right_res))
        return RuntimeValue{-*n};
      return make_error(
        ErrorCode::InvalidArgumentType, "unary '-' requires numeric operand."
      );
    }
    if(expr->op.type == TokenType::KwNot) {
      if(auto const* b = std::get_if<BooleanType>(&*right_res))
        return RuntimeValue{!*b};
      return make_error(
        ErrorCode::InvalidArgumentType, "'not' requires boolean operand."
      );
    }
    return right_res;
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<LambdaExpr> const& expr)
    -> Expected<RuntimeValue> {
    return RuntimeValue{LambdaType{
      std::make_shared<UserCallable>(expr.get(), "anonymous", globals_, this)
    }};
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<CallExpr> const& expr)
    -> Expected<RuntimeValue> {
    LambdaType callable;

    if(auto it = registry_.find(expr->function_name); it != registry_.end()) {
      callable = it->second;
    } else {
      auto potential_func = globals_->get(expr->function_name);
      if(!potential_func) {
        return make_error(
          ErrorCode::UndefinedSymbol,
          "undefined function '{}'.",
          expr->function_name
        );
      }
      auto const* fn_ptr = std::get_if<LambdaType>(&*potential_func);
      if(!fn_ptr) {
        return make_error(
          ErrorCode::NotInvocable,
          "symbol '{}' is not invocable.",
          expr->function_name
        );
      }
      callable = *fn_ptr;
    }

    ArgsMap evaluated_args{};
    auto auto_idx{0UZ};
    for(auto const& arg : expr->arguments) {
      auto key = arg.name.empty() ? std::format("_{}", auto_idx++)
                                  : std::string(arg.name);
      auto val_res = evaluate(arg.value);
      if(!val_res)
        return val_res;
      evaluated_args[std::move(key)] = std::move(*val_res);
    }

    return callable->call(evaluated_args);
  }
};

[[nodiscard]] auto UserCallable::call(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  auto local_env = std::make_shared<Environment>(closure_);

  for(auto i{0UZ}; i < lambda_->params.size(); ++i) {
    auto const& param = lambda_->params[i];
    std::string_view const p_name = param.name;

    RuntimeValue const* matched_arg{nullptr};

    if(auto const it = args.find(p_name); it != args.end()) {
      matched_arg = &it->second;
    } else if(
      auto const idx_it = args.find(std::format("_{}", i));
      idx_it != args.end()
    ) {
      matched_arg = &idx_it->second;
    } else if(i == 0) {
      if(auto const in_it = args.find("input"); in_it != args.end()) {
        matched_arg = &in_it->second;
      }
    }

    if(!matched_arg) {
      return make_error(
        ErrorCode::MissingArgument,
        "in '{}': parameter '{}' was not provided.",
        name(),
        p_name
      );
    }

    if(auto chk = interpreter_->check_type(p_name, param.type_mask, *matched_arg);
       !chk) {
      return std::unexpected(std::move(chk.error()));
    }

    local_env->define(param.name, *matched_arg);
  }

  auto result = interpreter_->evaluate_block(lambda_->body, local_env);
  if(!result)
    return result;

  if(auto chk =
       interpreter_->check_type(name(), lambda_->return_type_mask, *result);
     !chk) {
    return std::unexpected(std::move(chk.error()));
  }

  return result;
}
} // namespace state::interpreter