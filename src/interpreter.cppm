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
  // clang-format off
  std::shared_ptr<Environment> enclosing_;
public:
  Environment(std::shared_ptr<Environment> enclosing = nullptr) : enclosing_{std::move(enclosing)}
  {}

  auto define(std::string_view name, RuntimeValue value) -> void {
    variables_[name] = std::move(value);
  }

  [[nodiscard]] auto get(std::string_view name) -> RuntimeValue {
    // search first in local
    if(auto const it = variables_.find(name); it != variables_.end())
      return it->second;

    // if not found look for enclosing scopes
    if(enclosing_)
      return enclosing_->get(name);

    throw std::runtime_error(std::format("undefined variable: {}", name));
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
  ) : lambda_{lambda}, func_name_{std::move(name)}, closure_{std::move(closure)}, interpreter_{interpreter}
  {}

  [[nodiscard]] auto get_lambda() const -> LambdaExpr const* {
    return lambda_;
  }

  [[nodiscard]] auto name() const -> std::string_view override {
    return func_name_;
  }

  [[nodiscard]] auto call(ArgsMap const& args) -> RuntimeValue override;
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
 public:
  Interpreter() : globals_{std::make_shared<Environment>()} {}

  auto execute(std::vector<Decl> const& ast) -> void {
    for(auto const& decl : ast) {
      if(std::holds_alternative<StateDecl>(decl)) {
        auto const& [name, lambda] = std::get<StateDecl>(decl);
        globals_->define(
          name,
          LambdaType{std::make_shared<UserCallable>(
            &lambda, std::string(name), globals_, this
          )}
        );
      } else if(std::holds_alternative<FuncDecl>(decl)) {
        auto const& f = std::get<FuncDecl>(decl);
        globals_->define(
          f.name,
          LambdaType{std::make_shared<UserCallable>(
            &f.lambda, std::string(f.name), globals_, this
          )}
        );
      }
    }

    // execute pipelines
    // TODO: only execute explicitly given pipelines
    for(auto const& decl : ast) {
      if(std::holds_alternative<PipelineDecl>(decl)) {
        execute_pipeline(std::get<PipelineDecl>(decl));
      }
    }
  }

  [[nodiscard]] auto evaluate_block(
    std::vector<std::unique_ptr<Stmt>> const& body,
    std::shared_ptr<Environment> env
  ) -> RuntimeValue {
    // ensures cleaning using RAII.
    struct EnvGuard {
      Interpreter* interp{nullptr};
      std::shared_ptr<Environment> prev;
      EnvGuard(Interpreter* i, std::shared_ptr<Environment> e)
          : interp{i}, prev{i->globals_} {
        interp->globals_ = std::move(e);
      }
      ~EnvGuard() { interp->globals_ = std::move(prev); }
    };

    EnvGuard guard(this, std::move(env));

    // TODO: implement return mechanism without exceptions.
    try {
      for(auto const& stmt : body)
        execute_stmt(*stmt);
    } catch(RuntimeValue const& return_value) {
      return return_value;
    }

    return RuntimeValue{};
  }

  auto check_type(
    std::string_view var_name,
    std::uint16_t expected_mask,
    RuntimeValue const& val
  ) -> void {
    if(expected_mask == std::to_underlying(TypeFlag::Any))
      return;

    std::uint16_t actual_type = std::to_underlying([&val] -> TypeFlag {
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
      auto const expected_mask_str = mask_to_string(expected_mask);
      auto const actual_type_str = mask_to_string(actual_type);
      throw std::runtime_error(
        std::vformat(
          "type mismatch for '{}'. expected: {}, given: {}",
          std::make_format_args(var_name, expected_mask_str, actual_type_str)
        )
      );
    }
  }

 private:
  auto execute_pipeline(PipelineDecl const& pipeline) -> void {
    std::println("\n[pipeline {}]", pipeline.name);

    for(auto const& trans : pipeline.transitions) {
      // resolve initial inputs: strings/numbers or previous pipeline variables
      std::vector<RuntimeValue> current_data{};
      for(auto const& arg_expr : trans.initial_args) {
        if(std::holds_alternative<VariableExpr>(arg_expr)) {
          std::string_view var_name = std::get<VariableExpr>(arg_expr).name;

          if(
            auto const it = pipeline_memory_.find(var_name);
            it != pipeline_memory_.end()
          ) {
            current_data.push_back(it->second);
            continue;
          }
        }
        current_data.push_back(evaluate(arg_expr));
      }

      // flow through states
      for(auto const& state_name : trans.function_chain) {
        if(state_name == "Return")
          break;

        // get the state from memory
        auto callable_obj = globals_->get(state_name);
        auto callable = std::get<LambdaType>(callable_obj);

        auto user_state = std::dynamic_pointer_cast<UserCallable>(callable);
        if(!user_state) {
          throw std::runtime_error(
            std::format(
              "pipeline tried to call '{}' which is not a user defined state.",
              state_name
            )
          );
        }

        // dynamically map the pipeline data to the state's parameter names!
        ArgsMap args{};
        auto const& ast_params = user_state->get_lambda()->params;

        if(current_data.size() != ast_params.size()) {
          throw std::runtime_error(
            std::format(
              "state '{}' expects {} arguments, but pipeline provided {}.",
              state_name,
              ast_params.size(),
              current_data.size()
            )
          );
        }

        for(auto i = 0UZ; i < ast_params.size(); ++i) {
          args[std::string(ast_params[i].name)] = current_data[i];
        }

        std::println("  -> transitioning into state {}", state_name);

        RuntimeValue result = callable->call(args);

        // the result becomes the only input for the next state in the
        // transitions
        current_data = {result};
      }

      // save target output
      if(!trans.target_var.empty() && !current_data.empty()) {
        pipeline_memory_[trans.target_var] = current_data[0];
        std::println("  <- saved output to variable '{}'", trans.target_var);
      }
    }
  }

  auto execute_stmt(Stmt const& stmt) -> void {
    std::visit([this](auto&& s) -> auto { execute_stmt_impl(s); }, stmt);
  }

  auto execute_stmt_impl(LetStmt const& stmt) -> void {
    auto val = evaluate(stmt.value);
    check_type(stmt.name, stmt.type_mask, val);
    globals_->define(stmt.name, std::move(val));
  }

  // FIXME: create a ReturnValue struct and eliminate unnecessary
  // return value caught with exceptions.
  auto execute_stmt_impl(ReturnStmt const& stmt) -> void {
    throw evaluate(
      stmt.value
    ); // exceptions to unwind the call stack dynamically
  }

  auto execute_stmt_impl(ExprStmt const& stmt) -> void {
    (void)evaluate(stmt.expr);
  }

  [[nodiscard]] auto evaluate(Expr const& expr) -> RuntimeValue {
    return std::visit(
      [this](auto&& e) -> RuntimeValue { return evaluate_impl(e); }, expr
    );
  }

  [[nodiscard]] auto evaluate_impl(NaType const&) -> RuntimeValue {
    return RuntimeValue{};
  }

  [[nodiscard]] auto evaluate_impl(LiteralExpr const& expr) -> RuntimeValue {
    if(std::holds_alternative<NumericType>(expr.value))
      return std::get<NumericType>(expr.value);
    if(std::holds_alternative<StringType>(expr.value))
      return std::get<StringType>(expr.value);
    return std::get<BooleanType>(expr.value);
  }

  [[nodiscard]] auto evaluate_impl(VariableExpr const& expr) -> RuntimeValue {
    try {
      return globals_->get(expr.name);
    } catch(std::runtime_error const&) {
      auto const it = registry_.find(expr.name);
      if(it != registry_.end()) {
        return LambdaType{it->second};
      }
      throw std::runtime_error(
        std::format("undefined variable or function: {}", expr.name)
      );
    }
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<BinaryExpr> const& expr)
    -> RuntimeValue {
    auto const left = evaluate(expr->left);
    auto const right = evaluate(expr->right);

    // TODO: extend types. (Right now it just throws an exception
    //       when operator encounters with unknown types.
    switch(expr->op.type) {
      // returns double
      case TokenType::OpPlus:
        return std::get<NumericType>(left) + std::get<NumericType>(right);
      case TokenType::OpMinus:
        return std::get<NumericType>(left) - std::get<NumericType>(right);
      case TokenType::OpMultiply:
        return std::get<NumericType>(left) * std::get<NumericType>(right);
      // TODO: check right around 0.
      case TokenType::OpDivide:
        return std::get<NumericType>(left) / std::get<NumericType>(right);

      // returns bool
      case TokenType::OpGreater:
        return std::get<NumericType>(left) > std::get<NumericType>(right);
      case TokenType::OpLess:
        return std::get<NumericType>(left) < std::get<NumericType>(right);
      case TokenType::OpGreaterEqual:
        return std::get<NumericType>(left) >= std::get<NumericType>(right);
      case TokenType::OpLessEqual:
        return std::get<NumericType>(left) <= std::get<NumericType>(right);

      // returns bool
      case TokenType::KwAnd:
        return std::get<BooleanType>(left) && std::get<BooleanType>(right);
      case TokenType::KwOr:
        return std::get<BooleanType>(left) || std::get<BooleanType>(right);
      case TokenType::OpPower:
        return std::pow(
          std::get<NumericType>(left), std::get<NumericType>(right)
        );
      default:
        throw std::runtime_error(
          std::format("Unsupported binary operator: {}", expr->op.spelling)
        );
    }
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<UnaryExpr> const& expr)
    -> RuntimeValue {
    return evaluate(expr->right);
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<LambdaExpr> const& expr)
    -> RuntimeValue {
    return LambdaType{
      std::make_shared<UserCallable>(expr.get(), "anonymous", globals_, this)};
  }

  [[nodiscard]] auto evaluate_impl(std::unique_ptr<CallExpr> const& expr)
    -> RuntimeValue {
    LambdaType callable;

    if(auto it = registry_.find(expr->function_name); it != registry_.end()) {
      callable = it->second;
    } else {
      auto potential_func = globals_->get(expr->function_name);
      if(!std::holds_alternative<LambdaType>(potential_func)) {
        throw std::runtime_error(
          std::format(
            "type mismatch: '{}' is not invocable!", expr->function_name
          )
        );
      }

      callable = std::get<LambdaType>(std::move(potential_func));
    }

    ArgsMap evaluated_args{};
    auto auto_idx{0UZ};
    for(auto const& arg : expr->arguments) {
      // auto assign _0, _1, etc., if the parser allowed an unnamed argument \
      // (like in array())
      auto key = arg.name.empty() ? std::format("_{}", auto_idx++)
                                  : std::string(arg.name);
      evaluated_args[key] = evaluate(arg.value);
    }

    return callable->call(evaluated_args);
  }
};

[[nodiscard]] auto UserCallable::call(ArgsMap const& args) -> RuntimeValue {
  auto local_env = std::make_shared<Environment>(closure_);

  for(auto i{0UZ}; i < lambda_->params.size(); ++i) {
    auto const& param = lambda_->params[i];
    std::string p_name(param.name);

    if(args.contains(p_name)) {
      auto arg_val = args.at(p_name);
      interpreter_->check_type(p_name, param.type_mask, arg_val);
      local_env->define(param.name, std::move(arg_val));
    } else if(auto auto_idx = std::format("_{}", i); args.contains(auto_idx)) {
      auto arg_val = args.at(std::move(auto_idx));
      interpreter_->check_type(p_name, param.type_mask, arg_val);
      local_env->define(param.name, std::move(arg_val));
    } else if(i == 0 && args.contains("input")) {
      auto arg_val = args.at("input");
      interpreter_->check_type(p_name, param.type_mask, arg_val);
      local_env->define(param.name, std::move(arg_val));
    } else {
      throw std::runtime_error(
        std::format(
          "function call for {} where parameter {} has not given.",
          name(),
          p_name
        )
      );
    }
  }
  auto result = interpreter_->evaluate_block(lambda_->body, local_env);
  interpreter_->check_type(name(), lambda_->return_type_mask, result);
  return result;
}
} // namespace state::interpreter