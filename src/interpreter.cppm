// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
module;
#include <Eigen/Dense>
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
using namespace state::tokenizer;

export namespace state::interpreter {
class Environment {
  std::vector<std::pair<std::string_view, RuntimeValue>> variables_;
  std::shared_ptr<Environment> enclosing_;

 public:
  explicit Environment(
    std::shared_ptr<Environment> enclosing = nullptr,
    std::size_t reserve_cap = 4UZ
  )
      : enclosing_{std::move(enclosing)} {
    if(reserve_cap > 0UZ)
      variables_.reserve(reserve_cap);
  }

  auto define(std::string_view name, RuntimeValue value) -> void {
    for(auto& [k, v] : variables_) {
      if(k == name) {
        v = std::move(value);
        return;
      }
    }
    variables_.emplace_back(name, std::move(value));
  }

  [[nodiscard]] auto get(std::string_view name) const noexcept
    -> RuntimeValue const* {
    for(auto const& [k, v] : variables_) {
      if(k == name)
        return &v;
    }

    if(enclosing_)
      return enclosing_->get(name);

    return nullptr;
  }
};

class UserCallable : public Callable {
  LambdaExprIndex lambda_idx_{};
  AstArena const* ast_{nullptr};
  std::string func_name_;
  std::shared_ptr<Environment> closure_;
  class Interpreter* interpreter_{nullptr};

  std::vector<RuntimeValue> fixed_defaults_;
  std::size_t required_count_{0UZ};
  MaskType return_type_mask_{std::to_underlying(TypeFlag::Any)};
  std::string_view first_param_name_;
  bool has_explicit_input_param_{false};
  bool has_any_defaults_{false};

  // deep copies the value if underlying RuntimeValue is a pointer
  [[nodiscard]] static auto clone_if_mutable(RuntimeValue const& val)
    -> RuntimeValue {
    if(auto const* arr = std::get_if<ArrayType>(&val))
      return RuntimeValue{(*arr)->clone()};
    if(auto const* dict = std::get_if<DictType>(&val))
      return RuntimeValue{(*dict)->clone()};
    if(auto const* df = std::get_if<DataFrameType>(&val))
      return RuntimeValue{(*df)->clone()};
    if(auto const* mat = std::get_if<MatrixType>(&val))
      return RuntimeValue{std::make_shared<Eigen::MatrixXd>(**mat)};
    return val;
  }

  template <typename FindFn>
  [[nodiscard]] auto invoke_impl(FindFn&& find_arg) -> Expected<RuntimeValue>;

 public:
  UserCallable(
    LambdaExprIndex lambda_idx,
    AstArena const* ast,
    std::string name,
    std::shared_ptr<Environment> closure,
    Interpreter* interpreter
  )
      : lambda_idx_{lambda_idx},
        ast_{ast},
        func_name_{std::move(name)},
        closure_{std::move(closure)},
        interpreter_{interpreter} {
    if(ast_ && lambda_idx_.is_valid()) {
      auto const& lam = ast_->lambda(lambda_idx_);
      return_type_mask_ = lam.return_type_mask;
      auto const params = ast_->params(lam);
      if(!params.empty()) {
        first_param_name_ = params[0].name;
      }
      for(auto const& p : params) {
        if(p.name == "input")
          has_explicit_input_param_ = true;
        if(p.has_default())
          has_any_defaults_ = true;
        else
          ++required_count_;
      }
    }
  }

  [[nodiscard]] auto bind_defaults() -> Expected<void>;

  [[nodiscard]] auto lambda_index() const noexcept -> LambdaExprIndex {
    return lambda_idx_;
  }

  [[nodiscard]] auto required_count() const noexcept -> std::size_t {
    return required_count_;
  }

  [[nodiscard]] auto name() const noexcept -> std::string_view override {
    return func_name_;
  }

  [[nodiscard]] auto return_type_mask() const noexcept -> MaskType override {
    return return_type_mask_;
  }

  [[nodiscard]] auto call(ArgsMap const& args)
    -> Expected<RuntimeValue> override;

  [[nodiscard]] auto call_span(
    std::span<std::pair<std::string_view, RuntimeValue> const> args
  ) -> Expected<RuntimeValue>;
};

class Interpreter {
  std::shared_ptr<Environment> globals_;
  Registry const& registry_;
  AstArena const* ast_{nullptr};
  std::string_view source_;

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
  explicit Interpreter(
    std::string_view source, Registry const& registry = Registry::instance()
  )
      : globals_{std::make_shared<Environment>()},
        registry_{registry},
        source_{source} {}

  [[nodiscard]] auto execute(AstArena const& ast) -> Expected<void> {
    ast_ = &ast;
    auto const decls = ast.decls();
    std::vector<std::shared_ptr<UserCallable>> registered_callables;
    registered_callables.reserve(decls.size());

    for(auto const& decl : decls) {
      if(auto const* state_decl = std::get_if<StateDecl>(&decl)) {
        auto callable = std::make_shared<UserCallable>(
          state_decl->lambda,
          ast_,
          std::string(state_decl->name),
          globals_,
          this
        );
        globals_->define(state_decl->name, LambdaType{callable});
        registered_callables.push_back(std::move(callable));
      } else if(auto const* fn_decl = std::get_if<FuncDecl>(&decl)) {
        auto callable = std::make_shared<UserCallable>(
          fn_decl->lambda, ast_, std::string(fn_decl->name), globals_, this
        );
        globals_->define(fn_decl->name, LambdaType{callable});
        registered_callables.push_back(std::move(callable));
      }
    }

    for(auto const& callable : registered_callables) {
      if(auto res = callable->bind_defaults(); !res)
        return res;
    }

    for(auto const& decl : decls) {
      if(auto const* pipe_decl = std::get_if<PipelineDecl>(&decl)) {
        if(auto res = execute_pipeline(*pipe_decl); !res)
          return res;
      }
    }
    return {};
  }

  [[nodiscard]] auto evaluate_block(
    StmtRange body_range, std::shared_ptr<Environment> env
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

    for(auto const& stmt : ast_->body(body_range)) {
      auto stmt_res = execute_stmt(stmt);
      if(!stmt_res) {
        return std::unexpected(std::move(stmt_res.error()));
      }
      if(stmt_res->has_value()) {
        return std::move(**stmt_res);
      }
    }

    return RuntimeValue{NaType{}};
  }

  [[nodiscard]] auto evaluate_expr(
    ExprIndex expr, std::shared_ptr<Environment> env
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
    return evaluate(expr);
  }

  [[nodiscard]] auto get_source() const noexcept -> std::string_view {
    return source_;
  }

  [[nodiscard]] auto get_pipeline_var(std::string_view name) const noexcept
    -> RuntimeValue const* {
    if(
      auto const it = pipeline_memory_.find(name); it != pipeline_memory_.end()
    ) {
      return &it->second;
    }
    return nullptr;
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
  [[nodiscard]] static auto runtime_type_name(RuntimeValue const& v) noexcept
    -> std::string_view {
    return std::visit(
      [](auto&& arg) -> std::string_view {
        return type_name_of<std::decay_t<decltype(arg)>>();
      },
      v
    );
  }

  [[nodiscard]] static auto apply_numeric_op(
    TokenType op, NumericType l, NumericType r
  ) -> Expected<RuntimeValue> {
    switch(op) {
      case TokenType::OpPlus:
        return RuntimeValue{l + r};
      case TokenType::OpMinus:
        return RuntimeValue{l - r};
      case TokenType::OpMultiply:
        return RuntimeValue{l * r};
      case TokenType::OpDivide:
        return (r == 0.0) ? RuntimeValue{NaType{}} : RuntimeValue{l / r};
      case TokenType::OpModulo:
        return (r == 0.0) ? RuntimeValue{NaType{}}
                          : RuntimeValue{std::fmod(l, r)};
      case TokenType::OpPower:
        return RuntimeValue{std::pow(l, r)};
      case TokenType::OpGreater:
        return RuntimeValue{l > r};
      case TokenType::OpLess:
        return RuntimeValue{l < r};
      case TokenType::OpGreaterEqual:
        return RuntimeValue{l >= r};
      case TokenType::OpLessEqual:
        return RuntimeValue{l <= r};
      case TokenType::OpEqual:
        return RuntimeValue{l == r};
      case TokenType::OpNotEqual:
        return RuntimeValue{l != r};
      default:
        return make_error(
          ErrorCode::UnsupportedOperator,
          "unsupported operator '{}' for numeric operands.",
          to_string(op)
        );
    }
  }

  // unary operations with vector/matrix broadcasting and NA propagation
  [[nodiscard]] static auto eval_unary_val(
    TokenType op, RuntimeValue const& val
  ) -> Expected<RuntimeValue> {
    if(std::holds_alternative<NaType>(val)) {
      if(op == TokenType::OpMinus || op == TokenType::KwNot)
        return RuntimeValue{NaType{}};
    }

    if(auto const* arr = std::get_if<ArrayType>(&val)) {
      auto res_arr = std::make_shared<data_structs::Array>();
      for(auto const& elem : (*arr)->get_vec()) {
        auto elem_res = eval_unary_val(op, elem);
        if(!elem_res)
          return elem_res;
        res_arr->push(std::move(*elem_res));
      }
      return RuntimeValue{std::move(res_arr)};
    }

    if(op == TokenType::OpMinus) {
      if(auto const* n = std::get_if<NumericType>(&val))
        return RuntimeValue{-*n};
      if(auto const* m = std::get_if<MatrixType>(&val))
        return RuntimeValue{std::make_shared<Eigen::MatrixXd>(-(**m))};

      return make_error(
        ErrorCode::InvalidArgumentType,
        "unary '-' requires numeric, array, or matrix operand, but got '{}'.",
        runtime_type_name(val)
      );
    }

    if(op == TokenType::KwNot) {
      if(auto const* b = std::get_if<BooleanType>(&val))
        return RuntimeValue{!*b};

      return make_error(
        ErrorCode::InvalidArgumentType,
        "unary 'not' requires bool or bool array operand, but got '{}'.",
        runtime_type_name(val)
      );
    }

    return make_error(
      ErrorCode::UnsupportedOperator, "unsupported unary operator '{}'.", op
    );
  }

  // binary operations with strict typing
  // (implicit promotion prohibited)
  [[nodiscard]] static auto eval_binary_val(
    TokenType op, RuntimeValue const& left, RuntimeValue const& right
  ) -> Expected<RuntimeValue> {
    // array broadcasting (array op array, array op scalar, scalar op array)
    auto const* l_arr = std::get_if<ArrayType>(&left);
    auto const* r_arr = std::get_if<ArrayType>(&right);

    if(l_arr && r_arr) {
      auto const& l_vec = (*l_arr)->get_vec();
      auto const& r_vec = (*r_arr)->get_vec();
      if(l_vec.size() != r_vec.size()) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "array lengths must match for element-wise '{}' ({} vs {}).",
          op,
          l_vec.size(),
          r_vec.size()
        );
      }
      auto res_arr = std::make_shared<data_structs::Array>();
      for(auto i = 0UZ; i < l_vec.size(); ++i) {
        auto elem_res = eval_binary_val(op, l_vec[i], r_vec[i]);
        if(!elem_res)
          return elem_res;
        res_arr->push(std::move(*elem_res));
      }
      return RuntimeValue{std::move(res_arr)};
    }

    if(l_arr && !r_arr) {
      // do not allow array op matrix or array op dataframe/dict/lambda
      if(
        std::holds_alternative<MatrixType>(right) ||
        std::holds_alternative<DataFrameType>(right) ||
        std::holds_alternative<DictType>(right) ||
        std::holds_alternative<LambdaType>(right)
      ) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "operator '{}' is not supported between 'array' and '{}'.",
          op,
          runtime_type_name(right)
        );
      }
      auto const& l_vec = (*l_arr)->get_vec();
      auto res_arr = std::make_shared<data_structs::Array>();
      for(auto const& elem : l_vec) {
        auto elem_res = eval_binary_val(op, elem, right);
        if(!elem_res)
          return elem_res;
        res_arr->push(std::move(*elem_res));
      }
      return RuntimeValue{std::move(res_arr)};
    }

    if(!l_arr && r_arr) {
      if(
        std::holds_alternative<MatrixType>(left) ||
        std::holds_alternative<DataFrameType>(left) ||
        std::holds_alternative<DictType>(left) ||
        std::holds_alternative<LambdaType>(left)
      ) {
        return make_error(
          ErrorCode::InvalidArgumentType,
          "operator '{}' is not supported between '{}' and 'array'.",
          op,
          runtime_type_name(left)
        );
      }
      auto const& r_vec = (*r_arr)->get_vec();
      auto res_arr = std::make_shared<data_structs::Array>();
      for(auto const& elem : r_vec) {
        auto elem_res = eval_binary_val(op, left, elem);
        if(!elem_res)
          return elem_res;
        res_arr->push(std::move(*elem_res));
      }
      return RuntimeValue{std::move(res_arr)};
    }

    // matrix operations
    // (matrix op matrix, matrix op numeric, numeric op matrix)
    auto const* l_mat = std::get_if<MatrixType>(&left);
    auto const* r_mat = std::get_if<MatrixType>(&right);

    if(l_mat && r_mat) {
      auto const& lm = **l_mat;
      auto const& rm = **r_mat;
      if(lm.rows() != rm.rows() || lm.cols() != rm.cols()) {
        return make_error(
          ErrorCode::DimensionMismatch,
          "matrix dimensions must agree for '{}' ({}x{} vs {}x{}).",
          op,
          lm.rows(),
          lm.cols(),
          rm.rows(),
          rm.cols()
        );
      }
      switch(op) {
        case TokenType::OpPlus:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(lm + rm)};
        case TokenType::OpMinus:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(lm - rm)};
        case TokenType::OpMultiply:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>(lm.cwiseProduct(rm))};
        case TokenType::OpDivide:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>(lm.cwiseQuotient(rm))};
        case TokenType::OpModulo:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(lm.binaryExpr(
            rm, [](double a, double b) { return std::fmod(a, b); }
          ))};
        case TokenType::OpPower:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(
            lm.binaryExpr(rm, [](double a, double b) { return std::pow(a, b); })
          )};
        case TokenType::OpEqual:
          return RuntimeValue{BooleanType{lm == rm}};
        case TokenType::OpNotEqual:
          return RuntimeValue{BooleanType{lm != rm}};
        default:
          return make_error(
            ErrorCode::UnsupportedOperator,
            "operator '{}' is not supported between matrices.",
            op
          );
      }
    }

    if(l_mat && std::holds_alternative<NumericType>(right)) {
      auto const& lm = **l_mat;
      double const s = std::get<NumericType>(right);
      switch(op) {
        case TokenType::OpPlus:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>((lm.array() + s).matrix())};
        case TokenType::OpMinus:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>((lm.array() - s).matrix())};
        case TokenType::OpMultiply:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(lm * s)};
        case TokenType::OpDivide:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>((lm.array() / s).matrix())};
        case TokenType::OpModulo:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(
            lm.unaryExpr([s](double a) { return std::fmod(a, s); })
          )};
        case TokenType::OpPower:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>(lm.array().pow(s).matrix())};
        default:
          return make_error(
            ErrorCode::UnsupportedOperator,
            "operator '{}' is not supported between 'matrix' and 'numeric'.",
            op
          );
      }
    }

    if(std::holds_alternative<NumericType>(left) && r_mat) {
      double const s = std::get<NumericType>(left);
      auto const& rm = **r_mat;
      switch(op) {
        case TokenType::OpPlus:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>((s + rm.array()).matrix())};
        case TokenType::OpMinus:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>((s - rm.array()).matrix())};
        case TokenType::OpMultiply:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(s * rm)};
        case TokenType::OpDivide:
          return RuntimeValue{
            std::make_shared<Eigen::MatrixXd>((s / rm.array()).matrix())};
        case TokenType::OpModulo:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(
            rm.unaryExpr([s](double b) { return std::fmod(s, b); })
          )};
        case TokenType::OpPower:
          return RuntimeValue{std::make_shared<Eigen::MatrixXd>(
            rm.unaryExpr([s](double b) { return std::pow(s, b); })
          )};
        default:
          return make_error(
            ErrorCode::UnsupportedOperator,
            "operator '{}' is not supported between 'numeric' and 'matrix'.",
            op
          );
      }
    }

    // boolean & Kleene three valued logic ('and', 'or', '==', '!=')
    auto const* lb = std::get_if<BooleanType>(&left);
    auto const* rb = std::get_if<BooleanType>(&right);
    bool const l_na = std::holds_alternative<NaType>(left);
    bool const r_na = std::holds_alternative<NaType>(right);

    if(op == TokenType::KwAnd || op == TokenType::KwOr) {
      if(lb && rb) {
        return RuntimeValue{op == TokenType::KwAnd ? (*lb && *rb)
                                                   : (*lb || *rb)};
      }
      // Kleene three valued logic with NA
      // (only when the other operand is bool or na)
      if((lb || l_na) && (rb || r_na)) {
        if(op == TokenType::KwAnd) {
          if((lb && !*lb) || (rb && !*rb))
            return RuntimeValue{false}; // false and na == false
          return RuntimeValue{NaType{}};
        }
        if(op == TokenType::KwOr) {
          if((lb && *lb) || (rb && *rb))
            return RuntimeValue{true}; // true or na == true
          return RuntimeValue{NaType{}};
        }
      }
      return make_error(
        ErrorCode::InvalidArgumentType,
        "logical operator '{}' requires 'bool' operands, but got '{}' and "
        "'{}'.",
        op,
        runtime_type_name(left),
        runtime_type_name(right)
      );
    }

    if(lb && rb) {
      if(op == TokenType::OpEqual)
        return RuntimeValue{*lb == *rb};
      if(op == TokenType::OpNotEqual)
        return RuntimeValue{*lb != *rb};
      return make_error(
        ErrorCode::InvalidArgumentType,
        "operator '{}' is not supported between 'bool' operands.",
        op
      );
    }

    // string operations (strictly string op string only to prevent promotion)
    // promotion is mostly prohibited because it may result in such
    // problems where language does unwanted things resulting in
    // strict type checking errors or losing information.
    auto const* ls = std::get_if<StringType>(&left);
    auto const* rs = std::get_if<StringType>(&right);
    if(ls && rs) {
      switch(op) {
        case TokenType::OpPlus:
          return RuntimeValue{*ls + *rs};
        case TokenType::OpEqual:
          return RuntimeValue{*ls == *rs};
        case TokenType::OpNotEqual:
          return RuntimeValue{*ls != *rs};
        case TokenType::OpLess:
          return RuntimeValue{*ls < *rs};
        case TokenType::OpGreater:
          return RuntimeValue{*ls > *rs};
        case TokenType::OpLessEqual:
          return RuntimeValue{*ls <= *rs};
        case TokenType::OpGreaterEqual:
          return RuntimeValue{*ls >= *rs};
        default:
          return make_error(
            ErrorCode::UnsupportedOperator,
            "operator '{}' is not supported between 'string' operands.",
            op
          );
      }
    }

    // numeric & na propagation
    auto const* ln = std::get_if<NumericType>(&left);
    auto const* rn = std::get_if<NumericType>(&right);

    if(ln && rn) {
      return apply_numeric_op(op, *ln, *rn);
    }

    // propagate na only when paired with numeric or na
    // (or == / != with bool/string)
    if(l_na && r_na) {
      return RuntimeValue{NaType{}};
    }
    if((ln && r_na) || (l_na && rn)) {
      return RuntimeValue{NaType{}};
    }
    if(
      ((ls && r_na) || (l_na && rs) || (lb && r_na) || (l_na && rb)) &&
      (op == TokenType::OpEqual || op == TokenType::OpNotEqual)
    ) {
      return RuntimeValue{NaType{}};
    }

    // everything else
    // (e.g.,
    //   string + numeric
    //   numeric + string,
    //   bool + numeric
    // ) is strictly forbidden!
    return make_error(
      ErrorCode::InvalidArgumentType,
      "operator '{}' is not supported between '{}' and '{}' (implicit type "
      "promotion is forbidden).",
      op,
      runtime_type_name(left),
      runtime_type_name(right)
    );
  }

  [[nodiscard]] auto execute_pipeline(PipelineDecl const& pipeline)
    -> Expected<void> {
    std::println("\n[pipeline {}]", pipeline.name);

    for(auto const& trans : ast_->transitions(pipeline)) {
      std::vector<RuntimeValue> current_data{};
      for(auto const arg_idx : ast_->initial_args(trans)) {
        if(auto const* var_expr = ast_->get_expr_if<VariableExpr>(arg_idx)) {
          if(
            auto const it = pipeline_memory_.find(var_expr->name);
            it != pipeline_memory_.end()
          ) {
            current_data.push_back(it->second);
            continue;
          }
        }
        auto eval_res = evaluate(arg_idx);
        if(!eval_res)
          return std::unexpected(std::move(eval_res.error()));
        current_data.push_back(std::move(*eval_res));
      }

      for(auto const& state_name : ast_->function_chain(trans)) {
        if(state_name == "Return")
          break;

        auto const* callable_opt = globals_->get(state_name);
        if(!callable_opt) {
          return make_error(
            ErrorCode::UndefinedSymbol,
            "pipeline '{}': undefined state '{}'.",
            pipeline.name,
            state_name
          );
        }

        auto const* callable_ptr = std::get_if<LambdaType>(callable_opt);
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
            "pipeline '{}' tried to call '{}' which is not a user-defined "
            "state.",
            pipeline.name,
            state_name
          );
        }

        ArgsMap args{};
        auto const ast_params = ast_->params(user_state->lambda_index());
        auto const req_count = user_state->required_count();

        if(
          current_data.size() < req_count ||
          current_data.size() > ast_params.size()
        ) {
          return make_error(
            ErrorCode::MissingArgument,
            "state '{}' expects between {} and {} arguments, but pipeline "
            "provided {}.",
            state_name,
            req_count,
            ast_params.size(),
            current_data.size()
          );
        }

        if(current_data.size() == req_count) {
          auto data_idx = 0UZ;
          for(auto const& param : ast_params) {
            if(!param.has_default()) {
              args[std::string(param.name)] = current_data[data_idx++];
            }
          }
        } else {
          for(auto i = 0UZ; i < current_data.size(); ++i) {
            args[std::string(ast_params[i].name)] = current_data[i];
          }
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
    if(!val) {
      val.error().attach_location(stmt.line, stmt.column, stmt.name, source_);
      return std::unexpected(std::move(val.error()));
    }

    if(auto chk = check_type(stmt.name, stmt.type_mask, *val); !chk) {
      chk.error().attach_location(stmt.line, stmt.column, stmt.name, source_);
      return std::unexpected(std::move(chk.error()));
    }

    globals_->define(stmt.name, std::move(*val));
    return std::nullopt;
  }

  [[nodiscard]] auto execute_stmt_impl(ReturnStmt const& stmt) -> StmtResult {
    auto val = evaluate(stmt.value);
    if(!val) {
      val.error().attach_location(stmt.line, stmt.column, "return", source_);
      return std::unexpected(std::move(val.error()));
    }

    return std::optional<RuntimeValue>{std::move(*val)};
  }

  [[nodiscard]] auto execute_stmt_impl(ExprStmt const& stmt) -> StmtResult {
    auto val = evaluate(stmt.expr);
    if(!val)
      return std::unexpected(std::move(val.error()));

    return std::nullopt;
  }

  [[nodiscard]] auto evaluate(ExprIndex idx) -> Expected<RuntimeValue> {
    switch(idx.kind()) {
      case ExprKind::Empty:
        return RuntimeValue{NaType{}};
      case ExprKind::Number:
        return RuntimeValue{ast_->number(idx)};
      case ExprKind::String:
        return RuntimeValue{StringType{ast_->string(idx)}};
      case ExprKind::BoolFalse:
        return RuntimeValue{false};
      case ExprKind::BoolTrue:
        return RuntimeValue{true};
      case ExprKind::Variable:
        return evaluate_variable(ast_->variable(idx));
      case ExprKind::Binary:
        return evaluate_binary(ast_->binary(idx));
      case ExprKind::Unary:
        return evaluate_unary(ast_->unary(idx));
      case ExprKind::Lambda:
        return evaluate_lambda(AstArena::lambda_index(idx));
      case ExprKind::Call:
        return evaluate_call(ast_->call(idx));
    }
    return RuntimeValue{NaType{}};
  }

  [[nodiscard]] auto evaluate_variable(VariableExpr const& expr)
    -> Expected<RuntimeValue> {
    if(auto const* val = globals_->get(expr.name)) {
      return *val;
    }
    if(auto const it = registry_.find(expr.name); it != registry_.end()) {
      return RuntimeValue{LambdaType{it->second}};
    }
    auto err = make_error(
      ErrorCode::UndefinedSymbol,
      "undefined variable or function: '{}'.",
      expr.name
    );
    err.error().attach_location(expr.line, expr.column, expr.name, source_);
    return err;
  }

  [[nodiscard]] auto evaluate_binary(BinaryExpr const& expr)
    -> Expected<RuntimeValue> {
    auto left_res = evaluate(expr.left);
    if(!left_res)
      return left_res;

    if(auto const* lb = std::get_if<BooleanType>(&*left_res)) {
      if(expr.op == TokenType::KwAnd && !*lb)
        return RuntimeValue{false};
      if(expr.op == TokenType::KwOr && *lb)
        return RuntimeValue{true};
    }

    auto right_res = evaluate(expr.right);
    if(!right_res)
      return right_res;

    auto res = eval_binary_val(expr.op, *left_res, *right_res);
    if(!res) {
      res.error().attach_location(
        expr.line, expr.column, to_string(expr.op), source_
      );
    }
    return res;
  }

  [[nodiscard]] auto evaluate_unary(UnaryExpr const& expr)
    -> Expected<RuntimeValue> {
    auto right_res = evaluate(expr.right);
    if(!right_res)
      return right_res;

    auto res = eval_unary_val(expr.op, *right_res);
    if(!res) {
      res.error().attach_location(
        expr.line, expr.column, to_string(expr.op), source_
      );
    }
    return res;
  }

  [[nodiscard]] auto evaluate_lambda(LambdaExprIndex idx)
    -> Expected<RuntimeValue> {
    auto callable =
      std::make_shared<UserCallable>(idx, ast_, "anonymous", globals_, this);
    if(auto res = callable->bind_defaults(); !res)
      return std::unexpected(std::move(res.error()));
    return RuntimeValue{LambdaType{std::move(callable)}};
  }

  [[nodiscard]] auto evaluate_call(CallExpr const& expr)
    -> Expected<RuntimeValue> {
    auto const args = ast_->arguments(expr);
    LambdaType callable;

    if(auto it = registry_.find(expr.function_name); it != registry_.end()) {
      callable = it->second;
    } else {
      auto const* potential_func = globals_->get(expr.function_name);
      if(!potential_func) {
        auto err = make_error(
          ErrorCode::UndefinedSymbol,
          "undefined function '{}'.",
          expr.function_name
        );
        err.error().attach_location(
          expr.line, expr.column, expr.function_name, source_
        );
        return err;
      }
      auto const* fn_ptr = std::get_if<LambdaType>(potential_func);
      if(!fn_ptr) {
        auto err = make_error(
          ErrorCode::NotInvocable,
          "symbol '{}' is not invocable.",
          expr.function_name
        );
        err.error().attach_location(
          expr.line, expr.column, expr.function_name, source_
        );
        return err;
      }
      callable = *fn_ptr;
    }

    if(auto* user_fn = dynamic_cast<UserCallable*>(callable.get())) {
      std::vector<std::pair<std::string_view, RuntimeValue>> eval_args;
      eval_args.reserve(args.size());
      for(auto const& arg : args) {
        auto val_res = evaluate(arg.value);
        if(!val_res)
          return val_res;
        eval_args.emplace_back(arg.name, std::move(*val_res));
      }
      auto call_res = user_fn->call_span(eval_args);
      if(!call_res) {
        call_res.error().attach_location(
          expr.line, expr.column, expr.function_name, source_
        );
      }
      return call_res;
    }

    ArgsMap evaluated_args{};
    auto auto_idx = 0UZ;
    auto const specs = callable->param_specs();
    bool const map_first_input =
      callable->has_param_specs() && !specs.empty() &&
      !std::ranges::any_of(specs, [](ParamSpec const& s) {
        return s.name == "input";
      });
    for(auto const& arg : args) {
      std::string key;
      if(arg.name.empty()) {
        key = std::format("_{}", auto_idx++);
      } else if(map_first_input && arg.name == "input") {
        key = std::string(specs[0].name);
      } else {
        key = std::string(arg.name);
      }
      auto val_res = evaluate(arg.value);
      if(!val_res)
        return val_res;
      evaluated_args[std::move(key)] = std::move(*val_res);
    }

    auto call_res = callable->call(evaluated_args);
    if(!call_res) {
      call_res.error().attach_location(
        expr.line, expr.column, expr.function_name, source_
      );
    }
    return call_res;
  }
};

[[nodiscard]] auto UserCallable::bind_defaults() -> Expected<void> {
  if(!has_any_defaults_)
    return {};

  auto const params = ast_->params(lambda_idx_);
  fixed_defaults_.clear();
  fixed_defaults_.resize(params.size(), NaType{});

  for(auto i = 0UZ; i < params.size(); ++i) {
    auto const& param = params[i];
    if(!param.has_default())
      continue;

    auto val_res = interpreter_->evaluate_expr(param.default_value, closure_);
    if(!val_res) {
      val_res.error().attach_location(
        param.line, param.column, param.name, interpreter_->get_source()
      );
      return std::unexpected(std::move(val_res.error()));
    }

    if(
      auto chk =
        interpreter_->check_type(param.name, param.type_mask, *val_res);
      !chk
    ) {
      chk.error().attach_location(
        param.line, param.column, param.name, interpreter_->get_source()
      );
      return std::unexpected(std::move(chk.error()));
    }

    fixed_defaults_[i] = std::move(*val_res);
  }
  return {};
}

template <typename FindFn>
[[nodiscard]] auto UserCallable::invoke_impl(FindFn&& find_arg)
  -> Expected<RuntimeValue> {
  auto const& lam = ast_->lambda(lambda_idx_);
  auto const params = ast_->params(lam);
  auto local_env =
    std::make_shared<Environment>(closure_, params.size() + lam.body.size());

  for(auto i = 0UZ; i < params.size(); ++i) {
    auto const& param = params[i];
    if(auto const* matched_arg = find_arg(param.name)) {
      if(
        auto chk =
          interpreter_->check_type(param.name, param.type_mask, *matched_arg);
        !chk
      ) {
        return std::unexpected(std::move(chk.error()));
      }
      local_env->define(param.name, *matched_arg);
    } else if(param.has_default()) {
      local_env->define(param.name, clone_if_mutable(fixed_defaults_[i]));
    } else {
      return make_error(
        ErrorCode::MissingArgument,
        "in '{}': required parameter '{}' was not provided.",
        name(),
        param.name
      );
    }
  }

  auto result = interpreter_->evaluate_block(lam.body, local_env);
  if(!result)
    return result;

  if(
    auto chk = interpreter_->check_type(name(), lam.return_type_mask, *result);
    !chk
  ) {
    return std::unexpected(std::move(chk.error()));
  }

  return result;
}

[[nodiscard]] auto UserCallable::call(ArgsMap const& args)
  -> Expected<RuntimeValue> {
  return invoke_impl([&](std::string_view p_name) -> RuntimeValue const* {
    if(auto const it = args.find(p_name); it != args.end()) {
      return &it->second;
    }
    if(!has_explicit_input_param_ && p_name == first_param_name_) {
      if(auto const in_it = args.find("input"); in_it != args.end()) {
        return &in_it->second;
      }
      if(auto const idx_it = args.find("_0"); idx_it != args.end()) {
        return &idx_it->second;
      }
    }
    return nullptr;
  });
}

[[nodiscard]] auto UserCallable::call_span(
  std::span<std::pair<std::string_view, RuntimeValue> const> args
) -> Expected<RuntimeValue> {
  return invoke_impl([&](std::string_view p_name) -> RuntimeValue const* {
    for(auto const& [k, v] : args) {
      if(k == p_name)
        return &v;
    }
    if(!has_explicit_input_param_ && p_name == first_param_name_) {
      for(auto const& [k, v] : args) {
        if(k == "input" || k.empty())
          return &v;
      }
    }
    return nullptr;
  });
}
} // namespace state::interpreter