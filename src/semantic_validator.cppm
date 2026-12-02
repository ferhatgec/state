// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
export module semantic_validator;

import std;
import parser;
import type_flag;
import token_type;
import builtins;
import state;

using namespace state::parser;
using namespace state::runtime_value;

export namespace state::validator {
using state::runtime_value::Error;
using state::runtime_value::SemanticError;

class SemanticValidator {
  struct FuncSignature {
    ParamRange params{};
    std::unordered_map<std::string_view, MaskType> required_params;
    std::unordered_map<std::string_view, MaskType> default_params;
    MaskType return_type_mask{std::to_underlying(TypeFlag::Any)};
    bool has_explicit_input{false};
  };

  std::unordered_map<std::string_view, FuncSignature> declared_states_;
  std::unordered_map<std::string_view, FuncSignature> declared_funcs_;
  std::unordered_set<std::string_view> declared_pipelines_;
  std::vector<std::unordered_map<std::string_view, MaskType>> scopes_;
  std::vector<MaskType> return_type_stack_;
  std::vector<SemanticError> errors_;
  AstArena const* ast_{nullptr};
  std::string_view source_;
  builtins::Registry const& registry_;

 public:
  explicit SemanticValidator(
    builtins::Registry const& registry = builtins::Registry::instance()
  ) noexcept
      : registry_{registry} {}

  // flush() then use same SemanticValidator instance for different AST.
  auto flush() noexcept -> void {
    declared_states_.clear();
    declared_funcs_.clear();
    declared_pipelines_.clear();
    scopes_.clear();
    return_type_stack_.clear();
    errors_.clear();
    ast_ = nullptr;
    source_ = {};
  }

  [[nodiscard]] auto validate(AstArena const& ast, std::string_view source = "")
    -> std::expected<void, std::span<SemanticError const>> {
    flush();
    ast_ = &ast;
    source_ = source;

    using enum ErrorCode;

    for(auto const& decl : ast.decls()) {
      if(auto const* st = std::get_if<StateDecl>(&decl)) {
        auto sig = build_signature(st->name, st->lambda);
        if(registry_.contains(st->name)) {
          record_error(
            DuplicateDeclaration,
            st->line,
            st->column,
            st->name,
            "state '{}' cannot shadow built-in function of the same name.",
            st->name
          );
        } else if(declared_funcs_.contains(st->name)) {
          record_error(
            DuplicateDeclaration,
            st->line,
            st->column,
            st->name,
            "'{}' has already been declared as a function.",
            st->name
          );
        } else if(!declared_states_.emplace(st->name, std::move(sig)).second) {
          record_error(
            DuplicateDeclaration,
            st->line,
            st->column,
            st->name,
            "state named '{}' has already been declared.",
            st->name
          );
        }
      } else if(auto const* fn = std::get_if<FuncDecl>(&decl)) {
        auto sig = build_signature(fn->name, fn->lambda);
        if(registry_.contains(fn->name)) {
          record_error(
            DuplicateDeclaration,
            fn->line,
            fn->column,
            fn->name,
            "function '{}' cannot shadow built-in function of the same name.",
            fn->name
          );
        } else if(declared_states_.contains(fn->name)) {
          record_error(
            DuplicateDeclaration,
            fn->line,
            fn->column,
            fn->name,
            "'{}' has already been declared as a state.",
            fn->name
          );
        } else if(!declared_funcs_.emplace(fn->name, std::move(sig)).second) {
          record_error(
            DuplicateDeclaration,
            fn->line,
            fn->column,
            fn->name,
            "function named '{}' has already been declared.",
            fn->name
          );
        }
      } else if(auto const* pipe = std::get_if<PipelineDecl>(&decl)) {
        if(!declared_pipelines_.insert(pipe->name).second) {
          record_error(
            DuplicateDeclaration,
            pipe->line,
            pipe->column,
            pipe->name,
            "pipeline named '{}' has already been declared.",
            pipe->name
          );
        }
      }
    }

    if(declared_pipelines_.empty()) {
      record_error(
        MissingPipeline,
        0U,
        0U,
        "pipeline",
        "program must contain at least one pipeline."
      );
    }

    for(auto const& decl : ast.decls()) {
      std::visit([this](auto&& d) -> void { validate_decl(d); }, decl);
    }

    ast_ = nullptr;
    if(!errors_.empty()) {
      return std::unexpected(std::span<SemanticError const>{errors_});
    }
    return {};
  }

 private:
  template <typename... Args>
  auto record_error(
    ErrorCode code,
    std::uint32_t line,
    std::uint32_t column,
    std::string_view origin,
    std::format_string<Args...> fmt,
    Args&&... args
  ) -> void {
    errors_.emplace_back(
      code,
      line,
      column,
      origin,
      source_,
      std::format(fmt, std::forward<Args>(args)...)
    );
  }

  [[nodiscard]] auto build_signature(
    std::string_view decl_name, LambdaExprIndex lambda_idx
  ) -> FuncSignature {
    auto const& lambda = ast_->lambda(lambda_idx);
    auto const params = ast_->params(lambda);
    FuncSignature sig{
      .params = lambda.params,
      .required_params = {},
      .default_params = {},
      .return_type_mask = lambda.return_type_mask,
      .has_explicit_input = false,
    };

    for(auto const& param : params) {
      if(
        sig.required_params.contains(param.name) ||
        sig.default_params.contains(param.name)
      ) {
        record_error(
          ErrorCode::DuplicateDeclaration,
          param.line,
          param.column,
          param.name,
          "duplicate parameter '{}' in '{}'.",
          param.name,
          decl_name
        );
        continue;
      }

      if(param.name == "input") {
        sig.has_explicit_input = true;
      }

      if(param.has_default()) {
        sig.default_params.emplace(param.name, param.type_mask);
      } else {
        sig.required_params.emplace(param.name, param.type_mask);
      }
    }
    return sig;
  }

  auto validate_lambda_params_and_body(
    std::string_view decl_name,
    LambdaExprIndex lambda_idx,
    std::uint32_t line = 0U,
    std::uint32_t column = 0U
  ) -> void {
    auto const& lambda = ast_->lambda(lambda_idx);
    auto const params = ast_->params(lambda);
    auto const body = ast_->body(lambda);

    for(auto const& param : params) {
      if(!param.has_default())
        continue;

      validate_expr(param.default_value);

      MaskType const def_mask = infer_expr_type(param.default_value);
      if(def_mask != 0 && (param.type_mask & def_mask) == 0) {
        record_error(
          ErrorCode::TypeMismatch,
          param.line,
          param.column,
          param.name,
          "default value for parameter '{}' in '{}' has incompatible type '{}' "
          "(expected '{}').",
          param.name,
          decl_name,
          mask_to_string(def_mask),
          mask_to_string(param.type_mask)
        );
      }
    }

    std::unordered_map<std::string_view, MaskType> local_scope;
    local_scope.reserve(params.size());
    for(auto const& param : params) {
      local_scope[param.name] = param.type_mask;
    }

    return_type_stack_.push_back(lambda.return_type_mask);
    scopes_.push_back(std::move(local_scope));
    bool has_return = false;
    for(auto const& stmt : body) {
      if(std::holds_alternative<ReturnStmt>(stmt)) {
        has_return = true;
      }
      validate_stmt(stmt);
    }
    scopes_.pop_back();
    return_type_stack_.pop_back();

    if(
      !has_return &&
      (lambda.return_type_mask & std::to_underlying(TypeFlag::Na)) == 0
    ) {
      record_error(
        ErrorCode::TypeMismatch,
        line,
        column,
        decl_name,
        "function/state '{}' expects return type '{}', but has no return "
        "statement.",
        decl_name,
        mask_to_string(lambda.return_type_mask)
      );
    }
  }

  auto validate_decl(StateDecl const& state) -> void {
    auto const& lambda = ast_->lambda(state.lambda);
    if(lambda.params.empty()) {
      record_error(
        ErrorCode::InvalidStateCall,
        state.line,
        state.column,
        state.name,
        "state '{}' must have at least one argument.",
        state.name
      );
    }
    if(lambda.return_type_mask == std::to_underlying(TypeFlag::Na)) {
      record_error(
        ErrorCode::InvalidStateCall,
        state.line,
        state.column,
        state.name,
        "state '{}' cannot return 'na'.",
        state.name
      );
    }

    validate_lambda_params_and_body(
      state.name, state.lambda, state.line, state.column
    );
  }

  auto validate_decl(FuncDecl const& func) -> void {
    validate_lambda_params_and_body(
      func.name, func.lambda, func.line, func.column
    );
  }

  auto validate_decl(PipelineDecl const& pipeline) -> void {
    scopes_.emplace_back();
    for(auto const& trans : ast_->transitions(pipeline)) {
      auto const init_args = ast_->initial_args(trans);
      std::vector<MaskType> current_masks;
      current_masks.reserve(init_args.size());
      for(auto const arg_idx : init_args) {
        validate_expr(arg_idx);
        current_masks.push_back(infer_expr_type(arg_idx));
      }

      for(auto const& call : ast_->function_chain(trans)) {
        if(call == "Return") {
          break;
        }
        auto const st_it = declared_states_.find(call);
        if(st_it == declared_states_.end()) {
          record_error(
            ErrorCode::InvalidStateCall,
            pipeline.line,
            pipeline.column,
            call,
            "pipeline '{}' calls '{}', but pipelines can only call states.",
            pipeline.name,
            call
          );
          current_masks = {std::to_underlying(TypeFlag::Any)};
          continue;
        }

        auto const& sig = st_it->second;
        auto const ast_params = ast_->params(sig.params);
        auto const provided_count = current_masks.size();
        auto const min_count = sig.required_params.size();
        auto const max_count = ast_params.size();
        if(provided_count < min_count || provided_count > max_count) {
          record_error(
            ErrorCode::MissingArgument,
            pipeline.line,
            pipeline.column,
            call,
            "state '{}' expects between {} and {} arguments, but pipeline '{}' "
            "provided {}.",
            call,
            min_count,
            max_count,
            pipeline.name,
            provided_count
          );
        } else {
          if(provided_count == min_count) {
            auto data_idx = 0UZ;
            for(auto const& param : ast_params) {
              if(!param.has_default()) {
                MaskType const arg_mask = current_masks[data_idx++];
                if(arg_mask != 0 && (param.type_mask & arg_mask) == 0) {
                  record_error(
                    ErrorCode::TypeMismatch,
                    pipeline.line,
                    pipeline.column,
                    call,
                    "pipeline '{}' passes incompatible type '{}' to parameter "
                    "'{}' of state '{}' (expected '{}').",
                    pipeline.name,
                    mask_to_string(arg_mask),
                    param.name,
                    call,
                    mask_to_string(param.type_mask)
                  );
                }
              }
            }
          } else {
            for(auto i = 0UZ; i < provided_count; ++i) {
              MaskType const arg_mask = current_masks[i];
              auto const& param = ast_params[i];
              if(arg_mask != 0 && (param.type_mask & arg_mask) == 0) {
                record_error(
                  ErrorCode::TypeMismatch,
                  pipeline.line,
                  pipeline.column,
                  call,
                  "pipeline '{}' passes incompatible type '{}' to parameter "
                  "'{}' of state '{}' (expected '{}').",
                  pipeline.name,
                  mask_to_string(arg_mask),
                  param.name,
                  call,
                  mask_to_string(param.type_mask)
                );
              }
            }
          }
        }
        current_masks = {sig.return_type_mask};
      }

      if(!trans.target_var.empty()) {
        MaskType const out_mask =
          !current_masks.empty() && current_masks[0] != 0
            ? current_masks[0]
            : std::to_underlying(TypeFlag::Any);
        scopes_.back()[trans.target_var] = out_mask;
      }
    }
    scopes_.pop_back();
  }

  auto validate_stmt(Stmt const& stmt) -> void {
    std::visit([this](auto&& s) -> void { validate_stmt_impl(s); }, stmt);
  }

  auto validate_stmt_impl(LetStmt const& stmt) -> void {
    validate_expr(stmt.value);
    MaskType const val_mask = infer_expr_type(stmt.value);
    if(!stmt.has_explicit_type) {
      if(!scopes_.empty()) {
        scopes_.back()[stmt.name] =
          val_mask != 0 ? val_mask : std::to_underlying(TypeFlag::Any);
      }
      return;
    }

    if(val_mask != 0 && (stmt.type_mask & val_mask) == 0) {
      record_error(
        ErrorCode::TypeMismatch,
        stmt.line,
        stmt.column,
        stmt.name,
        "variable '{}' expects type '{}', but initialized with '{}'.",
        stmt.name,
        mask_to_string(stmt.type_mask),
        mask_to_string(val_mask)
      );
    }
    if(!scopes_.empty()) {
      scopes_.back()[stmt.name] = stmt.type_mask;
    }
  }

  auto validate_stmt_impl(ReturnStmt const& stmt) -> void {
    validate_expr(stmt.value);
    if(!return_type_stack_.empty()) {
      MaskType const expected_ret = return_type_stack_.back();
      MaskType const actual_ret = infer_expr_type(stmt.value);
      if(actual_ret != 0 && (expected_ret & actual_ret) == 0) {
        record_error(
          ErrorCode::TypeMismatch,
          stmt.line,
          stmt.column,
          "return",
          "return type mismatch: expected '{}', but returned '{}'.",
          mask_to_string(expected_ret),
          mask_to_string(actual_ret)
        );
      }
    }
  }

  auto validate_stmt_impl(ExprStmt const& stmt) -> void {
    validate_expr(stmt.expr);
  }

  auto validate_expr(ExprIndex idx) -> void {
    switch(idx.kind()) {
      case ExprKind::Empty:
      case ExprKind::Number:
      case ExprKind::String:
      case ExprKind::BoolFalse:
      case ExprKind::BoolTrue:
        return;
      case ExprKind::Variable:
        validate_variable(ast_->variable(idx));
        return;
      case ExprKind::Binary:
        validate_binary(ast_->binary(idx));
        return;
      case ExprKind::Unary:
        validate_unary(ast_->unary(idx));
        return;
      case ExprKind::Lambda: {
        auto const lam_idx = AstArena::lambda_index(idx);
        (void)build_signature("anonymous", lam_idx);
        validate_lambda_params_and_body("anonymous", lam_idx);
        return;
      }
      case ExprKind::Call:
        validate_call(ast_->call(idx));
        return;
    }
  }

  auto validate_variable(VariableExpr const& expr) -> void {
    if(
      lookup_var_type(expr.name).has_value() ||
      declared_funcs_.contains(expr.name) || registry_.contains(expr.name)
    ) {
      return;
    }
    record_error(
      ErrorCode::UndefinedSymbol,
      expr.line,
      expr.column,
      expr.name,
      "undefined variable '{}'.",
      expr.name
    );
  }

  auto validate_binary(BinaryExpr const& expr) -> void {
    validate_expr(expr.left);
    validate_expr(expr.right);
    MaskType const l_mask = infer_expr_type(expr.left);
    MaskType const r_mask = infer_expr_type(expr.right);
    if(
      l_mask != 0 && r_mask != 0 &&
      infer_binary_mask(expr.op, l_mask, r_mask) == 0
    ) {
      record_error(
        ErrorCode::TypeMismatch,
        expr.line,
        expr.column,
        to_string(expr.op),
        "operator '{}' is not supported between '{}' and '{}'.",
        expr.op,
        mask_to_string(l_mask),
        mask_to_string(r_mask)
      );
    }
  }

  auto validate_unary(UnaryExpr const& expr) -> void {
    validate_expr(expr.right);
    MaskType const r_mask = infer_expr_type(expr.right);
    if(r_mask != 0 && infer_unary_mask(expr.op, r_mask) == 0) {
      record_error(
        ErrorCode::TypeMismatch,
        expr.line,
        expr.column,
        to_string(expr.op),
        "unary operator '{}' is not supported for type '{}'.",
        expr.op,
        mask_to_string(r_mask)
      );
    }
  }

  auto validate_builtin_call(CallExpr const& expr, Callable const& builtin_fn)
    -> void {
    if(!builtin_fn.has_param_specs()) {
      return;
    }

    auto const specs = builtin_fn.param_specs();
    bool const has_explicit_input = std::ranges::any_of(
      specs, [](ParamSpec const& p) { return p.name == "input"; }
    );

    auto const args = ast_->arguments(expr);
    std::unordered_set<std::string_view> provided_params;
    provided_params.reserve(args.size());

    for(auto const& arg : args) {
      std::string_view target_name = arg.name;
      if(target_name == "input" && !has_explicit_input && !specs.empty()) {
        target_name = specs[0].name;
      }

      auto const spec_it = std::ranges::find_if(specs, [&](ParamSpec const& p) {
        return p.name == target_name;
      });
      if(spec_it == specs.end()) {
        record_error(
          ErrorCode::UnknownArgument,
          expr.line,
          expr.column,
          expr.function_name,
          "built-in function '{}' has no parameter named '{}'.",
          expr.function_name,
          arg.name
        );
        continue;
      }

      if(!provided_params.insert(target_name).second) {
        record_error(
          ErrorCode::DuplicateArgument,
          expr.line,
          expr.column,
          expr.function_name,
          "parameter '{}' is provided multiple times in call to '{}'.",
          target_name,
          expr.function_name
        );
        continue;
      }

      MaskType const arg_mask = infer_expr_type(arg.value);
      if(arg_mask != 0 && (spec_it->type_mask & arg_mask) == 0) {
        record_error(
          ErrorCode::TypeMismatch,
          expr.line,
          expr.column,
          expr.function_name,
          "argument '{}' in call to '{}' expects type '{}', but given '{}'.",
          target_name,
          expr.function_name,
          mask_to_string(spec_it->type_mask),
          mask_to_string(arg_mask)
        );
      }
    }

    for(auto const& spec : specs) {
      if(!spec.has_default && !provided_params.contains(spec.name)) {
        record_error(
          ErrorCode::MissingArgument,
          expr.line,
          expr.column,
          expr.function_name,
          "missing required argument '{}' in call to built-in function '{}'.",
          spec.name,
          expr.function_name
        );
      }
    }
  }

  auto validate_call(CallExpr const& expr) -> void {
    auto const args = ast_->arguments(expr);

    for(auto const& [name, value] : args) {
      validate_expr(value);
    }

    if(declared_states_.contains(expr.function_name)) {
      record_error(
        ErrorCode::InvalidStateCall,
        expr.line,
        expr.column,
        expr.function_name,
        "cannot call state '{}' from inside a function/state.",
        expr.function_name
      );
      return;
    }

    if(
      auto const reg_it = registry_.find(expr.function_name);
      reg_it != registry_.end()
    ) {
      validate_builtin_call(expr, *reg_it->second);
      return;
    }

    if(auto const var_mask = lookup_var_type(expr.function_name)) {
      if((*var_mask & std::to_underlying(TypeFlag::Func)) != 0) {
        return;
      }
      record_error(
        ErrorCode::NotInvocable,
        expr.line,
        expr.column,
        expr.function_name,
        "symbol '{}' of type '{}' is not invocable.",
        expr.function_name,
        mask_to_string(*var_mask)
      );
      return;
    }

    auto const it = declared_funcs_.find(expr.function_name);
    if(it == declared_funcs_.end()) {
      record_error(
        ErrorCode::UndefinedSymbol,
        expr.line,
        expr.column,
        expr.function_name,
        "undefined function '{}'.",
        expr.function_name
      );
      return;
    }

    auto const& sig = it->second;
    auto const sig_params = ast_->params(sig.params);
    std::unordered_set<std::string_view> provided_params;
    provided_params.reserve(args.size());

    for(auto const& arg : args) {
      std::string_view target_name = arg.name;
      if(
        target_name == "input" && !sig.has_explicit_input && !sig_params.empty()
      ) {
        target_name = sig_params[0].name;
      }

      MaskType expected_mask{0};
      if(
        auto const req_it = sig.required_params.find(target_name);
        req_it != sig.required_params.end()
      ) {
        expected_mask = req_it->second;
      } else if(
        auto const def_it = sig.default_params.find(target_name);
        def_it != sig.default_params.end()
      ) {
        expected_mask = def_it->second;
      } else {
        record_error(
          ErrorCode::UnknownArgument,
          expr.line,
          expr.column,
          expr.function_name,
          "function '{}' has no parameter named '{}'.",
          expr.function_name,
          arg.name
        );
        continue;
      }

      if(!provided_params.insert(target_name).second) {
        record_error(
          ErrorCode::DuplicateArgument,
          expr.line,
          expr.column,
          expr.function_name,
          "parameter '{}' is provided multiple times in call to '{}'.",
          target_name,
          expr.function_name
        );
        continue;
      }

      MaskType const arg_mask = infer_expr_type(arg.value);
      if(arg_mask != 0 && (expected_mask & arg_mask) == 0) {
        record_error(
          ErrorCode::TypeMismatch,
          expr.line,
          expr.column,
          expr.function_name,
          "argument '{}' in call to '{}' expects type '{}', but given '{}'.",
          target_name,
          expr.function_name,
          mask_to_string(expected_mask),
          mask_to_string(arg_mask)
        );
      }
    }

    for(auto const& param : sig_params) {
      if(!param.has_default() && !provided_params.contains(param.name)) {
        record_error(
          ErrorCode::MissingArgument,
          expr.line,
          expr.column,
          expr.function_name,
          "missing required argument '{}' in call to function '{}'.",
          param.name,
          expr.function_name
        );
      }
    }
  }

  [[nodiscard]] auto lookup_var_type(std::string_view name) const noexcept
    -> std::optional<MaskType> {
    for(auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
      if(auto const found = it->find(name); found != it->end()) {
        return found->second;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] static constexpr auto infer_unary_mask(
    TokenType op, MaskType r_mask
  ) noexcept -> MaskType {
    using enum TypeFlag;
    if(op == TokenType::KwNot) {
      return r_mask & (Bool | Array | Na);
    }
    if(op == TokenType::OpMinus) {
      return r_mask & (Numeric | Matrix | Array | Na);
    }
    return 0;
  }

  [[nodiscard]] static constexpr auto infer_binary_mask(
    TokenType op, MaskType l_mask, MaskType r_mask
  ) noexcept -> MaskType {
    using enum TypeFlag;
    constexpr MaskType M_Num = std::to_underlying(Numeric);
    constexpr MaskType M_Str = std::to_underlying(String);
    constexpr MaskType M_Bool = std::to_underlying(Bool);
    constexpr MaskType M_Arr = std::to_underlying(Array);
    constexpr MaskType M_Na = std::to_underlying(Na);
    constexpr MaskType M_Mat = std::to_underlying(Matrix);
    constexpr MaskType M_ArrBroadcastable =
      M_Arr | M_Num | M_Str | M_Bool | M_Na;

    MaskType result{0};

    // array broadcasting: array op (array|scalar) or (array|scalar) op array
    if(
      ((l_mask & M_Arr) != 0 && (r_mask & M_ArrBroadcastable) != 0) ||
      ((r_mask & M_Arr) != 0 && (l_mask & M_ArrBroadcastable) != 0)
    ) {
      result |= M_Arr;
    }

    bool const l_num = (l_mask & M_Num) != 0;
    bool const r_num = (r_mask & M_Num) != 0;
    bool const l_str = (l_mask & M_Str) != 0;
    bool const r_str = (r_mask & M_Str) != 0;
    bool const l_bool = (l_mask & M_Bool) != 0;
    bool const r_bool = (r_mask & M_Bool) != 0;
    bool const l_na = (l_mask & M_Na) != 0;
    bool const r_na = (r_mask & M_Na) != 0;
    bool const l_mat = (l_mask & M_Mat) != 0;
    bool const r_mat = (r_mask & M_Mat) != 0;

    switch(op) {
      case TokenType::OpPlus:
        if(l_str && r_str)
          result |= M_Str;
        [[fallthrough]];
      case TokenType::OpMinus:
      case TokenType::OpMultiply:
      case TokenType::OpDivide:
      case TokenType::OpModulo:
      case TokenType::OpPower:
        if(l_num && r_num) {
          result |= M_Num;
          if(op == TokenType::OpDivide || op == TokenType::OpModulo)
            result |= M_Na;
        }
        if((l_mat && r_mat) || (l_mat && r_num) || (l_num && r_mat))
          result |= M_Mat;
        if((l_na && r_na) || (l_num && r_na) || (l_na && r_num))
          result |= M_Na;
        break;

      case TokenType::OpLess:
      case TokenType::OpGreater:
      case TokenType::OpLessEqual:
      case TokenType::OpGreaterEqual:
        if((l_num && r_num) || (l_str && r_str))
          result |= M_Bool;
        if((l_na && r_na) || (l_num && r_na) || (l_na && r_num))
          result |= M_Na;
        break;

      case TokenType::OpEqual:
      case TokenType::OpNotEqual:
        if(
          (l_num && r_num) || (l_str && r_str) || (l_bool && r_bool) ||
          (l_mat && r_mat)
        ) {
          result |= M_Bool;
        }
        if(
          (l_na && r_na) || (l_num && r_na) || (l_na && r_num) ||
          (l_str && r_na) || (l_na && r_str) || (l_bool && r_na) ||
          (l_na && r_bool)
        ) {
          result |= M_Na;
        }
        break;

      case TokenType::KwAnd:
      case TokenType::KwOr:
        if(l_bool && r_bool)
          result |= M_Bool;
        if((l_bool && r_na) || (l_na && r_bool))
          result |= (M_Bool | M_Na);
        if(l_na && r_na)
          result |= M_Na;
        break;

      default:
        break;
    }

    return result;
  }

  [[nodiscard]] auto infer_expr_type(ExprIndex idx) const -> MaskType {
    switch(idx.kind()) {
      case ExprKind::Empty:
        return std::to_underlying(TypeFlag::Na);
      case ExprKind::Number:
        return std::to_underlying(TypeFlag::Numeric);
      case ExprKind::String:
        return std::to_underlying(TypeFlag::String);
      case ExprKind::BoolFalse:
      case ExprKind::BoolTrue:
        return std::to_underlying(TypeFlag::Bool);
      case ExprKind::Variable: {
        auto const& expr = ast_->variable(idx);
        if(auto const mask = lookup_var_type(expr.name))
          return *mask;
        if(
          declared_funcs_.contains(expr.name) || registry_.contains(expr.name)
        ) {
          return std::to_underlying(TypeFlag::Func);
        }
        return std::to_underlying(TypeFlag::Any);
      }
      case ExprKind::Lambda:
        return std::to_underlying(TypeFlag::Func);
      case ExprKind::Unary: {
        auto const& expr = ast_->unary(idx);
        return infer_unary_mask(expr.op, infer_expr_type(expr.right));
      }
      case ExprKind::Binary: {
        auto const& expr = ast_->binary(idx);
        return infer_binary_mask(
          expr.op, infer_expr_type(expr.left), infer_expr_type(expr.right)
        );
      }
      case ExprKind::Call: {
        auto const& expr = ast_->call(idx);
        if(
          auto const it = registry_.find(expr.function_name);
          it != registry_.end()
        ) {
          return it->second->return_type_mask();
        }
        if(lookup_var_type(expr.function_name).has_value()) {
          return std::to_underlying(TypeFlag::Any);
        }
        if(
          auto const it = declared_funcs_.find(expr.function_name);
          it != declared_funcs_.end()
        ) {
          return it->second.return_type_mask;
        }
        return std::to_underlying(TypeFlag::Any);
      }
    }
    return std::to_underlying(TypeFlag::Any);
  }
};
} // namespace state::validator
