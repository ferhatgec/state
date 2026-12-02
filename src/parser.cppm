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
using NodeSizeType = std::uint32_t;
inline constexpr NodeSizeType INVALID_NODE_INDEX =
  std::numeric_limits<NodeSizeType>::max();

template <typename NodeT>
struct NodeIndex {
  using node_type = NodeT;
  using size_type = NodeSizeType;
  static constexpr size_type INVALID = INVALID_NODE_INDEX;

  size_type index{INVALID};

  [[nodiscard]] constexpr auto is_valid() const noexcept -> bool {
    return index != INVALID;
  }

  [[nodiscard]] constexpr explicit operator bool() const noexcept {
    return is_valid();
  }

  [[nodiscard]] constexpr auto operator==(NodeIndex const&) const noexcept
    -> bool = default;
};

template <typename NodeT>
struct NodeRange {
  using node_type = NodeT;
  using size_type = NodeSizeType;

  size_type offset{0U};
  size_type count{0U};

  [[nodiscard]] constexpr auto empty() const noexcept -> bool {
    return count == 0U;
  }

  [[nodiscard]] constexpr auto size() const noexcept -> size_type {
    return count;
  }

  [[nodiscard]] constexpr auto operator==(NodeRange const&) const noexcept
    -> bool = default;
};

template <typename T>
class Arena {
  std::vector<T> storage_;

 public:
  using value_type = T;
  using storage_type = std::vector<T>;
  using size_type = NodeSizeType;
  using index_type = NodeIndex<T>;
  using range_type = NodeRange<T>;

  Arena() = default;

  auto reserve(size_type cap) -> void { storage_.reserve(cap); }
  auto clear() noexcept -> void { storage_.clear(); }
  auto pop_back() noexcept -> void { storage_.pop_back(); }

  template <typename... Args>
  [[nodiscard]] auto emplace(Args&&... args) -> index_type {
    auto const idx = static_cast<size_type>(storage_.size());
    storage_.emplace_back(std::forward<Args>(args)...);
    return index_type{idx};
  }

  [[nodiscard]] auto push(T value) -> index_type {
    auto const idx = static_cast<size_type>(storage_.size());
    storage_.push_back(std::move(value));
    return index_type{idx};
  }

  [[nodiscard]] auto append(std::span<T const> items) -> range_type {
    auto const offset = static_cast<size_type>(storage_.size());
    if(items.empty()) {
      return range_type{.offset = offset, .count = 0U};
    }
    storage_.insert(storage_.end(), items.begin(), items.end());
    return range_type{
      .offset = offset,
      .count = static_cast<size_type>(items.size()),
    };
  }

  [[nodiscard]] auto operator[](size_type idx) noexcept -> T& {
    return storage_[idx];
  }

  [[nodiscard]] auto operator[](size_type idx) const noexcept -> T const& {
    return storage_[idx];
  }

  [[nodiscard]] auto get(index_type idx) noexcept -> T& {
    return storage_[idx.index];
  }

  [[nodiscard]] auto get(index_type idx) const noexcept -> T const& {
    return storage_[idx.index];
  }

  [[nodiscard]] auto try_get(index_type idx) const noexcept -> T const* {
    if(!idx.is_valid() || idx.index >= storage_.size()) {
      return nullptr;
    }
    return &storage_[idx.index];
  }

  [[nodiscard]] auto slice(range_type range) const noexcept
    -> std::span<T const> {
    if(range.count == 0U) {
      return {};
    }
    return std::span<T const>{storage_.data() + range.offset, range.count};
  }

  [[nodiscard]] auto slice(range_type range) noexcept -> std::span<T> {
    if(range.count == 0U) {
      return {};
    }
    return std::span<T>{storage_.data() + range.offset, range.count};
  }

  [[nodiscard]] auto all() const noexcept -> std::span<T const> {
    return storage_;
  }

  [[nodiscard]] auto size() const noexcept -> size_type {
    return static_cast<size_type>(storage_.size());
  }

  [[nodiscard]] auto empty() const noexcept -> bool { return storage_.empty(); }

  [[nodiscard]] auto used_bytes() const noexcept -> std::size_t {
    return storage_.size() * sizeof(T);
  }

  [[nodiscard]] auto capacity_bytes() const noexcept -> std::size_t {
    return storage_.capacity() * sizeof(T);
  }
};

enum class ExprKind : std::uint8_t {
  Empty = 0,
  Number,
  String,
  BoolFalse,
  BoolTrue,
  Variable,
  Binary,
  Unary,
  Call,
  Lambda,
};

// Tagged 32-bit expression handle: top 4 bits store ExprKind, lower 28 bits
// store the direct Arena::size_type index into the corresponding typed pool.
struct ExprIndex {
  using size_type = NodeSizeType;
  static constexpr unsigned KIND_SHIFT = 28U;
  static constexpr size_type INDEX_MASK = (size_type{1U} << KIND_SHIFT) - 1U;

  size_type raw{0U};

  [[nodiscard]] static constexpr auto make(
    ExprKind kind, size_type idx = 0U
  ) noexcept -> ExprIndex {
    return ExprIndex{(static_cast<size_type>(kind) << KIND_SHIFT) |
                     (idx & INDEX_MASK)};
  }

  [[nodiscard]] constexpr auto kind() const noexcept -> ExprKind {
    return static_cast<ExprKind>(raw >> KIND_SHIFT);
  }

  [[nodiscard]] constexpr auto index() const noexcept -> size_type {
    return raw & INDEX_MASK;
  }

  [[nodiscard]] constexpr auto is_valid() const noexcept -> bool {
    return kind() != ExprKind::Empty;
  }

  [[nodiscard]] constexpr explicit operator bool() const noexcept {
    return is_valid();
  }

  [[nodiscard]] constexpr auto operator==(ExprIndex const&) const noexcept
    -> bool = default;
};

using Expr = ExprIndex;
using ExprIndexRange = NodeRange<ExprIndex>;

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

struct BinaryExpr {
  ExprIndex left{};
  ExprIndex right{};
  std::uint32_t line{};
  std::uint32_t column{};
  TokenType op{TokenType::Illegal};
};

struct UnaryExpr {
  ExprIndex right{};
  std::uint32_t line{};
  std::uint32_t column{};
  TokenType op{TokenType::Illegal};
};

struct Argument {
  std::string_view name; // empty if positional 'array()' element (_0, _1 etc.)
  ExprIndex value{};
};

using ArgumentRange = NodeRange<Argument>;

struct CallExpr {
  std::string_view function_name;
  ArgumentRange arguments{};
  std::uint32_t line{};
  std::uint32_t column{};
};

struct LetStmt {
  std::string_view name;
  ExprIndex value{};
  std::uint32_t line{};
  std::uint32_t column{};
  MaskType type_mask{};
  bool has_explicit_type{false};
};

struct ReturnStmt {
  ExprIndex value{};
  std::uint32_t line{};
  std::uint32_t column{};

  [[nodiscard]] constexpr auto has_value() const noexcept -> bool {
    return value.is_valid();
  }
};

struct ExprStmt {
  ExprIndex expr{};
};

using Stmt = std::variant<LetStmt, ReturnStmt, ExprStmt>;
using StmtIndex = NodeIndex<Stmt>;
using StmtRange = NodeRange<Stmt>;

struct Param {
  std::string_view name;
  ExprIndex default_value{};
  std::uint32_t line{};
  std::uint32_t column{};
  MaskType type_mask{};

  [[nodiscard]] constexpr auto has_default() const noexcept -> bool {
    return default_value.is_valid();
  }
};

using ParamRange = NodeRange<Param>;

struct LambdaExpr {
  ParamRange params{};
  StmtRange body{};
  MaskType return_type_mask{};
};

using VariableExprIndex = NodeIndex<VariableExpr>;
using BinaryExprIndex = NodeIndex<BinaryExpr>;
using UnaryExprIndex = NodeIndex<UnaryExpr>;
using CallExprIndex = NodeIndex<CallExpr>;
using LambdaExprIndex = NodeIndex<LambdaExpr>;

// a function is just a named lambda here.
struct FuncDecl {
  std::string_view name;
  LambdaExprIndex lambda{};
  std::uint32_t line{};
  std::uint32_t column{};
};

// a state acts identically to a pure func in AST
// only difference is restrictions
// (at least 1 parameter + return type must be a type (no na) + cannot call
// other states)
struct StateDecl {
  std::string_view name;
  LambdaExprIndex lambda{};
  std::uint32_t line{};
  std::uint32_t column{};
};

using NameRange = NodeRange<std::string_view>;

struct PipelineTransition {
  std::string_view target_var;
  ExprIndexRange initial_args{}; // e.g. "data.csv", true
  NameRange function_chain{};    // e.g. ParseCSV -> Process -> ...
};

using TransitionRange = NodeRange<PipelineTransition>;

struct PipelineDecl {
  std::string_view name;
  TransitionRange transitions{};
  std::uint32_t line{};
  std::uint32_t column{};
};

using Decl = std::variant<FuncDecl, StateDecl, PipelineDecl>;
using DeclIndex = NodeIndex<Decl>;

static_assert(sizeof(ExprIndex) == 4UZ);
static_assert(sizeof(StmtRange) == 8UZ);
static_assert(sizeof(BinaryExpr) == 20UZ);
static_assert(sizeof(UnaryExpr) == 16UZ);
static_assert(sizeof(LambdaExpr) == 20UZ);
static_assert(std::is_trivially_copyable_v<ExprIndex>);
static_assert(std::is_trivially_copyable_v<VariableExpr>);
static_assert(std::is_trivially_copyable_v<BinaryExpr>);
static_assert(std::is_trivially_copyable_v<UnaryExpr>);
static_assert(std::is_trivially_copyable_v<CallExpr>);
static_assert(std::is_trivially_copyable_v<LambdaExpr>);
static_assert(std::is_trivially_copyable_v<Stmt>);
static_assert(std::is_trivially_copyable_v<Param>);
static_assert(std::is_trivially_copyable_v<Argument>);
static_assert(std::is_trivially_copyable_v<PipelineTransition>);
static_assert(std::is_trivially_copyable_v<Decl>);

class AstArena {
  Arena<double> numbers_;
  Arena<std::string_view> strings_;
  Arena<VariableExpr> variables_;
  Arena<BinaryExpr> binary_exprs_;
  Arena<UnaryExpr> unary_exprs_;
  Arena<CallExpr> call_exprs_;
  Arena<LambdaExpr> lambdas_;
  Arena<Stmt> stmts_;
  Arena<Param> params_;
  Arena<Argument> arguments_;
  Arena<ExprIndex> expr_indices_;
  Arena<std::string_view> names_;
  Arena<PipelineTransition> transitions_;
  Arena<Decl> decls_;

 public:
  using size_type = NodeSizeType;

  AstArena() = default;

  auto clear() noexcept -> void {
    numbers_.clear();
    strings_.clear();
    variables_.clear();
    binary_exprs_.clear();
    unary_exprs_.clear();
    call_exprs_.clear();
    lambdas_.clear();
    stmts_.clear();
    params_.clear();
    arguments_.clear();
    expr_indices_.clear();
    names_.clear();
    transitions_.clear();
    decls_.clear();
  }

  auto reserve_for_source(std::size_t source_bytes) -> void {
    if(source_bytes < 1024UZ) {
      return;
    }
    variables_.reserve(static_cast<size_type>(source_bytes / 48UZ));
    binary_exprs_.reserve(static_cast<size_type>(source_bytes / 64UZ));
    numbers_.reserve(static_cast<size_type>(source_bytes / 96UZ));
    call_exprs_.reserve(static_cast<size_type>(source_bytes / 128UZ));
    arguments_.reserve(static_cast<size_type>(source_bytes / 64UZ));
    stmts_.reserve(static_cast<size_type>(source_bytes / 96UZ));
    decls_.reserve(static_cast<size_type>(std::max(4UZ, source_bytes / 512UZ)));
  }

  // Allocation helpers
  [[nodiscard]] auto alloc_number(double val) -> ExprIndex {
    return ExprIndex::make(ExprKind::Number, numbers_.push(val).index);
  }

  [[nodiscard]] auto alloc_string(std::string_view val) -> ExprIndex {
    return ExprIndex::make(ExprKind::String, strings_.push(val).index);
  }

  [[nodiscard]] static constexpr auto alloc_bool(bool val) noexcept
    -> ExprIndex {
    return ExprIndex::make(val ? ExprKind::BoolTrue : ExprKind::BoolFalse);
  }

  [[nodiscard]] auto alloc_variable(VariableExpr var) -> ExprIndex {
    return ExprIndex::make(ExprKind::Variable, variables_.push(var).index);
  }

  auto discard_last_variable(ExprIndex idx) noexcept -> void {
    if(
      idx.kind() == ExprKind::Variable && !variables_.empty() &&
      idx.index() + 1U == variables_.size()
    ) {
      variables_.pop_back();
    }
  }

  [[nodiscard]] auto alloc_binary(BinaryExpr expr) -> ExprIndex {
    return ExprIndex::make(ExprKind::Binary, binary_exprs_.push(expr).index);
  }

  [[nodiscard]] auto alloc_unary(UnaryExpr expr) -> ExprIndex {
    return ExprIndex::make(ExprKind::Unary, unary_exprs_.push(expr).index);
  }

  [[nodiscard]] auto alloc_call(CallExpr expr) -> ExprIndex {
    return ExprIndex::make(ExprKind::Call, call_exprs_.push(expr).index);
  }

  [[nodiscard]] auto alloc_lambda(LambdaExpr lambda) -> LambdaExprIndex {
    return lambdas_.push(lambda);
  }

  [[nodiscard]] static constexpr auto make_lambda_expr(
    LambdaExprIndex idx
  ) noexcept -> ExprIndex {
    return ExprIndex::make(ExprKind::Lambda, idx.index);
  }

  [[nodiscard]] auto alloc_stmts(std::span<Stmt const> stmts) -> StmtRange {
    return stmts_.append(stmts);
  }

  [[nodiscard]] auto alloc_params(std::span<Param const> params) -> ParamRange {
    return params_.append(params);
  }

  [[nodiscard]] auto alloc_arguments(std::span<Argument const> args)
    -> ArgumentRange {
    return arguments_.append(args);
  }

  [[nodiscard]] auto alloc_expr_indices(std::span<ExprIndex const> indices)
    -> ExprIndexRange {
    return expr_indices_.append(indices);
  }

  [[nodiscard]] auto alloc_names(std::span<std::string_view const> names)
    -> NameRange {
    return names_.append(names);
  }

  [[nodiscard]] auto alloc_transitions(
    std::span<PipelineTransition const> transitions
  ) -> TransitionRange {
    return transitions_.append(transitions);
  }

  [[nodiscard]] auto alloc_decl(Decl decl) -> DeclIndex {
    return decls_.push(decl);
  }

  // Indexed node access helpers
  [[nodiscard]] static constexpr auto is_empty_expr(ExprIndex idx) noexcept
    -> bool {
    return !idx.is_valid();
  }

  [[nodiscard]] static constexpr auto is_literal(ExprIndex idx) noexcept
    -> bool {
    auto const k = idx.kind();
    return k == ExprKind::Number || k == ExprKind::String ||
           k == ExprKind::BoolFalse || k == ExprKind::BoolTrue;
  }

  [[nodiscard]] auto number(ExprIndex idx) const noexcept -> double {
    return numbers_[idx.index()];
  }

  [[nodiscard]] auto string(ExprIndex idx) const noexcept -> std::string_view {
    return strings_[idx.index()];
  }

  [[nodiscard]] static constexpr auto boolean(ExprIndex idx) noexcept -> bool {
    return idx.kind() == ExprKind::BoolTrue;
  }

  [[nodiscard]] auto variable(ExprIndex idx) const noexcept
    -> VariableExpr const& {
    return variables_[idx.index()];
  }

  [[nodiscard]] auto binary(ExprIndex idx) const noexcept -> BinaryExpr const& {
    return binary_exprs_[idx.index()];
  }

  [[nodiscard]] auto binary(BinaryExprIndex idx) const noexcept
    -> BinaryExpr const& {
    return binary_exprs_.get(idx);
  }

  [[nodiscard]] auto unary(ExprIndex idx) const noexcept -> UnaryExpr const& {
    return unary_exprs_[idx.index()];
  }

  [[nodiscard]] auto unary(UnaryExprIndex idx) const noexcept
    -> UnaryExpr const& {
    return unary_exprs_.get(idx);
  }

  [[nodiscard]] auto call(ExprIndex idx) const noexcept -> CallExpr const& {
    return call_exprs_[idx.index()];
  }

  [[nodiscard]] auto call(CallExprIndex idx) const noexcept -> CallExpr const& {
    return call_exprs_.get(idx);
  }

  [[nodiscard]] auto lambda(LambdaExprIndex idx) const noexcept
    -> LambdaExpr const& {
    return lambdas_.get(idx);
  }

  [[nodiscard]] auto lambda(ExprIndex idx) const noexcept -> LambdaExpr const& {
    return lambdas_[idx.index()];
  }

  [[nodiscard]] static constexpr auto lambda_index(ExprIndex idx) noexcept
    -> LambdaExprIndex {
    return LambdaExprIndex{idx.index()};
  }

  [[nodiscard]] auto stmt(StmtIndex idx) const noexcept -> Stmt const& {
    return stmts_.get(idx);
  }

  [[nodiscard]] auto decl(DeclIndex idx) const noexcept -> Decl const& {
    return decls_.get(idx);
  }

  [[nodiscard]] auto decls() const noexcept -> std::span<Decl const> {
    return decls_.all();
  }

  // Contiguous child slice access helpers
  [[nodiscard]] auto params(ParamRange range) const noexcept
    -> std::span<Param const> {
    return params_.slice(range);
  }

  [[nodiscard]] auto params(LambdaExpr const& lam) const noexcept
    -> std::span<Param const> {
    return params_.slice(lam.params);
  }

  [[nodiscard]] auto params(LambdaExprIndex idx) const noexcept
    -> std::span<Param const> {
    return params_.slice(lambdas_.get(idx).params);
  }

  [[nodiscard]] auto body(StmtRange range) const noexcept
    -> std::span<Stmt const> {
    return stmts_.slice(range);
  }

  [[nodiscard]] auto body(LambdaExpr const& lam) const noexcept
    -> std::span<Stmt const> {
    return stmts_.slice(lam.body);
  }

  [[nodiscard]] auto body(LambdaExprIndex idx) const noexcept
    -> std::span<Stmt const> {
    return stmts_.slice(lambdas_.get(idx).body);
  }

  [[nodiscard]] auto arguments(ArgumentRange range) const noexcept
    -> std::span<Argument const> {
    return arguments_.slice(range);
  }

  [[nodiscard]] auto arguments(CallExpr const& c) const noexcept
    -> std::span<Argument const> {
    return arguments_.slice(c.arguments);
  }

  [[nodiscard]] auto arguments(CallExprIndex idx) const noexcept
    -> std::span<Argument const> {
    return arguments_.slice(call_exprs_.get(idx).arguments);
  }

  [[nodiscard]] auto transitions(TransitionRange range) const noexcept
    -> std::span<PipelineTransition const> {
    return transitions_.slice(range);
  }

  [[nodiscard]] auto transitions(PipelineDecl const& pipe) const noexcept
    -> std::span<PipelineTransition const> {
    return transitions_.slice(pipe.transitions);
  }

  [[nodiscard]] auto initial_args(
    PipelineTransition const& trans
  ) const noexcept -> std::span<ExprIndex const> {
    return expr_indices_.slice(trans.initial_args);
  }

  [[nodiscard]] auto function_chain(
    PipelineTransition const& trans
  ) const noexcept -> std::span<std::string_view const> {
    return names_.slice(trans.function_chain);
  }

  // Bounds-checked typed expression lookup helpers
  template <typename T>
  [[nodiscard]] auto get_expr_if(ExprIndex idx) const noexcept -> T const* {
    if constexpr(std::same_as<T, VariableExpr>) {
      return idx.kind() == ExprKind::Variable
               ? variables_.try_get(VariableExprIndex{idx.index()})
               : nullptr;
    } else if constexpr(std::same_as<T, BinaryExpr>) {
      return idx.kind() == ExprKind::Binary
               ? binary_exprs_.try_get(BinaryExprIndex{idx.index()})
               : nullptr;
    } else if constexpr(std::same_as<T, UnaryExpr>) {
      return idx.kind() == ExprKind::Unary
               ? unary_exprs_.try_get(UnaryExprIndex{idx.index()})
               : nullptr;
    } else if constexpr(std::same_as<T, CallExpr>) {
      return idx.kind() == ExprKind::Call
               ? call_exprs_.try_get(CallExprIndex{idx.index()})
               : nullptr;
    } else if constexpr(std::same_as<T, LambdaExpr>) {
      return idx.kind() == ExprKind::Lambda
               ? lambdas_.try_get(LambdaExprIndex{idx.index()})
               : nullptr;
    } else if constexpr(std::same_as<T, double>) {
      return idx.kind() == ExprKind::Number
               ? numbers_.try_get(NodeIndex<double>{idx.index()})
               : nullptr;
    } else if constexpr(std::same_as<T, std::string_view>) {
      return idx.kind() == ExprKind::String
               ? strings_.try_get(NodeIndex<std::string_view>{idx.index()})
               : nullptr;
    } else {
      static_assert(false, "unsupported type for AstArena::get_expr_if<T>");
    }
  }

  template <typename T>
  [[nodiscard]] auto holds_expr(ExprIndex idx) const noexcept -> bool {
    if constexpr(std::same_as<T, std::monostate>) {
      return is_empty_expr(idx);
    } else if constexpr(std::same_as<T, LiteralExpr>) {
      return is_literal(idx);
    } else {
      return get_expr_if<T>(idx) != nullptr;
    }
  }

  // Pool size and memory helpers
  [[nodiscard]] auto decl_count() const noexcept -> size_type {
    return decls_.size();
  }
  [[nodiscard]] auto number_count() const noexcept -> size_type {
    return numbers_.size();
  }
  [[nodiscard]] auto string_count() const noexcept -> size_type {
    return strings_.size();
  }
  [[nodiscard]] auto variable_count() const noexcept -> size_type {
    return variables_.size();
  }
  [[nodiscard]] auto binary_count() const noexcept -> size_type {
    return binary_exprs_.size();
  }
  [[nodiscard]] auto unary_count() const noexcept -> size_type {
    return unary_exprs_.size();
  }
  [[nodiscard]] auto call_count() const noexcept -> size_type {
    return call_exprs_.size();
  }
  [[nodiscard]] auto lambda_count() const noexcept -> size_type {
    return lambdas_.size();
  }
  [[nodiscard]] auto stmt_count() const noexcept -> size_type {
    return stmts_.size();
  }
  [[nodiscard]] auto param_count() const noexcept -> size_type {
    return params_.size();
  }
  [[nodiscard]] auto argument_count() const noexcept -> size_type {
    return arguments_.size();
  }
  [[nodiscard]] auto transition_count() const noexcept -> size_type {
    return transitions_.size();
  }
  [[nodiscard]] auto empty() const noexcept -> bool { return decls_.empty(); }

  [[nodiscard]] auto used_bytes() const noexcept -> std::size_t {
    return numbers_.used_bytes() + strings_.used_bytes() +
           variables_.used_bytes() + binary_exprs_.used_bytes() +
           unary_exprs_.used_bytes() + call_exprs_.used_bytes() +
           lambdas_.used_bytes() + stmts_.used_bytes() + params_.used_bytes() +
           arguments_.used_bytes() + expr_indices_.used_bytes() +
           names_.used_bytes() + transitions_.used_bytes() +
           decls_.used_bytes();
  }

  [[nodiscard]] auto capacity_bytes() const noexcept -> std::size_t {
    return numbers_.capacity_bytes() + strings_.capacity_bytes() +
           variables_.capacity_bytes() + binary_exprs_.capacity_bytes() +
           unary_exprs_.capacity_bytes() + call_exprs_.capacity_bytes() +
           lambdas_.capacity_bytes() + stmts_.capacity_bytes() +
           params_.capacity_bytes() + arguments_.capacity_bytes() +
           expr_indices_.capacity_bytes() + names_.capacity_bytes() +
           transitions_.capacity_bytes() + decls_.capacity_bytes();
  }
};

class Parser {
  template <typename T>
  struct ScratchScope {
    std::vector<T>& buf;
    std::size_t mark;

    explicit ScratchScope(std::vector<T>& b) noexcept
        : buf{b}, mark{b.size()} {}
    ScratchScope(ScratchScope const&) = delete;
    auto operator=(ScratchScope const&) -> ScratchScope& = delete;
    ~ScratchScope() noexcept { buf.resize(mark); }

    [[nodiscard]] auto span() const noexcept -> std::span<T const> {
      if(buf.size() == mark) {
        return {};
      }
      return std::span<T const>{buf.data() + mark, buf.size() - mark};
    }
  };

  Tokenizer& lexer_;
  Token current_{};
  Token previous_{};
  // do not skip when encounter an error;
  // instead, find a stop token and continue from there.
  bool panic_mode_{false};
  std::vector<ParseError> errors_;
  AstArena ast_;

  // Reusable scratch stacks eliminate per-block / per-call / per-lambda temp
  // vector heap allocations while preserving contiguous arena slices across
  // arbitrary nesting.
  std::vector<Stmt> stmt_scratch_;
  std::vector<Argument> arg_scratch_;
  std::vector<Param> param_scratch_;
  std::vector<PipelineTransition> trans_scratch_;
  std::vector<ExprIndex> expr_idx_scratch_;
  std::vector<std::string_view> name_scratch_;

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

  [[nodiscard]] auto parse_program() -> AstArena {
    errors_.clear();
    panic_mode_ = false;
    ast_.clear();
    ast_.reserve_for_source(lexer_.source().size());

    stmt_scratch_.clear();
    arg_scratch_.clear();
    param_scratch_.clear();
    trans_scratch_.clear();
    expr_idx_scratch_.clear();
    name_scratch_.clear();

    // no global state in statE.
    // everything must be defined inside func/state/pipeline
    while(current_.type != TokenType::EndOfFile) {
      if(current_.type == TokenType::KwFunc) {
        parse_func_decl_list();
      } else if(current_.type == TokenType::KwState) {
        parse_state_decl_list();
      } else if(current_.type == TokenType::KwPipeline) {
        (void)ast_.alloc_decl(parse_pipeline_decl());
      } else {
        error(
          current_, "expected 'func', 'state', or 'pipeline' at top level."
        );
        synchronize();
      }
    }
    return std::move(ast_);
  }

 private:
  auto parse_func_decl_list() -> void {
    advance(); // consume 'func'

    while(true) {
      auto const name_tok = current_;
      std::string_view const name = current_.spelling;
      consume(TokenType::Identifier, "expected function name.");

      auto const lambda_idx = parse_lambda_signature_and_body();
      (void)ast_.alloc_decl(
        FuncDecl{
          .name = name,
          .lambda = lambda_idx,
          .line = name_tok.line,
          .column = name_tok.column,
        }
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

  auto parse_state_decl_list() -> void {
    advance(); // consume 'state'

    while(true) {
      auto const name_tok = current_;
      std::string_view const name = current_.spelling;
      consume(TokenType::Identifier, "expected state name.");

      auto const lambda_idx = parse_lambda_signature_and_body();
      (void)ast_.alloc_decl(
        StateDecl{
          .name = name,
          .lambda = lambda_idx,
          .line = name_tok.line,
          .column = name_tok.column,
        }
      );

      if(current_.type == TokenType::Comma) {
        advance(); // consume ',' and loop for the next state
      } else {
        break;
      }
    }
    consume(TokenType::Semicolon, "expected ';' after state declarations.");
  }

  [[nodiscard]] auto parse_pipeline_decl() -> PipelineDecl {
    advance(); // consume 'pipeline'
    auto const name_tok = current_;
    std::string_view const name = current_.spelling;
    consume(TokenType::Identifier, "expected pipeline name.");
    consume(TokenType::LBrace, "expected '{' before pipeline body.");

    ScratchScope transitions{trans_scratch_};

    while(
      current_.type != TokenType::RBrace &&
      current_.type != TokenType::EndOfFile
    ) {
      std::string_view target_var{};
      ScratchScope initial_args{expr_idx_scratch_};
      ScratchScope function_chain{name_scratch_};
      bool has_outer_paren{false};

      // check for optional target (e.g. Data <- )
      // look ahead if it's an Identifier followed by '<-'
      if(
        current_.type == TokenType::Identifier &&
        lexer_.peek_token().type == TokenType::OpArrowLeft
      ) {
        target_var = current_.spelling;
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
        expr_idx_scratch_.push_back(parse_expression());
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
        name_scratch_.push_back(current_.spelling);
        consume(
          TokenType::Identifier, "expected function name in pipeline chain."
        );
      }

      // if the outer parenthesis closed the whole chain
      if(has_outer_paren && current_.type == TokenType::RParen)
        advance();

      consume(TokenType::Semicolon, "expected ';' after pipeline transition.");
      trans_scratch_.push_back(
        PipelineTransition{
          .target_var = target_var,
          .initial_args = ast_.alloc_expr_indices(initial_args.span()),
          .function_chain = ast_.alloc_names(function_chain.span()),
        }
      );
    }

    consume(TokenType::RBrace, "expected '}' after pipeline body.");
    if(current_.type == TokenType::Semicolon)
      advance();

    return PipelineDecl{
      .name = name,
      .transitions = ast_.alloc_transitions(transitions.span()),
      .line = name_tok.line,
      .column = name_tok.column,
    };
  }

  [[nodiscard]] auto parse_statement() -> Stmt {
    if(current_.type == TokenType::KwLet)
      return parse_let_stmt();
    if(current_.type == TokenType::KwReturn)
      return parse_return_stmt();

    // expression statement (e.g. standalone function call)
    auto const expr = parse_expression();
    consume(TokenType::Semicolon, "expected ';' after expression.");
    return ExprStmt{expr};
  }

  [[nodiscard]] auto parse_let_stmt() -> LetStmt {
    advance(); // consume 'let'
    auto const name_tok = current_;
    std::string_view const name = current_.spelling;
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

    auto const value = parse_expression();
    consume(TokenType::Semicolon, "expected ';' after variable declaration.");
    return LetStmt{
      .name = name,
      .value = value,
      .line = name_tok.line,
      .column = name_tok.column,
      .type_mask = type_mask,
      .has_explicit_type = has_explicit_type,
    };
  }

  [[nodiscard]] auto parse_return_stmt() -> ReturnStmt {
    auto const ret_tok = current_;
    advance(); // consume 'return'
    if(current_.type == TokenType::Semicolon) {
      advance(); // consume ';'
      // empty return yields na (Empty ExprIndex sentinel)
      return ReturnStmt{
        .value = ExprIndex{},
        .line = ret_tok.line,
        .column = ret_tok.column,
      };
    }
    auto const value = parse_expression();
    consume(TokenType::Semicolon, "expected ';' after return value.");
    return ReturnStmt{
      .value = value,
      .line = ret_tok.line,
      .column = ret_tok.column,
    };
  }

  [[nodiscard]] auto parse_block() -> StmtRange {
    consume(TokenType::LBrace, "expected '{' before block.");
    ScratchScope statements{stmt_scratch_};
    while(
      current_.type != TokenType::RBrace &&
      current_.type != TokenType::EndOfFile
    ) {
      stmt_scratch_.push_back(parse_statement());
    }
    consume(TokenType::RBrace, "expected '}' after block.");
    return ast_.alloc_stmts(statements.span());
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
  [[nodiscard]] auto parse_expression(int precedence = 0) -> ExprIndex {
    auto const prefix_token = current_;
    advance();
    auto left = parse_prefix(prefix_token);

    while(precedence < get_precedence(current_.type)) {
      auto const infix_token = current_;
      advance();
      left = parse_infix(infix_token, left);
    }
    return left;
  }

  [[nodiscard]] auto parse_prefix(Token const& token) -> ExprIndex {
    switch(token.type) {
      case TokenType::LitNumber: {
        double val{};
        auto const sv = token.spelling;
        auto const [ptr, ec] =
          std::from_chars(sv.data(), sv.data() + sv.size(), val);
        if(ec != std::errc{}) {
          error(token, "invalid numeric literal.");
          return ExprIndex{};
        }
        return ast_.alloc_number(val);
      }
      case TokenType::LitString: {
        std::string_view s = token.spelling;
        if(s.length() >= 2 && s.front() == '"' && s.back() == '"') {
          s = s.substr(1, s.length() - 2); // strip the surrounding quotes
        }
        return ast_.alloc_string(intern_string(unescape_string(s)));
      }
      case TokenType::LitTrue:
        return AstArena::alloc_bool(true);
      case TokenType::LitFalse:
        return AstArena::alloc_bool(false);
      case TokenType::KwFunc:
        return AstArena::make_lambda_expr(parse_lambda_signature_and_body());
      case TokenType::OpMinus:
      case TokenType::KwNot: {
        auto const right = parse_expression(60);
        return ast_.alloc_unary(
          UnaryExpr{
            .right = right,
            .line = token.line,
            .column = token.column,
            .op = token.type,
          }
        );
      }
      case TokenType::LParen: {
        auto const expr = parse_expression(0);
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
        return ast_.alloc_variable(
          VariableExpr{
            .name = token.spelling,
            .line = token.line,
            .column = token.column,
          }
        );
      }

      default: {
        error(token, "expected expression.");
        return ExprIndex{};
      }
    }
  }

  [[nodiscard]] auto parse_infix(Token const& op, ExprIndex left) -> ExprIndex {
    int const prec = get_precedence(op.type);
    auto const right =
      parse_expression(op.type == TokenType::OpPower ? prec - 1 : prec);
    return ast_.alloc_binary(
      BinaryExpr{
        .left = left,
        .right = right,
        .line = op.line,
        .column = op.column,
        .op = op.type,
      }
    );
  }

  [[nodiscard]] auto parse_function_call(Token const& func_tok) -> ExprIndex {
    std::string_view const func_name = func_tok.spelling;
    consume(TokenType::LParen, "expected '(' after function name.");

    ScratchScope args{arg_scratch_};
    bool is_first_arg{true};

    while(
      current_.type != TokenType::RParen &&
      current_.type != TokenType::EndOfFile
    ) {
      auto val = parse_expression();
      std::string_view arg_name{};

      if(current_.type == TokenType::OpAssign) {
        if(auto const* var = ast_.get_expr_if<VariableExpr>(val)) {
          arg_name = var->name;
          ast_.discard_last_variable(val);
          advance(); // consume '='
          val = parse_expression();
        }
      }

      if(arg_name.empty()) {
        if(func_name == "array" || func_name == "dict") {
          // arrays and dicts can have empty keys
          // (the interpreter auto-assigns _0, _1)
          arg_scratch_.push_back(Argument{.name = {}, .value = val});
        } else if(is_first_arg) {
          // 1st argument of regular functions defaults to 'input'
          arg_scratch_.push_back(Argument{.name = "input", .value = val});
        } else {
          error(
            current_,
            "all arguments except the first must be named (e.g., name = value)."
          );
        }
      } else {
        arg_scratch_.push_back(Argument{.name = arg_name, .value = val});
      }

      is_first_arg = false;

      if(current_.type == TokenType::Comma)
        advance();
      else
        break;
    }

    consume(TokenType::RParen, "Expected ')' after arguments.");
    return ast_.alloc_call(
      CallExpr{
        .function_name = func_name,
        .arguments = ast_.alloc_arguments(args.span()),
        .line = func_tok.line,
        .column = func_tok.column,
      }
    );
  }

  [[nodiscard]] auto parse_lambda_signature_and_body() -> LambdaExprIndex {
    consume(TokenType::LParen, "expected '(' for parameters.");
    ScratchScope params{param_scratch_};

    while(
      current_.type != TokenType::RParen &&
      current_.type != TokenType::EndOfFile
    ) {
      auto const param_tok = current_;
      std::string_view const param_name = current_.spelling;
      consume(TokenType::Identifier, "expected parameter name.");
      consume(TokenType::Colon, "expected ':' after parameter name.");

      MaskType const param_type = parse_type_expression();
      ExprIndex default_val{};
      if(current_.type == TokenType::OpAssign) {
        advance(); // consume '='
        default_val = parse_expression();
      }

      param_scratch_.push_back(
        Param{
          .name = param_name,
          .default_value = default_val,
          .line = param_tok.line,
          .column = param_tok.column,
          .type_mask = param_type,
        }
      );

      if(current_.type == TokenType::Comma)
        advance();
      else
        break;
    }
    consume(TokenType::RParen, "expected ')' after parameters.");

    consume(TokenType::OpAt, "expected '@' before return type.");
    MaskType const return_type_mask = parse_type_expression();
    auto const body = parse_block();

    return ast_.alloc_lambda(
      LambdaExpr{
        .params = ast_.alloc_params(params.span()),
        .body = body,
        .return_type_mask = return_type_mask,
      }
    );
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
