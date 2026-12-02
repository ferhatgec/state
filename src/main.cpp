// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ferhat Geçdoğan.
// This file is part of statE.
//
import std;
import tokenizer;
import token_type;
import parser;
import semantic_validator;
import pretty_printer;
import unparser;
import builtins;
import interpreter;
import ccssvv;

#ifdef _WIN32
#  include <windows.h>
#endif

#ifndef STATE_VERSION
#  define STATE_VERSION "0.1.0"
#endif

namespace {
constexpr std::string_view VERSION = STATE_VERSION;

enum class Command : std::uint8_t {
  Run,
  Check,
  Fmt,
  Ast,
  Tokens,
  Builtins,
  Info,
  Help,
  Version,
};

struct CliOptions {
  Command command{Command::Run};
  std::optional<std::string> file_path;
  std::optional<std::string> eval_code;
  int indent_width{2};
  bool write_in_place{false};
};

struct SourceInput {
  std::string label;
  std::string code;
};

auto enable_console_utf8() noexcept -> void {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  if(
    HANDLE const h_out = GetStdHandle(STD_OUTPUT_HANDLE);
    h_out != INVALID_HANDLE_VALUE
  ) {
    DWORD mode = 0;
    if(GetConsoleMode(h_out, &mode)) {
      SetConsoleMode(h_out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
  }
#endif
}

auto strip_utf8_bom(std::string& text) noexcept -> void {
  constexpr std::string_view UTF8_BOM{"\xEF\xBB\xBF", 3};
  if(text.starts_with(UTF8_BOM)) {
    text.erase(0, UTF8_BOM.size());
  }
}

auto print_usage(std::ostream& out = std::cout) -> void {
  std::println(
    out,
    "statE {} - Statically-validated statistical programming language\n"
    "\n"
    "Usage:\n"
    "  state <file.state>              Validate and run a statE script\n"
    "  state <command> [options] [file]\n"
    "\n"
    "Commands:\n"
    "  run <file>                      Validate and execute a script "
    "(default)\n"
    "  check <file>                    Parse and statically validate without "
    "running\n"
    "  fmt <file> [options]            Format source code canonically via "
    "Unparser\n"
    "  ast <file>                      Print the parsed Abstract Syntax Tree\n"
    "  tokens <file>                   Print lexical tokens with line/col "
    "locations\n"
    "  builtins                        List all built-in functions\n"
    "  info                            Show version and runtime environment "
    "info\n"
    "\n"
    "Options:\n"
    "  -e, --eval <code>               Provide inline statE source code\n"
    "  --indent <n>                    Indentation spaces for 'fmt' (default: "
    "2)\n"
    "  -w, --write                     Overwrite <file> in place for 'fmt'\n"
    "  -h, --help                      Show this help message\n"
    "  -v, --version                   Show version information\n"
    "\n"
    "Use '-' as <file> to read source code from standard input.",
    VERSION
  );
}

auto print_version() -> void {
  std::println("statE {}", VERSION);
}

auto print_info() -> void {
  using namespace ccssvv;
  auto const scanner =
    DefaultScanner::scanner_type() == ScannerType::AVX2 ? "AVX2" : "Scalar";
  std::println("statE {}", VERSION);
  std::println(
    "  Built-in functions : {}",
    state::builtin_functions::builtin_func_kws.size()
  );
  std::println("  CSV SIMD scanner   : {}", scanner);
}

auto print_builtins() -> void {
  auto const& kws = state::builtin_functions::builtin_func_kws;
  std::vector<std::string_view> sorted(kws.begin(), kws.end());
  std::ranges::sort(sorted);

  std::println("Built-in functions ({}):", sorted.size());
  constexpr std::size_t COLS = 4UZ;
  for(std::size_t i = 0UZ; i < sorted.size(); i += COLS) {
    std::print(" ");
    for(std::size_t c = 0UZ; c < COLS && (i + c) < sorted.size(); ++c) {
      std::print(" {:<18}", sorted[i + c]);
    }
    std::println("");
  }
}

[[nodiscard]] auto parse_int(std::string_view sv) noexcept
  -> std::optional<int> {
  int value{};
  auto const [ptr, ec] =
    std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if(ec != std::errc{} || ptr != sv.data() + sv.size()) {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]] auto parse_cli(std::span<char* const> raw_args)
  -> std::expected<CliOptions, std::string> {
  CliOptions opts{};
  if(raw_args.size() <= 1UZ) {
    opts.command = Command::Help;
    return opts;
  }

  std::size_t idx = 1UZ;
  std::string_view const first{raw_args[idx]};

  if(first == "-h" || first == "--help" || first == "help") {
    opts.command = Command::Help;
    return opts;
  }
  if(first == "-v" || first == "--version" || first == "version") {
    opts.command = Command::Version;
    return opts;
  }
  if(first == "run") {
    opts.command = Command::Run;
    ++idx;
  } else if(first == "check") {
    opts.command = Command::Check;
    ++idx;
  } else if(first == "fmt") {
    opts.command = Command::Fmt;
    ++idx;
  } else if(first == "ast") {
    opts.command = Command::Ast;
    ++idx;
  } else if(first == "tokens") {
    opts.command = Command::Tokens;
    ++idx;
  } else if(first == "builtins") {
    opts.command = Command::Builtins;
    ++idx;
  } else if(first == "info") {
    opts.command = Command::Info;
    ++idx;
  }

  for(; idx < raw_args.size(); ++idx) {
    std::string_view const arg{raw_args[idx]};

    if(arg == "-h" || arg == "--help") {
      opts.command = Command::Help;
      return opts;
    }
    if(arg == "-v" || arg == "--version") {
      opts.command = Command::Version;
      return opts;
    }
    if(arg == "-e" || arg == "--eval") {
      if(idx + 1UZ >= raw_args.size()) {
        return std::unexpected(
          std::format("missing code argument after '{}'.", arg)
        );
      }
      opts.eval_code = std::string{raw_args[++idx]};
      continue;
    }
    if(arg == "-w" || arg == "--write") {
      opts.write_in_place = true;
      continue;
    }
    if(arg == "--indent") {
      if(idx + 1UZ >= raw_args.size()) {
        return std::unexpected("missing numeric value after '--indent'.");
      }
      auto const parsed = parse_int(raw_args[++idx]);
      if(!parsed || *parsed < 0 || *parsed > 16) {
        return std::unexpected(
          "'--indent' must be an integer between 0 and 16."
        );
      }
      opts.indent_width = *parsed;
      continue;
    }
    if(arg != "-" && arg.starts_with('-')) {
      return std::unexpected(std::format("unknown option '{}'.", arg));
    }
    if(opts.file_path.has_value()) {
      return std::unexpected(
        std::format("unexpected extra argument '{}'.", arg)
      );
    }
    opts.file_path = std::string{arg};
  }

  bool const needs_source =
    opts.command == Command::Run || opts.command == Command::Check ||
    opts.command == Command::Fmt || opts.command == Command::Ast ||
    opts.command == Command::Tokens;

  if(needs_source) {
    if(opts.file_path.has_value() && opts.eval_code.has_value()) {
      return std::unexpected("cannot specify both a file path and '--eval'.");
    }
    if(!opts.file_path.has_value() && !opts.eval_code.has_value()) {
      return std::unexpected("missing input file (or use '-e <code>' / '-').");
    }
  } else {
    if(opts.file_path.has_value() || opts.eval_code.has_value()) {
      return std::unexpected("this command does not take an input script.");
    }
  }

  if(opts.write_in_place && opts.command != Command::Fmt) {
    return std::unexpected("'--write' is only valid with the 'fmt' command.");
  }
  if(
    opts.write_in_place &&
    (!opts.file_path.has_value() || *opts.file_path == "-")
  ) {
    return std::unexpected("'--write' requires a file path.");
  }

  return opts;
}

[[nodiscard]] auto load_source(CliOptions const& opts)
  -> std::expected<SourceInput, std::string> {
  if(opts.eval_code.has_value()) {
    SourceInput src{.label = "<eval>", .code = *opts.eval_code};
    strip_utf8_bom(src.code);
    return src;
  }

  auto const& path_str = *opts.file_path;
  if(path_str == "-") {
    std::string code{std::istreambuf_iterator<char>{std::cin},
                     std::istreambuf_iterator<char>{}};
    strip_utf8_bom(code);
    return SourceInput{.label = "<stdin>", .code = std::move(code)};
  }

  std::filesystem::path const script_path{path_str};
  std::ifstream ifs{script_path, std::ios::binary};
  if(!ifs) {
    return std::unexpected(
      std::format("cannot open script file '{}'.", script_path.string())
    );
  }
  std::string code{std::istreambuf_iterator<char>{ifs},
                   std::istreambuf_iterator<char>{}};
  strip_utf8_bom(code);
  return SourceInput{.label = script_path.string(), .code = std::move(code)};
}

[[nodiscard]] auto parse_and_report(std::string_view code)
  -> std::optional<state::parser::AstArena> {
  state::tokenizer::Tokenizer tokenizer{code};
  state::parser::Parser parser{tokenizer};
  auto ast = parser.parse_program();

  if(parser.has_errors()) {
    for(auto const& err : parser.errors()) {
      std::println(std::cerr, "{}", err);
    }
    return std::nullopt;
  }
  return ast;
}

[[nodiscard]] auto validate_and_report(
  state::parser::AstArena const& ast, std::string_view code
) -> bool {
  state::validator::SemanticValidator validator{};
  if(auto val_res = validator.validate(ast, code); !val_res) {
    for(auto const& err : val_res.error()) {
      std::println(std::cerr, "{}", err);
    }
    return false;
  }
  return true;
}

[[nodiscard]] auto cmd_run(SourceInput const& src) -> int {
  auto const ast = parse_and_report(src.code);
  if(!ast) {
    return 1;
  }
  if(!validate_and_report(*ast, src.code)) {
    return 1;
  }

  state::interpreter::Interpreter interpreter{src.code};
  if(auto res = interpreter.execute(*ast); !res) {
    std::println(std::cerr, "{}", res.error());
    return 1;
  }
  return 0;
}

[[nodiscard]] auto cmd_check(SourceInput const& src) -> int {
  auto const ast = parse_and_report(src.code);
  if(!ast) {
    return 1;
  }
  if(!validate_and_report(*ast, src.code)) {
    return 1;
  }
  std::println("OK: {}", src.label);
  return 0;
}

[[nodiscard]] auto cmd_fmt(SourceInput const& src, CliOptions const& opts)
  -> int {
  auto const ast = parse_and_report(src.code);
  if(!ast) {
    return 1;
  }

  state::unparser::Unparser unparser{};
  auto formatted = unparser.generate(*ast, opts.indent_width);

  if(opts.write_in_place) {
    std::ofstream ofs{*opts.file_path, std::ios::binary | std::ios::trunc};
    if(!ofs) {
      std::println(
        std::cerr, "error: cannot open '{}' for writing.", *opts.file_path
      );
      return 1;
    }
    ofs.write(formatted.data(), static_cast<std::streamsize>(formatted.size()));
    if(!ofs) {
      std::println(std::cerr, "error: failed to write '{}'.", *opts.file_path);
      return 1;
    }
    return 0;
  }

  std::print("{}", formatted);
  return 0;
}

[[nodiscard]] auto cmd_ast(SourceInput const& src) -> int {
  auto const ast = parse_and_report(src.code);
  if(!ast) {
    return 1;
  }
  state::pretty_printer::PrettyPrinter printer{};
  printer.print(*ast);
  return 0;
}

[[nodiscard]] auto cmd_tokens(SourceInput const& src) -> int {
  state::tokenizer::Tokenizer tokenizer{src.code};
  while(true) {
    auto const tok = tokenizer.next_token();
    std::println(
      "{:>4}:{:<3} {:<16} {}", tok.line, tok.column, tok.type, tok.spelling
    );
    if(tok.type == state::TokenType::EndOfFile) {
      break;
    }
  }
  return 0;
}
} // namespace

auto main(int argc, char* argv[]) -> int {
  enable_console_utf8();

  auto const cli_res =
    parse_cli(std::span<char* const>{argv, static_cast<std::size_t>(argc)});
  if(!cli_res) {
    std::println(std::cerr, "error: {}", cli_res.error());
    std::println(std::cerr, "Run 'state --help' for usage.");
    return 1;
  }

  auto const& opts = *cli_res;
  switch(opts.command) {
    case Command::Help:
      print_usage();
      return 0;
    case Command::Version:
      print_version();
      return 0;
    case Command::Info:
      print_info();
      return 0;
    case Command::Builtins:
      print_builtins();
      return 0;
    case Command::Run:
    case Command::Check:
    case Command::Fmt:
    case Command::Ast:
    case Command::Tokens:
      break;
  }

  auto const src_res = load_source(opts);
  if(!src_res) {
    std::println(std::cerr, "error: {}", src_res.error());
    return 1;
  }

  switch(opts.command) {
    case Command::Run:
      return cmd_run(*src_res);
    case Command::Check:
      return cmd_check(*src_res);
    case Command::Fmt:
      return cmd_fmt(*src_res, opts);
    case Command::Ast:
      return cmd_ast(*src_res);
    case Command::Tokens:
      return cmd_tokens(*src_res);
    default:
      std::unreachable();
  }
}
