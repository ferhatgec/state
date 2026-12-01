# statE Language Support for Visual Studio Code (`vscode-state`)

Official Visual Studio Code extension providing **TextMate syntax highlighting**, **bracket/indentation configuration**, and **30+ statistical & pipeline code snippets** for the **statE** statistical programming language (`.state`).

## Features
- **Full Syntax Highlighting (`syntaxes/state.tmLanguage.json`):**
  - Declarations: `state`, `func`, `pipeline`, `let`, `return`, `Return`
  - Compile-time type algebra: `any`, `numeric`, `string`, `bool`, `dataframe`, `dict`, `array`, `matrix`, `na` and `@`, `|`, `+`, `-`
  - Pipeline transitions: `<-`, `->`
  - Escape sequences (`\n`, `\t`, `\r`, `\\`, `\"`) and `%` format placeholders inside string literals
  - Named function arguments (`key = value`)
  - All **205 built-in functions** categorized by domain (Data/I/O, Math/Cast/Check, Distributions, Descriptive/Metrics, Hypothesis Tests, Linear Algebra/Models, and TUI/SVG Plotting)
- **Code Snippets (`snippets/state.code-snippets`):**
  - `skel`, `state`, `func`, `lambda`, `pipeline`, `branchpipe`, `let`, `letna`, `ifelse`, `printf`
  - `read_csv`, `write_csv`, `filter`, `mutate`, `fill_na`, `join`, `agg`
  - `lm`, `glm`, `ridge`, `pca`, `kmeans`, `ttest`, `anova`, `normtest`, `cortest`
  - `plotscatter`, `plotbox`, `plotdiag`, `plotroc`

## Quick Local Installation

### Cross-Platform (Windows, Linux, macOS — Python 3)
Run the included cross-platform installer script (uses only the Python 3 standard library). It automatically detects VS Code, VS Code Insiders, Cursor, and VSCodium extension directories (or creates `~/.vscode/extensions` if none exist):

```bash
# Linux / macOS
python3 vscode-state/install.py

# Windows
python vscode-state\install.py
```

To uninstall later:

```bash
python3 vscode-state/install.py --uninstall
```

### Windows PowerShell (No Python Required)
Alternatively, on Windows you can run the included PowerShell script:

```powershell
powershell -ExecutionPolicy Bypass -File .\vscode-state\install.ps1
```

Then press `Ctrl+Shift+P` (macOS: `Cmd+Shift+P`) in VS Code and run **`Developer: Reload Window`**.
