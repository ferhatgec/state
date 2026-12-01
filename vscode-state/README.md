# statE Language Support for Visual Studio Code (`vscode-state`)

Visual Studio Code extension providing TextMate syntax highlighting, bracket/indentation rules, and 30+ code snippets for `.state` files.

## Features
- **Syntax highlighting (`syntaxes/state.tmLanguage.json`):**
  - Declarations: `state`, `func`, `pipeline`, `let`, `return`, `Return`
  - Type expressions: `any`, `numeric`, `string`, `bool`, `dataframe`, `dict`, `array`, `matrix`, `na` with `@`, `|`, `+`, `-`
  - Pipeline arrows: `<-`, `->`
  - Escape sequences (`\n`, `\t`, `\r`, `\\`, `\"`) and `%` placeholders in strings
  - Named function arguments (`key = value`)
  - All 205 built-in functions grouped by category
- **Snippets (`snippets/state.code-snippets`):**
  - `skel`, `state`, `func`, `lambda`, `pipeline`, `branchpipe`, `let`, `letna`, `ifelse`, `printf`
  - `read_csv`, `write_csv`, `filter`, `mutate`, `fill_na`, `join`, `agg`
  - `lm`, `glm`, `ridge`, `pca`, `kmeans`, `ttest`, `anova`, `normtest`, `cortest`
  - `plotscatter`, `plotbox`, `plotdiag`, `plotroc`

## Local Installation

### Windows, Linux, macOS (Python 3)
Uses only the Python 3 standard library. Detects VS Code, VS Code Insiders, Cursor, and VSCodium extension folders automatically (or creates `~/.vscode/extensions` if none exist):

```bash
# Linux / macOS
python3 vscode-state/install.py

# Windows
python vscode-state\install.py
```

To uninstall:

```bash
python3 vscode-state/install.py --uninstall
```

### Windows PowerShell (without Python)

```powershell
powershell -ExecutionPolicy Bypass -File .\vscode-state\install.ps1
```

Then press `Ctrl+Shift+P` (macOS: `Cmd+Shift+P`) in VS Code and run **`Developer: Reload Window`**.
