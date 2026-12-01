#!/usr/bin/env python3
"""Cross-platform installer for the statE Visual Studio Code extension.

Works on Windows, Linux, and macOS using only the Python 3 standard library.
Installs into detected VS Code, VS Code Insiders, Cursor, and VSCodium
extension directories (or creates ~/.vscode/extensions if none exist).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

IGNORED_NAMES = {
    "install.py",
    "install.ps1",
    "__pycache__",
    ".DS_Store",
    "Thumbs.db",
}

DEFAULT_EDITOR_DIRS = (
    ".vscode/extensions",
    ".vscode-insiders/extensions",
    ".cursor/extensions",
    ".vscode-oss/extensions",
)


def load_extension_id(src_dir: Path) -> tuple[str, str]:
    manifest_path = src_dir / "package.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Could not find package.json in {src_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    publisher = manifest["publisher"]
    name = manifest["name"]
    version = manifest["version"]
    prefix = f"{publisher}.{name}-"
    return f"{prefix}{version}", prefix


def resolve_target_bases(custom_dirs: list[Path] | None) -> list[Path]:
    if custom_dirs:
        return [d.expanduser().resolve() for d in custom_dirs]

    home = Path.home()
    detected = [home / rel for rel in DEFAULT_EDITOR_DIRS if (home / rel).is_dir()]
    if detected:
        return detected
    return [home / ".vscode" / "extensions"]


def ignore_filter(_dir: str, names: list[str]) -> set[str]:
    return {
        n
        for n in names
        if n in IGNORED_NAMES or n.endswith(".pyc") or n.endswith(".vsix")
    }


def remove_existing_versions(base_dir: Path, prefix: str) -> list[Path]:
    removed: list[Path] = []
    if not base_dir.is_dir():
        return removed
    for entry in base_dir.iterdir():
        if entry.is_dir() and entry.name.startswith(prefix):
            shutil.rmtree(entry)
            removed.append(entry)
    return removed


def install_extension(
    src_dir: Path, target_bases: list[Path], ext_folder: str, prefix: str
) -> None:
    for base_dir in target_bases:
        base_dir.mkdir(parents=True, exist_ok=True)
        remove_existing_versions(base_dir, prefix)
        dest_dir = base_dir / ext_folder
        shutil.copytree(src_dir, dest_dir, ignore=ignore_filter)
        print(f"[OK] Installed statE extension to: {dest_dir}")

    print(
        "\nReload your editor (Ctrl+Shift+P / Cmd+Shift+P -> "
        "'Developer: Reload Window') to activate statE syntax highlighting and snippets."
    )


def uninstall_extension(target_bases: list[Path], prefix: str) -> None:
    removed_any = False
    for base_dir in target_bases:
        for removed in remove_existing_versions(base_dir, prefix):
            print(f"[OK] Removed statE extension from: {removed}")
            removed_any = True
    if not removed_any:
        print("[INFO] No installed statE extension found in target directories.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install or uninstall the statE VS Code extension (Windows/Linux/macOS)."
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove installed statE extension directories instead of installing.",
    )
    parser.add_argument(
        "--dir",
        dest="dirs",
        type=Path,
        action="append",
        help="Install/uninstall into a specific extensions directory (may be passed multiple times).",
    )
    args = parser.parse_args(argv)

    src_dir = Path(__file__).resolve().parent
    ext_folder, prefix = load_extension_id(src_dir)
    target_bases = resolve_target_bases(args.dirs)

    if args.uninstall:
        uninstall_extension(target_bases, prefix)
    else:
        install_extension(src_dir, target_bases, ext_folder, prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
