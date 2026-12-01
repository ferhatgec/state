# Installs the statE VSCode extension into the user's local VSCode (and Cursor) extensions directory.
$ErrorActionPreference = "Stop"

$srcDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$extName = "ferhatgec.state-lang-0.1.0"

$targets = @(
  (Join-Path $env:USERPROFILE ".vscode\extensions"),
  (Join-Path $env:USERPROFILE ".cursor\extensions")
)

$installedCount = 0
foreach ($baseDir in $targets) {
  if (Test-Path $baseDir) {
    $destDir = Join-Path $baseDir $extName
    if (Test-Path $destDir) {
      Remove-Item -Recurse -Force $destDir
    }
    Copy-Item -Recurse -Force $srcDir $destDir
    Write-Host "[OK] Installed statE extension to: $destDir" -ForegroundColor Green
    $installedCount++
  }
}

if ($installedCount -eq 0) {
  $defaultBase = Join-Path $env:USERPROFILE ".vscode\extensions"
  New-Item -ItemType Directory -Force $defaultBase | Out-Null
  $destDir = Join-Path $defaultBase $extName
  Copy-Item -Recurse -Force $srcDir $destDir
  Write-Host "[OK] Created directory and installed statE extension to: $destDir" -ForegroundColor Green
}

Write-Host "Reload VSCode (Ctrl+Shift+P -> 'Developer: Reload Window') to activate statE syntax highlighting and snippets." -ForegroundColor Cyan
