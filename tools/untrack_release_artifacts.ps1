# Run from a checkout with write access to its Git index. Keep local copies.
param([string]$Python = '.\.venv\Scripts\python.exe')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing Python interpreter: $Python" }
    $files = @(
        'final report 1/C4_Major_Project_Report.pdf'
        'models/jpeg_dctr.npz'
        'models/spatial_srnet.pt'
        'models/spatial_srnet_robust.pt'
        'models/stego_locator.pt'
    )
    foreach ($file in $files) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing local copy of $file" }
        git check-ignore --no-index -q -- $file
        if ($LASTEXITCODE -ne 0) { throw "Missing ignore rule for $file" }
    }
    git rm --cached --ignore-unmatch -- $files
    if ($LASTEXITCODE -ne 0) { throw 'Could not update the Git index' }
    foreach ($file in $files) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Local copy missing after cleanup: $file" }
        $tracked = git ls-files --cached -- $file
        if ($LASTEXITCODE -ne 0 -or $tracked) { throw "Could not confirm removal from index: $file" }
    }
    & $Python tools/check_repo_hygiene.py
    if ($LASTEXITCODE -ne 0) { throw 'Repository hygiene failed' }
} finally {
    Pop-Location
}
