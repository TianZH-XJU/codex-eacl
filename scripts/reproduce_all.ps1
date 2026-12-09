param(
    [switch]$SkipTests,
    [switch]$SkipPaper,
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }

Write-Host "== 1/4 Verify committed headline results ==" -ForegroundColor Cyan
& $Python (Join-Path $Root "scripts\verify_results.py")

if ($VerifyOnly) {
    Write-Host "Verify-only mode finished." -ForegroundColor Green
    exit 0
}

if (-not $SkipTests) {
    Write-Host "== 2/4 Run test suite ==" -ForegroundColor Cyan
    Push-Location $Root
    try { & $Python -m pytest tests -q } finally { Pop-Location }
} else {
    Write-Host "== 2/4 Tests skipped ==" -ForegroundColor Yellow
}

if (-not $SkipPaper) {
    Write-Host "== 3/4 Build English review and camera PDFs ==" -ForegroundColor Cyan
    Push-Location (Join-Path $Root "paper\acl")
    try {
        pdflatex -interaction=nonstopmode main.tex | Out-Null
        bibtex main | Out-Null
        pdflatex -interaction=nonstopmode main.tex | Out-Null
        pdflatex -interaction=nonstopmode main.tex | Out-Null
        pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}" | Out-Null
        bibtex main_camera | Out-Null
        pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}" | Out-Null
        pdflatex -interaction=nonstopmode -jobname=main_camera "\def\CAMERAREADY{}\input{main.tex}" | Out-Null
    } finally { Pop-Location }

    Write-Host "== 4/4 ACL publication check ==" -ForegroundColor Cyan
    Push-Location $Root
    try {
        & $Python "scripts\run_aclpubcheck.py" "paper\acl\main_camera.pdf" --paper_type long --output_dir "paper\acl"
    } finally { Pop-Location }
} else {
    Write-Host "== 3-4/4 Paper build and aclpubcheck skipped ==" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Done. Review PDF: paper\acl\main.pdf" -ForegroundColor Green
Write-Host "Camera PDF: paper\acl\main_camera.pdf" -ForegroundColor Green
