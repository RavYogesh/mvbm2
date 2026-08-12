<#
    End-to-end pipeline.

    Default is SIMULATED mode: no endpoint is contacted, no money is spent, and
    every output is stamped as harness-validation rather than evidence.

    To produce evidence:
        $env:BENCH_PROVIDER   = "openai_compat"
        $env:HYPERNOVA_BASE_URL = "http://<vllm-host>:8000/v1"
        $env:GPTOSS_BASE_URL    = "http://<vllm-host>:8001/v1"
        ...then re-run. See bench/config.py for the full registry.

    Usage:  .\run_all.ps1 [-Scale 10] [-SkipCodeExec]
#>
param(
    [int]$Scale = 10,
    [switch]$SkipCodeExec
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not $SkipCodeExec) { $env:BENCH_ALLOW_EXEC = "1" } else { $env:BENCH_ALLOW_EXEC = "0" }

Write-Host "`n=== 1/5  Harness calibration ==============================" -ForegroundColor Cyan
Write-Host "    Validating the instrument before trusting any number it produces."
python scripts/validate_harness.py
if ($LASTEXITCODE -ne 0) { throw "Calibration failed - do not run against a vendor model." }

Write-Host "`n=== 2/5  Unit tests =======================================" -ForegroundColor Cyan
python tests/test_suite.py
if ($LASTEXITCODE -ne 0) { throw "Tests failed." }

Write-Host "`n=== 3/5  Build dataset (scale $Scale) ======================" -ForegroundColor Cyan
python data/build_dataset.py --scale $Scale

Write-Host "`n=== 4/5  Item-level benchmark =============================" -ForegroundColor Cyan
python -m bench.runner --quiet

Write-Host "`n=== 5/5  Agentic benchmark (RideOps) + scorecard ===========" -ForegroundColor Cyan
python evals/run_agentic.py
python -m bench.report

Write-Host "`nArtefacts:" -ForegroundColor Green
Write-Host "  results/scorecard.html      <- open this"
Write-Host "  results/scorecard.md"
Write-Host "  results/scorecard.json"
Write-Host "  results/agentic_results.json"
Write-Host "  results/raw_results.jsonl   <- re-gradeable without re-running models`n"
