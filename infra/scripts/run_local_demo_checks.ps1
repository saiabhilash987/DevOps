param(
    [ValidateSet("local", "staging", "prod")]
    [string]$Environment = "staging",
    [switch]$RunZap
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot

Write-Host "=== 1. Developer/Tester Static Analysis (ruff) ===" -ForegroundColor Cyan
.\code\venv\Scripts\python.exe -m ruff check src code tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Tester Unit & Integration Suite (pytest) ===" -ForegroundColor Cyan
.\code\venv\Scripts\python.exe -m pytest --cov --cov-report=xml --cov-report=term-missing
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$envFile = "tests\postman\$Environment.postman_environment.json"
Write-Host "=== 3. Tester Automated API & Perf Tests (Newman -> $Environment) ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path newman | Out-Null
npx --yes newman run tests\postman\alzheimer_api.postman_collection.json -e $envFile --reporters "cli,junit" --reporter-junit-export "newman\newman-$Environment.xml"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($RunZap) {
    $port = switch ($Environment) {
        "local" { 8000 }
        "staging" { 8081 }
        "prod" { 8082 }
    }
    Write-Host "=== 4. Tester Security Scan (OWASP ZAP -> port $port) ===" -ForegroundColor Cyan
    docker run --rm -v "${ProjectRoot}:/zap/wrk/:rw" ghcr.io/zaproxy/zaproxy:stable `
        zap-baseline.py -t "http://host.docker.internal:${port}/openapi.json" -r "zap_report_${Environment}.html"
}

Write-Host "All requested checks completed!" -ForegroundColor Green
