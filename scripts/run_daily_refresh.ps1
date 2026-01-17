$ErrorActionPreference = "Stop"

# Runs nightly cache refresh (OHLCV + external factors) using the backend venv.
# Intended to be used by Windows Task Scheduler at 12:00 AM (midnight).

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$py = Join-Path $env:USERPROFILE ".venvs\marketresearchproj-backend\Scripts\python.exe"

if (!(Test-Path $py)) {
  throw "Python venv not found at: $py"
}

Set-Location $repoRoot

# Ensure backend imports resolve
$env:PYTHONPATH = (Join-Path $repoRoot "backend")

& $py (Join-Path $repoRoot "scripts\daily_refresh.py") `
  --data-dir (Join-Path $repoRoot "data") `
  --log-dir (Join-Path $repoRoot "logs") `
  --max-retries 6 `
  --sleep-seconds 60 `
  --batch-size 3 `
  --backoff-seconds 15




