param([int]$Port = 8000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".env")) {
    throw "Missing .env file. Copy .env.example to .env first."
}
Get-Content .env | Where-Object { $_ -match '=' -and -not $_.StartsWith('#') } | ForEach-Object {
    $k, $v = $_ -split '=', 2
    [Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim())
}
Remove-Item Env:REDIS_URL -ErrorAction SilentlyContinue
if (-not $env:DEMO_MODE) { $env:DEMO_MODE = "1" }
while (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    $Port++
}
$env:API = "http://127.0.0.1:$Port"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$stream = Start-Process -FilePath $py -ArgumentList "-m", "app.stream", "local" -WorkingDirectory $PSScriptRoot -NoNewWindow -PassThru
try {
    Write-Host "SENTINEL local mode running at http://127.0.0.1:$Port (auto-streaming synthetic transactions)..."
    & $py -m uvicorn app.main:app --host 127.0.0.1 --port $Port
} finally {
    if ($stream -and -not $stream.HasExited) {
        Stop-Process -Id $stream.Id -Force -ErrorAction SilentlyContinue
    }
}
