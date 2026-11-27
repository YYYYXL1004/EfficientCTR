# Thin pure-ASCII PowerShell wrapper to avoid Windows PowerShell 5.1 GBK/UTF-8 BOM parsing bugs.
# Actual logic (with Chinese comments and messages) lives in scripts/sync_server.py.
$ErrorActionPreference = "Stop"
$Py = "D:\Conda\envs\ctr\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }
& $Py (Join-Path $PSScriptRoot "sync_server.py") @args
exit $LASTEXITCODE
