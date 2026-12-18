# Run a command inside the cycling-ecc conda env with the PATH that `conda activate` would set.
# Only needed if you do NOT use an activated conda shell (on Windows torch / scipy crash otherwise).
#
#   powershell -ExecutionPolicy Bypass -File tools/run_in_env.ps1 python run_all.py
param([Parameter(ValueFromRemainingArguments = $true)] $cmd)
$candidates = @("$env:CYCLING_ENV",
                "$env:USERPROFILE\anaconda3\envs\cycling-ecc",
                "$env:USERPROFILE\miniconda3\envs\cycling-ecc",
                "$env:USERPROFILE\miniforge3\envs\cycling-ecc")
$envp = $candidates | Where-Object { $_ -and (Test-Path "$_\python.exe") } | Select-Object -First 1
if (-not $envp) { Write-Error "cycling-ecc environment not found (set CYCLING_ENV)"; exit 1 }
$env:PATH = "$envp;$envp\Library\mingw-w64\bin;$envp\Library\usr\bin;$envp\Library\bin;$envp\Scripts;" + $env:PATH
$env:PYTHONIOENCODING = "utf-8"
$exe = $cmd[0]
if ($exe -eq "python") { $exe = "$envp\python.exe" }
$rest = @(); if ($cmd.Count -gt 1) { $rest = $cmd[1..($cmd.Count - 1)] }
& $exe @rest
exit $LASTEXITCODE
