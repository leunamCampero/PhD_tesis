# Run a command inside the conda environment of this project (default: Bikes) with the PATH
# that `conda activate` would set. Only needed if you do NOT use an activated conda shell.
#
#   powershell -ExecutionPolicy Bypass -File tools/run_in_env.ps1 python run_all.py
param([Parameter(ValueFromRemainingArguments = $true)] $cmd)
$candidates = @("$env:ODMX_ENV",
                "$env:USERPROFILE\anaconda3\envs\Bikes",
                "$env:USERPROFILE\miniconda3\envs\Bikes",
                "$env:USERPROFILE\anaconda3\envs\od-mexico",
                "$env:USERPROFILE\miniconda3\envs\od-mexico")
$envp = $candidates | Where-Object { $_ -and (Test-Path "$_\python.exe") } | Select-Object -First 1
if (-not $envp) { Write-Error "conda environment not found (set ODMX_ENV)"; exit 1 }
$env:PATH = "$envp;$envp\Library\mingw-w64\bin;$envp\Library\usr\bin;$envp\Library\bin;$envp\Scripts;" + $env:PATH
$env:PYTHONIOENCODING = "utf-8"
$env:GDAL_DATA = "$envp\Library\share\gdal"
$env:PROJ_LIB = "$envp\Library\share\proj"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"   # torch and scikit-learn ship two OpenMP runtimes on Windows
$exe = $cmd[0]
if ($exe -eq "python") { $exe = "$envp\python.exe" }
$rest = @(); if ($cmd.Count -gt 1) { $rest = $cmd[1..($cmd.Count - 1)] }
& $exe @rest
exit $LASTEXITCODE
