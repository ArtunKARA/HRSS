$outDir = "revision/grid/reproduced-" + [guid]::NewGuid().ToString("N")
Write-Output $outDir
# Run from the repository root in a working copy with the previous results.
$ErrorActionPreference = "Stop"
$pythonPath = ".\.venv-review\Scripts\python.exe"
function Invoke-GridExperiment {
    param([string[]]$ArgumentsList)
    & $pythonPath @ArgumentsList
    if ($LASTEXITCODE -ne 0) { throw "Grid experiment stopped with code $LASTEXITCODE" }
}
Invoke-GridExperiment -ArgumentsList @("revision/grid/evaluate_grid.py",$outDir)
Invoke-GridExperiment -ArgumentsList @("revision/grid/evaluate_grid.py",$outDir,"--stress")
Invoke-GridExperiment -ArgumentsList @("revision/grid/evaluate_grid.py",$outDir,"--stress","replication","690301")
Invoke-GridExperiment -ArgumentsList @("revision/grid/check_grid.py",$outDir)

Invoke-GridExperiment -ArgumentsList @("revision/grid/misses.py",$outDir)
