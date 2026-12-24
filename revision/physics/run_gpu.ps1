# Run from HRSS root in a fresh copy of the experiment.
$ErrorActionPreference = 'Stop'
$py = (Resolve-Path '.venv-review/Scripts/python.exe').Path
$target = Join-Path $env:LOCALAPPDATA 'hrss-cu128'
$prior = $env:PYTHONPATH
function Invoke-HrssExperiment([string[]]$Parameters) {
    & $py @Parameters
    if ($LASTEXITCODE -ne 0) { throw "Failed $Parameters" }
}
if (Test-Path 'revision/physics/cuda') { throw 'Preserved run exists. Use a clean experiment copy.' }
try {
    $env:PYTHONPATH = $target
    Invoke-HrssExperiment @('-c',"import torch; assert torch.cuda.is_available() and torch.__version__=='2.9.1+cu128'; print(torch.cuda.get_device_name())")
    Invoke-HrssExperiment @('revision/diffusion/sources.py')
    foreach ($name in 'DGOT','TabQuantile') {
        Invoke-HrssExperiment @('revision/physics/train.py','cuda',$name,'0','1')
        Invoke-HrssExperiment @('revision/physics/train.py','cuda',$name,'0','1','short')
    }
} finally {
    $env:PYTHONPATH = $prior
}
foreach ($name in 'DGOT','TabQuantile') {
    Invoke-HrssExperiment @('revision/physics/evaluate.py','cuda',$name)
}
Invoke-HrssExperiment @('revision/physics/report.py','cuda')
Invoke-HrssExperiment @('revision/physics/verify.py','cuda')
Invoke-HrssExperiment @('revision/physics/paired.py','cuda')
