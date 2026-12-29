param(
    [string]$PythonBin = $(if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" })
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $PythonBin) -and -not (Get-Command $PythonBin -ErrorAction SilentlyContinue)) {
    throw "Python interpreter not found: $PythonBin"
}

$analysisRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$repoRoot = Split-Path -Parent $analysisRoot
Set-Location $repoRoot

$datasets = @(
    "hrss_anomalous_optimized",
    "hrss_smote_optimized",
    "hrss_undersample_optimized"
)

$models = @(
    "cnn",
    "rnn",
    "lstm",
    "gru",
    "autoencoder",
    "vanilla_transformer",
    "encoder_decoder_transformer",
    "temporal_fusion_transformer",
    "cnn_lstm_hybrid"
)

foreach ($model in $models) {
    $summaryPath = "ModelandPerformanceAnalysis/results/experiments/results_formal_standardized/$model/summary.csv"
    if (Test-Path $summaryPath) {
        Write-Host "Skipping $model because summary already exists at $summaryPath"
        continue
    }

    & $PythonBin "ModelandPerformanceAnalysis/src/main/python/run_experiments.py" `
        --models $model `
        --datasets $datasets `
        --runs 3 `
        --runtime-config "ModelandPerformanceAnalysis/configs/runtime/formal_runtime_config.json" `
        --output-dir "ModelandPerformanceAnalysis/results/experiments/results_formal_standardized/$model"

    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
