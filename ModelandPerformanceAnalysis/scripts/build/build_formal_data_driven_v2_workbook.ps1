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

$outputRoot = "ModelandPerformanceAnalysis/results/experiments/results_data_driven_v2_formal"
$summaryPath = "ModelandPerformanceAnalysis/results/summaries/formal_data_driven_v2_summary_all.csv"
$workbookPath = "ModelandPerformanceAnalysis/results/workbooks/ModelResultsDataDrivenV2.xlsx"

& $PythonBin "ModelandPerformanceAnalysis/src/main/python/merge_experiment_results.py" `
    --json-root "$outputRoot/logistic_regression" `
    --json-root "$outputRoot/random_forest" `
    --json-root "$outputRoot/svm" `
    --json-root "$outputRoot/decision_tree" `
    --json-root "$outputRoot/knn" `
    --json-root "$outputRoot/naive_bayes" `
    --json-root "$outputRoot/cnn" `
    --json-root "$outputRoot/rnn" `
    --json-root "$outputRoot/lstm" `
    --json-root "$outputRoot/gru" `
    --json-root "$outputRoot/autoencoder" `
    --json-root "$outputRoot/vanilla_transformer" `
    --json-root "$outputRoot/encoder_decoder_transformer" `
    --json-root "$outputRoot/temporal_fusion_transformer" `
    --json-root "$outputRoot/cnn_lstm_hybrid" `
    --output $summaryPath

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $PythonBin "ModelandPerformanceAnalysis/src/main/python/export_results_workbook.py" `
    --summary $summaryPath `
    --output $workbookPath

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
