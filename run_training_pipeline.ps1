param(
    [string]$PythonPath = ".\.venv\Scripts\python.exe",
    [string]$Target = "klorofil total konversi",
    [int]$NJobs = -1,
    [int]$CVSplits = 5,
    [switch]$SkipMasking,
    [switch]$SkipTests,
    [switch]$ZipOutput
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Command
    )

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "STEP: $Name"
    Write-Host "============================================================"
    & $Command
}

if (-not (Test-Path $PythonPath)) {
    throw "Python tidak ditemukan: $PythonPath"
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logPath = Join-Path $logDir "training_$timestamp.log"

Start-Transcript -Path $logPath -Force | Out-Null

try {
    Write-Host "Training pipeline prediksi klorofil"
    Write-Host "Target          : $Target"
    Write-Host "Averaging method: group by Sampel + condition"
    Write-Host "N jobs          : $NJobs"
    Write-Host "CV splits       : $CVSplits"
    Write-Host "Python          : $PythonPath"
    Write-Host "Log             : $logPath"

    if (-not $SkipMasking) {
        Invoke-Step "Masking gambar dan konversi Data uji spektro.xlsx" {
            & $PythonPath masking_image.py --preview
        }
    }
    else {
        Write-Host "Skip masking sesuai parameter -SkipMasking."
    }

    Invoke-Step "Ekstraksi fitur dari gambar masked" {
        & $PythonPath feature_extraction.py
    }

    Invoke-Step "Training Random Forest combined model" {
        & $PythonPath train_rf.py `
            --target $Target `
            --n-jobs $NJobs `
            --cv-splits $CVSplits
    }

    Invoke-Step "Sinkron model ke folder app" {
        New-Item -ItemType Directory -Force -Path "app\models" | Out-Null
        Copy-Item "models\rf_model_combined.joblib" "app\models\rf_model_combined.joblib" -Force
        Copy-Item "models\features_combined.joblib" "app\models\features_combined.joblib" -Force
        Write-Host "Model app diperbarui."
    }

    if (-not $SkipTests) {
        Invoke-Step "Menjalankan unit tests" {
            & $PythonPath -m unittest discover -v
        }
    }
    else {
        Write-Host "Skip tests sesuai parameter -SkipTests."
    }

    if ($ZipOutput) {
        Invoke-Step "Membuat zip output model" {
            $zipPath = "output_model_klorofil_konversi_$timestamp.zip"
            Compress-Archive -Path "models\*" -DestinationPath $zipPath -Force
            Write-Host "Zip dibuat: $zipPath"
        }
    }

    Invoke-Step "Ringkasan evaluasi" {
        if (Test-Path "models\evaluation_comparison.csv") {
            Get-Content "models\evaluation_comparison.csv"
        }
        else {
            Write-Host "models\evaluation_comparison.csv belum ditemukan."
        }
    }

    Write-Host ""
    Write-Host "Pipeline selesai."
}
finally {
    Stop-Transcript | Out-Null
    Write-Host "Log tersimpan di: $logPath"
}
