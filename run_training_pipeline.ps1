param(
    [ValidateSet("local", "colab")]
    [string]$Profile = "local",
    [string]$ConfigPath = "",
    [string]$PythonPath = ".\.venv\Scripts\python.exe",
    [switch]$InstallDeps,
    [string]$Target = "klorofil total konversi",
    [string]$BasahCsv = "images_masked/basah/extracted_features_basah.csv",
    [string]$KeringCsv = "images_masked/kering/extracted_features_kering.csv",
    [double]$TestSize = 0.2,
    [int]$RandomState = 42,
    [string]$ModelDir = "research/models",
    [int]$NJobs = 20,
    [int]$CVSplits = 5,
    [int]$RandomSearchIter = 40,
    [int]$Verbose = 1,
    [string]$InputDir = "image",
    [string]$SpectroXlsx = "Data uji spektro.xlsx",
    [switch]$SkipMasking,
    [switch]$SkipFeatureExtraction,
    [switch]$SkipTests,
    [switch]$ZipOutput
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

function Convert-ToBoolOrNull {
    param([string]$Value)
    switch ($Value.ToLowerInvariant()) {
        "1" { return $true }
        "true" { return $true }
        "yes" { return $true }
        "on" { return $true }
        "0" { return $false }
        "false" { return $false }
        "no" { return $false }
        "off" { return $false }
        default { return $null }
    }
}

function Import-YamlConfig {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        throw "File config tidak ditemukan: $Path"
    }

    Get-Content -Path $Path | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) {
            return
        }
        if ($line -notmatch ":") {
            return
        }
        if ($line -match "\s+#") {
            $line = ($line -split "\s+#", 2)[0].Trim()
        }
        if (-not $line) {
            return
        }
        $parts = $line.Split(":", 2)
        $key = $parts[0].Trim()
        $value = $parts[1].Trim().Trim('"').Trim("'")
        $boolValue = Convert-ToBoolOrNull -Value $value

        switch -Regex ($key) {
            "^(PROFILE|Profile)$" { if (-not $PSBoundParameters.ContainsKey("Profile")) { $script:Profile = $value } }
            "^(PYTHON_PATH|PythonPath)$" { if (-not $PSBoundParameters.ContainsKey("PythonPath")) { $script:PythonPath = $value } }
            "^(INSTALL_DEPS|InstallDeps)$" { if (-not $PSBoundParameters.ContainsKey("InstallDeps") -and $null -ne $boolValue) { $script:InstallDeps = $boolValue } }
            "^(TARGET|Target)$" { if (-not $PSBoundParameters.ContainsKey("Target")) { $script:Target = $value } }
            "^(BASAH_CSV|BasahCsv)$" { if (-not $PSBoundParameters.ContainsKey("BasahCsv")) { $script:BasahCsv = $value } }
            "^(KERING_CSV|KeringCsv)$" { if (-not $PSBoundParameters.ContainsKey("KeringCsv")) { $script:KeringCsv = $value } }
            "^(TEST_SIZE|TestSize)$" { if (-not $PSBoundParameters.ContainsKey("TestSize")) { $script:TestSize = [double]$value } }
            "^(RANDOM_STATE|RandomState)$" { if (-not $PSBoundParameters.ContainsKey("RandomState")) { $script:RandomState = [int]$value } }
            "^(MODEL_DIR|ModelDir)$" { if (-not $PSBoundParameters.ContainsKey("ModelDir")) { $script:ModelDir = $value } }
            "^(N_JOBS|NJobs)$" { if (-not $PSBoundParameters.ContainsKey("NJobs")) { $script:NJobs = [int]$value } }
            "^(CV_SPLITS|CVSplits)$" { if (-not $PSBoundParameters.ContainsKey("CVSplits")) { $script:CVSplits = [int]$value } }
            "^(RANDOM_SEARCH_ITER|RandomSearchIter)$" { if (-not $PSBoundParameters.ContainsKey("RandomSearchIter")) { $script:RandomSearchIter = [int]$value } }
            "^(VERBOSE|Verbose)$" { if (-not $PSBoundParameters.ContainsKey("Verbose")) { $script:Verbose = [int]$value } }
            "^(INPUT_DIR|InputDir)$" { if (-not $PSBoundParameters.ContainsKey("InputDir")) { $script:InputDir = $value } }
            "^(SPECTRO_XLSX|SpectroXlsx)$" { if (-not $PSBoundParameters.ContainsKey("SpectroXlsx")) { $script:SpectroXlsx = $value } }
            "^(SKIP_MASKING|SkipMasking)$" { if (-not $PSBoundParameters.ContainsKey("SkipMasking") -and $null -ne $boolValue) { $script:SkipMasking = $boolValue } }
            "^(SKIP_FEATURE_EXTRACTION|SkipFeatureExtraction)$" { if (-not $PSBoundParameters.ContainsKey("SkipFeatureExtraction") -and $null -ne $boolValue) { $script:SkipFeatureExtraction = $boolValue } }
            "^(SKIP_TESTS|SkipTests)$" { if (-not $PSBoundParameters.ContainsKey("SkipTests") -and $null -ne $boolValue) { $script:SkipTests = $boolValue } }
            "^(ZIP_OUTPUT|ZipOutput)$" { if (-not $PSBoundParameters.ContainsKey("ZipOutput") -and $null -ne $boolValue) { $script:ZipOutput = $boolValue } }
        }
    }
}

function Apply-ProfileDefaults {
    param([string]$Name)

    switch ($Name) {
        "local" { return }
        "colab" {
            if (-not $PSBoundParameters.ContainsKey("PythonPath")) { $script:PythonPath = "python3" }
            if (-not $PSBoundParameters.ContainsKey("NJobs")) { $script:NJobs = -1 }
            if (-not $PSBoundParameters.ContainsKey("SkipTests")) { $script:SkipTests = $true }
            if (-not $PSBoundParameters.ContainsKey("InputDir")) {
                if (Test-Path "/content/image") { $script:InputDir = "/content/image" }
            }
            return
        }
    }
}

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

if ($ConfigPath) {
    Import-YamlConfig -Path $ConfigPath
}
Apply-ProfileDefaults -Name $Profile

if ($InputDir -eq "image" -and -not (Test-Path $InputDir) -and (Test-Path "citra daun")) {
    Write-Host "[INFO] Folder '$InputDir' tidak ditemukan, memakai fallback: 'citra daun'."
    $InputDir = "citra daun"
}

if ($PythonPath -in @("python", "python3")) {
    $pythonCmd = Get-Command $PythonPath -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        throw "Python command tidak ditemukan: $PythonPath"
    }
}
elseif (-not (Test-Path $PythonPath)) {
    throw "Python tidak ditemukan: $PythonPath"
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = Join-Path $PSScriptRoot "research/logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logPath = Join-Path $logDir "training_$timestamp.log"

Start-Transcript -Path $logPath -Force | Out-Null

try {
    if ($InstallDeps) {
        Write-Host "[INFO] Menginstall dependencies..."
        & $PythonPath -m pip install -r requirements.txt
    }

    Write-Host "Training pipeline prediksi klorofil"
    Write-Host "Profile         : $Profile"
    Write-Host "Config file     : $(if ($ConfigPath) { $ConfigPath } else { '<none>' })"
    Write-Host "Target          : $Target"
    Write-Host "Averaging method: group by Sampel + condition"
    Write-Host "Basah CSV       : $BasahCsv"
    Write-Host "Kering CSV      : $KeringCsv"
    Write-Host "Test size       : $TestSize"
    Write-Host "Random state    : $RandomState"
    Write-Host "Model dir       : $ModelDir"
    Write-Host "N jobs          : $NJobs"
    Write-Host "CV method       : LeaveOneOut"
    Write-Host "Random iter     : $RandomSearchIter"
    Write-Host "Verbose         : $Verbose"
    Write-Host "Input dir       : $InputDir"
    Write-Host "Spectro xlsx    : $SpectroXlsx"
    Write-Host "Python          : $PythonPath"
    Write-Host "Log             : $logPath"

    if (-not $SkipMasking) {
        Invoke-Step "Masking gambar dan konversi Data uji spektro.xlsx" {
            & $PythonPath research/masking_image.py --preview --input-dir $InputDir --spectro-xlsx $SpectroXlsx
        }
    }
    else {
        Write-Host "Skip masking sesuai parameter -SkipMasking."
    }

    if (-not $SkipFeatureExtraction) {
        Invoke-Step "Ekstraksi fitur dari gambar masked" {
            & $PythonPath research/feature_extraction.py
        }
    }
    else {
        Write-Host "Skip feature extraction sesuai parameter -SkipFeatureExtraction."
    }

    if (-not (Test-Path $BasahCsv) -or -not (Test-Path $KeringCsv)) {
        throw "File extracted features kosong atau tidak ditemukan. Basah CSV: $BasahCsv | Kering CSV: $KeringCsv"
    }

    Invoke-Step "Training Random Forest combined model" {
        & $PythonPath research/train_rf.py `
            --basah-csv $BasahCsv `
            --kering-csv $KeringCsv `
            --target $Target `
            --test-size $TestSize `
            --random-state $RandomState `
            --model-dir $ModelDir `
            --n-jobs $NJobs `
            --cv-splits $CVSplits `
            --random-search-iter $RandomSearchIter `
            --verbose $Verbose
    }

    if (-not $SkipTests) {
        Invoke-Step "Menjalankan unit tests" {
            & $PythonPath -m unittest discover -s research/tests -v
        }
    }
    else {
        Write-Host "Skip tests sesuai parameter -SkipTests."
    }

    if ($ZipOutput) {
        Invoke-Step "Membuat zip output model" {
            $zipPath = "output_model_klorofil_konversi_$timestamp.zip"
            Compress-Archive -Path (Join-Path $ModelDir "*") -DestinationPath $zipPath -Force
            Write-Host "Zip dibuat: $zipPath"
        }
    }

    Invoke-Step "Ringkasan evaluasi" {
        $evalPath = Join-Path $ModelDir "evaluation_comparison.csv"
        if (Test-Path $evalPath) {
            $evalPathForPython = $evalPath.Replace("\", "\\")
            & $PythonPath -c "from research.train_rf import print_evaluation_comparison_csv; print_evaluation_comparison_csv('$evalPathForPython')"
        }
        else {
            Write-Host "$evalPath belum ditemukan."
        }
    }

    Write-Host ""
    Write-Host "Pipeline selesai."
}
finally {
    Stop-Transcript | Out-Null
    Write-Host "Log tersimpan di: $logPath"
}
