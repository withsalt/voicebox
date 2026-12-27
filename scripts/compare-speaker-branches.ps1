[CmdletBinding()]
param(
    [string]$BaselineBranch = "main",
    [string[]]$CandidateBranches = @("HEAD"),
    [string[]]$Providers = @("wespeaker", "campplus"),
    [ValidateSet("smoke", "dev", "test", "full")]
    [string]$Suite = "smoke",
    [ValidateSet("component", "e2e")]
    [string]$EvalLevel = "component",
    [string]$DatasetRoot = "E:\ML\Audio\benchmark\VoiceBox-Speaker-Evaluation-v2",
    [ValidateSet("cpu", "cuda")]
    [string]$ExecutionProvider = "cpu",
    [string]$OutputDir = "",
    [string]$Scenarios = "",
    [int]$MaxTrials = 0,
    [string]$KwsModelDir = "",
    [switch]$ForcePrepareDataset
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = (git rev-parse --show-toplevel).Trim()
if (-not $repoRoot) {
    throw "Must run inside the VoiceBox git repository."
}

$benchRelDir = "src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark"
$benchProjRel = "$benchRelDir/VoiceBox.Assistant.Speaker.Benchmark.csproj"
$assistantProjRel = "src/Assistant/VoiceBox.Assistant/VoiceBox.Assistant.csproj"

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $OutputDir = Join-Path $repoRoot "artifacts\speaker-benchmark-$Suite-$stamp"
} elseif (-not [System.IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = Join-Path $repoRoot $OutputDir
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

function Sanitize-Label([string]$text) {
    $clean = ($text -replace '[^a-zA-Z0-9\-\.]', '_') -replace '_+', '_'
    $clean = $clean.Trim('_')
    if ([string]::IsNullOrWhiteSpace($clean)) { return "branch" }
    return $clean
}

function Invoke-BenchRun(
    [string]$WorkingRoot,
    [string]$RefName,
    [string]$Provider,
    [string]$Label)
{
    $projPath = Join-Path $WorkingRoot $benchProjRel
    $jsonPath = Join-Path $OutputDir "$Label.json"
    $csvPath = Join-Path $OutputDir "$Label.csv"
    $mdPath = Join-Path $OutputDir "$Label.md"

    Write-Host "`n>>> Running [$Label] (ref=$RefName, provider=$Provider, level=$EvalLevel, suite=$Suite, ep=$ExecutionProvider)..." -ForegroundColor Cyan

    $runArgs = @(
        "run", "-c", "Release", "--no-build", "--project", $projPath, "--",
        "--mode", "evaluate",
        "--eval-level", $EvalLevel,
        "--dataset", $DatasetRoot,
        "--suite", $Suite,
        "--provider", $Provider,
        "--execution-provider", $ExecutionProvider,
        "--label", $Label,
        "--output", $jsonPath,
        "--csv", $csvPath,
        "--md", $mdPath
    )
    if (-not [string]::IsNullOrWhiteSpace($Scenarios)) {
        $runArgs += @("--scenarios", $Scenarios)
    }
    if ($MaxTrials -gt 0) {
        $runArgs += @("--max-trials", "$MaxTrials")
    }
    if (-not [string]::IsNullOrWhiteSpace($KwsModelDir)) {
        $runArgs += @("--kws-model-dir", $KwsModelDir)
    }

    Push-Location $WorkingRoot
    try {
        & dotnet @runArgs | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "Benchmark run '$Label' failed with exit code $LASTEXITCODE."
        }
    } finally {
        Pop-Location
    }

    return $jsonPath
}

function Build-BenchProject([string]$WorkingRoot, [string]$Tag) {
    $projPath = Join-Path $WorkingRoot $benchProjRel
    Write-Host "`n>>> Building benchmark project for [$Tag]..." -ForegroundColor Yellow
    Push-Location $WorkingRoot
    try {
        & dotnet build $projPath -c Release --nologo | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "dotnet build failed for '$Tag' (exit code $LASTEXITCODE)."
        }
    } finally {
        Pop-Location
    }
}

function Ensure-InternalsVisibleTo([string]$AssistantCsprojPath) {
    $content = Get-Content -Path $AssistantCsprojPath -Raw -Encoding UTF8
    if ($content -match 'VoiceBox\.Assistant\.Speaker\.Benchmark') {
        return
    }
    $marker = '<InternalsVisibleTo Include="VoiceBox.Assistant.AecChallenge.Benchmark" />'
    $injection = "$marker`r`n    <InternalsVisibleTo Include=`"VoiceBox.Assistant.Speaker.Benchmark`" />"
    if ($content.Contains($marker)) {
        $updated = $content.Replace($marker, $injection)
    } else {
        $closing = "</Project>"
        $block = "  <ItemGroup>`r`n    <InternalsVisibleTo Include=`"VoiceBox.Assistant.Speaker.Benchmark`" />`r`n  </ItemGroup>`r`n</Project>"
        $updated = $content.Replace($closing, $block)
    }
    Set-Content -Path $AssistantCsprojPath -Value $updated -Encoding UTF8 -NoNewline
}

# 1. Build current tree first and prepare frozen dataset if needed.
Build-BenchProject -WorkingRoot $repoRoot -Tag "HEAD"

$manifestPath = Join-Path $DatasetRoot "manifest.json"
if ($ForcePrepareDataset -or -not (Test-Path $manifestPath)) {
    Write-Host "`n>>> Preparing frozen speaker evaluation dataset at $DatasetRoot..." -ForegroundColor Yellow
    $curProj = Join-Path $repoRoot $benchProjRel
    & dotnet run -c Release --no-build --project $curProj -- --prepare-dataset --dataset $DatasetRoot | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "Dataset preparation failed with exit code $LASTEXITCODE."
    }
}

$currentBranchName = (git rev-parse --abbrev-ref HEAD).Trim()
$allRefs = @($BaselineBranch) + $CandidateBranches
$reportPathsByProvider = @{}
$allReports = New-Object System.Collections.Generic.List[string]

foreach ($ref in $allRefs) {
    $isCurrentTree = ($ref -eq "HEAD" -or $ref -eq $currentBranchName)
    $displayRef = if ($isCurrentTree) { $currentBranchName } else { $ref }
    $safeRef = Sanitize-Label $displayRef

    if ($isCurrentTree) {
        foreach ($provider in $Providers) {
            $label = "${safeRef}_${provider}"
            $jsonPath = Invoke-BenchRun -WorkingRoot $repoRoot -RefName $displayRef -Provider $provider -Label $label
            $allReports.Add($jsonPath)
            if (-not $reportPathsByProvider.ContainsKey($provider)) {
                $reportPathsByProvider[$provider] = New-Object System.Collections.Generic.List[string]
            }
            $reportPathsByProvider[$provider].Add($jsonPath)
        }
        continue
    }

    # Isolated temporary detached worktree for non-current branch (never touches target branch!).
    $wtDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vbx-spk-wt-" + $safeRef + "-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    Write-Host "`n>>> Creating temporary read-only detached worktree for [$ref] at $wtDir..." -ForegroundColor Yellow
    & git worktree add --detach $wtDir $ref | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create git worktree for ref '$ref'."
    }

    try {
        # Copy the identical benchmark harness source into the temporary worktree (excluding bin/obj).
        $srcBench = Join-Path $repoRoot $benchRelDir
        $dstBench = Join-Path $wtDir $benchRelDir
        if (Test-Path $dstBench) {
            Remove-Item -Recurse -Force $dstBench
        }
        New-Item -ItemType Directory -Force -Path $dstBench | Out-Null
        Get-ChildItem -Path $srcBench -Force | Where-Object { $_.Name -notin @("bin", "obj") } | ForEach-Object {
            Copy-Item -Path $_.FullName -Destination $dstBench -Recurse -Force
        }

        Ensure-InternalsVisibleTo -AssistantCsprojPath (Join-Path $wtDir $assistantProjRel)
        Build-BenchProject -WorkingRoot $wtDir -Tag $ref

        foreach ($provider in $Providers) {
            $label = "${safeRef}_${provider}"
            $jsonPath = Invoke-BenchRun -WorkingRoot $wtDir -RefName $ref -Provider $provider -Label $label
            $allReports.Add($jsonPath)
            if (-not $reportPathsByProvider.ContainsKey($provider)) {
                $reportPathsByProvider[$provider] = New-Object System.Collections.Generic.List[string]
            }
            $reportPathsByProvider[$provider].Add($jsonPath)
        }
    } finally {
        Write-Host ">>> Cleaning up temporary worktree $wtDir..." -ForegroundColor DarkGray
        & git worktree remove --force $wtDir 2>$null
        if (Test-Path $wtDir) {
            Remove-Item -Recurse -Force $wtDir -ErrorAction SilentlyContinue
        }
    }
}

# 3. Generate unified cross-branch comparison report + per-provider comparison reports.
$curProj = Join-Path $repoRoot $benchProjRel
if ($allReports.Count -ge 2) {
    $cmpArgs = @(
        "run", "-c", "Release", "--no-build", "--project", $curProj, "--",
        "--compare-reports"
    ) + $allReports.ToArray() + @(
        "--compare-output", (Join-Path $OutputDir "comparison.json"),
        "--compare-csv", (Join-Path $OutputDir "comparison.csv"),
        "--compare-md", (Join-Path $OutputDir "comparison.md")
    )
    & dotnet @cmpArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Comparison report generation failed."
    }
}

foreach ($provider in $Providers) {
    $provReports = $reportPathsByProvider[$provider]
    if ($null -ne $provReports -and $provReports.Count -ge 2) {
        $pArgs = @(
            "run", "-c", "Release", "--no-build", "--project", $curProj, "--",
            "--compare-reports"
        ) + $provReports.ToArray() + @(
            "--compare-output", (Join-Path $OutputDir "comparison-$provider.json"),
            "--compare-csv", (Join-Path $OutputDir "comparison-$provider.csv"),
            "--compare-md", (Join-Path $OutputDir "comparison-$provider.md")
        )
        & dotnet @pArgs
    }
}

Write-Host "`nAll speaker benchmark runs completed! Reports written to: $OutputDir" -ForegroundColor Green
