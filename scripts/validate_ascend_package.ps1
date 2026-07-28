param(
    [string]$ProjectRoot = "",
    [string]$PackageName = "pneumatic-robot-agent-mindie-rag"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Section {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Title
    )

    Write-Host ""
    Write-Host "========================================"
    Write-Host $Title
    Write-Host "========================================"
}

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ScriptDirectory = Split-Path `
        -Parent `
        $MyInvocation.MyCommand.Path

    $ProjectRoot = Split-Path `
        -Parent `
        $ScriptDirectory
}

$ProjectRoot = (
    Resolve-Path -LiteralPath $ProjectRoot
).Path

Set-Location $ProjectRoot

$DistDirectory = Join-Path `
    $ProjectRoot `
    "dist"

$ArchivePath = Join-Path `
    $DistDirectory `
    "$PackageName.tar.gz"

$HashPath = "$ArchivePath.sha256"

$ManifestPath = Join-Path `
    $DistDirectory `
    "$PackageName.manifest.txt"

Write-Section "Ascend package validation"

Write-Host "PowerShell   : $($PSVersionTable.PSVersion)"
Write-Host "Project root : $ProjectRoot"
Write-Host "Archive      : $ArchivePath"
Write-Host "Hash file    : $HashPath"
Write-Host "Manifest     : $ManifestPath"

if (-not (Test-Path -LiteralPath $DistDirectory -PathType Container)) {
    throw "dist directory does not exist: $DistDirectory"
}

if (-not (Test-Path -LiteralPath $ArchivePath -PathType Leaf)) {
    throw "Archive does not exist: $ArchivePath"
}

if (-not (Test-Path -LiteralPath $HashPath -PathType Leaf)) {
    throw "SHA256 file does not exist: $HashPath"
}

if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Manifest file does not exist: $ManifestPath"
}

$ArchiveInfo = Get-Item -LiteralPath $ArchivePath

if ($ArchiveInfo.Length -le 0) {
    throw "Archive exists but is empty: $ArchivePath"
}

$HashInfo = Get-Item -LiteralPath $HashPath

if ($HashInfo.Length -le 0) {
    throw "SHA256 file exists but is empty: $HashPath"
}

$ManifestInfo = Get-Item -LiteralPath $ManifestPath

if ($ManifestInfo.Length -le 0) {
    throw "Manifest exists but is empty: $ManifestPath"
}

$TarCommand = Get-Command `
    "tar.exe" `
    -ErrorAction SilentlyContinue

if ($null -eq $TarCommand) {
    throw "tar.exe was not found."
}

Write-Section "Reading archive"

$ArchiveListing = @(
    & $TarCommand.Source `
        -tzf `
        $ArchivePath `
        2>&1
)

$TarExitCode = $LASTEXITCODE

if ($TarExitCode -ne 0) {
    Write-Host "tar.exe output:"

    foreach ($Line in $ArchiveListing) {
        Write-Host "  $Line"
    }

    throw (
        "Archive cannot be read. " +
        "tar.exe exit code: $TarExitCode"
    )
}

if ($ArchiveListing.Count -eq 0) {
    throw "Archive is readable but contains no entries."
}

Write-Host "Archive entries: $($ArchiveListing.Count)"

Write-Section "Checking required entries"

$RequiredPrefixes = @(
    "$PackageName/autolab_agent/",
    "$PackageName/scripts/",
    "$PackageName/tests/",
    "$PackageName/data/raw/",
    "$PackageName/data/processed/chunks.jsonl",
    "$PackageName/README.md",
    "$PackageName/requirements.txt"
)

foreach ($RequiredPrefix in $RequiredPrefixes) {
    $MatchingEntries = @(
        $ArchiveListing |
        Where-Object {
            $Entry = [string]$_

            $Entry -eq $RequiredPrefix -or
            $Entry.StartsWith($RequiredPrefix)
        }
    )

    if ($MatchingEntries.Count -eq 0) {
        throw "Required archive entry is missing: $RequiredPrefix"
    }

    Write-Host "[OK] $RequiredPrefix"
}

Write-Section "Checking forbidden entries"

$ForbiddenEntries = @(
    $ArchiveListing |
    Where-Object {
        $Entry = [string]$_

        $Entry -match (
            "(^|/)(\.git|\.venv|venv|" +
            "__pycache__|\.pytest_cache)(/|$)"
        ) -or
        $Entry -match "\.py[co]$" -or
        $Entry -match "(^|/)\.env$" -or
        $Entry -match "\.(pem|key|pfx|token)$"
    }
)

if ($ForbiddenEntries.Count -gt 0) {
    Write-Host "Forbidden entries:"

    foreach ($Entry in $ForbiddenEntries) {
        Write-Host "  - $Entry"
    }

    throw "Forbidden or sensitive entries were found in the archive."
}

Write-Host "No forbidden entries found."

Write-Section "Checking SHA256"

$HashLine = (
    Get-Content `
        -LiteralPath $HashPath |
    Select-Object -First 1
).Trim()

if ([string]::IsNullOrWhiteSpace($HashLine)) {
    throw "SHA256 file does not contain a hash."
}

$ExpectedHash = (
    $HashLine -split "\s+"
)[0].ToLowerInvariant()

if ($ExpectedHash -notmatch "^[0-9a-f]{64}$") {
    throw "Invalid SHA256 format in: $HashPath"
}

$ActualHash = (
    Get-FileHash `
        -LiteralPath $ArchivePath `
        -Algorithm SHA256
).Hash.ToLowerInvariant()

Write-Host "Expected: $ExpectedHash"
Write-Host "Actual  : $ActualHash"

if ($ActualHash -ne $ExpectedHash) {
    throw "SHA256 verification failed."
}

Write-Host "SHA256 verification passed."

Write-Section "Checking manifest"

$ManifestLines = @(
    Get-Content `
        -LiteralPath $ManifestPath |
    Where-Object {
        -not [string]::IsNullOrWhiteSpace($_)
    }
)

if ($ManifestLines.Count -eq 0) {
    throw "Manifest contains no file records."
}

Write-Host "Manifest records: $($ManifestLines.Count)"

Write-Section "PACKAGE VALIDATION PASSED"

Write-Host "Archive : $ArchivePath"
Write-Host "Size    : $($ArchiveInfo.Length) bytes"
Write-Host "SHA256  : $ActualHash"
Write-Host "Entries : $($ArchiveListing.Count)"
Write-Host "Manifest: $($ManifestLines.Count) records"

exit 0
