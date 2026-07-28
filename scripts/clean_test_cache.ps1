[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = [IO.Path]::GetFullPath((Join-Path $scriptDirectory ".."))
$rootPrefix = $projectRoot.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar

if (-not (Test-Path -LiteralPath (Join-Path $projectRoot "AGENTS.md") -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $projectRoot "autolab_agent") -PathType Container) -or
    -not (Test-Path -LiteralPath (Join-Path $projectRoot "tests") -PathType Container)) {
    throw "Refusing cache cleanup because the expected project root was not found: $projectRoot"
}

function Assert-InProject {
    param([Parameter(Mandatory = $true)][string]$Target)
    $resolved = [IO.Path]::GetFullPath($Target)
    if (-not $resolved.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove a path outside the project: $resolved"
    }
    return $resolved
}

$excludedFragments = @(
    "$([IO.Path]::DirectorySeparatorChar).git$([IO.Path]::DirectorySeparatorChar)",
    "$([IO.Path]::DirectorySeparatorChar).venv$([IO.Path]::DirectorySeparatorChar)",
    "$([IO.Path]::DirectorySeparatorChar)venv$([IO.Path]::DirectorySeparatorChar)",
    "$([IO.Path]::DirectorySeparatorChar)build$([IO.Path]::DirectorySeparatorChar)",
    "$([IO.Path]::DirectorySeparatorChar)dist$([IO.Path]::DirectorySeparatorChar)"
)

function Test-IsExcluded {
    param([Parameter(Mandatory = $true)][string]$Path)
    $wrapped = $Path.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
    foreach ($fragment in $excludedFragments) {
        if ($wrapped.IndexOf($fragment, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
            return $true
        }
    }
    return $false
}

$cacheDirectories = @(
    Get-ChildItem -LiteralPath $projectRoot -Recurse -Force -Directory -Filter "__pycache__" |
        Where-Object { -not (Test-IsExcluded $_.FullName) }
)
foreach ($directory in $cacheDirectories) {
    $target = Assert-InProject $directory.FullName
    Write-Output "Removing directory: $target"
    Remove-Item -LiteralPath $target -Recurse -Force
}

$pycFiles = @(
    Get-ChildItem -LiteralPath $projectRoot -Recurse -Force -File -Filter "*.pyc" |
        Where-Object { -not (Test-IsExcluded $_.FullName) }
)
foreach ($file in $pycFiles) {
    $target = Assert-InProject $file.FullName
    Write-Output "Removing file: $target"
    Remove-Item -LiteralPath $target -Force
}

$pytestCache = Join-Path $projectRoot ".pytest_cache"
if (Test-Path -LiteralPath $pytestCache -PathType Container) {
    $target = Assert-InProject $pytestCache
    Write-Output "Removing directory: $target"
    Remove-Item -LiteralPath $target -Recurse -Force
}

Write-Output "Test cache cleanup complete for: $projectRoot"
