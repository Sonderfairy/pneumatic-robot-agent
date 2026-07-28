[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = [IO.Path]::GetFullPath((Join-Path $scriptDirectory ".."))

if (-not (Test-Path -LiteralPath (Join-Path $projectRoot "pytest.ini") -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $projectRoot "tests") -PathType Container)) {
    throw "Expected project root was not found: $projectRoot"
}

Push-Location -LiteralPath $projectRoot
try {
    Write-Output "Project root: $projectRoot"
    & python --version
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    & python -m pytest --version
    if ($LASTEXITCODE -ne 0) {
        Write-Error "pytest is unavailable in the selected Python interpreter. Install the project dependencies first."
        exit $LASTEXITCODE
    }

    Write-Output "Collecting tests from the configured tests directory..."
    & python -m pytest --collect-only -q
    $collectExitCode = $LASTEXITCODE
    if ($collectExitCode -ne 0) {
        exit $collectExitCode
    }

    Write-Output "Running the complete test suite..."
    & python -m pytest -q
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
