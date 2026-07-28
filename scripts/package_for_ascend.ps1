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

function Get-RelativePathCompatible {
    param(
        [Parameter(Mandatory = $true)]
        [string]$BasePath,

        [Parameter(Mandatory = $true)]
        [string]$TargetPath
    )

    # Compatible with Windows PowerShell 5.1 and PowerShell 7.
    $BaseFullPath = [System.IO.Path]::GetFullPath($BasePath)
    $TargetFullPath = [System.IO.Path]::GetFullPath($TargetPath)

    $DirectorySeparator = (
        [System.IO.Path]::DirectorySeparatorChar
    ).ToString()

    if (-not $BaseFullPath.EndsWith($DirectorySeparator)) {
        $BaseFullPath += $DirectorySeparator
    }

    $BaseUri = New-Object System.Uri($BaseFullPath)
    $TargetUri = New-Object System.Uri($TargetFullPath)

    if ($BaseUri.Scheme -ne $TargetUri.Scheme) {
        return $TargetFullPath
    }

    $RelativeUri = $BaseUri.MakeRelativeUri($TargetUri)

    $RelativePath = [System.Uri]::UnescapeDataString(
        $RelativeUri.ToString()
    )

    return $RelativePath.Replace(
        "/",
        $DirectorySeparator
    )
}

function Assert-RequiredPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,

        [Parameter(Mandatory = $true)]
        [string]$Description
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        throw "$Description was not found: $Path"
    }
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

$StagingParent = Join-Path `
    $DistDirectory `
    "_package_staging"

$StagingRoot = Join-Path `
    $StagingParent `
    $PackageName

$ArchivePath = Join-Path `
    $DistDirectory `
    "$PackageName.tar.gz"

$HashPath = "$ArchivePath.sha256"

$ManifestPath = Join-Path `
    $DistDirectory `
    "$PackageName.manifest.txt"

Write-Section "Ascend package preparation"

Write-Host "PowerShell   : $($PSVersionTable.PSVersion)"
Write-Host "Project root : $ProjectRoot"
Write-Host "Package name : $PackageName"
Write-Host "Archive path : $ArchivePath"

$RequiredProjectPaths = @(
    @{
        Path = Join-Path $ProjectRoot "autolab_agent"
        Description = "Python package directory"
    },
    @{
        Path = Join-Path $ProjectRoot "scripts"
        Description = "Scripts directory"
    },
    @{
        Path = Join-Path $ProjectRoot "tests"
        Description = "Tests directory"
    },
    @{
        Path = Join-Path $ProjectRoot "README.md"
        Description = "README"
    },
    @{
        Path = Join-Path $ProjectRoot "requirements.txt"
        Description = "Runtime requirements"
    },
    @{
        Path = Join-Path $ProjectRoot "data\raw"
        Description = "Knowledge source directory"
    },
    @{
        Path = Join-Path $ProjectRoot "data\processed\chunks.jsonl"
        Description = "Processed corpus"
    }
)

foreach ($RequiredPath in $RequiredProjectPaths) {
    Assert-RequiredPath `
        -Path $RequiredPath.Path `
        -Description $RequiredPath.Description
}

$RawDirectory = Join-Path `
    $ProjectRoot `
    "data\raw"

$SupportedExtensions = @(
    ".pdf",
    ".md",
    ".markdown",
    ".txt"
)

$KnowledgeFiles = @(
    Get-ChildItem `
        -LiteralPath $RawDirectory `
        -Recurse `
        -File `
        -ErrorAction Stop |
    Where-Object {
        $SupportedExtensions -contains `
            $_.Extension.ToLowerInvariant()
    }
)

if ($KnowledgeFiles.Count -eq 0) {
    throw (
        "No supported knowledge files were found in: " +
        "$RawDirectory. Supported extensions: " +
        ($SupportedExtensions -join ", ")
    )
}

$ChunksPath = Join-Path `
    $ProjectRoot `
    "data\processed\chunks.jsonl"

$ChunksFile = Get-Item `
    -LiteralPath $ChunksPath

if ($ChunksFile.Length -le 0) {
    throw "Processed corpus is empty: $ChunksPath"
}

$TarCommand = Get-Command `
    "tar.exe" `
    -ErrorAction SilentlyContinue

if ($null -eq $TarCommand) {
    throw (
        "tar.exe was not found. " +
        "A recent Windows installation or PowerShell 7 is required."
    )
}

New-Item `
    -ItemType Directory `
    -Path $DistDirectory `
    -Force |
Out-Null

# Remove leftovers from previous failed runs.
if (Test-Path -LiteralPath $StagingParent) {
    Remove-Item `
        -LiteralPath $StagingParent `
        -Recurse `
        -Force
}

New-Item `
    -ItemType Directory `
    -Path $StagingRoot `
    -Force |
Out-Null

$IncludePaths = @(
    "autolab_agent",
    "scripts",
    "tests",
    "configs",
    "data\raw",
    "data\processed",
    "data\eval",
    "indexes",
    "docs",
    "README.md",
    "pytest.ini",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-rag.txt",
    ".env.example"
)

Write-Section "Copying project files"

foreach ($RelativePath in $IncludePaths) {
    $SourcePath = Join-Path `
        $ProjectRoot `
        $RelativePath

    if (-not (Test-Path -LiteralPath $SourcePath)) {
        Write-Host "[SKIP] $RelativePath"
        continue
    }

    $DestinationPath = Join-Path `
        $StagingRoot `
        $RelativePath

    $DestinationParent = Split-Path `
        -Parent `
        $DestinationPath

    if (
        -not [string]::IsNullOrWhiteSpace(
            $DestinationParent
        )
    ) {
        New-Item `
            -ItemType Directory `
            -Path $DestinationParent `
            -Force |
        Out-Null
    }

    Copy-Item `
        -LiteralPath $SourcePath `
        -Destination $DestinationPath `
        -Recurse `
        -Force

    Write-Host "[COPY] $RelativePath"
}

Write-Section "Removing excluded content"

$ExcludedDirectoryNames = @(
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "huggingface",
    "cache"
)

$DirectoriesToRemove = @(
    Get-ChildItem `
        -LiteralPath $StagingRoot `
        -Recurse `
        -Force `
        -Directory `
        -ErrorAction SilentlyContinue |
    Where-Object {
        $ExcludedDirectoryNames -contains $_.Name
    } |
    Sort-Object {
        $_.FullName.Length
    } -Descending
)

foreach ($Directory in $DirectoriesToRemove) {
    if (Test-Path -LiteralPath $Directory.FullName) {
        Write-Host "[REMOVE DIR] $($Directory.FullName)"

        Remove-Item `
            -LiteralPath $Directory.FullName `
            -Recurse `
            -Force
    }
}

$ExcludedFilePatterns = @(
    "*.pyc",
    "*.pyo",
    "*.log",
    ".env",
    ".env.local",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.token",
    "*credentials*",
    "*secret*"
)

foreach ($Pattern in $ExcludedFilePatterns) {
    $FilesToRemove = @(
        Get-ChildItem `
            -LiteralPath $StagingRoot `
            -Recurse `
            -Force `
            -File `
            -Filter $Pattern `
            -ErrorAction SilentlyContinue
    )

    foreach ($File in $FilesToRemove) {
        Write-Host "[REMOVE FILE] $($File.FullName)"

        Remove-Item `
            -LiteralPath $File.FullName `
            -Force
    }
}

Write-Section "Creating package manifest"

$ManifestLines = New-Object `
    System.Collections.Generic.List[string]

$StagedFiles = @(
    Get-ChildItem `
        -LiteralPath $StagingRoot `
        -Recurse `
        -Force `
        -File `
        -ErrorAction Stop
)

foreach ($File in $StagedFiles) {
    $RelativePath = Get-RelativePathCompatible `
        -BasePath $StagingRoot `
        -TargetPath $File.FullName

    $ManifestLine = "{0}`t{1}" -f `
        $RelativePath, `
        $File.Length

    $ManifestLines.Add($ManifestLine)
}

if ($ManifestLines.Count -eq 0) {
    throw "The package staging directory contains no files."
}

$SortedManifestLines = @(
    $ManifestLines |
    Sort-Object
)

$SortedManifestLines |
Set-Content `
    -LiteralPath $ManifestPath `
    -Encoding UTF8

Write-Host "Files in package: $($SortedManifestLines.Count)"

if (Test-Path -LiteralPath $ArchivePath) {
    Remove-Item `
        -LiteralPath $ArchivePath `
        -Force
}

if (Test-Path -LiteralPath $HashPath) {
    Remove-Item `
        -LiteralPath $HashPath `
        -Force
}

Write-Section "Creating tar.gz archive"

Push-Location $StagingParent

try {
    & $TarCommand.Source `
        -czf `
        $ArchivePath `
        $PackageName

    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

if (
    -not (
        Test-Path `
            -LiteralPath $ArchivePath `
            -PathType Leaf
    )
) {
    throw "Archive was not generated: $ArchivePath"
}

$ArchiveFile = Get-Item `
    -LiteralPath $ArchivePath

if ($ArchiveFile.Length -le 0) {
    throw "Generated archive is empty: $ArchivePath"
}

Write-Section "Calculating SHA256"

$Hash = Get-FileHash `
    -LiteralPath $ArchivePath `
    -Algorithm SHA256

"$($Hash.Hash.ToLowerInvariant())  $($ArchiveFile.Name)" |
Set-Content `
    -LiteralPath $HashPath `
    -Encoding ASCII

Write-Section "Validating archive"

$ArchiveListing = @(
    & $TarCommand.Source `
        -tzf `
        $ArchivePath
)

if ($LASTEXITCODE -ne 0) {
    throw "Archive listing validation failed."
}

if ($ArchiveListing.Count -eq 0) {
    throw "Generated archive contains no entries."
}

$ForbiddenEntries = @(
    $ArchiveListing |
    Where-Object {
        $_ -match (
            "(^|/)(\.git|\.venv|venv|" +
            "__pycache__|\.pytest_cache)(/|$)"
        ) -or
        $_ -match "\.py[co]$" -or
        $_ -match "(^|/)\.env$"
    }
)

if ($ForbiddenEntries.Count -gt 0) {
    throw (
        "Forbidden entries were found in the archive:`n  - " +
        ($ForbiddenEntries -join "`n  - ")
    )
}

Remove-Item `
    -LiteralPath $StagingParent `
    -Recurse `
    -Force

Write-Section "Package creation passed"

Write-Host "Archive : $ArchivePath"
Write-Host "Size    : $($ArchiveFile.Length) bytes"
Write-Host "SHA256  : $($Hash.Hash.ToLowerInvariant())"
Write-Host "Manifest: $ManifestPath"
Write-Host "Entries : $($ArchiveListing.Count)"

exit 0
