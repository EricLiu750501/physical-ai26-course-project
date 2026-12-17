# Collect successful demonstrations with the robust state machine (run_task3_robust.py) in batches of
# at most 16 attempts, then (unless -Pilot) consolidate exactly -Target episodes into datasets/local/<Name>
# and verify them against my_specs (finalize.py).
param(
    [Parameter(Mandatory)][string]$Name,
    [ValidateRange(1, 1000)][int]$Target = 100,
    [ValidateSet('recording', 'wide')][string]$Layout = 'recording',
    [int]$SeedBase = 3000,
    [ValidateSet(1, 2, 4)][int]$Environments = 4,
    [double]$ExpectedSuccess = 0.6,
    [int]$PilotAttempts = 0
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$datasets = Join-Path $root 'datasets\local'
$logs = Join-Path $root 'logs'
$work = Join-Path $PSScriptRoot $Name
$manifestPath = Join-Path $work 'manifest.json'
$python = 'D:\IsaacSim\5.1.0\python.bat'
$runner = Join-Path $root 'run_task3_robust.py'
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TASK3_IMAGE_WRITER_THREADS = '6'
$env:TASK3_COLLECT_LAYOUT = $Layout
[IO.Directory]::CreateDirectory($work) | Out-Null
[IO.Directory]::CreateDirectory($logs) | Out-Null
Set-Location -LiteralPath $root

function Read-CompletedDataset([string]$BatchName) {
    $path = Join-Path $datasets $BatchName
    $meta = Join-Path $path 'meta\info.json'
    if (-not (Test-Path -LiteralPath $meta)) { return }
    $info = Get-Content -LiteralPath $meta -Raw | ConvertFrom-Json
    if ($info.codebase_version -ne 'v3.0' -or $info.fps -ne 60) { throw "Unexpected format in $BatchName." }
    if ($info.total_episodes -gt 0) {
        foreach ($subdir in @('meta\episodes', 'data', 'videos\observation.images.front', 'videos\observation.images.wrist')) {
            $extensions = if ($subdir.StartsWith('videos')) { '*.mp4' } else { '*.parquet' }
            $files = @(Get-ChildItem -LiteralPath (Join-Path $path $subdir) -File -Recurse -Filter $extensions)
            if ($files.Count -eq 0 -or @($files | Where-Object Length -LE 4).Count -gt 0) { throw "Missing files in $BatchName/$subdir." }
            foreach ($file in $files | Where-Object Extension -EQ '.parquet') {
                $stream = [IO.File]::OpenRead($file.FullName)
                try {
                    $footer = [byte[]]::new(4)
                    [void]$stream.Seek(-4, [IO.SeekOrigin]::End)
                    if ($stream.Read($footer, 0, 4) -ne 4 -or [Text.Encoding]::ASCII.GetString($footer) -ne 'PAR1') { throw "Unfinalized Parquet file in $BatchName." }
                } finally { $stream.Dispose() }
            }
        }
    } elseif ($info.total_frames -ne 0) { throw "No episodes but nonzero frames in $BatchName." }
    [pscustomobject]@{ name = $BatchName; successful = [int]$info.total_episodes; frames = [int]$info.total_frames }
}

function Write-Status([string]$Stage, [string]$ActiveBatch = '') {
    [ordered]@{
        target = $Target; layout = $Layout; successful = $successes; attempts = $attemptsTotal; stage = $Stage
        active_batch = $ActiveBatch; source_datasets = @($sources); updated = (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    Write-Output ("[{0}] {1}/{2} successful after {3} attempts. {4} {5}" -f (Get-Date -Format 'HH:mm:ss'), $successes, $Target, $attemptsTotal, $Stage, $ActiveBatch)
}

$existingJob = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]collection_robust[\\/]collect\.ps1' -and $_.CommandLine -match [regex]::Escape($Name)
}
if ($existingJob) { throw "A collection coordinator for $Name is already running." }
if (Get-Process kit -ErrorAction SilentlyContinue) { throw 'Isaac Sim (kit.exe) is already running.' }

$sources = @()
$successes = 0
$attemptsTotal = 0
$seenIndex = 0
foreach ($batch in Get-ChildItem -LiteralPath $datasets -Directory | Sort-Object Name) {
    if ($batch.Name -notmatch ('^' + [regex]::Escape($Name) + '_batch(\d+)$')) { continue }
    $seenIndex = [Math]::Max($seenIndex, [int]$Matches[1])
    $log = Join-Path $logs "$($batch.Name).log"
    $match = if (Test-Path -LiteralPath $log) { Select-String -LiteralPath $log -Pattern 'Completed all (\d+) episodes' | Select-Object -Last 1 }
    if (-not $match) { Write-Output "Skipped unfinished batch $($batch.Name)."; continue }
    $attemptsTotal += [int]$match.Matches[0].Groups[1].Value
    $record = Read-CompletedDataset $batch.Name
    if ($null -eq $record) { throw "Missing metadata for $($batch.Name)." }
    if ($record.successful -gt 0) { $sources += $record; $successes += $record.successful }
}

$goalAttempts = if ($PilotAttempts -gt 0) { $PilotAttempts } else { [int]::MaxValue }
$zeroBatches = 0
while ((($PilotAttempts -gt 0) -and ($attemptsTotal -lt $goalAttempts)) -or (($PilotAttempts -eq 0) -and ($successes -lt $Target))) {
    $seenIndex++
    $batchName = '{0}_batch{1:D3}' -f $Name, $seenIndex
    $seed = $SeedBase + $seenIndex
    if ($PilotAttempts -gt 0) {
        $attempts = [Math]::Min(16, $goalAttempts - $attemptsTotal)
    } else {
        $remaining = $Target - $successes
        $attempts = [Math]::Min(16, [Math]::Ceiling($remaining / $ExpectedSuccess))
    }
    $attempts = $Environments * [Math]::Max(1, [Math]::Ceiling($attempts / $Environments))
    $log = Join-Path $logs "$batchName.log"
    if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $datasets $batchName))) { throw "Batch path already exists: $batchName." }
    $env:TASK3_SM_LOG = Join-Path $work "$batchName.sm.jsonl"
    Write-Status 'recording' $batchName
    $ErrorActionPreference = 'Continue'
    & $python $runner --num_envs $Environments --num_demos $attempts --seed $seed --step_hz 240 --lerobot_dataset_repo_id "local/$batchName" 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath $log |
        Where-Object { $_ -match 'Round done|Completed all|Traceback|[A-Za-z]+Error:|fatal exception|robust\]' }
    $exit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $record = $null
    if ($exit -eq 0 -and (Select-String -LiteralPath $log -SimpleMatch "Completed all $attempts episodes" -Quiet)) {
        $attemptsTotal += $attempts
        try { $record = Read-CompletedDataset $batchName } catch { Write-Output ("Dataset verification failed for {0}. {1}" -f $batchName, $_.Exception.Message) }
    }
    if ($null -ne $record -and $record.successful -gt 0) {
        $record | Add-Member -NotePropertyName seed -NotePropertyValue $seed
        $record | Add-Member -NotePropertyName attempts -NotePropertyValue $attempts
        $sources += $record
        $successes += $record.successful
        $zeroBatches = 0
        Write-Status 'batch_verified' $batchName
    } else {
        $zeroBatches++
        Write-Status 'batch_yielded_no_verified_episodes' $batchName
        if ($zeroBatches -ge 3) { throw "Three batches in a row yielded no verified episodes. Last log $log" }
    }
}

if ($PilotAttempts -gt 0) { Write-Status 'pilot_done'; return }

Write-Status 'merging'
$project = '/home/user/physical_final/physical-ai26-course-project'
$mergeLog = Join-Path $logs "$($Name)_finalize.log"
$ErrorActionPreference = 'Continue'
& wsl.exe -d Ubuntu-26.04 --cd $project -e ./.venv/bin/python /mnt/d/IsaacSim/Task3/collection_robust/finalize.py --name $Name --target $Target 2>&1 |
    ForEach-Object { "$_" } | Tee-Object -FilePath $mergeLog
$mergeExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($mergeExit -ne 0) { throw "Dataset consolidation failed. See $mergeLog." }
$final = Read-CompletedDataset $Name
if ($null -eq $final -or $final.successful -ne $Target) { throw 'Consolidated count does not match target.' }
Write-Status 'done'
