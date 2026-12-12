param(
    [ValidateRange(1, 1000)][int]$Target = 100,
    [ValidateSet(1, 2, 4)][int]$Environments = 4
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$datasets = Join-Path $root 'datasets\local'
$logs = Join-Path $root 'logs'
$prefix = 'task3_baseline100_batch'
$initialName = 'task3_baseline_seed456_v1'
$manifestPath = Join-Path $PSScriptRoot 'manifest.json'
$python = 'D:\IsaacSim\5.1.0\python.bat'
$runner = Join-Path $root 'run_task3.py'
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
Set-Location -LiteralPath $root

function Read-CompletedDataset([string]$Name) {
    $path = Join-Path $datasets $Name
    $meta = Join-Path $path 'meta\info.json'
    if (-not (Test-Path -LiteralPath $meta)) { return }
    $info = Get-Content -LiteralPath $meta -Raw | ConvertFrom-Json
    if ($info.codebase_version -ne 'v3.0' -or $info.fps -ne 60) { throw "Unexpected format in $Name." }
    if ($info.total_episodes -gt 0) {
        foreach ($subdir in @('meta\episodes', 'data', 'videos\observation.images.front', 'videos\observation.images.wrist')) {
            $extensions = if ($subdir.StartsWith('videos')) { '*.mp4' } else { '*.parquet' }
            $files = @(Get-ChildItem -LiteralPath (Join-Path $path $subdir) -File -Recurse -Filter $extensions)
            if ($files.Count -eq 0 -or @($files | Where-Object Length -LE 4).Count -gt 0) {
                throw "Missing files in $Name/$subdir."
            }
            foreach ($file in $files | Where-Object Extension -EQ '.parquet') {
                $stream = [IO.File]::OpenRead($file.FullName)
                try {
                    $footer = [byte[]]::new(4)
                    [void]$stream.Seek(-4, [IO.SeekOrigin]::End)
                    if ($stream.Read($footer, 0, 4) -ne 4 -or [Text.Encoding]::ASCII.GetString($footer) -ne 'PAR1') {
                        throw "Unfinalized Parquet file in $Name."
                    }
                } finally {
                    $stream.Dispose()
                }
            }
        }
    } elseif ($info.total_frames -ne 0) {
        throw "No episodes but nonzero frames in $Name."
    }
    [pscustomobject]@{ name = $Name; successful = [int]$info.total_episodes; frames = [int]$info.total_frames }
}

function Write-Status([string]$Stage, [string]$ActiveBatch = '') {
    $doc = [ordered]@{
        target = $Target
        successful = $successes
        stage = $Stage
        active_batch = $ActiveBatch
        source_datasets = @($sources)
        updated = (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')
    }
    $doc | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    Write-Output ("[{0}] {1}/{2} successful. {3} {4}" -f (Get-Date -Format 'HH:mm:ss'),$successes,$Target,$Stage,$ActiveBatch)
}

$existingJob = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]collection100[\\/]collect\.ps1'
}
if ($existingJob) { throw 'The collection coordinator is already running.' }

$initial = Read-CompletedDataset $initialName
if (-not $initial -or $initial.successful -lt 1) { throw 'Missing verified initial dataset.' }
$sources = @($initial)
$successes = $initial.successful
$seenIndex = 0

while (Get-CimInstance Win32_Process -Filter "Name = 'kit.exe'" | Where-Object {
    $_.CommandLine -match 'local/task3_baseline100_batch\d+'
}) {
    Write-Status 'waiting_for_active_batch'
    Start-Sleep -Seconds 30
}

foreach ($batch in Get-ChildItem -LiteralPath $datasets -Directory | Sort-Object Name) {
    if ($batch.Name -notmatch '^task3_baseline100_batch(\d+)$') { continue }
    $seenIndex = [Math]::Max($seenIndex, [int]$Matches[1])
    $log = Join-Path $logs "$($batch.Name).log"
    if (-not (Test-Path -LiteralPath $log) -or -not (Select-String -LiteralPath $log -Pattern 'Completed all \d+ episodes' -Quiet)) {
        Write-Output "Skipped unfinished batch $($batch.Name)."
        continue
    }
    $record = Read-CompletedDataset $batch.Name
    if ($null -eq $record) { throw "Missing metadata for $($batch.Name)." }
    if ($record.successful -gt 0) { $sources += $record; $successes += $record.successful }
}

$zeroBatches = 0
while ($successes -lt $Target) {
    $seenIndex++
    $name = $prefix + $seenIndex.ToString('D3')
    $seed = 1600 + $seenIndex
    $remaining = $Target - $successes
    $attempts = $Environments * [Math]::Max(1, [Math]::Min([int](16 / $Environments), [Math]::Ceiling($remaining / (0.60 * $Environments))))
    if ($seenIndex -eq 2) { $attempts = $Environments }
    $log = Join-Path $logs "$name.log"
    if ((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $datasets $name))) {
        throw "Batch path already exists: $name."
    }
    $env:TASK3_IMAGE_WRITER_THREADS = '6'
    Write-Status 'recording' $name
    $ErrorActionPreference = 'Continue'
    & $python $runner --num_envs $Environments --num_demos $attempts --seed $seed --step_hz 240 --lerobot_dataset_repo_id "local/$name" 2>&1 |
        Tee-Object -FilePath $log |
        Where-Object { "$_" -match 'Asynchronous image writer|Round done|Data Usage|Completed all|Traceback|[A-Za-z]+Error:|fatal exception' }
    $exit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $record = $null
    if ($exit -eq 0 -and (Select-String -LiteralPath $log -SimpleMatch "Completed all $attempts episodes" -Quiet)) {
        try {
            $record = Read-CompletedDataset $name
        } catch {
            Write-Output ("Dataset verification failed for {0}. {1}" -f $name,$_.Exception.Message)
        }
    }
    if ($null -ne $record -and $record.successful -gt 0) {
        $record | Add-Member -NotePropertyName seed -NotePropertyValue $seed
        $record | Add-Member -NotePropertyName attempts -NotePropertyValue $attempts
        $sources += $record
        $successes += $record.successful
        $zeroBatches = 0
        Write-Status 'batch_verified' $name
    } else {
        $zeroBatches++
        Write-Status 'batch_yielded_no_verified_episodes' $name
        if ($zeroBatches -ge 2 -and $Environments -gt 1) {
            $Environments = [int]($Environments / 2)
            $zeroBatches = 0
            Write-Output "Retrying with $Environments parallel environments."
        } elseif ($zeroBatches -ge 3) {
            throw "Three batches yielded no verified episodes with one environment. Last log $log"
        }
    }
}

Write-Status 'merging'
$project='/home/user/physical_final/physical-ai26-course-project'
$mergeLog=Join-Path $logs 'task3_baseline100_finalize.log'
$ErrorActionPreference = 'Continue'
& wsl.exe -d Ubuntu-26.04 --cd $project -e ./.venv/bin/python /mnt/d/IsaacSim/Task3/collection100/finalize.py 2>&1 |
    Tee-Object -FilePath $mergeLog
$mergeExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($mergeExit -ne 0) { throw "Dataset consolidation failed. See $mergeLog." }
$final = Read-CompletedDataset 'task3_baseline100_v1'
if ($null -eq $final -or $final.successful -ne $Target) { throw 'Consolidated count does not match target.' }
$successes = $final.successful
Write-Status 'done'
