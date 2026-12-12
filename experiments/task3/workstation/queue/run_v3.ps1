# Queue v3 (2026-12-10 18:4x). Waits for queue v2 (now running the baseline re-evaluation) to exit, then:
#   1. Iteration 1: ACT 100k on task3_robust100_v1 (unchanged; the 11 episodes flagged by the fixed-box check were
#      false alarms: the box had been pushed, every block is inside it) -> ID/public TE 50 + ID chunk 20
#   2. Baseline re-evaluation (skipped when queue v2 already finished it)
#   3. Iteration 2: wide-layout collection (200, state machine v6) + merge with task3_robust100_v1 (300)
#      -> ACT 150k -> ID/public TE 50
# Every step skips work whose output already exists, so the queue can be re-run after an interruption.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$statusFile = Join-Path $PSScriptRoot 'status.txt'
$project = '/home/user/physical_final/physical-ai26-course-project'
function Status([string]$Value) {
    "$Value $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')" | Add-Content -LiteralPath $statusFile -Encoding UTF8
    Write-Output "[$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')] $Value"
}
function Test-Dataset([string]$Name) { Test-Path -LiteralPath (Join-Path $root "datasets/local/$Name/meta/info.json") }
function Get-Busy {
    $queues = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
        $_.ProcessId -ne $PID -and $_.CommandLine -match '-File\s+"?[^"\s]*[\\/](queue[\\/]run(_v\d)?|pipeline[\\/]run|collection_robust[\\/]collect)\.ps1'
    }
    return [bool]$queues -or [bool](Get-Process kit -ErrorAction SilentlyContinue)
}
$others = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '-File\s+"?[^"\s]*[\\/]queue[\\/]run_v3\.ps1'
}
if ($others) { throw 'Queue v3 is already running.' }
Status 'queue v3 waiting for queue v2 to finish'
while (Get-Busy) { Start-Sleep -Seconds 60 }
Start-Sleep -Seconds 30
if (Get-Busy) { throw 'Another GPU job started while queue v3 was waiting.' }
$pipeline = Join-Path $root 'pipeline/run.ps1'
$iteration1Data = 'task3_robust100_v1'

try {
    Status 'iteration1 start (task3_robust100_v1)'
    & $pipeline -Dataset $iteration1Data -Run task3_act_robust100_v1 -Layout recording -Target 100 -Steps 100000 `
        -Evals 'id_te:id:te:50', 'public_te:public:te:50', 'id_chunk:id:chunk:20'
    Status 'iteration1 done'
} catch { Status ("iteration1 failed: " + $_.Exception.Message) }

try {
    Status 'baseline_eval start'
    & $pipeline -Dataset task3_baseline100_v1 -Run task3_act_baseline100_long_v1 -Target 100 -Steps 100000 `
        -Evals 'id_te:id:te:50', 'public_te:public:te:50'
    Status 'baseline_eval done'
} catch { Status ("baseline_eval failed: " + $_.Exception.Message) }

try {
    Status 'iteration2 collect start'
    if (-not (Test-Dataset 'task3_robust_wide200_v1')) {
        & (Join-Path $root 'collection_robust/collect.ps1') -Name task3_robust_wide200_v1 -Target 200 -Layout wide -SeedBase 4000 -ExpectedSuccess 0.8
    }
    if (-not (Test-Dataset 'task3_robust_wide300_v1')) {
        Status 'iteration2 merge'
        $ErrorActionPreference = 'Continue'
        & wsl.exe -d Ubuntu-26.04 --cd $project -e ./.venv/bin/python /mnt/d/IsaacSim/Task3/collection_robust/merge.py --name task3_robust_wide300_v1 --sources $iteration1Data task3_robust_wide200_v1 2>&1 |
            ForEach-Object { "$_" } | Out-File -FilePath (Join-Path $root 'logs/task3_robust_wide300_v1_merge.log') -Encoding utf8
        $code = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($code -ne 0) { throw "Merge failed with exit $code." }
    }
    Status 'iteration2 train/eval start'
    & $pipeline -Dataset task3_robust_wide300_v1 -Run task3_act_robust_wide300_v1 -Target 300 -Steps 150000 `
        -Evals 'id_te:id:te:50', 'public_te:public:te:50'
    Status 'iteration2 done'
} catch { Status ("iteration2 failed: " + $_.Exception.Message) }
Status 'queue v3 done'
