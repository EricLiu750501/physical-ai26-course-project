# Failure diagnosis for the 100k ACT checkpoint: three paired traced rollouts on the local ID eval
# (seed 2417, 20 episodes, 4 envs). Only one factor changes per case; score rules are untouched.
#   original : evaluation dynamics (damping 4) and evaluation lighting
#   damping  : joint damping 10 written every step, as the demonstration state machine does
#   light    : demonstration lighting ranges (4500-5500, 5300-5900 K)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$run='task3_act_baseline100_long_v1'
$checkpoint=Join-Path $root "evaluation/$run/checkpoint"
$out=Join-Path $root "evaluation/$run/diagnostics"
$statusFile=Join-Path $PSScriptRoot 'status.txt'
$env:OMNI_KIT_ACCEPT_EULA='YES'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUNBUFFERED='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$seed=2417
$rounds=20
$envs=4
Set-Location -LiteralPath $root
[IO.Directory]::CreateDirectory($out) | Out-Null

function Status([string]$Value) {
    "$Value $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')" | Set-Content -LiteralPath $statusFile -Encoding UTF8
    Write-Output "[$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')] $Value"
}

$existing=Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]diagnose_long[\\/]run\.ps1'
}
if ($existing) { throw 'Diagnosis job already running.' }
if (Get-Process kit -ErrorAction SilentlyContinue) { throw 'Isaac Sim (kit.exe) is already running.' }

$cases=@(
    @{ name='original'; lighting='original'; damping='original' },
    @{ name='damping';  lighting='original'; damping='training' },
    @{ name='light';    lighting='training'; damping='original' }
)

try {
    foreach ($case in $cases) {
        $name=$case.name
        $episodes=Join-Path $out "$($name)_episodes.jsonl"
        if (Test-Path -LiteralPath $episodes) { continue }
        $trace=Join-Path $out "$name.trace.jsonl"
        if (Test-Path -LiteralPath $trace) { Remove-Item -LiteralPath $trace }
        Status $name
        $env:TASK3_TRACE_OUTPUT=$trace
        $env:TASK3_TRACE_LIGHTING=$case.lighting
        $env:TASK3_TRACE_DAMPING=$case.damping
        $log=Join-Path $out "$($name)_rollout.log"
        $ErrorActionPreference='Continue'
        & 'D:/IsaacSim/5.1.0/python.bat' "$root/run_task3_diagnostic_v2.py" --task (Join-Path $root 'evaluation/task3_local_id_eval.py') --policy_checkpoint_path $checkpoint --seed $seed --eval_rounds $rounds --num_envs $envs 2>&1 |
            ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        $found=Select-String -LiteralPath $log -Pattern '^\[rollout\] per-episode log:\s+(?<path>.+)$' | Select-Object -Last 1
        if ($code -ne 0 -or -not $found -or -not (Select-String -LiteralPath $log -SimpleMatch '[Evaluation] Final success rate:' -Quiet)) {
            throw "Case $name failed or did not finish. Exit $code. See $log."
        }
        Copy-Item -LiteralPath (Join-Path (Join-Path $root 'course') $found.Matches[0].Groups['path'].Value.Trim()) -Destination $episodes
        $records=@(Get-Content -LiteralPath $episodes | ConvertFrom-Json | Where-Object { $_.type -eq 'episode' })
        if ($records.Count -ne $rounds -or @($records | Where-Object { $_.status -notin 'succeeded','failed' }).Count) {
            throw "Case $name has an incomplete episode log."
        }
        $success=@($records | Where-Object status -EQ 'succeeded').Count
        Write-Output "[$name] $success/$rounds"
    }
    Status 'done'
} catch {
    Status ("failed " + $_.Exception.Message)
    throw
}
