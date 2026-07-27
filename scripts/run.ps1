#requires -Version 5.1
<#
.SYNOPSIS
  Start the VisualLLm stack (the SELECTED avatar server + pipeline) with a durable log
  file per process, wait until each is healthy, and print the URLs + log paths.

.DESCRIPTION
  Starts whichever avatar engine .env's AVATAR_PROVIDER selects -- MuseTalk in its
  `musetalk` conda env (:8002) or Wav2Lip in the system python (:8003) -- and the
  pipeline in the system python, and propagates the avatar knobs (AVATAR_REF / size /
  fps / lead / tail) from .env to the OS environment: the avatar servers read OS env
  ONLY (no python-dotenv in those envs), so without this they would use their built-in
  defaults and mismatch the pipeline/transport.

  WHICH ENGINE TO START IS NOT DECIDED HERE. local_services/service_registry.py owns
  that table and this script reads it (--json), so the launcher, the config panel and
  pipeline/config.py can never disagree about which process serves which port. Before
  that, this script started MuseTalk unconditionally while .env selected Wav2Lip, so a
  one-click launch produced no avatar at all -- and left MuseTalk holding ~3.3GB of VRAM
  that nothing was using.

  Each process writes two kinds of log under logs\ :
    <name>.log              structured loguru (rotated, full tracebacks, uvicorn)
    <name>.out/.err.log     raw stdout/stderr (also catches native mediapipe/onnx spew)

.PARAMETER MusetalkPython
  Override the python.exe of the 'musetalk' conda env. Empty = whatever the registry
  says (the normal case; it holds the same default this parameter used to).

.EXAMPLE
  .\scripts\run.ps1
#>
param(
    [string]$MusetalkPython = ""
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$pids = @()
$envFile = Join-Path $repo ".env"

# Read a single KEY=value from .env (trimmed, no inline-comment handling needed for
# the simple values we propagate). Returns $null if absent.
function Get-EnvVal([string]$key) {
    if (-not (Test-Path $envFile)) { return $null }
    $m = Select-String -Path $envFile -Pattern ("^\s*{0}\s*=\s*(.+?)\s*(?:#.*)?$" -f [regex]::Escape($key)) -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($m) { return $m.Matches[0].Groups[1].Value.Trim() }
    return $null
}

# Propagate avatar knobs from .env to BOTH child processes. The MuseTalk server reads
# these from the OS environment ONLY (no .env loading in its conda env); without this
# it would use its built-in defaults and mismatch the pipeline/transport.
function Set-EnvFromDotenv([string]$key) {
    $v = Get-EnvVal $key
    if ($v) {
        Set-Item -Path ("Env:{0}" -f $key) -Value $v
        Write-Host ("  {0}={1} (from .env -> both processes)" -f $key, $v) -ForegroundColor DarkCyan
    }
}

# Ask the registry which servers THIS .env selects. One table, read by this script, launch.ps1
# and the config panel alike -- see local_services/service_registry.py for why that matters
# (parallel provider tables in PowerShell and Python is how AVATAR_LEAD_FRAMES ended up defaulting
# to 14 in one server and 6 in the other for a whole release, with nothing to catch it).
function Get-LaunchPlan {
    $raw = & python -m local_services.service_registry --json 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: could not read the service registry:" -ForegroundColor Red
        Write-Host ($raw | Out-String) -ForegroundColor Red
        exit 1
    }
    return ($raw | Out-String | ConvertFrom-Json)
}

$plan = Get-LaunchPlan
$avatar = $plan.avatar
# A selection this box cannot serve must FAIL, never quietly render on whatever is listening --
# that is the P60 bug this registry exists to close. Stop here rather than start the other engine.
if ($plan.problems.Count -gt 0) {
    Write-Host "Configuration problems (.env selects something this box cannot start):" -ForegroundColor Red
    foreach ($p in $plan.problems) { Write-Host ("  - {0}" -f $p) -ForegroundColor Red }
}
if (-not $avatar) {
    Write-Host "ERROR: AVATAR_PROVIDER does not name a known engine -- nothing to start." -ForegroundColor Red
    exit 1
}
if ($MusetalkPython -and $avatar.name -eq "musetalk") { $avatar.python = $MusetalkPython }
Write-Host ("Avatar engine: {0} ({1}) on :{2}" -f $avatar.name, $avatar.label, $avatar.port) -ForegroundColor Cyan
# The avatar stage's knobs are ALL AVATAR_* -- one prefix for the whole stage, whichever engine
# is live. An engine that cannot honour one (Wav2Lip has no TRT/GPU-composite/idle loop) SAYS SO
# at startup rather than ignoring it silently. Split mode matters most here: forward it to the
# pipeline but not the server and the pipeline sizes the video track to the crop (256) while the
# server still streams full 512 frames -- a size mismatch that renders NO video (voice fine).
$avatarKnobs = @(
    "AVATAR_REF", "AVATAR_BBOX_JSON", "AVATAR_SIZE", "AVATAR_FPS", "AVATAR_SEG_FRAMES",
    "AVATAR_BATCH", "AVATAR_PAD_LEFT", "AVATAR_PAD_RIGHT", "AVATAR_EXTRA_MARGIN",
    "AVATAR_PARSING_MODE", "AVATAR_BASE_MAX", "AVATAR_SPLIT", "AVATAR_SPLIT_SIZE",
    "AVATAR_IDLE_WATCHDOG_S", "AVATAR_IDLE_GRACE", "AVATAR_IDLE_MOTION", "AVATAR_IDLE_FRAMES",
    "AVATAR_IDLE_GAIN", "AVATAR_LEAD_FRAMES", "AVATAR_END_TAIL_FRAMES", "AVATAR_OUT_Q",
    "AVATAR_PROFILE", "AVATAR_TRT", "AVATAR_GPU_COMPOSITE", "AVATAR_FREE_TORCH"
)
foreach ($k in $avatarKnobs) { Set-EnvFromDotenv $k }
# Deprecated MUSETALK_* spellings, still forwarded so an un-migrated .env reaches the servers
# (they accept both and warn once). An absent key is a no-op, so this costs nothing after migration.
foreach ($k in $avatarKnobs) {
    if ($k -like "AVATAR_*" -and $k -ne "AVATAR_REF" -and $k -ne "AVATAR_BBOX_JSON") {
        Set-EnvFromDotenv ("MUSETALK_" + $k.Substring(7))
    }
}
# (No STT server to start: deepgram is cloud, sherpa runs in-process in the pipeline.
#  The funasr server + its launch block were removed 2026-07-14 with the provider branch.)

function Test-PortBusy([int]$port) {
    # netstat (native), NOT Get-NetTCPConnection: the CIM cmdlet hangs tens of
    # seconds under CPU load on this box (the windows-process-tools issue; the
    # config panel uses netstat for the same reason).
    $needle = ":{0} " -f $port
    $out = netstat -ano | Select-String -SimpleMatch $needle -ErrorAction SilentlyContinue
    return [bool]($out | Where-Object { $_ -match 'LISTENING' })
}

# Stop whatever LISTENS on a port. Same netstat + Stop-Process shape as launch.ps1's
# Stop-Port, and for the same reason as Test-PortBusy above: the CIM cmdlets hang tens of
# seconds under CPU load on this box. NOTE $procId, never $pid -- $pid is the automatic
# variable holding OUR pid, and assigning it would target this very script.
function Clear-Port([int]$port) {
    $needle = ":{0} " -f $port
    $procs = netstat -ano | Select-String -SimpleMatch $needle |
        Where-Object { $_ -match 'LISTENING' } |
        ForEach-Object { ($_.ToString().Trim() -split '\s+')[-1] } |
        Sort-Object -Unique
    foreach ($procId in $procs) {
        Write-Host ("  port {0}: stopping leftover listener PID {1}" -f $port, $procId) -ForegroundColor Yellow
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
}

# RECLAIM a port a previous run left behind, rather than refusing to start. Both ports are
# ours (7860 = pipeline/client, 8002 = avatar server) and the code below is about to start a
# fresh process on each with the CURRENT .env, so a leftover listener is never worth keeping
# -- it is stale by definition (2026-07-17: an avatar server orphaned ~2h earlier was still
# holding 8002 with pre-.env-edit settings).
# Aborting was far more expensive than it looked: this guard runs BEFORE the pipeline
# Start-Process below, so ONE orphaned avatar server meant NO pipeline at all -- and launch.ps1
# calls this script with & (which ignores the exit code), so it sailed on and published a
# Cloudflare tunnel over the dead origin. Every request 502'd, with the true cause (a port
# collision) never reaching a log. Still aborts when the port will NOT free: that is the
# original silent-bind-error guard, and it is kept.
foreach ($p in @(7860, $avatar.port)) {
    if (-not (Test-PortBusy $p)) { continue }
    Write-Host ("Port {0} is already in use -- reclaiming it (a stale listener from a previous run)." -f $p) -ForegroundColor Yellow
    Clear-Port $p
    $freed = $false
    for ($i = 0; $i -lt 10; $i++) {
        Start-Sleep -Milliseconds 500
        if (-not (Test-PortBusy $p)) { $freed = $true; break }
    }
    if (-not $freed) {
        Write-Host "ERROR: port $p is in use and could not be freed. Stop that process by hand first." -ForegroundColor Red
        exit 1
    }
    Write-Host ("  port {0} freed." -f $p) -ForegroundColor Green
}

# Stop the avatar engine we are NOT using. One GPU runs one avatar, and the idle engine is not
# harmless: during the 2026-07-28 review BOTH :8002 and :8003 were up on the same portrait, with
# MuseTalk burning ~3.3GB of a shared 16GB card that nothing was rendering on. It also hides the
# F1 bug itself -- with both listening, a launcher that starts the wrong one still "works".
foreach ($nm in $plan.avatar_ports.PSObject.Properties.Name) {
    $otherPort = $plan.avatar_ports.$nm
    if ($otherPort -eq $avatar.port) { continue }
    if (Test-PortBusy $otherPort) {
        Write-Host ("Stopping the unselected avatar engine {0} on :{1} (frees its VRAM)." -f $nm, $otherPort) -ForegroundColor Yellow
        Clear-Port $otherPort
    }
}

# 1) Avatar server -- whichever engine .env selected, in ITS python (musetalk needs its conda env;
#    wav2lip runs in the system python), unbuffered (-u) so logs are live.
if ($avatar.python -ne "python" -and -not (Test-Path $avatar.python)) {
    Write-Host ("ERROR: {0} python not found at {1}." -f $avatar.name, $avatar.python) -ForegroundColor Red
    exit 1
}
Write-Host ("Starting {0} server -> logs\{0}.out.log" -f $avatar.name)
$av = Start-Process -FilePath $avatar.python `
    -ArgumentList $avatar.argv `
    -WorkingDirectory $repo -NoNewWindow -PassThru `
    -RedirectStandardOutput (Join-Path $logs ("{0}.out.log" -f $avatar.name)) `
    -RedirectStandardError  (Join-Path $logs ("{0}.err.log" -f $avatar.name))
$pids += $av.Id
Write-Host ("  {0} PID {1}; waiting for models to load (/health)..." -f $avatar.name, $av.Id)
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    try {
        # 127.0.0.1 (not localhost): the servers bind IPv4-only, and Windows
        # resolves localhost to ::1 (IPv6) first, which would never answer.
        $h = Invoke-RestMethod -Uri $avatar.health -TimeoutSec 3
        if ($h.ok) { $ok = $true; break }
    } catch { }
}
if ($ok) { Write-Host ("  {0} ready." -f $avatar.name) -ForegroundColor Green }
else { Write-Host ("  {0} not healthy in ~120s; check logs\{0}.err.log" -f $avatar.name) -ForegroundColor Yellow }

# 2) Pipeline (serves /client at :7860).
Write-Host "Starting pipeline -> logs\pipeline.out.log"
$pipe = Start-Process -FilePath "python" `
    -ArgumentList '-m', 'pipeline.main' `
    -WorkingDirectory $repo -NoNewWindow -PassThru `
    -RedirectStandardOutput (Join-Path $logs "pipeline.out.log") `
    -RedirectStandardError  (Join-Path $logs "pipeline.err.log")
$pids += $pipe.Id
Write-Host ("  Pipeline PID {0}; waiting for /client..." -f $pipe.Id)
Start-Sleep -Seconds 2   # let the process import Pipecat before the first probe
$ok = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:7860/client/" -TimeoutSec 2 -UseBasicParsing -DisableKeepAlive
        if ($r.StatusCode -eq 200) { $ok = $true; break }
    } catch { }
    Start-Sleep -Seconds 1
}
if ($ok) { Write-Host "  Pipeline ready." -ForegroundColor Green }
else { Write-Host "  Client not up yet; check logs\pipeline.err.log" -ForegroundColor Yellow }

Write-Host ""
Write-Host "== VisualLLm running ==" -ForegroundColor Cyan
Write-Host "  Client : http://localhost:7860/client/"
Write-Host ("  Logs (structured): {0}\pipeline.log  {0}\{1}.log" -f $logs, $avatar.name)
Write-Host "  Raw stdout/stderr (native spew + banner): logs\*.out.log / *.err.log"
Write-Host ""
Write-Host ("Stop with:  Stop-Process -Id {0}" -f ($pids -join ','))
