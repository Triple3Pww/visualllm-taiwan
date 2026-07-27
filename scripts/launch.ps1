#requires -Version 5.1
<#
.SYNOPSIS
  One-click full-stack launcher for VisualLLm. Started by "Run VisualLLm.exe".

.DESCRIPTION
  Brings up the whole system in order and opens the client in the browser:
    1. The SELECTED TTS server      (CosyVoice in WSL :8001, or XTTS :8004)
    2. The SELECTED avatar + pipeline (delegates to scripts\run.ps1 -> :8002 or :8003, + :7860)
    3. Web config panel             (:7870)
    4. Cloudflare quick tunnel      (public https://<random>.trycloudflare.com link)
    5. Opens http://localhost:7860/client/

  The launcher window stays open as the system's "running" indicator: press Enter
  in it (or close it) to shut every service down. Per-process logs land in logs\.

.NOTES
  WHICH servers those are is decided by local_services/service_registry.py, from .env's
  TTS_PROVIDER + AVATAR_PROVIDER -- not by this script. A selection this box cannot serve is
  reported in red and NOT substituted with a different engine (P60: a control surface that
  cannot fail visibly will mislead). The launch still continues, because the config panel it
  brings up at step 3 is the tool for repairing .env.

  CosyVoice lives in WSL and is reached over the WSL IP in .env COSYVOICE_URL (NOT
  localhost -- WSL2's localhost relay buffers the audio stream). The WSL NAT IP
  changes on `wsl --shutdown`/reboot, so the launcher RECONCILES the .env value
  against the live `wsl hostname -I` on every start (Sync-CosyVoiceUrl) -- a stale
  IP used to mean a silently mute bot until someone updated it by hand.
#>
param(
    # Empty = whatever local_services/service_registry.py says (the normal case; it holds the
    # same default this parameter used to). Pass a path only to override that one interpreter.
    [string]$MusetalkPython = "",
    [string]$WslDistro      = "Ubuntu",
    [string]$CosyRunScript  = "/mnt/e/Claude/VisualLLm/tts/cosyvoice-server/run_vllm_server.sh",
    # The avatar-preset voice file the config panel writes (COSYVOICE_PROMPT_WAV/TEXT for the
    # active preset). We SOURCE it before launching CosyVoice so a plain launch uses the preset's
    # cloned voice -- without this, launch.ps1 started the engine with NO prompt env, so it fell
    # back to the default pro_ref.wav (= the Nimbus voice) even when the Leo preset was active:
    # "Leo face, Nimbus voice". The config panel's restart_cosyvoice already sources this; the
    # launcher did not. WSL path.
    [string]$CosyVoiceEnv   = "/mnt/e/Claude/VisualLLm/tts/cosyvoice-server/.preset_voice.env"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$envFile = Join-Path $repo ".env"

# Read a single KEY=value from .env (same parser as run.ps1).
function Get-EnvVal([string]$key) {
    if (-not (Test-Path $envFile)) { return $null }
    $m = Select-String -Path $envFile -Pattern ("^\s*{0}\s*=\s*(.+?)\s*(?:#.*)?$" -f [regex]::Escape($key)) -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($m) { return $m.Matches[0].Groups[1].Value.Trim() }
    return $null
}

# Reconcile a stale WSL IP in .env COSYVOICE_URL against the LIVE `wsl hostname -I`.
# Root cause this closes: the URL must carry WSL's NAT IP (localhost is deliberate only for
# the Windows fallback server -- the WSL2 localhost relay buffers the audio stream ~2s), but
# that IP is DHCP-assigned and changes on `wsl --shutdown`/reboot; a stale value fails as a
# silently mute bot (":8001 unreachable" in pipeline.log). Rewrites ONLY the IP inside the
# COSYVOICE_URL line (comment + the rest of .env untouched, UTF-8 no BOM preserved for the
# CJK comments) and returns the URL to use. Best-effort: any failure returns the original
# unchanged -- never blocks the launch. Non-IP hosts (localhost / a hostname) are left alone.
function Sync-CosyVoiceUrl([string]$url) {
    if (-not $url -or $url -notmatch '^http://(\d{1,3}(?:\.\d{1,3}){3}):(\d+)') { return $url }
    $oldIp = $Matches[1]
    $port  = $Matches[2]
    try {
        $env:WSL_UTF8 = "1"   # wsl.exe otherwise emits UTF-16 into a redirected pipe
        $live = (& wsl.exe -d $WslDistro -e hostname -I 2>$null | Out-String)
        $liveIp = (($live -replace "`0", "").Trim() -split '\s+')[0]
        if ($liveIp -notmatch '^\d{1,3}(?:\.\d{1,3}){3}$' -or $liveIp -eq $oldIp) { return $url }
        $enc = New-Object System.Text.UTF8Encoding($false)
        $lines = [System.IO.File]::ReadAllLines($envFile, $enc)
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match '^\s*COSYVOICE_URL\s*=') {
                $lines[$i] = $lines[$i].Replace(("http://{0}:{1}" -f $oldIp, $port),
                                                ("http://{0}:{1}" -f $liveIp, $port))
            }
        }
        [System.IO.File]::WriteAllLines($envFile, $lines, $enc)
        Write-Host ("  COSYVOICE_URL: WSL IP drifted {0} -> {1}; .env updated." -f $oldIp, $liveIp) -ForegroundColor Yellow
        return $url.Replace(("http://{0}:{1}" -f $oldIp, $port), ("http://{0}:{1}" -f $liveIp, $port))
    } catch { return $url }
}

# True when an HTTP GET returns 200 (health probes). A 503/refused throws -> $false.
function Test-Url([string]$u) {
    try { return ((Invoke-WebRequest -Uri $u -TimeoutSec 3 -UseBasicParsing -DisableKeepAlive).StatusCode -eq 200) }
    catch { return $false }
}

# Best-effort tailnet hostname (this machine's MagicDNS name, e.g. porsche-pc.tail21bb8a.ts.net)
# so the summary can print the tailnet config-panel URL. Returns $null if tailscale isn't
# installed/logged-in -- callers must tolerate that (never fail the launch on it).
function Get-TailnetHost {
    $exe = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
    if (-not $exe) {
        $known = "C:\Program Files\Tailscale\tailscale.exe"
        if (Test-Path $known) { $exe = $known }
    }
    if (-not $exe) { return $null }
    try {
        $j = & $exe status --json 2>$null | ConvertFrom-Json
        $name = $j.Self.DNSName
        if ($name) { return $name.TrimEnd('.') }   # DNSName carries a trailing dot
    } catch { }
    return $null
}

# Stop whatever LISTENS on a port (best-effort shutdown). Uses native netstat,
# NOT Get-NetTCPConnection -- the CIM cmdlet hangs tens of seconds under CPU load
# on this box (the windows-process-tools issue; run.ps1/config_panel do the same).
# Which servers this .env selects. ONE table (local_services/service_registry.py), shared with
# run.ps1 and the config panel, so no two layers can disagree about which process serves a port.
function Get-LaunchPlan {
    $raw = & python -m local_services.service_registry --json 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: could not read the service registry:" -ForegroundColor Red
        Write-Host ($raw | Out-String) -ForegroundColor Red
        exit 1
    }
    return ($raw | Out-String | ConvertFrom-Json)
}

function Stop-Port([int]$port) {
    $needle = ":{0} " -f $port
    $procs = netstat -ano | Select-String -SimpleMatch $needle |
        Where-Object { $_ -match 'LISTENING' } |
        ForEach-Object { ($_.ToString().Trim() -split '\s+')[-1] } |
        Sort-Object -Unique
    foreach ($procId in $procs) { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue }
}

Write-Host ""
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "   VisualLLm -- full-stack one-click launcher"   -ForegroundColor Cyan
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

$startedWsl = $null
$startedTtsPort = $null   # set when WE started a Windows-side TTS, so shutdown only stops ours

# ---------------------------------------------------------------------------
# 1) CosyVoice TTS in WSL (only when it is the selected provider).
# ---------------------------------------------------------------------------
$plan        = Get-LaunchPlan
$tts         = $plan.tts
$ttsProvider = $plan.tts_provider
$cosyUrl     = Get-EnvVal "COSYVOICE_URL"
# .env selecting something this box cannot start must be VISIBLE. Never fail the launch on it
# (the config panel below is the repair tool) and never substitute a different engine -- that
# silent substitution is precisely the P60 class of bug.
if ($plan.problems.Count -gt 0) {
    Write-Host "Configuration problems -- .env selects something that cannot start:" -ForegroundColor Red
    foreach ($p in $plan.problems) { Write-Host ("  - {0}" -f $p) -ForegroundColor Red }
    Write-Host ""
}
if ($ttsProvider -eq "cosyvoice" -and $cosyUrl) {
    $cosyUrl = Sync-CosyVoiceUrl $cosyUrl   # heal a stale WSL IP before any health check
    $health = "$cosyUrl/health"
    Write-Host "[1/5] CosyVoice TTS ($cosyUrl)" -ForegroundColor Cyan
    if (Test-Url $health) {
        Write-Host "  already up -- reusing." -ForegroundColor Green
    } else {
        Write-Host "  starting in WSL ($WslDistro) -- a separate window will show its logs..."
        # COSYVOICE_MODEL (.env) selects the model: v2 (default) or v3 (Fun-CosyVoice3-0.5B).
        # Forwarded as an env prefix; run_vllm_server.sh expands it into MODEL_DIR + PROMPT_TEXT.
        $cosyModel = Get-EnvVal "COSYVOICE_MODEL"
        # Source the active preset's voice file first (set -a auto-exports COSYVOICE_PROMPT_WAV/TEXT
        # to the bash-script child) so the launcher honors the selected voice, same as the config
        # panel's restart_cosyvoice. No-op if the file doesn't exist (never applied a preset).
        $src = "set -a; [ -f $CosyVoiceEnv ] && . $CosyVoiceEnv; set +a; "
        if ($cosyModel) {
            Write-Host "  COSYVOICE_MODEL=$cosyModel" -ForegroundColor DarkGray
            $inner = "$src COSYVOICE_MODEL=$cosyModel bash $CosyRunScript"
        } else {
            $inner = "$src bash $CosyRunScript"
        }
        # tee the server output to a durable log: the WSL window closes when the server
        # crashes, and without this the crash reason vanishes with it (2026-07-14: a stale
        # .preset_voice.env path crashed startup ~40s in and left NOTHING to diagnose from).
        $inner = "$inner 2>&1 | tee -a /mnt/e/Claude/VisualLLm/logs/cosyvoice_wsl.log"
        $cmd = ('-d {0} -e bash -c "{1}"' -f $WslDistro, $inner)
        $startedWsl = Start-Process -FilePath "wsl.exe" -ArgumentList $cmd -PassThru
        Write-Host "  loading the TTS model (this takes ~1-3 min on first start)..."
        $ok = $false
        for ($i = 0; $i -lt 120; $i++) {   # ~240s budget
            Start-Sleep -Seconds 2
            if (Test-Url $health) { $ok = $true; break }
        }
        if ($ok) { Write-Host "  CosyVoice ready." -ForegroundColor Green }
        else { Write-Host "  TTS not healthy yet -- the bot may be silent until it finishes loading (check the WSL window)." -ForegroundColor Yellow }
    }
} elseif ($tts -and $tts.kind -eq "win_python") {
    # A Windows-side TTS server (today: XTTS on :8004, in its OWN venv -- coqui-tts pins
    # transformers<5 while the pipeline runs 5.8.1, so it can never share the system python).
    # This branch did not exist until 2026-07-28: TTS_PROVIDER=xtts fell into the `else` below
    # and the launcher started NO TTS AT ALL, i.e. a completely silent bot from a one-click start.
    Write-Host ("[1/5] {0} ({1})" -f $tts.label, $tts.health) -ForegroundColor Cyan
    if (Test-Url $tts.health) {
        Write-Host "  already up -- reusing." -ForegroundColor Green
    } elseif (-not (Test-Path $tts.python)) {
        Write-Host ("  ERROR: {0} python not found at {1} -- the bot will be SILENT." -f $tts.name, $tts.python) -ForegroundColor Red
    } else {
        # The engine reads its reference clip from the OS env and RAISES at load without it, so
        # export it before spawning (the server has no python-dotenv, same as the avatar servers).
        foreach ($k in $tts.requires_env) {
            $v = Get-EnvVal $k
            if ($v) { Set-Item -Path ("Env:{0}" -f $k) -Value $v }
        }
        # ...and the registry's overrides win: a path knob written relative to the REPO would
        # resolve one level too deep here, since this server's cwd is its own directory.
        foreach ($p in $tts.env_overrides.PSObject.Properties) {
            Set-Item -Path ("Env:{0}" -f $p.Name) -Value $p.Value
        }
        Write-Host ("  starting {0} -> logs\{0}.out.log (model load ~20-60s)..." -f $tts.name)
        Start-Process -FilePath $tts.python -ArgumentList $tts.argv `
            -WorkingDirectory $tts.cwd -NoNewWindow `
            -RedirectStandardOutput (Join-Path $logs ("{0}.out.log" -f $tts.name)) `
            -RedirectStandardError  (Join-Path $logs ("{0}.err.log" -f $tts.name)) | Out-Null
        $startedTtsPort = $tts.port
        $ok = $false
        for ($i = 0; $i -lt 60; $i++) {   # ~120s budget
            Start-Sleep -Seconds 2
            if (Test-Url $tts.health) { $ok = $true; break }
        }
        if ($ok) { Write-Host ("  {0} ready." -f $tts.name) -ForegroundColor Green }
        else { Write-Host ("  {0} not healthy -- the bot will be SILENT; check logs\{0}.err.log" -f $tts.name) -ForegroundColor Yellow }
    }
} else {
    Write-Host "[1/5] TTS_PROVIDER=$ttsProvider -- no server to start for it." -ForegroundColor DarkGray
}
Write-Host ""

# ---------------------------------------------------------------------------
# 2) MuseTalk avatar + pipeline (run.ps1 owns the env propagation + health waits).
# ---------------------------------------------------------------------------
Write-Host ("[2/5] Avatar server ({0}) + pipeline (via run.ps1)" -f $plan.avatar_provider) -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "run.ps1") -MusetalkPython $MusetalkPython
# The pipeline IS the system: with :7860 dead there is no client and nothing for the tunnel to
# serve. HEALTH-PROBE it rather than trust run.ps1's exit code -- run.ps1 returns 0 even when the
# pipeline fails to bind (it only warns), so the probe is the honest signal and the exit code
# alone would miss it. This used to be a WARNING that steps 4/5 sailed straight past: on
# 2026-07-17 a stale :8002 listener made run.ps1 quit before starting the pipeline, and the
# launcher went on to publish a public trycloudflare URL over the dead origin and print
# "RUNNING" -- the visitor got a 502 whose cause appeared in no log. Never fail the whole launch
# on it: the config panel below is the REPAIR tool (edits .env + restarts the pipeline), and this
# window stays the off switch that cleans up whatever run.ps1 did start.
$pipelineUp = Test-Url "http://127.0.0.1:7860/client/"
if (-not $pipelineUp) {
    Write-Host "  PIPELINE DID NOT START (:7860 not serving) -- check logs\pipeline.err.log" -ForegroundColor Red
    Write-Host "  and logs\musetalk.err.log. The config panel still comes up so you can fix .env." -ForegroundColor Red
}
Write-Host ""

# ---------------------------------------------------------------------------
# 3) Web config panel (:7870), system python, logged to logs\config_panel.*.
# ---------------------------------------------------------------------------
Write-Host "[3/5] Config panel (http://localhost:7870)" -ForegroundColor Cyan
$cp = $null
if (Test-Url "http://127.0.0.1:7870/") {
    Write-Host "  already up -- reusing." -ForegroundColor Green
} else {
    $cp = Start-Process -FilePath "python" `
        -ArgumentList "-m", "local_services.config_panel.server" `
        -WorkingDirectory $repo -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $logs "config_panel.out.log") `
        -RedirectStandardError  (Join-Path $logs "config_panel.err.log")
    $ok = $false
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Url "http://127.0.0.1:7870/") { $ok = $true; break }
    }
    if ($ok) { Write-Host "  config panel ready." -ForegroundColor Green }
    else { Write-Host "  config panel not up -- check logs\config_panel.err.log" -ForegroundColor Yellow }
}
Write-Host ""

# ---------------------------------------------------------------------------
# 4) Cloudflare quick tunnel -- the PUBLIC link anyone can open. tunnel.ps1 starts
#    cloudflared, waits for the https://<random>.trycloudflare.com URL, and returns
#    {Process, Url}. The tunnel carries only the page + signaling; media reachability
#    is .env WEBRTC_PUBLIC=1 (STUN). Never fails the launch -- local stack still runs.
# ---------------------------------------------------------------------------
Write-Host "[4/5] Cloudflare public tunnel" -ForegroundColor Cyan
$tunnel = $null
if (-not $pipelineUp) {
    # A link over a dead origin is worse than no link: it hands out a URL that 502s on every
    # request, and the 502 says nothing about the pipeline being down (see step 2).
    Write-Host "  SKIPPED -- no pipeline to publish; a public link would only 502." -ForegroundColor Yellow
} else {
    try {
        $tunnel = & (Join-Path $PSScriptRoot "tunnel.ps1") -Port 7860
        if (-not ($tunnel -and $tunnel.Url)) {
            Write-Host "  no public URL yet -- see logs\cloudflared.log; the local stack is still up." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "  tunnel failed to start ($($_.Exception.Message)) -- local stack is still up." -ForegroundColor Yellow
    }
}
Write-Host ""

# ---------------------------------------------------------------------------
# 5) Open the client. /studio/ is the single custom client page for every avatar
#    preset (/nimbus/ removed 2026-07-14) -- NEVER the prebuilt /client/: under
#    AVATAR_SPLIT=1 (the live baseline) /client can't composite the mouth crop
#    and shows a floating 256px square, so opening it here handed the user a
#    broken page on every one-click launch. /client stays the unsupported fallback.
# ---------------------------------------------------------------------------
$clientPath = "/studio/"
if ($pipelineUp) {
    Write-Host "[5/5] Opening the client in your browser ($clientPath)..." -ForegroundColor Cyan
    Start-Process ("http://localhost:7860{0}" -f $clientPath)
} else {
    Write-Host "[5/5] NOT opening the client -- the pipeline is down (it would not load)." -ForegroundColor Yellow
}
Write-Host ""

$bannerColor = if ($pipelineUp) { "Green" } else { "Red" }
Write-Host "===============================================" -ForegroundColor $bannerColor
if ($pipelineUp) {
    Write-Host "   VisualLLm is RUNNING"                      -ForegroundColor Green
} else {
    Write-Host "   VisualLLm is NOT RUNNING -- pipeline down"  -ForegroundColor Red
}
Write-Host "===============================================" -ForegroundColor $bannerColor
if ($pipelineUp) {
    Write-Host ("  Client      : http://localhost:7860{0}" -f $clientPath)
} else {
    Write-Host "  Client      : DOWN -- see logs\pipeline.err.log" -ForegroundColor Yellow
}
Write-Host "  Config panel: http://localhost:7870"
# Tailnet URL for the config panel (tailscale serve :8444 -> 7870). Tailnet-only by design: the
# panel is UNAUTHENTICATED and can rewrite .env + restart/run processes, so it is deliberately NOT
# on the public Cloudflare tunnel. Reach it from another device by joining this tailnet.
$tnet = Get-TailnetHost
if ($tnet) {
    Write-Host "  Config (remote): https://${tnet}:8444  (tailnet only -- do NOT expose publicly)" -ForegroundColor DarkCyan
}
if ($tunnel -and $tunnel.Url) {
    Write-Host "  PUBLIC link : $($tunnel.Url)$($tunnel.ClientPath)  <-- share this" -ForegroundColor Green
} else {
    Write-Host "  PUBLIC link : (not up -- check logs\cloudflared.err.log)" -ForegroundColor Yellow
}
Write-Host "  Logs        : $logs"
Write-Host ""
Read-Host "Press Enter to STOP everything and exit (closing this window also stops it)"

Write-Host "Shutting down..." -ForegroundColor Yellow
Stop-Port 7860      # pipeline / client
Stop-Port 7870      # config panel
# BOTH avatar ports, not just :8002. This window is the system's off switch, and stopping only
# the engine we happened to hardcode left the other one holding GPU memory after "shutdown".
foreach ($nm in $plan.avatar_ports.PSObject.Properties.Name) { Stop-Port $plan.avatar_ports.$nm }
# Only a TTS server WE started (XTTS et al). CosyVoice lives in WSL and cannot be port-killed
# from Windows -- see the closing note below.
if ($startedTtsPort) { Stop-Port $startedTtsPort }
if ($tunnel -and $tunnel.Process) { try { Stop-Process -Id $tunnel.Process.Id -Force -ErrorAction SilentlyContinue } catch { } }
if ($cp) { try { Stop-Process -Id $cp.Id -Force -ErrorAction SilentlyContinue } catch { } }
if ($startedWsl) { try { Stop-Process -Id $startedWsl.Id -Force -ErrorAction SilentlyContinue } catch { } }
Write-Host "Stopped. (CosyVoice inside WSL may keep running -- 'wsl --shutdown' to fully stop it.)" -ForegroundColor DarkGray
Start-Sleep -Seconds 1
