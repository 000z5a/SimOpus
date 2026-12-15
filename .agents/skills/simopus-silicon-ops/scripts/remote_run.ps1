<#
.SYNOPSIS
  Run a local bash script on a remote host over SSH, robust against Windows PowerShell quoting,
  CRLF line endings, and UTF-8 BOM (all of which silently corrupt scripts piped naively over SSH).

.DESCRIPTION
  Reads the local script, normalizes it to LF / UTF-8-no-BOM, and sends one base64-encoded JSON
  payload over SSH standard input containing both the script and its argument vector. A small
  Python wrapper on the remote decodes the payload and invokes bash without reconstructing shell quoting.

  Provenance: .agents/skills/simopus-silicon-ops/scripts/README.md.

.EXAMPLE
  pwsh remote_run.ps1 -RemoteHost <reserved-gpu-host> -User <remote-user> -Script .\probe.sh
.EXAMPLE
  pwsh remote_run.ps1 -RemoteHost <reserved-gpu-host> -Script .\probe.sh -- arg1 arg2
#>
param(
  [Parameter(Mandatory = $true)][string]$RemoteHost,
  [Parameter(Mandatory = $true)][string]$Script,
  [string]$User,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$ScriptArgs = @()
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $Script)) { throw "script not found: $Script" }

# Read as text, force LF, encode UTF-8 without BOM.
$text  = (Get-Content -LiteralPath $Script -Raw -Encoding UTF8) -replace "`r`n", "`n"
$bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($text)
$scriptB64 = [System.Convert]::ToBase64String($bytes)

$target = if ($User) { "$User@$RemoteHost" } else { $RemoteHost }

# Encode arguments as data rather than interpolating them into a remote shell command.
$payloadObject = [ordered]@{
  script = $scriptB64
  args = @($ScriptArgs)
}
$payloadJson = $payloadObject | ConvertTo-Json -Compress
$payloadBytes = [System.Text.UTF8Encoding]::new($false).GetBytes($payloadJson)
$payloadB64 = [System.Convert]::ToBase64String($payloadBytes)

$remotePython = @'
import base64
import json
import subprocess
import sys

payload = json.loads(base64.b64decode(sys.stdin.buffer.read()).decode("utf-8"))
completed = subprocess.run(
    ["bash", "-s", "--", *payload["args"]],
    input=base64.b64decode(payload["script"]),
    check=False,
)
raise SystemExit(completed.returncode)
'@
$remotePythonBytes = [System.Text.UTF8Encoding]::new($false).GetBytes($remotePython)
$remotePythonB64 = [System.Convert]::ToBase64String($remotePythonBytes)
$remoteCmd = "python3 -c `"import base64;exec(base64.b64decode('$remotePythonB64'))`""

Write-Host "==> ssh $target  (running $Script, $($bytes.Length) bytes)" -ForegroundColor Cyan
$payloadB64 | & ssh $target $remoteCmd
exit $LASTEXITCODE
