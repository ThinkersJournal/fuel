# SPDX-License-Identifier: MIT OR Apache-2.0
#Requires -Version 5.1
<#
.SYNOPSIS
  Test: gpu-run's lockfile and log live in a directory other accounts can write, with a %TEMP% fallback.

.DESCRIPTION
  Runs the real gpu-run.ps1 (a temp copy with a unique mutex name and a temp state directory).
  Asserts: during a run the lockfile in the state directory names the project; the log is written
  there; Authenticated Users hold an inheritable Modify rule on it. Then, with the state directory
  impossible to create, the command still runs, keeps its exit code, says so on stderr and writes
  to %TEMP%. Limit: one account; it reads the ACL, it does not log in as a second account.
#>
$ErrorActionPreference = 'Stop'
$exe  = (Get-Process -Id $PID).Path
$tmp  = Join-Path ([IO.Path]::GetTempPath()) ('gpu-run-state-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
$oldTemp = $env:TEMP
$oldHeld = $env:GPU_RUN_HELD
$fail = @()
try {
    $env:GPU_RUN_HELD = $null
    function New-Copy([string] $dir, [string] $state) {
        New-Item -ItemType Directory -Path $dir | Out-Null
        $name = 'Global\gpu-run-state-' + [guid]::NewGuid().ToString('N')
        foreach ($f in 'gpu-run.ps1', 'gpu-run-mutex.ps1') {
            $text = [IO.File]::ReadAllText((Join-Path $PSScriptRoot $f))
            $text = $text.Replace("'Global\gpu-run'", "'$name'")
            if ($f -eq 'gpu-run.ps1') {
                $anchor = 'Join-Path $env:ProgramData ''gpu-run'''
                if (-not $text.Contains($anchor)) { throw 'state dir anchor missing' }
                $text = $text.Replace($anchor, "'$state'")
            }
            [IO.File]::WriteAllText((Join-Path $dir $f), $text, (New-Object System.Text.UTF8Encoding($true)))
        }
        return (Join-Path $dir 'gpu-run.ps1')
    }

    $state = Join-Path $tmp 'state'
    $run = New-Copy (Join-Path $tmp 'a') $state
    $seen = (& $exe -NoProfile -File $run -Project probe -- $exe -NoProfile -Command "Get-Content -Raw -LiteralPath '$state\gpu-run.lock'") -join ''
    if ($seen -notmatch '"project":"probe"') { $fail += "lockfile not visible in the state dir during the run: $seen" }
    if (-not (Test-Path -LiteralPath "$state\gpu-run.log")) { $fail += 'no log in the state dir' }
    $rules = (Get-Acl -LiteralPath $state).GetAccessRules($true, $false, [System.Security.Principal.SecurityIdentifier])
    $modify = [System.Security.AccessControl.FileSystemRights]::Modify
    $au = $rules | Where-Object {
        $_.IdentityReference.Value -eq 'S-1-5-11' -and ($_.FileSystemRights -band $modify) -eq $modify -and
        "$($_.InheritanceFlags)" -match 'ObjectInherit'
    }
    if (-not $au) { $fail += 'Authenticated Users have no inheritable Modify rule on the state dir' }

    # A file where the directory should be: it cannot be created.
    $blocked = Join-Path $tmp 'blocked'
    Set-Content -LiteralPath $blocked -Value 'x'
    $env:TEMP = Join-Path $tmp 'temp'
    New-Item -ItemType Directory -Path $env:TEMP | Out-Null
    $run = New-Copy (Join-Path $tmp 'b') $blocked
    $err = Join-Path $tmp 'err.txt'
    $p = Start-Process -FilePath $exe -ArgumentList @('-NoProfile', '-File', "`"$run`"", '-Project', 'probe', '--', "`"$exe`"", '-NoProfile', '-Command', '"exit 7"') -PassThru -Wait -WindowStyle Hidden -RedirectStandardError $err
    if ($p.ExitCode -ne 7) { $fail += "fallback run: expected exit 7, got $($p.ExitCode)" }
    if ((Get-Content -Raw -LiteralPath $err) -notmatch 'cannot write') { $fail += 'fallback was silent' }
    if (-not (Test-Path -LiteralPath (Join-Path $env:TEMP 'gpu-run.log'))) { $fail += 'fallback wrote no log in TEMP' }

    if ($fail.Count -gt 0) { $fail | ForEach-Object { Write-Host "FAIL: $_" }; exit 1 }
    Write-Host 'PASS: shared state dir is written and open to Authenticated Users; fallback to TEMP is loud and keeps the exit code'
    exit 0
}
finally {
    $env:TEMP = $oldTemp
    $env:GPU_RUN_HELD = $oldHeld
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
