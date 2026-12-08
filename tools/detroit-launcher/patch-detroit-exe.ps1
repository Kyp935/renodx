# Lowers Detroit: Become Human's built-in Resolution Scaling minimum (0.7 -> 0.1)
# in DetroitBecomeHuman.exe (Epic build, or Steam Build 12158144). A backup is kept next to it as
# DetroitBecomeHuman_orig.exe. Safe to run again; it checks the exe first.
param([string]$GameFolder = "")
$ErrorActionPreference = "Stop"

# The patch points one "movss xmm0, [rip+disp32]" (F3 0F 10 05) at a 0.1 constant instead of 0.7.
# Each build: exe size, file offset of the instruction, and its 4-byte displacement before / after.
$Builds = @(
    @{ Name = "Epic";  Size = 57782272L; OpcodeOffset = 0x15C676
       Original = [byte[]](0xCE,0x0D,0xD4,0x01); Lowered = [byte[]](0x02,0x7C,0x77,0x01) },
    @{ Name = "Steam"; Size = 57986328L; OpcodeOffset = 0x15BFD6
       Original = [byte[]](0xD6,0x05,0xD4,0x01); Lowered = [byte[]](0x22,0x72,0x77,0x01) }
)
$Opcode = [byte[]](0xF3,0x0F,0x10,0x05)

function Test-GameFolder([string]$p) {
    return ($p -ne "" -and (Test-Path -LiteralPath ([System.IO.Path]::Combine($p, "DetroitBecomeHuman.exe"))))
}

if (-not (Test-GameFolder $GameFolder)) {
    $candidates = @(
        "C:\SSD Games\DetroitBecomeHuman",
        "C:\Program Files\Epic Games\DetroitBecomeHuman",
        "C:\Program Files (x86)\Epic Games\DetroitBecomeHuman",
        "D:\Games\DetroitBecomeHuman",
        "E:\Games\DetroitBecomeHuman"
    )
    foreach ($c in $candidates) { if (Test-GameFolder $c) { $GameFolder = $c; break } }
}
if (-not (Test-GameFolder $GameFolder)) {
    $GameFolder = (Read-Host "Paste the Detroit game folder (the one containing DetroitBecomeHuman.exe)").Trim('"')
    if (-not (Test-GameFolder $GameFolder)) { throw "DetroitBecomeHuman.exe was not found in that folder." }
}

$exe = [System.IO.Path]::Combine($GameFolder, "DetroitBecomeHuman.exe")
$backup = [System.IO.Path]::Combine($GameFolder, "DetroitBecomeHuman_orig.exe")
Write-Host "Game folder: $GameFolder"

$info = Get-Item -LiteralPath $exe
$build = $Builds | Where-Object { $_.Size -eq $info.Length } | Select-Object -First 1
if (-not $build) {
    throw "This exe is $($info.Length) bytes; this patch is only for the Epic build (57782272 bytes) or Steam Build 12158144 (57986328 bytes). Nothing was changed."
}
$OpcodeOffset = $build.OpcodeOffset
$DisplacementOffset = $OpcodeOffset + 4
Write-Host "Game version: $($build.Name)"

$bytes = [System.IO.File]::ReadAllBytes($exe)
for ($i = 0; $i -lt 4; $i++) {
    if ($bytes[$OpcodeOffset + $i] -ne $Opcode[$i]) { throw "The exe does not look like the expected $($build.Name) build. Nothing was changed." }
}
$current = $bytes[$DisplacementOffset..($DisplacementOffset + 3)]
if (-not (Compare-Object $current $build.Lowered)) {
    Write-Host "Already patched. Resolution Scaling can go below 70%." -ForegroundColor Green
    return
}
if (Compare-Object $current $build.Original) { throw "The exe has unexpected bytes at the patch spot. Nothing was changed." }

# The backup is this exe as it is now (the original). A backup left from an older game version is
# replaced, so restoring it later never puts an outdated exe back.
$keep = $false
if (Test-Path -LiteralPath $backup) {
    $keep = (Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
}
if ($keep) {
    Write-Host "Backup already exists and matches this exe, keeping it: $backup"
} else {
    Copy-Item -LiteralPath $exe -Destination $backup -Force
    Write-Host "Backup saved: $backup"
}
for ($i = 0; $i -lt 4; $i++) { $bytes[$DisplacementOffset + $i] = $build.Lowered[$i] }
[System.IO.File]::WriteAllBytes($exe, $bytes)
Write-Host "Patched. Resolution Scaling can now go below 70% (set it in the add-on, then restart the game)." -ForegroundColor Green
if ($build.Name -eq "Steam") {
    Write-Host "If Steam verifies or updates the game, run this again."
} else {
    Write-Host "If Epic verifies or updates the game, run this again."
}
