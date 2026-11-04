# deploy_to_opi.ps1 - Upload runner live dengan buzzer & model weights ke Orange Pi
param(
    [string]$HostIP = "orangepizero.local",
    [string]$User = "b02",
    [string]$Password = "capstone"
)

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "DEPLOY RUNNER LIVE BUZZER & MODEL KE ORANGE PI ($User@$HostIP)" -ForegroundColor Cyan
Write-Host "Kredensial: User '$User' | Password '$Password'" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Pastikan askpass.exe tersedia untuk auto-password OpenSSH di Windows
$HelperDir = Join-Path $PSScriptRoot ".ssh_helper"
if (-not (Test-Path $HelperDir)) { New-Item -ItemType Directory -Path $HelperDir -Force | Out-Null }
$AskpassExe = Join-Path $HelperDir "askpass.exe"
if (-not (Test-Path $AskpassExe)) {
    $csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    if (-not (Test-Path $csc)) { $csc = "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe" }
    $csCode = "using System; class P { static void Main() { Console.WriteLine(`"$Password`"); } }"
    $csFile = Join-Path $HelperDir "askpass.cs"
    Set-Content -Path $csFile -Value $csCode
    & $csc /nologo /out:$AskpassExe $csFile | Out-Null
}

$env:SSH_ASKPASS = $AskpassExe
$env:SSH_ASKPASS_REQUIRE = "force"
$env:DISPLAY = "dummy:0"

# 1. Daftarkan SSH Key lokal laptop (agar koneksi selanjutnya tidak perlu password sama sekali)
$SshDir = "$env:USERPROFILE\.ssh"
if (-not (Test-Path $SshDir)) { New-Item -ItemType Directory -Path $SshDir -Force | Out-Null }
$KeyPath = Join-Path $SshDir "id_rsa"
$PubKeyPath = Join-Path $SshDir "id_rsa.pub"

if (-not (Test-Path $PubKeyPath) -and -not (Test-Path $KeyPath)) {
    Write-Host "[*] Membuat SSH Key lokal laptop..." -ForegroundColor Yellow
    & ssh-keygen -t rsa -N '""' -f $KeyPath -q
}

if (Test-Path $PubKeyPath) {
    Write-Host "[*] Mendaftarkan SSH Key ke Orange Pi ($User@$HostIP)..." -ForegroundColor Yellow
    $PubContent = (Get-Content $PubKeyPath -Raw).Trim()
    $null | ssh -o StrictHostKeyChecking=accept-new "$User@$HostIP" "mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && grep -qF '$PubContent' ~/.ssh/authorized_keys || echo '$PubContent' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
}

$RemoteDir = "~/fall_detector_project"

Write-Host "[*] Memastikan direktori remote tersedia ($RemoteDir)..." -ForegroundColor Yellow
$null | ssh -o StrictHostKeyChecking=accept-new "$User@$HostIP" "mkdir -p $RemoteDir"

Write-Host "[*] Mengirim file runner & buzzer..." -ForegroundColor Yellow
scp -o StrictHostKeyChecking=accept-new run_live_norm_buzzer.py test_buzzer_class.py run_live_norm.py run_live_legacy.py "$User@${HostIP}:${RemoteDir}/"

Write-Host "[*] Mengemas paket model AI & preprocessing (live_continuous.tar.gz)..." -ForegroundColor Yellow
if (-not (Test-Path "live_continuous.tar.gz")) {
    tar -czf live_continuous.tar.gz live_continuous
}

Write-Host "[*] Mengirim arsip model ke Orange Pi..." -ForegroundColor Yellow
scp -o StrictHostKeyChecking=accept-new live_continuous.tar.gz "$User@${HostIP}:${RemoteDir}/"

Write-Host "[*] Mengekstrak paket model di Orange Pi..." -ForegroundColor Yellow
$null | ssh -o StrictHostKeyChecking=accept-new "$User@$HostIP" "cd $RemoteDir && tar -xzf live_continuous.tar.gz"

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "DEPLOY BERHASIL KE ORANGE PI ($User@$HostIP)!" -ForegroundColor Green
Write-Host "Semua model AI & runner telah siap di Orange Pi!" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
