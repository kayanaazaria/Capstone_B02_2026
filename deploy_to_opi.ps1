# deploy_to_opi.ps1 - Satu perintah untuk upload semua file ke Orange Pi
param(
    [string]$HostIP = "192.168.100.198",
    [string]$User = "b02"
)

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "DEPLOY KODE KE ORANGE PI ($User@$HostIP)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$RemoteDir = "~/fall_detector_project"

Write-Host "[*] Membuat direktori remote..." -ForegroundColor Yellow
ssh "$User@$HostIP" "mkdir -p $RemoteDir"

Write-Host "[*] Mengirim file script & CSV..." -ForegroundColor Yellow
scp run_live_esp.py "$User@${HostIP}:${RemoteDir}/"
scp run_replay_file.py "$User@${HostIP}:${RemoteDir}/"
scp realtime_record_20261009_155342.csv "$User@${HostIP}:${RemoteDir}/"

Write-Host "[*] Mengirim folder live_continuous/ (termasuk model weights)..." -ForegroundColor Yellow
scp -r live_continuous "$User@${HostIP}:${RemoteDir}/"

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "DEPLOY BERHASIL SELESAI!" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
