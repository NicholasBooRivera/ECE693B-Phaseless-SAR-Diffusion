# upload_to_cloud.ps1 -- copy code + cache (not the 2.7 GB raw shards) to the Jetstream2 instance.
#
#   .\upload_to_cloud.ps1 -Ip 149.165.x.x               # first time: code + cache_v3 (~1.2 GB)
#   .\upload_to_cloud.ps1 -Ip 149.165.x.x -CodeOnly     # after editing code
#
# Then on the instance (first time only):  bash ~/p452/cloud_setup.sh /media/volume/<volume-name>
param(
    [Parameter(Mandatory = $true)][string]$Ip,
    [string]$User = "exouser",
    [string]$Key = "$HOME\.ssh\jetstream_ed25519",
    [switch]$CodeOnly,
    [string]$Data = "v3"            # which cache_<data>/ to send (scripts default to v3)
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$dest = "${User}@${Ip}"
$opts = @("-i", $Key, "-o", "StrictHostKeyChecking=accept-new")

ssh @opts $dest "mkdir -p ~/p452"
$code = @(Get-ChildItem *.py, *.sh, requirements.txt | ForEach-Object { $_.Name })
scp @opts $code "${dest}:~/p452/"
if (-not $CodeOnly) {
    scp @opts -r "cache_$Data" "${dest}:~/p452/"
}
Write-Host "Uploaded to ${dest}:~/p452 ($($code.Count) code files$(if (-not $CodeOnly) {" + cache_$Data/"}))"
