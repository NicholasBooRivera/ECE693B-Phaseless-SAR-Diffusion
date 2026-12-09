# fetch_runs.ps1 -- copy finished (or in-progress) runs back from the instance for evaluation and figures.
#
#   .\fetch_runs.ps1 -Ip 149.165.x.x -Run ddpm_bpj            # one run
#   .\fetch_runs.ps1 -Ip 149.165.x.x -Run ddpm_bpj,ddpm_envj  # several
# Copies into runs/<run>_cloud/ so a cloud run never overwrites a local run of the same name.
param(
    [Parameter(Mandatory = $true)][string]$Ip,
    [Parameter(Mandatory = $true)][string[]]$Run,
    [string]$User = "exouser",
    [string]$Key = "$HOME\.ssh\jetstream_ed25519"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force runs | Out-Null
foreach ($r in ($Run -split ",")) {   # -File passes "a,b" as one string
    $local = "runs\${r}_cloud"
    New-Item -ItemType Directory -Force $local | Out-Null
    scp -i $Key -r "${User}@${Ip}:~/p452/runs/$r/*" $local
    Write-Host "fetched $r -> $local"
}
