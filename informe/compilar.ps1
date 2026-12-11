# compilar.ps1 — compila la monografía con MiKTeX y copia el PDF a ../entrega/.
# Uso (desde la raíz del repo o desde informe/):  .\informe\compilar.ps1
# latexmk escribe avisos en stderr: en PowerShell 5.1 no deben cortar el script.
$ErrorActionPreference = 'Continue'
Push-Location $PSScriptRoot
try {
    latexmk -pdf main.tex
    if ($LASTEXITCODE -ne 0) { throw "latexmk terminó con código $LASTEXITCODE (ver build\main.log)" }
    $entrega = Join-Path $PSScriptRoot '..\entrega'
    New-Item -ItemType Directory -Force $entrega | Out-Null
    Copy-Item 'build\main.pdf' (Join-Path $entrega 'Monografia_MAML.pdf') -Force
    Write-Output "PDF copiado a entrega\Monografia_MAML.pdf"
} finally {
    Pop-Location
}
