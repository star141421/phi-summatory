# Build script for Windows / MinGW-w64 (g++ 13.2 or newer, AVX2-capable CPU).
# Usage:  .\build.ps1
$ErrorActionPreference = "Stop"
$CXX = if ($env:CXX) { $env:CXX } else { "g++" }
& $CXX -O3 -march=native -std=c++17 -fopenmp src/main.cpp -o phi.exe
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "built phi.exe"
Write-Host "test: echo N | .\phi.exe   (or .\phi.exe --rmod N)"
