param(
    [string]$Bin = "D:\from_C_home\subshannon\v4\target\release\subshannon.exe",
    [string]$CorpusDir = "D:\from_C_home\subshannon\eval_corpus\calibration",
    [string]$Mode = "exact"
)
$ErrorActionPreference = "Stop"
$tmpDir = Join-Path $env:TEMP ("ss_bench_" + [Guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
try {
    $files = Get-ChildItem -Path $CorpusDir -File | Sort-Object Name
    $totOrig = 0L; $totPack = 0L; $passAll = $true
    foreach ($f in $files) {
        $out = Join-Path $tmpDir ($f.Name + ".sbn2")
        $pOut = & $Bin pack $f.FullName $out --mode $Mode 2>&1
        if ($LASTEXITCODE -ne 0) {
            Write-Host "FAIL PACK $($f.Name): $pOut"
            $passAll = $false; continue
        }
        $vOk = "SKIP"
        if ($Mode -eq "exact" -or $Mode -eq "progressive") {
            $vOut = & $Bin verify $f.FullName $out 2>&1
            if ($LASTEXITCODE -eq 0) { $vOk = "SHA256-OK" } else { $vOk = "FAIL"; $passAll = $false }
        }
        $orig = $f.Length
        $packed = (Get-Item $out).Length
        $totOrig += $orig; $totPack += $packed
        Write-Host ("{0,-22} | {1} | {2}" -f $f.Name, $vOk, ($pOut -join " "))
    }
    $totRatio = if ($totOrig -gt 0) { ($totPack / $totOrig) * 100.0 } else { 100.0 }
    Write-Host ("TOTAL ({0}): {1} -> {2} B ({3:N2}%) | ALL_PASS={4}" -f $Mode, $totOrig, $totPack, $totRatio, $passAll)
} finally {
    Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
