[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet("compress", "decompress")]
    [string]$Action = "compress",
    [ValidateSet("exact", "lossy", "progressive")]
    [string]$Mode = "exact",
    [long]$SplitSizeBytes = 45000000,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Targets = @()
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$RootDir = Split-Path -Parent $PSScriptRoot
$InputDir = Join-Path $RootDir "input"
$OutputDir = Join-Path $RootDir "output"
$RestoredDir = Join-Path $RootDir "restored"

foreach ($d in @($InputDir, $OutputDir, $RestoredDir)) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
}

function Resolve-Tool {
    param([string]$Name, [string[]]$Fallbacks)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($fb in $Fallbacks) {
        if (Test-Path $fb) { return $fb }
    }
    return $null
}

$SubShannonExe = Resolve-Tool "subshannon.exe" @(
    (Join-Path $RootDir "bin\subshannon.exe"),
    "D:\from_C_home\subshannon\v4\target\release\subshannon.exe",
    "C:\Users\moomo\subshannon\v4\target\release\subshannon.exe"
)
$FfmpegExe = Resolve-Tool "ffmpeg.exe" @(
    "C:\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe"
)

if (-not $SubShannonExe) {
    Write-Host "[ERROR] subshannon.exe が見つかりません。" -ForegroundColor Red
    Write-Host "期待パス: C:\Users\moomo\subshannon\v4\target\release\subshannon.exe"
    exit 1
}

function Format-Bytes {
    param([long]$Bytes)
    if ($Bytes -ge 1GB) { return "{0:N2} GB" -f ($Bytes / 1GB) }
    if ($Bytes -ge 1MB) { return "{0:N2} MB" -f ($Bytes / 1MB) }
    if ($Bytes -ge 1KB) { return "{0:N1} KB" -f ($Bytes / 1KB) }
    return "$Bytes B"
}

function Invoke-SubShannonPack {
    param(
        [string]$InPath,
        [string]$OutPath,
        [string]$PackMode = "exact",
        [int]$Tau = 4,
        [int]$Bps = 64000
    )
    $argsList = @("pack", $InPath, $OutPath, "--mode", $PackMode)
    if ($PackMode -eq "near-lossless") {
        $argsList += @("--tau", "$Tau")
    } elseif ($PackMode -eq "budget") {
        $argsList += @("--bps", "$Bps")
    }
    $out = & $SubShannonExe @argsList 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "subshannon pack failed (exit=$LASTEXITCODE): $($out -join "`n")"
    }
    return ($out -join "`n")
}

function Invoke-SubShannonVerify {
    param([string]$OrigPath, [string]$PackedPath)
    $out = & $SubShannonExe "verify" $OrigPath $PackedPath 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "subshannon verify failed (exit=$LASTEXITCODE): $($out -join "`n")"
    }
    return ($out -join "`n")
}

function Invoke-SubShannonUnpack {
    param([string]$InPath, [string]$OutPath)
    $out = & $SubShannonExe "unpack" $InPath $OutPath 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "subshannon unpack failed (exit=$LASTEXITCODE): $($out -join "`n")"
    }
    return ($out -join "`n")
}

function Split-FileIfNeeded {
    param(
        [string]$SourcePath,
        [string]$BaseOutputPath,
        [long]$ChunkSize
    )
    $srcInfo = Get-Item -LiteralPath $SourcePath
    $totalSize = $srcInfo.Length

    if (Test-Path -LiteralPath $BaseOutputPath) {
        Remove-Item -LiteralPath $BaseOutputPath -Force
    }
    $parentDir = Split-Path -Parent $BaseOutputPath
    $baseName = Split-Path -Leaf $BaseOutputPath
    Get-ChildItem -LiteralPath $parentDir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name.StartsWith("$baseName.part") } |
        Remove-Item -Force

    if ($totalSize -le $ChunkSize) {
        Move-Item -LiteralPath $SourcePath -Destination $BaseOutputPath -Force
        return @($BaseOutputPath)
    }

    $parts = @()
    $bufSize = 4 * 1024 * 1024
    $buf = New-Object byte[] $bufSize
    $inStream = [System.IO.File]::OpenRead($SourcePath)
    try {
        $partIdx = 1
        $remainingTotal = $totalSize
        while ($remainingTotal -gt 0) {
            $partPath = "{0}.part{1:D3}" -f $BaseOutputPath, $partIdx
            $toWrite = [Math]::Min($ChunkSize, $remainingTotal)
            $outStream = [System.IO.File]::Create($partPath)
            try {
                $written = [long]0
                while ($written -lt $toWrite) {
                    $ask = [int][Math]::Min([long]$bufSize, $toWrite - $written)
                    $readN = $inStream.Read($buf, 0, $ask)
                    if ($readN -le 0) { break }
                    $outStream.Write($buf, 0, $readN)
                    $written += $readN
                }
            } finally {
                $outStream.Close()
            }
            $parts += $partPath
            $remainingTotal -= $toWrite
            $partIdx++
        }
    } finally {
        $inStream.Close()
    }
    Remove-Item -LiteralPath $SourcePath -Force
    return $parts
}

function Join-PartsToFile {
    param(
        [System.IO.FileInfo[]]$PartFiles,
        [string]$DestPath
    )
    $buf = New-Object byte[] (4 * 1024 * 1024)
    $outStream = [System.IO.File]::Create($DestPath)
    try {
        foreach ($pf in $PartFiles) {
            $inStream = [System.IO.File]::OpenRead($pf.FullName)
            try {
                while ($true) {
                    $n = $inStream.Read($buf, 0, $buf.Length)
                    if ($n -le 0) { break }
                    $outStream.Write($buf, 0, $n)
                }
            } finally {
                $inStream.Close()
            }
        }
    } finally {
        $outStream.Close()
    }
}

$VideoExts = @(".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".wmv")
$NearLosslessExts = @(".y4m", ".ppm", ".bmp", ".wav")
$BudgetAudioExts = @(".mp3")
$BudgetTensorExts = @(".f32", ".npy")

function Compress-All {
    $items = @()
    if ($Targets -and $Targets.Count -gt 0) {
        foreach ($t in $Targets) {
            if (Test-Path -LiteralPath $t) {
                $items += Get-Item -LiteralPath $t
            }
        }
    } else {
        $items = @(Get-ChildItem -LiteralPath $InputDir)
    }

    $modeLabel = if ($Mode -eq "lossy") {
        "非可逆・軽量圧縮 (VFR 10-bit HEVC + Speech Opus / Pure-Rust Wavelet / Budget)"
    } elseif ($Mode -eq "progressive") {
        "ハイブリッド圧縮 (軽量ベース + 完全差分 / SHA-256保証)"
    } else {
        "完全可逆 (Exact / SHA-256保証)"
    }
    Write-Host "SubShannon v4 Auto Compressor (45 MB 自動分割 / 全ファイル対応)" -ForegroundColor Cyan
    Write-Host "モード  : $modeLabel" -ForegroundColor Green
    Write-Host "入力元  : $(if ($Targets.Count -gt 0) { 'ドロップ指定' } else { $InputDir })"
    Write-Host "出力先  : $OutputDir"
    Write-Host "分割単位: $(Format-Bytes $SplitSizeBytes) ($SplitSizeBytes B)"
    Write-Host ""

    if ($items.Count -eq 0) {
        Write-Host "圧縮対象が見つかりません。" -ForegroundColor Yellow
        Write-Host "次のフォルダにファイルまたはフォルダを入れて再実行してください:"
        Write-Host "  $InputDir"
        return
    }

    $okCount = 0
    $failCount = 0

    foreach ($item in $items) {
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("sbn_auto_" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

        try {
            $sourceFile = $null
            $logicalName = $item.Name
            $origBytes = [long]0
            $packMode = "exact"
            $doVerify = $true

            if ($item.PSIsContainer) {
                Write-Host "処理中 (フォルダ): $($item.Name)" -ForegroundColor White
                $logicalName = "$($item.Name).folder.zip"
                $tmpZip = Join-Path $tmpRoot $logicalName
                [System.IO.Compression.ZipFile]::CreateFromDirectory(
                    $item.FullName,
                    $tmpZip,
                    [System.IO.Compression.CompressionLevel]::NoCompression,
                    $false
                )
                $sourceFile = $tmpZip
                $origBytes = (Get-Item -LiteralPath $tmpZip).Length
            } else {
                Write-Host "処理中: $($item.Name) ($(Format-Bytes $item.Length))" -ForegroundColor White
                $sourceFile = $item.FullName
                $origBytes = $item.Length
                $ext = $item.Extension.ToLowerInvariant()

                if ($Mode -eq "progressive") {
                    $packMode = "progressive"
                    $doVerify = $true
                } elseif ($Mode -eq "lossy") {
                    if ($NearLosslessExts -contains $ext) {
                        $packMode = "near-lossless"
                        $doVerify = $false
                    } elseif ($BudgetAudioExts -contains $ext) {
                        $packMode = "budget"
                        $doVerify = $false
                    } elseif ($BudgetTensorExts -contains $ext) {
                        $packMode = "budget"
                        $doVerify = $false
                    } elseif ($VideoExts -contains $ext) {
                        if ($FfmpegExe) {
                            $stem = [System.IO.Path]::GetFileNameWithoutExtension($item.Name)
                            $reencPath = Join-Path $tmpRoot "${stem}_hevc.mp4"
                            Write-Host "  VFR 10-bit HEVC + 音声特化Opus 軽量変換中..."
                            & $FfmpegExe -hide_banner -y -v error -i $item.FullName -map 0:v:0 -map "0:a:0?" -vf "mpdecimate=hi=768:lo=320:frac=0.33:max=60" -fps_mode vfr -video_track_timescale 90000 -force_key_frames "expr:gte(t,n_forced*10)" -c:v libx265 -pix_fmt yuv420p10le -preset medium -crf 30 -tag:v hvc1 -x265-params "log-level=error:sao=0:strong-intra-smoothing=0:aq-mode=3:rdoq-level=2:psy-rdoq=1.0:bframes=8:ref=5:keyint=300:min-keyint=15:scenecut=40:early-skip=1:limit-refs=3:limit-tu=4:rc-lookahead=40" -af "highpass=f=80,lowpass=f=7500,aresample=async=1:first_pts=0" -c:a libopus -ac 1 -ar 48000 -b:a 20k -vbr on -application voip -cutoff 8000 -compression_level 10 -movflags +faststart $reencPath
                            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $reencPath)) {
                                $reencLen = (Get-Item -LiteralPath $reencPath).Length
                                if ($reencLen -lt $origBytes) {
                                    $sourceFile = $reencPath
                                    $logicalName = "${stem}.mp4"
                                    Write-Host ("  動画軽量化: {0} -> {1} ({2:N1}%)" -f (Format-Bytes $origBytes), (Format-Bytes $reencLen), (($reencLen / $origBytes) * 100.0)) -ForegroundColor Yellow
                                } else {
                                    Write-Host "  再エンコードでサイズ縮小しなかったため元ファイルを使用します。"
                                }
                            } else {
                                Write-Host "  [警告] HEVC変換に失敗したため元ファイルで圧縮します。" -ForegroundColor Yellow
                            }
                        } else {
                            Write-Host "  [警告] ffmpeg が見つからないため元ファイルで圧縮します。" -ForegroundColor Yellow
                        }
                    }
                }
            }

            $tmpSbn2 = Join-Path $tmpRoot "$logicalName.sbn2"
            $packLog = Invoke-SubShannonPack -InPath $sourceFile -OutPath $tmpSbn2 -PackMode $packMode -Tau 4 -Bps 64000
            Write-Host "  $packLog"
            if ($doVerify) {
                $verLog = Invoke-SubShannonVerify -OrigPath $sourceFile -PackedPath $tmpSbn2
                Write-Host "  $verLog" -ForegroundColor Green
            }

            $packedSize = (Get-Item -LiteralPath $tmpSbn2).Length
            $baseOut = Join-Path $OutputDir "$logicalName.sbn2"
            $outParts = @(Split-FileIfNeeded -SourcePath $tmpSbn2 -BaseOutputPath $baseOut -ChunkSize $SplitSizeBytes)

            $ratio = if ($origBytes -gt 0) { ($packedSize / $origBytes) * 100.0 } else { 100.0 }
            if ($outParts.Count -gt 1) {
                Write-Host ("  完了: {0} -> {1} ({2:N2}%) | {3} 分割 | {4:N2}s" -f (Format-Bytes $origBytes), (Format-Bytes $packedSize), $ratio, $outParts.Count, $sw.Elapsed.TotalSeconds) -ForegroundColor Cyan
                Write-Host "  出力: $(Split-Path -Leaf $outParts[0]) ～ $(Split-Path -Leaf $outParts[-1])"
            } else {
                Write-Host ("  完了: {0} -> {1} ({2:N2}%) | {3:N2}s" -f (Format-Bytes $origBytes), (Format-Bytes $packedSize), $ratio, $sw.Elapsed.TotalSeconds) -ForegroundColor Cyan
                Write-Host "  出力: $($outParts[0])"
            }
            $okCount++
        } catch {
            Write-Host "  [失敗] $($_.Exception.Message)" -ForegroundColor Red
            $failCount++
        } finally {
            if (Test-Path $tmpRoot) {
                Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        Write-Host ""
    }

    Write-Host "処理完了: 成功 $okCount 件 / 失敗 $failCount 件" -ForegroundColor Cyan
}

function Decompress-All {
    $rawFiles = @()
    if ($Targets -and $Targets.Count -gt 0) {
        foreach ($t in $Targets) {
            if (Test-Path -LiteralPath $t -PathType Leaf) {
                $rawFiles += Get-Item -LiteralPath $t
            } elseif (Test-Path -LiteralPath $t -PathType Container) {
                $rawFiles += Get-ChildItem -LiteralPath $t -File
            }
        }
    } else {
        $rawFiles = @(Get-ChildItem -LiteralPath $OutputDir -File)
    }

    Write-Host "SubShannon v4 Auto Decompressor (自動結合・復元)" -ForegroundColor Cyan
    Write-Host "入力元: $(if ($Targets.Count -gt 0) { 'ドロップ指定' } else { $OutputDir })"
    Write-Host "出力先: $RestoredDir"
    Write-Host ""

    $jobs = [ordered]@{}
    foreach ($f in $rawFiles) {
        if ($f.Name -match "^(.+\.sbn2)\.part(\d+)$") {
            $baseFileName = $Matches[1]
            $key = Join-Path $f.DirectoryName $baseFileName
            if (-not $jobs.Contains($key)) {
                $jobs[$key] = @{ Type = "split"; Dir = $f.DirectoryName; BaseName = $baseFileName }
            }
        } elseif ($f.Name -like "*.sbn2") {
            $key = $f.FullName
            if (-not $jobs.Contains($key)) {
                $jobs[$key] = @{ Type = "single"; File = $f }
            }
        }
    }

    if ($jobs.Count -eq 0) {
        Write-Host "解凍対象の .sbn2 / .sbn2.part* が見つかりません。" -ForegroundColor Yellow
        return
    }

    $okCount = 0
    $failCount = 0

    foreach ($entry in $jobs.GetEnumerator()) {
        $job = $entry.Value
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("sbn_dec_" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

        try {
            $sbn2Path = $null
            $sbn2BaseName = $null

            if ($job.Type -eq "single") {
                $sbn2Path = $job.File.FullName
                $sbn2BaseName = $job.File.Name
                Write-Host "復元中: $sbn2BaseName" -ForegroundColor White
            } else {
                $sbn2BaseName = $job.BaseName
                $escaped = [regex]::Escape($sbn2BaseName)
                $parts = @(Get-ChildItem -LiteralPath $job.Dir -File |
                    Where-Object { $_.Name -match "^$escaped\.part(\d+)$" } |
                    Sort-Object { [int]([regex]::Match($_.Name, "\.part(\d+)$").Groups[1].Value) })

                if ($parts.Count -eq 0) {
                    throw "分割パートが見つかりません: $sbn2BaseName"
                }

                for ($i = 0; $i -lt $parts.Count; $i++) {
                    $num = [int]([regex]::Match($parts[$i].Name, "\.part(\d+)$").Groups[1].Value)
                    if ($num -ne ($i + 1)) {
                        throw "パート番号が欠番しています (期待: part{0:D3}, 実際: {1})" -f ($i + 1), $parts[$i].Name
                    }
                }

                Write-Host "復元中: $sbn2BaseName ($($parts.Count) パート結合)" -ForegroundColor White
                $sbn2Path = Join-Path $tmpRoot $sbn2BaseName
                Join-PartsToFile -PartFiles $parts -DestPath $sbn2Path
            }

            $origName = $sbn2BaseName.Substring(0, $sbn2BaseName.Length - 5)
            if ($origName.EndsWith(".folder.zip")) {
                $folderName = $origName.Substring(0, $origName.Length - 11)
                $tmpZip = Join-Path $tmpRoot $origName
                $uLog = Invoke-SubShannonUnpack -InPath $sbn2Path -OutPath $tmpZip
                Write-Host "  $uLog"
                $destDir = Join-Path $RestoredDir $folderName
                if (Test-Path -LiteralPath $destDir) {
                    Remove-Item -LiteralPath $destDir -Recurse -Force
                }
                [System.IO.Compression.ZipFile]::ExtractToDirectory($tmpZip, $destDir)
                Write-Host ("  完了 (フォルダ復元): {0} ({1:N2}s)" -f $destDir, $sw.Elapsed.TotalSeconds) -ForegroundColor Cyan
            } else {
                $destPath = Join-Path $RestoredDir $origName
                $uLog = Invoke-SubShannonUnpack -InPath $sbn2Path -OutPath $destPath
                Write-Host "  $uLog"
                $restoredLen = (Get-Item -LiteralPath $destPath).Length
                Write-Host ("  完了: {0} ({1}, {2:N2}s)" -f $destPath, (Format-Bytes $restoredLen), $sw.Elapsed.TotalSeconds) -ForegroundColor Cyan
            }
            $okCount++
        } catch {
            Write-Host "  [失敗] $($_.Exception.Message)" -ForegroundColor Red
            $failCount++
        } finally {
            if (Test-Path $tmpRoot) {
                Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        Write-Host ""
    }

    Write-Host "復元完了: 成功 $okCount 件 / 失敗 $failCount 件" -ForegroundColor Cyan
}

if ($Action -eq "compress") {
    Compress-All
} else {
    Decompress-All
}
