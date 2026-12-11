# subshannon

Rust で実装したコンテキストミキシング＋汎用前変換ベースのデータ圧縮ツール (CLI / GUI / ネットワーク転送クレート) です。
低帯域回線での転送サイズ削減を目的に検証・実装しました。圧縮パイプラインや前変換の実験コードとして参考になれば幸いです。

## コンセプト

- ファイル種別に応じた可逆前変換 (GZIP/PNG の preflate 再構成、BWT+MTF+RLE0、CSV 整数デルタ+ZigZag、F32 エントロピーゲート等) とコンテキストミキシングの組み合わせ
- 厳密可逆モード (`Exact`) に加え、許容誤差付き圧縮 (`Prob`, `Budget`) を同一パイプラインで切替可能
- ワークスペース構成: `subshannon-core`, `subshannon-net`, `subshannon-cli`, `subshannon-gui`, `subshannon-bench`

## 実測結果

評価コーパス (全11ファイル、生データ 828,110 B / 0次エントロピー H0 616,684 B / `zstd -19` 357,839 B / `brotli -11` 341,955 B) に対する結果:

| モード | 圧縮後サイズ | vs zstd -19 | 128kbps 転送時間 | 検証結果 |
|---|---:|---:|---:|---|
| Exact | 234,536 B | 65.54% | 16.17 s | 11/11 BLAKE3 完全一致 |
| Prob | 95,876 B | 26.79% | 8.19 s | 8/11 完全一致 + PNG 36.2 dB / WAV 40.1 dB / F32 56.8 dB |
| Budget | 74,831 B | 20.91% | 6.17 s | 8/11 完全一致 + PNG 36.2 dB / WAV 21.7 dB / F32 32.6 dB |

## ビルドとテスト

```powershell
cargo test --workspace
cargo build --release --workspace
```
