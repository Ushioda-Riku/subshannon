# subshannon

低帯域回線でのファイル転送サイズ削減を目的に試作・検証している Rust 製のデータ圧縮ツールです。
ファイル種別ごとの前変換とエントロピー符号化（厳密可逆 / 許容誤差付き近可逆 / 帯域予算モード）をまとめて試せる実験コードとして置いておきます。同じテーマに取り組む方の参考になれば幸いです。

## 最新版: `v4/` (SubShannon v4.0.0)

`v4/` は外部 Cargo クレート依存ゼロ（Pure Rust 2024 コア）で書き直した最新版です。

### コンセプト

- **対応フォーマット自動判定と専用前変換**: 音声 (`audio.rs`)、画像 (`image.rs`)、動画 (`video.rs`)、構造化データ (`structured.rs`)、テキスト・ログ (`textlog.rs`)、科学数値データ (`scientific.rs`)、実行ファイル (`executable.rs`)、アーカイブ (`archive.rs`) を自動判別して前変換を適用
- **エントロピー符号化と検証**: SA-IS BWT + コンテキストミキシング、レンジコーダ、rANS を純 Rust で実装し、SHA-256 による復元一致検証 (`verify`) を内蔵
- **動作モード**: `exact`（完全可逆）、`near-lossless`（誤差上限 `--tau` 指定）、`budget`（目標ビットレート `--bps` 指定）、`progressive`

### ビルド・テスト・実行 (`v4/`)

```powershell
cd v4
cargo test --release --lib
cargo build --release
.\target\release\subshannon.exe pack <input> <output.sbn2> --mode exact
.\target\release\subshannon.exe unpack <output.sbn2> <restored>
.\target\release\subshannon.exe verify <input> <output.sbn2>
```

Windows 11 x64 環境で `cargo test --release --lib`（7/7 pass）および `cargo build --release` を確認済みです（Linux 環境では `libzstd` / `libbrotli` / `liblzma` / `libz` の FFI バックエンドも自動で有効になります）。

## 初期ワークスペース版 (`crates/`)

ルート直下の `crates/`（`subshannon-core`, `subshannon-net`, `subshannon-cli`, `subshannon-gui`, `subshannon-bench`）は v4 以前の初期検証版です。

評価コーパス (全11ファイル、生データ 828,110 B / 0次エントロピー H0 616,684 B / `zstd -19` 357,839 B / `brotli -11` 341,955 B) に対する初期版の実測結果:

| モード | 圧縮後サイズ | vs zstd -19 | 128kbps 転送時間 | 検証結果 |
|---|---:|---:|---:|---|
| Exact | 234,536 B | 65.54% | 16.17 s | 11/11 BLAKE3 完全一致 |
| Prob | 95,876 B | 26.79% | 8.19 s | 8/11 完全一致 + PNG 36.2 dB / WAV 40.1 dB / F32 56.8 dB |
| Budget | 74,831 B | 20.91% | 6.17 s | 8/11 完全一致 + PNG 36.2 dB / WAV 21.7 dB / F32 32.6 dB |
