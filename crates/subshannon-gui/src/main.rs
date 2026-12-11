#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontFamily, FontId, Margin, Pos2, Rect, Sense, Stroke,
    TextStyle, Visuals,
};
use std::fs;
use std::path::Path;
use subshannon_core::{
    compress, compute_metrics, compute_quality_db, decompress, verify, CodecMode, CompressConfig,
    CompressStats, VerificationStatus,
};

struct Palette;
impl Palette {
    const BG_BASE: Color32 = Color32::from_rgb(0x1C, 0x1C, 0x1C);
    const BG_SIDEBAR: Color32 = Color32::from_rgb(0x20, 0x20, 0x20);
    const BG_CARD: Color32 = Color32::from_rgb(0x27, 0x27, 0x27);
    const BG_ELEVATED: Color32 = Color32::from_rgb(0x30, 0x30, 0x30);
    const BORDER: Color32 = Color32::from_rgb(0x38, 0x38, 0x38);
    const TEXT: Color32 = Color32::from_rgb(0xF3, 0xF3, 0xF3);
    const MUTED: Color32 = Color32::from_rgb(0x9E, 0x9E, 0x9E);
    const ACCENT: Color32 = Color32::from_rgb(0x60, 0xCD, 0xFF);
    const SAFE: Color32 = Color32::from_rgb(0x4C, 0xC3, 0x8A);
    const WARN: Color32 = Color32::from_rgb(0xE5, 0xB8, 0x4B);
    const DANGER: Color32 = Color32::from_rgb(0xE5, 0x6B, 0x6F);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Pack,
    Unpack,
    Proxy,
    Verify,
    Benchmark,
}

struct BenchEntry {
    file: String,
    raw: usize,
    h0: usize,
    zstd19: usize,
    sbs: usize,
    exact: bool,
    qdb: Option<f64>,
}

struct SubShannonApp {
    tab: Tab,
    // Pack state
    pack_in: String,
    pack_out: String,
    mode: CodecMode,
    budget_kb: u32,
    pack_stats: Option<CompressStats>,
    pack_zstd_bytes: Option<usize>,
    pack_modality: String,
    // Unpack state
    unpack_in: String,
    unpack_out: String,
    unpack_verify: Option<VerificationStatus>,
    unpack_hash: String,
    unpack_bytes: usize,
    // Proxy state
    proxy_addr: String,
    proxy_url: String,
    proxy_out: String,
    // Verify state
    verify_orig: String,
    verify_rec: String,
    verify_summary: String,
    verify_exact: Option<bool>,
    // Benchmark state
    bench_dir: String,
    bench_rows: Vec<BenchEntry>,
    // Global status
    status: String,
    total_saved_bytes: u64,
}

impl Default for SubShannonApp {
    fn default() -> Self {
        Self {
            tab: Tab::Pack,
            pack_in: String::new(),
            pack_out: String::new(),
            mode: CodecMode::ProbabilisticSubShannon,
            budget_kb: 64,
            pack_stats: None,
            pack_zstd_bytes: None,
            pack_modality: "None".to_string(),
            unpack_in: String::new(),
            unpack_out: String::new(),
            unpack_verify: None,
            unpack_hash: String::new(),
            unpack_bytes: 0,
            proxy_addr: "127.0.0.1:9090".to_string(),
            proxy_url: String::new(),
            proxy_out: String::new(),
            verify_orig: String::new(),
            verify_rec: String::new(),
            verify_summary: String::new(),
            verify_exact: None,
            bench_dir: "./eval_corpus/evaluation".to_string(),
            bench_rows: Vec::new(),
            status: "Ready".to_string(),
            total_saved_bytes: 0,
        }
    }
}

fn format_bytes(b: usize) -> String {
    if b >= 1_048_576 {
        format!("{:.2} MB", b as f64 / 1_048_576.0)
    } else if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{} B", b)
    }
}

fn detect_modality(data: &[u8]) -> &'static str {
    if data.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]) {
        "Image / PNG"
    } else if data.starts_with(&[0x1F, 0x8B, 0x08]) {
        "Container / GZIP"
    } else if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        "Audio / WAV PCM"
    } else if data.starts_with(b"{") {
        "Structured / NDJSON"
    } else if std::str::from_utf8(&data[..data.len().min(4096)]).is_ok() {
        "Text / Source"
    } else {
        "Binary / Tensor"
    }
}

fn apply_win11_dark(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.window_fill = Palette::BG_BASE;
    visuals.panel_fill = Palette::BG_BASE;
    visuals.faint_bg_color = Palette::BG_CARD;
    visuals.extreme_bg_color = Color32::from_rgb(0x14, 0x14, 0x14);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0x60, 0xCD, 0xFF, 0x38);
    visuals.selection.stroke = Stroke::new(1.0_f32, Palette::ACCENT);
    visuals.widgets.noninteractive.bg_fill = Palette::BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);
    visuals.widgets.inactive.bg_fill = Palette::BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x38, 0x38, 0x38);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Palette::ACCENT);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(10.0, 8.0);
    style.spacing.window_margin = Margin::same(14);
    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(18.0, FontFamily::Proportional),
    );
    style
        .text_styles
        .insert(TextStyle::Body, FontId::new(13.5, FontFamily::Proportional));
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(12.5, FontFamily::Monospace),
    );
    ctx.set_style(style);
}

fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Palette::BG_CARD)
        .stroke(Stroke::new(1.0_f32, Palette::BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(12))
}

fn draw_comparison_bars(ui: &mut egui::Ui, raw: usize, h0: usize, h1: usize, zstd19: usize, sbs: usize) {
    let rows = [
        ("Raw", raw, Color32::from_rgb(0x5A, 0x5A, 0x5A)),
        ("H0 Limit", h0, Color32::from_rgb(0x6E, 0x85, 0xB7)),
        ("H1 Limit", h1, Color32::from_rgb(0x88, 0x78, 0xC3)),
        ("Zstd 19", zstd19, Palette::WARN),
        ("SubShannon", sbs, Palette::ACCENT),
    ];
    let max_val = raw.max(1) as f32;
    let label_w = 88.0;
    let val_w = 128.0;
    let row_h = 22.0;
    let total_h = row_h * rows.len() as f32 + 6.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), total_h), Sense::hover());
    let p = ui.painter();
    let bar_left = rect.left() + label_w;
    let bar_w = (rect.width() - label_w - val_w).max(40.0);

    for (i, (label, bytes, color)) in rows.iter().enumerate() {
        let y = rect.top() + i as f32 * row_h;
        let ratio = (*bytes as f32 / max_val).clamp(0.0, 1.0);
        p.text(
            Pos2::new(rect.left(), y + 10.0),
            Align2::LEFT_CENTER,
            *label,
            FontId::proportional(12.5),
            Palette::MUTED,
        );
        let track = Rect::from_min_size(Pos2::new(bar_left, y + 4.0), egui::vec2(bar_w, 12.0));
        p.rect_filled(track, CornerRadius::same(3), Color32::from_rgb(0x1E, 0x1E, 0x1E));
        let fill = Rect::from_min_size(track.min, egui::vec2((bar_w * ratio).max(2.0), 12.0));
        p.rect_filled(fill, CornerRadius::same(3), *color);
        let vs = format!("{}  {:>5.1}%", format_bytes(*bytes), ratio * 100.0);
        p.text(
            Pos2::new(rect.right(), y + 10.0),
            Align2::RIGHT_CENTER,
            vs,
            FontId::monospace(12.0),
            Palette::TEXT,
        );
    }
}

impl SubShannonApp {
    fn handle_dnd(&mut self, ctx: &egui::Context) {
        let dropped: Vec<String> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.as_ref().map(|p| p.display().to_string()))
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        let first = dropped[0].clone();
        if first.ends_with(".sbs") {
            self.tab = Tab::Unpack;
            self.unpack_in = first.clone();
            self.unpack_out = format!("{}.restored", first);
            self.status = "Loaded .sbs container".to_string();
        } else if self.tab == Tab::Verify {
            if self.verify_orig.is_empty() {
                self.verify_orig = first;
            } else {
                self.verify_rec = first;
            }
        } else {
            self.tab = Tab::Pack;
            self.pack_in = first.clone();
            self.pack_out = format!("{}.sbs", first);
            if let Ok(raw) = fs::read(&first) {
                self.pack_modality = detect_modality(&raw).to_string();
                self.status = format!("Loaded {} ({})", Path::new(&first).file_name().unwrap_or_default().to_string_lossy(), format_bytes(raw.len()));
            }
        }
    }

    fn ui_pack(&mut self, ui: &mut egui::Ui) {
        ui.heading("Pack");
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Input");
                ui.text_edit_singleline(&mut self.pack_in);
            });
            ui.horizontal(|ui| {
                ui.label("Output");
                ui.text_edit_singleline(&mut self.pack_out);
            });
            ui.horizontal(|ui| {
                ui.label("Modality");
                ui.monospace(&self.pack_modality);
            });
            ui.horizontal(|ui| {
                ui.label("Mode");
                ui.selectable_value(&mut self.mode, CodecMode::ExactCm, "Exact");
                ui.selectable_value(&mut self.mode, CodecMode::ProbabilisticSubShannon, "Probabilistic");
                ui.selectable_value(&mut self.mode, CodecMode::BudgetLossy, "Budget");
            });
            if self.mode != CodecMode::ExactCm {
                ui.horizontal(|ui| {
                    ui.label("Budget");
                    ui.add(egui::Slider::new(&mut self.budget_kb, 4..=4096).logarithmic(true).text("KB"));
                });
            }
            ui.horizontal(|ui| {
                if ui.button("Pack").clicked() {
                    match fs::read(&self.pack_in) {
                        Ok(raw) => {
                            self.pack_modality = detect_modality(&raw).to_string();
                            let zs = zstd::bulk::compress(&raw, 19).map(|v| v.len()).unwrap_or(raw.len());
                            let cfg = CompressConfig {
                                mode: self.mode,
                                max_budget_bytes: if self.mode == CodecMode::BudgetLossy {
                                    Some((self.budget_kb as usize) * 1024)
                                } else {
                                    None
                                },
                                allow_lossy_tail: self.mode == CodecMode::BudgetLossy,
                            };
                            let (wire, stats) = compress(&raw, &cfg);
                            if self.pack_out.is_empty() {
                                self.pack_out = format!("{}.sbs", self.pack_in);
                            }
                            match fs::write(&self.pack_out, &wire) {
                                Ok(_) => {
                                    self.total_saved_bytes += stats.raw_bytes.saturating_sub(stats.wire_bytes) as u64;
                                    self.status = format!(
                                        "Packed {} -> {}",
                                        format_bytes(stats.raw_bytes),
                                        format_bytes(stats.wire_bytes)
                                    );
                                    self.pack_zstd_bytes = Some(zs);
                                    self.pack_stats = Some(stats);
                                }
                                Err(e) => self.status = format!("Write error: {}", e),
                            }
                        }
                        Err(e) => self.status = format!("Read error: {}", e),
                    }
                }
                if ui.button("Copy CLI").clicked() {
                    let mstr = match self.mode {
                        CodecMode::ExactCm => "exact",
                        CodecMode::ProbabilisticSubShannon => "prob",
                        CodecMode::BudgetLossy => "budget",
                    };
                    let cmd = format!(
                        "subshannon pack \"{}\" \"{}\" --mode {}",
                        self.pack_in, self.pack_out, mstr
                    );
                    ui.ctx().copy_text(cmd);
                    self.status = "CLI command copied".to_string();
                }
            });
        });

        if let Some(st) = &self.pack_stats {
            ui.add_space(8.0);
            card_frame().show(ui, |ui| {
                ui.label("Telemetry");
                draw_comparison_bars(
                    ui,
                    st.raw_bytes,
                    st.h0_bytes.round() as usize,
                    st.h1_bytes.round() as usize,
                    self.pack_zstd_bytes.unwrap_or(st.raw_bytes),
                    st.wire_bytes,
                );
                ui.monospace(format!(
                    "BLAKE3 {}  |  vs H0 {:.1}%  |  128kbps {:.2}s",
                    &st.blake3_hex[..16],
                    st.ratio_vs_h0 * 100.0,
                    st.wire_bytes as f64 / 16_000.0
                ));
            });
        }
    }

    fn ui_unpack(&mut self, ui: &mut egui::Ui) {
        ui.heading("Unpack");
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Container");
                ui.text_edit_singleline(&mut self.unpack_in);
            });
            ui.horizontal(|ui| {
                ui.label("Output");
                ui.text_edit_singleline(&mut self.unpack_out);
            });
            if ui.button("Unpack").clicked() {
                match fs::read(&self.unpack_in) {
                    Ok(wire) => match decompress(&wire) {
                        Ok(res) => {
                            if self.unpack_out.is_empty() {
                                self.unpack_out = format!("{}.restored", self.unpack_in);
                            }
                            match fs::write(&self.unpack_out, &res.data) {
                                Ok(_) => {
                                    self.unpack_bytes = res.data.len();
                                    self.unpack_hash = res.actual_blake3.clone();
                                    self.unpack_verify = Some(res.verification.clone());
                                    self.status = format!("Unpacked {}", format_bytes(res.data.len()));
                                }
                                Err(e) => self.status = format!("Write error: {}", e),
                            }
                        }
                        Err(e) => self.status = format!("Decode error: {}", e),
                    },
                    Err(e) => self.status = format!("Read error: {}", e),
                }
            }
        });

        if let Some(v) = &self.unpack_verify {
            ui.add_space(8.0);
            let (col, txt) = match v {
                VerificationStatus::VerifiedExact => (Palette::SAFE, "BLAKE3 Verified Exact"),
                VerificationStatus::LossyApproximate => (Palette::WARN, "Lossy Progressive Base"),
                VerificationStatus::HashMismatch => (Palette::DANGER, "BLAKE3 Mismatch"),
            };
            card_frame().show(ui, |ui| {
                ui.colored_label(col, txt);
                ui.monospace(format!("Output {}  |  BLAKE3 {}", format_bytes(self.unpack_bytes), &self.unpack_hash[..24.min(self.unpack_hash.len())]));
            });
        }
    }

    fn ui_proxy(&mut self, ui: &mut egui::Ui) {
        ui.heading("Proxy Fetch");
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Proxy");
                ui.text_edit_singleline(&mut self.proxy_addr);
            });
            ui.horizontal(|ui| {
                ui.label("Target URI");
                ui.text_edit_singleline(&mut self.proxy_url);
            });
            ui.horizontal(|ui| {
                ui.label("Output");
                ui.text_edit_singleline(&mut self.proxy_out);
            });
            if ui.button("Copy Fetch CLI").clicked() {
                let cmd = format!(
                    "subshannon fetch --proxy {} --url \"{}\" --output \"{}\"",
                    self.proxy_addr, self.proxy_url, self.proxy_out
                );
                ui.ctx().copy_text(cmd);
                self.status = "Fetch CLI command copied".to_string();
            }
        });
    }

    fn ui_verify(&mut self, ui: &mut egui::Ui) {
        ui.heading("Verify");
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Original");
                ui.text_edit_singleline(&mut self.verify_orig);
            });
            ui.horizontal(|ui| {
                ui.label("Recovered");
                ui.text_edit_singleline(&mut self.verify_rec);
            });
            if ui.button("Verify").clicked() {
                match (fs::read(&self.verify_orig), fs::read(&self.verify_rec)) {
                    (Ok(a), Ok(b)) => {
                        let (exact, byte_acc, bit_acc) = verify(&a, &b);
                        let q = compute_quality_db(&a, &b);
                        self.verify_exact = Some(exact);
                        self.verify_summary = format!(
                            "Byte {:.4}%  |  Bit {:.4}%  |  Quality {}",
                            byte_acc * 100.0,
                            bit_acc * 100.0,
                            match q {
                                Some(v) if v.is_infinite() => "EXACT".to_string(),
                                Some(v) => format!("{:.2} dB", v),
                                None => "N/A".to_string(),
                            }
                        );
                        self.status = "Verification complete".to_string();
                    }
                    _ => self.status = "Failed to read input files".to_string(),
                }
            }
        });
        if let Some(ex) = self.verify_exact {
            ui.add_space(8.0);
            card_frame().show(ui, |ui| {
                if ex {
                    ui.colored_label(Palette::SAFE, "BLAKE3 Match");
                } else {
                    ui.colored_label(Palette::WARN, "BLAKE3 Differs");
                }
                ui.monospace(&self.verify_summary);
            });
        }
    }

    fn ui_benchmark(&mut self, ui: &mut egui::Ui) {
        ui.heading("Benchmark");
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Corpus");
                ui.text_edit_singleline(&mut self.bench_dir);
                if ui.button("Run").clicked() {
                    self.bench_rows.clear();
                    if let Ok(rd) = fs::read_dir(&self.bench_dir) {
                        let mut paths: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect();
                        paths.sort();
                        for p in paths {
                            if let Ok(raw) = fs::read(&p) {
                                let m = compute_metrics(&raw);
                                let zs = zstd::bulk::compress(&raw, 19).map(|v| v.len()).unwrap_or(raw.len());
                                let cfg = CompressConfig {
                                    mode: self.mode,
                                    max_budget_bytes: None,
                                    allow_lossy_tail: self.mode == CodecMode::BudgetLossy,
                                };
                                let (wire, _) = compress(&raw, &cfg);
                                let (exact, qdb) = match decompress(&wire) {
                                    Ok(d) => (d.verification == VerificationStatus::VerifiedExact, compute_quality_db(&raw, &d.data)),
                                    Err(_) => (false, None),
                                };
                                self.bench_rows.push(BenchEntry {
                                    file: p.file_name().unwrap_or_default().to_string_lossy().to_string(),
                                    raw: raw.len(),
                                    h0: m.h0_total_bytes.round() as usize,
                                    zstd19: zs,
                                    sbs: wire.len(),
                                    exact,
                                    qdb,
                                });
                            }
                        }
                        self.status = format!("Benchmarked {} files", self.bench_rows.len());
                    }
                }
            });
        });

        if !self.bench_rows.is_empty() {
            ui.add_space(8.0);
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::Grid::new("bench_grid").striped(true).show(ui, |ui| {
                    ui.strong("File");
                    ui.strong("Raw");
                    ui.strong("H0");
                    ui.strong("Zstd19");
                    ui.strong("SubShannon");
                    ui.strong("vs Zstd");
                    ui.strong("Status");
                    ui.end_row();
                    for r in &self.bench_rows {
                        ui.monospace(&r.file);
                        ui.monospace(format_bytes(r.raw));
                        ui.monospace(format_bytes(r.h0));
                        ui.monospace(format_bytes(r.zstd19));
                        ui.monospace(format_bytes(r.sbs));
                        ui.monospace(format!("{:.1}%", r.sbs as f64 / r.zstd19.max(1) as f64 * 100.0));
                        let st = if r.exact {
                            "EXACT".to_string()
                        } else if let Some(v) = r.qdb {
                            format!("{:.1} dB", v)
                        } else {
                            "LOSSY".to_string()
                        };
                        ui.monospace(st);
                        ui.end_row();
                    }
                });
            });
        }
    }
}

impl eframe::App for SubShannonApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_dnd(ctx);

        egui::SidePanel::left("nav")
            .resizable(false)
            .exact_width(156.0)
            .frame(egui::Frame::new().fill(Palette::BG_SIDEBAR).inner_margin(Margin::same(12)))
            .show(ctx, |ui| {
                ui.heading("SubShannon");
                ui.add_space(8.0);
                ui.selectable_value(&mut self.tab, Tab::Pack, "Pack");
                ui.selectable_value(&mut self.tab, Tab::Unpack, "Unpack");
                ui.selectable_value(&mut self.tab, Tab::Proxy, "Proxy Fetch");
                ui.selectable_value(&mut self.tab, Tab::Verify, "Verify");
                ui.selectable_value(&mut self.tab, Tab::Benchmark, "Benchmark");
            });

        egui::TopBottomPanel::bottom("status_bar")
            .exact_height(28.0)
            .frame(egui::Frame::new().fill(Palette::BG_SIDEBAR).inner_margin(Margin::symmetric(12, 4)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(&self.status);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.monospace(format!("Saved {}", format_bytes(self.total_saved_bytes as usize)));
                    });
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
            Tab::Pack => self.ui_pack(ui),
            Tab::Unpack => self.ui_unpack(ui),
            Tab::Proxy => self.ui_proxy(ui),
            Tab::Verify => self.ui_verify(ui),
            Tab::Benchmark => self.ui_benchmark(ui),
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([920.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "SubShannon",
        options,
        Box::new(|cc| {
            apply_win11_dark(&cc.egui_ctx);
            Ok(Box::new(SubShannonApp::default()))
        }),
    )
}
