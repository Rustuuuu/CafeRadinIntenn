"""Excel, CSV, and PDF report exporters grounded in actual dataset calculations."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF

from src.data_pipeline import DatasetBundle
from src.modeling import ClassificationPipelineResult, KMeansFullResult


def _latin1_safe(text: object) -> str:
    """Sanitize text for standard FPDF Helvetica (Latin-1) rendering."""
    s = str(text)
    replacements = {
        "ï": "i",
        "–": "-",
        "—": "-",
        "’": "'",
        "“": '"',
        "”": '"',
        "×": "x",
        "≥": ">=",
        "≤": "<=",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export any DataFrame as UTF-8 BOM CSV bytes for seamless Excel opening."""
    return df.to_csv(index=False).encode("utf-8-sig")


def export_excel_workbook(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
    pipeline: ClassificationPipelineResult,
    stock_reco_df: pd.DataFrame,
    bundles_df: pd.DataFrame,
) -> bytes:
    """Build a multi-sheet formatted Excel BI report."""
    output = io.BytesIO()
    audit = bundle.audit_info

    kpi_rows = [
        ("Total Transaksi", audit["n_transactions"]),
        ("Total Item Terjual (Porsi/Unit)", audit["total_qty_sold"]),
        ("Total Baris Item Terparsing", audit["n_parsed_items"]),
        ("Total Omzet Transaksi (Rp)", audit["total_revenue_tx"]),
        ("Rata-rata Nilai Transaksi (Rp)", round(float(audit["avg_tx_value"]), 2)),
        ("Jumlah Menu Unik", audit["n_unique_menus"]),
        ("Jumlah Kategori Menu", audit["n_categories"]),
        ("Kombinasi Aktual (Menu x Waktu x Jenis Hari)", audit["n_actual_combinations"]),
        ("Kombinasi Teoritis Maksimum", audit["n_possible_combinations"]),
        ("Kombinasi Tidak Terjadi (0 Permintaan)", audit["n_missing_combinations"]),
        ("Periode Awal", audit["date_min"]),
        ("Periode Akhir", audit["date_max"]),
        ("Silhouette Score K-Means (k=3)", round(km_full.silhouette_k3, 4)),
        ("Naive Bayes Accuracy (%)", round(pipeline.nb_metrics.accuracy * 100, 2)),
        ("XGBoost Accuracy (%)", round(pipeline.xgb_metrics.accuracy * 100, 2)),
    ]
    kpi_df = pd.DataFrame(kpi_rows, columns=["Metrik", "Nilai"])

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="Ringkasan_KPI", index=False)
        km_full.summary_df.to_excel(writer, sheet_name="Ringkasan_Cluster", index=False)
        km_full.labeled_df.to_excel(writer, sheet_name="Kombinasi_342_Cluster", index=False)
        bundle.missing_comb_df.to_excel(writer, sheet_name="Kombinasi_Nol_10", index=False)
        pipeline.comparison_df.to_excel(writer, sheet_name="Evaluasi_Model", index=False)
        pipeline.test_eval_df.to_excel(writer, sheet_name="Prediksi_Data_Test", index=False)
        pipeline.xgb_feature_importance_grouped.to_excel(
            writer, sheet_name="Feature_Importance", index=False
        )
        stock_reco_df.to_excel(writer, sheet_name="Rekomendasi_Stok", index=False)
        bundles_df.to_excel(writer, sheet_name="Rekomendasi_Bundling", index=False)
        bundle.menu_catalog_df.to_excel(writer, sheet_name="Katalog_44_Menu", index=False)
        bundle.raw_df.iloc[:, :7].to_excel(writer, sheet_name="Transaksi_Asli_3000", index=False)

        # Auto-adjust column widths cleanly
        for ws in writer.sheets.values():
            for col in ws.columns:
                max_len = 0
                col_letter = col[0].column_letter
                for cell in col[:100]:
                    val = str(cell.value or "")
                    max_len = max(max_len, len(val))
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 42)

    output.seek(0)
    return output.getvalue()


def _create_pdf_charts(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
    pipeline: ClassificationPipelineResult,
) -> Dict[str, io.BytesIO]:
    """Render clean high-DPI matplotlib charts in memory for PDF embedding."""
    charts: Dict[str, io.BytesIO] = {}

    # Chart 1: Demand by Time Category & Day Type
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=180)
    pivot = (
        bundle.items_df.groupby(["Kategori_Waktu", "Jenis_Hari"])["Qty"]
        .sum()
        .unstack(fill_value=0)
        .reindex(["Pagi", "Siang", "Sore", "Malam"])
    )
    x = np.arange(len(pivot.index))
    width = 0.35
    ax.bar(x - width / 2, pivot["Weekday"], width, label="Weekday", color="#2563EB")
    ax.bar(x + width / 2, pivot["Weekend"], width, label="Weekend", color="#14B8A6")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_title("Total Porsi Terjual per Kategori Waktu & Jenis Hari", fontweight="bold", fontsize=11)
    ax.set_ylabel("Total Porsi")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    plt.tight_layout()
    buf1 = io.BytesIO()
    fig.savefig(buf1, format="png", bbox_inches="tight")
    plt.close(fig)
    buf1.seek(0)
    charts["time_day"] = buf1

    # Chart 2: Model Comparison & Cluster Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=180)
    cs = km_full.summary_df
    colors_c = ["#F97316", "#0EA5E9", "#14B8A6"]
    ax1.bar(cs["Tingkat_Permintaan"].astype(str), cs["Jumlah_Kombinasi"], color=colors_c)
    ax1.set_title("Distribusi Cluster K-Means (342 Komb.)", fontweight="bold", fontsize=10)
    ax1.set_ylabel("Jumlah Kombinasi")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    metrics_names = ["Accuracy", "Precision\n(Weighted)", "Recall\n(Weighted)", "F1-Score\n(Weighted)"]
    nb_vals = [
        pipeline.nb_metrics.accuracy * 100,
        pipeline.nb_metrics.precision_weighted * 100,
        pipeline.nb_metrics.recall_weighted * 100,
        pipeline.nb_metrics.f1_weighted * 100,
    ]
    xgb_vals = [
        pipeline.xgb_metrics.accuracy * 100,
        pipeline.xgb_metrics.precision_weighted * 100,
        pipeline.xgb_metrics.recall_weighted * 100,
        pipeline.xgb_metrics.f1_weighted * 100,
    ]
    xm = np.arange(len(metrics_names))
    ax2.bar(xm - 0.18, nb_vals, 0.35, label="Naive Bayes", color="#7C3AED")
    ax2.bar(xm + 0.18, xgb_vals, 0.35, label="XGBoost", color="#2563EB")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics_names, fontsize=8)
    ax2.set_ylim(0, 112)
    ax2.set_title("Perbandingan Performa Model (%)", fontweight="bold", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    plt.tight_layout()
    buf2 = io.BytesIO()
    fig.savefig(buf2, format="png", bbox_inches="tight")
    plt.close(fig)
    buf2.seek(0)
    charts["cluster_model"] = buf2

    return charts


class _BIReportPDF(FPDF):
    """Custom styled PDF header/footer for Cafe Pantai Raden Intan report."""

    def header(self):
        self.set_fill_color(37, 99, 235)
        self.rect(0, 0, 210, 14, "F")
        self.set_y(4)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(255, 255, 255)
        self.cell(
            0,
            6,
            _latin1_safe("Cafe Pantai Raden Intan | Laporan Analisis Permintaan Menu Kuliner"),
            align="L",
        )
        self.ln(12)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Halaman {self.page_no()}", align="C")


def export_pdf_report(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
    pipeline: ClassificationPipelineResult,
    stock_reco_df: pd.DataFrame,
    bundles_df: pd.DataFrame,
) -> bytes:
    """Generate a comprehensive PDF BI report."""
    audit = bundle.audit_info
    charts = _create_pdf_charts(bundle, km_full, pipeline)

    pdf = _BIReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title Section with optional brand logo
    logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
    if logo_path.exists():
        pdf.image(str(logo_path), x=176, y=17, w=22)

    pdf.set_font("Helvetica", "B", 13.5)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(
        162 if logo_path.exists() else 0,
        6.8,
        _latin1_safe(
            "Visualisasi dan Klasifikasi Tingkat Permintaan Menu Kuliner di Cafe Pantai Raden Intan "
            "Berdasarkan Kategori Waktu dan Jenis Hari Menggunakan K-Means Clustering, Naive Bayes, dan XGBoost"
        ),
    )
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        6,
        _latin1_safe(
            f"Sumber Data: {audit['file_name']} | Periode: {audit['date_min']} s.d. {audit['date_max']} | "
            f"Jam Operasional: {audit['time_min']} - {audit['time_max']}"
        ),
        ln=True,
    )
    pdf.ln(3)

    # KPI Summary Box
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(37, 99, 235)
    pdf.cell(0, 7, "1. Ringkasan Eksekutif & Validasi Data", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(15, 23, 42)
    kpi_lines = [
        f"- Total Transaksi: {audit['n_transactions']:,} transaksi ({audit['weekday_tx']:,} Weekday, {audit['weekend_tx']:,} Weekend)",
        f"- Total Item Terjual: {audit['total_qty_sold']:,} porsi/unit dari {audit['n_parsed_items']:,} baris item terparsing",
        f"- Total Omzet Transaksi: Rp {audit['total_revenue_tx']:,} (rata-rata Rp {audit['avg_tx_value']:,.0f}/transaksi)",
        f"- Cakupan Menu: {audit['n_unique_menus']} menu unik dalam {audit['n_categories']} kategori",
        f"- Validasi Kombinasi: {audit['n_actual_combinations']} kombinasi aktual dari {audit['n_possible_combinations']} kemungkinan ({audit['n_missing_combinations']} kombinasi bernilai 0)",
    ]
    for line in kpi_lines:
        pdf.cell(0, 5.5, _latin1_safe(line), ln=True)
    pdf.ln(2)

    pdf.image(charts["time_day"], x=15, w=180)
    pdf.ln(3)

    # Section 2: K-Means & Classification
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(37, 99, 235)
    pdf.cell(0, 7, "2. Hasil K-Means Clustering & Evaluasi Model Klasifikasi", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(15, 23, 42)
    for _, row in km_full.summary_df.iterrows():
        pdf.cell(
            0,
            5.5,
            _latin1_safe(
                f"- Cluster {row['Tingkat_Permintaan']}: {int(row['Jumlah_Kombinasi'])} kombinasi ({row['Proporsi (%)']}%), "
                f"rentang {int(row['Min_Porsi'])}-{int(row['Max_Porsi'])} porsi, rata-rata {row['Rata_Porsi']} porsi"
            ),
            ln=True,
        )
    pdf.cell(
        0,
        5.5,
        _latin1_safe(
            f"- Validasi Bebas Data Leakage (Train={len(pipeline.train_df)}, Test={len(pipeline.test_df)}): "
            f"Naive Bayes Acc = {pipeline.nb_metrics.accuracy*100:.2f}% (F1-W = {pipeline.nb_metrics.f1_weighted*100:.2f}%), "
            f"XGBoost Acc = {pipeline.xgb_metrics.accuracy*100:.2f}% (F1-W = {pipeline.xgb_metrics.f1_weighted*100:.2f}%)"
        ),
        ln=True,
    )
    pdf.ln(2)
    pdf.image(charts["cluster_model"], x=13, w=184)

    # Page 2: Recommendations
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(37, 99, 235)
    pdf.cell(0, 7, "3. Top 12 Kombinasi Prioritas Stok Tertinggi", ln=True)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(15, 23, 42)
    headers = ["Menu", "Kategori", "Waktu", "Hari", "Qty", "Target/Hr", "Cluster"]
    widths = [48, 30, 20, 22, 16, 22, 24]
    for h, w in zip(headers, widths):
        pdf.cell(w, 6.5, h, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for _, r in stock_reco_df.head(12).iterrows():
        vals = [
            str(r["Menu"])[:26],
            str(r["Kategori_Menu"])[:15],
            str(r["Kategori_Waktu"]),
            str(r["Jenis_Hari"]),
            str(int(r["Total_Qty"])),
            str(int(r["Target_Persiapan_Harian"])),
            str(r["Tingkat_Permintaan"]),
        ]
        for v, w in zip(vals, widths):
            pdf.cell(w, 6, _latin1_safe(v), border=1)
        pdf.ln()

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(37, 99, 235)
    pdf.cell(0, 7, "4. Top 8 Pasangan Menu untuk Strategi Bundling Promosi", ln=True)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(15, 23, 42)
    b_headers = ["Menu 1", "Menu 2", "Frek. Bersama", "Support (%)"]
    b_widths = [64, 64, 28, 26]
    for h, w in zip(b_headers, b_widths):
        pdf.cell(w, 6.5, h, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for _, r in bundles_df.head(8).iterrows():
        vals = [
            str(r["Menu_1"])[:34],
            str(r["Menu_2"])[:34],
            str(int(r["Frekuensi_Bersamaan"])),
            f"{r['Support_Transaksi (%)']}%",
        ]
        for v, w in zip(vals, b_widths):
            pdf.cell(w, 6, _latin1_safe(v), border=1)
        pdf.ln()

    raw_out = pdf.output()
    return bytes(raw_out)
