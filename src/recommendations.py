"""Data-driven stock prioritization, bundling pairs, and promotion recommendations."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Dict

import numpy as np
import pandas as pd


def build_stock_recommendations(
    labeled_df: pd.DataFrame,
    audit_info: Dict[str, object],
) -> pd.DataFrame:
    """Generate stock prioritization per (Menu, Waktu, Jenis Hari) from actual demand."""
    df = labeled_df.copy()
    weekday_days = max(int(audit_info.get("weekday_active_days", 1)), 1)
    weekend_days = max(int(audit_info.get("weekend_active_days", 1)), 1)

    df["Total_Hari_Periode"] = np.where(
        df["Jenis_Hari"] == "Weekend", weekend_days, weekday_days
    )
    df["Rata_Porsi_Per_Hari"] = (df["Total_Qty"] / df["Total_Hari_Periode"]).round(2)

    priority_map = {
        "Tinggi": "Prioritas Utama (Buffer Stok +25%)",
        "Sedang": "Stok Reguler (Buffer Stok +10%)",
        "Rendah": "Stok Terkontrol / Made-to-Order",
    }
    promo_map = {
        "Tinggi": "Upselling & Paket Keluarga/Grup",
        "Sedang": "Cross-Selling dengan Menu Puncak",
        "Rendah": "Promo Diskon Jam Sepi / Bundling",
    }

    df["Tingkat_Permintaan"] = df["Tingkat_Permintaan"].astype(str)
    df["Prioritas_Stok"] = df["Tingkat_Permintaan"].map(priority_map)
    df["Strategi_Promosi"] = df["Tingkat_Permintaan"].map(promo_map)
    df["Target_Persiapan_Harian"] = np.ceil(
        df["Rata_Porsi_Per_Hari"]
        * df["Tingkat_Permintaan"].map({"Tinggi": 1.25, "Sedang": 1.10, "Rendah": 1.0})
    ).astype(int)

    cols = [
        "Menu",
        "Kategori_Menu",
        "Kategori_Waktu",
        "Jenis_Hari",
        "Total_Qty",
        "Frekuensi_Transaksi",
        "Rata_Porsi_Per_Hari",
        "Target_Persiapan_Harian",
        "Tingkat_Permintaan",
        "Prioritas_Stok",
        "Strategi_Promosi",
    ]
    return df[cols].sort_values(["Total_Qty", "Frekuensi_Transaksi"], ascending=False).reset_index(drop=True)


def build_menu_peak_summary(labeled_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each of the 44 menus with peak time, peak day type, and tier counts."""
    df = labeled_df.copy()
    df["Tingkat_Permintaan"] = df["Tingkat_Permintaan"].astype(str)

    rows = []
    for (menu, cat), grp in df.groupby(["Menu", "Kategori_Menu"]):
        top_row = grp.sort_values(["Total_Qty", "Frekuensi_Transaksi"], ascending=False).iloc[0]
        by_time = grp.groupby("Kategori_Waktu")["Total_Qty"].sum()
        by_day = grp.groupby("Jenis_Hari")["Total_Qty"].sum()
        tier_counts = grp["Tingkat_Permintaan"].value_counts()

        rows.append(
            {
                "Menu": menu,
                "Kategori_Menu": cat,
                "Total_Qty": int(grp["Total_Qty"].sum()),
                "Total_Transaksi": int(grp["Frekuensi_Transaksi"].sum()),
                "Slot_Tinggi": int(tier_counts.get("Tinggi", 0)),
                "Slot_Sedang": int(tier_counts.get("Sedang", 0)),
                "Slot_Rendah": int(tier_counts.get("Rendah", 0)),
                "Waktu_Puncak": str(by_time.idxmax()),
                "Jenis_Hari_Puncak": str(by_day.idxmax()),
                "Kombinasi_Terlaris": f"{top_row['Kategori_Waktu']} - {top_row['Jenis_Hari']} ({int(top_row['Total_Qty'])} porsi)",
            }
        )

    return pd.DataFrame(rows).sort_values("Total_Qty", ascending=False).reset_index(drop=True)


def extract_top_menu_bundles(items_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Compute actual co-occurring menu pairs across the 3,000 transactions."""
    pair_counter: Counter = Counter()
    menu_to_cat = items_df.groupby("Menu")["Kategori_Menu"].first().to_dict()

    for _, grp in items_df.groupby("Nomor"):
        unique_menus = sorted(grp["Menu"].unique())
        if len(unique_menus) < 2:
            continue
        for a, b in combinations(unique_menus, 2):
            pair_counter[(a, b)] += 1

    total_tx = max(int(items_df["Nomor"].nunique()), 1)
    records = []
    for (m1, m2), count in pair_counter.most_common(top_n):
        records.append(
            {
                "Menu_1": m1,
                "Kategori_1": menu_to_cat.get(m1, "-"),
                "Menu_2": m2,
                "Kategori_2": menu_to_cat.get(m2, "-"),
                "Frekuensi_Bersamaan": int(count),
                "Support_Transaksi (%)": round(count / total_tx * 100, 2),
                "Rekomendasi_Paket": f"Paket Bundling {m1} + {m2}",
            }
        )
    return pd.DataFrame(records)


def build_promo_time_strategy(labeled_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize demand concentration and promotion strategy per time & day slot."""
    df = labeled_df.copy()
    df["Tingkat_Permintaan"] = df["Tingkat_Permintaan"].astype(str)
    slot_summary = (
        df.groupby(["Kategori_Waktu", "Jenis_Hari"], as_index=False)
        .agg(
            Total_Porsi=("Total_Qty", "sum"),
            Kombinasi_Aktif=("Menu", "count"),
            Jml_Tinggi=("Tingkat_Permintaan", lambda s: int((s == "Tinggi").sum())),
            Jml_Sedang=("Tingkat_Permintaan", lambda s: int((s == "Sedang").sum())),
            Jml_Rendah=("Tingkat_Permintaan", lambda s: int((s == "Rendah").sum())),
        )
        .sort_values("Total_Porsi", ascending=False)
        .reset_index(drop=True)
    )

    def _strategy(row):
        if row["Jml_Tinggi"] >= 7:
            return "Peak Hour: Siapkan stok penuh, fast-track dapur, dan paket bundling grup."
        if row["Kategori_Waktu"] == "Pagi":
            return "Morning Boost: Promo sarapan/ngopi pagi (Snack + Hot Coffee / Iced Coffee)."
        if row["Kategori_Waktu"] == "Sore":
            return "Sunset Happy Hour: Diskon ringan menu Rendah & promo minuman segar."
        return "Optimasi Cross-Selling: Pasangkan menu Sedang/Tinggi dengan Soft Drink/Snack."

    slot_summary["Rekomendasi_Operasional"] = slot_summary.apply(_strategy, axis=1)
    return slot_summary
