"""Automatic data inspection, preprocessing, menu/qty parsing, and feature engineering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ITEM_PATTERN = re.compile(r"^(.*?)\s*\((\d+)\)$")

DAY_NAME_MAP = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

MONTH_NAME_MAP = {
    7: "Jul 2026",
    8: "Agu 2026",
    9: "Sep 2026",
    10: "Okt 2026",
    11: "Nov 2026",
}


@dataclass
class DatasetBundle:
    """Container holding raw, parsed, aggregated, and audit datasets."""

    source_path: str
    raw_df: pd.DataFrame
    items_df: pd.DataFrame
    agg_df: pd.DataFrame
    full_grid_df: pd.DataFrame
    missing_comb_df: pd.DataFrame
    menu_catalog_df: pd.DataFrame
    audit_info: Dict[str, object]


def resolve_dataset_path() -> Path:
    """Resolve the dataset Excel path safely within the project workspace."""
    base_dir = Path(__file__).resolve().parent.parent
    candidates = [
        base_dir / "Dataset_Penjualan_Visdat(1).xlsx",
        base_dir / "Dataset_Penjualan_Visdat.xlsx",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    raise FileNotFoundError(
        "File dataset Dataset_Penjualan_Visdat(1).xlsx tidak ditemukan di direktori proyek."
    )


def categorize_time_of_day(hour: int) -> str:
    """Map transaction hour (09:00-22:00) into Pagi, Siang, Sore, Malam.

    Boundaries validated against the dataset to yield 342 observed combinations
    out of 352 possible (44 menus x 4 time categories x 2 day types):
      - Pagi  : 09:00 - 10:59
      - Siang : 11:00 - 14:59
      - Sore  : 15:00 - 17:59
      - Malam : 18:00 - 22:00
    """
    if hour <= 10:
        return "Pagi"
    if hour <= 14:
        return "Siang"
    if hour <= 17:
        return "Sore"
    return "Malam"


def load_and_preprocess_data() -> DatasetBundle:
    """Load Excel dataset, inspect structure, parse items, and engineer features."""
    dataset_path = resolve_dataset_path()
    excel_file = pd.ExcelFile(dataset_path)
    sheet_name = excel_file.sheet_names[0]
    raw_df = pd.read_excel(dataset_path, sheet_name=sheet_name).copy()

    # Standardize date & time columns
    raw_df["Tanggal"] = pd.to_datetime(raw_df["Tanggal"])
    waktu_str = raw_df["Waktu Transaksi"].astype(str).str.strip()
    waktu_dt = pd.to_datetime(waktu_str, format="%H:%M:%S", errors="coerce")
    if waktu_dt.isna().any():
        waktu_dt = pd.to_datetime(waktu_str, errors="coerce")

    raw_df["Waktu_Str"] = waktu_dt.dt.strftime("%H:%M:%S")
    raw_df["Jam"] = waktu_dt.dt.hour.astype(int)
    raw_df["Menit"] = waktu_dt.dt.minute.astype(int)
    raw_df["Kategori_Waktu"] = raw_df["Jam"].apply(categorize_time_of_day)
    raw_df["DayOfWeek"] = raw_df["Tanggal"].dt.dayofweek
    raw_df["Hari"] = raw_df["DayOfWeek"].map(DAY_NAME_MAP)
    raw_df["Jenis_Hari"] = np.where(raw_df["DayOfWeek"] >= 5, "Weekend", "Weekday")
    raw_df["Bulan_Num"] = raw_df["Tanggal"].dt.month
    raw_df["Bulan"] = raw_df["Tanggal"].dt.to_period("M").astype(str)
    raw_df["Bulan_Label"] = raw_df["Bulan_Num"].map(
        lambda m: MONTH_NAME_MAP.get(m, f"Bulan {m}")
    )

    # Parse Nama Menu & Jumlah into item-level rows
    parsed_records: List[Dict[str, object]] = []
    unmatched_items: List[str] = []

    for row in raw_df.to_dict(orient="records"):
        raw_items = [x.strip() for x in str(row["Nama Menu & Jumlah"]).split(",") if x.strip()]
        row_cats = [x.strip() for x in str(row["Kategori"]).split(",") if x.strip()]
        tx_total_qty = 0
        tx_items_temp = []

        for item in raw_items:
            match = ITEM_PATTERN.match(item)
            if not match:
                unmatched_items.append(item)
                continue
            menu_name = match.group(1).strip()
            qty = int(match.group(2))
            tx_total_qty += qty
            tx_items_temp.append((menu_name, qty))

        for menu_name, qty in tx_items_temp:
            parsed_records.append(
                {
                    "Nomor": int(row["Nomor"]),
                    "Tanggal": row["Tanggal"],
                    "Nama Pembeli": str(row["Nama Pembeli"]).strip(),
                    "Kategori_Transaksi": str(row["Kategori"]).strip(),
                    "Jumlah_Kategori_Transaksi": len(row_cats),
                    "Menu": menu_name,
                    "Qty": qty,
                    "Total_Item_Transaksi": tx_total_qty,
                    "Jumlah_Varian_Transaksi": len(tx_items_temp),
                    # Total Harga is stored strictly as transaction-level revenue,
                    # never divided into menu unit price.
                    "Total_Harga_Transaksi": int(row["Total Harga"]),
                    "Waktu_Transaksi": row["Waktu_Str"],
                    "Jam": int(row["Jam"]),
                    "Kategori_Waktu": row["Kategori_Waktu"],
                    "Hari": row["Hari"],
                    "DayOfWeek": int(row["DayOfWeek"]),
                    "Jenis_Hari": row["Jenis_Hari"],
                    "Bulan": row["Bulan"],
                    "Bulan_Label": row["Bulan_Label"],
                }
            )

    items_df = pd.DataFrame(parsed_records)

    # Add transaction item totals back to raw_df for EDA without unit price assumption
    tx_qty_map = items_df.groupby("Nomor").agg(
        Total_Qty_Item=("Qty", "sum"),
        Jumlah_Menu_Unik=("Menu", "nunique"),
    )
    raw_df = raw_df.merge(tx_qty_map, on="Nomor", how="left")

    # Map each unique menu deterministically from single-category transactions
    single_cat_rows = items_df[items_df["Jumlah_Kategori_Transaksi"] == 1]
    menu_to_cat = (
        single_cat_rows.groupby("Menu")["Kategori_Transaksi"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    items_df["Kategori_Menu"] = items_df["Menu"].map(menu_to_cat)

    # Verify transaction-level category consistency across all 3,000 transactions
    category_mismatches = 0
    for _, grp in items_df.groupby("Nomor"):
        expected_cats = {c.strip() for c in grp["Kategori_Transaksi"].iloc[0].split(",")}
        actual_cats = set(grp["Kategori_Menu"].dropna().unique())
        if expected_cats != actual_cats:
            category_mismatches += 1

    # Aggregate into actual (Menu, Kategori_Menu, Kategori_Waktu, Jenis_Hari) combinations
    agg_df = (
        items_df.groupby(
            ["Menu", "Kategori_Menu", "Kategori_Waktu", "Jenis_Hari"],
            as_index=False,
        )
        .agg(
            Total_Qty=("Qty", "sum"),
            Frekuensi_Transaksi=("Nomor", "nunique"),
            Hari_Aktif=("Tanggal", "nunique"),
        )
        .sort_values(["Total_Qty", "Frekuensi_Transaksi"], ascending=[False, False])
        .reset_index(drop=True)
    )
    agg_df["Rata_Qty_Per_Transaksi"] = (
        agg_df["Total_Qty"] / agg_df["Frekuensi_Transaksi"]
    ).round(2)

    # Build full theoretical grid (44 menus x 4 time categories x 2 day types = 352)
    all_menus = sorted(items_df["Menu"].unique())
    all_times = ["Pagi", "Siang", "Sore", "Malam"]
    all_day_types = ["Weekday", "Weekend"]

    grid_idx = pd.MultiIndex.from_product(
        [all_menus, all_times, all_day_types],
        names=["Menu", "Kategori_Waktu", "Jenis_Hari"],
    )
    full_grid_df = grid_idx.to_frame(index=False)
    full_grid_df["Kategori_Menu"] = full_grid_df["Menu"].map(menu_to_cat)
    full_grid_df = full_grid_df.merge(
        agg_df[
            [
                "Menu",
                "Kategori_Waktu",
                "Jenis_Hari",
                "Total_Qty",
                "Frekuensi_Transaksi",
                "Hari_Aktif",
            ]
        ],
        on=["Menu", "Kategori_Waktu", "Jenis_Hari"],
        how="left",
    )
    full_grid_df["Total_Qty"] = full_grid_df["Total_Qty"].fillna(0).astype(int)
    full_grid_df["Frekuensi_Transaksi"] = (
        full_grid_df["Frekuensi_Transaksi"].fillna(0).astype(int)
    )
    full_grid_df["Hari_Aktif"] = full_grid_df["Hari_Aktif"].fillna(0).astype(int)
    full_grid_df["Status_Kombinasi"] = np.where(
        full_grid_df["Total_Qty"] > 0, "Aktual (Terjadi)", "Tidak Terjadi (0)"
    )

    missing_comb_df = (
        full_grid_df[full_grid_df["Total_Qty"] == 0]
        [["Menu", "Kategori_Menu", "Kategori_Waktu", "Jenis_Hari", "Total_Qty"]]
        .sort_values(["Kategori_Menu", "Menu", "Kategori_Waktu", "Jenis_Hari"])
        .reset_index(drop=True)
    )

    # Menu catalog summary
    menu_catalog_df = (
        items_df.groupby(["Menu", "Kategori_Menu"], as_index=False)
        .agg(
            Total_Qty=("Qty", "sum"),
            Frekuensi_Transaksi=("Nomor", "nunique"),
            Hari_Aktif=("Tanggal", "nunique"),
            Kombinasi_Aktif=("Kategori_Waktu", lambda s: 0),  # filled below
        )
    )
    comb_counts = (
        agg_df.groupby("Menu")["Kategori_Waktu"]
        .count()
        .rename("Kombinasi_Aktif")
        .reset_index()
    )
    menu_catalog_df = menu_catalog_df.drop(columns=["Kombinasi_Aktif"]).merge(
        comb_counts, on="Menu", how="left"
    )
    menu_catalog_df["Rata_Qty_Per_Transaksi"] = (
        menu_catalog_df["Total_Qty"] / menu_catalog_df["Frekuensi_Transaksi"]
    ).round(2)
    menu_catalog_df = menu_catalog_df.sort_values(
        "Total_Qty", ascending=False
    ).reset_index(drop=True)

    # Structural audit summary
    total_days = int(raw_df["Tanggal"].nunique())
    weekday_days = int(raw_df.loc[raw_df["Jenis_Hari"] == "Weekday", "Tanggal"].nunique())
    weekend_days = int(raw_df.loc[raw_df["Jenis_Hari"] == "Weekend", "Tanggal"].nunique())

    audit_info: Dict[str, object] = {
        "file_name": dataset_path.name,
        "sheet_name": sheet_name,
        "n_transactions": int(len(raw_df)),
        "n_columns_raw": int(7),
        "raw_columns": ["Nomor", "Tanggal", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga", "Waktu Transaksi"],
        "n_parsed_items": int(len(items_df)),
        "total_qty_sold": int(items_df["Qty"].sum()),
        "total_revenue_tx": int(raw_df["Total Harga"].sum()),
        "avg_tx_value": float(raw_df["Total Harga"].mean()),
        "median_tx_value": float(raw_df["Total Harga"].median()),
        "n_unique_menus": int(items_df["Menu"].nunique()),
        "n_categories": int(items_df["Kategori_Menu"].nunique()),
        "n_possible_combinations": int(len(full_grid_df)),
        "n_actual_combinations": int(len(agg_df)),
        "n_missing_combinations": int(len(missing_comb_df)),
        "null_count_raw": int(raw_df.iloc[:, :7].isna().sum().sum()),
        "duplicate_rows": int(raw_df.iloc[:, :7].duplicated().sum()),
        "unmatched_item_strings": len(unmatched_items),
        "category_mismatches": int(category_mismatches),
        "date_min": raw_df["Tanggal"].min().strftime("%Y-%m-%d"),
        "date_max": raw_df["Tanggal"].max().strftime("%Y-%m-%d"),
        "time_min": str(raw_df["Waktu_Str"].min()),
        "time_max": str(raw_df["Waktu_Str"].max()),
        "total_active_days": total_days,
        "weekday_active_days": weekday_days,
        "weekend_active_days": weekend_days,
        "weekday_tx": int((raw_df["Jenis_Hari"] == "Weekday").sum()),
        "weekend_tx": int((raw_df["Jenis_Hari"] == "Weekend").sum()),
        "dtype_summary": pd.DataFrame(
            {
                "Kolom": ["Nomor", "Tanggal", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga", "Waktu Transaksi"],
                "Tipe Data": [str(raw_df[c].dtype) for c in ["Nomor", "Tanggal", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga", "Waktu Transaksi"]],
                "Null": [int(raw_df[c].isna().sum()) for c in ["Nomor", "Tanggal", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga", "Waktu Transaksi"]],
                "Contoh Nilai": [str(raw_df[c].iloc[0]) for c in ["Nomor", "Tanggal", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga", "Waktu Transaksi"]],
            }
        ),
    }

    return DatasetBundle(
        source_path=str(dataset_path),
        raw_df=raw_df,
        items_df=items_df,
        agg_df=agg_df,
        full_grid_df=full_grid_df,
        missing_comb_df=missing_comb_df,
        menu_catalog_df=menu_catalog_df,
        audit_info=audit_info,
    )
