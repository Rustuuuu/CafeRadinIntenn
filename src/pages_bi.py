"""Pages 1-5: Overview, Data Transaksi, Eksplorasi Data, Analisis Pola Waktu, Analisis Menu."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_pipeline import DatasetBundle
from src.modeling import ClassificationPipelineResult, KMeansFullResult
from src.styles import (
    COLOR_SEQUENCE,
    DAY_NAME_ORDER,
    DAY_TYPE_ORDER,
    DEMAND_COLORS,
    PALETTE,
    TIME_ORDER,
    apply_plotly_theme,
    render_insight_box,
    render_kpi_card,
    render_section_header,
)


def _format_rp(val: float) -> str:
    return f"Rp {val:,.0f}".replace(",", ".")


def render_overview(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
    pipeline: ClassificationPipelineResult,
) -> None:
    """Page 1: Executive Overview."""
    audit = bundle.audit_info
    render_section_header(
        "Overview Eksekutif",
        "Ringkasan performa penjualan Cafe Pantai Raden Intan, struktur kombinasi permintaan, hasil clustering K-Means, dan performa model klasifikasi.",
        PALETTE["blue"],
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Total Transaksi",
            f"{audit['n_transactions']:,}".replace(",", "."),
            f"Weekday: {audit['weekday_tx']:,} | Weekend: {audit['weekend_tx']:,}".replace(",", "."),
            "Dataset",
            PALETTE["blue"],
        )
    with c2:
        render_kpi_card(
            "Total Porsi Terjual",
            f"{audit['total_qty_sold']:,}".replace(",", "."),
            f"Dari {audit['n_parsed_items']:,} baris item terparsing".replace(",", "."),
            "Volume",
            PALETTE["turquoise"],
        )
    with c3:
        render_kpi_card(
            "Total Omzet Transaksi",
            _format_rp(audit["total_revenue_tx"]),
            f"Rata-rata {_format_rp(audit['avg_tx_value'])} / transaksi",
            "Omzet",
            PALETTE["purple"],
        )
    with c4:
        render_kpi_card(
            "Cakupan Menu & Slot",
            f"{audit['n_unique_menus']} Menu",
            f"{audit['n_actual_combinations']}/{audit['n_possible_combinations']} kombinasi aktual",
            "Validasi",
            PALETTE["orange"],
        )
    with c5:
        best_acc = max(pipeline.nb_metrics.accuracy, pipeline.xgb_metrics.accuracy) * 100
        best_name = (
            "XGBoost"
            if pipeline.xgb_metrics.accuracy >= pipeline.nb_metrics.accuracy
            else "Naïve Bayes"
        )
        render_kpi_card(
            "Akurasi Model Terbaik",
            f"{best_acc:.2f}%",
            f"{best_name} (Test set n={len(pipeline.test_df)}, zero leakage)",
            "ML Model",
            PALETTE["amber"],
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Daily trend + Category composition
    col_l, col_r = st.columns([1.35, 1.0])
    with col_l:
        daily = (
            bundle.items_df.groupby("Tanggal", as_index=False)
            .agg(Total_Porsi=("Qty", "sum"), Jumlah_Transaksi=("Nomor", "nunique"))
            .sort_values("Tanggal")
        )
        fig_trend = px.area(
            daily,
            x="Tanggal",
            y="Total_Porsi",
            title="Tren Harian Total Porsi Terjual (Jul – Nov 2026)",
            labels={"Tanggal": "Tanggal", "Total_Porsi": "Total Porsi"},
            color_discrete_sequence=[PALETTE["blue"]],
        )
        fig_trend.update_traces(
            fillcolor="rgba(14, 165, 233, 0.18)",
            line=dict(width=2.4, color=PALETTE["blue"]),
        )
        apply_plotly_theme(fig_trend, height=405, bottom_margin=52)
        st.plotly_chart(fig_trend, width="stretch")

    with col_r:
        cat_sum = (
            bundle.items_df.groupby("Kategori_Menu", as_index=False)["Qty"]
            .sum()
            .sort_values("Qty", ascending=False)
        )
        fig_cat = px.pie(
            cat_sum,
            names="Kategori_Menu",
            values="Qty",
            hole=0.52,
            title="Komposisi Porsi per Kategori Menu",
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_cat.update_traces(
            textposition="inside",
            textinfo="percent",
            textfont_size=11,
            hovertemplate="<b>%{label}</b><br>Porsi: %{value:,}<br>Proporsi: %{percent}<extra></extra>",
        )
        apply_plotly_theme(fig_cat, height=405, bottom_margin=86, legend_y=-0.12)
        st.plotly_chart(fig_cat, width="stretch")

    # Row 2: Cluster distribution + Time x Day Type + Model Comparison
    c_a, c_b, c_c = st.columns(3)
    with c_a:
        max_cl = float(km_full.summary_df["Jumlah_Kombinasi"].max())
        fig_cl = px.bar(
            km_full.summary_df,
            x="Tingkat_Permintaan",
            y="Jumlah_Kombinasi",
            color="Tingkat_Permintaan",
            color_discrete_map=DEMAND_COLORS,
            text="Jumlah_Kombinasi",
            title="Cluster K-Means (342 Komb.)",
            labels={"Tingkat_Permintaan": "Cluster", "Jumlah_Kombinasi": "Kombinasi"},
        )
        fig_cl.update_traces(textposition="outside", cliponaxis=False)
        fig_cl.update_yaxes(range=[0, max_cl * 1.18])
        fig_cl.update_layout(showlegend=False)
        apply_plotly_theme(fig_cl, height=375, bottom_margin=56)
        st.plotly_chart(fig_cl, width="stretch")

    with c_b:
        td_sum = (
            bundle.items_df.groupby(["Kategori_Waktu", "Jenis_Hari"], as_index=False)["Qty"]
            .sum()
        )
        fig_td = px.bar(
            td_sum,
            x="Kategori_Waktu",
            y="Qty",
            color="Jenis_Hari",
            barmode="group",
            category_orders={"Kategori_Waktu": TIME_ORDER, "Jenis_Hari": DAY_TYPE_ORDER},
            color_discrete_map={"Weekday": PALETTE["blue"], "Weekend": PALETTE["turquoise"]},
            title="Porsi: Waktu vs Jenis Hari",
            labels={"Kategori_Waktu": "Waktu", "Qty": "Total Porsi", "Jenis_Hari": "Jenis Hari"},
        )
        apply_plotly_theme(fig_td, height=375, bottom_margin=78, legend_y=-0.24)
        st.plotly_chart(fig_td, width="stretch")

    with c_c:
        comp_short = pipeline.comparison_df.copy()
        comp_short = comp_short.rename(
            columns={
                "Precision (Weighted)": "Precision",
                "Recall (Weighted)": "Recall",
                "F1-Score (Weighted)": "F1-Score",
            }
        )
        comp_short["Model"] = comp_short["Model"].replace(
            {
                "Naïve Bayes (CategoricalNB)": "Naïve Bayes",
                "XGBoost Classifier": "XGBoost",
            }
        )
        comp_melt = comp_short.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
            var_name="Metrik",
            value_name="Skor (%)",
        )
        fig_mc = px.bar(
            comp_melt,
            x="Metrik",
            y="Skor (%)",
            color="Model",
            barmode="group",
            color_discrete_sequence=[PALETTE["purple"], PALETTE["blue"]],
            title="Performa Model Klasifikasi (%)",
        )
        fig_mc.update_yaxes(range=[0, 105])
        apply_plotly_theme(fig_mc, height=375, bottom_margin=78, legend_y=-0.24)
        st.plotly_chart(fig_mc, width="stretch")

    # Insight callout
    top_menu = bundle.menu_catalog_df.iloc[0]
    peak_slot = (
        bundle.items_df.groupby(["Kategori_Waktu", "Jenis_Hari"])["Qty"]
        .sum()
        .idxmax()
    )
    render_insight_box(
        "Sorotan Utama Berbasis Data Aktual",
        (
            f"Periode data mencakup {audit['date_min']} hingga {audit['date_max']} ({audit['total_active_days']} hari operasional, "
            f"jam {audit['time_min']}–{audit['time_max']}). Menu terlaris adalah {top_menu['Menu']} "
            f"({top_menu['Kategori_Menu']}) dengan {int(top_menu['Total_Qty']):,} porsi dari {int(top_menu['Frekuensi_Transaksi']):,} transaksi. "
            f"Slot permintaan tertinggi terjadi pada {peak_slot[0]} – {peak_slot[1]}. "
            f"Catatan metodologi: Total Harga pada dataset merupakan total nilai per transaksi sehingga hanya dianalisis pada level transaksi, bukan sebagai harga satuan menu."
        ).replace(",", "."),
        PALETTE["blue"],
    )


def render_data_transaksi(bundle: DatasetBundle) -> None:
    """Page 2: Data Transaksi & Structure Audit."""
    audit = bundle.audit_info
    render_section_header(
        "Data Transaksi & Audit Struktur Otomatis",
        "Inspeksi struktur dataset asli (3.000 transaksi), hasil parsing menu & jumlah (6.162 baris item), dan validasi 342 kombinasi aktual dari 352 kemungkinan.",
        PALETTE["turquoise"],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Baris Transaksi Asli", f"{audit['n_transactions']:,}".replace(",", "."), f"Missing values: {audit['null_count_raw']} | Duplikat: {audit['duplicate_rows']}", "Audit", PALETTE["blue"])
    with c2:
        render_kpi_card("Baris Item Terparsing", f"{audit['n_parsed_items']:,}".replace(",", "."), f"Unmatched strings: {audit['unmatched_item_strings']} | Mismatch kategori: {audit['category_mismatches']}", "Parsing", PALETTE["turquoise"])
    with c3:
        render_kpi_card("Kombinasi Aktual", f"{audit['n_actual_combinations']} / {audit['n_possible_combinations']}", f"{audit['n_missing_combinations']} kombinasi tidak pernah muncul (0 porsi)", "Validasi", PALETTE["purple"])
    with c4:
        render_kpi_card("Hari Operasional", f"{audit['total_active_days']} Hari", f"Weekday: {audit['weekday_active_days']} hr | Weekend: {audit['weekend_active_days']} hr", "Periode", PALETTE["orange"])

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    with st.expander("Filter Data Transaksi", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        min_d = bundle.raw_df["Tanggal"].min().date()
        max_d = bundle.raw_df["Tanggal"].max().date()
        with f1:
            date_range = st.date_input("Rentang Tanggal", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        with f2:
            sel_waktu = st.multiselect("Kategori Waktu", TIME_ORDER, default=TIME_ORDER)
        with f3:
            sel_hari = st.multiselect("Jenis Hari", DAY_TYPE_ORDER, default=DAY_TYPE_ORDER)
        with f4:
            search_q = st.text_input("Cari Pembeli / Menu", placeholder="mis. Pempek atau Dewi...")

    if isinstance(date_range, tuple) and len(date_range) == 2:
        d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        d_start, d_end = pd.Timestamp(min_d), pd.Timestamp(max_d)

    mask_raw = (
        (bundle.raw_df["Tanggal"] >= d_start)
        & (bundle.raw_df["Tanggal"] <= d_end)
        & (bundle.raw_df["Kategori_Waktu"].isin(sel_waktu))
        & (bundle.raw_df["Jenis_Hari"].isin(sel_hari))
    )
    if search_q.strip():
        q = search_q.strip()
        mask_raw &= (
            bundle.raw_df["Nama Pembeli"].str.contains(q, case=False, na=False, regex=False)
            | bundle.raw_df["Nama Menu & Jumlah"].str.contains(q, case=False, na=False, regex=False)
        )
    filtered_raw = bundle.raw_df[mask_raw].copy()

    mask_items = (
        (bundle.items_df["Tanggal"] >= d_start)
        & (bundle.items_df["Tanggal"] <= d_end)
        & (bundle.items_df["Kategori_Waktu"].isin(sel_waktu))
        & (bundle.items_df["Jenis_Hari"].isin(sel_hari))
    )
    if search_q.strip():
        q = search_q.strip()
        mask_items &= (
            bundle.items_df["Nama Pembeli"].str.contains(q, case=False, na=False, regex=False)
            | bundle.items_df["Menu"].str.contains(q, case=False, na=False, regex=False)
        )
    filtered_items = bundle.items_df[mask_items].copy()

    tab1, tab2, tab3, tab4 = st.tabs([
        f"Transaksi Asli ({len(filtered_raw):,})".replace(",", "."),
        f"Hasil Parsing Item ({len(filtered_items):,})".replace(",", "."),
        "Audit Skema & Tipe Data",
        "Validasi 10 Kombinasi Kosong (0)",
    ])

    with tab1:
        disp_raw = filtered_raw[
            ["Nomor", "Tanggal", "Waktu_Str", "Kategori_Waktu", "Hari", "Jenis_Hari", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga", "Total_Qty_Item"]
        ].rename(columns={"Waktu_Str": "Waktu Transaksi", "Total_Qty_Item": "Total Porsi"})
        disp_raw["Tanggal"] = disp_raw["Tanggal"].dt.strftime("%Y-%m-%d")
        st.dataframe(disp_raw, width="stretch", height=430, hide_index=True)

    with tab2:
        disp_items = filtered_items[
            ["Nomor", "Tanggal", "Waktu_Transaksi", "Kategori_Waktu", "Jenis_Hari", "Nama Pembeli", "Menu", "Kategori_Menu", "Qty", "Total_Harga_Transaksi"]
        ].copy()
        disp_items["Tanggal"] = disp_items["Tanggal"].dt.strftime("%Y-%m-%d")
        st.dataframe(disp_items, width="stretch", height=430, hide_index=True)

    with tab3:
        st.markdown("**Pemeriksaan Struktur Kolom Dataset Asli**")
        st.dataframe(audit["dtype_summary"], width="stretch", hide_index=True)
        render_insight_box(
            "Aturan Feature Engineering Waktu & Jenis Hari",
            (
                "Kategori Waktu dibentuk dari jam transaksi (09:00–22:00): Pagi (09:00–10:59), "
                "Siang (11:00–14:59), Sore (15:00–17:59), dan Malam (18:00–22:00). "
                "Jenis Hari dibentuk dari tanggal: Weekday (Senin–Jumat) dan Weekend (Sabtu–Minggu). "
                "Pemetaan kategori tiap menu diverifikasi terhadap 100% transaksi berkategori tunggal dengan 0 ketidaksesuaian."
            ),
            PALETTE["turquoise"],
        )

    with tab4:
        st.markdown(
            f"Dari **44 menu × 4 kategori waktu × 2 jenis hari = {audit['n_possible_combinations']} kombinasi teoritis**, "
            f"terdapat **{audit['n_actual_combinations']} kombinasi aktual** yang tercatat dan **{audit['n_missing_combinations']} kombinasi** "
            "bernilai 0 (tidak pernah dibeli pada slot tersebut):"
        )
        st.dataframe(bundle.missing_comb_df, width="stretch", hide_index=True)


def render_eksplorasi_data(bundle: DatasetBundle) -> None:
    """Page 3: Exploratory Data Analysis."""
    render_section_header(
        "Eksplorasi Data (EDA)",
        "Distribusi nilai transaksi, jumlah item per keranjang belanja, komposisi kategori, dan hubungan jumlah item terhadap Total Harga transaksi.",
        PALETTE["purple"],
    )

    raw_df = bundle.raw_df
    items_df = bundle.items_df

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Median Total Harga", _format_rp(raw_df["Total Harga"].median()), f"Min {_format_rp(raw_df['Total Harga'].min())} | Max {_format_rp(raw_df['Total Harga'].max())}", "Transaksi", PALETTE["purple"])
    with c2:
        render_kpi_card("Rata-rata Item / Tx", f"{raw_df['Total_Qty_Item'].mean():.2f}", f"Median {raw_df['Total_Qty_Item'].median():.0f} | Max {raw_df['Total_Qty_Item'].max():.0f} porsi", "Basket", PALETTE["blue"])
    with c3:
        render_kpi_card("Rata-rata Varian Menu", f"{raw_df['Jumlah_Menu_Unik'].mean():.2f}", f"Multi-item transaksi: {(raw_df['Jumlah_Menu_Unik'] > 1).mean()*100:.1f}%", "Keranjang", PALETTE["turquoise"])
    with c4:
        corr = raw_df["Total_Qty_Item"].corr(raw_df["Total Harga"])
        render_kpi_card("Korelasi Qty vs Harga", f"{corr:.3f}", "Korelasi positif kuat pada level transaksi", "Pearson r", PALETTE["orange"])

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_hist = px.histogram(
            raw_df,
            x="Total Harga",
            nbins=35,
            color="Jenis_Hari",
            barmode="overlay",
            color_discrete_map={"Weekday": PALETTE["blue"], "Weekend": PALETTE["orange"]},
            title="Distribusi Total Harga Transaksi (Level Transaksi)",
            labels={"Total Harga": "Total Harga Transaksi (Rp)", "count": "Jumlah Transaksi"},
        )
        apply_plotly_theme(fig_hist, height=395, bottom_margin=78, legend_y=-0.22)
        st.plotly_chart(fig_hist, width="stretch")

    with col2:
        fig_box = px.box(
            raw_df,
            x="Kategori_Waktu",
            y="Total Harga",
            color="Jenis_Hari",
            category_orders={"Kategori_Waktu": TIME_ORDER, "Jenis_Hari": DAY_TYPE_ORDER},
            color_discrete_map={"Weekday": PALETTE["blue"], "Weekend": PALETTE["turquoise"]},
            title="Sebaran Total Harga per Kategori Waktu & Jenis Hari",
            labels={"Kategori_Waktu": "Kategori Waktu", "Total Harga": "Total Harga (Rp)"},
        )
        apply_plotly_theme(fig_box, height=395, bottom_margin=78, legend_y=-0.22)
        st.plotly_chart(fig_box, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        qty_dist = raw_df["Total_Qty_Item"].value_counts().sort_index().reset_index()
        qty_dist.columns = ["Jumlah_Item", "Jumlah_Transaksi"]
        max_qd = float(qty_dist["Jumlah_Transaksi"].max())
        fig_q = px.bar(
            qty_dist,
            x="Jumlah_Item",
            y="Jumlah_Transaksi",
            text="Jumlah_Transaksi",
            color="Jumlah_Transaksi",
            color_continuous_scale=["#0EA5E9", "#14B8A6", "#7C3AED"],
            title="Distribusi Jumlah Porsi per Transaksi",
            labels={"Jumlah_Item": "Total Porsi dalam 1 Transaksi", "Jumlah_Transaksi": "Frekuensi"},
        )
        fig_q.update_traces(textposition="outside", cliponaxis=False)
        fig_q.update_yaxes(range=[0, max_qd * 1.18])
        fig_q.update_layout(coloraxis_showscale=False)
        apply_plotly_theme(fig_q, height=395, bottom_margin=56)
        st.plotly_chart(fig_q, width="stretch")

    with col4:
        fig_sc = px.scatter(
            raw_df,
            x="Total_Qty_Item",
            y="Total Harga",
            color="Jenis_Hari",
            opacity=0.65,
            color_discrete_map={"Weekday": PALETTE["blue"], "Weekend": PALETTE["purple"]},
            title="Hubungan Total Porsi vs Total Harga per Transaksi",
            labels={"Total_Qty_Item": "Total Porsi dalam Transaksi", "Total Harga": "Total Harga Transaksi (Rp)"},
        )
        apply_plotly_theme(fig_sc, height=395, bottom_margin=78, legend_y=-0.22)
        st.plotly_chart(fig_sc, width="stretch")

    cat_stats = (
        items_df.groupby("Kategori_Menu", as_index=False)
        .agg(
            Jumlah_Menu_Unik=("Menu", "nunique"),
            Total_Porsi=("Qty", "sum"),
            Frekuensi_Transaksi=("Nomor", "nunique"),
            Rata_Qty_Order=("Qty", "mean"),
        )
        .sort_values("Total_Porsi", ascending=False)
    )
    cat_stats["Porsi (%)"] = (cat_stats["Total_Porsi"] / cat_stats["Total_Porsi"].sum() * 100).round(2)
    cat_stats["Rata_Qty_Order"] = cat_stats["Rata_Qty_Order"].round(2)
    st.markdown("**Statistik Deskriptif per Kategori Menu**")
    st.dataframe(cat_stats, width="stretch", hide_index=True)

    render_insight_box(
        "Catatan Integritas Data Harga",
        "Kolom Total Harga hanya merepresentasikan total pembayaran pada level struk transaksi (banyak transaksi terdiri atas beberapa menu berbeda). Oleh karena itu, seluruh analisis permintaan menu menggunakan kuantitas (Qty) dan frekuensi transaksi aktual, tanpa mengasumsikan harga satuan per menu.",
        PALETTE["orange"],
    )


def render_pola_waktu(bundle: DatasetBundle) -> None:
    """Page 4: Analisis Pola Waktu."""
    render_section_header(
        "Analisis Pola Waktu & Jenis Hari",
        "Dinamika permintaan kuliner berdasarkan jam operasional (09:00–22:00), kategori waktu (Pagi, Siang, Sore, Malam), hari dalam seminggu, dan Weekday vs Weekend.",
        PALETTE["orange"],
    )

    all_cats = sorted(bundle.items_df["Kategori_Menu"].unique())
    f1, f2 = st.columns([2, 1])
    with f1:
        sel_cats = st.multiselect("Filter Kategori Menu", all_cats, default=all_cats)
    with f2:
        metric_mode = st.radio("Metrik Tampilan", ["Total Porsi (Qty)", "Frekuensi Transaksi"], horizontal=True)

    sub_items = bundle.items_df[bundle.items_df["Kategori_Menu"].isin(sel_cats)]

    col1, col2 = st.columns([1.3, 1.0])
    with col1:
        if metric_mode == "Total Porsi (Qty)":
            hr_df = sub_items.groupby(["Jam", "Jenis_Hari"], as_index=False)["Qty"].sum().rename(columns={"Qty": "Nilai"})
        else:
            hr_df = sub_items.groupby(["Jam", "Jenis_Hari"], as_index=False)["Nomor"].nunique().rename(columns={"Nomor": "Nilai"})
        fig_hr = px.line(
            hr_df,
            x="Jam",
            y="Nilai",
            color="Jenis_Hari",
            markers=True,
            color_discrete_map={"Weekday": PALETTE["blue"], "Weekend": PALETTE["orange"]},
            title=f"Pola Jam Operasional ({metric_mode}): Weekday vs Weekend",
            labels={"Jam": "Jam Transaksi", "Nilai": metric_mode, "Jenis_Hari": "Jenis Hari"},
        )
        fig_hr.update_xaxes(dtick=1)
        apply_plotly_theme(fig_hr, height=395, bottom_margin=78, legend_y=-0.22)
        st.plotly_chart(fig_hr, width="stretch")

    with col2:
        if metric_mode == "Total Porsi (Qty)":
            day_df = sub_items.groupby(["Hari", "Jenis_Hari"], as_index=False)["Qty"].sum().rename(columns={"Qty": "Nilai"})
        else:
            day_df = sub_items.groupby(["Hari", "Jenis_Hari"], as_index=False)["Nomor"].nunique().rename(columns={"Nomor": "Nilai"})
        fig_day = px.bar(
            day_df,
            x="Hari",
            y="Nilai",
            color="Jenis_Hari",
            category_orders={"Hari": DAY_NAME_ORDER},
            color_discrete_map={"Weekday": PALETTE["sky"], "Weekend": PALETTE["turquoise"]},
            title=f"Distribusi per Hari ({metric_mode})",
            labels={"Hari": "Hari", "Nilai": metric_mode},
        )
        apply_plotly_theme(fig_day, height=395, bottom_margin=78, legend_y=-0.22)
        st.plotly_chart(fig_day, width="stretch")

    col3, col4 = st.columns([1.0, 1.35])
    with col3:
        if metric_mode == "Total Porsi (Qty)":
            hm_wt = sub_items.groupby(["Kategori_Waktu", "Jenis_Hari"])["Qty"].sum().unstack(fill_value=0)
        else:
            hm_wt = sub_items.groupby(["Kategori_Waktu", "Jenis_Hari"])["Nomor"].nunique().unstack(fill_value=0)
        hm_wt = hm_wt.reindex(index=TIME_ORDER, columns=DAY_TYPE_ORDER, fill_value=0)
        fig_hm1 = px.imshow(
            hm_wt,
            text_auto=True,
            aspect="auto",
            color_continuous_scale=["#EFF6FF", "#0EA5E9", "#14B8A6", "#7C3AED"],
            title=f"Heatmap Waktu × Jenis Hari",
            labels=dict(x="Jenis Hari", y="Kategori Waktu", color=metric_mode),
        )
        apply_plotly_theme(fig_hm1, height=400, bottom_margin=56)
        st.plotly_chart(fig_hm1, width="stretch")

    with col4:
        if metric_mode == "Total Porsi (Qty)":
            hm_jh = sub_items.groupby(["Hari", "Jam"])["Qty"].sum().unstack(fill_value=0)
        else:
            hm_jh = sub_items.groupby(["Hari", "Jam"])["Nomor"].nunique().unstack(fill_value=0)
        hm_jh = hm_jh.reindex(index=DAY_NAME_ORDER, fill_value=0)
        fig_hm2 = px.imshow(
            hm_jh,
            text_auto=True,
            aspect="auto",
            color_continuous_scale=["#FEFCE8", "#FACC15", "#F97316", "#7C3AED"],
            title=f"Heatmap Hari × Jam Transaksi ({metric_mode})",
            labels=dict(x="Jam", y="Hari", color=metric_mode),
        )
        apply_plotly_theme(fig_hm2, height=400, bottom_margin=56)
        st.plotly_chart(fig_hm2, width="stretch")

    m_df = (
        sub_items.groupby(["Bulan_Label", "Kategori_Waktu"], as_index=False)["Qty"]
        .sum()
    )
    month_order = ["Jul 2026", "Agu 2026", "Sep 2026", "Okt 2026", "Nov 2026"]
    fig_m = px.bar(
        m_df,
        x="Bulan_Label",
        y="Qty",
        color="Kategori_Waktu",
        barmode="group",
        category_orders={"Bulan_Label": month_order, "Kategori_Waktu": TIME_ORDER},
        color_discrete_sequence=[PALETTE["yellow"], PALETTE["blue"], PALETTE["orange"], PALETTE["purple"]],
        title="Porsi Terjual per Bulan & Kategori Waktu",
        labels={"Bulan_Label": "Bulan", "Qty": "Total Porsi", "Kategori_Waktu": "Kategori Waktu"},
    )
    apply_plotly_theme(fig_m, height=380, bottom_margin=78, legend_y=-0.20)
    st.plotly_chart(fig_m, width="stretch")


def render_analisis_menu(bundle: DatasetBundle) -> None:
    """Page 5: Analisis Menu (44 Menus)."""
    render_section_header(
        "Analisis Performa 44 Menu Kuliner",
        "Peringkat menu terlaris hingga paling rendah, perbandingan performa Weekday vs Weekend, dan peta panas permintaan 44 menu di seluruh 8 slot waktu-hari.",
        PALETTE["blue"],
    )

    all_cats = sorted(bundle.items_df["Kategori_Menu"].unique())
    f1, f2, f3 = st.columns([1.6, 1.0, 1.0])
    with f1:
        sel_cats = st.multiselect("Filter Kategori", all_cats, default=all_cats, key="menu_cat_filter")
    with f2:
        sel_times = st.multiselect("Filter Waktu", TIME_ORDER, default=TIME_ORDER, key="menu_time_filter")
    with f3:
        top_n = st.slider("Jumlah Top/Bottom Menu", min_value=5, max_value=22, value=15)

    sub = bundle.items_df[
        bundle.items_df["Kategori_Menu"].isin(sel_cats)
        & bundle.items_df["Kategori_Waktu"].isin(sel_times)
    ]

    menu_rank = (
        sub.groupby(["Menu", "Kategori_Menu"], as_index=False)
        .agg(Total_Qty=("Qty", "sum"), Frekuensi_Transaksi=("Nomor", "nunique"))
        .sort_values("Total_Qty", ascending=False)
    )

    col1, col2 = st.columns(2)
    with col1:
        top_df = menu_rank.head(top_n).sort_values("Total_Qty", ascending=True)
        max_top = float(top_df["Total_Qty"].max()) if len(top_df) else 10.0
        fig_top = px.bar(
            top_df,
            x="Total_Qty",
            y="Menu",
            color="Kategori_Menu",
            orientation="h",
            text="Total_Qty",
            color_discrete_sequence=COLOR_SEQUENCE,
            title=f"Top {len(top_df)} Menu Permintaan Tertinggi",
            labels={"Total_Qty": "Total Porsi", "Menu": "Menu", "Kategori_Menu": "Kategori"},
        )
        fig_top.update_traces(textposition="outside", cliponaxis=False)
        fig_top.update_xaxes(range=[0, max_top * 1.16])
        apply_plotly_theme(fig_top, height=500, bottom_margin=88, legend_y=-0.16)
        st.plotly_chart(fig_top, width="stretch")

    with col2:
        bot_df = menu_rank.tail(top_n).sort_values("Total_Qty", ascending=False)
        max_bot = float(bot_df["Total_Qty"].max()) if len(bot_df) else 10.0
        fig_bot = px.bar(
            bot_df,
            x="Total_Qty",
            y="Menu",
            color="Kategori_Menu",
            orientation="h",
            text="Total_Qty",
            color_discrete_sequence=COLOR_SEQUENCE,
            title=f"{len(bot_df)} Menu Permintaan Terendah",
            labels={"Total_Qty": "Total Porsi", "Menu": "Menu", "Kategori_Menu": "Kategori"},
        )
        fig_bot.update_traces(textposition="outside", cliponaxis=False)
        fig_bot.update_xaxes(range=[0, max_bot * 1.18])
        apply_plotly_theme(fig_bot, height=500, bottom_margin=88, legend_y=-0.16)
        st.plotly_chart(fig_bot, width="stretch")

    grid_sub = bundle.full_grid_df[
        bundle.full_grid_df["Kategori_Menu"].isin(sel_cats)
        & bundle.full_grid_df["Kategori_Waktu"].isin(sel_times)
    ].copy()
    grid_sub["Slot"] = grid_sub["Kategori_Waktu"] + " | " + grid_sub["Jenis_Hari"]
    slot_order = [f"{w} | {h}" for w in sel_times for h in DAY_TYPE_ORDER]
    hm_menu = grid_sub.pivot_table(index="Menu", columns="Slot", values="Total_Qty", fill_value=0)
    hm_menu = hm_menu.reindex(columns=[s for s in slot_order if s in hm_menu.columns], fill_value=0)
    hm_menu = hm_menu.loc[hm_menu.sum(axis=1).sort_values(ascending=False).index]

    fig_hm = px.imshow(
        hm_menu,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=["#FFF7ED", "#FACC15", "#0EA5E9", "#14B8A6", "#7C3AED"],
        title="Peta Panas Permintaan Menu × (Waktu | Jenis Hari) — Termasuk Slot 0",
        labels=dict(x="Slot Waktu & Jenis Hari", y="Nama Menu", color="Total Porsi"),
    )
    fig_hm.update_xaxes(tickangle=-20)
    apply_plotly_theme(fig_hm, height=max(560, len(hm_menu) * 20), bottom_margin=95)
    st.plotly_chart(fig_hm, width="stretch")

    wd_we = (
        sub.groupby(["Menu", "Kategori_Menu", "Jenis_Hari"])["Qty"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col_needed in ["Weekday", "Weekend"]:
        if col_needed not in wd_we.columns:
            wd_we[col_needed] = 0
    wd_we["Total"] = wd_we["Weekday"] + wd_we["Weekend"]
    wd_we["Rasio_Weekend (%)"] = np.where(
        wd_we["Total"] > 0, (wd_we["Weekend"] / wd_we["Total"] * 100).round(1), 0.0
    )
    st.markdown("**Tabel Perbandingan Permintaan Menu: Weekday vs Weekend**")
    st.dataframe(wd_we.sort_values("Total", ascending=False), width="stretch", hide_index=True)
