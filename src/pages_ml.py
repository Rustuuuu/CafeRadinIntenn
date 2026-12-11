"""Pages 6-12: K-Means, Naive Bayes, XGBoost, Evaluasi, Prediksi, Rekomendasi, Laporan."""

from __future__ import annotations

import html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_pipeline import DatasetBundle
from src.export_reports import (
    export_csv_bytes,
    export_excel_workbook,
    export_pdf_report,
)
from src.modeling import (
    DEMAND_CLASSES,
    ClassificationPipelineResult,
    KMeansFullResult,
    ModelMetrics,
    predict_combination_demand,
)
from src.recommendations import (
    build_menu_peak_summary,
    build_promo_time_strategy,
    build_stock_recommendations,
    extract_top_menu_bundles,
)
from src.styles import (
    COLOR_SEQUENCE,
    DAY_TYPE_ORDER,
    DEMAND_COLORS,
    PALETTE,
    TIME_ORDER,
    apply_plotly_theme,
    render_insight_box,
    render_kpi_card,
    render_section_header,
)


def _plot_confusion_matrix(cm: np.ndarray, title: str, color_scale=None) -> go.Figure:
    """Create annotated Plotly heatmap for 3x3 confusion matrix."""
    if color_scale is None:
        color_scale = ["#F8FAFC", "#BAE6FD", "#0EA5E9", "#2563EB"]
    fig = px.imshow(
        cm,
        x=DEMAND_CLASSES,
        y=DEMAND_CLASSES,
        text_auto=True,
        color_continuous_scale=color_scale,
        title=title,
        labels=dict(x="Prediksi Model", y="Label Aktual (K-Means Train)", color="Jumlah"),
    )
    fig.update_xaxes(side="bottom")
    return apply_plotly_theme(fig, height=385, bottom_margin=56)


def _render_single_model_page(
    model_metrics: ModelMetrics,
    pipeline: ClassificationPipelineResult,
    pred_col: str,
    conf_col: str,
    status_col: str,
    accent: str,
    algo_desc: str,
) -> None:
    """Shared layout for Naive Bayes and XGBoost evaluation views."""
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Accuracy", f"{model_metrics.accuracy*100:.2f}%", f"Test n={len(pipeline.test_df)} kombinasi", "Metrik", accent)
    with c2:
        render_kpi_card("Precision (Weighted)", f"{model_metrics.precision_weighted*100:.2f}%", f"Macro: {model_metrics.precision_macro*100:.2f}%", "Presisi", PALETTE["turquoise"])
    with c3:
        render_kpi_card("Recall (Weighted)", f"{model_metrics.recall_weighted*100:.2f}%", f"Macro: {model_metrics.recall_macro*100:.2f}%", "Recall", PALETTE["purple"])
    with c4:
        render_kpi_card("F1-Score (Weighted)", f"{model_metrics.f1_weighted*100:.2f}%", f"Macro: {model_metrics.f1_macro*100:.2f}%", "F1", PALETTE["orange"])
    with c5:
        correct_n = int((pipeline.test_eval_df[status_col] == "Benar").sum())
        render_kpi_card("Prediksi Tepat", f"{correct_n} / {len(pipeline.test_df)}", "Bebas data leakage (split awal)", "Validasi", PALETTE["amber"])

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    render_insight_box("Arsitektur & Pencegahan Data Leakage", algo_desc, accent)

    col_cm, col_cls = st.columns([1.0, 1.15])
    with col_cm:
        scale = (
            ["#F5F3FF", "#DDD6FE", "#8B5CF6", "#6D28D9"]
            if "Bayes" in model_metrics.name
            else ["#EFF6FF", "#BAE6FD", "#0EA5E9", "#1D4ED8"]
        )
        short_name = "Naïve Bayes" if "Bayes" in model_metrics.name else "XGBoost"
        fig_cm = _plot_confusion_matrix(
            model_metrics.confusion_matrix,
            f"Confusion Matrix — {short_name}",
            color_scale=scale,
        )
        st.plotly_chart(fig_cm, width="stretch")

    with col_cls:
        st.markdown(f"**Performa per Kelas Permintaan — {model_metrics.name}**")
        pc_disp = model_metrics.per_class_df.copy()
        for c in ["Precision", "Recall", "F1-Score"]:
            pc_disp[f"{c} (%)"] = (pc_disp[c] * 100).round(2)
        st.dataframe(
            pc_disp[["Kelas", "Precision (%)", "Recall (%)", "F1-Score (%)", "Support"]],
            width="stretch",
            hide_index=True,
        )
        pc_melt = pc_disp.melt(
            id_vars="Kelas",
            value_vars=["Precision (%)", "Recall (%)", "F1-Score (%)"],
            var_name="Metrik",
            value_name="Skor (%)",
        )
        fig_pc = px.bar(
            pc_melt,
            x="Kelas",
            y="Skor (%)",
            color="Metrik",
            barmode="group",
            color_discrete_sequence=[accent, PALETTE["turquoise"], PALETTE["orange"]],
            title="Precision, Recall & F1-Score per Kelas",
        )
        fig_pc.update_yaxes(range=[0, 108])
        apply_plotly_theme(fig_pc, height=300, bottom_margin=76, legend_y=-0.26)
        st.plotly_chart(fig_pc, width="stretch")

    st.markdown("**Hasil Prediksi vs Aktual pada Data Testing**")
    show_cols = [
        "Menu",
        "Kategori_Menu",
        "Kategori_Waktu",
        "Jenis_Hari",
        "Total_Qty",
        "Label_Aktual_KMeans",
        pred_col,
        conf_col,
        status_col,
    ]
    st.dataframe(pipeline.test_eval_df[show_cols], width="stretch", height=340, hide_index=True)


def render_kmeans_page(km_full: KMeansFullResult, pipeline: ClassificationPipelineResult) -> None:
    """Page 6: K-Means Clustering."""
    render_section_header(
        "K-Means Clustering Tingkat Permintaan",
        "Pengelompokan akumulasi jumlah pembelian setiap kombinasi (Menu, Kategori Waktu, Jenis Hari) menjadi cluster Rendah, Sedang, dan Tinggi yang diurutkan sesuai tingkat permintaan aktual.",
        PALETTE["turquoise"],
    )

    c1, c2, c3, c4 = st.columns(4)
    summary_map = {str(r["Tingkat_Permintaan"]): r for _, r in km_full.summary_df.iterrows()}
    with c1:
        r_low = summary_map.get("Rendah")
        render_kpi_card(
            "Cluster Rendah",
            f"{int(r_low['Jumlah_Kombinasi'])} Komb.",
            f"Rentang {int(r_low['Min_Porsi'])}–{int(r_low['Max_Porsi'])} porsi (Mean: {r_low['Rata_Porsi']})",
            f"{r_low['Proporsi (%)']}%",
            PALETTE["orange"],
        )
    with c2:
        r_mid = summary_map.get("Sedang")
        render_kpi_card(
            "Cluster Sedang",
            f"{int(r_mid['Jumlah_Kombinasi'])} Komb.",
            f"Rentang {int(r_mid['Min_Porsi'])}–{int(r_mid['Max_Porsi'])} porsi (Mean: {r_mid['Rata_Porsi']})",
            f"{r_mid['Proporsi (%)']}%",
            PALETTE["sky"],
        )
    with c3:
        r_high = summary_map.get("Tinggi")
        render_kpi_card(
            "Cluster Tinggi",
            f"{int(r_high['Jumlah_Kombinasi'])} Komb.",
            f"Rentang {int(r_high['Min_Porsi'])}–{int(r_high['Max_Porsi'])} porsi (Mean: {r_high['Rata_Porsi']})",
            f"{r_high['Proporsi (%)']}%",
            PALETTE["turquoise"],
        )
    with c4:
        render_kpi_card(
            "Silhouette Score (k=3)",
            f"{km_full.silhouette_k3:.4f}",
            f"Inertia: {km_full.inertia_k3:.2f} | Separasi kuat",
            "Validitas",
            PALETTE["purple"],
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.25, 1.0])
    with col1:
        fig_sc = px.scatter(
            km_full.labeled_df,
            x="Frekuensi_Transaksi",
            y="Total_Qty",
            color="Tingkat_Permintaan",
            size="Total_Qty",
            hover_data=["Menu", "Kategori_Menu", "Kategori_Waktu", "Jenis_Hari"],
            category_orders={"Tingkat_Permintaan": DEMAND_CLASSES},
            color_discrete_map=DEMAND_COLORS,
            title="Scatter Plot Clustering: Frekuensi vs Total Qty",
            labels={
                "Frekuensi_Transaksi": "Frekuensi Transaksi",
                "Total_Qty": "Akumulasi Jumlah Pembelian (Porsi)",
                "Tingkat_Permintaan": "Cluster",
            },
        )
        for _, crow in km_full.centroids_df.iterrows():
            tier = str(crow["Tingkat_Permintaan"])
            fig_sc.add_hline(
                y=float(crow["Centroid_Total_Qty"]),
                line_dash="dot",
                line_color=DEMAND_COLORS[tier],
                annotation_text=f"Centroid {tier}: {crow['Centroid_Total_Qty']}",
                annotation_position="bottom right",
            )
        fig_sc.update_yaxes(range=[0, float(km_full.labeled_df["Total_Qty"].max()) * 1.12])
        apply_plotly_theme(fig_sc, height=430, bottom_margin=78, legend_y=-0.20)
        st.plotly_chart(fig_sc, width="stretch")

    with col2:
        fig_eb = go.Figure()
        fig_eb.add_trace(
            go.Scatter(
                x=km_full.elbow_df["k"],
                y=km_full.elbow_df["Inertia"],
                mode="lines+markers",
                name="Inertia (SSE)",
                line=dict(color=PALETTE["blue"], width=2.8),
                marker=dict(size=8),
            )
        )
        fig_eb.add_trace(
            go.Scatter(
                x=km_full.elbow_df["k"],
                y=km_full.elbow_df["Silhouette_Score"],
                mode="lines+markers",
                name="Silhouette Score",
                yaxis="y2",
                line=dict(color=PALETTE["purple"], width=2.8, dash="dash"),
                marker=dict(size=8),
            )
        )
        fig_eb.update_layout(
            title="Elbow Method & Silhouette Score (k = 2..8)",
            xaxis=dict(title="Jumlah Cluster (k)", dtick=1),
            yaxis=dict(title="Inertia (SSE)"),
            yaxis2=dict(title="Silhouette Score", overlaying="y", side="right", range=[0, 1]),
        )
        fig_eb.add_vline(x=3, line_dash="dot", line_color=PALETTE["turquoise"])
        apply_plotly_theme(fig_eb, height=430, bottom_margin=78, right_margin=56, legend_y=-0.20)
        st.plotly_chart(fig_eb, width="stretch")

    col3, col4 = st.columns([1.0, 1.2])
    with col3:
        st.markdown("**Ringkasan Statistik Cluster (Diurutkan Rendah → Sedang → Tinggi)**")
        st.dataframe(km_full.summary_df, width="stretch", hide_index=True)
        st.markdown("**Perbandingan Batas Cluster Training (Zero-Leakage) vs Full**")
        train_comp = pipeline.train_cluster_summary[["Tingkat_Permintaan", "Jumlah_Kombinasi", "Min_Porsi", "Rata_Porsi", "Max_Porsi"]]
        st.dataframe(train_comp, width="stretch", hide_index=True)

    with col4:
        slot_cl = (
            km_full.labeled_df.groupby(["Kategori_Waktu", "Jenis_Hari", "Tingkat_Permintaan"], observed=False)
            .size()
            .reset_index(name="Jumlah")
        )
        slot_cl["Slot"] = slot_cl["Kategori_Waktu"] + " | " + slot_cl["Jenis_Hari"]
        fig_bar = px.bar(
            slot_cl,
            x="Slot",
            y="Jumlah",
            color="Tingkat_Permintaan",
            barmode="stack",
            category_orders={"Tingkat_Permintaan": DEMAND_CLASSES},
            color_discrete_map=DEMAND_COLORS,
            title="Komposisi Cluster per Slot Waktu & Hari",
            labels={"Slot": "Slot Waktu & Jenis Hari", "Jumlah": "Jumlah Kombinasi"},
        )
        fig_bar.update_xaxes(tickangle=-25)
        apply_plotly_theme(fig_bar, height=415, bottom_margin=105, legend_y=-0.30)
        st.plotly_chart(fig_bar, width="stretch")

    st.markdown("**Tabel Lengkap 342 Kombinasi Aktual & Label Cluster K-Means**")
    f1, f2, f3 = st.columns(3)
    with f1:
        sel_tier = st.multiselect("Filter Tingkat Permintaan", DEMAND_CLASSES, default=DEMAND_CLASSES, key="km_tier")
    with f2:
        sel_w = st.multiselect("Filter Kategori Waktu", TIME_ORDER, default=TIME_ORDER, key="km_w")
    with f3:
        sel_h = st.multiselect("Filter Jenis Hari", DAY_TYPE_ORDER, default=DAY_TYPE_ORDER, key="km_h")

    km_filtered = km_full.labeled_df[
        km_full.labeled_df["Tingkat_Permintaan"].astype(str).isin(sel_tier)
        & km_full.labeled_df["Kategori_Waktu"].isin(sel_w)
        & km_full.labeled_df["Jenis_Hari"].isin(sel_h)
    ]
    st.dataframe(km_filtered, width="stretch", height=360, hide_index=True)


def render_naive_bayes_page(pipeline: ClassificationPipelineResult, nb_alpha: float) -> None:
    """Page 7: Naive Bayes Classifier."""
    render_section_header(
        "Klasifikasi Permintaan dengan Naïve Bayes (CategoricalNB)",
        "Pemodelan probabilistik menggunakan 4 fitur kategorikal (Menu, Kategori Menu, Kategori Waktu, Jenis Hari) pada skema split bebas data leakage.",
        PALETTE["purple"],
    )
    algo_desc = (
        f"Data 342 kombinasi dibagi terlebih dahulu menjadi {len(pipeline.train_df)} data training dan {len(pipeline.test_df)} data testing. "
        "Model K-Means di-fit hanya pada akumulasi pembelian data training untuk membentuk label Rendah, Sedang, dan Tinggi, "
        "lalu model K-Means tersebut digunakan untuk memberi label target pada data testing (mencegah data leakage). "
        f"Classifier menggunakan CategoricalNB dengan Laplace smoothing alpha={nb_alpha:.2f}."
    )
    _render_single_model_page(
        model_metrics=pipeline.nb_metrics,
        pipeline=pipeline,
        pred_col="Prediksi_Naive_Bayes",
        conf_col="Conf_NB (%)",
        status_col="Status_NB",
        accent=PALETTE["purple"],
        algo_desc=algo_desc,
    )


def render_xgboost_page(
    pipeline: ClassificationPipelineResult,
    xgb_n_estimators: int,
    xgb_max_depth: int,
    xgb_learning_rate: float,
) -> None:
    """Page 8: XGBoost Classifier."""
    render_section_header(
        "Klasifikasi Permintaan dengan XGBoost Classifier",
        "Gradient boosted decision trees dengan encoding One-Hot pada fitur Menu, Kategori Menu, Kategori Waktu, dan Jenis Hari, dilengkapi analisis Feature Importance.",
        PALETTE["blue"],
    )
    algo_desc = (
        f"XGBoost dilatih pada {len(pipeline.train_df)} kombinasi training (One-Hot Encoded) dan diuji pada {len(pipeline.test_df)} kombinasi testing "
        "dengan label target dari K-Means hasil training (bebas data leakage). "
        f"Konfigurasi aktif: n_estimators={xgb_n_estimators}, max_depth={xgb_max_depth}, learning_rate={xgb_learning_rate:.2f}."
    )
    _render_single_model_page(
        model_metrics=pipeline.xgb_metrics,
        pipeline=pipeline,
        pred_col="Prediksi_XGBoost",
        conf_col="Conf_XGB (%)",
        status_col="Status_XGB",
        accent=PALETTE["blue"],
        algo_desc=algo_desc,
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    c_fi1, c_fi2 = st.columns([1.0, 1.35])
    with c_fi1:
        fi_grp = pipeline.xgb_feature_importance_grouped.sort_values("Kontribusi (%)", ascending=True)
        max_fg = float(fi_grp["Kontribusi (%)"].max()) if len(fi_grp) else 100.0
        fig_g = px.bar(
            fi_grp,
            x="Kontribusi (%)",
            y="Fitur",
            orientation="h",
            text="Kontribusi (%)",
            color="Fitur",
            color_discrete_sequence=[PALETTE["blue"], PALETTE["turquoise"], PALETTE["purple"], PALETTE["orange"]],
            title="Feature Importance Agregat (%)",
        )
        fig_g.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
        fig_g.update_xaxes(range=[0, max_fg * 1.22])
        fig_g.update_layout(showlegend=False)
        apply_plotly_theme(fig_g, height=390, bottom_margin=56)
        st.plotly_chart(fig_g, width="stretch")

    with c_fi2:
        top15 = pipeline.xgb_feature_importance_detail.head(15).sort_values("Importance (%)", ascending=True)
        max_fd = float(top15["Importance (%)"].max()) if len(top15) else 25.0
        fig_d = px.bar(
            top15,
            x="Importance (%)",
            y="Nama_Encoded",
            color="Fitur_Asli",
            orientation="h",
            text="Importance (%)",
            color_discrete_sequence=COLOR_SEQUENCE,
            title="Top 15 Sub-Fitur Paling Berpengaruh",
            labels={"Nama_Encoded": "Atribut", "Importance (%)": "Kontribusi (%)"},
        )
        fig_d.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
        fig_d.update_xaxes(range=[0, max_fd * 1.24])
        apply_plotly_theme(fig_d, height=450, bottom_margin=84, legend_y=-0.18)
        st.plotly_chart(fig_d, width="stretch")


def render_evaluasi_page(pipeline: ClassificationPipelineResult) -> None:
    """Page 9: Model Comparison & Cross-Validation."""
    render_section_header(
        "Evaluasi & Perbandingan Performa Model",
        "Perbandingan menyeluruh Naïve Bayes vs XGBoost pada data testing bebas leakage, validasi silang 5-fold (leak-free), dan inspeksi misklasifikasi.",
        PALETTE["amber"],
    )

    nb = pipeline.nb_metrics
    xgb = pipeline.xgb_metrics
    winner = xgb.name if xgb.accuracy >= nb.accuracy else nb.name

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Accuracy Naïve Bayes", f"{nb.accuracy*100:.2f}%", f"F1-Weighted: {nb.f1_weighted*100:.2f}%", "NB", PALETTE["purple"])
    with c2:
        render_kpi_card("Accuracy XGBoost", f"{xgb.accuracy*100:.2f}%", f"F1-Weighted: {xgb.f1_weighted*100:.2f}%", "XGB", PALETTE["blue"])
    with c3:
        diff = (xgb.accuracy - nb.accuracy) * 100
        render_kpi_card("Selisih Accuracy (XGB - NB)", f"{diff:+.2f}%", f"Model unggul pada split ini: {winner}", "Delta", PALETTE["turquoise"])
    with c4:
        cv_xgb = pipeline.cv_summary_df["XGB_Accuracy (%)"].mean()
        cv_nb = pipeline.cv_summary_df["NB_Accuracy (%)"].mean()
        render_kpi_card("Mean 5-Fold CV Accuracy", f"XGB {cv_xgb:.1f}% | NB {cv_nb:.1f}%", "K-Means di-fit ulang di tiap fold", "5-Fold CV", PALETTE["orange"])

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            _plot_confusion_matrix(
                nb.confusion_matrix,
                "Confusion Matrix — Naïve Bayes",
                ["#F5F3FF", "#DDD6FE", "#8B5CF6", "#6D28D9"],
            ),
            width="stretch",
        )
    with col2:
        st.plotly_chart(
            _plot_confusion_matrix(
                xgb.confusion_matrix,
                "Confusion Matrix — XGBoost",
                ["#EFF6FF", "#BAE6FD", "#0EA5E9", "#1D4ED8"],
            ),
            width="stretch",
        )

    col3, col4 = st.columns(2)
    with col3:
        comp_m = pipeline.comparison_df.melt(
            id_vars="Model",
            var_name="Metrik",
            value_name="Skor (%)",
        )
        fig_cmp = px.bar(
            comp_m,
            x="Metrik",
            y="Skor (%)",
            color="Model",
            barmode="group",
            color_discrete_sequence=[PALETTE["purple"], PALETTE["blue"]],
            title="Perbandingan Seluruh Metrik Evaluasi (%)",
        )
        fig_cmp.update_xaxes(tickangle=-20)
        fig_cmp.update_yaxes(range=[0, 105])
        apply_plotly_theme(fig_cmp, height=415, bottom_margin=105, legend_y=-0.30)
        st.plotly_chart(fig_cmp, width="stretch")

    with col4:
        cv_m = pipeline.cv_summary_df.melt(
            id_vars="Fold",
            value_vars=["NB_Accuracy (%)", "XGB_Accuracy (%)"],
            var_name="Model",
            value_name="Accuracy (%)",
        )
        fig_cv = px.line(
            cv_m,
            x="Fold",
            y="Accuracy (%)",
            color="Model",
            markers=True,
            color_discrete_sequence=[PALETTE["purple"], PALETTE["blue"]],
            title="Konsistensi 5-Fold Cross Validation",
        )
        fig_cv.update_yaxes(range=[0, 105])
        apply_plotly_theme(fig_cv, height=415, bottom_margin=85, legend_y=-0.22)
        st.plotly_chart(fig_cv, width="stretch")

    st.markdown("**Tabel Ringkasan Metrik Perbandingan Model**")
    st.dataframe(pipeline.comparison_df, width="stretch", hide_index=True)

    st.markdown("**Analisis Misklasifikasi pada Data Testing**")
    mis_df = pipeline.test_eval_df[
        (pipeline.test_eval_df["Status_NB"] == "Salah")
        | (pipeline.test_eval_df["Status_XGB"] == "Salah")
    ]
    st.caption(f"Menampilkan {len(mis_df)} dari {len(pipeline.test_eval_df)} kombinasi data uji di mana minimal satu model meleset.")
    st.dataframe(mis_df, width="stretch", height=300, hide_index=True)


def render_prediksi_page(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
    pipeline: ClassificationPipelineResult,
) -> None:
    """Page 10: Interactive Demand Simulation."""
    render_section_header(
        "Simulasi Prediksi Tingkat Permintaan Interaktif",
        "Simulasikan prediksi kelas permintaan (Rendah, Sedang, Tinggi) untuk kombinasi Menu, Kategori Waktu, dan Jenis Hari beserta probabilitas dan validasi historisnya.",
        PALETTE["turquoise"],
    )

    menu_to_cat = bundle.menu_catalog_df.set_index("Menu")["Kategori_Menu"].to_dict()
    all_menus = sorted(menu_to_cat.keys())

    c_in1, c_in2, c_in3, c_in4 = st.columns([1.4, 1.0, 0.9, 0.9])
    with c_in1:
        sel_menu = st.selectbox("Pilih Nama Menu", all_menus, index=0)
        auto_cat = menu_to_cat[sel_menu]
    with c_in2:
        st.text_input("Kategori Menu (Otomatis)", value=auto_cat, disabled=True)
    with c_in3:
        sel_waktu = st.selectbox("Kategori Waktu", TIME_ORDER, index=1)
    with c_in4:
        sel_hari = st.selectbox("Jenis Hari", DAY_TYPE_ORDER, index=1)

    res = predict_combination_demand(pipeline, sel_menu, auto_cat, sel_waktu, sel_hari)

    hist_match = km_full.labeled_df[
        (km_full.labeled_df["Menu"] == sel_menu)
        & (km_full.labeled_df["Kategori_Waktu"] == sel_waktu)
        & (km_full.labeled_df["Jenis_Hari"] == sel_hari)
    ]

    if len(hist_match) > 0:
        actual_qty = int(hist_match["Total_Qty"].iloc[0])
        actual_freq = int(hist_match["Frekuensi_Transaksi"].iloc[0])
        actual_cluster = str(hist_match["Tingkat_Permintaan"].iloc[0])
        hist_text = f"{actual_cluster} ({actual_qty} porsi / {actual_freq} tx)"
    else:
        hist_text = "0 porsi (Termasuk 10 Kombinasi Tidak Terjadi)"

    r1, r2, r3 = st.columns(3)
    with r1:
        nb_lbl = res["nb_label"]
        render_kpi_card(
            "Prediksi Naïve Bayes",
            nb_lbl,
            f"Keyakinan: {res['nb_proba'][nb_lbl]*100:.1f}%",
            "NB",
            DEMAND_COLORS.get(nb_lbl, PALETTE["purple"]),
        )
    with r2:
        xgb_lbl = res["xgb_label"]
        render_kpi_card(
            "Prediksi XGBoost",
            xgb_lbl,
            f"Keyakinan: {res['xgb_proba'][xgb_lbl]*100:.1f}%",
            "XGB",
            DEMAND_COLORS.get(xgb_lbl, PALETTE["blue"]),
        )
    with r3:
        render_kpi_card(
            "Catatan Historis Aktual",
            hist_text.split(" (")[0],
            hist_text,
            "Aktual",
            PALETTE["purple"],
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    prob_rows = []
    for cls in DEMAND_CLASSES:
        prob_rows.append({"Kelas": cls, "Model": "Naïve Bayes", "Probabilitas (%)": round(res["nb_proba"][cls] * 100, 2)})
        prob_rows.append({"Kelas": cls, "Model": "XGBoost", "Probabilitas (%)": round(res["xgb_proba"][cls] * 100, 2)})
    prob_df = pd.DataFrame(prob_rows)

    col_p, col_all = st.columns([1.0, 1.35])
    with col_p:
        fig_p = px.bar(
            prob_df,
            x="Kelas",
            y="Probabilitas (%)",
            color="Model",
            barmode="group",
            text="Probabilitas (%)",
            color_discrete_sequence=[PALETTE["purple"], PALETTE["blue"]],
            title=f"Probabilitas: {sel_menu} ({sel_waktu} - {sel_hari})",
        )
        fig_p.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig_p.update_yaxes(range=[0, 118])
        apply_plotly_theme(fig_p, height=390, bottom_margin=78, legend_y=-0.22)
        st.plotly_chart(fig_p, width="stretch")

    with col_all:
        slot_sim_rows = []
        for w in TIME_ORDER:
            for h in DAY_TYPE_ORDER:
                s_res = predict_combination_demand(pipeline, sel_menu, auto_cat, w, h)
                m_hist = km_full.labeled_df[
                    (km_full.labeled_df["Menu"] == sel_menu)
                    & (km_full.labeled_df["Kategori_Waktu"] == w)
                    & (km_full.labeled_df["Jenis_Hari"] == h)
                ]
                act_q = int(m_hist["Total_Qty"].iloc[0]) if len(m_hist) else 0
                act_c = str(m_hist["Tingkat_Permintaan"].iloc[0]) if len(m_hist) else "0 (Tidak Terjadi)"
                slot_sim_rows.append(
                    {
                        "Kategori_Waktu": w,
                        "Jenis_Hari": h,
                        "Qty_Aktual": act_q,
                        "Cluster_Aktual": act_c,
                        "Pred_NB": s_res["nb_label"],
                        "Pred_XGB": s_res["xgb_label"],
                        "Conf_XGB (%)": round(s_res["xgb_proba"][s_res["xgb_label"]] * 100, 1),
                    }
                )
        st.markdown(f"**Simulasi Profil Lengkap 8 Slot untuk Menu: {html.escape(sel_menu)}**")
        st.dataframe(pd.DataFrame(slot_sim_rows), width="stretch", height=340, hide_index=True)


def render_rekomendasi_page(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
) -> None:
    """Page 11: Stock and Promotion Recommendations."""
    render_section_header(
        "Rekomendasi Stok & Strategi Promosi Berbasis Pola Permintaan",
        "Rekomendasi prioritas persiapan stok harian, strategi promosi berdasarkan jam/hari, dan paket bundling dari pola pembelian bersamaan aktual.",
        PALETTE["orange"],
    )

    stock_df = build_stock_recommendations(km_full.labeled_df, bundle.audit_info)
    peak_df = build_menu_peak_summary(km_full.labeled_df)
    bundles_df = extract_top_menu_bundles(bundle.items_df, top_n=15)
    slot_strategy_df = build_promo_time_strategy(km_full.labeled_df)

    n_high = int((stock_df["Tingkat_Permintaan"] == "Tinggi").sum())
    n_med = int((stock_df["Tingkat_Permintaan"] == "Sedang").sum())
    n_low = int((stock_df["Tingkat_Permintaan"] == "Rendah").sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Slot Prioritas Tinggi", f"{n_high} Slot", "Buffer stok +25% & fast-track dapur", "Kritis", PALETTE["turquoise"])
    with c2:
        render_kpi_card("Slot Stok Reguler", f"{n_med} Slot", "Buffer stok +10% & cross-selling", "Sedang", PALETTE["sky"])
    with c3:
        render_kpi_card("Slot Fokus Promosi", f"{n_low} Slot", "Promo jam sepi / made-to-order", "Rendah", PALETTE["orange"])
    with c4:
        top_b = bundles_df.iloc[0]
        render_kpi_card("Bundling Terkuat", f"{int(top_b['Frekuensi_Bersamaan'])}x", f"{top_b['Menu_1']} + {top_b['Menu_2']}", "Co-occur", PALETTE["purple"])

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs([
        "Prioritas Stok Per Slot (342)",
        "Ringkasan Puncak 44 Menu",
        "Paket Bundling Aktual (Top 15)",
        "Strategi Slot Waktu & 10 Slot Nol",
    ])

    with t1:
        f1, f2, f3 = st.columns(3)
        with f1:
            cats = sorted(stock_df["Kategori_Menu"].unique())
            s_cat = st.multiselect("Filter Kategori", cats, default=cats, key="rec_cat")
        with f2:
            s_tier = st.multiselect("Filter Tingkat Permintaan", DEMAND_CLASSES, default=DEMAND_CLASSES, key="rec_tier")
        with f3:
            s_w = st.multiselect("Filter Waktu", TIME_ORDER, default=TIME_ORDER, key="rec_w")

        sub_stock = stock_df[
            stock_df["Kategori_Menu"].isin(s_cat)
            & stock_df["Tingkat_Permintaan"].isin(s_tier)
            & stock_df["Kategori_Waktu"].isin(s_w)
        ]
        top_s = sub_stock.head(15).sort_values("Target_Persiapan_Harian", ascending=True)
        if len(top_s) > 0:
            top_s = top_s.copy()
            top_s["Kombinasi"] = top_s["Menu"] + " (" + top_s["Kategori_Waktu"] + " - " + top_s["Jenis_Hari"] + ")"
            max_ts = float(top_s["Target_Persiapan_Harian"].max())
            fig_st = px.bar(
                top_s,
                x="Target_Persiapan_Harian",
                y="Kombinasi",
                color="Tingkat_Permintaan",
                orientation="h",
                text="Target_Persiapan_Harian",
                color_discrete_map=DEMAND_COLORS,
                title="Top 15 Target Persiapan Stok Harian (Porsi/Hari)",
                labels={"Target_Persiapan_Harian": "Target Persiapan (Porsi/Hari)", "Kombinasi": ""},
            )
            fig_st.update_traces(textposition="outside", cliponaxis=False)
            fig_st.update_xaxes(range=[0, max_ts * 1.18])
            apply_plotly_theme(fig_st, height=450, bottom_margin=78, legend_y=-0.18)
            st.plotly_chart(fig_st, width="stretch")

        st.dataframe(sub_stock, width="stretch", height=360, hide_index=True)

    with t2:
        st.markdown("**Profil Waktu & Hari Puncak untuk Seluruh 44 Menu**")
        st.dataframe(peak_df, width="stretch", height=440, hide_index=True)

    with t3:
        bundles_disp = bundles_df.copy()
        bundles_disp["Pasangan"] = bundles_disp["Menu_1"] + " + " + bundles_disp["Menu_2"]
        max_fb = float(bundles_disp["Frekuensi_Bersamaan"].max()) if len(bundles_disp) else 100.0
        fig_bd = px.bar(
            bundles_disp.sort_values("Frekuensi_Bersamaan", ascending=True),
            x="Frekuensi_Bersamaan",
            y="Pasangan",
            text="Frekuensi_Bersamaan",
            orientation="h",
            color="Support_Transaksi (%)",
            color_continuous_scale=["#0EA5E9", "#14B8A6", "#7C3AED"],
            title="Top 15 Pasangan Menu Paling Sering Dibeli Bersamaan",
            labels={"Frekuensi_Bersamaan": "Jumlah Transaksi Bersamaan", "Pasangan": ""},
        )
        fig_bd.update_traces(textposition="outside", cliponaxis=False)
        fig_bd.update_xaxes(range=[0, max_fb * 1.16])
        apply_plotly_theme(fig_bd, height=470, bottom_margin=56)
        st.plotly_chart(fig_bd, width="stretch")
        st.dataframe(bundles_df, width="stretch", hide_index=True)

    with t4:
        st.markdown("**Strategi Promosi & Operasional per Slot Waktu dan Jenis Hari**")
        st.dataframe(slot_strategy_df, width="stretch", hide_index=True)
        st.markdown("**Penanganan 10 Kombinasi dengan Permintaan 0 (Tidak Terjadi)**")
        render_insight_box(
            "Rekomendasi untuk 10 Kombinasi Permintaan Nol",
            "Kombinasi seperti Dugan Jelly/Murni di Pagi hari atau Taro/Mocchacino (Hot) di Pagi Weekend belum tercatat pembeliannya. Sebaiknya jangan menyiapkan stok bahan siap saji untuk slot ini; aktifkan hanya secara made-to-order atau uji promo bundling pagi jika ingin menumbuhkan permintaan.",
            PALETTE["orange"],
        )
        st.dataframe(bundle.missing_comb_df, width="stretch", hide_index=True)


def render_laporan_page(
    bundle: DatasetBundle,
    km_full: KMeansFullResult,
    pipeline: ClassificationPipelineResult,
) -> None:
    """Page 12: Executive Report & Excel / PDF / CSV Export."""
    render_section_header(
        "Pusat Laporan & Ekspor (Excel, PDF, CSV)",
        "Unduh laporan analisis lengkap berbasis data aktual Cafe Pantai Raden Intan dalam format Excel multi-sheet, PDF eksekutif, maupun CSV.",
        PALETTE["blue"],
    )

    stock_df = build_stock_recommendations(km_full.labeled_df, bundle.audit_info)
    bundles_df = extract_top_menu_bundles(bundle.items_df, top_n=15)

    excel_bytes = export_excel_workbook(bundle, km_full, pipeline, stock_df, bundles_df)
    pdf_bytes = export_pdf_report(bundle, km_full, pipeline, stock_df, bundles_df)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Laporan Excel (.xlsx)", "11 Sheet", "KPI, Cluster, 342 Komb., Evaluasi, Stok, Bundling, Transaksi", "XLSX", PALETTE["turquoise"])
        st.download_button(
            label="Unduh Laporan Lengkap Excel (.xlsx)",
            data=excel_bytes,
            file_name="Laporan_Visdat_Cafe_Raden_Intan.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with c2:
        render_kpi_card("Laporan Eksekutif PDF (.pdf)", "2 Halaman", "Ringkasan KPI, grafik visual, evaluasi model & top rekomendasi", "PDF", PALETTE["purple"])
        st.download_button(
            label="Unduh Laporan Eksekutif PDF (.pdf)",
            data=pdf_bytes,
            file_name="Laporan_Eksekutif_Cafe_Raden_Intan.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with c3:
        csv_options = {
            "342 Kombinasi + Cluster K-Means": km_full.labeled_df,
            "Rekomendasi Stok & Promosi": stock_df,
            "Evaluasi Prediksi Data Test": pipeline.test_eval_df,
            "Perbandingan Model & 5-Fold CV": pipeline.comparison_df,
            "Data Item Terparsing (6.162 Baris)": bundle.items_df,
            "Data Transaksi Asli (3.000 Baris)": bundle.raw_df.iloc[:, :7],
        }
        chosen_csv = st.selectbox("Pilih Tabel untuk Ekspor CSV", list(csv_options.keys()))
        csv_bytes = export_csv_bytes(csv_options[chosen_csv])
        safe_slug = chosen_csv.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "dan")
        st.download_button(
            label=f"Unduh CSV: {chosen_csv}",
            data=csv_bytes,
            file_name=f"{safe_slug}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.markdown("**Pratinjau Ringkasan Eksekutif Laporan**")
    tab_r1, tab_r2, tab_r3 = st.tabs(["Ringkasan Cluster", "Evaluasi Model", "Top Rekomendasi Stok"])
    with tab_r1:
        st.dataframe(km_full.summary_df, width="stretch", hide_index=True)
    with tab_r2:
        st.dataframe(pipeline.comparison_df, width="stretch", hide_index=True)
        st.markdown("**Hasil 5-Fold Cross Validation (Bebas Leakage)**")
        st.dataframe(pipeline.cv_summary_df, width="stretch", hide_index=True)
    with tab_r3:
        st.dataframe(stock_df.head(20), width="stretch", hide_index=True)
