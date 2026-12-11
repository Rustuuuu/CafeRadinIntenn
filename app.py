"""Main Streamlit BI & ML Dashboard for Cafe Pantai Raden Intan."""

from __future__ import annotations

import streamlit as st

from src.chatbot import render_chatbot
from src.data_pipeline import DatasetBundle, load_and_preprocess_data
from src.modeling import (
    ClassificationPipelineResult,
    KMeansFullResult,
    run_classification_pipeline,
    run_kmeans_full,
)
from src.pages_bi import (
    render_analisis_menu,
    render_data_transaksi,
    render_eksplorasi_data,
    render_overview,
    render_pola_waktu,
)
from src.pages_ml import (
    render_evaluasi_page,
    render_kmeans_page,
    render_laporan_page,
    render_naive_bayes_page,
    render_prediksi_page,
    render_rekomendasi_page,
    render_xgboost_page,
)
from src.styles import get_logo_path, inject_custom_css, render_hero_banner, render_sidebar_brand

DASHBOARD_TITLE = (
    "Visualisasi dan Klasifikasi Tingkat Permintaan Menu Kuliner di Cafe Pantai Raden Intan "
    "Berdasarkan Kategori Waktu dan Jenis Hari Menggunakan K-Means Clustering, Naïve Bayes, dan XGBoost"
)

PAGES = [
    "Overview",
    "Data Transaksi",
    "Eksplorasi Data",
    "Analisis Pola Waktu",
    "Analisis Menu",
    "K-Means Clustering",
    "Naïve Bayes",
    "XGBoost",
    "Evaluasi Model",
    "Prediksi Permintaan",
    "Rekomendasi Stok dan Promosi",
    "Laporan",
]


PAGE_ICONS = {
    "Overview": "🏖️",
    "Data Transaksi": "🧾",
    "Eksplorasi Data": "🔎",
    "Analisis Pola Waktu": "⏰",
    "Analisis Menu": "🍹",
    "K-Means Clustering": "🎯",
    "Naïve Bayes": "🧮",
    "XGBoost": "🚀",
    "Evaluasi Model": "📈",
    "Prediksi Permintaan": "🔮",
    "Rekomendasi Stok dan Promosi": "📦",
    "Laporan": "📑",
}


@st.cache_data(show_spinner="Memuat dan memproses 3.000 transaksi...")
def get_dataset() -> DatasetBundle:
    return load_and_preprocess_data()


@st.cache_data(show_spinner="Menjalankan K-Means Clustering pada 342 kombinasi...")
def get_kmeans_full(_agg_df) -> KMeansFullResult:
    return run_kmeans_full(_agg_df, random_state=42)


@st.cache_resource(show_spinner="Melatih pipeline bebas data leakage (K-Means + Naïve Bayes + XGBoost)...")
def get_classification_pipeline(
    _agg_df,
    test_size: float,
    random_state: int,
    nb_alpha: float,
    xgb_n_estimators: int,
    xgb_max_depth: int,
    xgb_learning_rate: float,
) -> ClassificationPipelineResult:
    return run_classification_pipeline(
        _agg_df,
        test_size=test_size,
        random_state=random_state,
        nb_alpha=nb_alpha,
        xgb_n_estimators=xgb_n_estimators,
        xgb_max_depth=xgb_max_depth,
        xgb_learning_rate=xgb_learning_rate,
    )


def main() -> None:
    logo_path = get_logo_path()
    st.set_page_config(
        page_title="Cafe Pantai Raden Intan — BI & Demand Classification",
        page_icon=logo_path if logo_path else "📊",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_custom_css()

    bundle = get_dataset()
    km_full = get_kmeans_full(bundle.agg_df)

    # Sidebar Navigation & Model Configuration
    with st.sidebar:
        render_sidebar_brand()
        st.divider()

        selected_page = st.radio(
            "Navigasi Halaman",
            PAGES,
            index=0,
            format_func=lambda page: f"{PAGE_ICONS.get(page, '•')}  {page}",
        )

        st.divider()
        with st.expander("Konfigurasi Model ML (Opsional)", expanded=False):
            test_size = st.slider("Proporsi Data Testing", 0.15, 0.35, 0.20, 0.05)
            random_state = st.number_input("Random Seed", min_value=0, max_value=999, value=42, step=1)
            nb_alpha = st.slider("Naïve Bayes Alpha (Laplace)", 0.1, 3.0, 1.0, 0.1)
            xgb_n_estimators = st.slider("XGBoost n_estimators", 50, 300, 150, 25)
            xgb_max_depth = st.slider("XGBoost max_depth", 2, 8, 4, 1)
            xgb_learning_rate = st.slider("XGBoost learning_rate", 0.02, 0.30, 0.10, 0.02)

        audit = bundle.audit_info
        st.info(
            f"**Dataset Aktif:** `{audit['file_name']}`\n\n"
            f"- **{audit['n_transactions']:,}** Transaksi\n"
            f"- **{audit['n_unique_menus']}** Menu Unik | **{audit['n_categories']}** Kategori\n"
            f"- **{audit['n_actual_combinations']}/{audit['n_possible_combinations']}** Kombinasi Aktual\n"
            f"- Periode: `{audit['date_min']}` s.d. `{audit['date_max']}`".replace(",", ".")
        )

    pipeline = get_classification_pipeline(
        bundle.agg_df,
        test_size=float(test_size),
        random_state=int(random_state),
        nb_alpha=float(nb_alpha),
        xgb_n_estimators=int(xgb_n_estimators),
        xgb_max_depth=int(xgb_max_depth),
        xgb_learning_rate=float(xgb_learning_rate),
    )

    render_hero_banner(
        title=DASHBOARD_TITLE,
        subtitle=(
            f"Dashboard analitik terintegrasi berbasis {bundle.audit_info['n_transactions']:_} transaksi aktual "
            f"({bundle.audit_info['total_qty_sold']:_} porsi terjual, {bundle.audit_info['n_unique_menus']} menu unik, "
            f"{bundle.audit_info['n_actual_combinations']} kombinasi aktual dari {bundle.audit_info['n_possible_combinations']} kemungkinan)."
        ).replace("_", "."),
        badge="Universitas Teknokrat Indonesia • Cafe Pantai Raden Intan",
    )

    render_chatbot(bundle, km_full, pipeline)

    if selected_page == "Overview":
        render_overview(bundle, km_full, pipeline)
    elif selected_page == "Data Transaksi":
        render_data_transaksi(bundle)
    elif selected_page == "Eksplorasi Data":
        render_eksplorasi_data(bundle)
    elif selected_page == "Analisis Pola Waktu":
        render_pola_waktu(bundle)
    elif selected_page == "Analisis Menu":
        render_analisis_menu(bundle)
    elif selected_page == "K-Means Clustering":
        render_kmeans_page(km_full, pipeline)
    elif selected_page == "Naïve Bayes":
        render_naive_bayes_page(pipeline, float(nb_alpha))
    elif selected_page == "XGBoost":
        render_xgboost_page(pipeline, int(xgb_n_estimators), int(xgb_max_depth), float(xgb_learning_rate))
    elif selected_page == "Evaluasi Model":
        render_evaluasi_page(pipeline)
    elif selected_page == "Prediksi Permintaan":
        render_prediksi_page(bundle, km_full, pipeline)
    elif selected_page == "Rekomendasi Stok dan Promosi":
        render_rekomendasi_page(bundle, km_full)
    elif selected_page == "Laporan":
        render_laporan_page(bundle, km_full, pipeline)


if __name__ == "__main__":
    main()
