"""Asisten dashboard berbasis aturan: semua jawaban dihitung dari dataset (tanpa API eksternal)."""

from __future__ import annotations

import difflib
import re

import streamlit as st

from src.recommendations import build_stock_recommendations, extract_top_menu_bundles

TIMES = ["Pagi", "Siang", "Sore", "Malam"]
SUGGESTIONS = ["Menu terlaris", "Total omzet", "Jam paling ramai", "Akurasi model"]
GREETING = (
    "Halo! Saya asisten dashboard. Tanyakan soal menu terlaris atau kurang laku, omzet, "
    "jam ramai, rekomendasi stok, paket bundling, akurasi model, atau ketik nama menu."
)


def _num(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def _has(text: str, *words: str) -> bool:
    return any(re.search(rf"\b{re.escape(w)}", text) for w in words)


def _find_menu(text: str, menus: list[str]) -> str | None:
    for m in sorted(menus, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(m.lower())}(?!\w)", text):
            return m
    close = difflib.get_close_matches(text, [m.lower() for m in menus], n=1, cutoff=0.8)
    return next((m for m in menus if close and m.lower() == close[0]), None)


def answer(question: str, bundle, km_full, pipeline) -> str:
    """Return a Markdown answer for an Indonesian question about the dashboard."""
    q = re.sub(r"[?!.,]+", " ", question.lower()).strip()
    items, raw, audit = bundle.items_df, bundle.raw_df, bundle.audit_info

    time = next((t for t in TIMES if _has(q, t.lower())), None)
    day = "Weekend" if _has(q, "weekend", "akhir pekan", "sabtu", "hari minggu") else (
        "Weekday" if _has(q, "weekday", "hari kerja") else None)
    category = next((c for c in sorted(items["Kategori_Menu"].dropna().unique(), key=len, reverse=True)
                     if _has(q, c.lower())), None)

    sub = items
    for col, val in (("Kategori_Waktu", time), ("Jenis_Hari", day), ("Kategori_Menu", category)):
        if val:
            sub = sub[sub[col] == val]
    scope = " ".join(x for x in (category, time and f"waktu {time}", day) if x) or "seluruh data"

    if _has(q, "akurasi", "accuracy", "model terbaik", "evaluasi", "f1"):
        nb, xgb = pipeline.nb_metrics, pipeline.xgb_metrics
        best = "XGBoost" if xgb.accuracy >= nb.accuracy else "Naïve Bayes"
        return (f"- Naïve Bayes: akurasi **{nb.accuracy:.2%}**, F1 {nb.f1_weighted:.2%}\n"
                f"- XGBoost: akurasi **{xgb.accuracy:.2%}**, F1 {xgb.f1_weighted:.2%}\n\n"
                f"Pada pembagian data saat ini, **{best}** lebih akurat.")
    if _has(q, "k-means", "kmeans", "cluster", "klaster"):
        rows = "\n".join(f"- {r.Tingkat_Permintaan}: {r.Jumlah_Kombinasi} kombinasi"
                         for r in km_full.summary_df.itertuples())
        return f"K-Means mengelompokkan kombinasi menu, waktu, dan jenis hari menurut tingkat permintaan:\n{rows}"
    if _has(q, "naive", "naïve", "bayes"):
        return "Naïve Bayes memprediksi tingkat permintaan dari peluang tiap fitur. Detailnya ada di halaman **Naïve Bayes**."
    if _has(q, "xgboost"):
        return "XGBoost memprediksi tingkat permintaan dengan gabungan banyak pohon keputusan. Detailnya ada di halaman **XGBoost**."
    if _has(q, "bundling", "paket", "pasangan", "dibeli bersama"):
        pairs = extract_top_menu_bundles(sub, top_n=3)
        if pairs.empty:
            return "Belum ada pasangan menu untuk filter tersebut."
        return f"Pasangan yang paling sering dibeli bersama ({scope}):\n" + "\n".join(
            f"- {r.Menu_1} + {r.Menu_2}: {r.Frekuensi_Bersamaan} transaksi" for r in pairs.itertuples())
    if _has(q, "stok", "persiapan", "rekomendasi", "promo"):
        rec = build_stock_recommendations(km_full.labeled_df, audit)
        for col, val in (("Kategori_Waktu", time), ("Jenis_Hari", day), ("Kategori_Menu", category)):
            if val:
                rec = rec[rec[col] == val]
        if _has(q, "promo"):
            rec = rec.sort_values("Total_Qty")
        return "\n".join(
            f"- **{r.Menu}** ({r.Kategori_Waktu}, {r.Jenis_Hari}): siapkan {r.Target_Persiapan_Harian} porsi/hari. "
            f"{r.Strategi_Promosi}" for r in rec.head(5).itertuples()
        ) + "\n\nSelengkapnya di halaman **Rekomendasi Stok dan Promosi**."

    menu = _find_menu(q, list(items["Menu"].unique()))
    if menu:
        m = sub[sub["Menu"] == menu]
        if m.empty:
            return f"**{menu}** tidak terjual pada {scope}."
        return (f"**{menu}** ({scope}): **{_num(m['Qty'].sum())} porsi** dari {_num(m['Nomor'].nunique())} transaksi. "
                f"Paling laku pada waktu **{m.groupby('Kategori_Waktu')['Qty'].sum().idxmax()}**.")

    low = _has(q, "kurang laku", "tidak laku", "sepi", "terendah", "paling sedikit")
    if _has(q, "ramai", "sepi", "sibuk", "puncak") or (_has(q, "jam") and not _has(q, "menu")):
        by = sub.groupby("Jam")["Nomor"].nunique()
        hour = by.idxmin() if low else by.idxmax()
        return (f"Jam {'paling sepi' if low else 'paling ramai'} ({scope}): "
                f"**{hour:02d}.00–{hour:02d}.59**, dengan {_num(by[hour])} transaksi.")
    if _has(q, "omzet", "pendapatan", "penjualan total", "total penjualan", "revenue"):
        tx = raw
        for col, val in (("Kategori_Waktu", time), ("Jenis_Hari", day)):
            if val:
                tx = tx[tx[col] == val]
        note = "\n\nOmzet tercatat per transaksi, jadi tidak bisa dipecah per kategori." if category else ""
        label = " ".join(x for x in (time and f"waktu {time}", day) if x) or "seluruh data"
        return (f"Omzet ({label}): **Rp {_num(tx['Total Harga'].sum())}** dari {_num(len(tx))} transaksi, "
                f"rata-rata Rp {_num(tx['Total Harga'].mean())}.{note}")
    if low or _has(q, "laris", "terlaris", "laku", "terfavorit", "terpopuler", "favorit", "populer", "top", "menu terbaik"):
        top = sub.groupby("Menu")["Qty"].sum().sort_values(ascending=low).head(5)
        return f"5 menu {'kurang laku' if low else 'terlaris'} ({scope}):\n" + "\n".join(
            f"{i}. {name}: {_num(v)} porsi" for i, (name, v) in enumerate(top.items(), 1))
    if _has(q, "transaksi", "porsi", "terjual", "berapa menu", "jumlah menu"):
        return (f"Data {scope}: **{_num(sub['Nomor'].nunique())} transaksi**, **{_num(sub['Qty'].sum())} porsi**, "
                f"{sub['Menu'].nunique()} menu.")
    if _has(q, "periode", "dataset", "data"):
        return f"Data mencakup {audit['date_min']} s.d. {audit['date_max']}, {_num(audit['n_transactions'])} transaksi."
    if _has(q, "kampus", "universitas", "teknokrat"):
        return "Dashboard ini adalah proyek Visualisasi Data di **Universitas Teknokrat Indonesia**."
    if _has(q, "halo", "hai", "hello", "bantuan", "help", "bisa apa"):
        return GREETING
    return ("Maaf, saya belum paham pertanyaan itu. Coba: *menu terlaris malam weekend*, *total omzet*, "
            "*rekomendasi stok pagi*, atau *paket bundling*.")


def _ask(question: str, bundle, km_full, pipeline) -> None:
    st.session_state.chat += [("user", question), ("assistant", answer(question, bundle, km_full, pipeline))]


@st.fragment
def render_chatbot(bundle, km_full, pipeline) -> None:
    """Floating chat button, visible on every page."""
    st.session_state.setdefault("chat", [("assistant", GREETING)])
    args = (bundle, km_full, pipeline)
    with st.container(key="chatbot"):
        with st.popover("Tanya Asisten", icon=":material/chat:"):
            st.markdown("**Asisten Dashboard**")
            with st.container(height=190):
                for role, text in st.session_state.chat:
                    with st.chat_message(role):
                        st.markdown(text)
            cols = st.columns(2)
            for i, s in enumerate(SUGGESTIONS):
                cols[i % 2].button(s, key=f"chat_s{i}", width="stretch", on_click=_ask, args=(s, *args))
            st.chat_input(
                "Tulis pertanyaan...", key="chat_input",
                on_submit=lambda: _ask(st.session_state.chat_input, *args),
            )
