"""Leak-free K-Means clustering, Naive Bayes, and XGBoost classification pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

FEATURE_COLS = ["Menu", "Kategori_Menu", "Kategori_Waktu", "Jenis_Hari"]
DEMAND_CLASSES = ["Rendah", "Sedang", "Tinggi"]
CLASS_TO_IDX = {name: i for i, name in enumerate(DEMAND_CLASSES)}
IDX_TO_CLASS = {i: name for i, name in enumerate(DEMAND_CLASSES)}


@dataclass
class KMeansFullResult:
    """Results from descriptive K-Means clustering on all 342 combinations."""

    labeled_df: pd.DataFrame
    summary_df: pd.DataFrame
    elbow_df: pd.DataFrame
    centroids_df: pd.DataFrame
    silhouette_k3: float
    inertia_k3: float


@dataclass
class ModelMetrics:
    """Evaluation metrics and predictions for a single classifier."""

    name: str
    accuracy: float
    precision_macro: float
    precision_weighted: float
    recall_macro: float
    recall_weighted: float
    f1_macro: float
    f1_weighted: float
    confusion_matrix: np.ndarray
    per_class_df: pd.DataFrame
    y_pred: np.ndarray
    y_proba: np.ndarray


@dataclass
class ClassificationPipelineResult:
    """Complete leak-free train/test split, clustering, and classifier results."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    train_cluster_summary: pd.DataFrame
    test_cluster_summary: pd.DataFrame
    train_centroids_df: pd.DataFrame
    nb_metrics: ModelMetrics
    xgb_metrics: ModelMetrics
    comparison_df: pd.DataFrame
    test_eval_df: pd.DataFrame
    cv_summary_df: pd.DataFrame
    xgb_feature_importance_detail: pd.DataFrame
    xgb_feature_importance_grouped: pd.DataFrame
    # Trained artifacts for interactive simulation
    ord_encoder: OrdinalEncoder
    ohe_encoder: OneHotEncoder
    nb_model: CategoricalNB
    xgb_model: XGBClassifier
    train_scaler: StandardScaler
    train_kmeans: KMeans
    train_label_map: Dict[int, str]


def _fit_ordered_kmeans(
    qty_values: np.ndarray, n_clusters: int = 3, random_state: int = 42
) -> Tuple[StandardScaler, KMeans, Dict[int, str], np.ndarray]:
    """Fit StandardScaler + KMeans on Total_Qty and order labels Rendah < Sedang < Tinggi."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(qty_values)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    raw_clusters = km.fit_predict(scaled)

    # Order cluster IDs by centroid mean on original Total_Qty scale
    centroids_orig = scaler.inverse_transform(km.cluster_centers_).flatten()
    ordered_ids = np.argsort(centroids_orig)
    label_names = DEMAND_CLASSES if n_clusters == 3 else [f"Cluster {i+1}" for i in range(n_clusters)]
    label_map = {int(old_id): label_names[rank] for rank, old_id in enumerate(ordered_ids)}
    labels = np.array([label_map[int(c)] for c in raw_clusters])
    return scaler, km, label_map, labels


def _predict_ordered_kmeans(
    qty_values: np.ndarray,
    scaler: StandardScaler,
    km: KMeans,
    label_map: Dict[int, str],
) -> np.ndarray:
    """Assign demand labels to unseen samples using training-fitted scaler & K-Means."""
    scaled = scaler.transform(qty_values)
    raw_clusters = km.predict(scaled)
    return np.array([label_map[int(c)] for c in raw_clusters])


def _summarize_clusters(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Compute summary statistics per ordered demand cluster."""
    summary = (
        df.groupby(label_col, as_index=False)
        .agg(
            Jumlah_Kombinasi=("Total_Qty", "count"),
            Total_Porsi=("Total_Qty", "sum"),
            Min_Porsi=("Total_Qty", "min"),
            Rata_Porsi=("Total_Qty", "mean"),
            Median_Porsi=("Total_Qty", "median"),
            Max_Porsi=("Total_Qty", "max"),
            Rata_Frekuensi=("Frekuensi_Transaksi", "mean"),
        )
    )
    summary[label_col] = pd.Categorical(
        summary[label_col], categories=DEMAND_CLASSES, ordered=True
    )
    summary = summary.sort_values(label_col).reset_index(drop=True)
    summary["Proporsi (%)"] = (
        summary["Jumlah_Kombinasi"] / summary["Jumlah_Kombinasi"].sum() * 100
    ).round(2)
    summary["Rata_Porsi"] = summary["Rata_Porsi"].round(2)
    summary["Rata_Frekuensi"] = summary["Rata_Frekuensi"].round(2)
    return summary


def run_kmeans_full(agg_df: pd.DataFrame, random_state: int = 42) -> KMeansFullResult:
    """Run descriptive K-Means clustering (k=3) and Elbow/Silhouette diagnostics."""
    qty_matrix = agg_df[["Total_Qty"]].to_numpy(dtype=float)

    # Elbow and Silhouette evaluation for k = 2..8
    scaler_diag = StandardScaler()
    scaled_diag = scaler_diag.fit_transform(qty_matrix)
    elbow_rows = []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels_k = km_k.fit_predict(scaled_diag)
        sil_k = silhouette_score(scaled_diag, labels_k)
        elbow_rows.append(
            {
                "k": k,
                "Inertia": float(km_k.inertia_),
                "Silhouette_Score": float(sil_k),
            }
        )
    elbow_df = pd.DataFrame(elbow_rows)

    scaler, km, label_map, labels = _fit_ordered_kmeans(
        qty_matrix, n_clusters=3, random_state=random_state
    )
    labeled_df = agg_df.copy()
    labeled_df["Tingkat_Permintaan"] = pd.Categorical(
        labels, categories=DEMAND_CLASSES, ordered=True
    )
    labeled_df = labeled_df.sort_values(
        ["Total_Qty", "Frekuensi_Transaksi"], ascending=[False, False]
    ).reset_index(drop=True)

    summary_df = _summarize_clusters(labeled_df, "Tingkat_Permintaan")
    centroids_orig = scaler.inverse_transform(km.cluster_centers_).flatten()
    centroids_df = pd.DataFrame(
        [
            {
                "Cluster_ID_Asli": int(cid),
                "Tingkat_Permintaan": label_map[int(cid)],
                "Centroid_Total_Qty": round(float(centroids_orig[cid]), 2),
            }
            for cid in label_map
        ]
    )
    centroids_df["Tingkat_Permintaan"] = pd.Categorical(
        centroids_df["Tingkat_Permintaan"], categories=DEMAND_CLASSES, ordered=True
    )
    centroids_df = centroids_df.sort_values("Tingkat_Permintaan").reset_index(drop=True)

    sil_k3 = float(elbow_df.loc[elbow_df["k"] == 3, "Silhouette_Score"].iloc[0])
    inertia_k3 = float(elbow_df.loc[elbow_df["k"] == 3, "Inertia"].iloc[0])

    return KMeansFullResult(
        labeled_df=labeled_df,
        summary_df=summary_df,
        elbow_df=elbow_df,
        centroids_df=centroids_df,
        silhouette_k3=sil_k3,
        inertia_k3=inertia_k3,
    )


def _encode_ordinal_safe(
    ord_enc: OrdinalEncoder, df: pd.DataFrame, fit: bool = False
) -> Tuple[np.ndarray, List[int]]:
    """Encode categorical features safely with an extra bucket for unseen values."""
    if fit:
        arr = ord_enc.fit_transform(df[FEATURE_COLS]).astype(int)
    else:
        arr = ord_enc.transform(df[FEATURE_COLS]).astype(int)

    min_categories = [len(cats) + 1 for cats in ord_enc.categories_]
    # Map any unknown (-1) to the reserved extra category index len(cats)
    for col_idx, cats in enumerate(ord_enc.categories_):
        unknown_mask = arr[:, col_idx] < 0
        if np.any(unknown_mask):
            arr[unknown_mask, col_idx] = len(cats)
    return arr, min_categories


def _compute_metrics(
    name: str, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> ModelMetrics:
    """Compute classification metrics and per-class report."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=DEMAND_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for cls_name in DEMAND_CLASSES:
        row = report[cls_name]
        per_class_rows.append(
            {
                "Kelas": cls_name,
                "Precision": round(float(row["precision"]), 4),
                "Recall": round(float(row["recall"]), 4),
                "F1-Score": round(float(row["f1-score"]), 4),
                "Support": int(row["support"]),
            }
        )

    return ModelMetrics(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        precision_weighted=float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        recall_macro=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        recall_weighted=float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_weighted=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        confusion_matrix=cm,
        per_class_df=pd.DataFrame(per_class_rows),
        y_pred=y_pred,
        y_proba=y_proba,
    )


def run_classification_pipeline(
    agg_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    nb_alpha: float = 1.0,
    xgb_n_estimators: int = 150,
    xgb_max_depth: int = 4,
    xgb_learning_rate: float = 0.10,
) -> ClassificationPipelineResult:
    """Execute leak-free Train/Test split -> Train K-Means -> NB & XGBoost training & eval."""
    # 1. Split raw combinations BEFORE clustering to prevent any data leakage
    train_df, test_df = train_test_split(
        agg_df, test_size=test_size, random_state=random_state, shuffle=True
    )
    train_df = train_df.copy().reset_index(drop=True)
    test_df = test_df.copy().reset_index(drop=True)

    # 2. Fit K-Means ONLY on training Total_Qty, then label testing via trained K-Means
    train_scaler, train_km, train_lmap, train_labels = _fit_ordered_kmeans(
        train_df[["Total_Qty"]].to_numpy(dtype=float),
        n_clusters=3,
        random_state=random_state,
    )
    test_labels = _predict_ordered_kmeans(
        test_df[["Total_Qty"]].to_numpy(dtype=float),
        train_scaler,
        train_km,
        train_lmap,
    )

    train_df["Tingkat_Permintaan"] = pd.Categorical(
        train_labels, categories=DEMAND_CLASSES, ordered=True
    )
    test_df["Tingkat_Permintaan"] = pd.Categorical(
        test_labels, categories=DEMAND_CLASSES, ordered=True
    )

    train_cluster_summary = _summarize_clusters(train_df, "Tingkat_Permintaan")
    test_cluster_summary = _summarize_clusters(test_df, "Tingkat_Permintaan")

    centroids_orig = train_scaler.inverse_transform(train_km.cluster_centers_).flatten()
    train_centroids_df = pd.DataFrame(
        [
            {
                "Cluster_ID_Asli": int(cid),
                "Tingkat_Permintaan": train_lmap[int(cid)],
                "Centroid_Training_Qty": round(float(centroids_orig[cid]), 2),
            }
            for cid in train_lmap
        ]
    )
    train_centroids_df["Tingkat_Permintaan"] = pd.Categorical(
        train_centroids_df["Tingkat_Permintaan"], categories=DEMAND_CLASSES, ordered=True
    )
    train_centroids_df = train_centroids_df.sort_values("Tingkat_Permintaan").reset_index(
        drop=True
    )

    y_train = train_df["Tingkat_Permintaan"].astype(str).map(CLASS_TO_IDX).to_numpy()
    y_test = test_df["Tingkat_Permintaan"].astype(str).map(CLASS_TO_IDX).to_numpy()

    # 3. Naive Bayes (CategoricalNB for pure categorical features)
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train_ord, min_cats = _encode_ordinal_safe(ord_enc, train_df, fit=True)
    X_test_ord, _ = _encode_ordinal_safe(ord_enc, test_df, fit=False)

    nb_model = CategoricalNB(min_categories=min_cats, alpha=nb_alpha)
    nb_model.fit(X_train_ord, y_train)
    nb_pred = nb_model.predict(X_test_ord)
    nb_proba = nb_model.predict_proba(X_test_ord)
    nb_metrics = _compute_metrics("Naïve Bayes (CategoricalNB)", y_test, nb_pred, nb_proba)

    # 4. XGBoost Classifier (OneHotEncoded categorical features)
    ohe_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train_ohe = ohe_enc.fit_transform(train_df[FEATURE_COLS])
    X_test_ohe = ohe_enc.transform(test_df[FEATURE_COLS])

    xgb_model = XGBClassifier(
        n_estimators=xgb_n_estimators,
        max_depth=xgb_max_depth,
        learning_rate=xgb_learning_rate,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        eval_metric="mlogloss",
    )
    xgb_model.fit(X_train_ohe, y_train)
    xgb_pred = xgb_model.predict(X_test_ohe)
    xgb_proba = xgb_model.predict_proba(X_test_ohe)
    xgb_metrics = _compute_metrics("XGBoost Classifier", y_test, xgb_pred, xgb_proba)

    # 5. Model Comparison Table
    comparison_df = pd.DataFrame(
        [
            {
                "Model": m.name,
                "Accuracy": round(m.accuracy * 100, 2),
                "Precision (Macro)": round(m.precision_macro * 100, 2),
                "Precision (Weighted)": round(m.precision_weighted * 100, 2),
                "Recall (Macro)": round(m.recall_macro * 100, 2),
                "Recall (Weighted)": round(m.recall_weighted * 100, 2),
                "F1-Score (Macro)": round(m.f1_macro * 100, 2),
                "F1-Score (Weighted)": round(m.f1_weighted * 100, 2),
            }
            for m in (nb_metrics, xgb_metrics)
        ]
    )

    # 6. Detailed Test Evaluation DataFrame
    test_eval_df = test_df[
        ["Menu", "Kategori_Menu", "Kategori_Waktu", "Jenis_Hari", "Total_Qty", "Frekuensi_Transaksi"]
    ].copy()
    test_eval_df["Label_Aktual_KMeans"] = test_df["Tingkat_Permintaan"].astype(str)
    test_eval_df["Prediksi_Naive_Bayes"] = [IDX_TO_CLASS[int(i)] for i in nb_pred]
    test_eval_df["Conf_NB (%)"] = (np.max(nb_proba, axis=1) * 100).round(1)
    test_eval_df["Status_NB"] = np.where(
        test_eval_df["Label_Aktual_KMeans"] == test_eval_df["Prediksi_Naive_Bayes"],
        "Benar",
        "Salah",
    )
    test_eval_df["Prediksi_XGBoost"] = [IDX_TO_CLASS[int(i)] for i in xgb_pred]
    test_eval_df["Conf_XGB (%)"] = (np.max(xgb_proba, axis=1) * 100).round(1)
    test_eval_df["Status_XGB"] = np.where(
        test_eval_df["Label_Aktual_KMeans"] == test_eval_df["Prediksi_XGBoost"],
        "Benar",
        "Salah",
    )

    # 7. Feature Importance (Encoded Detail + Grouped by 4 Original Features)
    ohe_names = ohe_enc.get_feature_names_out(FEATURE_COLS)
    importances = xgb_model.feature_importances_
    fi_rows = []
    for raw_name, imp in zip(ohe_names, importances):
        group = next((fc for fc in FEATURE_COLS if raw_name.startswith(fc + "_")), raw_name)
        val_name = raw_name[len(group) + 1 :] if raw_name.startswith(group + "_") else raw_name
        fi_rows.append(
            {
                "Fitur_Asli": group,
                "Kategori_Nilai": val_name,
                "Nama_Encoded": raw_name,
                "Importance": float(imp),
                "Importance (%)": round(float(imp) * 100, 2),
            }
        )
    xgb_fi_detail = (
        pd.DataFrame(fi_rows)
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    group_label_map = {
        "Menu": "Nama Menu",
        "Kategori_Menu": "Kategori Menu",
        "Kategori_Waktu": "Kategori Waktu",
        "Jenis_Hari": "Jenis Hari",
    }
    xgb_fi_grouped = (
        xgb_fi_detail.groupby("Fitur_Asli", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    xgb_fi_grouped["Fitur"] = xgb_fi_grouped["Fitur_Asli"].map(group_label_map)
    xgb_fi_grouped["Kontribusi (%)"] = (xgb_fi_grouped["Importance"] * 100).round(2)

    # 8. Leak-Free 5-Fold Cross Validation
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_rows = []
    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(agg_df), start=1):
        f_tr = agg_df.iloc[tr_idx].copy().reset_index(drop=True)
        f_val = agg_df.iloc[val_idx].copy().reset_index(drop=True)

        sc_f, km_f, lmap_f, y_tr_lbl = _fit_ordered_kmeans(
            f_tr[["Total_Qty"]].to_numpy(dtype=float), n_clusters=3, random_state=random_state
        )
        y_val_lbl = _predict_ordered_kmeans(
            f_val[["Total_Qty"]].to_numpy(dtype=float), sc_f, km_f, lmap_f
        )
        y_tr_f = np.array([CLASS_TO_IDX[lbl] for lbl in y_tr_lbl])
        y_val_f = np.array([CLASS_TO_IDX[lbl] for lbl in y_val_lbl])

        oe_f = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_tr_o, mc_f = _encode_ordinal_safe(oe_f, f_tr, fit=True)
        X_val_o, _ = _encode_ordinal_safe(oe_f, f_val, fit=False)
        nb_f = CategoricalNB(min_categories=mc_f, alpha=nb_alpha)
        nb_f.fit(X_tr_o, y_tr_f)
        nb_p = nb_f.predict(X_val_o)

        ohe_f = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr_h = ohe_f.fit_transform(f_tr[FEATURE_COLS])
        X_val_h = ohe_f.transform(f_val[FEATURE_COLS])
        xgb_f = XGBClassifier(
            n_estimators=xgb_n_estimators,
            max_depth=xgb_max_depth,
            learning_rate=xgb_learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            eval_metric="mlogloss",
        )
        xgb_f.fit(X_tr_h, y_tr_f)
        xgb_p = xgb_f.predict(X_val_h)

        cv_rows.append(
            {
                "Fold": f"Fold {fold_idx}",
                "NB_Accuracy (%)": round(accuracy_score(y_val_f, nb_p) * 100, 2),
                "NB_F1_Weighted (%)": round(
                    f1_score(y_val_f, nb_p, average="weighted", zero_division=0) * 100, 2
                ),
                "XGB_Accuracy (%)": round(accuracy_score(y_val_f, xgb_p) * 100, 2),
                "XGB_F1_Weighted (%)": round(
                    f1_score(y_val_f, xgb_p, average="weighted", zero_division=0) * 100, 2
                ),
            }
        )
    cv_summary_df = pd.DataFrame(cv_rows)

    return ClassificationPipelineResult(
        train_df=train_df,
        test_df=test_df,
        train_cluster_summary=train_cluster_summary,
        test_cluster_summary=test_cluster_summary,
        train_centroids_df=train_centroids_df,
        nb_metrics=nb_metrics,
        xgb_metrics=xgb_metrics,
        comparison_df=comparison_df,
        test_eval_df=test_eval_df,
        cv_summary_df=cv_summary_df,
        xgb_feature_importance_detail=xgb_fi_detail,
        xgb_feature_importance_grouped=xgb_fi_grouped,
        ord_encoder=ord_enc,
        ohe_encoder=ohe_enc,
        nb_model=nb_model,
        xgb_model=xgb_model,
        train_scaler=train_scaler,
        train_kmeans=train_km,
        train_label_map=train_lmap,
    )


def predict_combination_demand(
    pipeline: ClassificationPipelineResult,
    menu: str,
    kategori_menu: str,
    kategori_waktu: str,
    jenis_hari: str,
) -> Dict[str, object]:
    """Predict demand tier and class probabilities for a single menu-time-day scenario."""
    input_df = pd.DataFrame(
        [
            {
                "Menu": menu,
                "Kategori_Menu": kategori_menu,
                "Kategori_Waktu": kategori_waktu,
                "Jenis_Hari": jenis_hari,
            }
        ]
    )

    X_ord, _ = _encode_ordinal_safe(pipeline.ord_encoder, input_df, fit=False)
    nb_idx = int(pipeline.nb_model.predict(X_ord)[0])
    nb_proba = pipeline.nb_model.predict_proba(X_ord)[0]

    X_ohe = pipeline.ohe_encoder.transform(input_df[FEATURE_COLS])
    xgb_idx = int(pipeline.xgb_model.predict(X_ohe)[0])
    xgb_proba = pipeline.xgb_model.predict_proba(X_ohe)[0]

    return {
        "nb_label": IDX_TO_CLASS[nb_idx],
        "nb_proba": {cls: float(p) for cls, p in zip(DEMAND_CLASSES, nb_proba)},
        "xgb_label": IDX_TO_CLASS[xgb_idx],
        "xgb_proba": {cls: float(p) for cls, p in zip(DEMAND_CLASSES, xgb_proba)},
    }
