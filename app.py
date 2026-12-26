
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="Credit Card Fraud Detection | CTGAN vs SMOTE-ENN",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
:root {
    --primary: #2563eb;
    --deep: #102a56;
    --soft: #eff6ff;
}

.stApp {
    background: #f5f8fd;
}

[data-testid="stSidebar"] {
    background: #edf4ff;
    border-right: 1px solid #dbe7f7;
}

.block-container {
    padding-top: 1.7rem;
    padding-bottom: 2.5rem;
}

.hero {
    background: linear-gradient(115deg, #102a56, #2563eb);
    padding: 1.5rem 1.7rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.2rem;
}

.hero h1 {
    color: white;
    font-size: 1.8rem;
    margin: 0 0 .35rem 0;
}

.hero p {
    color: #dbeafe;
    margin: 0;
}

.metric-card {
    background: white;
    border: 1px solid #e3ebf5;
    border-radius: 13px;
    padding: 1rem 1.1rem;
    box-shadow: 0 2px 8px rgba(20,55,100,.04);
}

.metric-label {
    color: #64748b;
    font-size: .83rem;
}

.metric-value {
    color: #102a56;
    font-size: 1.55rem;
    font-weight: 750;
    margin-top: .2rem;
}

.section-note {
    color: #64748b;
    font-size: .9rem;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e3ebf5;
    padding: 13px 15px;
    border-radius: 12px;
}

.stButton button,
.stDownloadButton button {
    border-radius: 9px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. MEMUAT DATA EKSPERIMEN DARI GITHUB REPOSITORY
# ============================================================

@st.cache_data
def load_data():

    file_paths = {
        "results": DATA_DIR / "revised_experiment_results.csv",
        "ratios": DATA_DIR / "revised_class_distribution.csv",
        "diagnostics": DATA_DIR / "revised_ctgan_diagnostics.csv",
        "splits": DATA_DIR / "revised_split_distribution.csv",
        "metadata": DATA_DIR / "experiment_metadata.json",
    }

    missing_files = [
        path.name
        for path in file_paths.values()
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "File berikut belum ditemukan di folder data/: "
            + ", ".join(missing_files)
        )

    results = pd.read_csv(file_paths["results"])
    ratios = pd.read_csv(file_paths["ratios"])
    diagnostics = pd.read_csv(file_paths["diagnostics"])
    splits = pd.read_csv(file_paths["splits"])

    metadata = json.loads(
        file_paths["metadata"].read_text(encoding="utf-8")
    )

    return results, ratios, diagnostics, splits, metadata


try:
    (
        results,
        ratios,
        diagnostics,
        splits,
        metadata
    ) = load_data()

except Exception as exc:
    st.error(f"Data hasil eksperimen tidak dapat dibaca: {exc}")

    st.info(
        "Pastikan seluruh file CSV dan JSON berada di folder data/ "
        "dengan nama file yang sesuai."
    )

    st.stop()


# ============================================================
# 4. VALIDASI KOLOM
# ============================================================

required_result_columns = [
    "Model",
    "Scenario",
    "Method",
    "Average Precision (AP)",
    "ROC-AUC",
    "Precision",
    "Recall",
    "F1",
    "MCC",
    "Threshold",
    "TN",
    "FP",
    "FN",
    "TP",
]

missing_columns = [
    col for col in required_result_columns
    if col not in results.columns
]

if missing_columns:
    st.error(
        "Kolom berikut tidak ditemukan pada "
        "revised_experiment_results.csv: "
        + ", ".join(missing_columns)
    )
    st.stop()


required_ratio_columns = [
    "Scenario",
    "Actual fraud rate",
    "Method",
]

missing_ratio_columns = [
    col for col in required_ratio_columns
    if col not in ratios.columns
]

if missing_ratio_columns:
    st.error(
        "Kolom distribusi kelas tidak lengkap: "
        + ", ".join(missing_ratio_columns)
    )
    st.stop()


required_split_columns = [
    "Subset",
    "Rows",
]

missing_split_columns = [
    col for col in required_split_columns
    if col not in splits.columns
]

if missing_split_columns:
    st.error(
        "Kolom pembagian data tidak lengkap: "
        + ", ".join(missing_split_columns)
    )
    st.stop()


required_diagnostic_columns = [
    "Scenario",
    "Feature",
    "KS statistic",
]

missing_diagnostic_columns = [
    col for col in required_diagnostic_columns
    if col not in diagnostics.columns
]

if missing_diagnostic_columns:
    st.error(
        "Kolom diagnostik CTGAN tidak lengkap: "
        + ", ".join(missing_diagnostic_columns)
    )
    st.stop()


metric_options = [
    "Average Precision (AP)",
    "ROC-AUC",
    "Precision",
    "Recall",
    "F1",
    "MCC",
]

scenario_order = ratios["Scenario"].tolist()


# ============================================================
# 5. SIDEBAR NAVIGASI
# ============================================================

st.sidebar.title("📊 Fraud Detection")
st.sidebar.caption("CTGAN vs SMOTE-ENN")

page = st.sidebar.radio(
    "Navigasi",
    [
        "Ringkasan",
        "Perbandingan Model",
        "Analisis Augmentasi",
        "Diagnostik CTGAN",
        "Data Eksperimen",
        "Tentang Penelitian",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Sumber: output notebook final yang telah dijalankan."
)

st.sidebar.caption(
    "Aplikasi ini hanya menampilkan hasil eksperimen "
    "dan tidak melatih ulang model."
)


# ============================================================
# 6. HEADER UTAMA
# ============================================================

st.markdown("""
<div class="hero">
    <h1>Credit Card Fraud Detection</h1>
    <p>
        Perbandingan strategi augmentasi CTGAN dan SMOTE-ENN
        pada Logistic Regression, Random Forest, dan XGBoost.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 7. HALAMAN RINGKASAN
# ============================================================

if page == "Ringkasan":

    st.subheader("Ringkasan Eksperimen")

    st.caption(
        "Ikhtisar dataset, pembagian data, dan hasil pengujian model."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset setelah cleaning",
        f"{metadata['dataset_rows_after_cleaning']:,}"
    )

    c2.metric(
        "Jumlah fitur",
        str(metadata["features"])
    )

    c3.metric(
        "Skenario",
        str(len(ratios))
    )

    c4.metric(
        "Evaluasi model",
        str(len(results))
    )

    st.markdown("### Pembagian Dataset")

    c1, c2, c3 = st.columns(3)

    for col, subset in zip(
        [c1, c2, c3],
        ["Train", "Validation", "Test (locked)"]
    ):

        selected = splits.loc[
            splits["Subset"] == subset,
            "Rows"
        ]

        if not selected.empty:
            col.metric(
                subset,
                f"{int(selected.iloc[0]):,}"
            )

    left, right = st.columns([1.05, 1])

    with left:

        st.markdown(
            "#### Distribusi kelas dataset setelah cleaning"
        )

        fig, ax = plt.subplots(figsize=(6, 3.5))

        sns.barplot(
            x=["Normal", "Fraud"],
            y=[283253, 473],
            hue=["Normal", "Fraud"],
            palette={
                "Normal": "#3b82f6",
                "Fraud": "#f59e0b"
            },
            legend=False,
            ax=ax,
        )

        ax.set_ylabel("Jumlah transaksi")
        ax.set_xlabel("")
        ax.set_yscale("log")
        ax.set_title("Distribusi kelas (skala log)")

        for patch in ax.patches:
            ax.annotate(
                f"{int(patch.get_height()):,}",
                (
                    patch.get_x() + patch.get_width() / 2,
                    patch.get_height()
                ),
                ha="center",
                va="bottom"
            )

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.markdown(
            "#### Proporsi fraud pada data training"
        )

        fig, ax = plt.subplots(figsize=(7, 3.5))

        sns.barplot(
            data=ratios,
            x="Scenario",
            y="Actual fraud rate",
            ax=ax,
            color="#3b82f6"
        )

        ax.set_ylabel("Proporsi fraud aktual")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=40)

        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x:.0%}")
        )

        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Hasil Terbaik Berdasarkan Metrik")

    best_rows = []

    for metric in metric_options:

        row = results.loc[
            results[metric].idxmax()
        ]

        best_rows.append({
            "Metrik": metric,
            "Model": row["Model"],
            "Skenario": row["Scenario"],
            "Nilai": row[metric],
        })

    best = pd.DataFrame(best_rows)

    st.dataframe(
        best.style.format({"Nilai": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Nilai terbaik dapat berbeda menurut metrik. "
        "AP, ROC-AUC, precision, recall, F1, dan MCC "
        "menggambarkan aspek performa yang tidak sama."
    )


# ============================================================
# 8. HALAMAN PERBANDINGAN MODEL
# ============================================================

elif page == "Perbandingan Model":

    st.subheader("Perbandingan Performa Model")

    f1, f2 = st.columns(2)

    with f1:

        selected_metric = st.selectbox(
            "Metrik evaluasi",
            metric_options,
            index=0
        )

    with f2:

        selected_model = st.multiselect(
            "Pilih model",
            results["Model"].unique().tolist(),
            default=results["Model"].unique().tolist()
        )

    view = results[
        results["Model"].isin(selected_model)
    ].copy()

    if view.empty:

        st.warning("Pilih minimal satu model.")

    else:

        fig, ax = plt.subplots(figsize=(12, 5))

        sns.barplot(
            data=view,
            x="Scenario",
            y=selected_metric,
            hue="Model",
            order=scenario_order,
            ax=ax
        )

        ax.set_title(
            f"{selected_metric} pada setiap skenario"
        )

        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(bottom=0)

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Tabel Hasil Evaluasi")

        optional_cols = [
            "Threshold",
            "TN",
            "FP",
            "FN",
            "TP",
            "Fit seconds",
            "Test prediction seconds",
        ]

        display_cols = [
            col for col in (
                ["Model", "Scenario"] +
                metric_options +
                optional_cols
            )
            if col in view.columns
        ]

        st.dataframe(
            view[display_cols].sort_values(
                selected_metric,
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### Confusion Matrix")

    cm_model = st.selectbox(
        "Pilih model untuk confusion matrix",
        results["Model"].unique().tolist()
    )

    cm_scenario = st.selectbox(
        "Pilih skenario",
        scenario_order
    )

    selected_row = results[
        (results["Model"] == cm_model) &
        (results["Scenario"] == cm_scenario)
    ]

    if not selected_row.empty:

        row = selected_row.iloc[0]

        cm = [
            [int(row["TN"]), int(row["FP"])],
            [int(row["FN"]), int(row["TP"])]
        ]

        fig, ax = plt.subplots(figsize=(5, 3.8))

        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Normal", "Fraud"],
            yticklabels=["Normal", "Fraud"],
            ax=ax
        )

        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"{cm_model} – {cm_scenario}")

        st.pyplot(fig)
        plt.close(fig)


# ============================================================
# 9. HALAMAN ANALISIS AUGMENTASI
# ============================================================

elif page == "Analisis Augmentasi":

    st.subheader("Analisis Distribusi Augmentasi")

    st.caption(
        "Rasio target merupakan proporsi fraud yang ditetapkan "
        "pada data training hasil augmentasi."
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    sns.barplot(
        data=ratios,
        x="Scenario",
        y="Actual fraud rate",
        hue="Method",
        dodge=False,
        ax=ax
    )

    ax.set_ylabel("Proporsi fraud aktual")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)

    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:.0%}")
    )

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Tabel Distribusi Kelas")

    st.dataframe(
        ratios,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Dampak Augmentasi terhadap Metrik")

    method_filter = st.selectbox(
        "Metode augmentasi",
        [
            "Semua",
            "Original",
            "CTGAN",
            "SMOTE-ENN+adjust"
        ]
    )

    metric = st.selectbox(
        "Metrik",
        metric_options,
        key="augmentation_metric"
    )

    if method_filter == "Semua":

        data_view = results.copy()

    else:

        data_view = results[
            results["Method"] == method_filter
        ].copy()

    if not data_view.empty:

        order = [
            x for x in scenario_order
            if x in data_view["Scenario"].unique()
        ]

        fig, ax = plt.subplots(figsize=(12, 4.5))

        sns.barplot(
            data=data_view,
            x="Scenario",
            y=metric,
            hue="Model",
            order=order,
            ax=ax
        )

        ax.set_title(
            f"{metric} berdasarkan metode augmentasi"
        )

        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(bottom=0)

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.warning("Data tidak tersedia untuk filter tersebut.")


# ============================================================
# 10. HALAMAN DIAGNOSTIK CTGAN
# ============================================================

elif page == "Diagnostik CTGAN":

    st.subheader(
        "Diagnostik Kualitas Data Sintetis CTGAN"
    )

    st.caption(
        "Evaluasi menggunakan Kolmogorov-Smirnov statistic "
        "untuk melihat perbedaan distribusi fitur."
    )

    scenarios = diagnostics["Scenario"].unique().tolist()

    chosen = st.multiselect(
        "Pilih skenario CTGAN",
        scenarios,
        default=scenarios
    )

    data_view = diagnostics[
        diagnostics["Scenario"].isin(chosen)
    ].copy()

    if not data_view.empty:

        fig, ax = plt.subplots(figsize=(12, 5))

        sns.barplot(
            data=data_view,
            x="Feature",
            y="KS statistic",
            hue="Scenario",
            ax=ax
        )

        ax.set_title("KS Statistic per Fitur")
        ax.tick_params(axis="x", rotation=65)

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Detail Diagnostik")

        st.dataframe(
            data_view.sort_values(
                "KS statistic",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Rata-rata KS",
            f"{data_view['KS statistic'].mean():.4f}"
        )

    else:

        st.warning(
            "Tidak ada data diagnostik untuk filter tersebut."
        )

    st.warning(
        "KS mengukur perbedaan distribusi per fitur, "
        "bukan keseluruhan validitas atau kegunaan data sintetis. "
        "Pemeriksaan domain dan evaluasi downstream tetap diperlukan."
    )


# ============================================================
# 11. HALAMAN DATA EKSPERIMEN
# ============================================================

elif page == "Data Eksperimen":

    st.subheader("Data Hasil Eksperimen")

    tab1, tab2, tab3 = st.tabs([
        "Metrik Model",
        "Distribusi Kelas",
        "Data Split"
    ])

    with tab1:

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Unduh hasil evaluasi CSV",
            results.to_csv(index=False).encode("utf-8"),
            "revised_experiment_results.csv",
            "text/csv"
        )

    with tab2:

        st.dataframe(
            ratios,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Unduh distribusi kelas CSV",
            ratios.to_csv(index=False).encode("utf-8"),
            "revised_class_distribution.csv",
            "text/csv"
        )

    with tab3:

        st.dataframe(
            splits,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Unduh data split CSV",
            splits.to_csv(index=False).encode("utf-8"),
            "revised_split_distribution.csv",
            "text/csv"
        )


# ============================================================
# 12. HALAMAN TENTANG PENELITIAN
# ============================================================

elif page == "Tentang Penelitian":

    st.subheader("Tentang Eksperimen")

    st.markdown("""
    **Tujuan Penelitian**

    Membandingkan baseline data asli, augmentasi CTGAN,
    dan SMOTE-ENN dengan penyesuaian rasio fraud.

    **Classifier**

    - Logistic Regression
    - Random Forest
    - XGBoost

    **Skenario Eksperimen**

    - Original
    - CTGAN pada target fraud 1%, 5%, 10%, dan 50%
    - SMOTE-ENN+adjust pada target fraud 1%, 5%, 10%, dan 50%

    **Metrik Evaluasi**

    - Average Precision (AP)
    - ROC-AUC
    - Precision
    - Recall
    - F1-score
    - Matthews Correlation Coefficient (MCC)

    Threshold dipilih menggunakan validation set.
    Seluruh konfigurasi dievaluasi pada test set yang sama.
    """)

    st.markdown("### Konfigurasi Eksperimen")

    st.json(metadata)

    st.markdown("### Catatan Interpretasi")

    st.write(
        "Perbandingan ini menggambarkan konfigurasi eksperimen "
        "yang dijalankan pada notebook, bukan bukti bahwa satu "
        "metode selalu unggul untuk semua dataset. Hasil harus "
        "dibaca bersama perbedaan distribusi data training "
        "dan metrik evaluasinya."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Credit Card Fraud Detection · Experimental Results Dashboard"
)
