
# ============================================================
# CREDIT CARD FRAUD DETECTION DASHBOARD
# CTGAN vs SMOTE-ENN
# Visualization and Experiment Analysis
# ============================================================

from pathlib import Path
import json
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Palet warna mengikuti pendekatan visual ABM:
# hijau, merah, oranye, dan biru.
COLORS = {
    "blue": "#2878B5",
    "green": "#2E8B57",
    "red": "#D9534F",
    "orange": "#F0AD4E",
    "purple": "#8064A2",
    "gray": "#777777"
}

sns.set_theme(style="whitegrid")


# ============================================================
# 2. DIRECTORY AND FILE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

FILES = {
    "results": DATA_DIR / "revised_experiment_results.csv",
    "distribution": DATA_DIR / "revised_class_distribution.csv",
    "diagnostics": DATA_DIR / "revised_ctgan_diagnostics.csv",
    "split": DATA_DIR / "revised_split_distribution.csv",
    "metadata": DATA_DIR / "experiment_metadata.json",
}


# ============================================================
# 3. DATA LOADING FUNCTIONS
# ============================================================

@st.cache_data
def load_csv(path):
    if not path.exists():
        return None

    return pd.read_csv(path)


@st.cache_data
def load_json(path):
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_columns(df, required_columns, filename):
    if df is None:
        return False, f"File `{filename}` tidak ditemukan."

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        return False, (
            f"Kolom berikut tidak ditemukan pada `{filename}`: "
            f"{', '.join(missing)}"
        )

    return True, None


# Load all datasets
results = load_csv(FILES["results"])
distribution = load_csv(FILES["distribution"])
diagnostics = load_csv(FILES["diagnostics"])
split_data = load_csv(FILES["split"])
metadata = load_json(FILES["metadata"])


# ============================================================
# 4. DATA VALIDATION
# ============================================================

RESULT_COLUMNS = [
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
    "TP"
]

DISTRIBUTION_COLUMNS = [
    "Scenario",
    "Actual fraud rate",
    "Method"
]

DIAGNOSTIC_COLUMNS = [
    "Scenario",
    "Feature",
    "KS statistic"
]

SPLIT_COLUMNS = [
    "Subset",
    "Rows"
]

validation_errors = []

checks = [
    (results, RESULT_COLUMNS, "revised_experiment_results.csv"),
    (distribution, DISTRIBUTION_COLUMNS, "revised_class_distribution.csv"),
    (diagnostics, DIAGNOSTIC_COLUMNS, "revised_ctgan_diagnostics.csv"),
    (split_data, SPLIT_COLUMNS, "revised_split_distribution.csv"),
]

for dataframe, required_columns, filename in checks:
    valid, error = validate_columns(
        dataframe,
        required_columns,
        filename
    )

    if not valid:
        validation_errors.append(error)


if validation_errors:
    st.error("Terdapat masalah pada file dataset dashboard:")

    for error in validation_errors:
        st.write(f"- {error}")

    st.info(
        "Periksa kembali nama file dan nama kolom pada folder `data/`."
    )

    st.stop()


# ============================================================
# 5. DATA PREPARATION
# ============================================================

results = results.copy()
distribution = distribution.copy()
diagnostics = diagnostics.copy()
split_data = split_data.copy()

# Convert metric columns to numeric
metric_columns = [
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
    "TP"
]

for col in metric_columns:
    results[col] = pd.to_numeric(
        results[col],
        errors="coerce"
    )

distribution["Actual fraud rate"] = pd.to_numeric(
    distribution["Actual fraud rate"],
    errors="coerce"
)

diagnostics["KS statistic"] = pd.to_numeric(
    diagnostics["KS statistic"],
    errors="coerce"
)

split_data["Rows"] = pd.to_numeric(
    split_data["Rows"],
    errors="coerce"
)

# Remove invalid metric rows
results = results.dropna(
    subset=["Model", "Scenario", "Method"]
)

# Keep scenario order based on the distribution file
scenario_order = (
    distribution["Scenario"]
    .dropna()
    .astype(str)
    .drop_duplicates()
    .tolist()
)

if not scenario_order:
    scenario_order = (
        results["Scenario"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

model_order = (
    results["Model"]
    .dropna()
    .astype(str)
    .drop_duplicates()
    .tolist()
)

method_order = (
    results["Method"]
    .dropna()
    .astype(str)
    .drop_duplicates()
    .tolist()
)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def format_number(value, decimals=4):
    if pd.isna(value):
        return "-"

    return f"{value:.{decimals}f}"


def show_metric(label, value, delta=None):
    st.metric(
        label=label,
        value=value,
        delta=delta
    )


def make_bar_chart(
    dataframe,
    x,
    y,
    title,
    xlabel=None,
    ylabel=None,
    color=None,
    rotation=0
):
    fig, ax = plt.subplots(figsize=(10, 4.5))

    sns.barplot(
        data=dataframe,
        x=x,
        y=y,
        color=color or COLORS["blue"],
        ax=ax
    )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)

    plt.xticks(rotation=rotation, ha="right")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


def download_csv(dataframe, filename, label):
    csv_data = dataframe.to_csv(index=False).encode("utf-8")

    st.download_button(
        label=label,
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        use_container_width=True
    )


def get_best_result(dataframe, metric):
    valid = dataframe.dropna(subset=[metric])

    if valid.empty:
        return None

    return valid.loc[valid[metric].idxmax()]


def show_empty_message():
    st.info("Tidak ada data yang sesuai dengan filter yang dipilih.")


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.header("⚙️ Navigasi Dashboard")

page = st.sidebar.radio(
    "Pilih Halaman",
    [
        "Ringkasan",
        "Perbandingan Model",
        "Analisis Augmentasi",
        "Diagnostik CTGAN",
        "Data Eksperimen",
        "Tentang Penelitian"
    ]
)

st.sidebar.markdown("---")

st.sidebar.subheader("📁 Sumber Data")

st.sidebar.caption(
    "Dashboard membaca hasil eksperimen dari folder `data/` "
    "pada repository."
)

st.sidebar.write(
    f"Jumlah eksperimen: **{len(results)}**"
)

st.sidebar.write(
    f"Jumlah model: **{results['Model'].nunique()}**"
)

st.sidebar.write(
    f"Jumlah skenario: **{results['Scenario'].nunique()}**"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Credit Card Fraud Detection\n\n"
    "CTGAN vs SMOTE-ENN"
)


# ============================================================
# 8. MAIN HEADER
# ============================================================

st.title("💳 Credit Card Fraud Detection Dashboard")

st.markdown(
    """
    **Analisis Perbandingan Metode Data Augmentation
    Menggunakan CTGAN dan SMOTE-ENN**

    Dashboard ini menyajikan hasil eksperimen klasifikasi
    transaksi kartu kredit untuk mendeteksi transaksi fraud.
    """
)

st.markdown("---")


# ============================================================
# 9. PAGE: RINGKASAN
# ============================================================

if page == "Ringkasan":

    st.header("📊 Ringkasan Eksperimen")

    st.markdown(
        """
        Halaman ini menyajikan gambaran umum dataset,
        pembagian data, dan hasil eksperimen klasifikasi.
        """
    )

    # Dataset information
    dataset_rows = metadata.get(
        "dataset_rows_after_cleaning",
        283726
    )

    feature_count = metadata.get(
        "features",
        30
    )

    if isinstance(feature_count, list):
        feature_count = len(feature_count)

    fraud_count = 473
    normal_count = 283253

    fraud_rate = (
        fraud_count / dataset_rows * 100
        if dataset_rows
        else 0
    )

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric(
            "Total Dataset",
            f"{dataset_rows:,}"
        )

    with col2:
        show_metric(
            "Jumlah Fitur",
            str(feature_count)
        )

    with col3:
        show_metric(
            "Transaksi Fraud",
            f"{fraud_count:,}"
        )

    with col4:
        show_metric(
            "Fraud Rate",
            f"{fraud_rate:.3f}%"
        )

    st.markdown("---")

    # Class distribution
    st.subheader("Distribusi Kelas Dataset")

    col1, col2 = st.columns([1, 1])

    class_df = pd.DataFrame({
        "Class": ["Normal", "Fraud"],
        "Jumlah": [normal_count, fraud_count]
    })

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))

        ax.bar(
            class_df["Class"],
            class_df["Jumlah"],
            color=[
                COLORS["green"],
                COLORS["red"]
            ]
        )

        ax.set_title(
            "Distribusi Transaksi Normal dan Fraud",
            fontweight="bold"
        )

        ax.set_ylabel("Jumlah Transaksi")

        for i, value in enumerate(class_df["Jumlah"]):
            ax.text(
                i,
                value,
                f"{value:,}",
                ha="center",
                va="bottom"
            )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**Komposisi Dataset**")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            class_df["Jumlah"],
            labels=class_df["Class"],
            autopct="%1.2f%%",
            colors=[
                COLORS["green"],
                COLORS["red"]
            ],
            startangle=90
        )

        ax.set_title(
            "Proporsi Kelas",
            fontweight="bold"
        )

        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # Data split
    st.subheader("Distribusi Data Split")

    split_total = split_data["Rows"].sum()

    col1, col2, col3 = st.columns(3)

    split_lookup = {
        str(row["Subset"]).lower(): row["Rows"]
        for _, row in split_data.iterrows()
    }

    with col1:
        value = split_lookup.get("train", np.nan)
        show_metric(
            "Data Training",
            f"{value:,.0f}" if pd.notna(value) else "-"
        )

    with col2:
        value = split_lookup.get("test", np.nan)
        show_metric(
            "Data Testing",
            f"{value:,.0f}" if pd.notna(value) else "-"
        )

    with col3:
        value = split_lookup.get("validation", np.nan)
        show_metric(
            "Data Validation",
            f"{value:,.0f}" if pd.notna(value) else "-"
        )

    fig, ax = plt.subplots(figsize=(9, 4))

    sns.barplot(
        data=split_data,
        x="Subset",
        y="Rows",
        color=COLORS["blue"],
        ax=ax
    )

    ax.set_title(
        "Jumlah Data pada Setiap Subset",
        fontweight="bold"
    )

    ax.set_xlabel("Subset")
    ax.set_ylabel("Jumlah Data")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # Best experiment
    st.subheader("Hasil Eksperimen Terbaik")

    best_result = get_best_result(
        results,
        "Average Precision (AP)"
    )

    if best_result is not None:

        col1, col2, col3 = st.columns(3)

        with col1:
            show_metric(
                "Average Precision",
                format_number(
                    best_result["Average Precision (AP)"]
                )
            )

        with col2:
            show_metric(
                "Model",
                str(best_result["Model"])
            )

        with col3:
            show_metric(
                "Skenario",
                str(best_result["Scenario"])
            )

        st.caption(
            "Hasil terbaik pada bagian ini ditentukan berdasarkan "
            "nilai Average Precision (AP) tertinggi pada seluruh "
            "baris hasil eksperimen."
        )

    st.markdown("---")

    st.subheader("Ringkasan Hasil Eksperimen")

    st.dataframe(
        results[
            [
                "Model",
                "Scenario",
                "Method",
                "Average Precision (AP)",
                "ROC-AUC",
                "Precision",
                "Recall",
                "F1",
                "MCC"
            ]
        ].sort_values(
            "Average Precision (AP)",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 10. PAGE: PERBANDINGAN MODEL
# ============================================================

elif page == "Perbandingan Model":

    st.header("🤖 Perbandingan Model Klasifikasi")

    st.markdown(
        """
        Halaman ini membandingkan performa tiga model klasifikasi:
        Logistic Regression, Random Forest, dan XGBoost.
        """
    )

    selected_scenario = st.selectbox(
        "Pilih Skenario Eksperimen",
        options=scenario_order,
        index=0
    )

    filtered = results[
        results["Scenario"] == selected_scenario
    ].copy()

    if filtered.empty:
        show_empty_message()

    else:

        st.subheader(
            f"Perbandingan Model - {selected_scenario}"
        )

        selected_metrics = [
            "Average Precision (AP)",
            "ROC-AUC",
            "Precision",
            "Recall",
            "F1",
            "MCC"
        ]

        metric_choice = st.selectbox(
            "Pilih Metrik Evaluasi",
            selected_metrics
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=filtered,
            x="Model",
            y=metric_choice,
            hue="Method",
            ax=ax
        )

        ax.set_title(
            f"Perbandingan Model berdasarkan {metric_choice}",
            fontweight="bold"
        )

        ax.set_xlabel("Model")
        ax.set_ylabel(metric_choice)

        ax.legend(
            title="Metode",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("---")

        st.subheader("Perbandingan Seluruh Metrik")

        comparison = filtered[
            [
                "Model",
                "Method",
                "Average Precision (AP)",
                "ROC-AUC",
                "Precision",
                "Recall",
                "F1",
                "MCC"
            ]
        ]

        st.dataframe(
            comparison.sort_values(
                "Average Precision (AP)",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        st.subheader("Analisis Confusion Matrix")

        selected_model = st.selectbox(
            "Pilih Model",
            options=filtered["Model"].unique()
        )

        selected_method = st.selectbox(
            "Pilih Metode",
            options=filtered["Method"].unique()
        )

        cm_data = filtered[
            (filtered["Model"] == selected_model)
            & (filtered["Method"] == selected_method)
        ]

        if not cm_data.empty:

            row = cm_data.iloc[0]

            cm = np.array([
                [row["TN"], row["FP"]],
                [row["FN"], row["TP"]]
            ])

            fig, ax = plt.subplots(figsize=(6, 4))

            sns.heatmap(
                cm,
                annot=True,
                fmt=".0f",
                cmap="Blues",
                xticklabels=["Predicted Normal", "Predicted Fraud"],
                yticklabels=["Actual Normal", "Actual Fraud"],
                ax=ax
            )

            ax.set_title(
                f"Confusion Matrix - {selected_model}",
                fontweight="bold"
            )

            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                show_metric("True Negative", f"{row['TN']:,.0f}")

            with c2:
                show_metric("False Positive", f"{row['FP']:,.0f}")

            with c3:
                show_metric("False Negative", f"{row['FN']:,.0f}")

            with c4:
                show_metric("True Positive", f"{row['TP']:,.0f}")


# ============================================================
# 11. PAGE: ANALISIS AUGMENTASI
# ============================================================

elif page == "Analisis Augmentasi":

    st.header("🧪 Analisis Metode Data Augmentation")

    st.markdown(
        """
        Halaman ini membandingkan hasil klasifikasi berdasarkan
        strategi penanganan ketidakseimbangan kelas, yaitu:
        Original, CTGAN, dan SMOTE-ENN+adjust.
        """
    )

    st.subheader("Distribusi Fraud pada Setiap Skenario")

    fig, ax = plt.subplots(figsize=(11, 5))

    sns.barplot(
        data=distribution,
        x="Scenario",
        y="Actual fraud rate",
        hue="Method",
        ax=ax
    )

    ax.set_title(
        "Perbandingan Fraud Rate Setiap Skenario",
        fontweight="bold"
    )

    ax.set_xlabel("Skenario")
    ax.set_ylabel("Actual Fraud Rate")

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Grafik menampilkan actual fraud rate berdasarkan "
        "nilai yang tercatat pada file distribusi kelas."
    )

    st.markdown("---")

    st.subheader("Perbandingan Performa Metode Augmentasi")

    selected_model = st.selectbox(
        "Pilih Model Klasifikasi",
        options=model_order
    )

    model_results = results[
        results["Model"] == selected_model
    ].copy()

    metric_choice = st.selectbox(
        "Pilih Metrik",
        [
            "Average Precision (AP)",
            "ROC-AUC",
            "Precision",
            "Recall",
            "F1",
            "MCC"
        ],
        key="augmentation_metric"
    )

    if model_results.empty:
        show_empty_message()

    else:

        fig, ax = plt.subplots(figsize=(12, 5))

        sns.barplot(
            data=model_results,
            x="Scenario",
            y=metric_choice,
            hue="Method",
            ax=ax
        )

        ax.set_title(
            f"{selected_model} - {metric_choice}",
            fontweight="bold"
        )

        ax.set_xlabel("Skenario")
        ax.set_ylabel(metric_choice)

        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("---")

        st.subheader("Tabel Perbandingan Augmentasi")

        st.dataframe(
            model_results[
                [
                    "Scenario",
                    "Method",
                    "Average Precision (AP)",
                    "ROC-AUC",
                    "Precision",
                    "Recall",
                    "F1",
                    "MCC"
                ]
            ].sort_values(
                metric_choice,
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    st.subheader("Perbandingan Berdasarkan Metode")

    method_summary = (
        results
        .groupby("Method", as_index=False)[
            [
                "Average Precision (AP)",
                "ROC-AUC",
                "Precision",
                "Recall",
                "F1",
                "MCC"
            ]
        ]
        .mean()
    )

    st.dataframe(
        method_summary,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Nilai pada tabel merupakan rata-rata dari seluruh "
        "hasil eksperimen yang tersedia untuk masing-masing metode."
    )


# ============================================================
# 12. PAGE: DIAGNOSTIK CTGAN
# ============================================================

elif page == "Diagnostik CTGAN":

    st.header("🔍 Diagnostik Data Sintetis CTGAN")

    st.markdown(
        """
        Halaman ini menyajikan hasil evaluasi kualitas data sintetis
        CTGAN berdasarkan nilai Kolmogorov-Smirnov (KS) statistic.
        """
    )

    st.subheader("Distribusi KS Statistic")

    selected_scenario = st.selectbox(
        "Pilih Skenario CTGAN",
        options=diagnostics["Scenario"].dropna().unique()
    )

    diagnostic_filtered = diagnostics[
        diagnostics["Scenario"] == selected_scenario
    ].copy()

    if diagnostic_filtered.empty:
        show_empty_message()

    else:

        fig, ax = plt.subplots(figsize=(11, 5))

        sns.barplot(
            data=diagnostic_filtered,
            x="Feature",
            y="KS statistic",
            color=COLORS["orange"],
            ax=ax
        )

        ax.set_title(
            f"KS Statistic - {selected_scenario}",
            fontweight="bold"
        )

        ax.set_xlabel("Feature")
        ax.set_ylabel("KS Statistic")

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("---")

        st.subheader("Ringkasan Diagnostik")

        mean_ks = diagnostic_filtered["KS statistic"].mean()
        max_ks = diagnostic_filtered["KS statistic"].max()
        min_ks = diagnostic_filtered["KS statistic"].min()

        c1, c2, c3 = st.columns(3)

        with c1:
            show_metric(
                "Rata-rata KS",
                format_number(mean_ks)
            )

        with c2:
            show_metric(
                "KS Tertinggi",
                format_number(max_ks)
            )

        with c3:
            show_metric(
                "KS Terendah",
                format_number(min_ks)
            )

        st.markdown("---")

        st.subheader("Detail Diagnostik per Fitur")

        st.dataframe(
            diagnostic_filtered.sort_values(
                "KS statistic",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    st.subheader("Catatan Interpretasi")

    st.markdown(
        """
        - KS statistic mengukur perbedaan distribusi empiris
          antara data asli dan data sintetis.
        - Nilai yang lebih kecil menunjukkan distribusi kedua
          kelompok data yang lebih mirip berdasarkan pengukuran KS.
        - KS statistic tidak secara langsung membuktikan bahwa
          data sintetis sepenuhnya valid atau bebas dari anomali.
        - Evaluasi kualitas CTGAN perlu dibaca bersama hasil
          pemeriksaan korelasi dan validitas domain apabila
          metrik tersebut tersedia dalam hasil eksperimen.
        """
    )


# ============================================================
# 13. PAGE: DATA EKSPERIMEN
# ============================================================

elif page == "Data Eksperimen":

    st.header("📁 Data Eksperimen")

    st.markdown(
        """
        Halaman ini menyediakan tabel hasil eksperimen,
        distribusi kelas, dan pembagian dataset.
        Data dapat diunduh dalam format CSV.
        """
    )

    tab1, tab2, tab3 = st.tabs([
        "Metrik Model",
        "Distribusi Kelas",
        "Data Split"
    ])

    with tab1:

        st.subheader("Hasil Evaluasi Model")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            results,
            "revised_experiment_results.csv",
            "⬇️ Download Hasil Eksperimen"
        )

    with tab2:

        st.subheader("Distribusi Kelas")

        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            distribution,
            "revised_class_distribution.csv",
            "⬇️ Download Distribusi Kelas"
        )

    with tab3:

        st.subheader("Pembagian Dataset")

        st.dataframe(
            split_data,
            use_container_width=True,
            hide_index=True
        )

        download_csv(
            split_data,
            "revised_split_distribution.csv",
            "⬇️ Download Data Split"
        )


# ============================================================
# 14. PAGE: TENTANG PENELITIAN
# ============================================================

elif page == "Tentang Penelitian":

    st.header("📚 Tentang Penelitian")

    st.markdown(
        """
        ### Credit Card Fraud Detection

        Penelitian ini berfokus pada perbandingan strategi
        data augmentation untuk menangani ketidakseimbangan
        kelas pada dataset transaksi kartu kredit.

        ### Dataset

        Dataset yang digunakan adalah Credit Card Fraud Detection
        dengan variabel target `Class` untuk membedakan transaksi
        normal dan transaksi fraud.

        Berdasarkan hasil preprocessing yang digunakan pada
        dashboard ini, dataset terdiri dari 283.726 baris data
        setelah penghapusan duplikasi.

        ### Metode Data Augmentation

        **1. Original**

        Menggunakan distribusi data asli sebagai baseline
        tanpa penambahan data sintetis.

        **2. CTGAN**

        Menggunakan Conditional Tabular Generative Adversarial
        Network untuk menghasilkan data sintetis berbentuk tabular.

        **3. SMOTE-ENN+adjust**

        Menggunakan kombinasi Synthetic Minority Over-sampling
        Technique dan Edited Nearest Neighbours, kemudian
        penyesuaian rasio kelas sesuai skenario eksperimen.

        ### Model Klasifikasi

        - Logistic Regression
        - Random Forest
        - XGBoost

        ### Skenario Eksperimen

        Eksperimen membandingkan baseline Original dengan
        berbagai tingkat rasio fraud pada metode CTGAN dan
        SMOTE-ENN+adjust.

        ### Metrik Evaluasi

        - Average Precision (AP)
        - ROC-AUC
        - Precision
        - Recall
        - F1-Score
        - Matthews Correlation Coefficient (MCC)

        ### Tujuan Dashboard

        Dashboard digunakan untuk memvisualisasikan hasil
        eksperimen, membandingkan performa model, menganalisis
        pengaruh metode augmentation, dan melihat diagnostik
        data sintetis CTGAN.

        Dashboard ini tidak melakukan training ulang maupun
        prediksi transaksi baru.
        """
    )

    st.markdown("---")

    st.subheader("Informasi Eksperimen")

    st.write(
        f"**Jumlah baris hasil eksperimen:** {len(results)}"
    )

    st.write(
        f"**Jumlah model:** {results['Model'].nunique()}"
    )

    st.write(
        f"**Jumlah skenario:** {results['Scenario'].nunique()}"
    )

    st.write(
        f"**Jumlah metode:** {results['Method'].nunique()}"
    )

    st.markdown("---")

    st.caption(
        "Credit Card Fraud Detection Dashboard | "
        "CTGAN vs SMOTE-ENN"
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Credit Card Fraud Detection Dashboard | "
    "Visualisasi dan Analisis Hasil Eksperimen"
)
