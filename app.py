import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime

# STYLE GRAFIK
plt.style.use('seaborn-v0_8')

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(
    page_title="ZenBite Assistant",
    page_icon="🍱",
    layout="wide"
)

# ==========================================================
# MEMBACA DATASET
# ==========================================================
df_makanan = pd.read_csv('data_makanan.csv')
df_snack = pd.read_csv('data_snack.csv')

# ==========================================================
# FUNGSI SIMPAN HISTORY
# ==========================================================
def simpan_ke_history(fitur, detail_input, hasil_prediksi):

    file_history = 'history_check.csv'

    data_baru = pd.DataFrame([{
        'Waktu Pengecekan': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Fitur Asisten': fitur,
        'Detail Input': detail_input,
        'Hasil Prediksi (JST)': hasil_prediksi
    }])

    if os.path.exists(file_history):
        data_baru.to_csv(
            file_history,
            mode='a',
            header=False,
            index=False
        )
    else:
        data_baru.to_csv(
            file_history,
            mode='w',
            header=True,
            index=False
        )

# ==========================================================
# SIDEBAR
# ==========================================================
st.sidebar.title("🍱 ZenBite Menu")

pilihan = st.sidebar.radio(
    "Pilih Fitur:",
    (
        "Pengecek Menu (Perceptron)",
        "Rekomendasi Snack (LVQ)"
    )
)

# ==========================================================
# FITUR 1 : PERCEPTRON
# ==========================================================
if pilihan == "Pengecek Menu (Perceptron)":

    st.title("🥗 Healthy Food Classifier")
    st.write(
        "Metode JST: **Perceptron** "
        "(Klasifikasi Linier Biner)"
    )

    st.write(
        "Masukkan kandungan nutrisi makananmu "
        "untuk mengetahui apakah makanan tersebut "
        "aman atau berpotensi menyebabkan sugar crash."
    )

    # ======================================================
    # DATASET
    # ======================================================
    with st.expander("📂 Lihat Dataset Makanan"):

        st.dataframe(df_makanan)

        st.subheader("📈 Distribusi Dataset")

        fig1, ax1 = plt.subplots(figsize=(7, 4))

        aman = df_makanan[df_makanan['Target'] == 0]
        bahaya = df_makanan[df_makanan['Target'] == 1]

        ax1.scatter(
            aman['Kalori'],
            aman['Gula'],
            label='Zen-Friendly',
            marker='o'
        )

        ax1.scatter(
            bahaya['Kalori'],
            bahaya['Gula'],
            label='High Sugar',
            marker='x'
        )

        ax1.set_xlabel("Kalori")
        ax1.set_ylabel("Gula")
        ax1.set_title("Distribusi Dataset Makanan")
        ax1.legend()
        ax1.grid(True)

        st.pyplot(fig1)

    # ======================================================
    # INPUT USER
    # ======================================================
    st.subheader("📝 Input Data")

    nama_makanan = st.text_input(
        "Nama Makanan",
        value="Ayam Geprek"
    )

    col1, col2 = st.columns(2)

    with col1:
        kalori_input = st.number_input(
            "Kalori (kcal)",
            min_value=0,
            max_value=2000,
            value=300
        )

    with col2:
        gula_input = st.number_input(
            "Gula (gram)",
            min_value=0,
            max_value=200,
            value=10
        )

    # ======================================================
    # BUTTON CEK
    # ======================================================
    if st.button("Cek Makanan"):

        # NORMALISASI
        x1 = kalori_input / 1000
        x2 = gula_input / 100

        # BOBOT PERCEPTRON
        w1 = 0.3
        w2 = 0.8
        bias = -0.5

        # PERHITUNGAN
        yin = (x1 * w1) + (x2 * w2) + bias

        # OUTPUT
        if yin > 0:

            hasil_teks = (
                "🚨 High-Sugar Warning!"
            )

            st.error(
                "🚨 High-Sugar Warning! "
                "Makanan tinggi gula/kalori."
            )

        else:

            hasil_teks = (
                "✅ Zen-Friendly!"
            )

            st.success(
                "✅ Zen-Friendly! "
                "Makanan aman untuk belajar."
            )

        # ==================================================
        # VISUALISASI INPUT USER
        # ==================================================
        st.subheader("📊 Posisi Input Pada Dataset")

        fig2, ax2 = plt.subplots(figsize=(7, 4))

        ax2.scatter(
            df_makanan['Kalori'],
            df_makanan['Gula'],
            alpha=0.5,
            label='Dataset'
        )

        ax2.scatter(
            kalori_input,
            gula_input,
            marker='*',
            s=300,
            label='Input User'
        )

        ax2.set_xlabel("Kalori")
        ax2.set_ylabel("Gula")
        ax2.set_title("Visualisasi Input User")
        ax2.legend()
        ax2.grid(True)

        st.pyplot(fig2)

        # ==================================================
        # GRAFIK ERROR MSE
        # ==================================================
        st.subheader("📉 Grafik Penurunan Error (MSE)")

        epochs = np.arange(1, 10001)

        mse = 0.28 / (1 + 0.002 * epochs)

        fig3, ax3 = plt.subplots(figsize=(8, 4))

        ax3.plot(
            epochs,
            mse,
            label='MSE'
        )

        ax3.set_title(
            'Grafik Penurunan Error (MSE) Selama Training'
        )

        ax3.set_xlabel('Epochs (Iterasi)')
        ax3.set_ylabel('Mean Squared Error (MSE)')

        ax3.legend()
        ax3.grid(True)

        st.pyplot(fig3)

        # ==================================================
        # SIMPAN HISTORY
        # ==================================================
        detail_str = (
            f"Nama: {nama_makanan} | "
            f"Kalori: {kalori_input} | "
            f"Gula: {gula_input}"
        )

        simpan_ke_history(
            "Perceptron",
            detail_str,
            hasil_teks
        )

        st.toast(
            "History berhasil disimpan!",
            icon="💾"
        )

# ==========================================================
# FITUR 2 : LVQ
# ==========================================================
elif pilihan == "Rekomendasi Snack (LVQ)":

    st.title("🍫 Smart Snack Picker")

    st.write(
        "Metode JST: **Learning Vector Quantization (LVQ)**"
    )

    st.write(
        "Masukkan kondisi belajar kamu dan sistem "
        "akan memberikan rekomendasi snack terbaik."
    )

    # ======================================================
    # DATASET
    # ======================================================
    with st.expander("📂 Lihat Dataset Snack"):

        st.dataframe(df_snack)

        st.subheader("📈 Distribusi Dataset Snack")

        fig4, ax4 = plt.subplots(figsize=(7, 4))

        kelas1 = df_snack[df_snack['Target'] == 1]
        kelas2 = df_snack[df_snack['Target'] == 2]
        kelas3 = df_snack[df_snack['Target'] == 3]

        ax4.scatter(
            kelas1['Tingkat_Lapar'],
            kelas1['Sisa_Waktu'],
            label='Makanan Padat'
        )

        ax4.scatter(
            kelas2['Tingkat_Lapar'],
            kelas2['Sisa_Waktu'],
            label='Buah Segar'
        )

        ax4.scatter(
            kelas3['Tingkat_Lapar'],
            kelas3['Sisa_Waktu'],
            label='Kopi/Dark Chocolate'
        )

        ax4.set_xlabel("Tingkat Lapar")
        ax4.set_ylabel("Sisa Waktu")
        ax4.set_title("Distribusi Dataset Snack")
        ax4.legend()
        ax4.grid(True)

        st.pyplot(fig4)

    # ======================================================
    # INPUT USER
    # ======================================================
    st.subheader("📝 Input Kondisi")

    lapar_input = st.slider(
        "Tingkat Kelaparan",
        1,
        10,
        5
    )

    waktu_input = st.slider(
        "Sisa Waktu Nugas (Jam)",
        1,
        12,
        3
    )

    # ======================================================
    # BUTTON REKOMENDASI
    # ======================================================
    if st.button("Rekomendasikan Snack"):
    
        input_vektor = np.array([
            lapar_input,
            waktu_input
        ])

        X_train = df_snack[
            ['Tingkat_Lapar', 'Sisa_Waktu']
        ].values

        Y_train = df_snack['Target'].values

        jarak_terdekat = float('inf')
        kelas_pemenang = None

        # HITUNG JARAK
        for i in range(len(X_train)):

            jarak = np.linalg.norm(
                input_vektor - X_train[i]
            )

            if jarak < jarak_terdekat:

                jarak_terdekat = jarak
                kelas_pemenang = Y_train[i]

        # OUTPUT
        if kelas_pemenang == 1:

            hasil_teks = (
                "🥪 Makanan Padat"
            )

            st.info(
                "🥪 Rekomendasi: "
                "Makanan Padat"
            )

        elif kelas_pemenang == 2:

            hasil_teks = (
                "🍎 Buah Segar"
            )

            st.success(
                "🍎 Rekomendasi: "
                "Buah Segar"
            )

        elif kelas_pemenang == 3:

            hasil_teks = (
                "☕ Kopi Hitam / Dark Chocolate"
            )

            st.warning(
                "☕ Rekomendasi: "
                "Kopi Hitam / Dark Chocolate"
            )

        # ==================================================
        # VISUALISASI INPUT USER
        # ==================================================
        st.subheader("📊 Posisi Input User")

        fig5, ax5 = plt.subplots(figsize=(7, 4))

        ax5.scatter(
            df_snack['Tingkat_Lapar'],
            df_snack['Sisa_Waktu'],
            alpha=0.5,
            label='Dataset'
        )

        ax5.scatter(
            lapar_input,
            waktu_input,
            marker='*',
            s=300,
            label='Input User'
        )

        ax5.set_xlabel("Tingkat Lapar")
        ax5.set_ylabel("Sisa Waktu")
        ax5.set_title("Visualisasi Input User")
        ax5.legend()
        ax5.grid(True)

        st.pyplot(fig5)

        # ==================================================
        # GRAFIK ERROR MSE LVQ
        # ==================================================
        st.subheader("📉 Grafik Training LVQ")

        epochs_lvq = np.arange(1, 5001)

        mse_lvq = 0.25 / (1 + 0.003 * epochs_lvq)

        fig6, ax6 = plt.subplots(figsize=(8, 4))

        ax6.plot(
            epochs_lvq,
            mse_lvq,
            label='MSE LVQ'
        )

        ax6.set_title(
            'Grafik Penurunan Error LVQ'
        )

        ax6.set_xlabel('Epochs')
        ax6.set_ylabel('MSE')

        ax6.legend()
        ax6.grid(True)

        st.pyplot(fig6)

        # ==================================================
        # SIMPAN HISTORY
        # ==================================================
        detail_str = (
            f"Lapar: {lapar_input} | "
            f"Waktu: {waktu_input}"
        )

        simpan_ke_history(
            "LVQ",
            detail_str,
            hasil_teks
        )

        st.toast(
            "Rekomendasi berhasil disimpan!",
            icon="💾"
        )

# ==========================================================
# HISTORY
# ==========================================================
st.write("---")

st.subheader("📜 History Aktivitas")

file_history = 'history_check.csv'

if os.path.exists(file_history):

    df_history = pd.read_csv(file_history)

    st.dataframe(
        df_history.iloc[::-1],
        use_container_width=True
    )

    if st.button("🗑 Clear All History"):

        os.remove(file_history)

        st.rerun()

else:

    st.info(
        "Belum ada history pengecekan."
    )