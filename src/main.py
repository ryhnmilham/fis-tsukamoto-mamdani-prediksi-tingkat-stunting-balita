import streamlit as st
import pandas as pd
import numpy as np
from streamlit_option_menu import option_menu
from utils import hitung_z_score
from fis_tsukamoto import tsukamoto_fis
from fis_mamdani import mamdani_fis

@st.cache_data
def load_all_ref_data():
    return {
        "wfa_boys": pd.read_csv('wfa_boys_0-to-5-years_zscores.csv'),
        "wfa_girls": pd.read_csv('wfa_girls_0-to-5-years_zscores.csv'),
        "lhfa_boys_0_2": pd.read_csv('lhfa_boys_0-to-2-years_zscores.csv'),
        "lhfa_girls_0_2": pd.read_csv('lhfa_girls_0-to-2-years_zscores.csv'),
        "lhfa_boys_2_5": pd.read_csv('lhfa_boys_2-to-5-years_zscores.csv'),
        "lhfa_girls_2_5": pd.read_csv('lhfa_girls_2-to-5-years_zscores.csv'),
        "wfh_boys_0_2": pd.read_csv('wfl_boys_0-to-2-years_zscores.csv'),
        "wfh_girls_0_2": pd.read_csv('wfl_girls_0-to-2-years_zscores.csv'),
        "wfh_boys_2_5": pd.read_csv('wfh_boys_2-to-5-years_zscores.csv'),
        "wfh_girls_2_5": pd.read_csv('wfh_girls_2-to-5-years_zscores.csv')
    }

ref_data = load_all_ref_data()

with st.sidebar:
    selected = option_menu(
    "Prediksi Tingkat Stunting Balita FIS Tsukamoto dan Mamdani",
    ['Data Aktual', 'Model Prediksi', 'Prediksi'],
    default_index=2
)

if selected == "Data Aktual":
    st.markdown(
        "<h1 style='text-align: center;'>Data Aktual Tingkat Stunting Balita</h1>", 
        unsafe_allow_html=True
    )

    # Baca file CSV hasil preprocessing
    df = pd.read_csv("data_gizi_bersih.csv")

    # Set kolom NO sebagai index
    df.set_index("NO", inplace=True)

    # Tampilkan data
    with st.container():
        st.write("")  
        st.dataframe(df, use_container_width=True)

if (selected == 'Model Prediksi') :
    st.markdown(
        "<h1 style='text-align: center;'>Model Prediksi Tingkat Stunting Balita</h1>", 
        unsafe_allow_html=True
    )

    # Membaca file gabungan CSV
    df = pd.read_csv("hasil_prediksi_fis.csv")

    # Mengatur index mulai dari 1
    df.index = range(1, len(df) + 1)  

    # Menampilkan tabel
    st.dataframe(df, use_container_width=True)

    # Statistik Tsukamoto
    total_data = len(df)
    jumlah_tepat_tsukamoto = df[df['Akurasi (Tsukamoto)'] == 'Tepat'].shape[0]
    jumlah_tidak_tepat_tsukamoto = df[df['Akurasi (Tsukamoto)'] == 'Tidak Tepat'].shape[0]
    akurasi_tsukamoto = (jumlah_tepat_tsukamoto / total_data) * 100
    mse_tsukamoto = df['MSE (Tsukamoto)'].mean()

    # Statistik Mamdani
    jumlah_tepat_mamdani = df[df['Akurasi (Mamdani)'] == 'Tepat'].shape[0]
    jumlah_tidak_tepat_mamdani = df[df['Akurasi (Mamdani)'] == 'Tidak Tepat'].shape[0]
    akurasi_mamdani = (jumlah_tepat_mamdani / total_data) * 100
    mse_mamdani = df['MSE (Mamdani)'].mean()

    st.markdown("""
    <div style="background-color:#d4edda; padding:20px; border-radius:10px; margin-bottom:20px">
        <h4 style="color:#155724;">📊 Statistik Model Prediksi</h4>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Tsukamoto")
        st.write(f"**Jumlah Data:** {total_data}")
        st.write(f"**Jumlah Tepat:** {jumlah_tepat_tsukamoto}")
        st.write(f"**Jumlah Tidak Tepat:** {jumlah_tidak_tepat_tsukamoto}")
        st.write(f"**Akurasi:** {akurasi_tsukamoto:.2f}%")
        st.write(f"**MSE:** {mse_tsukamoto:.4f}")

    with col2:
        st.subheader("Mamdani")
        st.write(f"**Jumlah Data:** {total_data}")
        st.write(f"**Jumlah Tepat:** {jumlah_tepat_mamdani}")
        st.write(f"**Jumlah Tidak Tepat:** {jumlah_tidak_tepat_mamdani}")
        st.write(f"**Akurasi:** {akurasi_mamdani:.2f}%")
        st.write(f"**MSE:** {mse_mamdani:.4f}")

if selected == 'Prediksi':     
    st.markdown(
        "<h1 style='text-align: center;'>Prediksi Tingkat Stunting Balita</h1>", 
        unsafe_allow_html=True
    )

    jk = st.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"])
    umur = st.number_input("Umur (bulan)", min_value=0, step=1)
    beratBadan = st.number_input("Berat Badan (kg)", min_value=0.0, step=0.1, format="%.1f")
    tinggiBadan = st.number_input("Tinggi Badan (cm)", min_value=0.0, step=0.1, format="%.1f")

    submit = st.button("Submit")

    if submit:
        error = False

        if tinggiBadan == 0:
            st.error("Tinggi badan tidak boleh 0 cm!")
            error = True

        if beratBadan == 0:
            st.error("Berat badan tidak boleh 0 kg!")
            error = True

        if not error:

            # Hitung Z-Score
            z_bbu, z_tbu, z_bbtb = hitung_z_score(
                jk, umur, beratBadan, tinggiBadan,
                ref_data['wfa_boys'], ref_data['wfa_girls'],
                ref_data['lhfa_boys_0_2'], ref_data['lhfa_boys_2_5'],
                ref_data['lhfa_girls_0_2'], ref_data['lhfa_girls_2_5'],
                ref_data['wfh_boys_0_2'], ref_data['wfh_boys_2_5'],
                ref_data['wfh_girls_0_2'], ref_data['wfh_girls_2_5']
            )

            st.write(f"**Z-score BB/U:** {z_bbu:.2f}")
            st.write(f"**Z-score TB/U:** {z_tbu:.2f}")
            st.write(f"**Z-score BB/TB:** {z_bbtb:.2f}")

            # Menjalankan FIS Tsukamoto dan Mamdani
            z_defuzz, memberships, kategori = tsukamoto_fis(z_bbu, z_tbu, z_bbtb)
            z_defuzz_m, kategori_m = mamdani_fis(z_bbu, z_tbu, z_bbtb)

            st.success(f"**Z Defuzzifikasi (Tsukamoto):** {z_defuzz:.3f}")
            st.success(f"**Tingkat Kategori (Tsukamoto):** {kategori}")
            st.success(f"**Z Defuzzifikasi (Mamdani):** {z_defuzz_m:.3f}")
            st.success(f"**Tingkat Kategori (Mamdani):** {kategori_m}")

