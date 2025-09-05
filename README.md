# Prediksi Tingkat Stunting Balita dengan FIS Tsukamoto & Mamdani

Proyek ini membandingkan metode **Fuzzy Inference System (FIS) Tsukamoto** dan **FIS Mamdani** dalam memprediksi tingkat stunting balita berdasarkan standar antropometri **WHO**.  
Implementasi mencakup perhitungan **Z-score**, prediksi dengan dua metode fuzzy, evaluasi akurasi (MSE & persentase ketepatan), serta aplikasi berbasis **Streamlit**.

## Cara Menjalankan
1. Clone repo:
   ```bash
   git clone https://github.com/ryhnmilham/fis-tsukamoto-mamdani-prediksi-tingkat-stunting-balita.git
   cd fis-tsukamoto-mamdani-prediksi-tingkat-stunting-balita
   
## Dataset:
   data:
   #raw
   - wfa_boys_0-to-5-years_zscores.csv
   - wfa_girls_0-to-5-years_zscores.csv
   - ...

   #processed
   - data_gizi_bersih.csv
   - hasil_z_score_final.csv
   - filtered_prediksi.csv
   - filtered_prediksi_aktual.csv

   #results
   - hasil_prediksi_fis.csv
   - hasil_prediksi_tsukamoto.csv
   - hasil_prediksi_mamdani.csv

2. Jalankan aplikasi:
   streamlit run src/main.py

#author
Rayhan Muhammad Ilham
Universitas Sriwijaya - Teknik Informatika
