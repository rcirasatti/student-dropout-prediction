# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut adalah institusi pendidikan yang sudah berdiri sejak tahun 2000 dan sudah meluluskan banyak mahasiswa. Masalahnya, masih banyak juga mahasiswa yang tidak menyelesaikan kuliahnya alias **dropout**. Jaya Jaya Institut ingin bisa menemukan mahasiswa yang berisiko dropout sedini mungkin, supaya mereka bisa diberi bimbingan khusus. Selain itu, mereka juga butuh dashboard untuk memahami data dan memantau performa mahasiswa.

### Permasalahan Bisnis

1. Berapa banyak mahasiswa Jaya Jaya Institut yang dropout?
2. Faktor apa saja yang membuat mahasiswa dropout?
3. Bagaimana cara kampus memantau faktor-faktor tersebut dengan mudah?
4. Bagaimana cara kampus mengetahui lebih awal mahasiswa mana yang berisiko dropout?

### Cakupan Proyek

1. Memahami data dan mencari faktor penyebab dropout (data understanding).
2. Menyiapkan data untuk model (data preparation).
3. Membuat dan membandingkan model machine learning untuk memprediksi dropout (modeling dan evaluation).
4. Membuat business dashboard di Metabase untuk memantau performa mahasiswa.
5. Membuat prototype prediksi dengan Streamlit dan meng-online-kannya di Streamlit Community Cloud.
6. Menuliskan kesimpulan dan saran (action items) untuk Jaya Jaya Institut.

### Persiapan

Sumber data: [students' performance - Jaya Jaya Institut](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance) (salinannya ada di `data/data.csv`)

Setup environment:

```
# 1. Membuat dan mengaktifkan virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux / macOS

# 2. Menginstal library
pip install -r requirements.txt

# 3. Menjalankan notebook (analisis data, membuat model, dan menyiapkan data dashboard)
jupyter notebook notebook.ipynb

# 4. Menjalankan prototype machine learning (Streamlit)
streamlit run app.py
# lalu buka http://localhost:8501

# 5. Menjalankan Metabase (dari dalam folder proyek ini)
docker run -d -p 3000:3000 --name metabase \
  -v "$(pwd)/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" \
  -v "$(pwd)/data:/metabase-data" \
  metabase/metabase:v0.50.36
# lalu buka http://localhost:3000
```

Prototype juga bisa langsung dibuka secara online di Streamlit Community Cloud: **https://student-dropout-prediction-rcirasatti.streamlit.app**

Cara memakai prototype (`app.py`):

1. Buka link Streamlit di atas, atau jalankan `streamlit run app.py` lalu buka http://localhost:8501.
2. Pilih menu di sidebar sebelah kiri:
   - **Prediksi satu mahasiswa**: isi data mahasiswa (program studi, data diri, pembayaran UKT, dan nilai semester 1–2), lalu klik **Prediksi**. Hasilnya berupa kemungkinan dropout (%), tingkat risiko (**Rendah** < 30%, **Sedang** 30–50%, **Tinggi** ≥ 50%), faktor yang paling berpengaruh, dan saran tindak lanjut.
   - **Prediksi banyak mahasiswa**: klik **Download contoh file CSV** untuk melihat format kolomnya, lalu upload file CSV data mahasiswa. Hasilnya diurutkan dari risiko tertinggi dan bisa di-download lewat tombol **Download hasil prediksi**.
   - **Tentang model**: melihat hasil evaluasi dan perbandingan model.

Model yang dipakai tersimpan di `model/dropout_model.joblib`. Model ini adalah **Logistic Regression** yang sudah digabung dengan preprocessing dalam satu pipeline scikit-learn. Saya membandingkan tiga model, yaitu Logistic Regression, Decision Tree, dan Random Forest. Logistic Regression dipilih karena F1-Score-nya hampir sama dengan Random Forest, tapi recall-nya paling tinggi. Hasilnya di data test: accuracy 0,879, precision 0,802, recall 0,827, dan F1-Score 0,815.

## Business Dashboard

Business dashboard **"Student Performance & Dropout Monitoring - Jaya Jaya Institut"** dibuat dengan **Metabase** (screenshot: `rcirasatti-dashboard.png`). Dashboard bisa dibuka dengan menjalankan Metabase sesuai perintah di bagian Persiapan, lalu login dengan:

- Email: `root@mail.com`
- Password: `root123`

Isi dashboard:

- **Ringkasan**: total mahasiswa (4.424), dropout rate (32,1%), graduate rate (49,9%), mahasiswa yang masih kuliah (794), dan mahasiswa yang masih kuliah tapi berisiko tinggi dropout menurut model (252). Ada juga komposisi status mahasiswa dan dropout rate per program studi.
- **Faktor akademik (sinyal peringatan dini terkuat)**: dropout rate berdasarkan jumlah mata kuliah yang lulus di semester 1 dan 2, serta rata-rata nilai per status.
- **Faktor finansial**: dropout rate berdasarkan pembayaran UKT, utang, dan beasiswa.
- **Faktor demografis dan jalur pendaftaran**: dropout rate berdasarkan usia, gender, waktu kuliah (siang/malam), dan jalur pendaftaran.
- **Prediksi model: mahasiswa aktif yang perlu bimbingan**: jumlah mahasiswa yang masih kuliah per tingkat risiko, dan daftar mahasiswa yang berisiko tinggi.

Semua grafik memakai **dropout rate (%)**, bukan jumlah, supaya kelompok yang jumlahnya beda bisa dibandingkan dengan adil. Batang **merah** artinya dropout rate kelompok itu di atas rata-rata (32,1%), sedangkan batang **abu-abu** di bawah rata-rata.

## Conclusion

1. **Dropout di Jaya Jaya Institut cukup tinggi, yaitu 32,1%** (1.421 dari 4.424 mahasiswa). Artinya hampir 1 dari 3 mahasiswa tidak menyelesaikan kuliahnya.
2. **Nilai di semester 1 dan 2 paling berpengaruh.** Mahasiswa yang tidak lulus satu pun mata kuliah dropout-nya 79,4% (semester 1) dan 83,6% (semester 2). Mahasiswa yang lulus 6 mata kuliah atau lebih cuma sekitar 7–10% yang dropout.
3. **Masalah biaya juga sangat berpengaruh.** Mahasiswa yang menunggak UKT dropout-nya 86,6%, dan yang punya utang 62,0%. Sebaliknya, penerima beasiswa cuma 12,2% yang dropout.
4. **Mahasiswa yang lebih tua dan kuliah malam lebih rentan.** Mahasiswa yang mendaftar di usia 25–30 tahun dropout-nya 58,0%, laki-laki 45,1%, yang sudah menikah 47,2%, dan yang kuliah malam 42,9%. Jalur pendaftaran *Over 23 years old* (55,4%) dan *Holders of other higher courses* (61,2%) juga tinggi.
5. **Beberapa program studi dropout-nya tinggi**, yaitu Equinculture (55,3%), Informatics Engineering (54,1%), dan Management kelas malam (50,7%). Yang paling rendah adalah Nursing (15,4%).
6. **Mahasiswa berisiko sekarang bisa ditemukan lebih awal.** Model Logistic Regression berhasil menebak 83% mahasiswa yang dropout (recall) dengan accuracy 88%. Model ini menemukan **252 mahasiswa yang masih kuliah tapi berisiko tinggi**. Faktor-faktor di atas juga bisa dipantau lewat dashboard Metabase.

### Rekomendasi Action Items (Optional)

- **Cek risiko setiap akhir semester**: masukkan data mahasiswa ke prototype Streamlit setiap akhir semester, lalu utamakan bimbingan untuk mahasiswa dengan risiko **Tinggi**, dimulai dari 252 mahasiswa yang sudah ditemukan model.
- **Bimbingan akademik**: mahasiswa yang lulus kurang dari setengah mata kuliahnya di semester 1 atau 2 sebaiknya wajib ikut bimbingan dengan dosen wali, tutor sebaya, atau kelas tambahan.
- **Bantuan biaya kuliah**: sediakan cicilan atau keringanan UKT untuk mahasiswa yang menunggak atau punya utang, dan tambah kuota beasiswa, karena penerima beasiswa jauh lebih jarang dropout.
- **Dukungan untuk mahasiswa dewasa dan kelas malam**: tawarkan jadwal yang lebih fleksibel, materi kuliah online, dan konseling tentang cara membagi waktu antara kuliah dan kerja.
- **Evaluasi program studi yang dropout-nya tinggi**: cari tahu penyebabnya di Equinculture, Informatics Engineering, dan Management kelas malam, misalnya lewat survei ke mahasiswa.
- **Pantau dashboard secara rutin**: cek dashboard Metabase setiap bulan atau setiap semester untuk melihat apakah dropout rate dan faktor-faktornya membaik.
