# Analisis Kinerja Jaringan Syaraf Tiruan (JST) dengan Algoritma Backpropagation untuk Prediksi Dropout dan Keberhasilan Akademik Mahasiswa

Repository ini berisi implementasi dan eksperimen klasifikasi menggunakan metode Jaringan Syaraf Tiruan (JST) dengan algoritma Backpropagation. Penelitian dilakukan untuk memprediksi status akademik mahasiswa ke dalam tiga kategori, yaitu Dropout, Enrolled, dan Graduate, menggunakan dataset *Predict Students' Dropout and Academic Success*.

Eksperimen dilakukan dengan menguji 24 konfigurasi arsitektur jaringan berdasarkan variasi jumlah neuron, hidden layer, dan fungsi aktivasi. Selanjutnya, dilakukan perbandingan kinerja model Backpropagation menggunakan data asli dan data yang diseimbangkan dengan metode Random Oversampling (ROS).

## Dataset

Dataset yang digunakan adalah **Predict Students' Dropout and Academic Success** yang diperoleh dari UCI Machine Learning Repository.

Sumber dataset:
https://archive.ics.uci.edu/dataset/697/predict%2Bstudents%2Bdropout%2Band%2Bacademic%2Bsuccess

Dataset berisi informasi mahasiswa yang mencakup karakteristik akademik, demografis, dan sosial ekonomi. Dataset ini digunakan untuk mengklasifikasikan status akhir mahasiswa ke dalam tiga kategori.

Dataset yang digunakan dalam eksperimen memiliki 4.424 data dan 37 kolom, terdiri atas 36 atribut input dan 1 atribut target.

Distribusi kelas pada dataset:

| Label | Kelas | Jumlah Data | Persentase |
|---|---|---:|---:|
| 0 | Dropout | 1.421 | 32,12% |
| 1 | Enrolled | 794 | 17,95% |
| 2 | Graduate | 2.209 | 49,93% |
| | **Total** | **4.424** | **100%** |

Variabel target yang digunakan adalah `Target`, dengan tiga kelas klasifikasi:
- Dropout: Mahasiswa yang berhenti atau tidak menyelesaikan pendidikan.
- Enrolled: Mahasiswa yang masih terdaftar atau melanjutkan pendidikan.
- Graduate: Mahasiswa yang berhasil menyelesaikan pendidikan.

Berdasarkan pemeriksaan dataset, terdapat 4.424 baris dan 37 kolom. Dataset yang digunakan tidak memiliki nilai kosong maupun data duplikat.

## Prapemrosesan Data

Prapemrosesan dilakukan untuk mempersiapkan data sebelum digunakan dalam proses pelatihan dan pengujian model.

Tahapan prapemrosesan meliputi:

1. Memuat dataset menggunakan Pandas.
2. Memisahkan atribut input dan variabel target.
3. Mengubah label kelas menggunakan LabelEncoder.
4. Membagi dataset menjadi data training dan testing menggunakan Stratified Train-Test Split dengan proporsi 80:20.
5. Melakukan standardisasi atribut numerik menggunakan StandardScaler.
6. Melakukan transformasi atribut kategorikal menggunakan OneHotEncoder.

Atribut yang digunakan terdiri atas 19 atribut numerik dan 17 atribut kategorikal. Setelah proses preprocessing, jumlah fitur hasil transformasi menjadi 244 fitur.

Pembagian data menghasilkan:
- Data training: 3.539 data.
- Data testing: 885 data.
- Random state: 42.

## Konfigurasi Eksperimen

Eksperimen menggunakan metode Jaringan Syaraf Tiruan dengan algoritma Backpropagation melalui implementasi MLPClassifier dari Scikit-learn.

Pengujian dilakukan dengan membandingkan 24 konfigurasi arsitektur jaringan berdasarkan kombinasi fungsi aktivasi dan jumlah neuron pada hidden layer.

### 1. Pengujian Arsitektur JST

Empat fungsi aktivasi yang digunakan:

- ReLU
- Tanh
- Logistic (Sigmoid)
- Identity

Variasi arsitektur hidden layer yang diuji:

| No. | Hidden Layer | Jumlah Neuron |
|---|---|---|
| 1 | 1 Hidden Layer | 16 |
| 2 | 1 Hidden Layer | 32 |
| 3 | 1 Hidden Layer | 64 |
| 4 | 1 Hidden Layer | 128 |
| 5 | 2 Hidden Layer | 16, 16 |
| 6 | 2 Hidden Layer | 32, 32 |

Kombinasi empat fungsi aktivasi dan enam variasi arsitektur menghasilkan 24 konfigurasi pengujian.

Parameter dasar yang digunakan:
- Solver: Adam
- Learning rate: 0,001
- Batch size: 32
- Maximum iteration: 200
- Random state: 42
- Early stopping: False

Evaluasi pemilihan konfigurasi dilakukan menggunakan Stratified 5-Fold Cross-Validation dengan scoring Macro F1.

**Konfigurasi terbaik berdasarkan hasil pengujian:**

| Parameter | Hasil |
|---|---|
| Hidden Layer | (32,) |
| Activation | Logistic |
| Maximum Iteration | 200 |
| Mean Macro F1 | 0,7070 |
| Std Macro F1 | 0,0119 |

Konfigurasi tersebut menghasilkan nilai rata-rata Macro F1 tertinggi dibandingkan 23 konfigurasi lainnya.

### 2. Pengujian Model Backpropagation

Setelah memperoleh konfigurasi terbaik, dilakukan pelatihan dua model untuk membandingkan pengaruh penyeimbangan kelas terhadap kinerja klasifikasi.

**A. Backpropagation Data Asli**

Model pertama dilatih menggunakan data training tanpa penyeimbangan kelas.

Distribusi kelas data training:
- Dropout: 1.137 data.
- Enrolled: 635 data.
- Graduate: 1.767 data.

**B. Backpropagation dengan Random Oversampling (ROS)**

Model kedua dilatih menggunakan metode Random Oversampling untuk meningkatkan jumlah sampel pada kelas minoritas sehingga distribusi kelas pada data training menjadi seimbang.

Distribusi kelas sebelum dan sesudah ROS:

| Kelas | Sebelum ROS | Sesudah ROS |
|---|---:|---:|
| Dropout | 1.137 | 1.767 |
| Enrolled | 635 | 1.767 |
| Graduate | 1.767 | 1.767 |
| **Total** | **3.539** | **5.301** |

Kedua model menggunakan konfigurasi arsitektur yang sama, yaitu hidden layer (32,), fungsi aktivasi Logistic, solver Adam, dan maximum iteration 200.

## Evaluasi Model

Evaluasi dilakukan menggunakan data testing sebanyak 885 data. Metrik evaluasi yang digunakan meliputi:

- Accuracy
- Precision (Macro Average)
- Recall (Macro Average)
- F1-Score (Macro Average)
- Classification Report
- Confusion Matrix

### Ringkasan Hasil Eksperimen

Perbandingan kinerja kedua model menghasilkan nilai sebagai berikut:

| Metrik | Backpropagation Data Asli | Backpropagation + ROS |
|---|---:|---:|
| Accuracy | 0,7379 | 0,7164 |
| Precision | 0,6707 | 0,6610 |
| Recall | 0,6637 | 0,6660 |
| F1-Score | 0,6659 | 0,6629 |

### Hasil Evaluasi Berdasarkan Kelas

**Backpropagation Data Asli**

| Kelas | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Dropout | 0,73 | 0,75 | 0,74 |
| Enrolled | 0,46 | 0,38 | 0,42 |
| Graduate | 0,82 | 0,86 | 0,84 |

**Backpropagation dengan ROS**

| Kelas | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Dropout | 0,74 | 0,74 | 0,74 |
| Enrolled | 0,42 | 0,47 | 0,44 |
| Graduate | 0,83 | 0,79 | 0,81 |

### Confusion Matrix

Notebook menampilkan visualisasi Confusion Matrix untuk kedua model, yaitu:

1. Confusion Matrix Backpropagation Data Asli.
2. Confusion Matrix Backpropagation dengan Random Oversampling.

Visualisasi digunakan untuk melihat perbandingan jumlah prediksi benar dan kesalahan klasifikasi pada setiap kelas.

### Analisis Hasil

Berdasarkan hasil pengujian, model Backpropagation menggunakan data asli menghasilkan kinerja yang lebih baik dalam hal Accuracy sebesar 0,7379 dan F1-Score sebesar 0,6659 dibandingkan model Backpropagation dengan Random Oversampling yang memperoleh Accuracy sebesar 0,7164 dan F1-Score sebesar 0,6629.

Sementara itu, penggunaan Random Oversampling menghasilkan nilai Recall sebesar 0,6660, sedikit lebih tinggi dibandingkan model data asli sebesar 0,6637. Peningkatan ini juga terlihat pada kelas Enrolled, dengan nilai Recall meningkat dari 0,38 menjadi 0,47.

Hasil tersebut menunjukkan bahwa Random Oversampling membantu meningkatkan kemampuan model dalam mengenali kelas Enrolled, tetapi belum meningkatkan kinerja klasifikasi secara keseluruhan berdasarkan nilai Accuracy dan Macro F1-Score.

Dengan demikian, pada skenario pengujian ini, model Backpropagation menggunakan data asli memberikan hasil keseluruhan yang lebih baik dibandingkan model yang menggunakan Random Oversampling.

## Keterbatasan

Beberapa keterbatasan dalam eksperimen ini meliputi:

1. Pengujian konfigurasi arsitektur JST dibatasi pada 24 kombinasi fungsi aktivasi dan hidden layer.
2. Parameter pelatihan seperti learning rate, batch size, dan maximum iteration menggunakan nilai yang telah ditentukan.
3. Kedua model mencapai batas maximum iteration sebanyak 200 iterasi dan menghasilkan peringatan bahwa proses optimasi belum mencapai konvergensi.
4. Kinerja klasifikasi pada kelas Enrolled masih lebih rendah dibandingkan kelas Dropout dan Graduate.
5. Random Oversampling belum menghasilkan peningkatan pada nilai Accuracy dan Macro F1-Score secara keseluruhan.

Penelitian selanjutnya dapat menguji variasi parameter pelatihan yang lebih luas, menambahkan strategi penanganan ketidakseimbangan kelas, serta melakukan optimasi jumlah iterasi dan konfigurasi arsitektur untuk memperoleh kinerja klasifikasi yang lebih baik.

## Cara Menjalankan

1. Unduh atau clone repository:

   `git clone https://github.com/nrfrjanii-bit/Kelompok_12_JaringanSyarafTiruan.git`

2. Masuk ke direktori repository:

   `cd Kelompok_12_JaringanSyarafTiruan`

3. Instal library yang diperlukan:

   `pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn jupyter`

4. Ekstrak file dataset ZIP yang tersedia di repository.

5. Pastikan file hasil ekstraksi bernama `data.csv`.

6. Buka Google Colab atau Jupyter Notebook.

7. Buka notebook `EksperimenJST.ipynb`.

8. Letakkan file `data.csv` pada lokasi `/content/data.csv` apabila menggunakan Google Colab.

9. Jalankan seluruh cell notebook secara berurutan dari awal sampai akhir.

Notebook akan menjalankan proses pembacaan dataset, preprocessing, pengujian 24 konfigurasi arsitektur JST, pemilihan konfigurasi terbaik, pelatihan model data asli dan ROS, serta evaluasi hasil klasifikasi.

## Teknologi yang Digunakan

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn

## File Repository

- `EksperimenJST.ipynb`: Notebook berisi kode program, proses eksperimen, dan hasil evaluasi model.
- `predict+students+dropout+and+academic+success.zip`: Dataset dalam format ZIP yang digunakan pada penelitian.

## Referensi Dataset

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.

https://doi.org/10.24432/C5MC89
