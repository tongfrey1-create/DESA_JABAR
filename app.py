import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Sistem Pemetaan Desa Jabar",
    page_icon="🗺️",
    layout="wide"
)
@st.cache_data
def load_data():
    df = pd.read_csv('hasil_clustering_desa_fixed.csv')
    return df

@st.cache_resource
def train_model(df):
    features = ['skor_simpan_pinjam', 'skor_sinyal', 
                'jumlah_alat_teknologi_tepat_guna_perikanan', 
                'jumlah_alat_teknologi_tepat_guna_peternakan', 
                'skor_kesehatan']
    
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Modeling K-Means (Unsupervised)
    model = KMeans(n_clusters=3, random_state=42)
    model.fit(X_scaled)
    
    return model, scaler, features

# Load Data
try:
    df = load_data()
    model, scaler, feature_cols = train_model(df)
    
    cluster_info = {
        0: {
            "nama": "Desa Digital Konsumtif",
            "deskripsi": "Sinyal kuat & akses kesehatan baik, namun minim aktivitas produksi (pertanian/perikanan).",
            "saran": "💡 Fokus pada pengembangan UMKM digital dan jasa pariwisata."
        },
        1: {
            "nama": "Desa Maju Sejahtera",
            "deskripsi": "Infrastruktur lengkap (sinyal/kesehatan) dan memiliki aktivitas ekonomi yang seimbang.",
            "saran": "✅ Pertahankan kualitas layanan, jadikan mentor untuk desa lain."
        },
        2: {
            "nama": "Desa Pedalaman Produktif",
            "deskripsi": "Sangat produktif (banyak alat tani/ikan), namun infrastruktur digital & kesehatan minim.",
            "saran": "⚠️ PRIORITAS: Bangun tower internet dan perbaiki akses jalan/puskesmas."
        }
    }
    
    df['label_cluster'] = df['cluster'].map(lambda x: cluster_info[x]['nama'])
    
except Exception as e:
    st.error(f"Error: {e}. Pastikan file CSV tersedia.")
    st.stop()

st.sidebar.title("🎛️ Filter Analisis")
st.sidebar.write("Gunakan filter ini untuk melihat desa berdasarkan karakteristiknya.")

pilihan_cluster = st.sidebar.multiselect(
    "Pilih Kelompok Desa:",
    options=[0, 1, 2],
    format_func=lambda x: cluster_info[x]['nama'],
    default=[0, 1, 2]
)

daftar_kab = sorted(df['bps_nama_kabupaten_kota'].unique())
pilihan_kab = st.sidebar.multiselect("Pilih Kabupaten/Kota:", daftar_kab)

filtered_df = df[df['cluster'].isin(pilihan_cluster)]
if pilihan_kab:
    filtered_df = filtered_df[filtered_df['bps_nama_kabupaten_kota'].isin(pilihan_kab)]

st.sidebar.divider()
st.sidebar.subheader("📌 Insight Kebijakan")
if len(pilihan_cluster) == 1:
    c_id = pilihan_cluster[0]
    st.sidebar.info(f"**{cluster_info[c_id]['nama']}**")
    st.sidebar.write(cluster_info[c_id]['deskripsi'])
    st.sidebar.warning(cluster_info[c_id]['saran'])
else:
    st.sidebar.write("Pilih satu cluster spesifik di atas untuk melihat rekomendasi kebijakan detail.")


st.title("🗺️ Pemetaan Potensi Desa Jawa Barat")
st.markdown("""
Dashboard ini menggunakan **Machine Learning (Clustering)** untuk mengelompokkan desa berdasarkan:
1.  **Infrastruktur:** Sinyal Telepon & Akses Kesehatan.
2.  **Ekonomi:** Keberadaan BUMDes & Alat Produksi (Ikan/Ternak).
""")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Desa Terfilter", f"{len(filtered_df):,}")
col2.metric("Rata-rata Alat Ikan", f"{filtered_df['jumlah_alat_teknologi_tepat_guna_perikanan'].mean():.0f} Unit")
col3.metric("Rata-rata Skor Sinyal (1-3)", f"{filtered_df['skor_sinyal'].mean():.2f}")
col4.metric("Desa Punya BUMDes", f"{filtered_df['skor_simpan_pinjam'].sum():,} Desa")

st.divider()

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📍 Peta Sebaran Karakteristik")
    fig = px.scatter(
        filtered_df,
        x="jumlah_alat_teknologi_tepat_guna_perikanan",
        y="skor_kesehatan",
        color="label_cluster",
        size="skor_sinyal",
        hover_data=["bps_nama_desa_kelurahan", "bps_nama_kabupaten_kota"],
        title="Peta Kuadran: Produktivitas vs Akses Kesehatan",
        labels={
            "jumlah_alat_teknologi_tepat_guna_perikanan": "Produktivitas (Jml Alat)",
            "skor_kesehatan": "Akses Kesehatan (Skor)",
            "label_cluster": "Kategori"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("📊 Komposisi Cluster")
    if not filtered_df.empty:
        counts = filtered_df['label_cluster'].value_counts().reset_index()
        counts.columns = ['Cluster', 'Jumlah']
        fig_pie = px.pie(counts, values='Jumlah', names='Cluster', hole=0.4, color='Cluster')
        fig_pie.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.write("Tidak ada data.")

st.subheader("📈 Perbandingan Profil Cluster")
st.write("Grafik ini menunjukkan kenapa sebuah desa masuk ke kelompok tertentu (rata-rata nilai fitur).")

avg_df = df.groupby('label_cluster')[feature_cols].mean().reset_index()
avg_melt = avg_df.melt(id_vars='label_cluster', var_name='Fitur', value_name='Nilai Rata-rata')

fig_bar = px.bar(
    avg_melt, x='Fitur', y='Nilai Rata-rata', color='label_cluster', barmode='group',
    title="Karakteristik Pembeda Utama"
)
st.plotly_chart(fig_bar, use_container_width=True)

st.subheader("📂 Daftar Desa")
search = st.text_input("Cari Desa/Kabupaten:", "")
if search:
    res = filtered_df[
        filtered_df['bps_nama_desa_kelurahan'].str.contains(search, case=False) |
        filtered_df['bps_nama_kabupaten_kota'].str.contains(search, case=False)
    ]
else:
    res = filtered_df.head(100)

st.dataframe(
    res[['bps_nama_desa_kelurahan', 'bps_nama_kabupaten_kota', 'label_cluster'] + feature_cols],
    hide_index=True
)
