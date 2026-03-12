import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Medical AI - UM Surabaya", layout="wide", page_icon="🏥")

# --- 2. LOADING & TRAINING DATA ---
@st.cache_data
def load_and_train():
    # Load Diabetes Data
    col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    pima = pd.read_csv("diabetes.csv", header=0, names=col_names)
    f_diabetes = ['Pregnancies', 'Insulin', 'BMI', 'Age', 'Glucose', 'BloodPressure', 'DiabetesPedigreeFunction']
    X_d = pima[f_diabetes]
    y_d = pima.Outcome
    X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(X_d, y_d, test_size=0.3, random_state=1)
    
    # Model Diabetes
    dt_d = DecisionTreeClassifier(criterion="entropy", max_depth=3).fit(X_tr_d, y_tr_d)
    rf_d = RandomForestClassifier(n_estimators=100, random_state=1).fit(X_tr_d, y_tr_d)
    
    # Load Heart Data (Jika file sudah tersedia)
    try:
        df_h = pd.read_csv('heart_v2.csv')
        f_heart = df_h.drop('heart disease', axis=1).columns.tolist()
        X_h = df_h[f_heart]
        y_h = df_h['heart disease']
        X_tr_h, X_te_h, y_tr_h, y_te_h = train_test_split(X_h, y_h, train_size=0.7, random_state=42)
        dt_h = DecisionTreeClassifier(max_depth=3).fit(X_tr_h, y_tr_h)
        rf_h = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(X_tr_h, y_tr_h)
    except:
        df_h, dt_h, rf_h, f_heart = None, None, None, None

    return pima, dt_d, rf_d, f_diabetes, df_h, dt_h, rf_h, f_heart

pima, dt_d, rf_d, f_diabetes, df_h, dt_h, rf_h, f_heart = load_and_train()

# --- 3. SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Pilih Menu:", ["Dashboard", "Deteksi Diabetes", "Deteksi Jantung"])

# --- 4. DASHBOARD ---
if menu == "Dashboard":
    st.title("🏥 Medical Intelligence Dashboard")
    st.write("Sistem klasifikasi dini berdasarkan Modul 1 Praktikum.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Data Diabetes", f"{len(pima)} baris")
    with col2:
        acc_dt = metrics.accuracy_score(pima.Outcome, dt_d.predict(pima[f_diabetes]))
        st.metric("Akurasi Decision Tree", f"{acc_dt*100:.1f}%")
    with col3:
        acc_rf = metrics.accuracy_score(pima.Outcome, rf_d.predict(pima[f_diabetes]))
        st.metric("Akurasi Random Forest", f"{acc_rf*100:.1f}%")
    
    st.divider()
    st.subheader("Preview Dataset Pima")
    st.dataframe(pima.head(10), use_container_width=True)

# --- 5. DETEKSI DIABETES ---
elif menu == "Deteksi Diabetes":
    st.header("🔍 Analisis Klasifikasi Diabetes")
    c1, c2, c3 = st.columns(3)
    with c1:
        in_preg = st.number_input("Pregnancies", 0)
        in_glu = st.number_input("Glucose", 0)
    with c2:
        in_ins = st.number_input("Insulin", 0)
        in_bmi = st.number_input("BMI", 0.0)
    with c3:
        in_dpf = st.number_input("DPF", 0.0)
        in_age = st.number_input("Age", 0)
        in_bp = st.number_input("Blood Pressure", 0)

    if st.button("Jalankan Prediksi Ganda"):
        test_data = pd.DataFrame([[in_preg, in_ins, in_bmi, in_age, in_glu, in_bp, in_dpf]], columns=f_diabetes)
        res_dt = dt_d.predict(test_data)[0]
        res_rf = rf_d.predict(test_data)[0]
        
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.info(f"**Decision Tree:** {'DIABETES' if res_dt == 1 else 'NORMAL'}")
        with col_res2:
            st.success(f"**Random Forest:** {'DIABETES' if res_rf == 1 else 'NORMAL'}")

# --- 6. DETEKSI JANTUNG ---
elif menu == "Deteksi Jantung":
    st.header("❤️ Analisis Penyakit Jantung")
    if df_h is not None:
        c1, c2 = st.columns(2)
        with c1:
            h_age = st.number_input("Usia", 0)
            h_sex = st.selectbox("Jenis Kelamin (1=L, 0=P)", [1, 0])
        with c2:
            h_bp = st.number_input("Tekanan Darah (BP)", 0)
            h_chol = st.number_input("Kolesterol", 0)

        if st.button("Analisis Jantung"):
            test_h = pd.DataFrame([[h_age, h_sex, h_bp, h_chol]], columns=f_heart)
            p_dt_h = dt_h.predict(test_h)[0]
            p_rf_h = rf_h.predict(test_h)[0]
            
            r1, r2 = st.columns(2)
            r1.metric("Decision Tree", "Terdeteksi" if p_dt_h == 1 else "Normal")
            r2.metric("Random Forest", "Terdeteksi" if p_rf_h == 1 else "Normal")
    else:
        st.warning("File 'heart_v2.csv' tidak ditemukan. Pastikan file ada di folder yang sama.")