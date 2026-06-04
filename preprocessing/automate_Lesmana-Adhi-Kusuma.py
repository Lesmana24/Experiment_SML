import pandas as pd
import numpy as np
import os

def preprocess_data(input_path, output_path):
    print(f"Membaca dataset mentah dari: {input_path}")
    # 1. Memuat dataset mentah dari folder lokal
    df = pd.read_csv(input_path)
    
    # 2. Menghapus kolom yang tidak diperlukan untuk pemodelan [cite: 31]
    df_clean = df.drop(columns=['Loan_ID'])
    
    # 3. Menangani Data Kosong (Missing Values) [cite: 31]
    kolom_kategorikal = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History']
    for col in kolom_kategorikal:
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        
    kolom_numerik = ['LoanAmount', 'Loan_Amount_Term']
    for col in kolom_numerik:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
    # 4. Encoding Data Kategorikal (Mengubah teks menjadi angka)
    if 'Loan_Status' in df_clean.columns:
        df_clean['Loan_Status'] = df_clean['Loan_Status'].map({'Y': 1, 'N': 0})
        
    fitur_kategori = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    df_clean = pd.get_dummies(df_clean, columns=fitur_kategori, drop_first=True)
    
    for col in df_clean.columns:
        if df_clean[col].dtype == 'bool':
            df_clean[col] = df_clean[col].astype(int)
            
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 5. Menyimpan data hasil preprocessing ke berkas CSV baru [cite: 328]
    df_clean.to_csv(output_path, index=False)
    print(f"Pembersihan selesai! Data siap latih disimpan di: {output_path}")
    print(f"Ukuran dataset akhir: {df_clean.shape}\n")

if __name__ == "__main__":
    INPUT_DATA_PATH = "loan_train_raw/loan_train.csv"
    OUTPUT_DATA_PATH = "preprocessing/loan_train_preprocessing/loan_clean.csv"
    
    preprocess_data(INPUT_DATA_PATH, OUTPUT_DATA_PATH)