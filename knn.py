import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import math
import matplotlib.pyplot as plt
import seaborn as sns

# Membaca dataset
df = pd.read_csv('data_banknote_authentication.txt', 
                 sep=',', header=None,
                 names=['Variance', 
                 'Skewness', 
                 'Curtosis', 
                 'Entropy', 
                 'Class'])
print('DATA:')
print(df.head(10))

# Mengidentifikasi Missing Values
print("\nMengidentifikasi Missing Values pada data:")
print(df.isnull().sum())

# Visualisasi Boxplot Data
plt.figure(figsize=(6, 4))
sns.boxplot(data=df[['Variance', 'Skewness', 'Curtosis', 'Entropy']])
plt.title('Visualisasi Data')
plt.show()

# Menampilkan dan menghapus data yang terduplikasi
duplikat = df[df.duplicated()]
print("\nData yang terduplikasi:")
print(duplikat)

jumlah_duplikat = duplikat.shape[0]
print(f"\nJumlah data yang terduplikasi: {jumlah_duplikat}")

df_cleaned = df.drop_duplicates()
print("\nDataset setelah menghapus data yang terduplikasi:")
print(df_cleaned.head())

# Menghitung Outliers
numerical_df = df_cleaned.drop(columns='Class')
Q1 = numerical_df.quantile(0.25)
Q3 = numerical_df.quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.0 * IQR
upper_bound = Q3 + 1.0 * IQR

outliers = numerical_df.apply(lambda row: (row < lower_bound) | (row > upper_bound), axis=1).any(axis=1)
outlier_data = df_cleaned[outliers]
print(f"\nJumlah data outliers:{outlier_data.shape[0]}")

# Menghapus Outliers
df_cleaned = df_cleaned[~outliers]
print("\nDataset setelah menghapus outliers:")
print(df_cleaned)

# Visualisasi Boxplot setelah Menghapus Outliers
plt.figure(figsize=(6, 4))
sns.boxplot(data=df_cleaned[['Variance', 'Skewness', 'Curtosis', 'Entropy']])
plt.title('Boxplot untuk Fitur Setelah Penghapusan Outliers')
plt.show()

# Visualisasi hubungan antar fitur
plt.figure(figsize=(11, 5))
sns.pairplot(df_cleaned, hue='Class', diag_kind='kde')
plt.show()

# Standarisasi data
scaler = StandardScaler()
X_standar = scaler.fit_transform(df_cleaned[['Variance', 'Skewness', 'Curtosis', 'Entropy']])

# Membagi dataset menjadi data latih dan uji
X_latih, X_uji, Y_latih, Y_uji = train_test_split(X_standar, 
                                                  df_cleaned['Class'], 
                                                  test_size=0.1, 
                                                  random_state=42)

# Menentukan nilai k menggunakan rule of thumb
n = len(X_latih)  # Jumlah data pelatihan
k = math.floor(math.sqrt(n))

print(f"\nNilai k yang dihitung dengan rule of thumb adalah {k}")

# Melatih model KNN
knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
knn.fit(X_latih, Y_latih)

# Memprediksi data uji
y_pred = knn.predict(X_uji)

class_report = classification_report(Y_uji, y_pred)
print("\nClassification Report:")
print(class_report)

# Membuat plot heatmap untuk confusion matrix
conf_matrix = confusion_matrix(Y_uji, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['0', '1'], yticklabels=['0', '1'])
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Confusion Matrix')
plt.show()

# Cross-validation
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)  # 10-fold cross-validation
cv_scores = cross_val_score(knn, X_standar, df_cleaned['Class'], cv=cv, scoring='accuracy')

# Round cv_scores to 2 decimal places
cv_scores_rounded = np.round(cv_scores, 2)

print(f"\nCross-validation scores: {cv_scores_rounded}")
print(f"Mean accuracy: {cv_scores_rounded.mean():.2f}")
print(f"Standard deviation of accuracy: {cv_scores_rounded.std():.2f}")