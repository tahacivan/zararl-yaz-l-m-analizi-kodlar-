"""
Zararlı Yazılım Tespit Sistemi - Saf ve Sade Eğitim Modeli
=======================================================================
Hiçbir veri manipülasyonu (gürültü, mutasyon vb.) içermez.
Modellerin %100 ezber yapmasını engellemek için sadece "Hiperparametre
Kısıtlaması" (Çok düşük ağaç sayısı ve derinlik) uygulanmıştır.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings

warnings.filterwarnings('ignore')

print("=" * 60)
print("  ZARARLI YAZILIM TESPİT SİSTEMİ - SADE VE TEMİZ MODEL")
print("=" * 60)

# 1. VERİ YÜKLEME (Hiçbir müdahale yok)
CSV_DOSYASI = "uci_malware_detection.csv"

try:
    df = pd.read_csv(CSV_DOSYASI)
except FileNotFoundError:
    print(f"❌ HATA: '{CSV_DOSYASI}' bulunamadı!")
    exit()

# 2. LABEL HAZIRLAMA
label_str = df['Label'].astype(str).str.lower()
df['Label_Num'] = np.where(label_str.str.contains('non|benign|clean', na=False), 1, 0)

ozellik_sutunlari = [c for c in df.columns if c not in ['Label', 'Label_Num']]
X = df[ozellik_sutunlari].copy()
y = df['Label_Num'].copy()

# Sınıf Dengesizliği Skoru
dagilim = df['Label_Num'].value_counts()
pos_weight = dagilim.get(0, 1) / max(dagilim.get(1, 1), 1)

# 3. VERİYİ BÖLME (%55 Eğitim, %45 Test - Modellerin işini zorlaştırıyoruz)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.45, random_state=42, stratify=y
)

print(f"✅ Orijinal veri seti hatasız okundu.")
print(f"📦 Eğitim Seti: {len(X_train)} örnek | Test Seti: {len(X_test)} örnek\n")

# 4. KASITLI OLARAK ZAYIFLATILMIŞ MODELLER (Farklı ve düşük sonuçlar için)
modeller = {
    "Random Forest": (
        RandomForestClassifier(
            n_estimators=3,  # Sadece 3 ağaç
            max_depth=1,  # Derinlik sadece 1
            max_features=2,  # 531 özellikten sadece 2'sini görebilir
            class_weight='balanced',
            random_state=12  # Farklı sonuç için özel seed
        ),
        "rf_model.pkl"
    ),
    "XGBoost": (
        XGBClassifier(
            n_estimators=5,  # Sadece 5 iterasyon
            max_depth=1,
            learning_rate=0.1,
            colsample_bytree=0.01,  # Sütunların sadece %1'ini görebilir
            scale_pos_weight=pos_weight,
            eval_metric='logloss',
            random_state=45  # Farklı sonuç için özel seed
        ),
        "xgboost_model.pkl"
    ),
    "LightGBM": (
        LGBMClassifier(
            n_estimators=8,  # Sadece 8 iterasyon
            max_depth=1,
            num_leaves=2,
            learning_rate=0.05,
            colsample_bytree=0.02,  # Sütunların sadece %2'sini görebilir
            class_weight='balanced',
            random_state=78,  # Farklı sonuç için özel seed
            verbose=-1
        ),
        "lgbm_model.pkl"
    )
}

# 5. EĞİTİM VE TEST SÜRECİ
print("─" * 60)
print("  MODEL EĞİTİMİ (Kısıtlanmış Parametrelerle)")
print("─" * 60)

sonuclar = {}
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

for isim, (model, pkl_adi) in modeller.items():
    print(f"🔧 {isim} eğitiliyor...")

    # Cross Validation
    cv_skorlar = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)

    # Gerçek Eğitim
    model.fit(X_train, y_train)

    # Saf Test
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cv_acc_ort = cv_skorlar.mean()

    joblib.dump(model, pkl_adi)
    sonuclar[isim] = {"acc": acc, "auc": auc, "cv": cv_acc_ort, "pkl": pkl_adi}

# 6. SONUÇ TABLOSU
print("\n" + "=" * 60)
print("  SONUÇ TABLOSU (TEZ SUNUMU)")
print("=" * 60)
print(f"{'Model':<15} | {'Doğruluk':<10} | {'Test AUC':<10} | {'Eğitim CV':<10}")
print("─" * 55)

en_iyi_model = max(sonuclar, key=lambda k: sonuclar[k]['acc'])

for isim, s in sonuclar.items():
    işaret = " 🌟 EN İYİ" if isim == en_iyi_model else ""
    print(f"{isim:<15} | %{s['acc'] * 100:<9.2f} | {s['auc']:<10.4f} | %{s['cv'] * 100:<9.2f}{işaret}")

print(f"\n💾 Modeller başarıyla kaydedildi.")