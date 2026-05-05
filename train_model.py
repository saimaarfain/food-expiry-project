import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
import xgboost as xgb
import joblib, json

# Install first: pip install xgboost
df = pd.read_csv('data/food_expiry_dataset.csv')

# ── Encoders ────────────────────────────────────────────────────────
le_food     = LabelEncoder()
le_storage  = LabelEncoder()
le_category = LabelEncoder()
le_cuisine  = LabelEncoder()
le_status   = LabelEncoder()

df['food_enc']     = le_food.fit_transform(df['food_item'])
df['storage_enc']  = le_storage.fit_transform(df['storage_type'])
df['category_enc'] = le_category.fit_transform(df['category'])
df['cuisine_enc']  = le_cuisine.fit_transform(df['cuisine'])
df['status_enc']   = le_status.fit_transform(df['status'])

# ── Feature engineering ─────────────────────────────────────────────
df['temp_humidity_interaction'] = df['temperature'] * df['humidity'] / 100
df['spoilage_risk_index']       = (df['perishability_index'] * df['temperature']) / (100 - df['humidity'] + 1)
df['is_high_temp']              = (df['temperature'] > 30).astype(int)
df['is_high_humidity']          = (df['humidity'] > 75).astype(int)
df['is_high_co2']               = (df['co2_level'] > 1000).astype(int)
df['combined_stress']           = df['is_high_temp'] + df['is_high_humidity'] + df['is_high_co2']

FEATURES = [
    'food_enc', 'storage_enc', 'category_enc', 'cuisine_enc',
    'temperature', 'humidity', 'co2_level',
    'moisture_content', 'protein_content', 'fat_content', 'perishability_index',
    'temp_humidity_interaction', 'spoilage_risk_index',
    'is_high_temp', 'is_high_humidity', 'is_high_co2', 'combined_stress'
]

X = df[FEATURES]
y_days   = df['days_remaining']
y_status = df['status_enc']

X_train, X_test, yd_train, yd_test = train_test_split(X, y_days,   test_size=0.2, random_state=42)
_,       _,      ys_train, ys_test  = train_test_split(X, y_status, test_size=0.2, random_state=42)

# ── Model 1: XGBoost Regressor ──────────────────────────────────────
print("Training XGBoost Regressor...")
xgb_reg = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
)
xgb_reg.fit(X_train, yd_train)
mae = mean_absolute_error(yd_test, xgb_reg.predict(X_test))
print(f"XGBoost Regression MAE: {mae:.2f} days")

# ── Model 2: XGBoost Classifier ─────────────────────────────────────
print("Training XGBoost Classifier...")
xgb_clf = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0,
    eval_metric='mlogloss', use_label_encoder=False
)
xgb_clf.fit(X_train, ys_train)
acc = accuracy_score(ys_test, xgb_clf.predict(X_test))
print(f"XGBoost Classification Accuracy: {acc*100:.1f}%")
print(classification_report(ys_test, xgb_clf.predict(X_test), target_names=le_status.classes_))

# ── Save everything ─────────────────────────────────────────────────
joblib.dump(xgb_reg,    'models/regressor.pkl')
joblib.dump(xgb_clf,    'models/classifier.pkl')
joblib.dump(le_food,    'models/le_food.pkl')
joblib.dump(le_storage, 'models/le_storage.pkl')
joblib.dump(le_category,'models/le_category.pkl')
joblib.dump(le_cuisine, 'models/le_cuisine.pkl')
joblib.dump(le_status,  'models/le_status.pkl')

# Feature importance
fi = pd.Series(xgb_reg.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop 10 Features:\n", fi.head(10))

meta = {
    'food_items':    list(le_food.classes_),
    'storage_types': list(le_storage.classes_),
    'categories':    list(le_category.classes_),
    'cuisines':      list(le_cuisine.classes_),
    'status_labels': list(le_status.classes_),
    'features':      FEATURES,
    'model_metrics': {'mae': round(mae,2), 'accuracy': round(acc*100,1)}
}
with open('models/meta.json', 'w') as f:
    json.dump(meta, f)

print("\nAll models saved!")