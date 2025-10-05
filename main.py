import pandas as pd
import numpy as np
from scipy import stats
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
import seaborn as sns   
import matplotlib.pyplot as plt


# 2. Load the California housing dataset
df = sklearn.datasets.fetch_california_housing(as_frame=True).frame
print(f"Початковий розмір датасету: {df.shape[0]} рядків, {df.shape[1]} колонок")

df.hist(bins=30, edgecolor='black') 
plt.tight_layout()
plt.show()

# Обчислення метрик базової моделі (без обробки даних)
X_base = df.drop(columns=['MedHouseVal'])
y_base = df['MedHouseVal']
X_train_base, X_test_base, y_train_base, y_test_base = train_test_split(X_base, y_base, test_size=0.2, random_state=42)
model_base = LinearRegression()
model_base.fit(X_train_base, y_train_base)
y_pred_base = model_base.predict(X_test_base)
r2_base = model_base.score(X_train_base, y_train_base)
mae_base = mean_absolute_error(y_test_base, y_pred_base)
mape_base = mean_absolute_percentage_error(y_test_base, y_pred_base)
rmse_base = np.sqrt(sklearn.metrics.mean_squared_error(y_test_base, y_pred_base))
print(f"\nМетрики базової моделі (без обробки):R2 (тренувальна): {r2_base:.2f}, MAE (тестова): {mae_base:.2f}, MAPE (тестова): {mape_base:.2f}, RMSE (тестова): {rmse_base:.2f}")

# 3. Data Preprocessing
z_scores = df[['AveRooms', 'AveBedrms', 'AveOccup', 'Population']].apply(stats.zscore)
outliers = (np.abs(z_scores) > 3).any(axis=1)
df_clean = df[~outliers].copy()
print(f"Розмір після очищення: {df_clean.shape[0]} рядків")

# 4. Correlation Analysis
correlation_matrix = df_clean.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.title("Кореляційна матриця")
plt.show()
print("Кореляція з цільовою змінною:\n", correlation_matrix['MedHouseVal'].sort_values(ascending=False))

# 5. Feature normalization and sampling by train and test
X = df_clean.drop('MedHouseVal', axis=1)
y = df_clean['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)    
print(f"Розмір тренувального набору: {X_train.shape[0]} рядків")
print(f"Розмір тестового набору: {X_test.shape[0]} рядків")
print("Середнє та стандартне відхилення після нормалізації:")
print(f"Train - Mean: {X_train_scaled.mean(axis=0)}, Std: {X_train_scaled.std(axis=0)}")
print(f"Test - Mean: {X_test_scaled.mean(axis=0)}, Std: {X_test_scaled.std(axis=0)}")

# 6. Model training and evaluation
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': sklearn.linear_model.Ridge(alpha=1.0),
    'Lasso Regression': sklearn.linear_model.Lasso(alpha=0.1),
}
for model_name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
# 7. Model evaluation
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(sklearn.metrics.mean_squared_error(y_test, y_pred))
    print(f"{model_name} - MAE: {mae:.4f}, MAPE: {mape:.4f}, R2: {r2:.4f}, RMSE: {rmse:.4f}")

#8. Comparison with base model
print(f"\nМетрики моделі до обробки: MAE: {mae_base:.2f}, MAPE: {mape_base:.2f}, R2: {r2_base:.2f}, RMSE: {rmse_base:.2f}")
