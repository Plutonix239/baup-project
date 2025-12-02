"""
CELLULE 23 CORRIGÉE - Machine Learning Models
Copiez ce code dans la Cellule 23 du notebook new_business_analysis.ipynb
"""

print("="*70)
print("MACHINE LEARNING MODELS")
print("="*70)

results = {}

# IMPORTANT: Normalize data for distance-based models (KNN) and tree-based models
# This is critical because features have very different scales:
# - GDP: billions of dollars (e.g., 1e12)
# - CPI: 0-100 scale
# - Labor: percentage (0-100)
# - Political Stability: percentile (0-100)
# - Trade: percentage (0-200+)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 1. Linear Regression (baseline) - doesn't need scaling
print("\n1. LINEAR REGRESSION")
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)
results['Linear Regression'] = {'RMSE': rmse_lr, 'R2': r2_lr}
print(f"   RMSE: {rmse_lr:.4f}")
print(f"   R²: {r2_lr:.4f}")

# 2. Random Forest - doesn't strictly need scaling but can help
print("\n2. RANDOM FOREST")
rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
results['Random Forest'] = {'RMSE': rmse_rf, 'R2': r2_rf}
print(f"   RMSE: {rmse_rf:.4f}")
print(f"   R²: {r2_rf:.4f}")

# 3. Decision Tree - using scaled data for better performance
print("\n3. DECISION TREE (with normalized data)")
dt = DecisionTreeRegressor(random_state=42, max_depth=10)
dt.fit(X_train_scaled, y_train)
y_pred_dt = dt.predict(X_test_scaled)
rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))
r2_dt = r2_score(y_test, y_pred_dt)
results['Decision Tree'] = {'RMSE': rmse_dt, 'R2': r2_dt}
print(f"   RMSE: {rmse_dt:.4f}")
print(f"   R²: {r2_dt:.4f}")

# 4. KNN - CRITICAL: must use scaled data (distance-based algorithm)
print("\n4. K-NEAREST NEIGHBORS (k=5, with normalized data)")
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)
rmse_knn = np.sqrt(mean_squared_error(y_test, y_pred_knn))
r2_knn = r2_score(y_test, y_pred_knn)
results['KNN'] = {'RMSE': rmse_knn, 'R2': r2_knn}
print(f"   RMSE: {rmse_knn:.4f}")
print(f"   R²: {r2_knn:.4f}")

# Summary
print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)
results_df = pd.DataFrame(results).T.sort_values('R2', ascending=False)
print(results_df)

print(f"\n✓ Best model: {results_df.index[0]} (R² = {results_df['R2'].iloc[0]:.4f})")


