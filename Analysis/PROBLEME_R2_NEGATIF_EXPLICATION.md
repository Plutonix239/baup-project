# Problème du R² Négatif pour KNN et Decision Tree

## 🔍 Diagnostic du Problème

Vos amis ont trouvé un **R² négatif** pour le KNN et le Decision Tree. Voici pourquoi :

### Cause Principale : **Absence de Normalisation des Données**

Dans la **Cellule 23** du notebook `new_business_analysis.ipynb`, les modèles KNN et Decision Tree sont entraînés **SANS normalisation** des données.

### Pourquoi c'est un problème ?

1. **KNN (K-Nearest Neighbors)** :
   - Utilise des **distances euclidiennes** pour trouver les voisins les plus proches
   - Si les variables ont des échelles très différentes, la variable avec la plus grande échelle **domine complètement** les calculs de distance
   - Exemple : 
     - GDP : milliards de dollars (ex: 1,000,000,000,000)
     - CPI : 0-100
     - Labor : 0-100%
     - Trade : 0-200%
   - Résultat : KNN ne "voit" pratiquement que la variable GDP, ignorant les autres

2. **Decision Tree** :
   - Moins sensible à l'échelle, mais la normalisation peut quand même améliorer les performances
   - Dans certains cas, sans normalisation, l'arbre peut faire de mauvais choix de splits

3. **R² Négatif** :
   - Un R² négatif signifie que le modèle fait des prédictions **pires que simplement prédire la moyenne** de y
   - Cela arrive quand le modèle est complètement désorienté par les échelles différentes

## ✅ Solution

### Correction à apporter dans la Cellule 23

Il faut **normaliser les données** avec `StandardScaler` avant d'entraîner KNN et Decision Tree :

```python
# AVANT (INCORRECT - cause le R² négatif)
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)  # ❌ Données non normalisées

dt = DecisionTreeRegressor(random_state=42, max_depth=10)
dt.fit(X_train, y_train)  # ❌ Données non normalisées

# APRÈS (CORRECT)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)  # ✅ Données normalisées

dt = DecisionTreeRegressor(random_state=42, max_depth=10)
dt.fit(X_train_scaled, y_train)  # ✅ Données normalisées
```

## 📝 Code Corrigé Complet

Voici la version corrigée de la Cellule 23 :

```python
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
```

## 🎯 Points Clés

1. **StandardScaler** est déjà importé dans la Cellule 2, mais n'était pas utilisé pour les modèles ML
2. **KNN** est particulièrement sensible - **DOIT** utiliser des données normalisées
3. **Decision Tree** bénéficie aussi de la normalisation
4. **Linear Regression** et **Random Forest** peuvent fonctionner sans normalisation, mais c'est une bonne pratique de normaliser quand même

## 📊 Résultats Attendus Après Correction

Après cette correction, vous devriez voir :
- **R² positif** pour KNN (probablement entre 0.3 et 0.6)
- **R² positif** pour Decision Tree (probablement entre 0.4 et 0.7)
- Des performances beaucoup plus cohérentes entre les modèles

## 🔗 Localisation des Fichiers

- **Notebook** : `Analysis/new_business_analysis.ipynb`
- **Cellule à corriger** : Cellule 23 (Step 11: Machine Learning Models)
- **Données** : `Cleaned Data/Dependent Variables/` et `Cleaned Data/Independent Variables/`


