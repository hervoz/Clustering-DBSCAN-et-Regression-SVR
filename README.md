# Clustering DBSCAN et Regression SVR

Un projet d'apprentissage automatique combinant le clustering DBSCAN et la régression Support Vector Regression (SVR) pour analyser et prédire les prix immobiliers dans le comté de King (Washington, USA).

## Description du Projet

Ce projet implémente deux techniques fondamentales de machine learning :

**DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**
- Segmente les propriétés immobilières en groupes spatiaux basés sur la densité
- Identifie des "micro-marchés" distincts dans les données géographiques
- Détecte les anomalies (propriétés atypiques)

**SVR (Support Vector Regression)**
- Prédit les prix des propriétés basé sur les caractéristiques immobilières
- Capture les relations non-linéaires complexes entre les variables
- Offre une meilleure généralisation sur de nouvelles données

## Objectifs

1. Découvrir les patterns spatiaux dans les données immobilières
2. Nettoyer et préparer les données pour la modélisation
3. Appliquer le clustering DBSCAN pour identifier les zones d'intérêt
4. Entraîner un modèle SVR pour prédire les prix avec précision
5. Évaluer les performances des modèles et optimiser les hyperparamètres

## Dataset

**Fichier:** kc_house_data.csv

**Caractéristiques:**
- 21,613 observations (transactions immobilières)
- 21 variables descriptives
- Période couverte: mai 2014 à mai 2015
- Zone géographique: comté de King, Washington (incluant Seattle)
- Pas de valeurs manquantes
- 177 propriétés avec transactions multiples (revendues plusieurs fois)

**Variables principales:**
- `price` : Prix de vente (variable cible)
- `lat`, `long` : Coordonnées géographiques
- `sqft_living` : Surface habitable en pieds carrés
- `bedrooms`, `bathrooms` : Nombre de chambres et salles de bain
- `grade` : Qualité globale (échelle 1-13)
- `condition` : État de la propriété (échelle 1-5)
- `yr_built` : Année de construction
- `yr_renovated` : Année de dernière rénovation (0 si jamais rénovée)

## Prérequis

### Système

- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Dépendances Python

```
pandas >= 1.3.0
numpy >= 1.20.0
scikit-learn >= 0.24.0
matplotlib >= 3.3.0
seaborn >= 0.11.0
scipy >= 1.7.0
jupyter >= 1.0.0
```

## Installation

### 1. Cloner le repository

```bash
git clone https://github.com/hervoz/Clustering-DBSCAN-et-Regression-SVR.git
cd Clustering-DBSCAN-et-Regression-SVR
```

### 2. Créer un environnement virtuel (recommandé)

**Sur Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Sur macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

Si le fichier requirements.txt n'existe pas, installez manuellement :

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy jupyter
```

### 4. Ajouter les données

Placez le fichier `kc_house_data.csv` à la racine du projet ou modifiez la variable `DATA_PATH` dans le notebook.

## Structure du Projet

```
Clustering-DBSCAN-et-Regression-SVR/
├── README.md                    # Documentation du projet
├── requirements.txt             # Dépendances Python
├── kc_house_data.csv           # Dataset immobilier
└── projet_finale.ipynb         # Notebook principal avec toute l'analyse
```

## Utilisation

### Lancer le notebook

```bash
jupyter notebook projet_finale.ipynb
```

Le notebook contient les sections suivantes :

1. **Imports et Configuration**
   - Initialisation des bibliothèques
   - Configuration des paramètres globaux (RANDOM_STATE, styles)

2. **Chargement et Exploration des Données**
   - Chargement du CSV
   - Analyse de la structure (dimensions, types, valeurs manquantes)
   - Identification des doublons et anomalies
   - Statistiques descriptives

3. **Préparation des Données**
   - Nettoyage des données
   - Normalisation/Standardisation
   - Encodage des variables catégoriques
   - Sélection des features pertinentes

4. **Application du DBSCAN**
   - Tuning des paramètres (eps, min_samples)
   - Identification des clusters
   - Analyse des zones géographiques
   - Visualisation des micro-marchés

5. **Modélisation SVR**
   - Séparation train/test
   - Tuning des hyperparamètres via GridSearchCV
   - Entraînement du modèle optimal
   - Évaluation des performances (MSE, R², MAE)

6. **Résultats et Interprétation**
   - Visualisations des prédictions
   - Comparaison modèle vs réalité
   - Analyse des erreurs
   - Recommandations

## Résultats Attendus

Après l'exécution du notebook, vous obtiendrez :

- **Clustering DBSCAN:** Identification de 4-8 micro-marchés distincts avec des prix moyens différents
- **Modèle SVR:** 
  - R² Score: > 0.75 (explique plus de 75% de la variance des prix)
  - RMSE: < 200,000 USD
  - MAE: < 150,000 USD

## Configuration des Hyperparamètres

### DBSCAN

- `eps`: Distance maximale entre deux points (à ajuster selon votre distance moyenne)
- `min_samples`: Nombre minimal de points pour former un cluster (généralement 5-10)
- `metric`: Distance utilisée ('euclidean', 'haversine' pour coordonnées géographiques)

**Recommandation:** Pour les coordonnées géographiques, utilisez `metric='haversine'` avec `eps` en radians (~0.01 pour Seattle).

### SVR

- `kernel`: Type de noyau ('rbf', 'linear', 'poly')
- `C`: Paramètre de régularisation (généralement 1-1000)
- `gamma`: Influence d'un exemple (auto, scale, ou valeur spécifique)
- `epsilon`: Marge d'erreur acceptable

**Recommandation:** Commencez avec kernel='rbf', C=100, gamma='scale'.

## Auteurs

Groupe 8 :
- SONGA Herve
- KPOTY Ezeckiel
- AKOUNDA Abner
- EFIA dieudonne

## Licence

Ce projet est fourni à titre éducatif. Consultez le fichier LICENSE s'il existe.

## Support et Questions

Pour des questions ou des problèmes :
- Vérifiez que toutes les dépendances sont installées
- Assurez-vous que le fichier de données est au bon chemin
- Consultez les commentaires détaillés dans le notebook
- Vérifiez que Python 3.8+ est utilisé

## Améliorations Futures

- Expérimenter avec d'autres algorithmes de clustering (K-means, Hierarchical)
- Tester différents kernels SVR (polynomial, linéaire)
- Ajouter de features d'ingénierie (interaction terms, polynomial features)
- Implémenter une validation croisée plus robuste
- Créer une API pour les prédictions en temps réel
- Développer une interface web interactive

## Notes Importantes

1. Les données contiennent 177 propriétés vendues plusieurs fois - ces transactions ne sont pas dupliquées mais représentent des revendites.
2. La standardisation des features est cruciale avant DBSCAN et SVR.
3. Le RANDOM_STATE=42 est fixé partout pour assurer la reproductibilité.
4. Pour les coordonnées géographiques, préférez la distance Haversine.
5. Les hyperparamètres proposés sont des points de départ - ajustez selon vos résultats.
