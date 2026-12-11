# A — 法语报告章节（定稿）

> 成员 A 负责的 5 个法语章节，最终版，可直接交 C 整合进 Notebook。
> 来源：`01_EDA.ipynb`（§1–§3）＋ `03_Logistic_Regression.ipynb`（§4–§5）。
> 数字已核对真实输出（2026-11-26）；术语已对齐 C 的 Poster（定稿 2026-12-11）。

**Conventions terminologiques（与 Poster 统一）**：
- 目标概念：`churn` 为术语，首见括注 **résiliation**；正文一律用 **résiliation**。
- 指标：**exactitude**（= accuracy）、**précision**（= precision）、**rappel**（= recall）、F1、ROC-AUC。
- 用 **« clients ayant résilié »**，不用 anglicisme « churners »。

---

## 1. Présentation du jeu de données

**Problématique** : peut-on prédire la résiliation (*churn*) d'un client télécom à partir de ses caractéristiques contractuelles et d'usage, afin d'identifier les clients à risque et de cibler les actions de rétention ?

Le jeu de données (IBM Telco Customer Churn) contient **7 043 clients** et **21 variables** : 1 identifiant (`customerID`), 19 caractéristiques et 1 cible `Churn`. Les 19 caractéristiques se répartissent en :

- **3 numériques** à standardiser : `tenure`, `MonthlyCharges`, `TotalCharges` ;
- **1 binaire** (0/1) conservée telle quelle : `SeniorCitizen` ;
- **15 catégorielles** encodées en one-hot.

Après prétraitement (one-hot `drop="if_binary"`), on obtient **26 caractéristiques** — répartition identique à celle de `src/common.py`.

---

## 2. Analyse exploratoire des données

**Déséquilibre des classes** : 5 174 « No » (73,5 %) contre 1 869 « Yes » (26,5 %), déséquilibre modéré. L'exactitude seule est donc trompeuse (prédire toujours « No » atteindrait déjà 73,5 %) ; on privilégie le **rappel** et le F1.

**Facteurs associés à la résiliation** :

- Contrat **au mois** : 42,7 % de résiliation, contre 11,3 % (1 an) et 2,8 % (2 ans).
- **Fibre optique** : 41,9 %, contre 19,0 % en DSL et 7,4 % sans Internet.
- Paiement par **chèque électronique** : 45,3 %.
- Absence d'**OnlineSecurity** (41,8 %) et de **TechSupport** (41,6 %) chez les clients disposant d'Internet.
- Clients **seniors** : 41,7 % contre 23,6 %.
- Les clients ayant résilié ont une **ancienneté plus faible** (médiane 10 mois contre 38) et des **charges mensuelles plus élevées** (moyenne 74,4 contre 61,3).
- Le **genre** ne montre quasiment aucune différence (26,9 % vs 26,2 %).

---

## 3. Qualité des données

- **Identifiants dupliqués** : 0.
- **Valeurs manquantes** : seules 11 lignes de `TotalCharges` sont vides, et elles correspondent toutes à des clients avec `tenure = 0` (nouveaux clients, pas encore facturés). → Imputation par **0** (via `SimpleImputer` dans le pipeline).
- **Valeurs aberrantes** : aucune valeur négative sur les variables numériques.
- **Catégories redondantes** : `"No internet service"` fusionné avec `"No"` pour les 6 services (l'information est déjà portée par `InternetService`) ; `"No phone service"` fusionné avec `"No"` pour `MultipleLines` (portée par `PhoneService`).
- `TotalCharges` est lue en texte et convertie en numérique lors du nettoyage.

---

## 4. Modèles de référence (DummyClassifier)

Un classifieur naïf qui prédit toujours la classe majoritaire (« No ») sert de **plancher** : tout modèle réel doit faire mieux.

Résultats (validation croisée stratifiée à 5 plis) :

- F1 = rappel = précision = **0** (aucun client à risque détecté) ;
- exactitude = **0,735** ; ROC-AUC = **0,5**.

C'est exactement le comportement d'un modèle qui « ne fait rien » : il ne détecte aucune résiliation.

---

## 5. Régression logistique

**Pourquoi ce modèle ?** Linéaire et directement interprétable : chaque coefficient indique la direction de l'effet d'une variable sur le log-odds de la résiliation. Adapté à une cible binaire, rapide à entraîner ; la régularisation L2 (paramètre `C`) gère la colinéarité introduite par l'encodage one-hot.

**Choix de C** : `GridSearchCV` sur `C ∈ [10⁻³, 10³]` (13 valeurs, échelle log). Le F1 augmente quand on relâche la régularisation puis se stabilise autour de 0,597 dès `C ≈ 30` ; `C = 100` est retenu dans cette zone de plateau — choix robuste, pas un pic isolé.

**Résultats (validation croisée, mêmes plis que le classifieur naïf)** :

| Modèle | F1 | Précision | Rappel | Exactitude | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (most_frequent) | 0,000 | 0,000 | 0,000 | 0,735 | 0,500 |
| Régression logistique (C=100) | 0,597 | 0,655 | 0,550 | 0,804 | 0,846 |

La régression logistique domine le plancher sur tous les critères, surtout le F1 (0,60 vs 0) et l'AUC (0,85 vs 0,50). Son rappel de 0,55 identifie 55 % des clients qui vont réellement résilier.

**Interprétation des coefficients** (plus fortes magnitudes) :

- `InternetService = No` (−3,68) et `Fiber optic` (+1,94) : sans Internet le risque chute, avec la fibre il augmente — cohérent avec l'EDA (7,4 % vs 41,9 %).
- `Contract = Two year` (−1,54) / `One year` (−0,87) : un engagement long protège.
- `tenure` (−1,29) : plus le client est ancien, moins il résilie.
- `MonthlyCharges` (−2,42) : **signe à lire avec prudence** (voir ci-dessous).

**Attention — « coefficient ≠ causalité »** : un coefficient mesure une association *conditionnelle* (les autres variables étant fixées), pas un effet causal. Deux pièges :

1. **Colinéarité** : `MonthlyCharges` est fortement corrélé à `InternetService` (la fibre coûte plus cher) et à `Contract` (le mensuel coûte plus cher). Une fois ces variables contrôlées, son coefficient devient négatif alors que l'EDA bivariée montrait un lien positif (74,4 vs 61,3). C'est un artefact de multicolinéarité, pas une preuve que « payer plus protège ».
2. **Pas de catégorie de référence** pour les variables à 3+ modalités : `drop="if_binary"` conserve toutes les catégories de `InternetService`, `Contract` et `PaymentMethod` ; les coefficients de ces blocs se lisent ensemble, pas relativement à une catégorie omise.

**Conclusion** : la régression logistique dépasse largement le classifieur naïf (F1 0,60 vs 0 ; AUC 0,85 vs 0,50) tout en restant interprétable. Son rappel de 0,55 est le point de vigilance (manquer un client qui va résilier coûte cher). Le jeu de test reste réservé à l'évaluation finale.
