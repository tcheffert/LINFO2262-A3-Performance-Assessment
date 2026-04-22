#==== Q1 ====#
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score

train_df = pd.read_csv("HeartFailure_train.csv")
test_df = pd.read_csv("HeartFailure_test.csv")


# échantillonnage training set (90% sans remise)
train_sub = train_df.sample(frac=0.9, random_state=0)

# échantillonnage du test set (80 ex distincts)
test_sub = test_df.sample(n=80, random_state=0)

# On drop la target
X_train = train_sub.drop(['HeartFailure'], axis=1)
y_train = train_sub['HeartFailure']
X_test = test_sub.drop(['HeartFailure'], axis=1)
y_test = test_sub['HeartFailure']

# DecisionTreeClassifier
dtc = DecisionTreeClassifier(criterion='entropy', min_impurity_decrease=0.01, max_depth=10, class_weight='balanced', random_state=0)
dtc.fit(X_train, y_train)

# Prédiction et calcul du BCR 
y_pred = dtc.predict(X_test)
test_bcr = balanced_accuracy_score(y_test, y_pred)

print(f"Test BCR: {test_bcr:.4f}")

#==== Q2 ====#
import numpy as np
from sklearn.metrics import confusion_matrix

# Calcul de la matrice de confusion pour obtenir p1, p2, n1, n2
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

n1 = tp + fn  # Total positifs
n2 = tn + fp  # Total négatifs

p1_hat = tp / n1 if n1 > 0 else 0
p2_hat = tn / n2 if n2 > 0 else 0

# Calcul de la variance
variance = 0.25 * ((p1_hat * (1 - p1_hat) / n1) + (p2_hat * (1 - p2_hat) / n2))
se = np.sqrt(variance)

# Bornes de l'intervalle de confiance à 95% (Z = 1.96)
CI_lower_bound = test_bcr - 1.96 * se
CI_upper_bound = test_bcr + 1.96 * se

print(f"CI: ({CI_lower_bound:.3f}, {CI_upper_bound:.3f})")

#==== Q3 ====#
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score
import numpy as np

# Les données 
train_df = pd.read_csv("HeartFailure_train.csv")
test_df = pd.read_csv("HeartFailure_test.csv")

# tableau de res
test_bcrs = []

# 200 folds de test
for i in range(200):
    # échantillonnage
    test_sub_i = test_df.sample(n=80, random_state=i)
    
    # séparation features/target
    X_test_i = test_sub_i.drop(['HeartFailure'], axis=1)
    y_test_i = test_sub_i['HeartFailure']
    
    # predict avec le même modèle que la q1
    y_pred_i = dtc.predict(X_test_i)
    
    # BCR + append
    bcr_i = balanced_accuracy_score(y_test_i, y_pred_i)
    test_bcrs.append(bcr_i)

mean_test_bcr = sum(test_bcrs) / len(test_bcrs)
print(f"Mean Test BCR over 200 folds: {mean_test_bcr:.4f}")

#==== Q4 ====#
# Calcul des percentiles 2.5 et 97.5
observed_lower_bound = np.percentile(test_bcrs, 2.5)
observed_upper_bound = np.percentile(test_bcrs, 97.5)

# Affichage pour ton rapport
print(f"{observed_lower_bound:.3f}, {observed_upper_bound:.3f}")