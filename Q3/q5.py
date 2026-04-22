import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

# Les données 
train_df = pd.read_csv("HeartFailure_train.csv")
test_df = pd.read_csv("HeartFailure_test.csv")

#==== Q5 ====#

res = []

for i in range(100):
    # échantillonnage
    train_sub = train_df.sample(frac=0.9, random_state=i)
    test_single = test_df.sample(n=80, random_state=i)
    
    # séparation features/target 
    X_train = train_sub.drop(['HeartFailure'], axis=1)
    y_train = train_sub['HeartFailure']
    X_test_single = test_single.drop(['HeartFailure'], axis=1)
    y_test_single = test_single['HeartFailure']

    # Entrainement modele
    dtc = DecisionTreeClassifier(criterion='entropy', min_impurity_decrease=0.01, max_depth=10, class_weight='balanced', random_state=0)
    dtc.fit(X_train, y_train)
    
    # BCR individuel (Q1/Q2)
    y_pred_single = dtc.predict(X_test_single)
    indiv_test_bcr = balanced_accuracy_score(y_test_single, y_pred_single)
    
    # Def de l'intervalle de confiance
    tn, fp, fn, tp = confusion_matrix(y_test_single, y_pred_single).ravel()
    p1 = tp / (tp + fn)
    n1 = (tp + fn)
    p2 = tn / (tn + fp)
    n2 = (tn + fp)

    # calcul de celui-ci
    variance = 0.25 * ((p1 * (1 - p1) / n1) + (p2 * (1 - p2) / n2))
    sigma = np.sqrt(variance)
    ci_lower = indiv_test_bcr - 1.96 * sigma
    ci_upper = indiv_test_bcr + 1.96 * sigma
    
    # Resampling 200 folds (Q3/Q4)
    fold_bcrs = []
    for j in range(200):
        test_fold = test_df.sample(n=80, random_state=(i + 1) * j) # consigne : (i+1)*j
        X_fold = test_fold.drop(['HeartFailure'], axis=1)
        y_fold = test_fold['HeartFailure']
        
        # predict et bcr
        y_pred_fold = dtc.predict(X_fold)
        fold_bcrs.append(balanced_accuracy_score(y_fold, y_pred_fold))
    
    # intervalle de confiance (thm central limite)
    mean_test_bcr = np.mean(fold_bcrs)
    obs_lower = np.percentile(fold_bcrs, 2.5)
    obs_upper = np.percentile(fold_bcrs, 97.5)
    
    # ajout au df
    res.append([indiv_test_bcr, ci_lower, ci_upper, mean_test_bcr, obs_lower, obs_upper])

# res df
frame = pd.DataFrame(res, columns=["indiv_test_bcr", "CI_lower_bound", "CI_upper_bound", "mean_test_bcr", "observed_lower_bound", "observed_upper_bound"])
print(frame)