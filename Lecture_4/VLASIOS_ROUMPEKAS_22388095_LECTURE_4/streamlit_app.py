# -*- coding: utf-8 -*-
"""
Streamlit web app βασισμένη στο HOMEWORK_04_assistance.py

Pipeline (όπως στον αρχικό κώδικα):
  φόρτωση δεδομένων -> κανονικοποίηση -> μείωση χαρακτηριστικών (φίλτρα / RFE)
  -> εξαντλητική αναζήτηση συνδυασμών χαρακτηριστικών (>= 2 features)
  -> αξιολόγηση (LOO / K-Fold / Hold-Out) -> καλύτερος συνδυασμός + γραφήματα

Εκτέλεση:   streamlit run streamlit_app.py
"""
import time
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn import preprocessing

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# ΣΤΑΘΕΡΕΣ (ίδιες με τον αρχικό κώδικα)
# ----------------------------------------------------------------------
CLASSIFIER_NAMES = [
    "MDC classifier", "KNN classifier", "Bayesian classifier",
    "LDA classifier", "LogReg classifier", "PERCEPTRON_classifier",
    "MLP_classifier", "SVM_classifier", "RandomForest_classifier",
    "CART_classifier",
]
FEAT_REDUCTION_METHODS = [
    "signTestRanking", "correlation ranking", "Mixed criterion ranking",
    "PCA ranking", "RFE ranking",
]
EVALUATION_METHODS = ["LOO_evaluation", "K_FOLD_evaluation", "HoldOut_Evaluation"]

PRESETS = [
    "Breast_Cancer_proteom_1 / proteom_2 / Leukemia",
    "Glaucoma",
    "Breast_Cancer",
    "Custom (χειροκίνητη ρύθμιση)",
]


# ----------------------------------------------------------------------
# CLASSIFIERS
# ----------------------------------------------------------------------
def make_classifier(clChoice, n_train):
    """Επιστρέφει τον ταξινομητή (ίδιες παράμετροι με τον αρχικό κώδικα)."""
    if clChoice == 0:
        from sklearn.neighbors import NearestCentroid
        return NearestCentroid()
    if clChoice == 1:
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=3)
    if clChoice == 2:
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()
    if clChoice == 3:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis()
    if clChoice == 4:
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression()
    if clChoice == 5:
        from sklearn.linear_model import Perceptron
        return Perceptron(tol=1e-3, random_state=0)
    if clChoice == 6:
        from sklearn.neural_network import MLPClassifier
        # όπως στο πρωτότυπο: nFeats = len(X_train) (πλήθος δειγμάτων training)
        return MLPClassifier(solver="lbfgs", alpha=1e-5,
                             hidden_layer_sizes=(n_train * 2, 2), random_state=1)
    if clChoice == 7:
        from sklearn.svm import LinearSVC
        return LinearSVC()
    if clChoice == 8:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=10)
    if clChoice == 9:
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier()
    raise ValueError("Άγνωστος ταξινομητής")


def classifierChoice(X_train, X_test, y_train, y_test, clChoice):
    clf = make_classifier(clChoice, len(X_train))
    clf.fit(X_train, y_train)
    return clf.predict(X_test)


# ----------------------------------------------------------------------
# EVALUATION
# ----------------------------------------------------------------------
def _accumulate(TT, y_test, K):
    for k in range(len(K)):
        TT[int(y_test[k]), int(K[k])] += 1


def LOOEvaluation(X, y, clChoice):
    from sklearn.model_selection import LeaveOneOut
    TT = np.zeros((2, 2), int)
    y = np.asarray(y)
    for train_idx, test_idx in LeaveOneOut().split(X):
        K = classifierChoice(X[train_idx], X[test_idx], y[train_idx], y[test_idx], clChoice)
        _accumulate(TT, y[test_idx], K)
    return TT


def K_FOLD_Evaluation(X, y, clChoice, nFolds, seed=None):
    from sklearn.model_selection import KFold
    TT = np.zeros((2, 2), int)
    y = np.asarray(y)
    kf = KFold(n_splits=nFolds, shuffle=True, random_state=seed)
    for train_idx, test_idx in kf.split(X):
        K = classifierChoice(X[train_idx], X[test_idx], y[train_idx], y[test_idx], clChoice)
        _accumulate(TT, y[test_idx], K)
    return TT


def HoldOutEvaluation(X, y, clChoice, epochs, seed=None):
    from sklearn.model_selection import train_test_split
    TT = np.zeros((2, 2), int)
    y = np.asarray(y)
    for e in range(epochs):
        rs = None if seed is None else seed + e
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=rs)
        K = classifierChoice(X_train, X_test, y_train, y_test, clChoice)
        _accumulate(TT, y_test, K)
    return TT


def compute_metrics(TT):
    """Sensitivity / Specificity / Accuracy (%), με προστασία από διαίρεση με 0."""
    def pct(a, b):
        return 100.0 * a / b if b > 0 else float("nan")
    sens = pct(TT[0, 0], TT[0, 0] + TT[0, 1])
    spec = pct(TT[1, 1], TT[1, 0] + TT[1, 1])
    acc = pct(TT[0, 0] + TT[1, 1], np.sum(TT))
    return sens, spec, acc


# ----------------------------------------------------------------------
# FILTERS / FEATURE REDUCTION
# ----------------------------------------------------------------------
def signTestRanking(class1, class2, fNames, Crit, pValue):
    nFeats = class1.shape[1]
    P = np.zeros(nFeats, float)
    for i in range(nFeats):
        X, Y = class1[:, i], class2[:, i]
        if Crit == 0:
            _, p = stats.ttest_ind(X, Y, equal_var=False)
        else:
            _, p = stats.mannwhitneyu(X, Y, alternative="two-sided")
        P[i] = p
    z1 = np.argsort(P)
    ic = int(np.sum(P[z1] <= pValue))
    z1 = z1[:ic]
    return class1[:, z1], class2[:, z1], np.asarray(fNames)[z1]


def _mean_abs_corr(combined):
    nFeats = combined.shape[1]
    z = np.asarray(pd.DataFrame(combined).corr(), float)
    corrArray = np.zeros(nFeats, float)
    for j in range(nFeats):
        for i in range(nFeats):
            if np.abs(z[j, i]) != 1:
                corrArray[j] += np.abs(z[j, i])
    return corrArray / (nFeats - 1)


def corr_Ranking(class1, class2, fNames, corrValue):
    combined = np.concatenate((class1, class2), axis=0)
    corrArray = _mean_abs_corr(combined)
    corr1 = np.argsort(corrArray)
    ic = int(np.sum(corrArray[corr1] <= corrValue))
    z1 = corr1[:ic]
    return class1[:, z1], class2[:, z1], np.asarray(fNames)[z1]


def PCA_Ranking(class1, class2, desVar):
    from sklearn.decomposition import PCA
    n1 = class1.shape[0]
    combined = np.concatenate((class1, class2), axis=0)
    t = min(combined.shape[0], combined.shape[1])
    combined = combined[:, 0:t]
    pca = PCA(combined.shape[1]).fit(combined)
    Z = np.asarray(pca.explained_variance_ratio_, float)
    s, ic = 0.0, 0
    for v in Z:
        s += v
        ic += 1
        if s > desVar:
            break
    data = pca.transform(combined)
    names = np.asarray(["PCA" + str(i) for i in range(ic)])
    return data[:n1, :ic], data[n1:, :ic], names


def mixedCriterion_Ranking(class1, class2, fNames, sigTest):
    nFeats = class1.shape[1]
    n1 = class1.shape[0]
    combined = np.concatenate((class1, class2), axis=0)
    corrArray = _mean_abs_corr(combined)

    Wp = np.zeros(nFeats, float)
    for i in range(nFeats):
        X, Y = combined[:n1, i], combined[n1:, i]
        if sigTest == 0:
            W, _ = stats.ttest_ind(X, Y, equal_var=False)
        else:
            W, _ = stats.mannwhitneyu(X, Y, alternative="two-sided")
        Wp[i] = np.abs(W)
    ALPHA = 0.5
    RANK = Wp * (1 - ALPHA * corrArray)
    z1 = np.argsort(RANK)[::-1]
    data = combined[:, z1]
    return data[:n1, :], data[n1:, :], np.asarray(fNames)[z1]


def RFE_wrapper(class1, class2, fNames, classif):
    from sklearn.feature_selection import RFE
    n1, n2 = class1.shape[0], class2.shape[0]
    combined = np.concatenate((class1, class2), axis=0)
    labels = np.concatenate((np.zeros(n1, int), np.ones(n2, int)))

    if classif == 0:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(solver="lbfgs")
    elif classif == 1:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor()
    elif classif == 2:
        from sklearn.ensemble import ExtraTreesClassifier
        model = ExtraTreesClassifier(n_estimators=20)
    else:
        from sklearn.tree import DecisionTreeRegressor
        model = DecisionTreeRegressor(max_leaf_nodes=20)

    fit = RFE(model).fit(combined, labels)
    indx = np.asarray([i for i, r in enumerate(fit.ranking_) if int(r) == 1], int)
    data = combined[:, indx]
    return data[:n1, :], data[n1:, :], np.asarray(fNames)[indx]


# ----------------------------------------------------------------------
# DATA LOADING (γενίκευση του loadData)
# ----------------------------------------------------------------------
def preset_defaults(df, preset):
    """Προεπιλεγμένες ρυθμίσεις (label column, class-0 τιμή, στήλες προς αγνόηση)."""
    cols = list(df.columns)
    clean = df.dropna()
    ref = clean if len(clean) else df
    if preset == PRESETS[0]:           # label στην 1η στήλη, class 0 = τιμή 1ης γραμμής
        return cols[0], ref.iloc[0, 0], []
    if preset == PRESETS[1]:           # Glaucoma: label τελευταία στήλη, class 0 = "normal"
        last = cols[-1]
        vals = df[last].unique().tolist()
        return last, ("normal" if "normal" in vals else ref.iloc[0, -1]), []
    if preset == PRESETS[2]:           # Breast_Cancer: 1η στήλη id, label τελευταία, class 0 = "benign"
        last = cols[-1]
        vals = df[last].unique().tolist()
        return last, ("benign" if "benign" in vals else ref.iloc[0, -1]), [cols[0]]
    return cols[-1], ref.iloc[0, -1], []


def guess_preset(filename):
    n = filename.lower()
    if "glaucoma" in n:
        return PRESETS[1]
    if "proteom" in n or "leukemia" in n:
        return PRESETS[0]
    if "breast_cancer" in n:
        return PRESETS[2]
    return PRESETS[3]


def build_dataset(df, label_col, class0, drop_cols):
    """Επιστρέφει X (float), y (0/1), fNames, πληροφορίες."""
    feat_cols = [c for c in df.columns if c != label_col and c not in drop_cols]
    work = df[[label_col] + feat_cols].dropna()          # όπως df.dropna() στο πρωτότυπο
    num = work[feat_cols].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in feat_cols if num[c].isna().any()]
    num = num.drop(columns=bad)
    y = (work[label_col].values != class0).astype(int)
    return num.values.astype(float), y, np.asarray(num.columns), bad, len(df) - len(work)


# ----------------------------------------------------------------------
# PLOTS
# ----------------------------------------------------------------------
def scatter2d(class1, class2, fN, acc, clName):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(class1[:, 0], class1[:, 1], "o", color="b", label="class1")
    ax.plot(class2[:, 0], class2[:, 1], "x", color="r", label="class2")
    ax.grid(True)
    ax.legend(loc="best")
    ax.set_xlabel(fN[0])
    ax.set_ylabel(fN[1])
    ax.set_title(f"Scatter diagram of : {fN[0]} Vs {fN[1]}\nclassifier: {clName} accuracy: {acc:4.2f} %")
    return fig


def scatter3d(class1, class2, fN, acc, clName):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(class1[:, 0], class1[:, 1], class1[:, 2], c="r", marker="x", s=50, label="class1")
    ax.scatter(class2[:, 0], class2[:, 1], class2[:, 2], c="b", marker="o", s=50, label="class2")
    ax.set_xlabel(fN[0])
    ax.set_ylabel(fN[1])
    ax.set_zlabel(fN[2])
    ax.set_title(f"{fN[0]} Vs {fN[1]} Vs {fN[2]}\nclassifier: {clName} accuracy: {acc:4.2f} %")
    ax.legend(loc=1)
    return fig


def roc_plot(X, y, clChoice, clName, seed=None):
    """ROC curve με cross-validated προβλέψεις (αντικαθιστά το moduleUtils.plotRocCurve)."""
    from sklearn.metrics import auc, roc_curve
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    n_splits = int(max(2, min(5, np.bincount(y).min())))
    clf = make_classifier(clChoice, int(len(y) * (n_splits - 1) / n_splits))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if hasattr(clf, "predict_proba"):
        score = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    elif hasattr(clf, "decision_function"):
        score = cross_val_predict(clf, X, y, cv=cv, method="decision_function")
    else:                                   # π.χ. NearestCentroid
        score = cross_val_predict(clf, X, y, cv=cv)
    fpr, tpr, _ = roc_curve(y, score)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC curve ({n_splits}-fold CV)\nclassifier: {clName}")
    ax.legend(loc="lower right")
    ax.grid(True)
    return fig


# ----------------------------------------------------------------------
# ΚΥΡΙΟΣ ΑΛΓΟΡΙΘΜΟΣ: εξαντλητική αναζήτηση συνδυασμών χαρακτηριστικών
# ----------------------------------------------------------------------
def exhaustive_search(class1, class2, fNames, clChoice, evalMethod, nFolds, epochs, seed, progress=None):
    nFeats = class1.shape[1]
    n1, n2 = class1.shape[0], class2.shape[0]
    labels = np.concatenate((np.zeros(n1, int), np.ones(n2, int)))
    # συνδυασμοί μεγέθους >= 2 (το L[nFeats+1:] του πρωτότυπου)
    combos = [c for r in range(2, nFeats + 1) for c in combinations(range(nFeats), r)]

    best = None
    maxAcc = 0.0
    log = []
    for n, feats in enumerate(combos):
        feats = np.asarray(feats)
        X = np.concatenate((class1[:, feats], class2[:, feats]), axis=0)
        if evalMethod == 0:
            TT = LOOEvaluation(X, labels, clChoice)
        elif evalMethod == 1:
            TT = K_FOLD_Evaluation(X, labels, clChoice, nFolds, seed)
        else:
            TT = HoldOutEvaluation(X, labels, clChoice, epochs, seed)
        sens, spec, acc = compute_metrics(TT)

        if best is None or acc > maxAcc:
            maxAcc = acc
            best = dict(feats=feats, TT=TT, sens=sens, spec=spec, acc=acc)
            log.append(dict(
                step=n + 1,
                features=", ".join(map(str, np.asarray(fNames)[feats])),
                sensitivity=sens, specificity=spec, accuracy=acc,
            ))
        if progress is not None:
            progress((n + 1) / len(combos), f"Συνδυασμός {n + 1}/{len(combos)} – καλύτερη ακρίβεια: {maxAcc:.2f}%")
        if maxAcc == 100:
            break
    return best, log, len(combos), labels


# ----------------------------------------------------------------------
# STREAMLIT UI
# ----------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Feature Selection & Classification", page_icon="🧬", layout="wide")
    st.title("🧬 Feature Selection & Classification")
    st.caption("Web εφαρμογή βασισμένη στο HOMEWORK_04_assistance.py – μείωση χαρακτηριστικών, "
               "εξαντλητική αναζήτηση συνδυασμών και αξιολόγηση ταξινομητών.")

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚙️ Ρυθμίσεις")
        uploaded = st.file_uploader("Αρχείο δεδομένων (CSV)", type=["csv"])

        clChoice = st.selectbox("Ταξινομητής", range(len(CLASSIFIER_NAMES)),
                                format_func=lambda i: CLASSIFIER_NAMES[i], index=9)

        st.subheader("Μείωση χαρακτηριστικών")
        reduction = st.selectbox("Μέθοδος", range(len(FEAT_REDUCTION_METHODS)),
                                 format_func=lambda i: FEAT_REDUCTION_METHODS[i])
        red_params = {}
        if reduction == 0:
            red_params["test"] = st.radio("Στατιστικό τεστ", [0, 1], horizontal=True,
                                          format_func=lambda i: ["t-test", "Mann-Whitney"][i])
            red_params["p"] = st.slider("pValue", 0.001, 0.5, 0.05, 0.001, format="%.3f")
        elif reduction == 1:
            red_params["corr"] = st.slider("corrValue (μέγιστη μέση συσχέτιση)", 0.05, 1.0, 0.5, 0.05)
        elif reduction == 2:
            red_params["test"] = st.radio("Στατιστικό τεστ", [0, 1], horizontal=True,
                                          format_func=lambda i: ["t-test", "Mann-Whitney"][i])
        elif reduction == 3:
            red_params["var"] = st.slider("Επιθυμητή διακύμανση (PCA)", 0.1, 0.99, 0.8, 0.01)
        elif reduction == 4:
            red_params["model"] = st.selectbox(
                "Μοντέλο RFE", [0, 1, 2, 3], index=3,
                format_func=lambda i: ["Logistic Regression", "RandomForest Regressor",
                                       "ExtraTrees Classifier", "DecisionTree Regressor"][i])

        desiredFeatures = st.slider("Μέγιστος αριθμός features (desiredFeatures)", 2, 12, 5)
        st.caption(f"Η εξαντλητική αναζήτηση δοκιμάζει έως {2 ** desiredFeatures - desiredFeatures - 1} συνδυασμούς.")

        st.subheader("Αξιολόγηση")
        evalMethod = st.selectbox("Μέθοδος", range(len(EVALUATION_METHODS)),
                                  format_func=lambda i: EVALUATION_METHODS[i])
        nFolds, epochs = 3, 100
        if evalMethod == 1:
            nFolds = st.slider("Folds (K)", 2, 10, 3)
        elif evalMethod == 2:
            epochs = st.slider("Epochs (επαναλήψεις)", 10, 500, 100, 10)
        use_seed = st.checkbox("Σταθερό random seed (αναπαραγωγιμότητα)", value=True)
        seed = st.number_input("Seed", 0, 10_000, 0) if use_seed else None
        if seed is not None:
            seed = int(seed)
            np.random.seed(seed)

    # ---------------- Δεδομένα ----------------
    if uploaded is None:
        st.info("⬅️ Ανέβασε ένα αρχείο CSV από την πλευρική στήλη "
                "(π.χ. `Breast_Cancer_proteom_1.csv`, `Leukemia.csv`, `Glaucoma.csv`, `Breast_Cancer.csv`).")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Αδυναμία ανάγνωσης του CSV: {e}")
        return

    st.subheader("1️⃣ Δεδομένα")
    guess = guess_preset(uploaded.name)
    preset = st.selectbox("Μορφή αρχείου (πώς βρίσκεται η κλάση)", PRESETS, index=PRESETS.index(guess),
                          help="Καθορίζει σε ποια στήλη βρίσκεται η ετικέτα και ποια τιμή είναι η κλάση 0 – "
                               "όπως ακριβώς στη loadData() του αρχικού κώδικα.")
    d_label, d_class0, d_drop = preset_defaults(df, preset)
    key = f"{uploaded.name}|{preset}"

    c1, c2, c3 = st.columns(3)
    cols = list(df.columns)
    label_col = c1.selectbox("Στήλη κλάσης (label)", cols, index=cols.index(d_label), key="lab" + key)
    uniq = df[label_col].dropna().unique().tolist()
    class0 = c2.selectbox("Τιμή που αντιστοιχεί στην κλάση 0", uniq,
                          index=uniq.index(d_class0) if d_class0 in uniq else 0, key="c0" + key)
    drop_cols = c3.multiselect("Στήλες προς αγνόηση (π.χ. ID)", [c for c in cols if c != label_col],
                               default=[c for c in d_drop if c != label_col], key="drop" + key)

    X, y, fNames, bad, n_dropped = build_dataset(df, label_col, class0, drop_cols)
    if bad:
        st.warning(f"Αγνοήθηκαν {len(bad)} μη αριθμητικές στήλες: {', '.join(map(str, bad[:8]))}"
                   + ("…" if len(bad) > 8 else ""))
    if n_dropped:
        st.caption(f"Αφαιρέθηκαν {n_dropped} δείγματα με τιμές NaN.")
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < 2:
        st.error("Χρειάζονται τουλάχιστον 2 δείγματα σε κάθε κλάση. Έλεγξε τις ρυθμίσεις της κλάσης.")
        return
    if X.shape[1] < 2:
        st.error("Χρειάζονται τουλάχιστον 2 αριθμητικά χαρακτηριστικά.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Δείγματα κλάσης 0", int((y == 0).sum()))
    m2.metric("Δείγματα κλάσης 1", int((y == 1).sum()))
    m3.metric("Χαρακτηριστικά", X.shape[1])
    with st.expander("Προεπισκόπηση δεδομένων"):
        st.dataframe(df.head(50), use_container_width=True)

    # ---------------- Εκτέλεση ----------------
    st.subheader("2️⃣ Εκτέλεση")
    st.write(f"**Ταξινομητής:** {CLASSIFIER_NAMES[clChoice]}  |  "
             f"**Μείωση:** {FEAT_REDUCTION_METHODS[reduction]}  |  "
             f"**Αξιολόγηση:** {EVALUATION_METHODS[evalMethod]}")
    if st.button("▶️ Τρέξε ανάλυση", type="primary"):
        t0 = time.perf_counter()
        try:
            with st.spinner("Κανονικοποίηση & μείωση χαρακτηριστικών…"):
                Xn = preprocessing.normalize(X, axis=0)
                class1, class2 = Xn[y == 0].astype(float), Xn[y == 1].astype(float)
                names = np.asarray(fNames)

                if reduction == 0:
                    class1, class2, names = signTestRanking(class1, class2, names, red_params["test"], red_params["p"])
                elif reduction == 1:
                    class1, class2, names = corr_Ranking(class1, class2, names, red_params["corr"])
                elif reduction == 2:
                    class1, class2, names = mixedCriterion_Ranking(class1, class2, names, red_params["test"])
                elif reduction == 3:
                    class1, class2, names = PCA_Ranking(class1, class2, red_params["var"])
                elif reduction == 4:
                    class1, class2, names = RFE_wrapper(class1, class2, names, red_params["model"])

                n_after_reduction = class1.shape[1]
                if n_after_reduction >= desiredFeatures:
                    class1, class2 = class1[:, :desiredFeatures], class2[:, :desiredFeatures]
                    names = names[:desiredFeatures]

            if class1.shape[1] < 2:
                st.error(f"Μετά τη μείωση έμειναν {class1.shape[1]} χαρακτηριστικά – χρειάζονται τουλάχιστον 2. "
                         "Χαλάρωσε τις παραμέτρους της μεθόδου μείωσης.")
                st.session_state.pop("results", None)
                return

            bar = st.progress(0.0, text="Αναζήτηση συνδυασμών…")
            best, log, n_combos, labels = exhaustive_search(
                class1, class2, names, clChoice, evalMethod, nFolds, epochs, seed,
                progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
            bar.empty()

            st.session_state["results"] = dict(
                class1=class1, class2=class2, names=names, best=best, log=log,
                n_combos=n_combos, labels=labels, n_after_reduction=n_after_reduction,
                clChoice=clChoice, clName=CLASSIFIER_NAMES[clChoice],
                evalName=EVALUATION_METHODS[evalMethod], seed=seed,
                elapsed=time.perf_counter() - t0,
            )
        except Exception as e:
            st.session_state.pop("results", None)
            st.error(f"Σφάλμα κατά την εκτέλεση: {e}")
            return

    # ---------------- Αποτελέσματα ----------------
    R = st.session_state.get("results")
    if not R:
        return

    st.subheader("3️⃣ Αποτελέσματα")
    best, names = R["best"], R["names"]
    feats = best["feats"]
    st.write(f"Features μετά τη μείωση: **{R['n_after_reduction']}** → στην αναζήτηση: **{len(names)}** "
             f"({R['n_combos']} πιθανοί συνδυασμοί)")
    st.write("**Features στην αναζήτηση:** " + ", ".join(map(str, names)))

    with st.expander("Ιστορικό βελτιώσεων (κάθε φορά που βρέθηκε καλύτερη ακρίβεια)"):
        st.dataframe(pd.DataFrame(R["log"]), use_container_width=True, hide_index=True)

    st.markdown("### 🏆 FINAL: BEST RESULTS")
    st.success("Καλύτερος συνδυασμός: " + ", ".join(map(str, names[feats])))
    a, b, c = st.columns(3)
    a.metric("Sensitivity", f"{best['sens']:.2f} %")
    b.metric("Specificity", f"{best['spec']:.2f} %")
    c.metric("Accuracy", f"{best['acc']:.2f} %")

    TT = best["TT"]
    st.write("**Truth Table** (γραμμές: πραγματική κλάση, στήλες: πρόβλεψη)")
    st.dataframe(pd.DataFrame(TT, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
    st.caption(f"Ταξινομητής: {R['clName']} · Αξιολόγηση: {R['evalName']} · Χρόνος: {R['elapsed']:.1f} s")

    cl1, cl2 = R["class1"][:, feats], R["class2"][:, feats]
    fN = names[feats]
    if len(feats) == 2:
        st.pyplot(scatter2d(cl1, cl2, fN, best["acc"], R["clName"]))
    elif len(feats) == 3:
        st.pyplot(scatter3d(cl1, cl2, fN, best["acc"], R["clName"]))
    else:
        try:
            Xb = np.concatenate((cl1, cl2), axis=0)
            st.pyplot(roc_plot(Xb, R["labels"], R["clChoice"], R["clName"], R["seed"]))
        except Exception as e:
            st.warning(f"Δεν ήταν δυνατή η δημιουργία ROC curve: {e}")
    plt.close("all")


if __name__ == "__main__":
    main()
