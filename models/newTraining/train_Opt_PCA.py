"""
ENTRENAMIENTO JERÁRQUICO CON COLOR Y MODELOS PCA POR COLOR

Flujo:
1. Evalúa combinaciones de clasificadores y features con validación cruzada
2. Guarda tabla completa de resultados (evaluacion_jerarquica_completa.csv)
3. Identifica modelos ganadores globales y de color por categoría
4. Entrena la cascada: color → super-grupo del color → comando fino del color/grupo
5. Guarda bundle final listo para tiempo real (hierarchical_bundle_optimizado.joblib)
6. Guarda top 5 cascadas completas y especializadas; el color de cada cascada
   especializada se entrena solo con su categoría
7. Guarda modelos top por ranking y sus pasos entrenados en archivos separados

Protocolo asumido:
- 2 flashes por grupo en 2 segundos de grabación
- 14 canales EEG (F3, FC5, AF3, F7, T7, P7, O1, O2, P8, T8, F8, AF4, FC6, F4)
- fs=128 Hz
"""

import sys
from pathlib import Path

if not __package__:
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import time
from datetime import datetime
from collections import Counter, defaultdict
from typing import Callable, Optional
from sklearn.ensemble import RandomForestClassifier
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
# pyrefly: ignore [missing-import]
from xgboost import XGBClassifier 
import models.newTraining.config as config
from models.newTraining.eeg_features import get_feature_sets, log_transform_power_columns
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


CV_N_JOBS = max(1, (os.cpu_count() or 4) - 1)

# ===========================================================================================
# PERILLAS DE VELOCIDAD (ajustables)
# ===========================================================================================
# Búsqueda de k_best en dos fases: los clasificadores baratos (LDA, LogReg, GNB, QDA, KNN)
# prueban TODOS los k; los caros (MLP, SVM, RF, XGB, ensambles) solo los K_EXPENSIVE_TOPN
# mejores k según los clasificadores "sonda". Pon FAST_K_SEARCH = False para la malla completa.
FAST_K_SEARCH = True
K_PROBE_CLASSIFIERS = ("LDA_Clf", "LogReg")
K_EXPENSIVE_TOPN = 2
# Clasificadores a omitir por completo, p. ej. ("Ensamble_MLP_SVMRBF", "SVM_Lineal").
# Revisa 'tiempo_s' en evaluacion_jerarquica_completa.csv para decidir cuáles.
SKIP_CLASSIFIERS = ()
# MLP: parada temprana en vez de hasta 2000 iteraciones. (False y 2000 = comportamiento anterior)
MLP_MAX_ITER = 300
MLP_EARLY_STOPPING = True
# SVC: tope de iteraciones de libsvm (-1 = sin tope, comportamiento anterior) y caché de kernel.
SVC_MAX_ITER = 200_000
SVC_CACHE_MB = 1000


def report_progress(progress_callback, message):
    if progress_callback is not None:
        progress_callback(message)


def normalize_string_columns(df, columns):
    """Convierte columnas de metadatos a texto para evitar mezclas int/str en LabelEncoder."""
    for col in columns:
        if col in df.columns:
            df[col] = df[col].map(lambda x: "" if pd.isna(x) else str(x))
    return df


def validate_color_labels(df):
    """Verifica que el dataset ya incluya colores asignados por data_loader."""
    if "color" not in df.columns:
        raise ValueError(
            "El dataset no tiene la columna 'color'. Regeneralo con data_loader.py."
        )
    invalid_colors = sorted(set(df["color"].dropna().astype(str)) - {"Green", "Blue"})
    if invalid_colors:
        raise ValueError(
            "El dataset contiene colores no validos: "
            f"{invalid_colors}. Regeneralo con data_loader.py."
        )


def _prepare_color_training_data(df, group=None):
    """Prepara Green/Blue con todas las muestras o solo las de un grupo."""
    selected = df if group is None else df[df["tpComando"] == group]
    if selected.empty:
        raise ValueError(
            f"No hay muestras para entrenar la separabilidad de color"
            f"{f' en {group}' if group else ''}."
        )
    if set(selected["color"].astype(str).unique()) != {"Green", "Blue"}:
        raise ValueError(
            "La separabilidad de color requiere muestras Green y Blue"
            f"{f' dentro de {group}' if group else ''}."
        )
    prepared = selected.copy()
    prepared["label"] = prepared["color"].astype(str)
    return prepared


def _resolve_pca_components(n_components, n_samples, n_features):
    """Calcula un valor válido de n_components para PCA (entero o varianza flotante)."""
    if isinstance(n_components, float) and 0.0 < n_components < 1.0:
        return n_components
    max_valid = max(1, min(int(n_samples), int(n_features), 200))
    return max(1, min(int(n_components), max_valid))


# ===========================================================================================
# PASO 1: DEFINIR CLASIFICADORES
# ===========================================================================================
def _build_xgb(n_classes, seed=42):
    """XGBoost con objetivo acorde al número REAL de clases del nodo.

    Antes se construía siempre con num_class=40: en los nodos binarios (color) eso
    entrenaba 40 árboles por ronda (4000 en vez de 100).
    """
    params = dict(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        random_state=seed, tree_method="hist",
    )
    if n_classes == 2:
        params["objective"] = "binary:logistic"
    else:
        # XGBClassifier fija num_class a partir de y al hacer fit.
        params.update(objective="multi:softprob", eval_metric="mlogloss")
    return XGBClassifier(**params)


def build_classifiers(n_classes, seed=42):
    """Clasificadores candidatos adaptados al espacio reducido por PCA."""
    randomState = seed

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                        alpha=1e-2, max_iter=MLP_MAX_ITER,
                        early_stopping=MLP_EARLY_STOPPING, n_iter_no_change=10,
                        random_state=randomState)
    svm_lin = SVC(kernel="linear", C=1.0, probability=True, random_state=randomState,
                  cache_size=SVC_CACHE_MB, max_iter=SVC_MAX_ITER)
    svm_rbf = SVC(kernel="rbf", C=1.5, gamma="scale", probability=True,
                  random_state=randomState, cache_size=SVC_CACHE_MB,
                  max_iter=SVC_MAX_ITER)
    logreg = LogisticRegression(C=1.0, max_iter=2000, random_state=randomState)
    rff = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=randomState)
    xgc = _build_xgb(n_classes, randomState)

    # Clasificadores ligeros y discriminantes post-PCA
    gnb = GaussianNB()
    qda = QuadraticDiscriminantAnalysis(reg_param=0.1)
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
    lda_clf = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")

    # Ensambles
    ensemble_mlp_svmrbf = VotingClassifier(
        estimators=[("mlp", mlp), ("svm_rbf", svm_rbf)],
        voting="soft"
    )
    ensemble_svmlin_logreg = VotingClassifier(
        estimators=[("svm_lin", svm_lin), ("logreg", logreg)],
        voting="soft"
    )
    ensemble_lda_gnb_logreg = VotingClassifier(
        estimators=[("lda", lda_clf), ("gnb", gnb), ("logreg", logreg)],
        voting="soft"
    )

    return {
        "MLP": mlp,
        "SVM_Lineal": svm_lin,
        "SVM_RBF": svm_rbf,
        "LogReg": logreg,
        "RF": rff,
        "XGBC": xgc,
        "GaussianNB": gnb,
        "QDA": qda,
        "KNN_7": knn,
        "LDA_Clf": lda_clf,
        "Ensamble_MLP_SVMRBF": ensemble_mlp_svmrbf,
        "Ensamble_SVMLin_LogReg": ensemble_svmlin_logreg,
        "Ensamble_LDA_GNB_LogReg": ensemble_lda_gnb_logreg,
    }


def classifiers_for_group(classifiers, n_classes):
    """Adapta hiperparámetros según el nivel jerárquico."""
    adapted = {
        k: clone(v) for k, v in classifiers.items() if k not in SKIP_CLASSIFIERS
    }

    if "KNN_7" in adapted:
        if n_classes <= 3:
            k_optimo = 15
        else:
            k_optimo = n_classes if n_classes % 2 != 0 else n_classes + 1
            k_optimo = max(7, k_optimo)

        adapted["KNN_7"].set_params(n_neighbors=k_optimo, weights="distance")

    if "XGBC" in adapted:
        seed = adapted["XGBC"].get_params().get("random_state", 42)
        adapted["XGBC"] = _build_xgb(n_classes, seed)

    return adapted


# ===========================================================================================
# PASO 2: PIPELINE CON PCA OPTIMIZADO PARA ARQUITECTURA JERÁRQUICA
# ===========================================================================================
def _mrmr_select(X, y, k, relevance=None):
    """Selección mRMR voraz. Si se da 'relevance' (MI por variable) no se recalcula."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError("mRMR requiere una matriz con al menos una variable.")
    n_features = X.shape[1]

    if relevance is None:
        relevance = mutual_info_classif(X, y, random_state=42)
    correlation = np.asarray(np.corrcoef(X, rowvar=False))
    if correlation.ndim == 0:
        correlation = correlation.reshape(1, 1)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    correlation = np.clip(correlation, -1.0 + 1e-12, 1.0 - 1e-12)
    redundancy = -0.5 * np.log1p(-(correlation ** 2))
    np.fill_diagonal(redundancy, 0.0)

    n_selected = min(max(1, int(k)), n_features)
    available = np.ones(n_features, dtype=bool)
    selected_indices = []
    selection_scores = []
    redundancy = np.asfortranarray(redundancy)
    redundancy_sum = np.zeros(n_features)
    for _ in range(n_selected):
        scores = relevance.copy()
        if selected_indices:
            scores -= redundancy_sum / len(selected_indices)
        scores[~available] = -np.inf
        selected = int(np.argmax(scores))
        selected_indices.append(selected)
        selection_scores.append(float(scores[selected]))
        available[selected] = False
        redundancy_sum += redundancy[:, selected]

    return (
        relevance,
        np.asarray(selected_indices, dtype=int),
        np.asarray(selection_scores),
    )


class MRMRSelector(BaseEstimator, TransformerMixin):
    """Selecciona variables con mRMR usando MI clase-variable y redundancia gaussiana."""

    def __init__(self, k, feature_names=None):
        self.k = k
        self.feature_names = feature_names

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] < 1:
            raise ValueError("mRMR requiere una matriz con al menos una variable.")

        n_features = X.shape[1]
        if self.feature_names is not None and len(self.feature_names) != n_features:
            raise ValueError(
                "La cantidad de nombres de variables no coincide con las columnas de X."
            )

        relevance, selected_indices, selection_scores = _mrmr_select(
            X, y, self.k
        )

        if self.feature_names is None:
            names = [str(index) for index in range(n_features)]
        else:
            names = list(self.feature_names)

        self.n_features_in_ = n_features
        self.relevance_scores_ = relevance
        self.selected_indices_ = selected_indices
        self.selected_feature_names_ = [
            names[index] for index in self.selected_indices_
        ]
        self.selection_scores_ = selection_scores
        return self

    def transform(self, X):
        if not hasattr(self, "selected_indices_"):
            raise ValueError("El selector mRMR debe ajustarse antes de transformar.")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("La matriz de inferencia no coincide con las variables de mRMR.")
        return X[:, self.selected_indices_]


def build_pipeline_hierarchical(
    clf, n_components, n_features_in, k_best=None, feature_names=None, n_samples=None
):
    """
    Pipeline para cada nodo de la arquitectura jerárquica (Color → Grupo → Fino).
    
    Flujo: StandardScaler → mRMR → PCA → Clasificador
    """
    steps = [("scaler", StandardScaler())]

    # 1. Selección de las mejores características iniciales
    if k_best is not None:
        k_final = min(max(1, k_best), n_features_in)
    else:
        k_final = max(1, int(n_features_in * 0.8))

    steps.append((
        "mrmr",
        MRMRSelector(k=k_final, feature_names=feature_names),
    ))

    # 2. Asegurar número válido de componentes PCA
    max_samples = n_samples if n_samples is not None else k_final
    n_comp_safe = _resolve_pca_components(n_components, max_samples, k_final)

    # 3. Proyección ortogonal PCA para este nivel de la cascada
    steps.append((
        "pca",
        PCA(n_components=n_comp_safe, random_state=42)
    ))

    # 4. Clasificador final del nodo
    steps.append(("clf", clone(clf)))

    return Pipeline(steps)


def get_k_best_candidates(n_features_in):
    """Genera cantidades de variables candidatas según el tamaño de entrada."""
    if n_features_in < 1:
        raise ValueError("Se requiere al menos una característica para evaluar k_best.")

    ratios = (
        (0.02, 0.05, 0.10, 0.25, 0.50, 0.75)
        if n_features_in > 300
        else (0.10, 0.25, 0.50, 0.75)
    )
    return sorted({
        max(1, int(np.ceil(n_features_in * ratio)))
        for ratio in ratios
    })


# ===========================================================================================
# PASO 3: EVALUACIÓN DE 1 COMBINACIÓN (clf × feature_set × grupo)
# ===========================================================================================
def plot_confusion_matrix(y_true, y_pred, labels, title, out_path):
    """Guarda una matriz de confusión normalizada en una imagen."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig_size = max(6, len(labels) * 0.5)

    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(cm_norm, xticklabels=labels, yticklabels=labels,
                cmap="GnBu", vmin=0, vmax=1, cbar=True, square=True)
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title(title)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


_CHEAP_CLASSIFIERS = (
    GaussianNB,
    QuadraticDiscriminantAnalysis,
    LinearDiscriminantAnalysis,
    LogisticRegression,
    KNeighborsClassifier,
)

# Costo relativo aproximado; solo se usa para ordenar tareas (las pesadas primero)
# y así repartir mejor la carga entre núcleos.
_CLF_COST = {
    "Ensamble_MLP_SVMRBF": 10, "MLP": 8, "Ensamble_SVMLin_LogReg": 8,
    "SVM_Lineal": 6, "SVM_RBF": 4, "XGBC": 4, "RF": 3,
    "Ensamble_LDA_GNB_LogReg": 2,
}


def _fast_eval_clone(clf):
    """Clon del clasificador usado solo para la validación cruzada."""
    fast = clone(clf)
    if isinstance(fast, SVC):
        fast.set_params(probability=False)
    elif isinstance(fast, XGBClassifier):
        fast.set_params(n_jobs=1)
    return fast


def _fill_relevance(Xs_train, y_train, known):
    """Completa la MI de las columnas desconocidas (NaN) y reutiliza las ya calculadas."""
    relevance = np.array(known, dtype=float)
    missing = np.isnan(relevance)
    if missing.any():
        relevance[missing] = mutual_info_classif(
            Xs_train[:, missing], y_train, random_state=42
        )
    return relevance


def _fold_preprocessing(X, y, train_idx, test_idx, k_list, n_components,
                        known_relevance):
    """Scaler → mRMR → PCA de un fold para todos los k candidatos.

    Devuelve ({k: (z_train, z_test)}, relevancia). La relevancia (MI) se devuelve
    para reutilizarla en los demás feature sets del mismo nodo.
    """
    n_features = X.shape[1]
    n_train_samples = len(train_idx)
    k_finals = {k: min(max(1, int(k)), n_features) for k in k_list}
    y_train = y[train_idx]

    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(X[train_idx])
    Xs_test = scaler.transform(X[test_idx])

    relevance = _fill_relevance(Xs_train, y_train, known_relevance)
    _, order, _ = _mrmr_select(
        Xs_train, y_train, max(k_finals.values()), relevance=relevance
    )

    out = {}
    for k, k_final in k_finals.items():
        idx = order[:k_final]
        n_comp_safe = _resolve_pca_components(
            n_components, n_train_samples, k_final
        )
        pca = PCA(n_components=n_comp_safe, random_state=42)
        z_train = pca.fit_transform(Xs_train[:, idx])
        out[k] = (z_train, pca.transform(Xs_test[:, idx]))
    return out, relevance


def _fit_predict_fold(clf, y_train, z_train, z_test, with_train_pred):
    """Ajusta el clasificador de un fold. Devuelve (pred test, pred train, seg, error)."""
    t0 = time.perf_counter()
    try:
        model = clone(clf)
        model.fit(z_train, y_train)
        y_pred_test = model.predict(z_test)
        y_pred_train = model.predict(z_train) if with_train_pred else None
        return y_pred_test, y_pred_train, time.perf_counter() - t0, None
    except Exception as e:  # un clasificador fallido no debe tumbar todo el nodo
        return None, None, time.perf_counter() - t0, f"{type(e).__name__}: {e}"


class _NodeData:
    """Datos de un nodo de la jerarquía, preparados UNA vez y compartidos por todos
    los feature sets y clasificadores (X, y, grupos, folds y caché de MI)."""

    def __init__(self, df_subset, all_cols, cv_splits=5):
        self.all_cols = list(all_cols)
        self.col_index = {c: i for i, c in enumerate(self.all_cols)}
        self.le = LabelEncoder()
        self.y = self.le.fit_transform(df_subset["label"].astype(str))
        self.n_classes = len(self.le.classes_)
        X = df_subset[self.all_cols].to_numpy()
        self.X_all = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.valid = self.X_all.shape[0] >= 2 and self.n_classes >= 2
        self.folds = []
        self.relevance = []
        if not self.valid:
            return

        groups = df_subset.groupby(["usuario", "label"]).cumcount() // 4
        min_groups = (
            pd.DataFrame({"y": self.y, "g": groups})
            .groupby("y")["g"]
            .nunique()
            .min()
        )
        n_splits = max(2, min(cv_splits, int(min_groups)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        self.folds = list(sgkf.split(self.X_all, self.y, groups=groups))
        # MI por columna y fold, compartida entre feature sets (NaN = aún sin calcular)
        self.relevance = [
            np.full(self.X_all.shape[1], np.nan) for _ in self.folds
        ]


def evaluate_feature_set(node, cols, classifiers, n_components, set_name="",
                         group_name="", k_fixed=None, with_train_pred=False,
                         verbose=True):
    """Evalúa TODOS los clasificadores de un feature set con CV agrupada.

    - Preprocesa (scaler → mRMR → PCA) una sola vez por fold y k, y lo comparte.
    - Lanza todas las tareas (clasificador × k × fold) en un único pool para
      aprovechar todos los núcleos, con las tareas pesadas primero.
    - Búsqueda de k en dos fases (ver FAST_K_SEARCH).
    - Las predicciones sobre el set de entrenamiento solo se calculan si
      with_train_pred=True (solo se necesitan para las matrices de confusión).
    Devuelve {nombre_clf: dict(resultado con el mejor k)}.
    """
    if not node.valid or not classifiers:
        return {}

    y, folds, n_classes = node.y, node.folds, node.n_classes
    n_folds = len(folds)
    try:
        idx = np.array([node.col_index[c] for c in cols], dtype=int)
        X = node.X_all[:, idx]
        k_candidates = (
            [int(k_fixed)] if k_fixed is not None
            else get_k_best_candidates(X.shape[1])
        )
        pre_out = joblib.Parallel(n_jobs=min(CV_N_JOBS, n_folds))(
            joblib.delayed(_fold_preprocessing)(
                X, y, train_idx, test_idx, k_candidates, n_components,
                node.relevance[fold][idx],
            )
            for fold, (train_idx, test_idx) in enumerate(folds)
        )
        pre = [p[0] for p in pre_out]
        for fold, (_, relevance) in enumerate(pre_out):
            node.relevance[fold][idx] = relevance
    except Exception as e:
        print(f"  [ERROR] {group_name} × {set_name}: {type(e).__name__}: {e}")
        return {}

    names = list(classifiers)
    fast = {name: _fast_eval_clone(classifiers[name]) for name in names}
    raw = {}

    def run(run_names, ks_by_name):
        tasks = [
            (name, k, fold)
            for name in run_names
            for k in ks_by_name[name]
            for fold in range(n_folds)
        ]
        tasks.sort(key=lambda t: -_CLF_COST.get(t[0], 1))
        outs = joblib.Parallel(n_jobs=min(CV_N_JOBS, len(tasks)), batch_size=1)(
            joblib.delayed(_fit_predict_fold)(
                fast[name], y[folds[fold][0]], *pre[fold][k], with_train_pred
            )
            for name, k, fold in tasks
        )
        raw.update(zip(tasks, outs))

    def metrics_for(name, k):
        """Métricas OOF de (clasificador, k); None si algún fold falló."""
        y_pred_oof = np.empty_like(y)
        votes = (
            np.zeros((len(y), n_classes), dtype=np.int32)
            if with_train_pred else None
        )
        accs, f1s, seconds = [], [], 0.0
        for fold, (train_idx, test_idx) in enumerate(folds):
            y_te, y_tr, sec, err = raw[(name, k, fold)]
            seconds += sec
            if err is not None:
                return {"error": err, "seconds": seconds}
            y_pred_oof[test_idx] = y_te
            if with_train_pred:
                np.add.at(votes, (train_idx, y_tr), 1)
            accs.append(accuracy_score(y[test_idx], y_te))
            f1s.append(f1_score(y[test_idx], y_te, average="macro"))
        accs, f1s = np.asarray(accs), np.asarray(f1s)
        return {
            "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
            "f1_mean": float(f1s.mean()), "f1_std": float(f1s.std()),
            "y_pred": y_pred_oof,
            "y_train_pred": votes.argmax(axis=1) if with_train_pred else None,
            "kappa": float(cohen_kappa_score(y, y_pred_oof)),
            "k_best": k, "seconds": seconds,
        }

    cheap = [n for n in names if isinstance(classifiers[n], _CHEAP_CLASSIFIERS)]
    expensive = [n for n in names if n not in cheap]
    ks_used = {name: list(k_candidates) for name in names}

    probes = [n for n in K_PROBE_CLASSIFIERS if n in cheap]
    adaptive = (
        FAST_K_SEARCH and k_fixed is None and probes and expensive
        and len(k_candidates) > K_EXPENSIVE_TOPN
    )
    if adaptive:
        run(cheap, ks_used)
        probe_scores = {k: [] for k in k_candidates}
        for name in probes:
            for k in k_candidates:
                m = metrics_for(name, k)
                if "error" not in m:
                    probe_scores[k].append(m["f1_mean"])
        if all(probe_scores[k] for k in k_candidates):
            ranked = sorted(
                k_candidates,
                key=lambda k: (-float(np.mean(probe_scores[k])), k),
            )
            top_ks = sorted(ranked[:K_EXPENSIVE_TOPN])
            for name in expensive:
                ks_used[name] = top_ks
        run(expensive, ks_used)
    else:
        run(names, ks_used)

    results = {}
    for name in names:
        best = None
        for k in sorted(ks_used[name]):
            m = metrics_for(name, k)
            if "error" in m:
                print(f"  [ERROR] {group_name} × {name}: {m['error']}")
                best = None
                break
            if best is None or m["f1_mean"] > best["f1_mean"]:
                best = m
        if best is None:
            continue
        best["seconds"] = sum(
            raw[(name, k, fold)][2]
            for k in ks_used[name] for fold in range(n_folds)
        )
        best["ks_evaluados"] = sorted(ks_used[name])
        results[name] = best

        if verbose:
            fold_counts = ", ".join(
                f"F{i}={len(tr)}/{len(te)}" for i, (tr, te) in enumerate(folds, 1)
            )
            print(f"  {group_name:12s} × {name:22s} | "
                  f"muestras train/test por fold (train/test): {fold_counts} | "
                  f"k_best={best['k_best']} | "
                  f"acc={best['acc_mean']:.3f}±{best['acc_std']:.3f} | "
                  f"f1={best['f1_mean']:.3f}±{best['f1_std']:.3f} | "
                  f"kappa={best['kappa']:.3f} | t={best['seconds']:.1f}s")
    return results


def evaluate_combination(df_subset, feature_cols, group_name, clf_name, clf,
                         n_components, k_best=None, cv_splits=5, verbose=True,
                         cv_cache=None):
    """Compatibilidad con la API anterior (una combinación → tupla de 10 valores).

    El flujo interno ya no la usa: se usa evaluate_feature_set, que evalúa todos los
    clasificadores de un feature set de una vez.
    """
    none_result = (None,) * 10
    if cv_cache is None:
        cv_cache = {}
    node = cv_cache.get("node")
    if node is None or cv_cache.get("df_id") != id(df_subset):
        node = _NodeData(df_subset, feature_cols, cv_splits=cv_splits)
        cv_cache["node"] = node
        cv_cache["df_id"] = id(df_subset)
    res = evaluate_feature_set(
        node, list(feature_cols), {clf_name: clf}, n_components,
        group_name=group_name, k_fixed=k_best, with_train_pred=True,
        verbose=verbose,
    ).get(clf_name)
    if res is None:
        return none_result
    return (
        res["acc_mean"], res["acc_std"], res["f1_mean"], res["f1_std"],
        res["y_pred"], node.le, node.y, res["y_train_pred"],
        res["k_best"], res["kappa"],
    )


# ===========================================================================================
# PASO 4: EVALUACIÓN EXHAUSTIVA (todos los clasificadores × feature_sets × nodos)
# ===========================================================================================
def _evaluate_node(df_node, all_cols, feature_sets, classifiers, n_components,
                   node_label, progress_callback, progress_prefix, verbose,
                   timings):
    """Evalúa todos los feature sets × clasificadores de un nodo.

    Devuelve (node, registros) con registros = [(set, cols, clf_name, clf, resultado)]
    en el mismo orden que el bucle anterior (feature set externo, clasificador interno).
    """
    node = _NodeData(df_node, all_cols)
    records = []
    n_sets = len(feature_sets)
    for i, (set_name, cols) in enumerate(feature_sets.items(), 1):
        if verbose:
            print(f"\n{set_name} ({len(cols)} features):")
        report_progress(
            progress_callback,
            f"Evaluando {progress_prefix}: {set_name} ({i}/{n_sets})...",
        )
        t0 = time.perf_counter()
        res = evaluate_feature_set(
            node, cols, classifiers, n_components,
            set_name=set_name, group_name=node_label, verbose=verbose,
        )
        for clf_name, clf in classifiers.items():
            r = res.get(clf_name)
            if r is None:
                continue
            timings[clf_name] += r["seconds"]
            records.append((set_name, cols, clf_name, clf, r))
        print(f"  [{node_label}] {set_name} ({i}/{n_sets}) listo en "
              f"{time.perf_counter() - t0:.0f}s ({datetime.now():%H:%M:%S})")
    return node, records


def _result_row(nivel, grupo, n_classes, set_name, cols, clf_name, r, color=None):
    row = {"nivel": nivel}
    if color is not None:
        row["color"] = color
    row.update({
        "grupo": grupo,
        "n_clases": n_classes,
        "feature_set": set_name,
        "n_features": len(cols),
        "k_best": r["k_best"],
        "mrmr_ratio": r["k_best"] / len(cols),
        "cohen_kappa": r["kappa"],
        "clasificador": clf_name,
        "accuracy_mean": r["acc_mean"],
        "accuracy_std": r["acc_std"],
        "f1_macro_mean": r["f1_mean"],
        "f1_macro_std": r["f1_std"],
        "tiempo_s": round(r["seconds"], 2),
    })
    return row


def _select_best(node, records, n_components):
    """Elige el mejor registro por F1 y recalcula SOLO para él las predicciones de train."""
    best = None
    for rec in records:
        if best is None or rec[4]["f1_mean"] > best[4]["f1_mean"]:
            best = rec
    if best is None:
        return None
    set_name, cols, clf_name, clf, r = best
    full = evaluate_feature_set(
        node, cols, {clf_name: clf}, n_components, set_name=set_name,
        group_name="ganador", k_fixed=r["k_best"], with_train_pred=True,
        verbose=False,
    ).get(clf_name)
    return {
        "feature_set": set_name,
        "cols": cols,
        "clasificador": clf_name,
        "clf": clf,
        "n_components": n_components,
        "k_best": r["k_best"],
        "cohen_kappa": r["kappa"],
        "f1_macro": r["f1_mean"],
        "accuracy_mean": r["acc_mean"],
        "accuracy_std": r["acc_std"],
        "label_encoder": node.le,
        "y_true": node.y,
        "y_pred": r["y_pred"],
        "y_train_pred": full["y_train_pred"] if full else None,
    }


def evaluate_all_hierarchical(
    df, verbose=True, seed=42, progress_callback=None,
    already_log_transformed=True):
    """Evalúa todas las combinaciones usando reducción PCA en cada nivel.

    already_log_transformed=True: el df ya trae la transformación log de potencias
    (así lo entrega train_optimized_hierarchical_PCA). Antes se aplicaba OTRA vez en
    cada nodo, por lo que la CV se evaluaba sobre datos distintos a los del modelo final.
    """
    classifiers = build_classifiers(40, seed=seed)
    results = []
    best_per_group = {}
    timings = defaultdict(float)
    t_start = time.perf_counter()

    validate_color_labels(df)
    df_color = df
    feature_cols_all = [c for c in df.columns if c not in
                        ["usuario", "tpComando", "letra", "trial", "label", "color"]]
    feature_sets = get_feature_sets(feature_cols_all)

    def prepare(d):
        d = d.copy()
        if not already_log_transformed:
            d[feature_cols_all] = log_transform_power_columns(
                d[feature_cols_all], feature_cols_all
            )
        return d

    # En PCA conservamos 95% de la varianza explicada
    n_pca = 0.95

    # ============ COLOR (Green/Blue - 2 clases) ============
    if verbose:
        print("\n" + "="*100)
        print("EVALUANDO: COLOR (Green/Blue - 2 clases) CON PCA")
        print("="*100)

    df_for_color = prepare(_prepare_color_training_data(df_color))
    color_classifiers = classifiers_for_group(classifiers, 2)
    node, records = _evaluate_node(
        df_for_color, feature_cols_all, feature_sets, color_classifiers, n_pca,
        "color", progress_callback, "color", verbose, timings,
    )
    for set_name, cols, clf_name, _, r in records:
        results.append(_result_row("color", "Green/Blue", 2, set_name, cols,
                                   clf_name, r))
    best = _select_best(node, records, n_pca)
    if best is None:
        raise RuntimeError(
            "No se pudo evaluar el nivel de color; verifica que existan muestras "
            "suficientes para Green y Blue."
        )
    best_per_group["color"] = best

    for group in ("Letters", "Numbers", "Controls"):
        df_group_color = prepare(_prepare_color_training_data(df_color, group=group))
        node, records = _evaluate_node(
            df_group_color, feature_cols_all, feature_sets, color_classifiers,
            n_pca, f"color-{group}", progress_callback, f"color en {group}",
            verbose, timings,
        )
        for set_name, cols, clf_name, _, r in records:
            results.append(_result_row("color_por_grupo", group, 2, set_name,
                                       cols, clf_name, r))

    # Cada color tiene un clasificador de super-grupo y modelos finos propios.
    for color in ("Green", "Blue"):
        df_color_group = df_color[df_color["color"] == color].reset_index(drop=True)
        if df_color_group.empty:
            raise ValueError(f"No hay muestras disponibles para el color {color}.")

        if verbose:
            print("\n" + "="*100)
            print(f"EVALUANDO SUPER-GRUPO SOLO PARA {color}")
            print("="*100)

        df_super = prepare(df_color_group)
        df_super["label"] = df_super["tpComando"]
        super_classifiers = classifiers_for_group(
            classifiers, df_super["label"].nunique()
        )
        node, records = _evaluate_node(
            df_super, feature_cols_all, feature_sets, super_classifiers, n_pca,
            f"super-{color}", progress_callback, f"supergrupo {color}",
            verbose, timings,
        )
        for set_name, cols, clf_name, _, r in records:
            results.append(_result_row(
                "super_clase_por_color", "Letters/Numbers/Controls",
                node.n_classes, set_name, cols, clf_name, r, color=color,
            ))
        best = _select_best(node, records, n_pca)
        if best is not None:
            best_per_group[f"super_clase_{color}"] = best

        # ============ COMANDO FINO DENTRO DE COLOR + SUPER-GRUPO ============
        for grupo in ("Letters", "Numbers", "Controls"):
            df_fine = df_color_group[
                df_color_group["tpComando"] == grupo
            ].reset_index(drop=True)
            if df_fine.empty:
                raise ValueError(f"No hay muestras para la combinación {color}/{grupo}.")

            fine_key = f"{color}_{grupo}"
            fine_classes = sorted(df_fine["label"].astype(str).unique())
            if len(fine_classes) == 1:
                fixed_label = fine_classes[0]
                print(
                    f"  {color}/{grupo}: solo existe la clase {ascii(fixed_label)}; "
                    "se usará una salida fija, sin evaluación multiclase."
                )
                best_per_group[fine_key] = {
                    "fixed_label": fixed_label,
                    "feature_set": "N/A",
                    "cols": [],
                    "clasificador": "Salida fija",
                    "f1_macro": None,
                    "y_true": None,
                    "y_pred": None,
                }
                continue

            if verbose:
                print("\n" + "="*100)
                print(f"EVALUANDO COMANDOS FINOS: {color}/{grupo}")
                print("="*100)

            df_fine = prepare(df_fine)
            fine_classifiers = classifiers_for_group(classifiers, len(fine_classes))
            node, records = _evaluate_node(
                df_fine, feature_cols_all, feature_sets, fine_classifiers, n_pca,
                f"{color}-{grupo}", progress_callback, f"{color}/{grupo}",
                verbose, timings,
            )
            for set_name, cols, clf_name, _, r in records:
                results.append(_result_row(
                    "comando_fino_por_color_grupo", grupo, node.n_classes,
                    set_name, cols, clf_name, r, color=color,
                ))
            best = _select_best(node, records, n_pca)
            if best is None:
                raise RuntimeError(
                    f"No se pudo evaluar el modelo fino para {color}/{grupo}; "
                    "verifica que cada comando tenga suficientes muestras."
                )
            best_per_group[fine_key] = best

    if not results:
        raise RuntimeError(
            "Ninguna combinación produjo resultados válidos. "
            "Revisa los errores impresos arriba para ver qué falló en cada combinación."
        )

    print("\n" + "-"*60)
    print(f"Tiempo total de evaluación: {(time.perf_counter() - t_start)/60:.1f} min")
    print("Tiempo de CPU acumulado por clasificador (mayor → menor):")
    for name, secs in sorted(timings.items(), key=lambda kv: -kv[1]):
        print(f"   {name:26s} {secs/60:8.1f} min")
    print("-"*60)

    results_df = pd.DataFrame(results).sort_values("f1_macro_mean", ascending=False)
    return results_df, best_per_group


def fit_pipeline_cached(fit_cache, node_key, set_name, X, y, clf_name, clf,
                        n_components, k_best, cols):
    """Equivale a build_pipeline_hierarchical(...).fit(X, y), pero reutiliza
    scaler → mRMR → PCA entre clasificadores con el mismo (nodo, feature set, k) y
    reutiliza el clasificador ya ajustado si el mismo modelo se pide dos veces."""
    k_final = min(max(1, int(k_best)), X.shape[1])
    pre_key = (node_key, set_name, k_final, n_components)
    entry = fit_cache.get(pre_key)
    if entry is None:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        mrmr = MRMRSelector(k=k_final, feature_names=cols)
        Xm = mrmr.fit_transform(Xs, y)
        pca = PCA(
            n_components=_resolve_pca_components(n_components, X.shape[0], k_final),
            random_state=42,
        )
        z = pca.fit_transform(Xm)
        entry = {"scaler": scaler, "mrmr": mrmr, "pca": pca, "z": z, "models": {}}
        fit_cache[pre_key] = entry
    model = entry["models"].get(clf_name)
    if model is None:
        model = clone(clf)
        model.fit(entry["z"], y)
        entry["models"][clf_name] = model
    return Pipeline([
        ("scaler", entry["scaler"]),
        ("mrmr", entry["mrmr"]),
        ("pca", entry["pca"]),
        ("clf", model),
    ])


# ===========================================================================================
# PASO 5: ENTRENAR MODELOS GANADORES Y TOP 5 POR GRUPO
# ===========================================================================================
def train_final_models(df, best_per_group, progress_callback=None, fit_cache=None):
    """Entrena los modelos de color y los modelos super/fino separados por color."""
    if fit_cache is None:
        fit_cache = {}

    validate_color_labels(df)
    df_color = df
    df_color_stage = df_color.copy()
    df_color_stage["label"] = df_color_stage["color"]

    def fit_bundle(df_subset, model_info, model_name, node_key):
        if "fixed_label" in model_info:
            return {
                "fixed_label": model_info["fixed_label"],
                "feature_columns": [],
                "feature_set": "N/A",
                "clasificador": "Salida fija",
                "f1_macro_cv": None,
            }

        le = LabelEncoder()
        y = le.fit_transform(df_subset["label"].astype(str))
        X = df_subset[model_info["cols"]].to_numpy()
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        report_progress(progress_callback, f"Ajustando modelo final: {model_name}...")
        pipeline = fit_pipeline_cached(
            fit_cache, node_key, model_info["feature_set"], X, y,
            model_info["clasificador"], model_info["clf"],
            model_info["n_components"], model_info["k_best"], model_info["cols"],
        )
        selected_features = list(
            pipeline.named_steps["mrmr"].selected_feature_names_
        )
        return {
            "pipeline": pipeline,
            "label_encoder": le,
            "feature_columns": model_info["cols"],
            "selected_feature_columns": selected_features,
            "feature_set": model_info["feature_set"],
            "clasificador": model_info["clasificador"],
            "k_best": model_info["k_best"],
            "mrmr_ratio": len(selected_features) / len(model_info["cols"]),
            "pca_components": int(pipeline.named_steps["pca"].n_components_),
            "cohen_kappa": model_info["cohen_kappa"],
            "accuracy_mean": float(model_info["accuracy_mean"]),
            "f1_macro_cv": (
                float(model_info["f1_macro"])
                if model_info.get("f1_macro") is not None else None
            ),
        }

    print("\n" + "="*100)
    print("ENTRENANDO MODELO FINAL: COLOR")
    print("="*100)
    final_bundles = {
        "color": fit_bundle(
            df_color_stage, best_per_group["color"], "color", "color"
        ),
        "por_color": {},
    }

    for color in ("Green", "Blue"):
        print(f"\nENTRENANDO MODELOS SOLO PARA COLOR: {color}")
        df_color_subset = df_color[df_color["color"] == color].reset_index(drop=True)

        df_super = df_color_subset.copy()
        df_super["label"] = df_super["tpComando"]
        hierarchy = {
            "super_clase": fit_bundle(
                df_super, best_per_group[f"super_clase_{color}"],
                f"supergrupo {color}", f"super_clase_{color}",
            ),
            "por_grupo": {},
        }

        for grupo in ("Letters", "Numbers", "Controls"):
            df_fine = df_color_subset[
                df_color_subset["tpComando"] == grupo
            ].reset_index(drop=True)
            fine_bundle = fit_bundle(
                df_fine, best_per_group[f"{color}_{grupo}"],
                f"{color}/{grupo}", f"{color}_{grupo}",
            )
            hierarchy["por_grupo"][grupo] = fine_bundle
            if "fixed_label" in fine_bundle:
                print(f"  OK {grupo}: salida fija {ascii(fine_bundle['fixed_label'])}")
            else:
                print(
                    f"  OK {grupo}: {len(fine_bundle['label_encoder'].classes_)} "
                    f"comandos, f1_cv={fine_bundle['f1_macro_cv']:.3f}"
                )
        final_bundles["por_color"][color] = hierarchy

    return final_bundles


def write_mrmr_report(usuario, final_bundles, report_path):
    """Escribe las variables elegidas por nodo y un resumen de canales."""
    model_records = [("Color", final_bundles["color"])]
    for color, hierarchy in final_bundles["por_color"].items():
        model_records.append((
            f"Supergrupo {color}",
            hierarchy["super_clase"],
        ))
        model_records.extend(
            (f"{color}/{group}", model)
            for group, model in hierarchy["por_grupo"].items()
        )

    channel_counts = Counter()
    channel_models = {}
    channel_relevance = {}
    lines = [
        f"Reporte mRMR - Usuario: {usuario}",
        "=" * 72,
        "Los nombres listados son las variables de entrada que el pipeline",
        "selecciona antes de PCA. La inferencia reordena las columnas con",
        "'feature_columns' y aplica el selector mRMR guardado en cada pipeline.",
        "",
        "Modelos finales por nodo",
        "-" * 72,
    ]

    for model_name, model in model_records:
        lines.append(f"\n{model_name}")
        if "fixed_label" in model:
            lines.append(f"  Salida fija: {model['fixed_label']}")
            continue

        selector = model["pipeline"].named_steps["mrmr"]
        selected_features = model.get(
            "selected_feature_columns",
            selector.selected_feature_names_,
        )
        input_features = model["feature_columns"]
        ratio = len(selected_features) / len(input_features)
        lines.extend([
            f"  Clasificador: {model['clasificador']}",
            f"  Conjunto de entrada: {model['feature_set']} "
            f"({len(input_features)} variables)",
            f"  Variables mRMR: {len(selected_features)} "
            f"({ratio:.1%} de entrada)",
            f"  Componentes PCA: {int(model['pca_components'])}",
            f"  Métricas CV: F1 macro={model['f1_macro_cv']:.4f}, "
            f"accuracy={model['accuracy_mean']:.4f}, "
            f"kappa={model['cohen_kappa']:.4f}",
            "  Variables seleccionadas (orden mRMR):",
        ])
        relevance_by_feature = dict(zip(
            input_features, selector.relevance_scores_
        ))
        for feature in selected_features:
            channel = str(feature).split("_", 1)[0]
            relevance = float(relevance_by_feature[feature])
            lines.append(
                f"    - {feature} (relevancia MI={relevance:.5f})"
            )
            channel_counts[channel] += 1
            channel_models.setdefault(channel, set()).add(model_name)
            channel_relevance.setdefault(channel, []).append(relevance)

    lines.extend([
        "",
        "Canales con mayor presencia en la selección mRMR",
        "-" * 72,
        "El canal se identifica por el prefijo de cada variable hasta '_'.",
        "La frecuencia cuenta variables seleccionadas en todos los nodos;",
        "la relevancia MI es el promedio de esas variables seleccionadas.",
    ])
    for channel, count in sorted(
        channel_counts.items(),
        key=lambda item: (
            -item[1],
            -float(np.mean(channel_relevance[item[0]])),
            item[0],
        ),
    ):
        mean_relevance = float(np.mean(channel_relevance[channel]))
        lines.append(
            f"  {channel}: {count} variables seleccionadas, "
            f"{len(channel_models[channel])} nodos, "
            f"relevancia MI media={mean_relevance:.5f}"
        )

    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")


def _top_group_spec(nivel, color, grupo):
    """(group_key, columna de etiqueta) del nodo al que pertenece un modelo top."""
    if nivel == "color":
        return "color", "label"
    if nivel == "color_por_grupo":
        return f"color_{grupo}", "label"
    if nivel == "super_clase_por_color":
        return f"super_clase_{color}", "tpComando"
    return f"{color}_{grupo}", "label"


def train_top_models_by_category(
    df, results_df, seed=42, progress_callback=None, fit_cache=None
):
    """Entrena los candidatos solicitados para cada ranking y categoría.

    Optimizaciones: cada nodo se prepara una sola vez; scaler/mRMR/PCA se comparten
    entre modelos (y con train_final_models vía fit_cache); y la validación de los
    candidatos (para las matrices de confusión) se agrupa por (nodo, feature set, k),
    de modo que el preprocesamiento de CV se hace una vez por grupo.
    """
    if fit_cache is None:
        fit_cache = {}
    meta_cols = ["usuario", "tpComando", "letra", "trial", "label", "color"]
    feature_cols = [col for col in df.columns if col not in meta_cols]
    classifiers = build_classifiers(40, seed=seed)
    feature_sets = get_feature_sets(feature_cols)

    ranked_results = results_df.sort_values(
        "f1_macro_mean", ascending=False, kind="stable"
    )
    category_specs = {
        "general": (ranked_results, 5),
        "color": (ranked_results[ranked_results["nivel"] == "color"], 5),
        "super": (
            ranked_results[ranked_results["nivel"] == "super_clase_por_color"],
            10,
        ),
        "letras": (
            ranked_results[
                (ranked_results["nivel"] == "comando_fino_por_color_grupo")
                & (ranked_results["grupo"] == "Letters")
            ],
            10,
        ),
        "numeros": (
            ranked_results[
                (ranked_results["nivel"] == "comando_fino_por_color_grupo")
                & (ranked_results["grupo"] == "Numbers")
            ],
            10,
        ),
        "controles": (
            ranked_results[
                (ranked_results["nivel"] == "comando_fino_por_color_grupo")
                & (ranked_results["grupo"] == "Controls")
            ],
            5,
        ),
    }
    cascade_specs = {
        "_cascada_color": ranked_results[
            ranked_results["nivel"] == "color"
        ],
    }
    for group in ("Letters", "Numbers", "Controls"):
        cascade_specs[f"_cascada_color_{group}"] = ranked_results[
            (ranked_results["nivel"] == "color_por_grupo")
            & (ranked_results["grupo"] == group)
        ]
    for color in ("Green", "Blue"):
        cascade_specs[f"_cascada_super_{color}"] = ranked_results[
            (ranked_results["nivel"] == "super_clase_por_color")
            & (ranked_results["color"] == color)
        ]
        for group in ("Letters", "Numbers", "Controls"):
            cascade_specs[f"_cascada_fino_{color}_{group}"] = ranked_results[
                (ranked_results["nivel"] == "comando_fino_por_color_grupo")
                & (ranked_results["color"] == color)
                & (ranked_results["grupo"] == group)
            ]
    category_specs.update(
        {key: (value, 5) for key, value in cascade_specs.items()}
    )

    # ---- Pasada 1: decidir qué modelos hacen falta (sin entrenar nada todavía) ----
    plan = {}
    needed_eval = {}  # (group_key, feature_set, k) -> [clasificadores]
    for category, (category_results, top_n) in category_specs.items():
        if category.startswith("_cascada_fino_"):
            _, _, _, color, group = category.split("_")
            labels = df.loc[
                (df["color"] == color) & (df["tpComando"] == group), "label"
            ].astype(str).unique()
            if len(labels) == 1:
                plan[category] = ("fixed", [
                    {
                        "rank": rank,
                        "categoria": category,
                        "nivel": "comando_fino_por_color_grupo",
                        "color": color,
                        "grupo": group,
                        "fixed_label": labels[0],
                        "feature_set": "N/A",
                        "clasificador": "Salida fija",
                        "f1_macro_cv": None,
                    }
                    for rank in range(1, top_n + 1)
                ])
                continue
        if len(category_results) < top_n:
            raise RuntimeError(
                f"No hay suficientes modelos evaluados para '{category}': "
                f"se requieren {top_n} y solo hay {len(category_results)}."
            )
        entries = []
        for rank, (_, row) in enumerate(category_results.head(top_n).iterrows(), 1):
            color = row.get("color")
            if pd.isna(color):
                color = None
            group_key, label_column = _top_group_spec(
                row["nivel"], color, row["grupo"]
            )
            k = int(row["k_best"])
            entries.append({
                "rank": rank, "row": row, "color": color,
                "group_key": group_key, "label_column": label_column, "k": k,
            })
            names = needed_eval.setdefault((group_key, row["feature_set"], k), [])
            if row["clasificador"] not in names:
                names.append(row["clasificador"])
        plan[category] = ("models", entries)

    # ---- Nodos (una sola preparación por nodo) ----
    nodes = {}

    def get_node(entry):
        group_key = entry["group_key"]
        if group_key not in nodes:
            row = entry["row"]
            nivel, color, grupo = row["nivel"], entry["color"], row["grupo"]
            if nivel == "color":
                group_df = _prepare_color_training_data(df)
            elif nivel == "color_por_grupo":
                group_df = _prepare_color_training_data(df, group=grupo)
            elif nivel == "super_clase_por_color":
                group_df = df[df["color"] == color].copy()
                group_df["label"] = group_df["tpComando"]
            else:
                group_df = df[
                    (df["color"] == color) & (df["tpComando"] == grupo)
                ]
            node = _NodeData(group_df, feature_cols)
            nodes[group_key] = {
                "node": node,
                "classifiers": classifiers_for_group(classifiers, node.n_classes),
            }
        return nodes[group_key]

    first_entry = {}
    for kind, items in plan.values():
        if kind == "models":
            for entry in items:
                first_entry.setdefault(
                    (entry["group_key"], entry["row"]["feature_set"], entry["k"]),
                    entry,
                )

    # ---- Validación de candidatos (CV con predicciones de train) agrupada ----
    evaluated_models = {}
    n_eval = len(needed_eval)
    for i, ((group_key, set_name, k), clf_names) in enumerate(
        needed_eval.items(), 1
    ):
        report_progress(
            progress_callback,
            f"Validando candidatos top ({i}/{n_eval}): {group_key} / {set_name}...",
        )
        holder = get_node(first_entry[(group_key, set_name, k)])
        node = holder["node"]
        res = evaluate_feature_set(
            node, feature_sets[set_name],
            {name: holder["classifiers"][name] for name in clf_names},
            0.95, set_name=set_name, group_name=group_key,
            k_fixed=k, with_train_pred=True, verbose=False,
        )
        for name in clf_names:
            r = res.get(name)
            if r is None:
                raise RuntimeError(
                    "No se pudo generar la matriz de confusión para "
                    f"{group_key} / {set_name} / {name}."
                )
            evaluated_models[(group_key, set_name, name)] = {
                "y_pred": r["y_pred"],
                "label_encoder_cv": node.le,
                "y_true": node.y,
                "y_train_pred": r["y_train_pred"],
                "k_best": r["k_best"],
                "cohen_kappa": r["kappa"],
            }

    # ---- Pasada 2: ajustar los modelos finales (con caché) y armar el resultado ----
    trained_models = {}
    top_models = {}
    for category, (kind, items) in plan.items():
        if kind == "fixed":
            top_models[category] = items
            continue
        top_n = len(items)
        top_models[category] = []
        for entry in items:
            rank, row, color = entry["rank"], entry["row"], entry["color"]
            nivel, grupo = row["nivel"], row["grupo"]
            group_key = entry["group_key"]
            report_progress(
                progress_callback,
                f"Entrenando candidatos top: {category}, modelo {rank}/{top_n}...",
            )
            model_key = (group_key, row["feature_set"], row["clasificador"])
            if model_key not in trained_models:
                holder = get_node(entry)
                node = holder["node"]
                cols = feature_sets[row["feature_set"]]
                idx = [node.col_index[c] for c in cols]
                pipeline = fit_pipeline_cached(
                    fit_cache, group_key, row["feature_set"],
                    node.X_all[:, idx], node.y, row["clasificador"],
                    holder["classifiers"][row["clasificador"]],
                    0.95, entry["k"], cols,
                )
                selected_features = list(
                    pipeline.named_steps["mrmr"].selected_feature_names_
                )
                trained_models[model_key] = {
                    "nivel": nivel,
                    "color": color,
                    "grupo": grupo,
                    "pipeline": pipeline,
                    "label_encoder": node.le,
                    "feature_columns": cols,
                    "selected_feature_columns": selected_features,
                    "feature_set": row["feature_set"],
                    "clasificador": row["clasificador"],
                    "k_best": entry["k"],
                    "mrmr_ratio": len(selected_features) / len(cols),
                    "pca_components": int(pipeline.named_steps["pca"].n_components_),
                    "cohen_kappa": float(row["cohen_kappa"]),
                    "f1_macro_cv": float(row["f1_macro_mean"]),
                    "accuracy_mean": float(row["accuracy_mean"]),
                }

            top_models[category].append({
                **trained_models[model_key],
                **evaluated_models[model_key],
                "rank": rank,
                "categoria": category,
            })

    return top_models


def build_top_hierarchical_bundles(top_models, bundle_metadata):
    """Construye top 5 completas y especializadas por comando."""
    bundles = {
        "completas": [],
        "letras": [],
        "numeros": [],
        "comandos": [],
    }
    category_groups = {
        "letras": "Letters",
        "numeros": "Numbers",
        "comandos": "Controls",
    }

    for rank in range(1, 6):
        color_model = top_models["_cascada_color"][rank - 1]
        hierarchy = {}
        for color in ("Green", "Blue"):
            super_model = top_models[f"_cascada_super_{color}"][rank - 1]
            per_group = {}
            for group in ("Letters", "Numbers", "Controls"):
                per_group[group] = top_models[
                    f"_cascada_fino_{color}_{group}"
                ][rank - 1]

            hierarchy[color] = {
                "super_clase": _to_inference_bundle(super_model),
                "por_grupo": {
                    group: _to_inference_bundle(model)
                    for group, model in per_group.items()
                },
            }

        bundle = {
            **bundle_metadata,
            "cascade_type": "completa",
            "modelo_top_rank": rank,
            "color": _to_inference_bundle(color_model),
            "por_color": hierarchy,
        }
        bundles["completas"].append(bundle)

        for category, group in category_groups.items():
            specialized_color_model = top_models[
                f"_cascada_color_{group}"
            ][rank - 1]
            specialized_hierarchy = {
                color: {
                    "por_grupo": {
                        group: _to_inference_bundle(
                            top_models[f"_cascada_fino_{color}_{group}"][rank - 1]
                        )
                    }
                }
                for color in ("Green", "Blue")
            }
            bundles[category].append({
                **bundle_metadata,
                "cascade_type": category,
                "cascade_group": group,
                "modelo_top_rank": rank,
                "color": _to_inference_bundle(specialized_color_model),
                "por_color": specialized_hierarchy,
            })

    return bundles


def _to_inference_bundle(model):
    """Reduce un modelo top a la estructura esperada por HierarchicalBCIPredictor."""
    if "fixed_label" in model:
        return {
            "fixed_label": model["fixed_label"],
            "feature_columns": [],
            "feature_set": "N/A",
            "clasificador": "Salida fija",
            "f1_macro_cv": None,
        }
    return {
        "pipeline": model["pipeline"],
        "label_encoder": model["label_encoder"],
        "feature_columns": model["feature_columns"],
        "selected_feature_columns": model.get(
            "selected_feature_columns", []
        ),
        "feature_set": model["feature_set"],
        "clasificador": model["clasificador"],
        "k_best": model["k_best"],
        "mrmr_ratio": model.get("mrmr_ratio"),
        "cohen_kappa": model["cohen_kappa"],
        "f1_macro_cv": model["f1_macro_cv"],
    }


def save_top_model_artifacts(
    usuario_models_dir, top_models_by_category, progress_callback=None
):
    """Guarda cada modelo completo y cada paso ajustado del pipeline por separado."""
    artifacts_dir = os.path.join(usuario_models_dir, "top_modelos")
    os.makedirs(artifacts_dir, exist_ok=True)

    for category, models in top_models_by_category.items():
        if category.startswith("_cascada_"):
            continue
        category_dir = os.path.join(artifacts_dir, category)
        os.makedirs(category_dir, exist_ok=True)

        for model in models:
            report_progress(
                progress_callback,
                f"Guardando artefactos: {category}, modelo "
                f"{model['rank']}/{len(models)}...",
            )
            color = model["color"] or "todos"
            parts = (
                f"top_{model['rank']:02d}",
                model["nivel"],
                color,
                model["grupo"],
                model["feature_set"],
                model["clasificador"],
            )
            filename = "_".join(
                "".join(
                    char if char.isalnum() or char in "-_" else "_"
                    for char in str(part)
                )
                for part in parts
            )
            model_path = os.path.join(category_dir, f"{filename}.joblib")
            layers_dir = os.path.join(category_dir, f"{filename}_capas")
            os.makedirs(layers_dir, exist_ok=True)

            artifact = dict(model)
            artifact["archivo_capas"] = {}
            for step_name, fitted_step in model["pipeline"].named_steps.items():
                layer_path = os.path.join(layers_dir, f"{step_name}.joblib")
                joblib.dump(fitted_step, layer_path)
                artifact["archivo_capas"][step_name] = os.path.relpath(
                    layer_path, category_dir
                )

            joblib.dump(artifact, model_path)
            test_confusion_path = os.path.join(
                category_dir, f"{filename}_matriz_test.png"
            )
            train_confusion_path = os.path.join(
                category_dir, f"{filename}_matriz_train.png"
            )
            labels = [
                str(label) for label in model["label_encoder_cv"].classes_
            ]
            plot_confusion_matrix(
                model["y_true"],
                model["y_pred"],
                labels,
                (
                    f"{category} top {model['rank']} | {color} | "
                    f"{model['grupo']} | TEST OOF | "
                    f"kappa={model['cohen_kappa']:.3f}"
                ),
                test_confusion_path,
            )
            plot_confusion_matrix(
                model["y_true"],
                model["y_train_pred"],
                labels,
                (
                    f"{category} top {model['rank']} | {color} | "
                    f"{model['grupo']} | TRAIN CV | "
                    f"kappa={cohen_kappa_score(model['y_true'], model['y_train_pred']):.3f}"
                ),
                train_confusion_path,
            )
            print(
                f"   OK {category} #{model['rank']}: {model_path} "
                f"({len(artifact['archivo_capas'])} capas, matrices: "
                f"train={train_confusion_path}, test={test_confusion_path})"
            )

    return artifacts_dir


# ===========================================================================================
# PASO 6: MAIN
# ===========================================================================================
def save_confusion_matrices_per_user(usuario, best_per_group, figures_dir):
    """Guarda una matriz de confusión por cada nivel ganador del usuario."""
    os.makedirs(figures_dir, exist_ok=True)
    for nivel, info in best_per_group.items():
        if info.get("y_true") is None or info.get("y_pred") is None:
            continue
        labels = [str(lbl) for lbl in info["label_encoder"].classes_]
        test_path = os.path.join(figures_dir, f"cm_{nivel}_test.png")
        train_path = os.path.join(figures_dir, f"cm_{nivel}_train.png")
        test_metrics = (
            f"acc={accuracy_score(info['y_true'], info['y_pred']):.3f}, "
            f"f1_macro={f1_score(info['y_true'], info['y_pred'], average='macro'):.3f}, "
            f"kappa={cohen_kappa_score(info['y_true'], info['y_pred']):.3f}"
        )
        plot_confusion_matrix(
            info["y_true"],
            info["y_pred"],
            labels,
            f"{usuario} | {nivel} | TEST OOF\n{test_metrics}",
            test_path,
        )
        if info.get("y_train_pred") is not None:
            train_metrics = (
                f"acc={accuracy_score(info['y_true'], info['y_train_pred']):.3f}, "
                "f1_macro="
                f"{f1_score(info['y_true'], info['y_train_pred'], average='macro'):.3f}, "
                f"kappa={cohen_kappa_score(info['y_true'], info['y_train_pred']):.3f}"
            )
            plot_confusion_matrix(
                info["y_true"],
                info["y_train_pred"],
                labels,
                f"{usuario} | {nivel} | TRAIN CV\n{train_metrics}",
                train_path,
            )
        print(
            f"   ✓ Matrices guardadas: train={train_path}, test={test_path}"
        )


def train_optimized_hierarchical_PCA(
    output_dir=None,
    channels=None,
    fs=None,
    use_p300window=None,
    apply_baseline_correction=None,
    use_win_size=None,
    window_size=None,
    window_overlap=None,
    max_recordings_per_class=None,
    verbose=False,
    semilla=None,
    progress_callback: Optional[Callable[[str], None]] = None,
    baseline_correction_mode=None,
):
    output_dir = output_dir or config.OUTPUT_DIR
    FEATURES_CSV = os.path.join(output_dir, "features_dataset.csv")
    RESULTS_CSV = os.path.join(output_dir, "resultados_modelos.csv")
    FIGURES_DIR = os.path.join(output_dir, "figures")
    MODELS_DIR = os.path.join(output_dir, "models")
    fs = fs if fs is not None else config.FS
    channels = channels if channels is not None else config.CHANNEL_NAMES
    use_p300window = (
        config.USE_P300_WINDOW_ONLY
        if use_p300window is None
        else use_p300window
    )
    apply_baseline_correction = apply_baseline_correction if apply_baseline_correction is not None else config.APPLY_BASELINE_CORRECTION
    baseline_correction_mode = (
        config.BASELINE_CORRECTION_MODE
        if baseline_correction_mode is None
        else baseline_correction_mode
    )
    use_win_size = (
        config.USE_WIN_SIZE if use_win_size is None else use_win_size
    )
    window_size = (
        config.WINDOW_SIZE if window_size is None else window_size
    )
    window_overlap = (
        config.WINDOW_OVERLAP
        if window_overlap is None
        else window_overlap
    )
    semilla = semilla if semilla is not None else config.RANDOM_STATE
    print("\n" + "="*100)
    print("ENTRENAMIENTO JERÁRQUICO CON PCA: COLOR → SUPER-GRUPO → COMANDO FINO")
    print("POR USUARIO ")
    print("="*100)
    
    # Cargar y preparar datos
    print("\n1) Cargando dataset...")
    report_progress(progress_callback, "Cargando el dataset de características...")
    df = pd.read_csv(FEATURES_CSV)
    df = normalize_string_columns(df, ["usuario", "tpComando", "letra", "label", "color"])
    validate_color_labels(df)
    meta_cols = ["usuario", "tpComando", "letra", "trial", "label", "color"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    df[feature_cols] = log_transform_power_columns(df[feature_cols], feature_cols)
    print(f"   ✓ Dataset cargado: {df.shape[0]} trials, {len(feature_cols)} features")
    
    usuarios = sorted(df["usuario"].unique())
    print(f"   ✓ Usuarios detectados: {usuarios}\n")
    
    resumen_global = []
    
    # Entrenar un modelo POR USUARIO
    for usuario in usuarios:
        print("\n" + "="*100)
        print(f"USUARIO: {usuario}")
        print("="*100)
        
        df_usuario = df[df["usuario"] == usuario].reset_index(drop=True)
        print(f"Trials para {usuario}: {len(df_usuario)}")
        
        # Paso 1-4: Evaluación exhaustiva (solo para este usuario)
        print(f"\n2) Evaluando TODAS las combinaciones para {usuario}...")
        report_progress(
            progress_callback,
            f"Evaluando combinaciones de modelos para {usuario}...",
        )
        ini = datetime.now()  
        print("Inicio de evaluacion exhaustiva", ini)
        results_df, best_per_group = evaluate_all_hierarchical(
            df_usuario,
            verbose=verbose,
            seed=semilla,
            progress_callback=progress_callback,
        )
        fin = datetime.now()
        print("Fin de evaluacion exhaustiva", fin)
        print("Tiempo de evaluacion exhaustiva", fin - ini)
        
        usuario_dir = os.path.join(output_dir, usuario)
        os.makedirs(usuario_dir, exist_ok=True)
        
        out_csv = os.path.join(usuario_dir, "evaluacion_jerarquica_completa.csv")
        results_df.to_csv(out_csv, index=False)
        print(f"   ✓ Tabla guardada en: {out_csv}")
        report_progress(
            progress_callback,
            "Evaluación completa. Guardando matrices de confusión...",
        )

        usuario_figures_dir = os.path.join(FIGURES_DIR, usuario)
        save_confusion_matrices_per_user(usuario, best_per_group, usuario_figures_dir)
        
        # Paso 5: Entrenar modelos finales para este usuario
        print(f"\n3) Entrenando modelos finales por color para {usuario}...")
        report_progress(
            progress_callback,
            f"Ajustando modelos finales para {usuario}...",
        )
        fit_cache = {}  # scaler/mRMR/PCA/clasificadores ya ajustados, compartidos
        final_bundles = train_final_models(
            df_usuario, best_per_group, progress_callback=progress_callback,
            fit_cache=fit_cache,
        )

        pca_components_by_group = {
            "color": final_bundles["color"]["pca_components"],
        }
        for color, hierarchy in final_bundles["por_color"].items():
            pca_components_by_group[f"super_clase_{color}"] = (
                hierarchy["super_clase"].get("pca_components")
            )
            for group, model in hierarchy["por_grupo"].items():
                pca_components_by_group[f"{color}_{group}"] = model.get(
                    "pca_components"
                )

        print(f"\n   GANADOR POR CADA GRUPO ({usuario}):")
        print("   " + "-" * 150)
        print(
            f"   {'grupo':20s} | {'feature_set':24s} | {'clf':22s} | "
            f"{'n_features':10s} | {'k_best':7s} | {'n_PCA':5s} | "
            f"{'Acc':7s} | {'f1_cv':7s} | {'Kappa':7s}"
        )
        print("   " + "-" * 150)
        for grupo, info in best_per_group.items():
            if info.get("fixed_label") is not None:
                print(f"   {grupo:20s} | salida fija={ascii(info['fixed_label'])}")
                continue
            print(
                f"   {grupo:20s} | {info['feature_set']:24s} | "
                f"{info['clasificador']:22s} | {len(info['cols']):10d} | "
                f"{info['k_best']:7d} | "
                f"{pca_components_by_group[grupo]:5d} | "
                f"{info['accuracy_mean']:.3f} | {info['f1_macro']:.3f} | "
                f"{info['cohen_kappa']:.3f}"
            )

        mrmr_report_path = os.path.join(usuario_dir, "reporte_mrmr.txt")
        write_mrmr_report(usuario, final_bundles, mrmr_report_path)
        print(f"   ✓ Reporte de variables mRMR guardado en: {mrmr_report_path}")

        top_models_by_category = train_top_models_by_category(
            df_usuario,
            results_df,
            seed=semilla,
            progress_callback=progress_callback,
            fit_cache=fit_cache,
        )
        
        usuario_models_dir = os.path.join(MODELS_DIR, usuario)
        os.makedirs(usuario_models_dir, exist_ok=True)
        
        hierarchy_bundle = {
            "usuario": usuario,
            "color": final_bundles["color"],
            "por_color": final_bundles["por_color"],
            "channel_names": channels,
            "fs": fs,
            "use_p300_window_only": use_p300window,
            "p300_window_s": config.P300_WINDOW_S,
            "apply_baseline_correction": apply_baseline_correction,
            "baseline_correction_mode": baseline_correction_mode,
            "baseline_window_s": config.BASELINE_WINDOW_S,
            "use_win_size": use_win_size,
            "window_size": window_size,
            "window_overlap": window_overlap,
            "max_recordings_per_class": max_recordings_per_class,
            "log_transform_power": True,
            "use_flash_segmentation": True,
            "n_flashes": 2,
            "min_group_confidence": 0.0,
        }
        
        out_bundle = os.path.join(usuario_models_dir, "hierarchical_bundle_optimizado.joblib")
        report_progress(progress_callback, "Guardando el modelo jerárquico...")
        joblib.dump(hierarchy_bundle, out_bundle)
        print(f"   ✓ Bundle guardado en: {out_bundle}")

        cascade_metadata = {
            key: value for key, value in hierarchy_bundle.items()
            if key not in ("color", "por_color")
        }
        top_cascades_by_category = build_top_hierarchical_bundles(
            top_models_by_category, cascade_metadata
        )
        cascades_dir = os.path.join(usuario_models_dir, "top_cascadas")
        os.makedirs(cascades_dir, exist_ok=True)
        for category, category_bundles in top_cascades_by_category.items():
            category_dir = (
                cascades_dir
                if category == "completas"
                else os.path.join(cascades_dir, category)
            )
            os.makedirs(category_dir, exist_ok=True)
            for rank, cascade_bundle in enumerate(category_bundles, 1):
                filename = (
                    f"hierarchical_bundle_optimizado_top_{rank}.joblib"
                    if category == "completas"
                    else f"hierarchical_bundle_{category}_top_{rank}.joblib"
                )
                cascade_path = os.path.join(category_dir, filename)
                joblib.dump(cascade_bundle, cascade_path)
                print(
                    f"   ✓ Cascada {category} top {rank} guardada: "
                    f"{cascade_path}"
                )

        top_models_dir = save_top_model_artifacts(
            usuario_models_dir,
            top_models_by_category,
            progress_callback=progress_callback,
        )
        print(f"   ✓ Modelos individuales y sus capas guardados en: {top_models_dir}")
        for category, models in top_models_by_category.items():
            if not category.startswith("_cascada_"):
                print(f"      {category}: {len(models)} modelos")

        best_row = results_df.iloc[0]
        resumen_global.append({
            "usuario": usuario,
            "n_trials": len(df_usuario),
            "mejor_nivel": best_row["nivel"],
            "mejor_grupo": best_row["grupo"],
            "mejor_feature_set": best_row["feature_set"],
            "mejor_clasificador": best_row["clasificador"],
            "accuracy_mean": float(best_row["accuracy_mean"]),
            "f1_macro_mean": float(best_row["f1_macro_mean"]),
            "cohen_kappa": float(best_row["cohen_kappa"]),
        })
    
    print("\n" + "="*100)
    print("RESUMEN FINAL: MEJOR COMBINACIÓN POR USUARIO")
    print("="*100)
    resumen_df = pd.DataFrame(resumen_global)
    print(resumen_df.to_string(index=False))
    
    resumen_path = os.path.join(config.OUTPUT_DIR, "resumen_entrenamiento_por_usuario.csv")
    resumen_df.to_csv(resumen_path, index=False)
    print(f"\n✓ Resumen guardado en: {resumen_path}")
    
    print("\n" + "="*100)
    print("ENTRENAMIENTO COMPLETADO PARA TODOS LOS USUARIOS")
    print("="*100)
    report_progress(progress_callback, "Entrenamiento completado.")


if __name__ == "__main__":
    train_optimized_hierarchical_PCA(  
        output_dir=config.OUTPUT_DIR,
            channels=config.CHANNEL_NAMES,
            fs=config.FS,
            use_p300window=config.USE_P300_WINDOW_ONLY,
            apply_baseline_correction=config.APPLY_BASELINE_CORRECTION,
            use_win_size=config.USE_WIN_SIZE,
            window_size=config.WINDOW_SIZE,
            window_overlap=config.WINDOW_OVERLAP,
            max_recordings_per_class=config.MAX_RECORDINGS_PER_CLASS,
            verbose=False,
            semilla=config.RANDOM_STATE,
            baseline_correction_mode=config.BASELINE_CORRECTION_MODE,
    )