# -*- coding: utf-8 -*-
"""
Recorre la estructura:
    {BASE_DIR}/{usuario}/{tpComando}/{usuario}_{letra}_{trial}.csv
extrae caracteristicas por ventana con EEGFeatureExtractor y arma un
DataFrame final con una fila por muestra (label = letra/simbolo/numero).
"""

from sklearn import feature_selection
from sklearn import feature_selection
from pandas.core import window
import os
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if not __package__:
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

import models.newTraining.config as config
from models.newTraining.eeg_features import (
    EEGFeatureExtractor, 
    apply_baseline_correction,
    apply_notch_filter,
    apply_bandpass_filter,
    apply_zscore_normalization,
)

GREEN_COMMANDS = [
    "A", "C", "F", "R", "V", "I", "M", "J", "L", "Q", "U", "B", "X",
    "4", "0", "2", "8", "W", "6", "⟵",
]
BLUE_COMMANDS = [
    "S", "G", "E", "T", "Z", "N", "Y", "O", "P", "Ñ", "D", "H", "1",
    "7", "K", "5", "───", "3", "9", "↩",
]
COLOR_BY_COMMAND = {
    **{command: "Green" for command in GREEN_COMMANDS},
    **{command: "Blue" for command in BLUE_COMMANDS},
}
CONTROL_COMMANDS = set(config.LETRAS_CONTROLS)
COMMANDS_BY_TYPE = {
    "Letters": tuple(
        command
        for command in COLOR_BY_COMMAND
        if not command.isdigit() and command not in CONTROL_COMMANDS
    ),
    "Numbers": tuple(
        command for command in COLOR_BY_COMMAND if command.isdigit()
    ),
    "Controls": tuple(config.LETRAS_CONTROLS),
}


def _parse_filename(fname, usuario):
    """
    Extrae (letra, trial) del nombre de archivo:
    {usuario}_{letra}_{trial}.csv
    La letra puede contener guiones/simbolos unicode (ej. '───', '↩', '⟵'),
    por eso se usa rsplit para separar el trial (ultimo token numerico).
    """
    stem = os.path.splitext(os.path.basename(fname))[0]
    prefix = f"{usuario}_"
    if not stem.startswith(prefix):
        return None, None
    resto = stem[len(prefix):]
    if "_" not in resto:
        return None, None
    letra, trial = resto.rsplit("_", 1)
    return letra, trial


def _load_signal_csv(path, channel_names):
    """
    Carga un CSV de una grabacion y devuelve un array (n_channels, n_samples).
    Asume que el CSV tiene columnas con los nombres de canal (CHANNEL_NAMES).
    Si el CSV no tiene encabezado, ajusta este metodo para usar posiciones fijas.
    """
    df = pd.read_csv(path)

    # Caso 1: el CSV trae columnas con los nombres de canal esperados
    cols_presentes = [c for c in channel_names if c in df.columns]
    if len(cols_presentes) == len(channel_names):
        signals = df[channel_names].to_numpy().T  # (n_channels, n_samples)
        return signals

    # Caso 2: no hay encabezado util -> asumir que las primeras N columnas
    # son los canales en el mismo orden que channel_names
    if df.shape[1] >= len(channel_names):
        signals = df.iloc[:, :len(channel_names)].to_numpy().T
        return signals

    raise ValueError(f"No se pudo interpretar el CSV {path}: "
                      f"se esperaban {len(channel_names)} canales.")


def _crop_p300_window(signals, fs):
    """Recorta la señal a la ventana P300 (0.5 - 1.2s) si esta activado en config."""
    start = int(config.P300_WINDOW_S[0] * fs)
    end = int(config.P300_WINDOW_S[1] * fs)
    end = min(end, signals.shape[1])
    if start >= end:
        return signals
    return signals[:, start:end]


def build_dataset(base_dir=None, usuarios=None, tp_comandos=None, verbose=True,
                  FS=None,channel_names=None,apply_baseline=None,use_p300_window_only=None,
                  use_win_size=None,window_size=None,window_overlap=None,
                  max_recordings_per_class=None,
                  baseline_correction_mode=None):
    """
    Recorre todos los usuarios/tpComando/archivos y construye un DataFrame
    con una fila por ventana extraida: columnas de caracteristicas + metadatos
    (usuario, tpComando, letra, trial, label).
    El limite cuenta archivos fuente validos por clase. Despues de extraer las
    ventanas, balancea la cantidad de muestras de cada clase al maximo comun.
    """
    base_dir = base_dir or config.BASE_DIR
    usuarios = usuarios or config.USUARIOS
    tp_comandos = tp_comandos or config.TP_COMANDOS
    if max_recordings_per_class is None:
        max_recordings_per_class = config.MAX_RECORDINGS_PER_CLASS
    fs = FS or config.FS
    channel_names = channel_names or config.CHANNEL_NAMES
    apply_baseline = (
        config.APPLY_BASELINE_CORRECTION
        if apply_baseline is None
        else apply_baseline
    )
    baseline_correction_mode = (
        config.BASELINE_CORRECTION_MODE
        if baseline_correction_mode is None
        else baseline_correction_mode
    )
    if baseline_correction_mode not in {"shared_mean", "per_channel"}:
        raise ValueError(
            "baseline_correction_mode debe ser 'shared_mean' o 'per_channel'."
        )
    use_p300_window_only = (
        config.USE_P300_WINDOW_ONLY
        if use_p300_window_only is None
        else use_p300_window_only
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

    if max_recordings_per_class is not None and max_recordings_per_class < 1:
        raise ValueError("max_recordings_per_class debe ser positivo.")
    if not 0 <= window_overlap < 1:
        raise ValueError("window_overlap debe estar entre 0 (incluido) y 1.")

    extractor = EEGFeatureExtractor(fs=fs)
    rows = []
    sample_indices = {}
    n_ok, n_fail = 0, 0
    print("Cargando datos de:", base_dir)
    
    for usuario in usuarios:
        for tp in tp_comandos:
            carpeta = os.path.join(base_dir, usuario, tp)
            archivos = sorted(glob.glob(os.path.join(carpeta, f"{usuario}_*.csv")))
            if not archivos and verbose:
                print(f"[AVISO] Sin archivos en: {carpeta}")
            grabaciones_procesadas = {
                (usuario, tp, letra): 0
                for letra in COMMANDS_BY_TYPE.get(tp, ())
            }
            
            for path in archivos:
                letra, trial = _parse_filename(path, usuario)
                if letra is None:
                    if verbose:
                        print(f"[AVISO] No se pudo parsear el nombre: {ascii(path)}")
                    continue
                else:
                    if letra not in COLOR_BY_COMMAND:
                        raise ValueError(
                            f"El comando {letra!r} no tiene clasificacion de color. "
                            "Actualiza GREEN_COMMANDS o BLUE_COMMANDS."
                        )
                    color = COLOR_BY_COMMAND[letra] 
                    clase_usuario = (usuario, tp, letra)
                    grabaciones_procesadas.setdefault(clase_usuario, 0)
                    if (
                        max_recordings_per_class is not None
                        and grabaciones_procesadas[clase_usuario]
                        >= max_recordings_per_class
                    ):
                        continue
                try:
                    signals = _load_signal_csv(path, channel_names)

                    # --- PREPROCESAMIENTO ---
                    # 0) Filtro Notch (60 Hz)
                    signals = apply_notch_filter(signals, fs, notch_freq=60.0)
                    # 1) Filtro Paso de Banda (0.5 a 40 Hz)
                    signals = apply_bandpass_filter(signals, fs, lowcut=0.5, highcut=40.0)

                    # 2) Correccion de linea base (usando el pre-estimulo 0.0-0.5s)
                    if apply_baseline:
                        signals = apply_baseline_correction(
                            signals,
                            fs,
                            config.BASELINE_WINDOW_S,
                            mode=baseline_correction_mode,
                        )
                    # 3) Deteccion y Descarte de picos (>150uV) Parpadeo
                    pico_maximo = np.max(np.abs(signals))
                    if pico_maximo > 150.0:
                        print(
                            f"Bloque descartado por Pico: {pico_maximo:.2f} uV "
                            f"en archivo: {ascii(path)}"
                        )
                        n_fail += 1
                        continue
                    
                    # 4) Normalizacion y Escalamiento (Z-score)
                    signals = apply_zscore_normalization(signals)
                    # ---------------------------------
                    # 5) Recorte opcional a la ventana P300 (0.5-1.2s)
                    if use_p300_window_only:
                        signals = _crop_p300_window(signals, fs)
                    n_samples = signals.shape[1]

                    # Un solo "window" = el trial (o el recorte P300) completo
                    if use_win_size:
                        current_window_size = min(window_size, n_samples)
                        current_overlap = window_overlap
                    else:
                        current_window_size = n_samples
                        current_overlap = 0.0
                    feat_df = extractor.extract_features(
                        signals,
                        channel_names=channel_names,
                        available_channel_names=channel_names,
                        window_size=current_window_size,
                        overlap=current_overlap,
                    )

                    # B) NUEVO: Extracción automática de ERP usando TU método
                    # Detectamos dinámicamente si la señal ya viene recortada a la ventana P300
                    if use_p300_window_only:
                        # Si ya está recortada de 0.5 a 1.2s, buscamos en el rango completo disponible
                        t_start, t_end = 0.0, float(signals.shape[1] / fs)
                    else:
                        # Si es la época completa de 2.0s, delimitamos la ventana normal
                        t_start, t_end = 0.5, 1.2

                    erp_df = extractor.extract_erp_features(
                        signals,
                        channel_names=channel_names,
                        available_channel_names=channel_names,
                        t_pre_stim=0.5,
                        t_p300_start=t_start,
                        t_p300_end=t_end,
                        baseline_correction_mode=baseline_correction_mode,
                    )
                    erp_row = erp_df.iloc[0].to_dict()
                    
                    # Ajuste adaptativo de latencia si la ventana ya estaba recortada
                    if use_p300_window_only:
                        for k in list(erp_row.keys()):
                            if k.endswith('_latency_ms'):
                                # Compensamos sumando los 500ms del pre-estímulo original
                                erp_row[k] = erp_row[k] + 500.0

                    if feat_df.shape[0] > 1:
                        feature_rows = (
                            row.to_dict() for _, row in feat_df.iterrows()
                        )
                    else:
                        feature_rows = iter(
                            [feat_df.mean(axis=0, numeric_only=True).to_dict()]
                        )

                    class_key = (usuario, tp, letra)
                    sample_index = sample_indices.get(class_key, 0)
                    for feat_row in feature_rows:
                        feat_row.update(erp_row)
                        feat_row["usuario"] = usuario
                        feat_row["tpComando"] = tp
                        feat_row["letra"] = letra
                        feat_row["trial"] = sample_index
                        feat_row["label"] = letra
                        feat_row["color"] = color
                        rows.append(feat_row)
                        sample_index += 1
                    sample_indices[class_key] = sample_index
                        
                    n_ok += 1
                    grabaciones_procesadas[clase_usuario] += 1
                except Exception as e:
                    n_fail += 1
                    if verbose:
                        print(f"[ERROR] {ascii(path)}: {ascii(str(e))}")

    if verbose:
        print(f"\nArchivos procesados OK: {n_ok} | fallidos: {n_fail}")

    if not rows:
        raise RuntimeError(
            "No se extrajo ninguna muestra. Revisa config.BASE_DIR, config.USUARIOS "
            "y la estructura de carpetas."
        )

    df = pd.DataFrame(rows)
    meta_cols = ["usuario", "tpComando", "letra", "trial", "label", "color"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    balanced_indices = []
    for usuario in usuarios:
        class_counts = {}
        for tp in tp_comandos:
            for command in COMMANDS_BY_TYPE.get(tp, ()):
                class_mask = (
                    (df["usuario"] == usuario)
                    & (df["tpComando"] == tp)
                    & (df["label"] == command)
                )
                class_counts[(tp, command)] = (
                    class_mask,
                    int(class_mask.sum()),
                )

        missing = [
            (tp, command)
            for (tp, command), (_, count) in class_counts.items()
            if count == 0
        ]
        if missing:
            details = "\n".join(
                f"{tp} / {command}: {count} muestras válidas"
                for (tp, command), (_, count) in class_counts.items()
            )
            raise ValueError(
                f"No se puede balancear {usuario}: faltan muestras "
                f"válidas para {missing}.\n{details}"
            )

        if not class_counts:
            continue
        available_counts = [
            count for _, count in class_counts.values()
        ]
        target_count = min(available_counts)
        if verbose:
            limit_text = (
                f", tope de archivos solicitado: {max_recordings_per_class}"
                if max_recordings_per_class is not None
                else ""
            )
            print(
                f"[BALANCE] {usuario}: {target_count} muestras "
                f"por comando en todos los tipos "
                f"(disponibles: {min(available_counts)}-"
                f"{max(available_counts)}{limit_text})."
            )
        for class_mask, _ in class_counts.values():
            class_indices = df.index[class_mask]
            balanced_indices.extend(class_indices[:target_count])

    df = df.loc[sorted(balanced_indices)]

    df = df[meta_cols + feature_cols]
    return df


def average_repetitions(df, n_rep=3, seed=42):
    """
    Promedia grupos de `n_rep` trials de la MISMA clase (misma letra/numero/
    simbolo) para simular la acumulacion de varias repeticiones del mismo
    estimulo, tal como funcionan los speller P300 reales (nunca deciden con
    un solo flash: promedian N repeticiones para subir la relacion señal-ruido
    antes de clasificar).

    IMPORTANTE - implica un trade-off velocidad vs precision: se necesitan
    n_rep presentaciones del mismo estimulo antes de poder predecir un
    comando en tiempo real (en vez de 1). A cambio, la accuracy sube mucho
    (medido empiricamente: n_rep=1 -> ~0.30 acc, n_rep=3 -> ~0.41 acc,
    n_rep=5 -> ~0.41 acc con este dataset).

    df: DataFrame de caracteristicas (salida de build_dataset), debe tener
        columna 'label' y todas las columnas de caracteristicas numericas.
    n_rep: cuantos trials se promedian por grupo.
    Retorna: nuevo DataFrame, mismas columnas, con menos filas
             (aprox len(df) // n_rep).
    """
    rng = np.random.default_rng(seed)
    meta_cols = ["usuario", "tpComando", "letra", "trial", "label", "color"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    rows = []
    for label, group in df.groupby("label"):
        idxs = group.index.to_numpy().copy()
        rng.shuffle(idxs)
        n_groups = len(idxs) // n_rep
        for g in range(n_groups):
            sel = idxs[g * n_rep:(g + 1) * n_rep]
            chunk = df.loc[sel]
            avg_feats = chunk[feature_cols].mean(axis=0).to_dict()
            avg_feats["label"] = label
            avg_feats["letra"] = chunk["letra"].iloc[0]
            avg_feats["tpComando"] = chunk["tpComando"].iloc[0]
            avg_feats["usuario"] = chunk["usuario"].iloc[0]
            avg_feats["trial"] = f"avg_{g}"
            avg_feats["color"] = chunk["color"].iloc[0]
            rows.append(avg_feats)

    out = pd.DataFrame(rows)
    return out[meta_cols + feature_cols]


if __name__ == "__main__":
    dataset = build_dataset()
    dataset.to_csv(config.FEATURES_CSV, index=False)
    print(f"\nDataset guardado en: {config.FEATURES_CSV}")
    print(f"Shape: {dataset.shape}")
    print(f"Clases (labels) encontradas: {ascii(sorted(dataset['label'].unique()))}")
