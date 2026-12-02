"""
AGENTICAI-FS — SEMANA 5: PREPROCESAMIENTO, LIMPIEZA Y FILTRADO MATRICIAL
========================================================================
Script con auditoría explícita y trazable de eliminación de datos transcriptómicos (CuMiDa / GEO).
Genera:
  - data_processed/M_expr.csv (Matriz de expresión filtrada con variable target limpia)
  - data_processed/M_corr.npy (Matriz de correlación de Pearson precomputada)
"""

import os
import sys
import logging
from typing import Tuple
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("Preprocesamiento-Semana5")


def preprocesar_y_limpiar_dataset(
    ruta_dataset_crudo: str,
    directorio_salida: str = "data_processed",
    nombre_base: str = "M_expr",
    alpha_mw: float = 0.05,
    max_genes_mw: int = 5000,
    usar_filtro_rf: bool = False,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Carga un dataset crudo, ejecuta la limpieza básica y aplica la Etapa 1 de filtrado
    (Mann-Whitney + filtro de impureza Random Forest opcional) con auditoría trazable.
    """
    logger.info(f"==> Iniciando carga del dataset crudo: {ruta_dataset_crudo}")
    if not os.path.exists(ruta_dataset_crudo):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_dataset_crudo}")

    df_crudo = pd.read_csv(ruta_dataset_crudo)
    n_muestras_ini, n_cols_ini = df_crudo.shape
    logger.info(f"[Estado Inicial] Muestras (filas): {n_muestras_ini} | Columnas totales: {n_cols_ini}")

    # --------------------------------------------------------------------------
    # PASO 1: DETECCIÓN Y EXCLUSIÓN DE METADATOS
    # --------------------------------------------------------------------------
    logger.info("--- PASO 1: Identificación y Aislamiento de Metadatos ---")
    posibles_targets = ["type", "class", "diagnosis", "target", "clase", "estado"]
    col_target = next((c for c in df_crudo.columns if c.lower().strip() in posibles_targets), None)

    if not col_target:
        raise ValueError(f"No se identificó la columna objetivo de diagnóstico en: {posibles_targets}")

    posibles_muestras = ["samples", "sample", "sample_id", "id", "geo_accession", "unnamed: 0"]
    cols_metadatos = [c for c in df_crudo.columns if c.lower().strip() in posibles_muestras]

    if cols_metadatos:
        logger.info(f"[Eliminación Metadatos] Columnas eliminadas ({len(cols_metadatos)}): {cols_metadatos}")
        df_sin_meta = df_crudo.drop(columns=cols_metadatos)
    else:
        df_sin_meta = df_crudo.copy()

    # --------------------------------------------------------------------------
    # PASO 2: SEPARACIÓN DE X (GENES) E y (DIAGNÓSTICO)
    # --------------------------------------------------------------------------
    logger.info("--- PASO 2: Separación de Variables y Filtro No Numérico ---")
    y_raw = df_sin_meta[col_target]
    X_raw = df_sin_meta.drop(columns=[col_target]).select_dtypes(include=[np.number])

    n_genes_ini = X_raw.shape[1]
    cols_no_num = set(df_sin_meta.columns) - set(X_raw.columns) - {col_target}
    if cols_no_num:
        logger.info(f"[Eliminación No Numéricos] Descartadas ({len(cols_no_num)}): {list(cols_no_num)[:5]}...")

    clases_unicas = y_raw.unique()
    logger.info(f"Clases detectadas en '{col_target}': {clases_unicas}")
    if len(clases_unicas) != 2:
        raise ValueError(f"Se esperaba clasificación binaria para Mann-Whitney, pero se encontraron {len(clases_unicas)} clases.")

    mapeo_clases = {clases_unicas[0]: 0, clases_unicas[1]: 1}
    y = y_raw.map(mapeo_clases).reset_index(drop=True)
    X_raw = X_raw.reset_index(drop=True)
    logger.info(f"Codificación binaria aplicada: {mapeo_clases}")

    # --------------------------------------------------------------------------
    # PASO 3: ELIMINACIÓN EXPLÍCITA DE VALORES NULOS (NaN)
    # --------------------------------------------------------------------------
    logger.info("--- PASO 3: Auditoría y Eliminación de Valores Nulos (NaN) ---")
    nulos_por_muestra = X_raw.isna().sum(axis=1)
    filas_con_nulos = int((nulos_por_muestra > 0).sum())
    if filas_con_nulos > 0:
        logger.warning(f"[Eliminación Muestras] Se descartan {filas_con_nulos} filas con NaN.")
        mascara_validas = nulos_por_muestra == 0
        X_sin_nan = X_raw.loc[mascara_validas].reset_index(drop=True)
        y = y.loc[mascara_validas].reset_index(drop=True)
    else:
        logger.info("[Valores Nulos] No se detectaron filas con NaN.")
        X_sin_nan = X_raw

    cols_con_nan = X_sin_nan.columns[X_sin_nan.isna().any()].tolist()
    if cols_con_nan:
        logger.warning(f"[Eliminación Genes NaN] Descartados {len(cols_con_nan)} genes por contener NaN.")
        X_sin_nan = X_sin_nan.drop(columns=cols_con_nan)

    # --------------------------------------------------------------------------
    # PASO 4: ELIMINACIÓN DE GENES CON VARIANZA CERO
    # --------------------------------------------------------------------------
    logger.info("--- PASO 4: Eliminación de Genes con Varianza Nula (Invariables) ---")
    varianzas = X_sin_nan.var(axis=0)
    genes_var_cero = varianzas[varianzas == 0].index.tolist()
    if genes_var_cero:
        logger.info(f"[Eliminación Varianza Cero] Descartados {len(genes_var_cero)} genes constantes.")
        X_limpio = X_sin_nan.drop(columns=genes_var_cero)
    else:
        logger.info("[Varianza Cero] Todos los genes presentan variabilidad.")
        X_limpio = X_sin_nan

    # --------------------------------------------------------------------------
    # PASO 5: FILTRO DE SIGNIFICANCIA ESTADÍSTICA (MANN-WHITNEY U)
    # --------------------------------------------------------------------------
    logger.info(f"--- PASO 5: Filtro de Significancia Mann-Whitney (alpha={alpha_mw}, tope={max_genes_mw}) ---")
    grupo_0 = X_limpio.loc[y == 0]
    grupo_1 = X_limpio.loc[y == 1]

    p_values = {}
    for gen in X_limpio.columns:
        _, p_val = mannwhitneyu(grupo_0[gen], grupo_1[gen], alternative="two-sided")
        p_values[gen] = p_val

    s_pvals = pd.Series(p_values).sort_values(ascending=True)
    genes_sig = s_pvals[s_pvals < alpha_mw]
    n_descartados_pvalor = len(s_pvals) - len(genes_sig)

    logger.info(f"[Mann-Whitney] Descartados por p-value >= {alpha_mw}: {n_descartados_pvalor} genes.")

    if max_genes_mw is not None and len(genes_sig) > max_genes_mw:
        n_descartados_tope = len(genes_sig) - max_genes_mw
        genes_mw = genes_sig.iloc[:max_genes_mw].index.tolist()
        logger.info(f"[Mann-Whitney] Recorte por tope máximo ({max_genes_mw}): descartados {n_descartados_tope} genes adicionales.")
    else:
        n_descartados_tope = 0
        genes_mw = genes_sig.index.tolist()

    X_filtrado = X_limpio[genes_mw]
    logger.info(f"[Mann-Whitney] Genes conservados tras significancia: {X_filtrado.shape[1]}")

    # --------------------------------------------------------------------------
    # PASO 6 (OPCIONAL): FILTRO DE IMPUREZA (RANDOM FOREST)
    # --------------------------------------------------------------------------
    n_descartados_rf = 0
    if usar_filtro_rf:
        logger.info("--- PASO 6: Filtro de Impureza Random Forest (5-fold CV x 5 repeticiones) ---")
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=random_state)
        importancias = np.zeros(X_filtrado.shape[1], dtype=np.float64)

        X_vals = X_filtrado.to_numpy()
        y_vals = y.to_numpy()

        for train_idx, _ in rskf.split(X_vals, y_vals):
            rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
            rf.fit(X_vals[train_idx], y_vals[train_idx])
            importancias += rf.feature_importances_

        importancias /= rskf.get_n_splits()
        mascara_rf = importancias > 0
        n_descartados_rf = int((~mascara_rf).sum())
        X_filtrado = X_filtrado.loc[:, mascara_rf]
        logger.info(f"[Random Forest] Descartados por impureza == 0: {n_descartados_rf} genes.")
        logger.info(f"[Random Forest] Genes conservados tras impureza: {X_filtrado.shape[1]}")

    # --------------------------------------------------------------------------
    # RESUMEN DE AUDITORÍA
    # --------------------------------------------------------------------------
    n_muestras_fin, n_genes_fin = X_filtrado.shape
    logger.info("============================================================")
    logger.info("[RESUMEN AUDITORÍA DE ELIMINACIÓN]")
    logger.info(f"  • Muestras conservadas:        {n_muestras_fin} de {n_muestras_ini}")
    logger.info(f"  • Metadatos eliminados:        {len(cols_metadatos)} ({cols_metadatos})")
    logger.info(f"  • Genes iniciales (numéricos): {n_genes_ini}")
    logger.info(f"  • Descartados por NaN:         {len(cols_con_nan)}")
    logger.info(f"  • Descartados por var == 0:    {len(genes_var_cero)}")
    logger.info(f"  • Descartados por Mann-Whitney:{n_descartados_pvalor + n_descartados_tope}")
    if usar_filtro_rf:
        logger.info(f"  • Descartados por RF (imp==0): {n_descartados_rf}")
    logger.info(f"  • Genes finales conservados:   {n_genes_fin}")
    logger.info(f"  • Total genes descartados:     {n_genes_ini - n_genes_fin}")
    logger.info("============================================================")

    # --------------------------------------------------------------------------
    # PASO 7: EXPORTACIÓN DE MATRIZ DE EXPRESIÓN Y MATRIZ DE CORRELACIÓN
    # --------------------------------------------------------------------------
    os.makedirs(directorio_salida, exist_ok=True)
    ruta_m_expr = os.path.join(directorio_salida, f"{nombre_base}.csv")

    df_final = X_filtrado.copy()
    df_final["class"] = y.values
    df_final.to_csv(ruta_m_expr, index=False)
    logger.info(f"Matriz limpia de expresión guardada en: {ruta_m_expr}")

    logger.info("==> Calculando matriz de correlación de Pearson (M_corr)...")
    M_corr = X_filtrado.corr(method="pearson").abs().astype("float32").to_numpy()

    ruta_m_corr = os.path.join(directorio_salida, "M_corr.npy")
    np.save(ruta_m_corr, M_corr)
    logger.info(f"Matriz M_corr guardada en: {ruta_m_corr} (Dimensiones: {M_corr.shape})")

    return df_final, M_corr


if __name__ == "__main__":
    DATASET_PATH = "/home/linuxvixo/Escritorio/datasets/Prostate_GSE6919_U95B.csv"
    if len(sys.argv) > 1:
        DATASET_PATH = sys.argv[1]

    # Ajusta alpha_mw=0.01 si sigues el criterio de 99% de Cubillos-Chaparro et al.,
    # o alpha_mw=0.05 y usar_filtro_rf=True si sigues Landero-Sepúlveda et al.
    preprocesar_y_limpiar_dataset(
        DATASET_PATH,
        alpha_mw=0.05,
        max_genes_mw=5000,
        usar_filtro_rf=False,
    )
