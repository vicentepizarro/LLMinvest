"""
AGENTICAI-FS — SEMANA 6: HERRAMIENTAS BIOINFORMÁTICAS DINÁMICAS (SIN HARDCODEO)
==============================================================================
Módulo de integración con LangChain (@tool) y esquemas tipados de Pydantic.
Se adapta dinámicamente a las dimensiones, columnas de genes y muestras de CUALQUIER
dataset transcriptómico procesado.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from langchain_core.tools import tool
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("BioTools-Dynamic")

# ------------------------------------------------------------------------------
# FUNCIONES AUXILIARES DE CARGA DINÁMICA
# ------------------------------------------------------------------------------
def _cargar_datos_dinamicos(
    dataset_path: Optional[str],
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Carga dinámicamente X, y y los nombres de genes limpiando rutas y delimitadores."""
    # 1. Limpieza de comillas accidentales que pasa el LLM
    if dataset_path:
        dataset_path = dataset_path.strip("\"' ")

    # 2. Resolución de ruta (absoluta o fallback relativo)
    if dataset_path and os.path.exists(dataset_path):
        ruta_final = os.path.abspath(dataset_path)
    elif os.path.exists("data_processed/M_expr.csv"):
        ruta_final = os.path.abspath("data_processed/M_expr.csv")
    else:
        raise FileNotFoundError(
            f"No se encontró el dataset en '{dataset_path}' ni en "
            "'data_processed/M_expr.csv'. Ejecuta primero "
            "'preprocesamiento_datasemana5.py'."
        )

    logger.info(f"Cargando dataset desde: {ruta_final}")

    # 3. Lectura con detección automática de separador (, o \t o ;)
    df = pd.read_csv(ruta_final, sep=None, engine="python")

    # 4. Detección flexible de la columna de diagnóstico
    posibles_target = [
        c
        for c in df.columns
        if str(c).lower().strip() in ["class", "type", "diagnosis", "target"]
    ]

    if not posibles_target:
        raise ValueError(
            f"No se encontró columna diagnóstica ('class', 'type', 'diagnosis') en "
            f"{ruta_final}. Columnas presentes: {list(df.columns[:5])}..."
        )

    col_target = posibles_target[0]
    y = df[col_target]
    X = df.drop(columns=[col_target]).select_dtypes(include=[np.number])
    genes_reales = list(X.columns)

    return X, y, genes_reales

# ------------------------------------------------------------------------------
# 1. TOOL: FILTRADO ESTADÍSTICO DINÁMICO (Mann-Whitney + Impureza RF)
# ------------------------------------------------------------------------------
class StatisticalFilterInput(BaseModel):
    dataset_path: Optional[str] = Field(None, description="Ruta al archivo CSV de expresión génica limpio.")
    confidence_level: float = Field(0.99, description="Nivel de confianza para Mann-Whitney (ej. 0.99 para p < 0.01).")
    max_features: int = Field(1000, description="Número máximo de genes a retener tras el filtrado.")

@tool("run_statistical_filter", args_schema=StatisticalFilterInput)
def run_statistical_filter(
    dataset_path: Optional[str] = None,
    confidence_level: float = 0.99,
    max_features: int = 1000
) -> str:
    """
    Ejecuta el filtrado estadístico univariado (Mann-Whitney) y multivariado (Random Forest)
    de forma dinámica sobre los datos reales del dataset proporcionado.
    """
    try:
        X, y, genes_reales = _cargar_datos_dinamicos(dataset_path)
        p_corte = round(1.0 - confidence_level, 4)
        
        # Etapa 1: Mann-Whitney U gen por gen
        clases = y.unique()
        if len(clases) != 2:
            return json.dumps({"error": "El dataset debe contener exactamente 2 clases para Mann-Whitney."})

        grupo_0 = X[y == clases[0]]
        grupo_1 = X[y == clases[1]]

        genes_significativos = []
        p_values = {}
        for gen in genes_reales:
            stat, p_val = mannwhitneyu(grupo_0[gen], grupo_1[gen], alternative='two-sided')
            if p_val < p_corte:
                genes_significativos.append(gen)
                p_values[gen] = float(p_val)

        if not genes_significativos:
            genes_significativos = genes_reales[:max_features]

        # Etapa 2: Impureza de Gini con Random Forest sobre los genes significativos
        X_sub = X[genes_significativos]
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(X_sub, y)
        importancias = rf.feature_importances_

        # Ordenar genes por importancia de mayor a menor
        indices_ordenados = np.argsort(importancias)[::-1]
        genes_filtrados_final = [genes_significativos[i] for i in indices_ordenados if importancias[i] > 0][:max_features]

        resultado = {
            "status": "success",
            "dataset_utilizado": dataset_path or "data_processed/M_expr.csv",
            "total_muestras_reales": int(X.shape[0]),
            "genes_iniciales_reales": int(len(genes_reales)),
            "genes_significativos_mann_whitney": int(len(genes_significativos)),
            "genes_retenidos_finales": int(len(genes_filtrados_final)),
            "biomarcadores_top_seleccionados": genes_filtrados_final[:10]
        }
        return json.dumps(resultado, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.error(f"Error en run_statistical_filter: {e}")
        return json.dumps({"status": "error", "mensaje": str(e)})

# ------------------------------------------------------------------------------
# 2. TOOL: SIMLS MONO-OBJETIVO DINÁMICO (GA / SA / VNS)
# ------------------------------------------------------------------------------
def _obtener_matriz_correlacion(
    X_df: pd.DataFrame,
    ruta_dataset: Optional[str]
) -> np.ndarray:
    """Carga M_corr.npy si coincide en dimensiones o calcula |corr| al vuelo."""
    n_genes = X_df.shape[1]
    candidatos_corr = []

    if ruta_dataset:
        dir_dataset = os.path.dirname(os.path.abspath(ruta_dataset.strip("\"' ")))
        candidatos_corr.append(os.path.join(dir_dataset, "M_corr.npy"))

    candidatos_corr.append(os.path.abspath("data_processed/M_corr.npy"))

    for ruta_corr in candidatos_corr:
        if os.path.exists(ruta_corr):
            try:
                m_corr = np.load(ruta_corr)
                if m_corr.shape == (n_genes, n_genes):
                    m_corr = np.abs(m_corr).astype(np.float64)
                    np.fill_diagonal(m_corr, 0.0)
                    return np.nan_to_num(m_corr, nan=0.0)
            except Exception as exc:
                logger.warning(f"No se pudo reutilizar '{ruta_corr}': {exc}")

    m_corr = np.abs(np.corrcoef(X_df.to_numpy(dtype=np.float64), rowvar=False))
    np.fill_diagonal(m_corr, 0.0)
    return np.nan_to_num(m_corr, nan=0.0)


def _evaluar_subconjunto(
    X_np: np.ndarray,
    y_np: np.ndarray,
    mascara: np.ndarray,
    seed: int = 42
) -> Tuple[float, float]:
    """Devuelve (media_roc_auc, std_roc_auc) mediante validación cruzada estratificada."""
    idx = np.flatnonzero(mascara)
    if len(idx) == 0:
        return 0.0, 0.0

    n_splits = min(5, int(np.bincount(y_np.astype(int)).min()))
    if n_splits < 2:
        return 0.5, 0.0

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    scores = cross_val_score(clf, X_np[:, idx], y_np, cv=cv, scoring="roc_auc")
    return float(np.mean(scores)), float(np.std(scores))


def _simls_busqueda_local(
    mascara_inicial: np.ndarray,
    fitness_inicial: float,
    X_np: np.ndarray,
    y_np: np.ndarray,
    m_corr: np.ndarray,
    umbral_corr: float,
    n_neigh: int,
    max_evals: int,
    eval_count: int,
    rng: np.random.Generator,
    eval_seed: int
) -> Tuple[np.ndarray, float, int]:
    """Búsqueda local simLS por primera mejora sustituyendo genes correlacionados."""
    mejor_mascara = mascara_inicial.copy()
    mejor_fit = fitness_inicial
    n_sol = 0

    while n_sol < n_neigh and eval_count < max_evals:
        activos = np.flatnonzero(mejor_mascara)
        inactivos = np.flatnonzero(~mejor_mascara)
        if len(activos) == 0 or len(inactivos) == 0:
            break

        n_sol += 1
        gen_saliente = int(rng.choice(activos))
        correlaciones = m_corr[gen_saliente, inactivos]
        candidatos = inactivos[correlaciones > umbral_corr]

        if len(candidatos) == 0:
            top_k = min(5, len(inactivos))
            candidatos = inactivos[np.argsort(correlaciones)[-top_k:]]

        gen_entrante = int(rng.choice(candidatos))
        vecino = mejor_mascara.copy()
        vecino[gen_saliente] = False
        vecino[gen_entrante] = True

        eval_count += 1
        fit_vecino, _ = _evaluar_subconjunto(X_np, y_np, vecino, seed=eval_seed)
        if fit_vecino > mejor_fit:
            mejor_mascara = vecino
            mejor_fit = fit_vecino
            break  # Primera mejora (first improvement)

    return mejor_mascara, mejor_fit, eval_count


def _crear_mascara_inicial(
    n_genes: int,
    target_genes: Optional[int],
    rng: np.random.Generator,
    min_genes: int = 5,
    max_genes_default: int = 100,
) -> np.ndarray:
    """Crea una máscara booleana de tamaño fijo (si target_genes existe) o variable."""
    mascara = np.zeros(n_genes, dtype=bool)
    if n_genes == 0:
        return mascara

    if target_genes is not None:
        k = min(max(1, int(target_genes)), n_genes)
    else:
        cota_sup = min(n_genes, max(min_genes + 1, max_genes_default))
        cota_inf = min(min_genes, cota_sup)
        k = int(rng.integers(low=cota_inf, high=cota_sup + 1))

    elegidos = rng.choice(n_genes, size=k, replace=False)
    mascara[elegidos] = True
    return mascara


def _mutar_cardinalidad_variable(
    mascara: np.ndarray,
    rng: np.random.Generator,
    min_genes: int = 2,
    max_genes: int = 250,
) -> np.ndarray:
    """Aplica add, delete o swap cuando target_genes es None."""
    n_genes = len(mascara)
    if n_genes == 0:
        return mascara.copy()

    cota_max = min(n_genes, max(min_genes + 1, max_genes))
    cota_min = min(min_genes, cota_max)
    res = mascara.copy()
    activos = np.flatnonzero(res)
    inactivos = np.flatnonzero(~res)

    operaciones = []
    if len(inactivos) > 0 and len(activos) < cota_max:
        operaciones.append("add")
    if len(activos) > cota_min:
        operaciones.append("delete")
    if len(activos) > 0 and len(inactivos) > 0:
        operaciones.append("swap")

    if not operaciones:
        return res

    op = str(rng.choice(operaciones))
    if op == "add":
        res[int(rng.choice(inactivos))] = True
    elif op == "delete":
        res[int(rng.choice(activos))] = False
    else:
        res[int(rng.choice(activos))] = False
        res[int(rng.choice(inactivos))] = True

    return res


class SimLSMonoInput(BaseModel):
    dataset_path: Optional[str] = Field(None, description="Ruta al dataset CSV.")
    algorithm: str = Field("GA", description="Metaheurística: 'GA', 'SA' o 'VNS'.")
    metaheuristic: Optional[str] = Field(None, description="Alias de algorithm.")
    correlation_threshold: float = Field(0.6, description="Umbral de correlación para sustitución en simLS.")
    target_genes: Optional[int] = Field(
        None,
        description="Número fijo de genes objetivo (opcional; si se omite, la cardinalidad varía dinámicamente)."
    )
    max_evals: int = Field(80, description="Presupuesto máximo de evaluaciones de fitness.")
    n_neigh: int = Field(15, description="Número máximo de vecinos explorados en simLS.")


@tool("run_simls_mono", args_schema=SimLSMonoInput)
def run_simls_mono(
    dataset_path: Optional[str] = None,
    algorithm: str = "GA",
    metaheuristic: Optional[str] = None,
    correlation_threshold: float = 0.6,
    target_genes: Optional[int] = None,
    max_evals: int = 80,
    n_neigh: int = 15,
) -> str:
    """
    Ejecuta la optimización monobjetivo simLS combinada con GA, SA o VNS
    sobre el dataset entregado, usando correlación entre genes y ROC-AUC real.
    """
    try:
        algo_final = (metaheuristic or algorithm).strip().upper()
        if algo_final not in {"GA", "SA", "VNS"}:
            algo_final = "GA"

        X_df, y_series, genes_reales = _cargar_datos_dinamicos(dataset_path)
        X_np = X_df.to_numpy(dtype=np.float64)
        y_np = pd.factorize(y_series)[0]
        n_genes = len(genes_reales)

        if n_genes == 0:
            raise ValueError("El dataset no contiene columnas numéricas de genes.")

        cardinalidad_fija = target_genes is not None
        k_fijo = min(max(1, int(target_genes)), n_genes) if cardinalidad_fija else None
        m_corr = _obtener_matriz_correlacion(X_df, dataset_path)

        semillas_algo = {"GA": 101, "SA": 202, "VNS": 303}
        eval_seed = 42
        rng = np.random.default_rng(semillas_algo[algo_final])

        presupuesto_evals = max(10, int(max_evals))
        vecinos_ls = max(1, int(n_neigh))
        eval_count = 0

        def generar_solucion_inicial() -> np.ndarray:
            return _crear_mascara_inicial(n_genes, k_fijo, rng)

        if algo_final == "GA":
            tam_poblacion = 6
            poblacion = [generar_solucion_inicial() for _ in range(tam_poblacion)]
            fitness_pop: List[float] = []

            for idx_ind in range(tam_poblacion):
                if eval_count >= presupuesto_evals:
                    fitness_pop.append(0.0)
                    continue
                eval_count += 1
                fit_base, _ = _evaluar_subconjunto(X_np, y_np, poblacion[idx_ind], seed=eval_seed)
                poblacion[idx_ind], fit_opt, eval_count = _simls_busqueda_local(
                    poblacion[idx_ind], fit_base, X_np, y_np, m_corr,
                    correlation_threshold, vecinos_ls, presupuesto_evals, eval_count, rng, eval_seed
                )
                fitness_pop.append(fit_opt)

            mejor_idx = int(np.argmax(fitness_pop))
            mejor_mascara = poblacion[mejor_idx].copy()
            mejor_fit = fitness_pop[mejor_idx]

            for _ in range(5):
                if eval_count >= presupuesto_evals:
                    break
                orden = np.argsort(fitness_pop)[::-1]
                p1, p2 = poblacion[orden[0]], poblacion[orden[1]]

                if cardinalidad_fija and k_fijo is not None:
                    hijo = p1 & p2
                    diferentes = np.flatnonzero(p1 ^ p2)
                    faltantes = k_fijo - int(hijo.sum())
                    if faltantes > 0 and len(diferentes) >= faltantes:
                        hijo[rng.choice(diferentes, size=faltantes, replace=False)] = True
                    elif faltantes > 0:
                        restantes = np.flatnonzero(~hijo)
                        if len(restantes) > 0:
                            hijo[rng.choice(restantes, size=min(faltantes, len(restantes)), replace=False)] = True

                    act = np.flatnonzero(hijo)
                    inact = np.flatnonzero(~hijo)
                    if len(act) > 0 and len(inact) > 0:
                        hijo[int(rng.choice(act))] = False
                        hijo[int(rng.choice(inact))] = True
                else:
                    mascara_cruce = rng.random(n_genes) < 0.5
                    hijo = np.where(mascara_cruce, p1, p2)
                    if int(hijo.sum()) == 0:
                        hijo[int(rng.integers(0, n_genes))] = True
                    hijo = _mutar_cardinalidad_variable(hijo, rng)

                eval_count += 1
                fit_hijo, _ = _evaluar_subconjunto(X_np, y_np, hijo, seed=eval_seed)
                hijo, fit_hijo, eval_count = _simls_busqueda_local(
                    hijo, fit_hijo, X_np, y_np, m_corr,
                    correlation_threshold, vecinos_ls, presupuesto_evals, eval_count, rng, eval_seed
                )

                peor_idx = int(np.argmin(fitness_pop))
                if fit_hijo >= fitness_pop[peor_idx]:
                    poblacion[peor_idx] = hijo
                    fitness_pop[peor_idx] = fit_hijo

                if fit_hijo > mejor_fit:
                    mejor_mascara = hijo.copy()
                    mejor_fit = fit_hijo

        elif algo_final == "SA":
            actual_mascara = generar_solucion_inicial()
            eval_count += 1
            actual_fit, _ = _evaluar_subconjunto(X_np, y_np, actual_mascara, seed=eval_seed)
            actual_mascara, actual_fit, eval_count = _simls_busqueda_local(
                actual_mascara, actual_fit, X_np, y_np, m_corr,
                correlation_threshold, vecinos_ls, presupuesto_evals, eval_count, rng, eval_seed
            )
            mejor_mascara = actual_mascara.copy()
            mejor_fit = actual_fit

            temperatura = 0.05
            enfriamiento = 0.85

            while eval_count < presupuesto_evals:
                if cardinalidad_fija:
                    act = np.flatnonzero(actual_mascara)
                    inact = np.flatnonzero(~actual_mascara)
                    if len(act) == 0 or len(inact) == 0:
                        break
                    cand = actual_mascara.copy()
                    cand[int(rng.choice(act))] = False
                    cand[int(rng.choice(inact))] = True
                else:
                    cand = _mutar_cardinalidad_variable(actual_mascara, rng)

                eval_count += 1
                cand_fit, _ = _evaluar_subconjunto(X_np, y_np, cand, seed=eval_seed)
                cand, cand_fit, eval_count = _simls_busqueda_local(
                    cand, cand_fit, X_np, y_np, m_corr,
                    correlation_threshold, vecinos_ls, presupuesto_evals, eval_count, rng, eval_seed
                )

                delta = cand_fit - actual_fit
                if delta >= 0 or rng.random() < np.exp(delta / max(temperatura, 1e-6)):
                    actual_mascara = cand
                    actual_fit = cand_fit
                    if actual_fit > mejor_fit:
                        mejor_mascara = actual_mascara.copy()
                        mejor_fit = actual_fit

                temperatura *= enfriamiento

        else:  # VNS
            actual_mascara = generar_solucion_inicial()
            eval_count += 1
            actual_fit, _ = _evaluar_subconjunto(X_np, y_np, actual_mascara, seed=eval_seed)
            mejor_mascara = actual_mascara.copy()
            mejor_fit = actual_fit

            v_max = 3
            v = 1

            while eval_count < presupuesto_evals:
                agitada = actual_mascara.copy()
                if cardinalidad_fija and k_fijo is not None:
                    intercambios = min(v, k_fijo, n_genes - k_fijo)
                    act = np.flatnonzero(agitada)
                    inact = np.flatnonzero(~agitada)
                    if intercambios > 0 and len(act) >= intercambios and len(inact) >= intercambios:
                        agitada[rng.choice(act, size=intercambios, replace=False)] = False
                        agitada[rng.choice(inact, size=intercambios, replace=False)] = True
                else:
                    for _ in range(v):
                        agitada = _mutar_cardinalidad_variable(agitada, rng)

                eval_count += 1
                fit_agitada, _ = _evaluar_subconjunto(X_np, y_np, agitada, seed=eval_seed)
                ls_mascara, ls_fit, eval_count = _simls_busqueda_local(
                    agitada, fit_agitada, X_np, y_np, m_corr,
                    correlation_threshold, vecinos_ls, presupuesto_evals, eval_count, rng, eval_seed
                )

                if ls_fit > mejor_fit:
                    mejor_mascara = ls_mascara.copy()
                    mejor_fit = ls_fit
                    actual_mascara = ls_mascara.copy()
                    actual_fit = ls_fit
                    v = 1
                else:
                    v = (v % v_max) + 1

        auc_final, std_final = _evaluar_subconjunto(X_np, y_np, mejor_mascara, seed=eval_seed)
        genes_seleccionados = [genes_reales[i] for i in np.flatnonzero(mejor_mascara)]

        resultado = {
            "status": "success",
            "metaheuristica": f"simLS + {algo_final}",
            "dataset_evaluado": dataset_path or "data_processed/M_expr.csv",
            "modo_cardinalidad": "fija" if cardinalidad_fija else "variable",
            "umbral_correlacion": correlation_threshold,
            "evaluaciones_fitness": int(eval_count),
            "metricas_reales": {
                "roc_auc_obtenido": round(auc_final, 4),
                "desviacion_estandar_cv": round(std_final, 4)
            },
            "panel_biomarcadores": {
                "tamano_panel": len(genes_seleccionados),
                "genes_seleccionados": genes_seleccionados
            }
        }
        return json.dumps(resultado, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.error(f"Error en run_simls_mono: {e}")
        return json.dumps({"status": "error", "mensaje": str(e)})

# ------------------------------------------------------------------------------
# 3. TOOL: ZNSGA2-LS MULTIOBJETIVO DINÁMICO
# ------------------------------------------------------------------------------
def _no_dominado(obj_a: np.ndarray, obj_b: np.ndarray) -> bool:
    """Retorna True si obj_a domina a obj_b en minimización (menor en todos, estrictamente menor en al menos uno)."""
    return bool(np.all(obj_a <= obj_b) and np.any(obj_a < obj_b))


def _ordenar_frentes_pareto(objetivos: np.ndarray) -> List[List[int]]:
    """Clasifica índices de individuos en frentes de Pareto (0 = frente óptimo)."""
    n = objetivos.shape[0]
    domina_a: List[List[int]] = [[] for _ in range(n)]
    contador_dominancia = np.zeros(n, dtype=int)
    frentes: List[List[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _no_dominado(objetivos[i], objetivos[j]):
                domina_a[i].append(j)
            elif _no_dominado(objetivos[j], objetivos[i]):
                contador_dominancia[i] += 1
        if contador_dominancia[i] == 0:
            frentes[0].append(i)

    idx_frente = 0
    while idx_frente < len(frentes) and frentes[idx_frente]:
        siguiente_frente: List[int] = []
        for i in frentes[idx_frente]:
            for j in domina_a[i]:
                contador_dominancia[j] -= 1
                if contador_dominancia[j] == 0:
                    siguiente_frente.append(j)
        if siguiente_frente:
            frentes.append(siguiente_frente)
        idx_frente += 1

    return [f for f in frentes if f]


def _calcular_crowding_distance(frente: List[int], objetivos: np.ndarray) -> np.ndarray:
    """Calcula la distancia de apilamiento para mantener diversidad en el frente."""
    m = len(frente)
    distancias = np.zeros(m, dtype=float)
    if m <= 2:
        distancias[:] = np.inf
        return distancias

    n_obj = objetivos.shape[1]
    sub_obj = objetivos[frente]

    for k in range(n_obj):
        orden = np.argsort(sub_obj[:, k])
        distancias[orden[0]] = np.inf
        distancias[orden[-1]] = np.inf
        rango = sub_obj[orden[-1], k] - sub_obj[orden[0], k]
        if rango == 0:
            continue
        for pos in range(1, m - 1):
            distancias[orden[pos]] += (sub_obj[orden[pos + 1], k] - sub_obj[orden[pos - 1], k]) / rango

    return distancias

class ZNSGA2MultiInput(BaseModel):
    dataset_path: Optional[str] = Field(None, description="Ruta al archivo CSV de expresión.")
    generations: int = Field(50, description="Generaciones evolutivas.")
    population_size: int = Field(30, description="Tamaño de la población.")
    target_genes: Optional[int] = Field(None, description="Restricción opcional de cardinalidad.")

@tool("run_znsga2_multi", args_schema=ZNSGA2MultiInput)
def run_znsga2_multi(
    dataset_path: Optional[str] = None,
    generations: int = 50,
    population_size: int = 30,
    target_genes: Optional[int] = None
) -> str:
    """
    Ejecuta la optimización multiobjetivo zNSGA2-LS con operador Zoom de forma dinámica,
    minimizando error de clasificación (F1 = 1 - ROC-AUC) y tasa de selección (F2).
    """
    try:
        X_df, y_series, genes_reales = _cargar_datos_dinamicos(dataset_path)
        X_np = X_df.to_numpy(dtype=np.float64)
        y_np = pd.factorize(y_series)[0]
        n_genes = len(genes_reales)

        if n_genes == 0:
            raise ValueError("El dataset no contiene columnas numéricas de genes.")

        rng = np.random.default_rng(42)
        pop_size = max(8, min(int(population_size), 40))
        gens = max(5, min(int(generations), 50))
        n_splits = min(5, int(np.bincount(y_np.astype(int)).min()))
        cv = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=42)

        # Pre-ordenar genes por varianza para sesgar inicializaciones hacia señales informativas
        varianzas = np.var(X_np, axis=0)
        ranking_var = np.argsort(varianzas)[::-1]
        pool_activo = np.arange(n_genes)

        def evaluar_individuo(mascara: np.ndarray) -> Tuple[float, float, float]:
            """Retorna (F1_error, F2_tasa_genes, auc_real)."""
            idx = np.flatnonzero(mascara)
            if len(idx) == 0:
                return 1.0, 0.0, 0.5
            clf = SVC(kernel="rbf", C=1.0, random_state=42)
            scores = cross_val_score(clf, X_np[:, idx], y_np, cv=cv, scoring="roc_auc")
            auc = float(np.mean(scores))
            f1_error = round(1.0 - auc, 6)
            f2_tasa = round(float(len(idx)) / float(n_genes), 6)
            return f1_error, f2_tasa, auc

        def crear_individuo(pool: np.ndarray) -> np.ndarray:
            m = np.zeros(n_genes, dtype=bool)
            max_k = target_genes if target_genes else max(5, min(50, len(pool) // 2))
            k = int(rng.integers(low=3, high=max(4, min(max_k, len(pool))) + 1))
            # Mezcla de selección informada por varianza y muestreo aleatorio en el pool
            top_pool = pool[:max(k, min(len(pool), k * 4))]
            elegidos = rng.choice(top_pool, size=min(k, len(top_pool)), replace=False)
            m[elegidos] = True
            return m

        poblacion = [crear_individuo(pool_activo) for _ in range(pop_size)]
        objetivos = np.zeros((pop_size, 2), dtype=float)
        aucs = np.zeros(pop_size, dtype=float)

        for i, ind in enumerate(poblacion):
            f1, f2, auc = evaluar_individuo(ind)
            objetivos[i] = [f1, f2]
            aucs[i] = auc

        for gen in range(gens):
            # Generar descendencia mediante cruce uniforme y mutación bit-flip
            hijos: List[np.ndarray] = []
            for _ in range(pop_size):
                i1, i2 = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
                p1, p2 = poblacion[i1], poblacion[i2]
                mascara_cruce = rng.random(n_genes) < 0.5
                hijo = np.where(mascara_cruce, p1, p2).copy()

                # Mutación ligera sobre el pool activo
                n_mut = max(1, int(0.03 * len(pool_activo)))
                genes_mut = rng.choice(pool_activo, size=min(n_mut, len(pool_activo)), replace=False)
                for g in genes_mut:
                    if rng.random() < 0.25:
                        hijo[g] = not hijo[g]

                # Garantizar al menos 2 genes activos y respetar target_genes si se indicó
                activos = np.flatnonzero(hijo)
                if len(activos) < 2:
                    extra = rng.choice(pool_activo, size=min(2, len(pool_activo)), replace=False)
                    hijo[extra] = True
                elif target_genes and len(activos) > target_genes:
                    sobredosis = rng.choice(activos, size=len(activos) - target_genes, replace=False)
                    hijo[sobredosis] = False

                hijos.append(hijo)

            # Búsqueda local ligera (LS) sobre un subconjunto de hijos
            for h_idx in range(min(6, len(hijos))):
                candidato = hijos[h_idx].copy()
                act = np.flatnonzero(candidato)
                inact = [g for g in pool_activo if not candidato[g]]
                if len(act) > 2 and len(inact) > 0:
                    g_out = int(rng.choice(act))
                    g_in = int(rng.choice(inact))
                    candidato[g_out] = False
                    candidato[g_in] = True
                    f1_c, f2_c, auc_c = evaluar_individuo(candidato)
                    f1_h, f2_h, _ = evaluar_individuo(hijos[h_idx])
                    if _no_dominado(np.array([f1_c, f2_c]), np.array([f1_h, f2_h])):
                        hijos[h_idx] = candidato

            # Combinar padres + hijos y seleccionar siguiente población (NSGA-II)
            comb_pop = poblacion + hijos
            comb_obj = np.zeros((len(comb_pop), 2), dtype=float)
            comb_auc = np.zeros(len(comb_pop), dtype=float)
            for idx_c, ind_c in enumerate(comb_pop):
                f1, f2, auc = evaluar_individuo(ind_c)
                comb_obj[idx_c] = [f1, f2]
                comb_auc[idx_c] = auc

            frentes = _ordenar_frentes_pareto(comb_obj)
            nueva_pop: List[np.ndarray] = []
            nuevos_obj: List[np.ndarray] = []
            nuevos_auc: List[float] = []

            for frente in frentes:
                if len(nueva_pop) + len(frente) <= pop_size:
                    for idx_f in frente:
                        nueva_pop.append(comb_pop[idx_f])
                        nuevos_obj.append(comb_obj[idx_f])
                        nuevos_auc.append(comb_auc[idx_f])
                else:
                    restantes = pop_size - len(nueva_pop)
                    cd = _calcular_crowding_distance(frente, comb_obj)
                    orden_cd = np.argsort(cd)[::-1]
                    for pos in orden_cd[:restantes]:
                        idx_f = frente[int(pos)]
                        nueva_pop.append(comb_pop[idx_f])
                        nuevos_obj.append(comb_obj[idx_f])
                        nuevos_auc.append(comb_auc[idx_f])
                    break

            poblacion = nueva_pop
            objetivos = np.array(nuevos_obj, dtype=float)
            aucs = np.array(nuevos_auc, dtype=float)

            # Operador Zoom: a mitad de la evolución, enfocar el pool en genes presentes en el frente 0
            if gen == gens // 2 and len(frentes) > 0:
                genes_frente = set()
                for idx_f in frentes[0]:
                    genes_frente.update(np.flatnonzero(comb_pop[idx_f]).tolist())
                if len(genes_frente) >= 10:
                    pool_activo = np.array(sorted(genes_frente), dtype=int)

        # Seleccionar la mejor solución del primer frente según compromiso parsimonioso (bajo F1 y bajo F2)
        frentes_finales = _ordenar_frentes_pareto(objetivos)
        frente_0 = frentes_finales[0] if frentes_finales else list(range(len(poblacion)))
        puntajes = [objetivos[i, 0] + 0.5 * objetivos[i, 1] for i in frente_0]
        mejor_idx = frente_0[int(np.argmin(puntajes))]

        mejor_mascara = poblacion[mejor_idx]
        genes_seleccionados = [genes_reales[i] for i in np.flatnonzero(mejor_mascara)]
        auc_final = float(aucs[mejor_idx])
        f1_final = float(objetivos[mejor_idx, 0])
        f2_final = float(objetivos[mejor_idx, 1])

        resultado = {
            "status": "success",
            "algoritmo": "zNSGA2-LS con Operador Zoom",
            "dataset_evaluado": dataset_path or "data_processed/M_expr.csv",
            "configuracion": {
                "generaciones": gens,
                "tamano_poblacion": pop_size,
                "genes_en_pool_zoom": int(len(pool_activo))
            },
            "criterio_decision_pareto": "Parsimonia Clínica (minimización conjunta de error F1 y tasa de selección F2)",
            "solucion_recomendada": {
                "roc_auc": round(auc_final, 4),
                "error_clasificacion_F1": round(f1_final, 4),
                "tasa_seleccion_F2": round(f2_final, 4),
                "cardinalidad_panel": len(genes_seleccionados),
                "tasa_seleccion_respecto_total": f"{len(genes_seleccionados)} / {n_genes} ({round(len(genes_seleccionados)/n_genes*100, 2)}%)",
                "biomarcadores_seleccionados": genes_seleccionados
            }
        }
        return json.dumps(resultado, ensure_ascii=False, indent=2)

    except Exception as e:
        logger.error(f"Error en run_znsga2_multi: {e}")
        return json.dumps({"status": "error", "mensaje": str(e)})
# Lista unificada de herramientas para exportar al orquestador
BIO_TOOLS = [run_statistical_filter, run_simls_mono, run_znsga2_multi]
