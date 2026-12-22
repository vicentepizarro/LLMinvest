# 🧬 AgenticAI-FS (LLMinvest): Agente Autónomo para Selección de Características en Expresión Génica

**AgenticAI-FS** es un sistema agéntico inteligente impulsado por Modelos de Lenguaje Masivo (LLMs), **Aprendizaje Basado en Experiencia (CBR)** y un **Bucle de Reflexión Autónoma (*Self-Correction Loop*)**. Su objetivo principal es resolver el problema de alta dimensionalidad (p >> n) en datos transcriptómicos (RNA-seq y microarrays), asistiendo a investigadores y profesionales clínicos en el descubrimiento automatizado de paneles compactos de biomarcadores tumorales con alta capacidad diagnóstica (ROC-AUC} >= 0.95).

---

## 📌 Tabla de Contenidos
- [Arquitectura del Sistema](#arquitectura-del-sistema)
- [Novedades de la Fase 3 (Semanas 9-10)](#novedades-de-la-fase-3-semanas-9-10)
- [Cronograma de Desarrollo e Hitos](#cronograma-de-desarrollo-e-hitos)
- [Estructura del Repositorio](#estructura-del-repositorio)
- [Requisitos e Instalación Rápida](#requisitos-e-instalación-rápida)
- [Guía de Uso](#guía-de-uso)
  - [1. Ejecución del Agente Unificado (CBR + Reflexión)](#1-ejecución-del-agente-unificado-cbr--reflexión)
  - [2. Suite de Evaluación Automatizada (Benchmark)](#2-suite-de-evaluación-automatizada-benchmark)
- [Descripción de Herramientas Bioinformáticas](#descripción-de-herramientas-bioinformáticas)
- [Base de Conocimiento de Experimentos (CBR)](#base-de-conocimiento-de-experimentos-cbr)
- [Flujo de Autenticación y Control de Versiones con Git](#flujo-de-autenticación-y-control-de-versiones-con-git)
- [Variables de Entorno](#variables-de-entorno)
- [Licencia y Créditos](#licencia-y-créditos)

---

## 🏗 Arquitectura del Sistema

El sistema utiliza **LangGraph** y el modelo **`openai/gpt-oss-120b`** en **Groq Cloud** bajo una arquitectura de tres pilares:

```text
                                  ┌────────────────────────┐
                                  │    USUARIO / MÉDICO    │
                                  └───────────┬────────────┘
                                              │ (Consulta en lenguaje natural)
                                              ▼
                                 ┌──────────────────────────┐
                                 │  AgenticAI-FS Actor Node │
                                 │  (Razonamiento ReAct +   │
                                 │   Experiencia CBR)       │
                                 └────────────┬─────────────┘
                                              │ Invoca herramienta
                                              ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                        MÓDULO DE HERRAMIENTAS (tools_bio.py)                           │
 │                                                                                        │
 │  [1] Filtro Estadístico       [2] Metaheurísticas Mono     [3] Optimización                │
 │      • Mann-Whitney (p<0.01)      • simLS + GA                 Multiobjetivo               │
 │      • Random Forest Gini         • simLS + SA                 • zNSGA2-LS                 │
 │                                   • simLS + VNS                • Operador Zoom             │
 └────────────────────────────────────────────┬───────────────────────────────────────────┘
                                              │ Muestras & Métricas reales
                                              ▼
                                 ┌──────────────────────────┐
                                 │    NODO EVALUADOR        │
                                 │  • Parsimonia Clínica    │
                                 │  • Registro en KB JSON   │
                                 └────────────┬─────────────┘
                                              │
                           ¿Alcanzó ROC-AUC >= 0.95 o k == 3?
                                /                        \
                        SÍ    /                            \  NO (k < 3)
                            ▼                                ▼
            ┌───────────────────────────────┐    ┌───────────────────────────────┐
            │   NODO REPORTE CLINICO FINAL  │    │     NODO REFLEXION VERBAL     │
            │  Sintetiza panel óptimo y     │    │  Genera lección semántica y   │
            │  métricas diagnósticas.       │    │  reajusta hiperparámetros.    │
            └───────────────────────────────┘    └───────────────┬───────────────┘
                                                                 │ Reintento (k + 1)
                                                                 └────────► ACTOR
```

---

## 🌟 Novedades de la Fase 3 (Semanas 9-10)

1. **Agente Unificado (`agent_orquestador_reflexion.py`):** Integre la memoria de experiencia y el bucle de autocrítica en un único grafo ejecutable.
2. **Aprendizaje Basado en Experiencia (CBR):** El agente lee el historial persistente en `experiments_kb.json` antes de ejecutar una metaheurística. Si un algoritmo previo demostró mejor ROC-AUC o mayor reducción de genes, el LLM justifica autónomamente su elección basada en evidencia previa.
3. **Criterio de Parsimonia Clínica:** Al evaluar frentes multiobjetivo o resultados en paralelo, el nodo evaluador selecciona la solución no dominada que satisfaga el umbral ($\text{ROC-AUC} \ge 0.95$) utilizando la **menor cardinalidad de genes posible**.
4. **Bucle de Reflexión Verbal (*Reflexion Framework*):** Si tras una ejecución el resultado no cumple con el corte clínico solicitado, el agente analiza verbalmente los fallos, propone ajustes en hiperparámetros (generaciones, tamaño de población o umbral de correlación) y reintenta de forma autónoma.
5. **Parada Finita ($k \le 3$):** Condición de término estricta que evita bucles infinitos o consumo desmedido de cuota. Si al intento $k=3$ no se logra el objetivo, el sistema se detiene y reporta la mejor solución con una explicación diagnóstica transparente.

---

## 📅 Cronograma de Desarrollo e Hitos

| Semana | Hito / Módulo | Descripción Técnica |
| :---: | :--- | :--- |
| **Semana 5** | Preprocesamiento & Matrices | Limpieza de datasets (CuMiDa), eliminación de varianza cero, filtro Mann-Whitney y exportación de `M_expr.csv` y `M_corr.npy`. |
| **Semana 6** | Modularización de Tools | Encapsulamiento dinámico de metaheurísticas bajo esquemas Pydantic (`run_statistical_filter`, `run_simls_mono`, `run_znsga2_multi`). |
| **Semana 7** | Orquestador ReAct & CLI | Construcción del grafo inicial en LangGraph con persistencia de hilos y CLI interactivo. |
| **Semana 8** | Benchmark MVP | Suite de evaluación automatizada (`evaluador_mvp_semana8.py`) para medir precisión y latencia. |
| **Semana 9** | Bucle de Reflexión | Implementación del marco *Reflexion* con contador de parada finita ($k \le 3$) y Criterio de Parsimonia Clínica. |
| **Semana 10** | Memoria Basada en Experiencia (CBR) | Persistencia y consulta histórica de ejecuciones (`experiments_kb.json`) e integración con el modelo de 120B de Groq. |

---

## 📂 Estructura del Repositorio

```text
LLMinvest/
├── data_processed/                    # Datasets normalizados y matrices de correlación
│   ├── M_expr.csv                     # Matriz de expresión génica limpia
│   └── M_corr.npy                     # Matriz de correlación de Pearson precomputada
├── agent_orquestador_reflexion.py     # Agente principal (CBR + Reflexión k<=3 + Parsimonia)
├── agent_orquestador_cbr.py           # Agente con memoria de experiencia histórica
├── agent_orquestador_semana9.py       # Agente prototipo con ciclo de reflexión
├── agent_orquestador_Semana7.py       # Orquestador ReAct básico (MVP Semana 7)
├── tools_bio.py                       # Herramientas bioinformáticas dinámicas con Pydantic
├── experiments_kb.json                # Base de conocimiento histórica de ejecuciones (CBR)
├── preprocesamiento_datasemana5.py    # Pipeline de limpieza y filtrado estadístico
├── evaluador_mvp_semana8.py           # Suite de benchmarking y evaluación automatizada
├── setup_env.sh                       # Script de configuración del entorno virtual
├── requirements.txt                   # Dependencias de Python
├── .env.example                       # Plantilla de variables de entorno
└── README.md                          # Documentación del repositorio
```

---

## ⚙ Requisitos e Instalación Rápida

Requiere **Python 3.10+** y una clave de API activa de **Groq Cloud**.

### Instalación Automática (Linux / macOS):
```bash
# 1. Clonar el repositorio
git clone https://github.com/vicentepizarro/LLMinvest.git
cd LLMinvest

# 2. Ejecutar script de entorno
bash setup_env.sh

# 3. Configurar API Key de Groq en el archivo .env
echo "GROQ_API_KEY=tu_api_key_aqui" > .env
```

---

## 🚀 Guía de Uso

### 1. Ejecución del Agente Unificado (CBR + Reflexión)

Inicia la consola interactiva del agente principal:

```bash
python agent_orquestador_reflexion.py
```

**Ejemplos de consultas en lenguaje natural:**
* **Búsqueda guiada por experiencia prioritaria:**
  > *"Revisa el historial en 'experiments_kb.json' y ejecuta la mejor metaheurística previa sobre 'data_processed/M_expr.csv' para encontrar un panel compacto."*
* **Optimización Multiobjetivo con Parsimonia Clínica:**
  > *"Aplica zNSGA2-LS sobre 'data_processed/M_expr.csv' buscando un ROC-AUC >= 0.95 con el menor número de genes posible."*
* **Búsqueda Monobjetivo Adaptativa:**
  > *"Procesa el dataset 'data_processed/M_expr.csv' usando simLS con VNS y un umbral de correlación de 0.6."*

---

### 2. Suite de Evaluación Automatizada (Benchmark)

Para ejecutar la batería de pruebas de rendimiento del orquestador:

```bash
python evaluador_mvp_semana8.py
```

---

## 🔬 Descripción de Herramientas Bioinformáticas

1. **`run_statistical_filter`:**
   * **Test Mann-Whitney U:** Filtro univariado ($p < 0.01$) para descartar genes sin variabilidad estadísticamente significativa entre clases.
   * **Impureza Gini (Random Forest):** Poda de características con aporte nulo a la discriminación de muestras.
2. **`run_simls_mono`:**
   * Algoritmo monobjetivo que integra el operador de búsqueda local por similitud (**simLS**) con metaheurísticas (**GA**, **SA** o **VNS**).
   * Intercambia genes por equivalentes altamente correlacionados ($r \ge 0.6$) para maximizar la métrica **ROC-AUC**.
3. **`run_znsga2_multi`:**
   * Algoritmo evolutivo multiobjetivo (**zNSGA2-LS**) que optimiza simultáneamente:
     $$F_1 = 1 - \text{ROC-AUC} \quad \text{y} \quad F_2 = \frac{|S|}{p}$$
   * Incorpora el **Operador Zoom** de reducción adaptativa de espacio en la Frontera de Pareto.

---

## 💾 Base de Conocimiento de Experimentos (CBR)

El archivo `experiments_kb.json` almacena de forma persistente cada prueba realizada por el agente:

```json
[
  {
    "id_experimento": "EXP-004",
    "dataset": "data_processed/M_expr.csv",
    "metaheuristica": "zNSGA2-LS (Zoom)",
    "umbral_correlacion": 0.6,
    "roc_auc": 0.8691,
    "std": 0.0210,
    "n_genes": 9,
    "tiempo_ejecucion_seg": 32.4,
    "comentario": "Máxima compresión (9 genes) con mayor AUC en el frente multiobjetivo."
  }
]
```

---

## 🛠 Flujo de Autenticación y Control de Versiones con Git

### Configurar Personal Access Token (PAT) en GitHub:
1. Ir a **GitHub** $\rightarrow$ **Settings** $\rightarrow$ **Developer Settings** $\rightarrow$ **Personal Access Tokens (classic)**.
2. Crear token con permiso **`repo`** y copiar la clave (`ghp_...`).
3. Guardar credenciales localmente para evitar reingresos:
   ```bash
   git config --global credential.helper store
   ```

### Resolver conflictos de `git push` (Rebase & Stash):
```bash
# Si git push rechaza por cambios remotos pendientes:
git stash
git pull origin main --rebase
git stash pop
git push origin main
```

---

## 🔐 Variables de Entorno

Archivo `.env` en la raíz del proyecto:

```bash
GROQ_API_KEY=tu_clave_de_groq_aqui
GROQ_MODEL=openai/gpt-oss-120b
```

---

## 📄 Licencia y Créditos

Este desarrollo forma parte del proyecto de investigación **AgenticAI-FS** del **Departamento de Ingeniería Informática (DIINF)** de la **Universidad de Santiago de Chile (USACH)**.

* **Autor / Ayudante de Investigación:** Vicente Antonio Pizarro Anfruns.
* **Profesor Guía:** Prof. Mario Inostroza-Ponta.
