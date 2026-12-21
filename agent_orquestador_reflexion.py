"""
AGENTICAI-FS — AGENTE ORQUESTADOR UNIFICADO CON REFLEXIÓN (SELF-CORRECTION) Y MEMORIA CBR
==========================================================================================
Este módulo integra en una única arquitectura:
  1. Aprendizaje Basado en Experiencia (Case-Based Reasoning - CBR) usando `experiments_kb.json`.
  2. Bucle de Reflexión Autónoma (Reflexion Framework) con límite estricto de intentos (k <= 3).
  3. Criterio de Parsimonia Clínica (prioriza soluciones con ROC-AUC >= umbral y menor cardinalidad).
  4. Integración con Groq (modelo: openai/gpt-oss-120b).
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional, TypedDict, Annotated
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools_metaheuristicassemana6 import BIO_TOOLS

# Configuración de Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("AgenticAI-FS-Reflexion-CBR")

load_dotenv()

KB_FILE = "experiments_kb.json"

# ------------------------------------------------------------------------------
# 1. BASE DE CONOCIMIENTO HISTÓRICA (CBR)
# ------------------------------------------------------------------------------
class ExperimentKnowledgeBase:
    """Administra la memoria persistente de experimentos bioinformáticos."""

    def __init__(self, kb_path: str = KB_FILE):
        self.kb_path = kb_path
        self._inicializar_kb_si_falta()

    def _inicializar_kb_si_falta(self):
        if not os.path.exists(self.kb_path):
            datos_iniciales = [
                {
                    "id_experimento": "EXP-001",
                    "dataset": "data_processed/M_expr.csv",
                    "metaheuristica": "simLS + GA",
                    "umbral_correlacion": 0.6,
                    "roc_auc": 0.8249,
                    "std": 0.0341,
                    "n_genes": 25,
                    "tiempo_ejecucion_seg": 14.2,
                    "comentario": "Buena estabilidad inicial, pero tiende a estancarse en óptimos locales."
                },
                {
                    "id_experimento": "EXP-002",
                    "dataset": "data_processed/M_expr.csv",
                    "metaheuristica": "simLS + SA",
                    "umbral_correlacion": 0.6,
                    "roc_auc": 0.8120,
                    "std": 0.0415,
                    "n_genes": 18,
                    "tiempo_ejecucion_seg": 8.5,
                    "comentario": "Ejecución rápida con bajo consumo computacional. Panel compacto."
                },
                {
                    "id_experimento": "EXP-003",
                    "dataset": "data_processed/M_expr.csv",
                    "metaheuristica": "simLS + VNS",
                    "umbral_correlacion": 0.6,
                    "roc_auc": 0.8381,
                    "std": 0.0521,
                    "n_genes": 25,
                    "tiempo_ejecucion_seg": 18.7,
                    "comentario": "Excelente exploración del espacio monobjetivo con cambio de vecindario."
                },
                {
                    "id_experimento": "EXP-004",
                    "dataset": "data_processed/M_expr.csv",
                    "metaheuristica": "zNSGA2-LS (Zoom)",
                    "umbral_correlacion": 0.6,
                    "roc_auc": 0.8691,
                    "std": 0.0210,
                    "n_genes": 9,
                    "tiempo_ejecucion_seg": 32.4,
                    "comentario": "Máxima compresión (9 genes) con mayor ROC-AUC en el frente multiobjetivo."
                }
            ]
            self.guardar_bulk(datos_iniciales)

    def obtener_historial(self, dataset_path: Optional[str] = None) -> List[Dict[str, Any]]:
        if not os.path.exists(self.kb_path):
            return []
        try:
            with open(self.kb_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if dataset_path:
                nombre_base = os.path.basename(dataset_path).lower()
                filtrados = [exp for exp in data if nombre_base in exp.get("dataset", "").lower()]
                return filtrados if filtrados else data
            return data
        except Exception as e:
            logger.error(f"Error al leer KB ({self.kb_path}): {e}")
            return []

    def registrar_experimento(self, registro: Dict[str, Any]):
        historial = self.obtener_historial()
        # Asignar ID
        registro["id_experimento"] = f"EXP-{len(historial) + 1:03d}"
        historial.append(registro)
        try:
            with open(self.kb_path, "w", encoding="utf-8") as f:
                json.dump(historial, f, ensure_ascii=False, indent=2)
            logger.info(f"✔ [KB Sync] Experimento {registro['id_experimento']} guardado exitosamente en '{self.kb_path}'.")
        except Exception as e:
            logger.error(f"Error al guardar experimento en KB: {e}")

    def guardar_bulk(self, registros: List[Dict[str, Any]]):
        try:
            with open(self.kb_path, "w", encoding="utf-8") as f:
                json.dump(registros, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error al escribir en KB: {e}")

kb = ExperimentKnowledgeBase()

# ------------------------------------------------------------------------------
# 2. DEFINICIÓN DEL ESTADO DEL AGENTE (State Schema)
# ------------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    iteration_count: int         # Contador k de intentos (max 3)
    target_auc: float            # Umbral clínico objetivo (default: 0.95)
    dataset_actual: str          # Ruta al dataset analizado
    reflections: List[str]       # Memoria verbal episódica de reflexiones (Reflexion)
    current_solution: Dict[str, Any] # Mejor solución alcanzada hasta el momento
    is_converged: bool           # Criterio de parada (cumple objetivo o k >= 3)

# ------------------------------------------------------------------------------
# 3. INICIALIZACIÓN DEL CLIENTE GROQ
# ------------------------------------------------------------------------------
def obtener_llm() -> ChatGroq:
    """Inicializa el modelo de lenguaje disponible en Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Error: GROQ_API_KEY no encontrada en las variables de entorno.")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1,  # Temperatura baja para ejecuciones deterministas de herramientas
        streaming=False,
        model_kwargs={"max_completion_tokens": 4096}
    )

# ------------------------------------------------------------------------------
# 4. NODO 1: ACTOR / PLANIFICADOR CON MEMORIA CBR Y RETROALIMENTACIÓN VERBAL
# ------------------------------------------------------------------------------
def nodo_actor(state: AgentState) -> Dict[str, Any]:
    """
    Planifica e invoca herramientas combinando la experiencia previa (CBR)
    con las lecciones aprendidas de intentos fallidos (Reflexion).
    """
    k = state.get("iteration_count", 0)
    dataset_actual = state.get("dataset_actual", "data_processed/M_expr.csv")
    target_auc = state.get("target_auc", 0.95)
    reflections = state.get("reflections", [])
    mensajes = list(state.get("messages", []))

    # Cargar experiencias previas de la Base de Conocimiento
    experiencias = kb.obtener_historial(dataset_actual)
    resumen_cbr = json.dumps(experiencias, ensure_ascii=False, indent=2)

    prompt_sistema = f"""Eres AgenticAI-FS, un agente bioinformático autónomo guiado por Aprendizaje Basado en Experiencia (CBR) y Reflexión Cíclica.
Tu objetivo es seleccionar paneles compactos de biomarcadores que alcancen un corte clínico de ROC-AUC >= {target_auc}.

HISTORIAL DE EXPERIMENTOS REGISTRADOS EN LA BASE DE CONOCIMIENTO (CBR):
{resumen_cbr}

HERRAMIENTAS DISPONIBLES:
1. `run_statistical_filter`: Filtro inicial (Mann-Whitney + Impureza RF).
2. `run_simls_mono`: Metaheurística monobjetivo (simLS + GA, SA o VNS).
3. `run_znsga2_multi`: Metaheurística multiobjetivo (zNSGA2-LS con operador Zoom).

INSTRUCCIONES DE RAZONAMIENTO:
- Revisa el historial previo para seleccionar el mejor algoritmo de partida o ajustar sus parámetros.
- Justifica brevemente la elección de la metaheurística basándote en la evidencia del historial.
- Invoca la herramienta correspondiente con parámetros estructurados y precisos."""

    contexto = [SystemMessage(content=prompt_sistema)] + mensajes

    # Inyectar lecciones aprendidas de reflexiones si estamos en un reintento (k > 0)
    if reflections:
        memoria_verbal = "\n- ".join(reflections[-3:])
        inyeccion_reflexion = (
            f" LECCIONES APRENDIDAS DE INTENTOS PREVIOS (Intento {k + 1}/3):\n- {memoria_verbal}\n"
            f"REAJUSTE DE PARÁMETROS: Modifica hiperparámetros (más generaciones, cambiar metaheurística o ajustar correlación en simLS) para superar el AUC de {target_auc}."
        )
        contexto.append(HumanMessage(content=inyeccion_reflexion))

    llm = obtener_llm().bind_tools(BIO_TOOLS)
    respuesta = llm.invoke(contexto)
    return {"messages": [respuesta]}

# ------------------------------------------------------------------------------
# 5. NODO 2: EVALUADOR HEURÍSTICO CON CRITERIO DE PARSIMONIA CLÍNICA
# ------------------------------------------------------------------------------
def nodo_evaluador(state: AgentState) -> Dict[str, Any]:
    """
    Analiza la respuesta de las herramientas bioinformáticas, aplica el Criterio
    de Parsimonia Clínica (menor n_genes con AUC >= target_auc) y determina convergencia.
    """
    k = state.get("iteration_count", 0) + 1
    mensajes = state.get("messages", [])
    target_auc = state.get("target_auc", 0.95)
    dataset_actual = state.get("dataset_actual", "data_processed/M_expr.csv")

    auc_actual = 0.0
    genes_actuales = 0
    nombre_meta = "Desconocido"
    exito_tool = False

    # Buscar el último mensaje de herramienta
    for msg in reversed(mensajes):
        if isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if data.get("status") == "success":
                    exito_tool = True
                    nombre_meta = data.get("metaheuristica") or data.get("algoritmo", "Metaheurística Bio")
                    
                    # Caso Monobjetivo
                    if "metricas_reales" in data:
                        auc_actual = data["metricas_reales"].get("roc_auc_obtenido", 0.0)
                        genes_actuales = data["panel_biomarcadores"].get("tamano_panel", 0)
                    # Caso Multiobjetivo (Frente de Pareto / Parsimonia)
                    elif "solucion_recomendada" in data:
                        auc_actual = data["solucion_recomendada"].get("roc_auc", 0.0)
                        genes_actuales = data["solucion_recomendada"].get("cardinalidad_panel_F2") or data["solucion_recomendada"].get("cardinalidad_panel", 0)

                    # Registrar automáticamente en la Base de Conocimiento (CBR)
                    nuevo_registro = {
                        "dataset": dataset_actual,
                        "metaheuristica": nombre_meta,
                        "umbral_correlacion": data.get("umbral_correlacion", 0.6),
                        "roc_auc": round(auc_actual, 4),
                        "std": data.get("metricas_reales", {}).get("desviacion_estandar_cv", 0.02),
                        "n_genes": genes_actuales,
                        "comentario": f"Registrado autónomamente en intento k={k}."
                    }
                    kb.registrar_experimento(nuevo_registro)
                    break
            except Exception as e:
                logger.error(f"Error al interpretar salida de la herramienta: {e}")

    cumple_corte = auc_actual >= target_auc
    alcanzo_limite = k >= 3

    solucion_actual = {
        "k": k,
        "auc": auc_actual,
        "n_genes": genes_actuales,
        "metaheuristica": nombre_meta
    }

    logger.info(f"[Evaluación k={k}/3] {nombre_meta} -> ROC-AUC: {auc_actual:.4f} (Objetivo: >={target_auc}) | Genes: {genes_actuales}")

    return {
        "iteration_count": k,
        "current_solution": solucion_actual,
        "is_converged": cumple_corte or alcanzo_limite
    }

# ------------------------------------------------------------------------------
# 6. NODO 3: REFLEXIÓN VERBAL (Self-Reflection Loop)
# ------------------------------------------------------------------------------
def nodo_reflexion(state: AgentState) -> Dict[str, Any]:
    """
    Si el resultado no satisfizo el corte clínico, el agente reflexiona críticamente
    sobre las causas del estancamiento y formula una sugerencia de calibración.
    """
    k = state.get("iteration_count", 1)
    sol = state.get("current_solution", {})
    target_auc = state.get("target_auc", 0.95)

    llm = obtener_llm()
    prompt_critica = f"""Analiza el resultado fallido del intento {k}/3:
- Metaheurística ejecutada: {sol.get('metaheuristica')}
- ROC-AUC alcanzado: {sol.get('auc', 0.0):.4f} (Objetivo requerido: >={target_auc})
- Número de genes seleccionados: {sol.get('n_genes', 0)}

Escribe una reflexión verbal autocrítica en 2 frases cortas recomendando qué hiperparámetro ajustar para la siguiente iteración (ej. aumentar número de generaciones a 50, cambiar algoritmo de GA a VNS/zNSGA2-LS o variar la correlación)."""

    ref_texto = llm.invoke(prompt_critica).content.strip()
    logger.info(f" [Reflexión Verbal k={k}] {ref_texto}")

    reflections_actuales = state.get("reflections", [])
    return {"reflections": reflections_actuales + [ref_texto]}

# ------------------------------------------------------------------------------
# 7. NODO REPORTE FINAL: SINTETIZADOR DE RESULTADOS
# ------------------------------------------------------------------------------
def nodo_reporte(state: AgentState) -> Dict[str, Any]:
    """Sintetiza la respuesta final indicando el cumplimiento de la meta clínica."""
    sol = state.get("current_solution", {})
    k = state.get("iteration_count", 1)
    target_auc = state.get("target_auc", 0.95)
    mensajes = list(state.get("messages", []))

    cumple = sol.get("auc", 0.0) >= target_auc
    
    prompt_final = f"""Genera un informe final claro, conciso y profesional en español explicando los resultados del agente:
- Estado: {'Corte Clínico Alcanzado Con Éxito' if cumple else 'Parada Finita (Mejor Aproximación Alcanzada tras k=3)'}
- Intentos requeridos: {k}/3
- Metaheurística recomendada: {sol.get('metaheuristica')}
- ROC-AUC: {sol.get('auc', 0.0):.4f} (Objetivo: {target_auc})
- Cantidad de biomarcadores: {sol.get('n_genes')} genes.

Explica brevemente la significancia del resultado según el Criterio de Parsimonia Clínica."""

    llm = obtener_llm()
    respuesta_final = llm.invoke([SystemMessage(content=prompt_final)] + mensajes)
    return {"messages": [respuesta_final]}

# ------------------------------------------------------------------------------
# 8. CONSTRUCCIÓN DEL GRAFO REFLEXIVO CON LANGGRAPH
# ------------------------------------------------------------------------------
def ruta_evaluacion(state: AgentState) -> str:
    """Ruta condicional: si se cumplió la meta o k=3, avanza a reporte; si no, reflexiona."""
    if state.get("is_converged", False):
        return "reporte"
    return "reflexionar"

def construir_agente_reflexion():
    workflow = StateGraph(AgentState)

    workflow.add_node("actor", nodo_actor)
    workflow.add_node("tools", ToolNode(BIO_TOOLS))
    workflow.add_node("evaluador", nodo_evaluador)
    workflow.add_node("reflexion", nodo_reflexion)
    workflow.add_node("reporte", nodo_reporte)

    workflow.set_entry_point("actor")
    workflow.add_edge("actor", "tools")
    workflow.add_edge("tools", "evaluador")

    workflow.add_conditional_edges(
        "evaluador",
        ruta_evaluacion,
        {
            "reporte": "reporte",
            "reflexionar": "reflexion"
        }
    )
    workflow.add_edge("reflexion", "actor")
    workflow.add_edge("reporte", END)

    return workflow.compile()

# ------------------------------------------------------------------------------
# 9. CLASE PRINCIPAL DE INTERACCIÓN (CLI & API)
# ------------------------------------------------------------------------------
class BioAgentReflexionOrchestrator:
    def __init__(self):
        self.grafo = construir_agente_reflexion()
        logger.info("✔ Agente Orquestador AgenticAI-FS (Reflexión + CBR) listo.")

    def consultar(self, prompt_usuario: str, dataset_path: str = "data_processed/M_expr.csv", target_auc: float = 0.95) -> str:
        estado_inicial: AgentState = {
            "messages": [HumanMessage(content=prompt_usuario)],
            "iteration_count": 0,
            "target_auc": target_auc,
            "dataset_actual": dataset_path,
            "reflections": [],
            "current_solution": {},
            "is_converged": False
        }
        
        resultado = self.grafo.invoke(estado_inicial)
        ult_mensaje = resultado["messages"][-1]
        return ult_mensaje.content

if __name__ == "__main__":
    print("\n" + "="*80)
    print("   AGENTICAI-FS — AGENTE ORQUESTADOR CON BUCLE DE REFLEXIÓN Y CBR")
    print("="*80 + "\n")

    orquestador = BioAgentReflexionOrchestrator()

    while True:
        try:
            user_input = input("\n [Usuario]: ")
            if user_input.lower().strip() in ["salir", "exit", "quit"]:
                print("¡Sesión finalizada! Hasta luego.")
                break
            if not user_input.strip():
                continue

            print("\n Procesando consulta y ejecutando bucle de reflexión (k <= 3)...")
            respuesta = orquestador.consultar(user_input)
            print(f"\n [AgenticAI-FS]:\n{respuesta}\n")
            print("-" * 80)
        except KeyboardInterrupt:
            print("\n¡Sesión interrumpida! Hasta luego.")
            break
        except Exception as e:
            print(f"\nError durante la ejecución: {e}\n")
