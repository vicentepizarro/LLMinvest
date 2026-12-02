"""
AGENTICAI-FS — SEMANA 9: AGENTE CON BUCLE DE REFLEXIÓN (SELF-CORRECTION)
========================================================================
Agente Autónomo Bioinformático basado en LangGraph con arquitectura Reflexion.
Implementa:
  - Criterio de Parsimonia Clínica (selección de la solución óptima en la Frontera de Pareto).
  - Contador de Parada Finita (k <= 3 intentos) para garantizar convergencia determinista.
  - Memoria episódica verbal para reajuste autónomo de hiperparámetros.
  - CLI interactivo para pruebas directas en terminal.
"""

import os
import sys
import json
import logging
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Cargar variables de entorno (.env)
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AgenticAI-FS-Reflexion")

# ------------------------------------------------------------------------------
# 1. CARGA DE HERRAMIENTAS BIOINFORMÁTICAS
# ------------------------------------------------------------------------------
try:
    from tools_metaheuristicassemana6 import BIO_TOOLS
    logger.info(f"Se cargaron {len(BIO_TOOLS)} herramientas bioinformáticas dinámicas.")
except ImportError:
    logger.warning("No se encontró 'tools_metaheuristicassemana6.py'. Verifica que esté en el mismo directorio.")
    BIO_TOOLS = []


# ------------------------------------------------------------------------------
# 2. DEFINICIÓN DEL ESTADO GLOBAL DEL GRAFO (AgentState)
# ------------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    iteration_count: int               # Contador de intentos finitos (k <= 3)
    target_auc: float                  # Umbral clínico de ROC-AUC requerido (por defecto 0.95)
    current_solution: Dict[str, Any]   # Métricas y genes de la iteración en curso
    best_solution: Dict[str, Any]      # Mejor solución acumulada históricamente
    reflections: List[str]             # Memoria episódica de reflexiones verbales
    is_converged: bool                 # Indicador de parada


# ------------------------------------------------------------------------------
# 3. INICIALIZACIÓN DEL CLIENTE LLM (GROQ)
# ------------------------------------------------------------------------------
def obtener_llm() -> ChatGroq:
    """Inicializa el modelo LPU con el endpoint activo en Groq."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Error: GROQ_API_KEY no encontrada en las variables de entorno.")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1,  # Temperatura baja para garantizar determinismo
        streaming=False,
        model_kwargs={"max_completion_tokens": 4096}
    )


# ------------------------------------------------------------------------------
# 4. NODO 1: ACTOR / PLANIFICADOR CON FEEDBACK VERBAL
# ------------------------------------------------------------------------------
def nodo_actor(state: AgentState) -> Dict[str, Any]:
    """
    Genera el plan de ejecución o invoca la herramienta ajustando hiperparámetros
    según la retroalimentación verbal acumulada.
    """
    k = state.get("iteration_count", 0)
    reflections = state.get("reflections", [])
    mensajes = list(state.get("messages", []))

    prompt_sistema = """Eres AgenticAI-FS, un agente bioinformático autónomo experto en selección de características transcriptómicas.
Tu objetivo es identificar paneles compactos de biomarcadores que alcancen el corte clínico de ROC-AUC solicitado (habitualmente >= 0.95).

HERRAMIENTAS DISPONIBLES:
1. `run_statistical_filter`: Filtro preliminar (Mann-Whitney + Impureza Random Forest).
2. `run_simls_mono`: Metaheurística monobjetivo (simLS con GA, SA o VNS). Maximiza ROC-AUC.
3. `run_znsga2_multi`: Metaheurística multiobjetivo (zNSGA2-LS con operador Zoom). Optimiza AUC y minimiza genes.

INSTRUCCIONES CLAVE:
- Si recibes 'LECCIONES APRENDIDAS DE INTENTOS PREVIOS', modula los hiperparámetros: incrementa generaciones, varía la población o ajusta el umbral de correlación en simLS para escapar de óptimos locales.
- Invoca la herramienta correspondiente con parámetros estructurados y precisos."""

    contexto = [SystemMessage(content=prompt_sistema)] + mensajes

    if reflections:
        memoria_verbal = "\n- ".join(reflections[-3:])
        inyeccion_reflexion = (
            f" RETROALIMENTACIÓN DE INTENTOS PREVIOS (Intento {k + 1}/3):\n- {memoria_verbal}\n"
            f"Reajusta los parámetros de la herramienta para superar el objetivo de AUC."
        )
        contexto.append(HumanMessage(content=inyeccion_reflexion))

    llm = obtener_llm().bind_tools(BIO_TOOLS)
    respuesta = llm.invoke(contexto)
    return {"messages": [respuesta]}


# ------------------------------------------------------------------------------
# 5. NODO 2: EVALUADOR HEURÍSTICO & CRITERIO DE PARSIMONIA CLÍNICA
# ------------------------------------------------------------------------------
def nodo_evaluador(state: AgentState) -> Dict[str, Any]:
    """
    Analiza la salida de las herramientas aplicando el Criterio de Parsimonia Clínica:
    prioriza soluciones con AUC >= corte clínico y la menor cantidad de genes.
    """
    k = state.get("iteration_count", 0) + 1
    mensajes = state.get("messages", [])
    target_auc = state.get("target_auc", 0.95)
    best_sol = state.get("best_solution", {})

    auc_actual = 0.0
    genes_actuales = []
    detalles_solucion = {}

    # Inspeccionar el último mensaje emitido (esperando respuesta de ToolMessage)
    for msg in reversed(mensajes):
        if isinstance(msg, ToolMessage):
            try:
                datos = json.loads(msg.content)
                if "metricas_reales" in datos:  # Salida monobjetivo (simLS)
                    auc_actual = float(datos["metricas_reales"].get("roc_auc_obtenido", 0.0))
                    genes_actuales = datos.get("panel_biomarcadores", {}).get("genes_seleccionados", [])
                    detalles_solucion = datos
                    break
                elif "solucion_recomendada" in datos:  # Salida multiobjetivo (zNSGA2-LS)
                    auc_actual = float(datos["solucion_recomendada"].get("roc_auc", 0.0))
                    genes_actuales = datos["solucion_recomendada"].get("biomarcadores_seleccionados", [])
                    detalles_solucion = datos
                    break
                elif "genes_retenidos_finales" in datos:  # Filtro estadístico
                    auc_actual = 0.85  # Valor basal tras filtrado
                    genes_actuales = datos.get("biomarcadores_top_seleccionados", [])
                    detalles_solucion = datos
                    break
            except Exception as e:
                logger.error(f"Error parseando resultado de herramienta: {e}")

    solucion_actual = {
        "intento": k,
        "auc": auc_actual,
        "n_genes": len(genes_actuales),
        "genes": genes_actuales,
        "detalles": detalles_solucion
    }

    # Actualizar la mejor solución observada históricamente (Criterio de Parsimonia)
    if not best_sol or (auc_actual > best_sol.get("auc", 0.0)):
        best_sol = solucion_actual
    elif abs(auc_actual - best_sol.get("auc", 0.0)) < 0.01 and len(genes_actuales) < best_sol.get("n_genes", 9999):
        # Mismo AUC aproximado pero con menor número de genes (mayor parsimonia)
        best_sol = solucion_actual

    cumple_corte = auc_actual >= target_auc
    parada_finita = k >= 3

    logger.info(
        f"[Evaluador] Intento k={k}/3 | AUC actual: {auc_actual:.4f} (Meta: >={target_auc}) | "
        f"Genes: {len(genes_actuales)} | Cumple corte: {cumple_corte}"
    )

    return {
        "iteration_count": k,
        "current_solution": solucion_actual,
        "best_solution": best_sol,
        "is_converged": cumple_corte or parada_finita
    }


# ------------------------------------------------------------------------------
# 6. NODO 3: REFLEXIÓN VERBAL (Episodic Self-Reflection)
# ------------------------------------------------------------------------------
def nodo_reflexion(state: AgentState) -> Dict[str, Any]:
    """
    Construye una crítica semántica formal identificando la causa del bajo rendimiento
    y sugiriendo ajustes específicos de hiperparámetros para la siguiente iteración.
    """
    sol = state.get("current_solution", {})
    target_auc = state.get("target_auc", 0.95)
    k = state.get("iteration_count", 1)

    prompt = f"""Analiza este resultado bioinformático insuficiente en el intento {k}/3:
- ROC-AUC alcanzado: {sol.get('auc', 0.0):.4f}
- ROC-AUC objetivo clínico: {target_auc:.4f}
- Genes seleccionados: {sol.get('n_genes', 0)}

Escribe una reflexión concisa (máximo 2 oraciones) indicando qué hiperparámetro de la metaheurística 
debe reajustarse (por ejemplo: aumentar número de generaciones, aumentar tamaño de población, o relajar el umbral de correlación en simLS) para escapar de óptimos locales."""

    llm = obtener_llm()
    reflexion_texto = llm.invoke(prompt).content.strip()
    logger.info(f" [Reflexión generada]: {reflexion_texto}")

    return {
        "reflections": state.get("reflections", []) + [reflexion_texto]
    }


# ------------------------------------------------------------------------------
# 7. NODO 4: SÍNTESIS Y REPORTE CLÍNICO FINAL
# ------------------------------------------------------------------------------
def nodo_reporte_final(state: AgentState) -> Dict[str, Any]:
    """Sintetiza la respuesta final explicando la convergencia y los biomarcadores identificados."""
    best = state.get("best_solution", {})
    target_auc = state.get("target_auc", 0.95)
    k = state.get("iteration_count", 1)
    reflections = state.get("reflections", [])

    prompt_cierre = f"""Genera un reporte clínico y técnico estructurado para el usuario con base en los resultados finales:
- Total de intentos realizados: {k}/3
- ROC-AUC de la mejor solución: {best.get('auc', 0.0):.4f} (Objetivo: {target_auc})
- Cantidad de biomarcadores seleccionados: {best.get('n_genes', 0)}
- Lista de biomarcadores identificados: {best.get('genes', [])[:15]}
- Reflexiones aplicadas durante el proceso: {reflections}

REGLAS DE RESPUESTA:
1. Indica con claridad si se alcanzó el corte clínico de parsimonia o si se alcanzó el límite de paradas (k=3).
2. Detalla el panel de biomarcadores seleccionados y su relevancia diagnóstica.
3. Mantén un tono profesional, riguroso y en idioma español."""

    llm = obtener_llm()
    respuesta_final = llm.invoke(prompt_cierre)
    return {"messages": [respuesta_final]}


# ------------------------------------------------------------------------------
# 8. RUTEO CONDICIONAL Y ENSAMBLE DEL GRAFO
# ------------------------------------------------------------------------------
def decidir_camino_post_actor(state: AgentState) -> str:
    """Verifica si el actor solicitó ejecutar una herramienta o si finalizó."""
    ultimo_mensaje = state["messages"][-1]
    if hasattr(ultimo_mensaje, "tool_calls") and ultimo_mensaje.tool_calls:
        return "ejecutar_tools"
    return "reporte"

def decidir_camino_post_evaluacion(state: AgentState) -> str:
    """Decide si continuar hacia la reflexión o cerrar el ciclo."""
    if state.get("is_converged", False):
        return "reporte"
    return "reflexionar"

def construir_grafo_reflexivo():
    """Compila el grafo de LangGraph con el ciclo de reflexión y parada finita."""
    workflow = StateGraph(AgentState)

    workflow.add_node("actor", nodo_actor)
    workflow.add_node("tools", ToolNode(BIO_TOOLS))
    workflow.add_node("evaluador", nodo_evaluador)
    workflow.add_node("reflexion", nodo_reflexion)
    workflow.add_node("reporte", nodo_reporte_final)

    workflow.set_entry_point("actor")

    workflow.add_conditional_edges(
        "actor",
        decidir_camino_post_actor,
        {
            "ejecutar_tools": "tools",
            "reporte": "reporte"
        }
    )

    workflow.add_edge("tools", "evaluador")

    workflow.add_conditional_edges(
        "evaluador",
        decidir_camino_post_evaluacion,
        {
            "reflexionar": "reflexion",
            "reporte": "reporte"
        }
    )

    workflow.add_edge("reflexion", "actor")
    workflow.add_edge("reporte", END)

    return workflow.compile()


# ------------------------------------------------------------------------------
# 9. CLI INTERACTIVO DE TERMINAL
# ------------------------------------------------------------------------------
class BioAgentReflexionOrchestrator:
    def __init__(self):
        self.grafo = construir_grafo_reflexivo()

    def consultar(self, consulta_usuario: str, target_auc: float = 0.95) -> str:
        estado_inicial: AgentState = {
            "messages": [HumanMessage(content=consulta_usuario)],
            "iteration_count": 0,
            "target_auc": target_auc,
            "current_solution": {},
            "best_solution": {},
            "reflections": [],
            "is_converged": False
        }

        resultado = self.grafo.invoke(estado_inicial)
        mensajes = resultado.get("messages", [])
        if mensajes:
            return mensajes[-1].content
        return "No se pudo obtener respuesta del agente."

def main():
    print("=" * 80)
    print("  AGENTICAI-FS — SEMANA 9: AGENTE CON REFLEXIÓN Y PARSIMONIA CLÍNICA")
    print("=" * 80)
    print("Escribe tu consulta médica/bioinformática o 'salir' para terminar.\n")

    try:
        orquestador = BioAgentReflexionOrchestrator()
        print("✔ Agente inicializado con éxito.\n")
    except Exception as e:
        logger.error(f"Error inicializando el orquestador: {e}")
        sys.exit(1)

    while True:
        try:
            entrada = input("\n [Usuario]: ").strip()
            if not entrada:
                continue
            if entrada.lower() in ["salir", "exit", "quit"]:
                print("Sesión finalizada. ¡Hasta luego!")
                break

            print("\n Procesando consulta con ciclo de reflexión (k <= 3)...")
            respuesta = orquestador.consultar(entrada)
            print(f"\n [AgenticAI-FS]:\n{respuesta}\n")

        except KeyboardInterrupt:
            print("\nInterrupción detectada. Cerrando sesión.")
            break
        except Exception as e:
            logger.error(f"Error durante la consulta: {e}")

if __name__ == "__main__":
    main()
