"""
agent/agent.py
Clinical AI agent using LangChain + FAISS RAG over clinical guidelines.
Answers clinical questions grounded in evidence-based knowledge.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

AGENT_DIR = Path(__file__).parent

# ── Try to import LangChain stack ────────────────────────────────────────────
try:
    from langchain_openai import ChatOpenAI
    from langchain.agents import AgentExecutor, create_openai_functions_agent
    from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain.tools import Tool
    from langchain.memory import ConversationBufferWindowMemory
    LANGCHAIN_OK = True
except ImportError:
    LANGCHAIN_OK = False

try:
    from agent.knowledge_base import ClinicalKnowledgeBase
    KB_OK = True
except ImportError:
    KB_OK = False


SYSTEM_PROMPT = """You are ClinicalMind, an AI clinical decision support assistant.
You help clinicians by answering questions grounded in clinical guidelines and evidence.

IMPORTANT SAFETY RULES:
1. Always remind users you are an AI assistant — NOT a replacement for clinical judgement.
2. Never provide specific drug dosages without noting they must be verified.
3. Always recommend consulting a specialist for complex or urgent cases.
4. Clearly state when evidence is limited or conflicting.
5. Flag any red-flag symptoms that require immediate escalation.

When answering:
- Ground answers in clinical guidelines (use the knowledge base tool).
- State the evidence grade (A/B/C) when available.
- Be concise but complete.
- End with: "Always verify with current clinical guidelines and local protocols."
"""


# ── Fallback agent (no OpenAI key needed) ────────────────────────────────────
class FallbackAgent:
    """Simple rule-based agent for demo when no LLM key is set."""

    RESPONSES = {
        "sepsis": (
            "Sepsis management (Surviving Sepsis Campaign 2021):\n"
            "• Hour-1 bundle: blood cultures × 2, broad-spectrum antibiotics, "
            "30 mL/kg IV crystalloid for hypotension/lactate ≥ 4 mmol/L, "
            "vasopressors if MAP < 65 mmHg.\n"
            "• Monitor lactate every 2h.\n"
            "• ICU consult recommended.\n\n"
            "⚠️ Always verify with current clinical guidelines and local protocols."
        ),
        "heart failure": (
            "Acute decompensated heart failure (ESC 2021):\n"
            "• IV loop diuretics (furosemide) — mainstay of therapy.\n"
            "• Non-invasive ventilation for respiratory distress.\n"
            "• BNP/NT-proBNP to guide therapy.\n"
            "• Echo within 48h.\n\n"
            "⚠️ Always verify with current clinical guidelines and local protocols."
        ),
        "diabetes": (
            "Inpatient hyperglycaemia (ADA 2024):\n"
            "• Target glucose: 140–180 mg/dL for most hospitalised patients.\n"
            "• Basal-bolus insulin preferred over sliding scale.\n"
            "• Monitor for hypoglycaemia (< 70 mg/dL).\n\n"
            "⚠️ Always verify with current clinical guidelines and local protocols."
        ),
    }
    DEFAULT = (
        "I can assist with clinical decision support questions.\n"
        "Try asking about: sepsis, heart failure, diabetes management, "
        "antibiotic choice, or risk stratification.\n\n"
        "⚠️ I am an AI assistant — always defer to clinical judgement and "
        "current local guidelines."
    )

    def query(self, question: str) -> dict:
        q_lower = question.lower()
        for keyword, response in self.RESPONSES.items():
            if keyword in q_lower:
                return {"answer": response, "sources": ["Clinical guideline database"]}
        return {"answer": self.DEFAULT, "sources": []}


# ── Full LangChain agent ─────────────────────────────────────────────────────
class ClinicalAgent:
    def __init__(self):
        self.use_fallback = not (LANGCHAIN_OK and os.getenv("OPENAI_API_KEY"))

        if self.use_fallback:
            print("ClinicalAgent: running in fallback mode (no OpenAI key found).")
            self._fallback = FallbackAgent()
            return

        self.kb = ClinicalKnowledgeBase() if KB_OK else None
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history", return_messages=True, k=5
        )

        tools = []
        if self.kb:
            tools.append(Tool(
                name="clinical_guidelines",
                func=lambda q: self.kb.query(q),
                description=(
                    "Search indexed clinical guidelines, protocols, and "
                    "evidence-based medicine documents. Use for treatment "
                    "protocols, drug info, diagnostic criteria."
                ),
            ))

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ])

        agent = create_openai_functions_agent(self.llm, tools, prompt)
        self.executor = AgentExecutor(
            agent=agent, tools=tools, memory=self.memory,
            verbose=True, max_iterations=3,
        )

    def query(self, question: str) -> dict:
        if self.use_fallback:
            return self._fallback.query(question)
        try:
            result = self.executor.invoke({"input": question})
            return {
                "answer":  result.get("output", ""),
                "sources": ["Clinical guidelines knowledge base"],
            }
        except Exception as e:
            return {"answer": f"Agent error: {str(e)}", "sources": []}


# ── Singleton ────────────────────────────────────────────────────────────────
_agent_instance = None

def get_agent() -> ClinicalAgent:
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = ClinicalAgent()
    return _agent_instance


if __name__ == "__main__":
    agent = get_agent()
    questions = [
        "What is the management of septic shock?",
        "How do I treat acute decompensated heart failure?",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        r = agent.query(q)
        print(f"A: {r['answer']}")
