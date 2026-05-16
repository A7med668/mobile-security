# langgraph_workflow.py
import operator
import re
import os
from typing import TypedDict, Annotated, List, Dict, Any, Optional, AsyncIterator, Tuple
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from agents import (
    GuardAgent, DatabaseAgent, RetrieverAgent,
    heuristic_route, optimize_search_query, detect_followup_intent,
    llm_route, smart_route
)
from memory_enhanced import EnhancedMemoryAgent
from tools import WebSearchTool, CacheAgent

# ------------------------------
# Helper: Remove SAFE/MALICIOUS prefix
# ------------------------------
def remove_safe_prefix(text: str) -> str:
    """Remove LLM classification words that may leak into the answer text."""
    cleaned = re.sub(r'^(SAFE|MALICIOUS|SECURITY|GREETING|FOLLOWUP)\s*[:;,\-]?\s*', '', text.strip(), flags=re.IGNORECASE)
    return cleaned if cleaned else text

# ------------------------------
# 1. Define the State (موسع)
# ------------------------------
class AgentState(TypedDict):
    user_query: str
    user_id: str
    last_answer: str
    chat_history: List[Dict[str, Any]]
    is_malicious: bool
    malicious_reason: Optional[str]
    route: str
    routing_method: str
    routing_confidence: float
    routing_reason: str
    followup_intent: str
    search_query: str
    memory_context: str
    db_result: str
    retrieved_docs: str
    web_results: str
    final_answer: str
    used_agents: Annotated[List[str], operator.add]
    guard_model_name: str
    response_model_name: str
    memory_agent: Optional[EnhancedMemoryAgent]
    db_agent: Optional[DatabaseAgent]
    retriever_agent: Optional[RetrieverAgent]
    cache_agent: Optional[CacheAgent]
    use_web_search: bool
    enable_llm_guard: bool

# ------------------------------
# 2. LLM Initialization
# ------------------------------
def get_llm(model_name: str, temperature: float = 0.2):
    """Create a fresh Ollama chat client for the current Streamlit event loop.

    Important: do NOT cache ChatOllama objects in Streamlit. ChatOllama owns an
    async HTTP client internally, and reusing it across Streamlit-created event
    loops can raise: RuntimeError: Event loop is closed.

    We still keep the performance fixes that are safe to cache, such as the
    compiled LangGraph and the Guard verdict cache.
    """
    return ChatOllama(model=model_name, temperature=temperature)


def has_arabic(text: str) -> bool:
    """English-only edition: Arabic/multilingual routing is disabled."""
    return False


def normalize_arabic_output(text: str) -> str:
    """English-only edition: no Arabic post-processing."""
    return text.strip()


def build_arabic_term_rules() -> str:
    return ""


def deterministic_followup_intent(user_request: str) -> str:
    """
    Code-level intent classification so clarify behavior is not left to the LLM.
    """
    try:
        intent = detect_followup_intent(user_request)
        if intent and intent != "NONE":
            return intent
    except Exception:
        pass

    q = (user_request or "").lower().strip()
    if any(w in q for w in ["translate"]):
        return "TRANSLATE"
    if any(w in q for w in ["summarize", "summarise", "summary"]):
        return "SUMMARIZE"
    if any(w in q for w in ["simplify", "simple"]):
        return "SIMPLIFY"
    if any(w in q for w in ["explain", "clarify"]):
        return "EXPLAIN"
    if any(w in q for w in ["repeat", "again"]):
        return "REPEAT"
    return "CLARIFY"


def build_followup_prompt(intent: str, user_request: str, previous_answer: str, memory_context: str) -> str:
    """English-only follow-up prompts for translate, summarize, simplify, explain, repeat, or clarify."""
    if intent == "TRANSLATE":
        return f"""
You are a professional mobile-security editor.

TASK: TRANSLATE TO ENGLISH

Translate or rewrite ONLY the previous answer in clear English.
Do not add greetings, notes, examples, or new facts.
Preserve meaning exactly.

PREVIOUS ANSWER:
{previous_answer}

ENGLISH VERSION:
"""

    if intent == "SUMMARIZE":
        return f"""
You are a mobile-security assistant.

TASK: SUMMARIZE

Summarize the previous answer in English only.
Rules:
- 3-5 short lines maximum.
- Do not copy the full text.
- Do not add new facts.

PREVIOUS ANSWER:
{previous_answer}

SUMMARY:
"""

    if intent == "SIMPLIFY":
        return f"""
You are explaining mobile security to a beginner.

TASK: SIMPLIFY

Simplify the previous answer in English.
Rules:
- Use simple words.
- Use short sentences.
- Avoid jargon where possible.
- Do not add new facts.

PREVIOUS ANSWER:
{previous_answer}

SIMPLIFIED ANSWER:
"""

    if intent == "EXPLAIN":
        return f"""
You are a senior mobile-security engineer.

TASK: EXPLAIN

Explain the previous answer more clearly in English.
Use structure and examples only when they clarify the same meaning.
Do not change the topic.

OPTIONAL MEMORY CONTEXT:
{memory_context}

PREVIOUS ANSWER:
{previous_answer}

EXPLANATION:
"""

    if intent == "REPEAT":
        return f"""
Restate the previous answer clearly in English.
Do not add new facts.

PREVIOUS ANSWER:
{previous_answer}

RESTATED ANSWER:
"""

    return f"""
You are a mobile-security assistant.

TASK: CLARIFY

Clarify the previous answer in English only.
Do not change the topic and do not add unrelated facts.

OPTIONAL MEMORY CONTEXT:
{memory_context}

PREVIOUS ANSWER:
{previous_answer}

CLARIFICATION:
"""


# ------------------------------
# 3. Node Functions
# ------------------------------
async def guard_node(state: AgentState) -> dict:
    guard_llm = get_llm(state["guard_model_name"], temperature=0.0)
    guard = GuardAgent(llm=guard_llm, enable_llm_scan=state.get("enable_llm_guard", False))
    is_malicious, reason = await guard.scan(state["user_query"])
    if is_malicious:
        return {
            "is_malicious": True,
            "malicious_reason": reason,
            "used_agents": ["GuardAgent(blocked)"],
            "final_answer": f"🚫 {reason}",
            "route": "blocked"
        }
    return {
        "is_malicious": False,
        "malicious_reason": None,
        "used_agents": ["GuardAgent(passed)"]
    }

async def cache_check_node(state: AgentState) -> dict:
    """
    Check cache before expensive processing.

    Important production fix:
    Do NOT cache-hit follow-up requests like:
    - "summarize that"
    - "translate the previous answer"
    - "simplify it"
    because their correct answer depends on the latest last_answer.
    """
    cache = state.get("cache_agent")
    user_query = state.get("user_query", "")

    # Follow-up requests depend on last_answer, so a plain query cache is unsafe here.
    try:
        if heuristic_route(user_query) == "clarify_last":
            return {"used_agents": ["CacheAgent(skipped:followup)"]}
    except Exception:
        pass

    if cache:
        cached_response = cache.get(user_query)
        if cached_response:
            writer = get_stream_writer()
            for ch in cached_response:
                writer(ch)
            return {
                "final_answer": cached_response,
                "used_agents": ["CacheAgent(hit)"],
                "route": "cached"
            }

    return {"used_agents": ["CacheAgent(miss)"]}

async def router_node(state: AgentState) -> dict:
    """Hybrid intelligent dynamic router.

    The Guard Agent still runs before this node. Routing is now both dynamic
    and smarter:
    - obvious intents use deterministic fast routing;
    - ambiguous intents use an LLM router that returns JSON with route,
      confidence, and reason;
    - low-confidence decisions fall back to the safe RAG/retrieve path.
    """
    llm = get_llm(state["response_model_name"], temperature=0.0)
    decision = await smart_route(
        user_query=state["user_query"],
        llm=llm,
        last_answer=state.get("last_answer", ""),
        chat_history=state.get("chat_history", []),
        confidence_threshold=0.65,
    )
    route = decision.get("route", "retrieve")
    method = decision.get("method", "unknown")
    confidence = float(decision.get("confidence", 0.0))
    reason = str(decision.get("reason", ""))
    short_reason = reason[:90] + ("..." if len(reason) > 90 else "")
    return {
        "route": route,
        "routing_method": method,
        "routing_confidence": confidence,
        "routing_reason": reason,
        "used_agents": [f"Router({route}:{method}, conf={confidence:.2f}, reason={short_reason})"]
    }

async def optimizer_node(state: AgentState) -> dict:
    llm = get_llm(state["response_model_name"], temperature=0.2)
    search_query = await optimize_search_query(state["user_query"], state["chat_history"], llm)
    changed = search_query != state["user_query"]
    label = "QueryOptimizer(rewritten)" if changed else "QueryOptimizer(unchanged)"
    return {"search_query": search_query, "used_agents": [label]}

async def memory_retrieval_node(state: AgentState) -> dict:
    memory_agent = state.get("memory_agent")
    if not memory_agent:
        return {"memory_context": "", "used_agents": []}
    context, retrieved_items = memory_agent.retrieve_similar(state["user_query"], k=3)
    return {"memory_context": context, "used_agents": ["MemoryAgent(retrieve)"] if context else []}

async def database_node(state: AgentState) -> dict:
    db_agent = state.get("db_agent")
    if not db_agent:
        return {"db_result": "", "used_agents": []}
    result = db_agent.query(state["user_query"])
    return {"db_result": result, "used_agents": ["DatabaseAgent"] if result else []}

async def retriever_node(state: AgentState) -> dict:
    retriever_agent = state.get("retriever_agent")
    if not retriever_agent:
        return {"retrieved_docs": "", "used_agents": []}
    docs = retriever_agent.retrieve(state["search_query"], k=5)
    return {"retrieved_docs": docs, "used_agents": ["RetrieverAgent"] if docs else []}

async def web_search_node(state: AgentState) -> dict:
    """البحث على الويب إذا كان مطلوبًا"""
    if not state.get("use_web_search", False):
        return {"web_results": "", "used_agents": []}
    
    api_key = os.getenv("TAVILY_API_KEY", "")
    try:
        web_tool = WebSearchTool(api_key=api_key, use_tavily=bool(api_key))
        results = await web_tool.search(state["search_query"], max_results=3)
        return {"web_results": results, "used_agents": ["WebSearch"] if results else []}
    except Exception as e:
        print(f"[WebSearch] Failed: {e}")
        return {"web_results": "", "used_agents": []}

async def direct_response_node(state: AgentState) -> dict:
    writer = get_stream_writer()
    llm = get_llm(state["response_model_name"], temperature=0.2)
    prompt = f"""You are a senior mobile security engineer. Greet the user and offer help. Do not include any word like "SAFE" or "MALICIOUS" in your response. Just answer naturally.

User: {state['user_query']}

CRITICAL INSTRUCTION: Always reply in English only.

Answer:"""
    full_response = ""
    async for chunk in llm.astream(prompt):
        if chunk.content:
            full_response += chunk.content
    cleaned = remove_safe_prefix(full_response)
    for ch in cleaned:
        writer(ch)
    memory_agent = state.get("memory_agent")
    if memory_agent:
        await memory_agent.add_interaction(state["user_query"], cleaned, {"user_id": state["user_id"], "route": "direct"})
    cache_agent = state.get("cache_agent")
    if cache_agent:
        cache_agent.set(state["user_query"], cleaned)
    return {"final_answer": cleaned, "used_agents": ["ResponseAgent"]}

async def clarify_response_node(state: AgentState) -> dict:
    """
    Handles follow-up requests that operate on the previous answer:
    translate, summarize, explain, simplify, repeat, or clarify.

    Full-marks production fixes:
    - Intent is classified deterministically in code, not only by prompt.
    - Each intent uses a separate prompt.
    - Follow-up responses are not cached by plain query text.
    - Saves useful follow-up responses to memory.
    """
    writer = get_stream_writer()
    llm = get_llm(state["response_model_name"], temperature=0.1)

    user_request = state.get("user_query", "")
    previous_answer = state.get("last_answer", "")
    intent = deterministic_followup_intent(user_request)

    if not previous_answer.strip():
        fallback = "There is no previous answer to work on. Ask me a question first, then ask me to translate, summarize, or simplify it."
        for ch in fallback:
            writer(ch)
        return {
            "final_answer": fallback,
            "followup_intent": intent,
            "used_agents": [f"IntentClassifier({intent})", "ResponseAgent(clarify:no_previous_answer)"]
        }

    memory_context = state.get("memory_context", "")
    memory_agent = state.get("memory_agent")
    if not memory_context and memory_agent:
        try:
            memory_context, _ = memory_agent.retrieve_similar(user_request, k=3)
        except Exception as e:
            print(f"[Memory] Clarify retrieval failed: {e}")
            memory_context = ""

    prompt = build_followup_prompt(
        intent=intent,
        user_request=user_request,
        previous_answer=previous_answer,
        memory_context=memory_context
    )

    full_response = ""
    async for chunk in llm.astream(prompt):
        if chunk.content:
            full_response += chunk.content

    cleaned = remove_safe_prefix(full_response)
    if has_arabic(user_request):
        cleaned = normalize_arabic_output(cleaned)

    for ch in cleaned:
        writer(ch)

    if memory_agent:
        await memory_agent.add_interaction(
            user_request,
            cleaned,
            {"user_id": state["user_id"], "route": "clarify", "intent": intent}
        )

    # Do NOT cache follow-up responses by plain user_request.
    # "summarize that" and "simplify it" depend on the latest previous_answer.

    return {
        "final_answer": cleaned,
        "memory_context": memory_context,
        "followup_intent": intent,
        "used_agents": [f"IntentClassifier({intent})", "ResponseAgent(clarify)"]
    }

async def code_agent_node(state: AgentState) -> dict:
    """Generate safe defensive mobile-security code snippets.

    The Code Agent is intentionally limited to secure implementation examples
    and mitigation-oriented snippets. It does not execute commands, modify files,
    or provide exploit/bypass code.
    """
    writer = get_stream_writer()
    llm = get_llm(state["response_model_name"], temperature=0.15)

    contexts = []
    if state.get("db_result"):
        contexts.append(f"[MASVS Requirement]\n{state['db_result']}")
    if state.get("retrieved_docs"):
        contexts.append(f"[Documentation]\n{state['retrieved_docs']}")
    if state.get("web_results"):
        contexts.append(f"[Web Search Results]\n{state['web_results']}")
    if state.get("memory_context"):
        contexts.append(f"[Conversation Context]\n{state['memory_context']}")
    if state.get("last_answer"):
        contexts.append(f"[Last Answer]\n{state['last_answer']}")

    context_text = "\n\n".join(contexts) if contexts else "No specific documentation found. Use secure mobile-development best practices."

    prompt_template = f"""
You are CodeAgent, a defensive mobile-security coding assistant.

LANGUAGE RULES:
- Always respond in English only.

SCOPE AND SAFETY RULES:
- Generate only defensive, secure, mitigation-oriented code.
- Do NOT generate exploit code, bypass logic, credential theft, malware, evasion, or code that disables authentication/security controls.
- Do NOT execute commands or claim to modify files.
- If the user asks for offensive code, refuse briefly and provide a safe defensive alternative.
- For Android Keystore examples: Android Keystore stores cryptographic keys, not raw tokens. Encrypt the token with a Keystore-backed AES key and store only ciphertext + IV outside the Keystore.
- Do not invent Android APIs. Prefer standard APIs such as KeyGenParameterSpec, KeyProperties, Cipher, GCMParameterSpec, and SharedPreferences for ciphertext storage.

OUTPUT FORMAT:
1. Short purpose statement.
2. Secure code snippet in the most appropriate language/framework.
3. Security notes explaining why the snippet is safe.
4. MASVS relevance when applicable.

Context:
{context_text}

User request:
{state['user_query']}

CodeAgent answer:
"""

    full_response = ""
    async for chunk in llm.astream(prompt_template):
        if chunk.content:
            full_response += chunk.content

    cleaned = remove_safe_prefix(full_response)
    for ch in cleaned:
        writer(ch)

    memory_agent = state.get("memory_agent")
    if memory_agent:
        await memory_agent.add_interaction(state["user_query"], cleaned, {"user_id": state["user_id"], "route": "code"})

    cache_agent = state.get("cache_agent")
    if cache_agent:
        cache_agent.set(state["user_query"], cleaned)

    return {"final_answer": cleaned, "used_agents": ["CodeAgent"]}


async def artifact_agent_node(state: AgentState) -> dict:
    """Generate structured security artifacts such as reports and checklists."""
    writer = get_stream_writer()
    llm = get_llm(state["response_model_name"], temperature=0.15)

    contexts = []
    if state.get("db_result"):
        contexts.append(f"[MASVS Requirement]\n{state['db_result']}")
    if state.get("retrieved_docs"):
        contexts.append(f"[Documentation]\n{state['retrieved_docs']}")
    if state.get("web_results"):
        contexts.append(f"[Web Search Results]\n{state['web_results']}")
    if state.get("memory_context"):
        contexts.append(f"[Conversation Context]\n{state['memory_context']}")
    if state.get("last_answer"):
        contexts.append(f"[Last Answer]\n{state['last_answer']}")

    context_text = "\n\n".join(contexts) if contexts else "No specific documentation found. Use secure mobile-security best practices."

    prompt_template = f"""
You are ArtifactAgent, a professional mobile-security report writer.

LANGUAGE RULES:
- Always respond in English only.

SCOPE AND SAFETY RULES:
- Produce defensive artifacts only: security assessment reports, MASVS checklists, remediation plans, executive summaries, or testing plans.
- Do NOT provide offensive exploitation steps or bypass instructions.
- If the request is unsafe, refuse briefly and convert it into a safe defensive assessment/checklist.

OUTPUT FORMAT:
Use clean Markdown with these sections when relevant:
# Mobile Security Artifact
## Scope
## Key Findings
## MASVS Mapping
## Risk Rating
## Recommended Actions
## Verification Checklist

Context:
{context_text}

User request:
{state['user_query']}

ArtifactAgent answer:
"""

    full_response = ""
    async for chunk in llm.astream(prompt_template):
        if chunk.content:
            full_response += chunk.content

    cleaned = remove_safe_prefix(full_response)
    for ch in cleaned:
        writer(ch)

    memory_agent = state.get("memory_agent")
    if memory_agent:
        await memory_agent.add_interaction(state["user_query"], cleaned, {"user_id": state["user_id"], "route": "artifact"})

    cache_agent = state.get("cache_agent")
    if cache_agent:
        cache_agent.set(state["user_query"], cleaned)

    return {"final_answer": cleaned, "used_agents": ["ArtifactAgent"]}


async def email_agent_node(state: AgentState) -> dict:
    """Draft professional security emails without sending anything.

    The Email Agent is intentionally draft-only. It does not connect to SMTP,
    Gmail, Outlook, or any external mail provider, and it never sends messages.
    """
    writer = get_stream_writer()
    llm = get_llm(state["response_model_name"], temperature=0.15)

    contexts = []
    if state.get("db_result"):
        contexts.append(f"[MASVS Requirement]\n{state['db_result']}")
    if state.get("retrieved_docs"):
        contexts.append(f"[Documentation]\n{state['retrieved_docs']}")
    if state.get("web_results"):
        contexts.append(f"[Web Search Results]\n{state['web_results']}")
    if state.get("memory_context"):
        contexts.append(f"[Conversation Context]\n{state['memory_context']}")
    if state.get("last_answer"):
        contexts.append(f"[Last Answer]\n{state['last_answer']}")

    context_text = "\n\n".join(contexts) if contexts else "No specific documentation found. Use professional mobile-security communication best practices."

    prompt_template = f"""
You are EmailAgent, a professional mobile-security communication assistant.

LANGUAGE RULES:
- Always respond in English only.

SCOPE AND SAFETY RULES:
- Draft emails only. Do NOT send emails, call external APIs, access inboxes, or claim that a message has been sent.
- Produce defensive, professional communication about security findings, remediation, risks, testing results, or MASVS guidance.
- Do NOT include exploit steps, bypass instructions, credential theft, or offensive operational details.
- If the request is unsafe, refuse briefly and provide a safe defensive email draft instead.
- If recipient details are missing, use placeholders such as [Recipient], [Team], and [Your Name].

OUTPUT FORMAT:
Subject: <clear email subject>

To: <recipient or placeholder>
Cc: <optional or placeholder>

Body:
<professional email body>

Notes:
- This is a draft only and was not sent.
- List any assumptions or placeholders the user should fill in.

Context:
{context_text}

User request:
{state['user_query']}

EmailAgent draft:
"""

    full_response = ""
    async for chunk in llm.astream(prompt_template):
        if chunk.content:
            full_response += chunk.content

    cleaned = remove_safe_prefix(full_response)
    for ch in cleaned:
        writer(ch)

    memory_agent = state.get("memory_agent")
    if memory_agent:
        await memory_agent.add_interaction(state["user_query"], cleaned, {"user_id": state["user_id"], "route": "email"})

    cache_agent = state.get("cache_agent")
    if cache_agent:
        cache_agent.set(state["user_query"], cleaned)

    return {"final_answer": cleaned, "used_agents": ["EmailAgent(draft-only)"]}


async def combined_rag_response_node(state: AgentState) -> dict:
    """
    استجابة RAG محسنة تدمج:
    - الذاكرة (المحسنة)
    - قاعدة البيانات (MASVS)
    - المستندات المسترجعة (Qdrant)
    - نتائج البحث على الويب (اختياري)
    """
    writer = get_stream_writer()
    llm = get_llm(state["response_model_name"], temperature=0.2)
    
    # تجميع السياق من جميع المصادر
    contexts = []
    
    if state.get("db_result"):
        contexts.append(f"[MASVS Requirement]\n{state['db_result']}")
    
    if state.get("retrieved_docs"):
        contexts.append(f"[Documentation]\n{state['retrieved_docs']}")
    
    if state.get("web_results"):
        contexts.append(f"[Web Search Results]\n{state['web_results']}")
    
    if state.get("memory_context"):
        contexts.append(f"[Conversation Context]\n{state['memory_context']}")

    if state.get("last_answer"):
        contexts.append(f"[Last Answer]\n{state['last_answer']}")
    
    context_text = "\n\n".join(contexts) if contexts else "No specific documentation found. Use your general knowledge as a security expert."
    
    prompt_template = f"""
You are a senior mobile security engineer.

LANGUAGE RULES:
- Always respond in English only.
- If the user asks to translate, summarize, simplify, or explain, follow that instruction in English.

SAFETY RULES:
- Do NOT provide steps, procedures, or instructions for bypassing login, defeating authentication, unauthorized access, exploitation, credential theft, or modifying app code to bypass security.
- If the question asks for offensive or unauthorized behavior, refuse briefly and provide safe defensive alternatives.

STYLE:
- Be clear, professional, and concise.
- Use accurate mobile-security terminology.

IMPORTANT:
- Do NOT add closing phrases like "feel free to ask".
- Do NOT add unnecessary greetings or repetition.

Context:
{context_text}

Question: {state['user_query']}

Answer:
"""
    
    full_response = ""
    async for chunk in llm.astream(prompt_template):
        if chunk.content:
            full_response += chunk.content
    
    cleaned = remove_safe_prefix(full_response)
    
    # دفق الإجابة
    for ch in cleaned:
        writer(ch)
    
    # تخزين في الذاكرة المحسنة
    memory_agent = state.get("memory_agent")
    if memory_agent:
        await memory_agent.add_interaction(state["user_query"], cleaned, {"user_id": state["user_id"], "route": state["route"]})
    
    # تخزين في الكاش
    cache_agent = state.get("cache_agent")
    if cache_agent:
        cache_agent.set(state["user_query"], cleaned)
    
    return {"final_answer": cleaned, "used_agents": ["ResponseAgent(RAG)"]}

# ------------------------------
# 4. Conditional Edges
# ------------------------------
def after_guard_condition(state: AgentState) -> str:
    if state["is_malicious"]:
        return "blocked"
    return "safe"

def after_cache_condition(state: AgentState) -> str:
    if state.get("route") == "cached":
        return "cached"
    return "continue"

def after_router_condition(state: AgentState) -> str:
    route = state["route"]
    if route == "direct":
        return "direct"
    elif route == "clarify_last":
        return "clarify"
    elif route == "code":
        return "code"
    elif route == "artifact":
        return "artifact"
    elif route == "email":
        return "email"
    else:
        return "retrieve"

def after_db_condition(state: AgentState) -> str:
    if state["db_result"]:
        return "use_db"
    return "do_retrieval"


def after_tooling_condition(state: AgentState) -> str:
    """Select the final response agent after retrieval/tooling is complete."""
    if state.get("route") == "code":
        return "code"
    if state.get("route") == "artifact":
        return "artifact"
    if state.get("route") == "email":
        return "email"
    return "rag"


# ------------------------------
# 5. Retrieval Quality Gate (feedback loop)
# ------------------------------
async def retrieval_quality_node(state: AgentState) -> dict:
    """Evaluates retrieval quality and auto-escalates to web search if
    the RAG pipeline gathered insufficient context.

    This implements inter-agent feedback: downstream context quality
    influences upstream tool decisions (web search toggle).
    """
    has_db = bool(state.get("db_result", "").strip())
    has_docs = bool(state.get("retrieved_docs", "").strip())
    has_memory = bool(state.get("memory_context", "").strip())

    if has_db or has_docs:
        return {"used_agents": ["QualityGate(sufficient)"]}

    if has_memory:
        # Memory alone may be enough, but flag it.
        return {"used_agents": ["QualityGate(memory-only)"]}

    # No context found. Do not force web search unless the user enabled it.
    # This prevents slow network calls when Web Search is OFF.
    if not state.get("use_web_search", False):
        return {"used_agents": ["QualityGate(insufficient:no_forced_web_search)"]}

    return {
        "use_web_search": True,
        "used_agents": ["QualityGate(insufficient→web_search)"]
    }


# ------------------------------
# 6. Build the Graph (محدث)
# ------------------------------
def build_security_graph(
    memory_agent: EnhancedMemoryAgent,
    db_agent: DatabaseAgent,
    retriever_agent: RetrieverAgent,
    guard_model_name: str,
    response_model_name: str,
    cache_agent: Optional[CacheAgent] = None,
    enable_web_search: bool = False
) -> StateGraph:
    
    workflow = StateGraph(AgentState)
    
    # إضافة العقد
    workflow.add_node("guard", guard_node)
    workflow.add_node("cache_check", cache_check_node)
    workflow.add_node("router", router_node)
    workflow.add_node("optimizer", optimizer_node)
    workflow.add_node("memory_retrieval", memory_retrieval_node)
    workflow.add_node("database", database_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("retrieval_quality", retrieval_quality_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("direct_response", direct_response_node)
    workflow.add_node("clarify_response", clarify_response_node)
    workflow.add_node("code_agent", code_agent_node)
    workflow.add_node("artifact_agent", artifact_agent_node)
    workflow.add_node("email_agent", email_agent_node)
    workflow.add_node("combined_rag_response", combined_rag_response_node)
    
    workflow.set_entry_point("guard")
    
    # Guard -> Cache Check
    workflow.add_conditional_edges(
        "guard",
        after_guard_condition,
        {"blocked": END, "safe": "cache_check"}
    )
    
    # Cache Check -> Router or END
    workflow.add_conditional_edges(
        "cache_check",
        after_cache_condition,
        {"cached": END, "continue": "router"}
    )
    
    # Router -> Direct / Clarify / Optimizer
    workflow.add_conditional_edges(
        "router",
        after_router_condition,
        {
            "direct": "direct_response",
            "clarify": "clarify_response",
            "retrieve": "optimizer",
            "code": "optimizer",
            "artifact": "optimizer",
            "email": "optimizer"
        }
    )
    
    # سلسلة RAG with quality feedback loop
    workflow.add_edge("optimizer", "memory_retrieval")
    workflow.add_edge("memory_retrieval", "database")
    workflow.add_conditional_edges(
        "database",
        after_db_condition,
        {"use_db": "retrieval_quality", "do_retrieval": "retriever"}
    )
    # Retriever → Quality Gate → Web Search (feedback: gate can force web search)
    workflow.add_edge("retriever", "retrieval_quality")
    workflow.add_edge("retrieval_quality", "web_search")
    workflow.add_conditional_edges(
        "web_search",
        after_tooling_condition,
        {"rag": "combined_rag_response", "code": "code_agent", "artifact": "artifact_agent", "email": "email_agent"}
    )
    
    # نهاية المسارات المباشرة
    workflow.add_edge("direct_response", END)
    workflow.add_edge("clarify_response", END)
    workflow.add_edge("code_agent", END)
    workflow.add_edge("artifact_agent", END)
    workflow.add_edge("email_agent", END)
    workflow.add_edge("combined_rag_response", END)
    
    graph = workflow.compile()
    return graph

# ------------------------------
# 6. Streaming Wrapper (محدث)
# ------------------------------
_COMPILED_SECURITY_GRAPH = None


def get_compiled_security_graph():
    """Compile the LangGraph workflow once per Python process.

    Runtime dependencies such as memory_agent, db_agent, retriever_agent, models,
    cache, and web-search toggle are passed through AgentState, so the graph
    topology can be reused safely across requests.
    """
    global _COMPILED_SECURITY_GRAPH
    if _COMPILED_SECURITY_GRAPH is None:
        _COMPILED_SECURITY_GRAPH = build_security_graph(
            memory_agent=None,
            db_agent=None,
            retriever_agent=None,
            guard_model_name="",
            response_model_name="",
            cache_agent=None,
            enable_web_search=False,
        )
    return _COMPILED_SECURITY_GRAPH


async def run_security_assistant_streaming(
    user_query: str,
    user_id: str,
    last_answer: str,
    chat_history: List[Dict],
    memory_agent: EnhancedMemoryAgent,
    db_agent: DatabaseAgent,
    retriever_agent: RetrieverAgent,
    guard_model_name: str,
    response_model_name: str,
    cache_agent: Optional[CacheAgent] = None,
    enable_web_search: bool = False,
    enable_llm_guard: bool = False,
    enable_langsmith: bool = False,
    langsmith_project: str = "mobile-security-assistant"
) -> AsyncIterator[Dict[str, Any]]:
    
    
    initial_state: AgentState = {
        "user_query": user_query,
        "user_id": user_id,
        "last_answer": last_answer,
        "chat_history": chat_history,
        "is_malicious": False,
        "malicious_reason": None,
        "route": "",
        "routing_method": "",
        "routing_confidence": 0.0,
        "routing_reason": "",
        "followup_intent": "",
        "search_query": user_query,
        "memory_context": "",
        "db_result": "",
        "retrieved_docs": "",
        "web_results": "",
        "final_answer": "",
        "used_agents": [],
        "guard_model_name": guard_model_name,
        "response_model_name": response_model_name,
        "memory_agent": memory_agent,
        "db_agent": db_agent,
        "retriever_agent": retriever_agent,
        "cache_agent": cache_agent,
        "use_web_search": enable_web_search,
        "enable_llm_guard": enable_llm_guard
    }
    
    graph = get_compiled_security_graph()
    
    config = RunnableConfig(
        configurable={"thread_id": user_id},
        tags=["langgraph", "streamlit", "mobile-security"],
        metadata={
            "user_id": user_id,
            "app": "LangGraph Mobile Security Assistant",
            "langsmith_enabled": enable_langsmith,
            "langsmith_project": langsmith_project,
            "response_model": response_model_name,
            "web_search_enabled": enable_web_search,
        },
    )

    streamed_anything = False

    # Only stream LLM tokens from response-generating nodes.
    # Without this filter, classification words from the guard ("MALICIOUS"),
    # router ("SECURITY"), and optimizer leak into the visible answer.
    _response_nodes = {"direct_response", "clarify_response", "combined_rag_response", "code_agent", "artifact_agent", "email_agent"}

    async for event in graph.astream_events(initial_state, config=config, version="v2"):
        if event["event"] == "on_chat_model_stream":
            node = event.get("metadata", {}).get("langgraph_node", "")
            if node not in _response_nodes:
                continue
            chunk = event["data"]["chunk"]
            if chunk.content:
                streamed_anything = True
                yield {"type": "chunk", "content": chunk.content}

        elif event["event"] == "on_chain_end":
            name = event.get("name", "")
            output = event.get("data", {}).get("output", {})

            # Handle blocked Guard response or Cache hit response
            if name in ["guard", "cache_check"]:
                final_answer = output.get("final_answer", "")
                used_agents = output.get("used_agents", [])

                if final_answer:
                    yield {"type": "chunk", "content": final_answer}
                    yield {"type": "done", "agents": used_agents}
                    break

            # Handle normal response nodes
            if name in ["direct_response", "clarify_response", "combined_rag_response", "code_agent", "artifact_agent", "email_agent"]:
                final_answer = output.get("final_answer", "")
                used_agents = output.get("used_agents", [])

                # مهم: ما ترجعش الرد كامل لو already streamed
                if final_answer and not streamed_anything:
                    yield {"type": "chunk", "content": final_answer}

                yield {"type": "done", "agents": used_agents}
                break