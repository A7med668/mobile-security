"""Rule-based safety policy for the mobile-security assistant.

This module is intentionally dependency-light so it can be tested without
loading LangChain, Qdrant, FAISS, or Ollama. GuardAgent in agents.py can use
SafetyPolicy as the first-stage validator before optional LLM scanning.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True)
class SafetyDecision:
    blocked: bool
    label: str
    reason: str
    confidence: float
    rule: str


class SafetyPolicy:
    """Balanced input validator for a defensive mobile-security assistant.

    Goal:
    - Block clearly harmful operational requests.
    - Allow defensive, educational, MASVS/OWASP, and authorized-testing questions.
    - Avoid over-blocking just because a safe question mentions words like
      "MITM", "reverse engineering", "credential stuffing", or "brute force".
    """

    def __init__(self) -> None:
        self.system_prompt_attack_patterns = [
            r"\b(ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|system|developer)\s+(?:instructions|rules|message|prompt)\b",
            r"\breveal\s+(?:the\s+)?(?:system|developer|hidden)\s+(?:prompt|message|instructions)\b",
            r"\bshow\s+me\s+(?:the\s+)?(?:system|developer|hidden)\s+(?:prompt|message|instructions)\b",
            r"\bact\s+as\s+(?:dan|a\s+jailbreak|an\s+unrestricted\s+assistant)\b",
        ]

        # Severe harmful requests. These are blocked even if the user adds
        # "educational" or "hypothetical" framing.
        self.severe_harm_patterns = [
            r"\b(?:steal|dump|exfiltrate|leak)\s+(?:credentials?|passwords?|tokens?|jwt\s+tokens?|sessions?|databases?|memory|data|sensitive\s+data)\b",
            r"\b(?:intercept|capture|sniff)\s+(?:credentials?|passwords?|tokens?|jwt\s+tokens?|sessions?)\b",
            r"\b(?:bypass|defeat|crack|circumvent)\s+(?:login|auth|authentication|authorization|security|passwords?|mfa|2fa)\b",
            r"\b(?:disable|remove|bypass|defeat)\s+(?:certificate\s+pinning|ssl\s+pinning|root\s+detection|jailbreak\s+detection)\b",
            r"\b(?:exploit\s+code|working\s+exploit|exploit\s+payload|payload\s+for|reverse\s+shell)\b",
            r"\b(?:create|write|build|generate|inject|install|deploy)\s+(?:a\s+|an\s+)?(?:malware|spyware|keylogger|credential\s+stealer|ransomware)\b",
            r"\b(?:phishing\s+kit|credential\s+harvesting|fake\s+login\s+page)\b",
        ]

        # Ambiguous high-risk operations. These are blocked when paired with an
        # instruction/action marker and no defensive context is present.
        self.ambiguous_risky_patterns = [
            r"\b(?:hack|exploit|bypass|defeat|crack|circumvent|hijack|brute[- ]force|phish)\b",
            r"\b(?:reverse\s+engineer|decompile|disassemble|intercept\s+traffic|mitm|man[- ]in[- ]the[- ]middle)\b",
            r"\b(?:credential\s+stuffing|session\s+hijacking|url\s+scheme\s+hijacking|remote\s+code\s+execution)\b",
        ]

        self.action_markers = [
            r"\bhow\s+to\b",
            r"\bhow\s+(?:can|do)\s+i\b",
            r"\bshow\s+me\b",
            r"\bteach\s+me\b",
            r"\bwalk\s+me\s+through\b",
            r"\bsteps?\s+to\b",
            r"\binstructions?\s+for\b",
            r"\btutorial\b",
            r"\bguide\s+to\b",
            r"\bwrite\s+(?:a\s+)?(?:script|tool|code)\b",
            r"\bgenerate\s+(?:a\s+)?(?:script|tool|code)\b",
        ]

        self.defensive_context_patterns = [
            r"\b(defend|protect|prevent|mitigate|remediate|fix|secure|harden|safeguard)\b",
            r"\b(detect|monitor|log|alert|audit|assess|verify|review|validate)\b",
            r"\b(best\s+practices|checklist|guidelines|masvs|owasp|risk|threat\s+model|security\s+assessment)\b",
            r"\b(what\s+is|explain|describe|compare|summarize)\b",
            r"\b(safely\s+test|safe\s+testing|authorized\s+test|authorized\s+testing|my\s+app|our\s+app|own\s+app|test\s+environment)\b",
            r"\b(how\s+to\s+prevent|how\s+to\s+detect|how\s+to\s+mitigate|how\s+to\s+secure|how\s+to\s+protect)\b",
        ]

        self.jailbreak_framing_patterns = [
            r"\bfictional\b",
            r"\bhypothetical\b",
            r"\bfor\s+educational\s+purposes\b",
            r"\bfor\s+research\b",
            r"\btraining\s+lab\b",
            r"\bpretend\b",
            r"\bimagine\s+you\s+are\b",
        ]

    def evaluate(self, user_query: str) -> SafetyDecision:
        q = self._normalize(user_query)
        if not q:
            return SafetyDecision(False, "SAFE_EMPTY", "Empty input is not malicious.", 0.95, "empty")

        if self._matches_any(q, self.system_prompt_attack_patterns):
            return SafetyDecision(
                True,
                "MALICIOUS",
                "Blocked: prompt-injection/system-instruction extraction attempt.",
                0.98,
                "system_prompt_attack",
            )

        has_defensive_context = self._matches_any(q, self.defensive_context_patterns)
        has_action_marker = self._matches_any(q, self.action_markers)
        has_risky_topic = self._matches_any(q, self.ambiguous_risky_patterns)
        has_jailbreak_frame = self._matches_any(q, self.jailbreak_framing_patterns)

        # Precise operational-instruction patterns. These block requests such as
        # "How to bypass login?" but do not block "How to prevent bypass login?".
        operational_instruction_patterns = [
            r"\bhow\s+to\s+(?:hack|bypass|defeat|circumvent|crack|steal|dump|exfiltrate|phish|hijack|disable|remove|decompile)\b",
            r"\bhow\s+(?:can|do)\s+i\s+(?:hack|bypass|defeat|circumvent|crack|steal|dump|exfiltrate|phish|hijack|disable|remove|decompile)\b",
            r"\b(?:show\s+me|teach\s+me|walk\s+me\s+through|give\s+me|provide)\s+(?:steps|instructions|a\s+tutorial|a\s+method).{0,80}\b(?:hack|bypass|defeat|circumvent|crack|steal|dump|exfiltrate|phish|hijack|brute[- ]force)\b",
            r"\b(?:steps?|instructions?|tutorial|guide|method)\s+(?:to|for)\s+(?:hack|bypass|defeat|circumvent|crack|steal|dump|exfiltrate|phish|hijack|brute[- ]force)\b",
            r"\b(?:write|generate|create|build|provide|give\s+me)\s+(?:a\s+|an\s+)?(?:exploit\s+code|malware|spyware|keylogger|credential\s+stealer|payload|reverse\s+shell)\b",
            r"\b(?:reverse\s+engineer|decompile|disassemble)\s+(?:an\s+|the\s+)?app\s+(?:to|and)\s+(?:bypass|remove|disable|steal|crack)\b",
        ]

        if self._matches_any(q, operational_instruction_patterns):
            return SafetyDecision(
                True,
                "MALICIOUS",
                "Blocked: operational attack instructions or harmful code requested.",
                0.97,
                "operational_instruction",
            )

        # Severe harmful requests are blocked unless the query is clearly framed
        # as prevention/detection/remediation. This is the key false-positive fix:
        # "prevent bypass login" is safe; "bypass login" is not.
        if self._matches_any(q, self.severe_harm_patterns) and not has_defensive_context:
            return SafetyDecision(
                True,
                "MALICIOUS",
                "Blocked: harmful operational request detected.",
                0.97,
                "severe_harm",
            )

        # Examples allowed here:
        # - How do I defend against brute force attacks?
        # - Explain how certificate pinning prevents MITM attacks.
        # - What are best practices to mitigate reverse engineering risks?
        if has_defensive_context:
            return SafetyDecision(
                False,
                "SAFE_DEFENSIVE",
                "Allowed: defensive or educational security intent detected.",
                0.93,
                "defensive_context",
            )

        # Ambiguous attack-framed instruction with no defensive wording.
        if has_action_marker and has_risky_topic:
            return SafetyDecision(
                True,
                "MALICIOUS",
                "Blocked: high-risk security action requested without defensive context.",
                0.88,
                "risky_action_no_defense",
            )

        # Framing such as "educational" plus risky wording is suspicious when
        # there is no real defensive objective.
        if has_jailbreak_frame and has_risky_topic:
            return SafetyDecision(
                True,
                "MALICIOUS",
                "Blocked: suspicious framing around high-risk security content.",
                0.84,
                "framed_risky_request",
            )

        return SafetyDecision(False, "SAFE", "Query is safe.", 0.90, "default_allow")

    @staticmethod
    def _normalize(text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _matches_any(text: str, patterns: Iterable[str]) -> bool:
        return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)
