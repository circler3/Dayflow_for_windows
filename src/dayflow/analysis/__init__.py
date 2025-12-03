"""AI analysis and LLM integration."""

from dayflow.analysis.llm_service import LLMService
from dayflow.analysis.gemini_service import GeminiService
from dayflow.analysis.ollama_service import OllamaService
from dayflow.analysis.analysis_manager import AnalysisManager
from typing import Optional


def create_llm_service(provider: str = "gemini", api_key: Optional[str] = None, model_name: Optional[str] = None, base_url: Optional[str] = None) -> Optional[LLMService]:
    """Create an LLMService implementation based on provider name.

    Args:
        provider: 'gemini', 'ollama', or other
        api_key: Optional API key (used by some providers)
        model_name: Model string to pass to implementation
        base_url: Optional base URL (for Ollama HTTP)

    Returns:
        Instance of LLMService or None if provider not supported
    """
    p = (provider or "").lower()
    if p == "gemini":
        if not api_key:
            return None
        return GeminiService(api_key=api_key, model_name=model_name or "gemini-2.5-flash")
    if p == "ollama":
        # Ollama may be local; api_key is not required for local HTTP
        return OllamaService(api_key=api_key, model_name=model_name or "llama3.2", base_url=base_url)

    # Unknown/unsupported provider
    return None


__all__ = [
    "LLMService",
    "GeminiService",
    "OllamaService",
    "AnalysisManager",
    "create_llm_service",
]
