"""
Application configuration loaded from environment variables.
Single Responsibility: owns all config, nothing else.
"""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class PubMedSettings:
    api_key: str = field(default_factory=lambda: os.getenv("PUBMED_API_KEY", ""))
    base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    max_results_per_term: int = field(
        default_factory=lambda: int(os.getenv("MAX_RESULTS_PER_TERM", "5"))
    )

    @property
    def rate_limit(self) -> float:
        """Requests per second: 10 with API key, 3 without."""
        return 10.0 if self.api_key else 3.0


@dataclass
class RAGSettings:
    api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    model_name: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    )
    top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))


@dataclass
class JudgeSettings:
    enabled: bool = field(
        default_factory=lambda: os.getenv("JUDGE_ENABLED", "true").lower() == "true"
    )
    retrieval_judge_enabled: bool = field(
        default_factory=lambda: os.getenv("RETRIEVAL_JUDGE_ENABLED", "false").lower() == "true"
    )
    accept_threshold: int = field(
        default_factory=lambda: int(os.getenv("JUDGE_ACCEPT_THRESHOLD", "85"))
    )
    revise_threshold: int = field(
        default_factory=lambda: int(os.getenv("JUDGE_REVISE_THRESHOLD", "50"))
    )
    max_unsupported_claims: int = field(
        default_factory=lambda: int(os.getenv("MAX_UNSUPPORTED_CLAIMS_BEFORE_REJECT", "3"))
    )


@dataclass
class AppSettings:
    pubmed: PubMedSettings = field(default_factory=PubMedSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    judge: JudgeSettings = field(default_factory=JudgeSettings)
    output_path: str = field(
        default_factory=lambda: os.getenv("OUTPUT_PATH", "output/corpus.json")
    )
    terms_file: str = field(
        default_factory=lambda: os.getenv("TERMS_FILE", "medical_terms.csv")
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )


def get_settings() -> AppSettings:
    return AppSettings()
