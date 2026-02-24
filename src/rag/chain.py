"""RAG chain – Retrieval-Augmented Generation for compliance explanations."""

from typing import Any, Dict, Optional

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOpenAI
from langchain_community.vectorstores import Chroma

from src.rag.document_loader import get_vector_store
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)

_COMPLIANCE_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a senior fraud compliance analyst at a financial institution.
Use the following policy documents and fraud analysis context to provide a clear,
regulatory-compliant explanation.

--- Policy Context ---
{context}

--- Question ---
{question}

Provide a structured response with:
1. Decision rationale
2. Relevant policy references
3. Recommended actions
4. Risk assessment

Response:""",
)


class ComplianceRAG:
    """RAG pipeline that generates compliance-ready explanations for fraud decisions."""

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or load_config()
        rag_cfg = self.cfg["rag"]
        self.vectordb: Optional[Chroma] = None
        self.chain = None
        self._rag_cfg = rag_cfg

    def initialize(self, persist_dir: Optional[str] = None) -> "ComplianceRAG":
        self.vectordb = get_vector_store(
            collection_name=self._rag_cfg["collection_name"],
            embedding_model=self._rag_cfg["embedding_model"],
            persist_dir=persist_dir,
        )
        llm = ChatOpenAI(
            model_name=self._rag_cfg["llm_model"],
            temperature=0,
        )
        self.chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectordb.as_retriever(
                search_kwargs={"k": self._rag_cfg["top_k"]}
            ),
            chain_type_kwargs={"prompt": _COMPLIANCE_PROMPT},
            return_source_documents=True,
        )
        log.info("Compliance RAG chain initialized")
        return self

    def explain_decision(
        self,
        fraud_score: float,
        risk_level: str,
        top_features: list,
        transaction_id: str = "N/A",
    ) -> Dict[str, Any]:
        question = (
            f"Transaction {transaction_id} received a fraud score of {fraud_score:.4f} "
            f"(risk level: {risk_level}). "
            f"Top contributing features: {', '.join(top_features)}. "
            "Explain why this transaction was flagged and what compliance actions are required."
        )
        result = self.chain.invoke({"query": question})
        sources = [doc.metadata.get("source", "unknown") for doc in result.get("source_documents", [])]
        return {
            "transaction_id": transaction_id,
            "explanation": result["result"],
            "sources": sources,
            "fraud_score": fraud_score,
            "risk_level": risk_level,
        }

    def query(self, question: str) -> str:
        result = self.chain.invoke({"query": question})
        return result["result"]
