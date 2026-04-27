"""
ChromaDB persistence layer for handbook documents and TF-IDF vectors.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


class ChromaPolicyStore:
    """Persistent store for document registry and chunk embeddings."""

    def __init__(self, persist_directory: str = ".chroma_db"):
        self.persist_directory = Path(persist_directory)
        self.available = False
        self.error_message = ""
        self.client = None
        self.docs_collection = None
        self.chunks_collection = None

        try:
            import chromadb  # type: ignore

            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_directory))
            self.docs_collection = self.client.get_or_create_collection("policy_documents")
            self.chunks_collection = self.client.get_or_create_collection("policy_chunks")
            self.available = True
        except Exception as exc:
            self.error_message = str(exc)

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def list_documents(self) -> List[Dict]:
        """Return all stored document records."""
        if not self.available:
            return []

        data = self.docs_collection.get(include=["metadatas", "documents"])
        ids = data.get("ids", []) or []
        metadatas = data.get("metadatas", []) or []
        documents = data.get("documents", []) or []

        records = []
        for i, doc_id in enumerate(ids):
            meta = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
            file_name = documents[i] if i < len(documents) else ""
            records.append(
                {
                    "document_id": doc_id,
                    "file_name": file_name or meta.get("file_name", "unknown"),
                    "chunk_count": int(meta.get("chunk_count", 0) or 0),
                    "page_count": int(meta.get("page_count", 0) or 0),
                    "created_at": str(meta.get("created_at", "")),
                }
            )

        records.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return records

    def get_document(self, document_id: str) -> Optional[Dict]:
        """Fetch one document by id (SHA256 hash)."""
        if not self.available:
            return None

        data = self.docs_collection.get(ids=[document_id], include=["metadatas", "documents"])
        ids = data.get("ids", []) or []
        if not ids:
            return None

        meta = (data.get("metadatas") or [{}])[0] or {}
        file_name = ((data.get("documents") or [""])[0])
        return {
            "document_id": ids[0],
            "file_name": file_name or meta.get("file_name", "unknown"),
            "chunk_count": int(meta.get("chunk_count", 0) or 0),
            "page_count": int(meta.get("page_count", 0) or 0),
            "created_at": str(meta.get("created_at", "")),
        }

    def register_document(
        self,
        document_id: str,
        file_name: str,
        chunk_count: int,
        page_count: int,
    ):
        """Upsert document-level metadata."""
        if not self.available:
            return

        self.docs_collection.upsert(
            ids=[document_id],
            documents=[file_name],
            metadatas=[
                {
                    "file_name": file_name,
                    "chunk_count": int(chunk_count),
                    "page_count": int(page_count),
                    "created_at": self._utc_now(),
                }
            ],
        )

    def upsert_tfidf_chunks(
        self,
        document_id: str,
        file_name: str,
        chunks: List[Dict],
        tfidf_matrix,
        batch_size: int = 64,
    ):
        """Store chunk text, metadata, and TF-IDF embeddings in ChromaDB."""
        if not self.available or tfidf_matrix is None or not chunks:
            return

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict] = []
        embeddings: List[List[float]] = []

        for row_idx, chunk in enumerate(chunks):
            ids.append(f"{document_id}:{chunk['chunk_id']}")
            documents.append(chunk["text"])
            metadatas.append(
                {
                    "document_id": document_id,
                    "file_name": file_name,
                    "chunk_id": int(chunk["chunk_id"]),
                    "page_num": int(chunk.get("page_num", 0) or 0),
                    "section": str(chunk.get("section", "General")),
                    "word_count": int(chunk.get("word_count", 0) or 0),
                }
            )
            embeddings.append(tfidf_matrix[row_idx].toarray().ravel().astype(float).tolist())

        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.chunks_collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=embeddings[start:end],
            )

    def get_chunks_by_document(self, document_id: str) -> List[Dict]:
        """Load chunks for a previously stored document."""
        if not self.available:
            return []

        data = self.chunks_collection.get(
            where={"document_id": document_id},
            include=["metadatas", "documents"],
        )
        metadatas = data.get("metadatas", []) or []
        documents = data.get("documents", []) or []

        chunks: List[Dict] = []
        for i, meta in enumerate(metadatas):
            text = documents[i] if i < len(documents) else ""
            chunks.append(
                {
                    "chunk_id": int(meta.get("chunk_id", i) or i),
                    "page_num": int(meta.get("page_num", 0) or 0),
                    "section": str(meta.get("section", "General")),
                    "text": text,
                    "word_count": int(meta.get("word_count", 0) or 0),
                }
            )

        chunks.sort(key=lambda x: x["chunk_id"])
        return chunks
