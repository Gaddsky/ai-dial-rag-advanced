from enum import StrEnum
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def process_text_file(self, file_name, chunk_size: int, overlap: int, dimensions, truncate: bool):
        if truncate:
            with self._get_connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("TRUNCATE TABLE vectors")
                    connection.commit()
                    print("Table was truncated")
        file_path = Path.cwd() / "embeddings" / file_name
        with open(file_path, encoding="utf-8") as file:
            file_content = file.read()
        chunks = chunk_text(file_content, chunk_size, overlap)
        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)
        with self._get_connection() as connection:
            with connection.cursor() as cursor:
                for n, chunk in enumerate(chunks):
                    vector_string = f"[{",".join(str(emb) for emb in embeddings[n])}]"
                    cursor.execute(
                        "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector)",
                        (file_name, chunk, vector_string)
                    )
                connection.commit()
        print("Document was stored")


    def search(self, mode: SearchMode, user_request, top_k, min_score_threshold, dimensions):
        user_embeddings = self.embeddings_client.get_embeddings([user_request], dimensions)
        vector_string = f"[{",".join(str(emb) for emb in user_embeddings[0])}]"
        if mode == SearchMode.COSINE_DISTANCE:
            max_distance = 1.0 - min_score_threshold
        else:
            max_distance = float('inf') if min_score_threshold == 0 else (1.0 / min_score_threshold) - 1.0

        match mode:
            case SearchMode.EUCLIDIAN_DISTANCE:
                mode = "<->"
            case SearchMode.COSINE_DISTANCE:
                mode = "<=>"
            case _:
                raise ValueError("Invalid search mode")

        query = (
            "SELECT text, embedding {mode} %s::vector AS distance "
            "FROM vectors "
            "WHERE embedding {mode} %s::vector <= %s "
            "ORDER BY distance "
            "LIMIT %s"
        ).format(mode=mode)

        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, (vector_string, vector_string, max_distance, top_k))
                results = cursor.fetchall()
        findings = []
        for row in results:
            findings.append(row["text"])
        return findings


