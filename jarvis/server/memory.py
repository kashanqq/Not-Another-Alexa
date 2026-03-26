import sqlite3
import datetime
import numpy as np
from sentence_transformers import SentenceTransformer

# Database is stored on persistent disk (on Modal this is /root/.ollama)
# In local testing, it will be saved to the current folder
DB_PATH = "/root/.ollama/memories.db"

class LocalMemory:
    def __init__(self):
        self.model = None
        self._init_db()

    def _lazy_load_model(self):
        if self.model is None:
            print("🔄 Loading embedding model for long-term memory...")
            # Light multilingual model
            self.model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')
            print("✅ Embedding model loaded.")

    def _init_db(self):
        global DB_PATH
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()
            conn.close()
        except Exception as e:
            # Fallback for local testing
            print(f"⚠️ Error creating memory in {DB_PATH}, switching to local_memories.db: {e}")
            DB_PATH = "local_memories.db"
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()
            conn.close()

    def remember(self, text: str) -> str:
        """Saves text to long-term memory."""
        self._lazy_load_model()
        embedding = self.model.encode(text).astype(np.float32)
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('INSERT INTO memories (text, embedding) VALUES (?, ?)', (text, embedding.tobytes()))
        conn.commit()
        conn.close()
        print(f"🧠 REMEMBERED: {text}")
        return f"Fact '{text}' successfully saved to memory."

    def recall(self, query: str, top_k: int = 3) -> list[str]:
        """Searches for similar memories using cosine similarity."""
        self._lazy_load_model()
        query_emb = self.model.encode(query).astype(np.float32)
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT text, embedding FROM memories')
        rows = c.fetchall()
        conn.close()
        
        if not rows:
            return []
            
        results = []
        # Calculate Cosine Similarity for each record
        for text, emb_blob in rows:
            record_emb = np.frombuffer(emb_blob, dtype=np.float32)
            similarity = np.dot(query_emb, record_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(record_emb))
            results.append((text, similarity))
            
        # Sort by descending similarity
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Take top-3 with threshold of at least 0.4
        best_matches = [res[0] for res in results[:top_k] if res[1] > 0.4]
        return best_matches

# Single instance for the entire application
memory_service = LocalMemory()
