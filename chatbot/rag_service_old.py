"""
RAG Service for managing LightRAG instance
"""
import os
import asyncio
import nest_asyncio
import logging
from lightrag import LightRAG, QueryParam
from lightrag.llm import ollama_model_complete, ollama_embedding
from lightrag.utils import EmbeddingFunc

nest_asyncio.apply()
logger = logging.getLogger(__name__)


class RAGService:
    """Singleton service for managing LightRAG instance"""
    
    _instance = None
    _rag = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGService, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            # Get default working directory using relative path
            # From backend/chatbot/rag_service.py to project root: ../../KG_building_level2/level2_T1_70B
            current_file_dir = os.path.dirname(os.path.abspath(__file__))  # backend/chatbot
            project_root = os.path.dirname(os.path.dirname(current_file_dir))  # Go to project root
            default_working_dir = os.path.join(
                project_root,
                "KG_building_level2",
                "level2_T1_70B"
            )
            # Resolve to absolute path for consistency
            default_working_dir = os.path.abspath(default_working_dir)
            
            self.working_dir = os.getenv(
                "UNID3_WORKING_DIR",
                default_working_dir
            )
            self.model_name = os.getenv("UNID3_MODEL", "llama3:latest")
            self.query_mode = os.getenv("UNID3_MODE", "mix")
            self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            self._initialized = True
    
    async def initialize(self):
        """Initialize the LightRAG instance"""
        if self._rag is not None:
            return self._rag
        
        if not os.path.exists(self.working_dir):
            raise ValueError(f"Working directory does not exist: {self.working_dir}")
        
        logger.info(f"Initializing LightRAG with working_dir={self.working_dir}, model={self.model_name}")
        
        self._rag = LightRAG(
            chunk_token_size=8000,
            working_dir=self.working_dir,
            llm_model_func=ollama_model_complete,
            llm_model_name=self.model_name,
            llm_model_max_async=4,
            llm_model_max_token_size=32768,
            llm_model_kwargs={"host": self.ollama_host, "options": {"num_ctx": 32768}},
            embedding_func=EmbeddingFunc(
                embedding_dim=768,
                max_token_size=8000,
                func=lambda texts: ollama_embedding(
                    texts, embed_model="nomic-embed-text", host=self.ollama_host
                ),
            ),
        )
        
        logger.info("LightRAG initialized successfully")
        return self._rag
    
    def get_rag(self):
        """Get the RAG instance, initializing if necessary"""
        if self._rag is None:
            # Initialize synchronously
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            if loop.is_running():
                # If loop is already running, we need to use nest_asyncio
                import nest_asyncio
                nest_asyncio.apply()
                loop.run_until_complete(self.initialize())
            else:
                try:
                    loop.run_until_complete(self.initialize())
                finally:
                    if not loop.is_running():
                        loop.close()
        return self._rag
    
    def query(self, query_text: str, mode: str = None) -> str:
        """Query the RAG system"""
        if self._rag is None:
            self.get_rag()
        
        query_mode = mode or self.query_mode
        logger.info(f"Processing query: {query_text[:100]}...")
        
        # LightRAG's query method is synchronous, so we can call it directly
        try:
            answer = self._rag.query(query_text, param=QueryParam(mode=query_mode))
            logger.info(f"Query processed successfully, answer length: {len(answer)}")
            return answer
        except Exception as e:
            logger.error(f"Error in query: {e}", exc_info=True)
            raise
    
    def is_ready(self) -> bool:
        """Check if RAG is initialized"""
        return self._rag is not None

