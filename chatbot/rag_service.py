"""
RAG Service for managing LightRAG instance
"""
import os
import asyncio
import nest_asyncio
import logging
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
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
            self.model_name = os.getenv("UNID3_MODEL", "llama-3.1-8b-instruct")
            self.query_mode = os.getenv("UNID3_MODE", "mix")
            self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
            self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.ai.it.ufl.edu")
            self.embedding_model = os.getenv("UNID3_EMBEDDING_MODEL", "nomic-embed-text-v1.5")
            self._initialized = True
    
    async def initialize(self):
        """Initialize the LightRAG instance"""
        if self._rag is not None:
            return self._rag
        
        if not os.path.exists(self.working_dir):
            raise ValueError(f"Working directory does not exist: {self.working_dir}")
        
        logger.info(f"Initializing LightRAG with working_dir={self.working_dir}, model={self.model_name}")
        
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for UF Navigator API")
        
        # Determine embedding dimension based on model
        # text-embedding-ada-002: 1536, text-embedding-3-small: 1536, text-embedding-3-large: 3072
        # nomic-embed-text-v1.5: 768
        if "ada-002" in self.embedding_model or "3-small" in self.embedding_model:
            embedding_dim = 1536
        elif "3-large" in self.embedding_model:
            embedding_dim = 3072
        else:
            # Default for nomic-embed-text-v1.5 or other models
            embedding_dim = 768
        print(f"embedding_dim: {embedding_dim}")
        print(f"self.embedding_model: {self.embedding_model}")
        print(f"self.model_name: {self.model_name}")
        print(f"self.openai_api_key: {self.openai_api_key}")
        print(f"self.openai_base_url: {self.openai_base_url}")
        print(f"self.working_dir: {self.working_dir}")

        # Create LightRAG instance using official OpenAI functions
        self._rag = LightRAG(
            working_dir=self.working_dir,
            llm_model_func=lambda prompt, system_prompt=None, history_messages=[], **kwargs: openai_complete_if_cache(
                self.model_name,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=self.openai_api_key,
                base_url=self.openai_base_url,
                **kwargs,
            ),
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                func=lambda texts: openai_embed(
                    texts,
                    model=self.embedding_model,
                    api_key=self.openai_api_key,
                    base_url=self.openai_base_url,
                ),
            ),
        )
        
        # Initialize storages (this will load existing data if available)
        await self._rag.initialize_storages()
        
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
        
        # LightRAG's query method may be async, handle both cases
        try:
            # Try synchronous query first
            answer = self._rag.query(query_text, param=QueryParam(mode=query_mode))
            
            # Handle None or empty response
            if answer is None:
                logger.warning("Query returned None, returning empty string")
                return ""
            
            if not isinstance(answer, str):
                answer = str(answer)
            
            logger.info(f"Query processed successfully, answer length: {len(answer)}")
            return answer
        except Exception as e:
            logger.error(f"Error in query: {e}", exc_info=True)
            raise
    
    def is_ready(self) -> bool:
        """Check if RAG is initialized"""
        return self._rag is not None

