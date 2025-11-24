"""
Django views for chatbot API
"""
import logging
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils.decorators import method_decorator
from django.views import View
import json

from .rag_service import RAGService

logger = logging.getLogger(__name__)


@method_decorator(csrf_exempt, name='dispatch')
class ChatView(View):
    """API view for handling chat queries"""
    
    def post(self, request):
        """Handle POST request for chat queries"""
        try:
            # Parse request body
            try:
                data = json.loads(request.body)
            except json.JSONDecodeError:
                return JsonResponse(
                    {'error': 'Invalid JSON'}, 
                    status=400
                )
            
            query = data.get('query') or data.get('message')
            history = data.get('history', [])
            
            if not query or not isinstance(query, str) or not query.strip():
                return JsonResponse(
                    {'error': 'Query is required and must be a non-empty string'}, 
                    status=400
                )
            
            # Get RAG service instance
            rag_service = RAGService()
            
            # Check if RAG is initialized
            if not rag_service.is_ready():
                try:
                    rag_service.get_rag()
                except Exception as e:
                    logger.error(f"Failed to initialize RAG: {e}")
                    return JsonResponse(
                        {'error': f'Failed to initialize RAG system: {str(e)}'}, 
                        status=503
                    )
            
            # Build query with context if history is provided
            enhanced_query = query
            if history and len(history) > 0:
                # Build context from conversation history
                context_parts = []
                for msg in history[-6:]:  # Last 6 messages (3 exchanges)
                    role_label = "User" if msg.get('role') == 'user' else "Assistant"
                    context_parts.append(f"{role_label}: {msg.get('content', '')}")
                
                context = "\n".join(context_parts)
                enhanced_query = f"""Previous conversation context:
{context}

Current question: {query}

Please answer the current question considering the conversation context above."""
                logger.info(f"Enhanced query with {len(history)} previous messages")
            
            # Process query
            try:
                answer = rag_service.query(enhanced_query)
                return JsonResponse({
                    'answer': answer,
                    'query': query
                })
            except Exception as e:
                logger.error(f"Error processing query: {e}", exc_info=True)
                return JsonResponse(
                    {'error': f'Error processing query: {str(e)}'}, 
                    status=500
                )
        
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            return JsonResponse(
                {'error': 'Internal server error'}, 
                status=500
            )


@method_decorator(csrf_exempt, name='dispatch')
class HealthView(View):
    """Health check endpoint"""
    
    def get(self, request):
        """Health check"""
        rag_service = RAGService()
        return JsonResponse({
            'status': 'healthy',
            'rag_initialized': rag_service.is_ready(),
            'working_dir': rag_service.working_dir,
            'model': rag_service.model_name,
            'mode': rag_service.query_mode,
            'api_base_url': rag_service.openai_base_url,
            'embedding_model': rag_service.embedding_model,
        })
