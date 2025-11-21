"""
6_chatbot_generation.py
LLM Response Generation - Generates responses using retrieved context
"""

from typing import List, Dict
import openai
import os
import logging

# Import configuration
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class FoodChatbotGenerator:
    def __init__(self, api_key: str = None, model: str = None):
        """Initialize chatbot generator with config values"""
        self.api_key = api_key or config.OPENAI_API_KEY
        self.model = model or config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE
        self.max_tokens = config.LLM_MAX_TOKENS
        self.system_prompt = config.SYSTEM_PROMPT
        
        if not self.api_key:
            logger.warning("No API key provided. Using mock generation.")
            self.use_mock = True
        else:
            openai.api_key = self.api_key
            self.use_mock = False
        
        logger.info(f"Initialized generator with model: {self.model}")
        logger.info(f"Mock mode: {self.use_mock}")
    
    def format_context(self, retrieved_results: List[Dict]) -> str:
        """Format retrieved results into context for LLM"""
        context_parts = []
        
        # Use max context sources from config
        max_sources = config.MAX_CONTEXT_SOURCES
        
        for i, result in enumerate(retrieved_results[:max_sources], 1):
            title = result['metadata'].get('title', 'Unknown Recipe')
            document = result['document']
            
            context_parts.append(f"[Source {i}: {title}]\n{document}\n")
        
        return "\n".join(context_parts)
    
    def create_prompt(self, query: str, context: str) -> str:
        """Create prompt for LLM"""
        prompt = f"""You are a helpful food and cooking assistant. Use the following context from recipes to answer the user's question. 

Guidelines:
- Provide accurate, helpful information based on the context
- If you mention a specific recipe, include its name
- If the context doesn't contain the answer, say so politely
- Be conversational and friendly
- For recipe questions, provide practical cooking advice
- Suggest alternatives when appropriate

Context:
{context}

User Question: {query}

Answer:"""
        
        return prompt
    
    def generate_response(
        self,
        query: str,
        retrieved_results: List[Dict],
        temperature: float = None,
        max_tokens: int = None
    ) -> Dict:
        """Generate response using LLM"""
        # Use config values if not provided
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        
        # Format context
        context = self.format_context(retrieved_results)
        
        # Create prompt
        prompt = self.create_prompt(query, context)
        
        # Generate response
        if self.use_mock or config.USE_MOCK_GENERATION:
            response_text = self._generate_mock_response(query, retrieved_results)
        else:
            try:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=config.LLM_TOP_P
                )
                response_text = response.choices[0].message.content
            except Exception as e:
                logger.error(f"Error generating response: {e}")
                response_text = self._generate_mock_response(query, retrieved_results)
        
        # Extract sources
        sources = [
            {
                'title': result['metadata'].get('title', 'Unknown'),
                'category': result['metadata'].get('category', 'N/A'),
                'distance': result.get('distance', None)
            }
            for result in retrieved_results
        ]
        
        return {
            'query': query,
            'answer': response_text,
            'sources': sources if config.SHOW_SOURCES else [],
            'num_sources': len(sources)
        }
    
    def _generate_mock_response(self, query: str, retrieved_results: List[Dict]) -> str:
        """Generate mock response when API is not available"""
        if not retrieved_results:
            return "I couldn't find any relevant recipes in my database for your query."
        
        # Extract recipe titles
        recipes = [r['metadata'].get('title', 'Unknown') for r in retrieved_results]
        
        response = f"Based on your query '{query}', I found these relevant recipes:\n\n"
        
        max_sources = config.MAX_CONTEXT_SOURCES
        for i, result in enumerate(retrieved_results[:max_sources], 1):
            title = result['metadata'].get('title', 'Unknown Recipe')
            preview = result['document'][:200].replace('\n', ' ')
            
            response += f"{i}. **{title}**\n{preview}...\n\n"
        
        response += "\nWould you like more details about any of these recipes?"
        
        return response
    
    def generate_with_conversation_history(
        self,
        query: str,
        retrieved_results: List[Dict],
        conversation_history: List[Dict],
        temperature: float = None,
        max_tokens: int = None
    ) -> Dict:
        """Generate response with conversation history"""
        # Use config values
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        
        # Format context
        context = self.format_context(retrieved_results)
        
        # Build messages with history
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add conversation history (limited by config)
        max_history = config.MAX_CONVERSATION_HISTORY
        for turn in conversation_history[-max_history:]:
            messages.append({"role": "user", "content": turn['user']})
            messages.append({"role": "assistant", "content": turn['assistant']})
        
        # Add current query with context
        current_prompt = f"""Context from recipes:
{context}

User Question: {query}"""
        
        messages.append({"role": "user", "content": current_prompt})
        
        # Generate response
        if self.use_mock or config.USE_MOCK_GENERATION:
            response_text = self._generate_mock_response(query, retrieved_results)
        else:
            try:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=config.LLM_TOP_P
                )
                response_text = response.choices[0].message.content
            except Exception as e:
                logger.error(f"Error generating response: {e}")
                response_text = self._generate_mock_response(query, retrieved_results)
        
        # Extract sources
        sources = [
            {
                'title': result['metadata'].get('title', 'Unknown'),
                'category': result['metadata'].get('category', 'N/A')
            }
            for result in retrieved_results
        ]
        
        return {
            'query': query,
            'answer': response_text,
            'sources': sources if config.SHOW_SOURCES else [],
            'num_sources': len(sources)
        }


def main():
    # Initialize generator (uses config values)
    generator = FoodChatbotGenerator()
    
    # Mock retrieved results for testing
    mock_results = [
        {
            'document': "Recipe: Chocolate Chip Cookies\nDelicious homemade cookies with chocolate chips. Prep time: 15 minutes. Ingredients: flour, butter, sugar, eggs, chocolate chips.",
            'metadata': {'title': 'Chocolate Chip Cookies', 'category': 'desserts'},
            'distance': 0.25
        },
        {
            'document': "Recipe: Oatmeal Cookies\nHealthy oatmeal cookies with raisins. Prep time: 20 minutes. Ingredients: oats, flour, butter, brown sugar, eggs, raisins.",
            'metadata': {'title': 'Oatmeal Cookies', 'category': 'desserts'},
            'distance': 0.35
        }
    ]
    
    # Test query
    query = "How do I make cookies?"
    
    print("=== Testing Response Generation ===\n")
    print(f"Model: {config.LLM_MODEL}")
    print(f"Mock mode: {config.USE_MOCK_GENERATION}")
    print(f"Temperature: {config.LLM_TEMPERATURE}")
    print(f"Max tokens: {config.LLM_MAX_TOKENS}")
    print(f"\nQuery: {query}\n")
    
    response = generator.generate_response(query, mock_results)
    
    print("Answer:")
    print(response['answer'])
    print(f"\n\nSources used: {response['num_sources']}")
    
    if config.SHOW_SOURCES:
        for source in response['sources']:
            print(f"  - {source['title']} ({source['category']})")
    
    print("\n✅ Response generation tested successfully!")


if __name__ == "__main__":
    main()
