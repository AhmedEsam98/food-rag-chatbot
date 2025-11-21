"""
7_chatbot.py
Complete RAG Food Chatbot - Integrates all components
"""

import logging
from typing import List, Dict
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain_community.llms import OpenAI
from langchain_community.llms import FakeListLLM
from langchain.memory import ConversationBufferMemory
from langchain.schema import Document
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class LangChainFoodChatbot:
    """Complete LangChain RAG Chatbot for food recipes"""
    
    def __init__(
        self,
        use_openai: bool = False,
        api_key: str = None,
        use_memory: bool = True
    ):
        """
        Initialize LangChain chatbot
        
        Args:
            use_openai: Whether to use OpenAI
            api_key: OpenAI API key
            use_memory: Whether to use conversation memory
        """
        logger.info("🚀 Initializing LangChain Food Chatbot...")
        
        # Setup embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cuda' if config.USE_GPU else 'cpu'}
        )
        logger.info(f"✅ Loaded embeddings: {config.EMBEDDING_MODEL_NAME}")
        
        # Load vector store
        self.vectorstore = Chroma(
            persist_directory=str(config.VECTOR_DB_DIR / "langchain"),
            embedding_function=self.embeddings,
            collection_name="langchain_recipes"
        )
        logger.info("✅ Connected to vector store")
        
        # Setup LLM
        self.use_openai = use_openai and (api_key or config.OPENAI_API_KEY)
        
        if self.use_openai:
            self.llm = OpenAI(
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS,
                api_key=api_key or config.OPENAI_API_KEY
            )
            logger.info("✅ Using OpenAI LLM")
        else:
            # Mock LLM that creates readable responses
            self.llm = self._create_mock_llm()
            logger.info("✅ Using Mock LLM")
        
        # Setup custom prompt
        self.prompt_template = self._create_prompt_template()
        
        # Setup retriever
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.DEFAULT_TOP_K}
        )
        
        # Setup memory (optional)
        self.use_memory = use_memory
        if use_memory:
            self.memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )
            logger.info("✅ Conversation memory enabled")
        else:
            self.memory = None
        
        # Create QA chain
        self._create_qa_chain()
        
        logger.info("🎉 LangChain chatbot ready!")
    
    def _create_mock_llm(self):
        """Create a mock LLM for demonstration"""
        return FakeListLLM(
            responses=[
                "Based on the recipes I found, here are some great options for you!",
                "I found several delicious recipes that match your query.",
                "Here's what I discovered in my recipe collection.",
                "These recipes should help you with what you're looking for.",
                "I have some excellent suggestions based on your request."
            ]
        )
    
    def _create_prompt_template(self) -> PromptTemplate:
        """Create custom prompt template"""
        template = """You are a helpful, friendly food and cooking assistant. Use the following context from recipes to answer the question.

Guidelines:
- Be warm, conversational, and encouraging
- Provide accurate information based on the context
- If you mention a specific recipe, include its name
- Be practical and consider common cooking challenges
- Suggest alternatives when appropriate
- If the context doesn't answer the question, say so politely

Context:
{context}

Question: {question}

Helpful Answer:"""
        
        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
    
    def _create_qa_chain(self):
        """Create the QA chain"""
        if self.use_memory:
            # Conversational chain with memory
            self.qa_chain = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=self.retriever,
                memory=self.memory,
                return_source_documents=True,
                verbose=False
            )
        else:
            # Simple QA chain without memory
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": self.prompt_template}
            )
    
    def chat(self, query: str) -> Dict:
        """
        Chat with the bot
        
        Args:
            query: User's question
            
        Returns:
            Dictionary with answer and sources
        """
        logger.info(f"💬 Query: {query}")
        
        # Get response
        if self.use_memory:
            result = self.qa_chain({"question": query})
        else:
            result = self.qa_chain({"query": query})
        
        # Extract answer
        answer = result.get('answer') or result.get('result', 'No answer generated')
        
        # Extract sources
        sources = []
        source_docs = result.get('source_documents', [])
        
        for doc in source_docs:
            sources.append({
                'title': doc.metadata.get('title', 'Unknown'),
                'category': doc.metadata.get('category', 'N/A'),
                'preview': doc.page_content[:200]
            })
        
        return {
            'query': query,
            'answer': answer,
            'sources': sources,
            'num_sources': len(sources)
        }
    
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Direct similarity search"""
        return self.vectorstore.similarity_search(query, k=k)
    
    def clear_memory(self):
        """Clear conversation memory"""
        if self.memory:
            self.memory.clear()
            logger.info("🧹 Memory cleared")
    
    def get_stats(self) -> Dict:
        """Get chatbot statistics"""
        try:
            count = self.vectorstore._collection.count()
        except:
            count = "Unknown"
        
        return {
            'total_documents': count,
            'embedding_model': config.EMBEDDING_MODEL_NAME,
            'using_openai': self.use_openai,
            'conversation_memory': self.use_memory,
            'top_k': config.DEFAULT_TOP_K
        }


def interactive_chat():
    """Run interactive chat session"""
    print("\n" + "="*60)
    print("🍳 LangChain Food RAG Chatbot 🍳")
    print("="*60)
    print("\nI can help you with:")
    print("  - Finding recipes")
    print("  - Answering cooking questions")
    print("  - Suggesting meals based on ingredients")
    print("  - Providing nutritional information")
    print("\nCommands:")
    print("  'exit' - Quit")
    print("  'clear' - Clear conversation memory")
    print("  'stats' - Show statistics")
    print("  'search <query>' - Direct similarity search")
    print("="*60 + "\n")
    
    # Initialize chatbot
    print("Initializing...")
    try:
        chatbot = LangChainFoodChatbot(use_openai=False, use_memory=True)
        
        stats = chatbot.get_stats()
        print(f"\n✅ Ready!")
        print(f"   Documents: {stats['total_documents']}")
        print(f"   Model: {stats['embedding_model']}")
        print(f"   Memory: {'Enabled' if stats['conversation_memory'] else 'Disabled'}")
        print()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you ran: python langchain_3_vector_store.py")
        return
    
    # Chat loop
    while True:
        user_input = input("😊 You: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() == 'exit':
            print("\n👋 Thanks for chatting! Happy cooking!")
            break
        
        if user_input.lower() == 'clear':
            chatbot.clear_memory()
            print("✅ Memory cleared!\n")
            continue
        
        if user_input.lower() == 'stats':
            stats = chatbot.get_stats()
            print("\n📊 Statistics:")
            print(f"  Total documents: {stats['total_documents']}")
            print(f"  Embedding model: {stats['embedding_model']}")
            print(f"  Using OpenAI: {stats['using_openai']}")
            print(f"  Conversation memory: {stats['conversation_memory']}")
            print()
            continue
        
        if user_input.lower().startswith('search '):
            query = user_input[7:]
            print(f"\n🔍 Searching for: '{query}'\n")
            
            docs = chatbot.similarity_search(query, k=3)
            
            for i, doc in enumerate(docs, 1):
                print(f"{i}. {doc.metadata['title']}")
                print(f"   Category: {doc.metadata.get('category', 'N/A')}")
                print(f"   {doc.page_content[:150]}...\n")
            
            continue
        
        # Regular chat
        try:
            response = chatbot.chat(user_input)
            
            print(f"\n🤖 Assistant: {response['answer']}\n")
            
            if response['num_sources'] > 0:
                print("📚 Sources:")
                for i, source in enumerate(response['sources'][:3], 1):
                    print(f"  {i}. {source['title']} ({source['category']})")
                print()
        
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            logger.error(f"Chat error: {e}", exc_info=True)


def main():
    """Main function"""
    print("="*60)
    print(" RAG Chatbot - Complete System")
    print("="*60)
    
    interactive_chat()


if __name__ == "__main__":
    main()