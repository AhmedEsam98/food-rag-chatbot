"""
4_vector_store.py
Create embeddings and store in vector database
"""

import logging
from typing import List
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class LangChainVectorStore:
    """Create and manage LangChain vector store"""
    
    def __init__(
        self,
        embedding_model: str = None,
        persist_directory: str = None,
        collection_name: str = None
    ):
        """
        Initialize vector store
        
        Args:
            embedding_model: Name of embedding model
            persist_directory: Directory to persist vector store
            collection_name: Name of collection
        """
        self.embedding_model_name = embedding_model or config.EMBEDDING_MODEL_NAME
        self.persist_directory = persist_directory or str(config.VECTOR_DB_DIR / "langchain")
        self.collection_name = collection_name or "langchain_recipes"
        
        logger.info(f"Initializing embeddings: {self.embedding_model_name}")
        
        # Create embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={'device': 'cuda' if config.USE_GPU else 'cpu'}
        )
        
        logger.info("✅ Embeddings initialized")
        
        self.vectorstore = None
    
    def create_from_documents(self, documents: List[Document]) -> Chroma:
        """
        Create vector store from documents
        
        Args:
            documents: List of LangChain Documents (already chunked)
            
        Returns:
            Chroma vector store
        """
        logger.info(f"Creating vector store from {len(documents)} documents...")
        logger.info(f"Persist directory: {self.persist_directory}")
        
        # Create Chroma vector store
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name
        )
        
        logger.info("✅ Vector store created!")
        
        # Get count
        try:
            count = self.vectorstore._collection.count()
            logger.info(f"✅ Stored {count} document chunks")
        except:
            logger.info("✅ Vector store created (count unavailable)")
        
        return self.vectorstore
    
    def load_existing(self) -> Chroma:
        """
        Load existing vector store
        
        Returns:
            Chroma vector store
        """
        logger.info(f"Loading existing vector store from {self.persist_directory}")
        
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        
        logger.info("✅ Vector store loaded!")
        
        return self.vectorstore
    
    def test_similarity_search(self, query: str, k: int = 3):
        """
        Test similarity search
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of documents
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized!")
        
        logger.info(f"Testing similarity search: '{query}'")
        
        results = self.vectorstore.similarity_search(query, k=k)
        
        logger.info(f"Found {len(results)} results")
        
        return results
    
    def test_similarity_search_with_score(self, query: str, k: int = 3):
        """
        Test similarity search with relevance scores
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of (document, score) tuples
        """
        if not self.vectorstore:
            raise ValueError("Vector store not initialized!")
        
        logger.info(f"Testing similarity search with scores: '{query}'")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        logger.info(f"Found {len(results)} results")
        
        return results
    
    def get_statistics(self) -> dict:
        """Get vector store statistics"""
        if not self.vectorstore:
            return {'error': 'Vector store not initialized'}
        
        try:
            count = self.vectorstore._collection.count()
        except:
            count = 'Unknown'
        
        return {
            'collection_name': self.collection_name,
            'embedding_model': self.embedding_model_name,
            'persist_directory': self.persist_directory,
            'document_count': count
        }


def main():
    """Create vector store"""
    print("="*60)
    print("LangChain Vector Store Creation")
    print("="*60)
    
    # Load chunked documents
    print("\nLoading chunked documents...")
    from data_pipeline.data_loader import LangChainRecipeLoader
    from rag_core.text_splitter import LangChainRecipeSplitter
    
    loader = LangChainRecipeLoader()
    documents = loader.load_from_processed_file()
    
    splitter = LangChainRecipeSplitter()
    chunks = splitter.split_documents(documents)
    
    print(f"✅ Loaded {len(chunks)} chunks")
    
    # Create vector store
    print("\nCreating vector store...")
    print("(This may take a few minutes...)")
    
    vs_manager = LangChainVectorStore()
    vectorstore = vs_manager.create_from_documents(chunks)
    
    # Get statistics
    stats = vs_manager.get_statistics()
    
    print("\n=== Vector Store Statistics ===")
    print(f"Collection name: {stats['collection_name']}")
    print(f"Embedding model: {stats['embedding_model']}")
    print(f"Document count: {stats['document_count']}")
    print(f"Persist directory: {stats['persist_directory']}")
    
    # Test similarity search
    print("\n=== Testing Similarity Search ===")
    test_queries = [
        "breakfast recipes with eggs",
        "chocolate desserts",
        "quick dinner ideas"
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = vs_manager.test_similarity_search(query, k=3)
        
        for i, doc in enumerate(results, 1):
            print(f"  {i}. {doc.metadata['title']}")
            print(f"     {doc.page_content[:100]}...")
    
    # Test with scores
    print("\n=== Testing with Relevance Scores ===")
    query = "pancakes"
    print(f"Query: '{query}'")
    
    results_with_scores = vs_manager.test_similarity_search_with_score(query, k=3)
    
    for i, (doc, score) in enumerate(results_with_scores, 1):
        print(f"  {i}. {doc.metadata['title']}")
        print(f"     Score: {score:.4f}")
        print(f"     {doc.page_content[:100]}...")
    
    print("\n" + "="*60)
    print("✅ Vector store created successfully!")
    print("="*60)
    print("\n📝 Next steps:")
    print("   1. Run retriever.py to test retrieval")
    print("   2. Run chatbot.py to use the chatbot")


if __name__ == "__main__":
    main()