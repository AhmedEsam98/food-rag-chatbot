"""
5_rag_retrieval.py
RAG Retrieval System - Retrieves relevant chunks for queries
"""

import logging
from typing import List
from langchain.schema import Document
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.retrievers import (
    ContextualCompressionRetriever,
    MultiQueryRetriever
)
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.llms.fake import FakeListLLM
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class LangChainRetriever:
    """Advanced retrieval using LangChain retrievers"""
    
    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None
    ):
        """
        Initialize retriever
        
        Args:
            persist_directory: Vector store directory
            collection_name: Collection name
        """
        self.persist_directory = persist_directory or str(config.VECTOR_DB_DIR / "langchain")
        self.collection_name = collection_name or "langchain_recipes"
        
        logger.info("Loading embeddings...")
        
        # Load embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cuda' if config.USE_GPU else 'cpu'}
        )
        
        logger.info("Loading vector store...")
        
        # Load vector store
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        
        logger.info("✅ Retriever initialized")
        
        # Create base retriever
        self.base_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.DEFAULT_TOP_K}
        )
    
    def basic_retrieve(self, query: str, k: int = None) -> List[Document]:
        """
        Basic retrieval
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of documents
        """
        k = k or config.DEFAULT_TOP_K
        
        logger.info(f"Basic retrieval: '{query}' (k={k})")
        
        # Use the base retriever
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})
        results = retriever.get_relevant_documents(query)
        
        logger.info(f"Retrieved {len(results)} documents")
        
        return results
    
    def retrieve_with_scores(self, query: str, k: int = None):
        """
        Retrieve with relevance scores
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of (document, score) tuples
        """
        k = k or config.DEFAULT_TOP_K
        
        logger.info(f"Retrieval with scores: '{query}' (k={k})")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        logger.info(f"Retrieved {len(results)} documents with scores")
        
        return results
    
    def retrieve_by_metadata(self, query: str, filter_dict: dict, k: int = None) -> List[Document]:
        """
        Retrieve with metadata filtering
        
        Args:
            query: Search query
            filter_dict: Metadata filters (e.g., {'category': 'desserts'})
            k: Number of results
            
        Returns:
            List of documents
        """
        k = k or config.DEFAULT_TOP_K
        
        logger.info(f"Filtered retrieval: '{query}' with filters {filter_dict}")
        
        # LangChain supports metadata filtering
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": k, "filter": filter_dict}
        )
        
        results = retriever.get_relevant_documents(query)
        
        logger.info(f"Retrieved {len(results)} documents")
        
        return results
    
    def mmr_retrieve(self, query: str, k: int = None, fetch_k: int = 20) -> List[Document]:
        """
        Maximum Marginal Relevance (MMR) retrieval
        Retrieves diverse results
        
        Args:
            query: Search query
            k: Number of final results
            fetch_k: Number of initial results to fetch
            
        Returns:
            List of documents
        """
        k = k or config.DEFAULT_TOP_K
        
        logger.info(f"MMR retrieval: '{query}' (k={k}, fetch_k={fetch_k})")
        
        results = self.vectorstore.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=fetch_k
        )
        
        logger.info(f"Retrieved {len(results)} diverse documents")
        
        return results
    
    def multi_query_retrieve(self, query: str, k: int = None) -> List[Document]:
        """
        Multi-Query Retrieval
        Generates multiple queries and retrieves for each
        
        Args:
            query: Original search query
            k: Number of results
            
        Returns:
            List of unique documents
        """
        k = k or config.DEFAULT_TOP_K
        
        logger.info(f"Multi-query retrieval: '{query}'")
        
        # Use a fake LLM for query generation (or use real LLM if available)
        fake_llm = FakeListLLM(responses=[
            f"{query}",
            f"how to make {query}",
            f"recipes for {query}"
        ])
        
        # Create multi-query retriever
        multi_retriever = MultiQueryRetriever.from_llm(
            retriever=self.base_retriever,
            llm=fake_llm
        )
        
        results = multi_retriever.get_relevant_documents(query)
        
        logger.info(f"Retrieved {len(results)} documents from multiple queries")
        
        return results


def main():
    """Test retriever"""
    print("="*60)
    print("LangChain Retriever Testing")
    print("="*60)
    
    # Initialize retriever
    print("\nInitializing retriever...")
    retriever = LangChainRetriever()
    
    print("✅ Retriever ready!")
    
    # Test queries
    test_query = "breakfast recipes with eggs"
    
    # 1. Basic retrieval
    print("\n" + "="*60)
    print("1. Basic Retrieval")
    print("="*60)
    print(f"Query: '{test_query}'")
    
    results = retriever.basic_retrieve(test_query, k=3)
    
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. {doc.metadata['title']}")
        print(f"   Category: {doc.metadata.get('category', 'N/A')}")
        print(f"   Preview: {doc.page_content[:150]}...")
    
    # 2. Retrieval with scores
    print("\n" + "="*60)
    print("2. Retrieval with Scores")
    print("="*60)
    print(f"Query: '{test_query}'")
    
    results_with_scores = retriever.retrieve_with_scores(test_query, k=3)
    
    for i, (doc, score) in enumerate(results_with_scores, 1):
        print(f"\n{i}. {doc.metadata['title']}")
        print(f"   Score: {score:.4f} (lower is better)")
        print(f"   Preview: {doc.page_content[:150]}...")
    
    # 3. Metadata filtering
    print("\n" + "="*60)
    print("3. Metadata Filtering")
    print("="*60)
    print(f"Query: 'dessert recipes'")
    print("Filter: category='desserts'")
    
    try:
        filtered_results = retriever.retrieve_by_metadata(
            "dessert recipes",
            filter_dict={'category': 'desserts'},
            k=3
        )
        
        for i, doc in enumerate(filtered_results, 1):
            print(f"\n{i}. {doc.metadata['title']}")
            print(f"   Category: {doc.metadata['category']}")
            print(f"   Preview: {doc.page_content[:150]}...")
    except Exception as e:
        print(f"Filtering not available: {e}")
    
    # 4. MMR (diverse results)
    print("\n" + "="*60)
    print("4. Maximum Marginal Relevance (Diverse Results)")
    print("="*60)
    print(f"Query: 'chicken recipes'")
    
    mmr_results = retriever.mmr_retrieve("chicken recipes", k=3)
    
    for i, doc in enumerate(mmr_results, 1):
        print(f"\n{i}. {doc.metadata['title']}")
        print(f"   Preview: {doc.page_content[:150]}...")
    
    print("\n" + "="*60)
    print("✅ All retrieval methods tested!")
    print("="*60)
    print("\n📝 Next: Run chatbot.py to chat!")


if __name__ == "__main__":
    main()