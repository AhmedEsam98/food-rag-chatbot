"""
3_text_splitter.py
Text Splitter - Splits recipe documents into optimal chunks for embeddings
"""

import json
import logging
from typing import List
from langchain.schema import Document
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter
)
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class LangChainRecipeSplitter:
    """Split recipe documents using LangChain text splitters"""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        """
        Initialize text splitter
        
        Args:
            chunk_size: Maximum chunk size
            chunk_overlap: Overlap between chunks
            separators: List of separators to use
        """
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        self.separators = separators or config.CHUNK_SEPARATORS
        
        # Create RecursiveCharacterTextSplitter (recommended)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len
        )
        
        logger.info(f"Initialized text splitter: chunk_size={self.chunk_size}, overlap={self.chunk_overlap}")
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of LangChain Documents
            
        Returns:
            List of split Documents
        """
        logger.info(f"Splitting {len(documents)} documents...")
        
        # LangChain's split_documents preserves metadata automatically!
        split_docs = self.text_splitter.split_documents(documents)
        
        logger.info(f"Created {len(split_docs)} chunks from {len(documents)} documents")
        
        return split_docs
    
    def get_chunk_statistics(self, chunks: List[Document]) -> dict:
        """Get statistics about chunks"""
        chunk_lengths = [len(doc.page_content) for doc in chunks]
        
        # Count by original document (using title)
        docs_count = {}
        for chunk in chunks:
            title = chunk.metadata.get('title', 'Unknown')
            docs_count[title] = docs_count.get(title, 0) + 1
        
        stats = {
            'total_chunks': len(chunks),
            'avg_chunk_length': sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0,
            'min_chunk_length': min(chunk_lengths) if chunk_lengths else 0,
            'max_chunk_length': max(chunk_lengths) if chunk_lengths else 0,
            'chunk_size_config': self.chunk_size,
            'chunk_overlap_config': self.chunk_overlap,
            'documents_chunked': len(docs_count),
            'avg_chunks_per_doc': len(chunks) / len(docs_count) if docs_count else 0
        }
        
        return stats
    
    def save_chunks(self, chunks: List[Document], filename: str = 'langchain_chunks.json'):
        """Save chunks to JSON file"""
        data = []
        for i, chunk in enumerate(chunks):
            data.append({
                'chunk_id': i,
                'content': chunk.page_content,
                'metadata': chunk.metadata,
                'length': len(chunk.page_content)
            })
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(data)} chunks to {filename}")


def main():
    """Test the text splitter"""
    print("="*60)
    print("LangChain Text Splitter")
    print("="*60)
    
    # Load documents from previous step
    print("\nLoading documents...")
    from data_pipeline.data_loader import LangChainRecipeLoader
    
    loader = LangChainRecipeLoader()
    documents = loader.load_from_processed_file()
    
    print(f"✅ Loaded {len(documents)} documents")
    
    # Split documents
    print("\nSplitting documents into chunks...")
    splitter = LangChainRecipeSplitter()
    chunks = splitter.split_documents(documents)
    
    print(f"✅ Created {len(chunks)} chunks")
    
    # Get statistics
    stats = splitter.get_chunk_statistics(chunks)
    
    print("\n=== Chunking Statistics ===")
    print(f"Total chunks: {stats['total_chunks']}")
    print(f"Average chunk length: {stats['avg_chunk_length']:.0f} characters")
    print(f"Min/Max chunk length: {stats['min_chunk_length']}/{stats['max_chunk_length']}")
    print(f"Documents chunked: {stats['documents_chunked']}")
    print(f"Avg chunks per document: {stats['avg_chunks_per_doc']:.1f}")
    print(f"\nConfiguration:")
    print(f"  Chunk size: {stats['chunk_size_config']}")
    print(f"  Chunk overlap: {stats['chunk_overlap_config']}")
    
    # Show sample chunks
    print("\n=== Sample Chunks ===")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n{i}. {chunk.metadata['title']}")
        print(f"   Length: {len(chunk.page_content)} chars")
        print(f"   Preview: {chunk.page_content[:150]}...")
    
    # Save chunks
    splitter.save_chunks(chunks, 'data/langchain_chunks.json')
    
    print("\n✅ Chunks ready for embedding!")
    print("   Next: Run vector_store.py")


if __name__ == "__main__":
    main()

