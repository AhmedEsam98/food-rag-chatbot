"""
1_data_loader.py
LangChain Data Loader - Load and convert recipes to LangChain Documents
"""

import json
import logging
from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import JSONLoader
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class LangChainRecipeLoader:
    """Load recipes and convert to LangChain Documents"""
    
    def __init__(self):
        self.recipes = []
        self.documents = []
    
    def load_from_processed_file(self, filename: str = None) -> List[Document]:
        """
        Load recipes from processed JSON file
        
        Args:
            filename: Path to processed recipes file
            
        Returns:
            List of LangChain Documents
        """
        if filename is None:
            filename = config.PROCESSED_RECIPES_FILE
        
        logger.info(f"Loading recipes from {filename}")
        
        with open(filename, 'r', encoding='utf-8') as f:
            self.recipes = json.load(f)
        
        logger.info(f"Loaded {len(self.recipes)} recipes")
        
        # Convert to LangChain Documents
        self.documents = self._convert_to_documents(self.recipes)
        
        logger.info(f"Created {len(self.documents)} LangChain documents")
        
        return self.documents
    
    def _convert_to_documents(self, recipes: List[dict]) -> List[Document]:
        """
        Convert recipes to LangChain Document objects
        
        Args:
            recipes: List of recipe dictionaries
            
        Returns:
            List of LangChain Documents
        """
        documents = []
        
        for recipe in recipes:
            # Create content from recipe
            content_parts = []
            
            # Title and description
            if recipe.get('title'):
                content_parts.append(f"Recipe: {recipe['title']}")
            
            if recipe.get('description'):
                content_parts.append(f"Description: {recipe['description']}")
            
            # Basic info
            if recipe.get('category'):
                content_parts.append(f"Category: {recipe['category']}")
            
            if recipe.get('cuisine'):
                content_parts.append(f"Cuisine: {recipe['cuisine']}")
            
            if recipe.get('difficulty'):
                content_parts.append(f"Difficulty: {recipe['difficulty']}")
            
            # Time information
            time_info = []
            if recipe.get('prep_time'):
                time_info.append(f"Prep: {recipe['prep_time']}")
            if recipe.get('cook_time'):
                time_info.append(f"Cook: {recipe['cook_time']}")
            if time_info:
                content_parts.append(", ".join(time_info))
            
            # Ingredients
            if recipe.get('ingredients'):
                ingredients_text = "Ingredients:\n" + "\n".join(
                    [f"- {ing}" for ing in recipe['ingredients']]
                )
                content_parts.append(ingredients_text)
            
            # Instructions
            if recipe.get('instructions'):
                instructions_text = "Instructions:\n" + "\n".join(
                    [f"{i+1}. {inst}" for i, inst in enumerate(recipe['instructions'])]
                )
                content_parts.append(instructions_text)
            
            # Nutrition
            if recipe.get('nutrition'):
                nutrition_text = "Nutrition:\n" + "\n".join(
                    [f"{k}: {v}" for k, v in recipe['nutrition'].items()]
                )
                content_parts.append(nutrition_text)
            
            # Combine all parts
            page_content = "\n\n".join(content_parts)
            
            # Create metadata (LangChain requires simple types only)
            metadata = {
                'title': recipe.get('title', 'Unknown'),
                'category': recipe.get('category', ''),
                'cuisine': recipe.get('cuisine', ''),
                'difficulty': recipe.get('difficulty', ''),
                'dietary_tags': ', '.join(recipe.get('dietary_tags', [])),  # Convert list to string
                'source': recipe.get('url', ''),
                'recipe_id': recipe.get('id', '')
            }
            
            # Create LangChain Document
            doc = Document(page_content=page_content, metadata=metadata)
            documents.append(doc)
        
        return documents
    
    def load_from_raw_file(self, filename: str = None) -> List[Document]:
        """
        Load from raw scraped data (if you want to skip preprocessing)
        
        Args:
            filename: Path to raw recipes file
            
        Returns:
            List of LangChain Documents
        """
        if filename is None:
            filename = config.RAW_RECIPES_FILE
        
        logger.info(f"Loading raw recipes from {filename}")
        
        with open(filename, 'r', encoding='utf-8') as f:
            raw_recipes = json.load(f)
        
        logger.info(f"Loaded {len(raw_recipes)} raw recipes")
        
        # Process and convert (simplified version)
        self.documents = []
        for recipe in raw_recipes:
            if recipe.get('title') and recipe.get('ingredients'):
                # Create simple content
                content = f"Recipe: {recipe['title']}\n\n"
                
                if recipe.get('description'):
                    content += f"{recipe['description']}\n\n"
                
                if recipe.get('ingredients'):
                    content += "Ingredients:\n" + "\n".join(recipe['ingredients']) + "\n\n"
                
                if recipe.get('instructions'):
                    content += "Instructions:\n" + "\n".join(recipe['instructions'])
                
                metadata = {
                    'title': recipe.get('title', ''),
                    'category': recipe.get('category', ''),
                    'source': recipe.get('url', '')
                }
                
                doc = Document(page_content=content, metadata=metadata)
                self.documents.append(doc)
        
        logger.info(f"Created {len(self.documents)} documents from raw data")
        
        return self.documents
    
    def get_statistics(self) -> dict:
        """Get statistics about loaded documents"""
        if not self.documents:
            return {'error': 'No documents loaded'}
        
        total_chars = sum(len(doc.page_content) for doc in self.documents)
        
        categories = {}
        for doc in self.documents:
            cat = doc.metadata.get('category', 'unknown')
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            'total_documents': len(self.documents),
            'total_characters': total_chars,
            'avg_chars_per_doc': total_chars / len(self.documents),
            'categories': categories
        }
    
    def save_documents(self, filename: str = 'langchain_documents.json'):
        """Save documents to file (for inspection)"""
        data = []
        for doc in self.documents:
            data.append({
                'content': doc.page_content,
                'metadata': doc.metadata
            })
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(data)} documents to {filename}")


def main():
    """Test the loader"""
    print("="*60)
    print("LangChain Recipe Loader")
    print("="*60)
    
    loader = LangChainRecipeLoader()
    
    # Load from processed file
    print("\nLoading recipes...")
    documents = loader.load_from_processed_file()
    
    print(f"\n✅ Loaded {len(documents)} documents")
    
    # Show statistics
    stats = loader.get_statistics()
    print("\n=== Statistics ===")
    print(f"Total documents: {stats['total_documents']}")
    print(f"Total characters: {stats['total_characters']:,}")
    print(f"Avg chars per doc: {stats['avg_chars_per_doc']:.0f}")
    print(f"\nCategories: {stats['categories']}")
    
    # Show sample document
    if documents:
        print("\n=== Sample Document ===")
        sample = documents[0]
        print(f"Title: {sample.metadata['title']}")
        print(f"Category: {sample.metadata['category']}")
        print(f"Content preview:\n{sample.page_content[:300]}...")
    
    # Save for inspection
    loader.save_documents('data/langchain_documents.json')
    
    print("\n✅ Documents ready for chunking!")
    print("   Next: Run text_splitter.py")


if __name__ == "__main__":
    main()