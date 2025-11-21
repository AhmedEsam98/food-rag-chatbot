"""
config.py
Configuration settings for Food RAG Chatbot
All project settings centralized in one place
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# SYSTEM & ENVIRONMENT SETTINGS
# ============================================================================

# Environment: 'development' or 'production'
ENVIRONMENT = os.getenv("ENVIRONMENT", "development").lower()
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# Logging settings
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_TO_FILE = True

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Base directory (project root)
BASE_DIR = Path(__file__).parent.absolute()

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHUNKS_DATA_DIR = DATA_DIR / "chunks"

# Vector database directory
VECTOR_DB_DIR = BASE_DIR / "food_vector_db"
LOG_FILE = BASE_DIR / "chatbot.log"

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CHUNKS_DATA_DIR, VECTOR_DB_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================================
# API & SERVER SETTINGS (NEW)
# ============================================================================

# Host and Port for the FastAPI server
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))

# CORS Settings (Security for Frontend connection)
# In production, replace "*" with specific domain like "https://myapp.com"
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

# ============================================================================
# DATA SCRAPING SETTINGS
# ============================================================================

# AllRecipes scraping configuration
ALLRECIPES_BASE_URL = "https://www.allrecipes.com"

# User agent for web scraping
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"

# Categories to scrape
RECIPE_CATEGORIES = [
    'breakfast-and-brunch',
    'lunch',
    'dinner',
    'appetizers-and-snacks',
    'desserts',
    'salad',
    'soups-stews-and-chili',
    'side-dishes',
    'main-dishes',
    'bread',
    'drinks',
    'pasta',
    'seafood',
    'chicken',
    'beef',
    'pork',
    'vegetarian',
    'vegan'
]

# Maximum recipes per category
MAX_RECIPES_PER_CATEGORY = 50

# Delay between requests (seconds) - Be respectful to servers!
SCRAPING_DELAY = 2.0

# Request timeout (seconds)
REQUEST_TIMEOUT = 10

# ============================================================================
# DATA PREPROCESSING SETTINGS
# ============================================================================

# Dietary tags to detect
DIETARY_TAGS = {
    'vegetarian': ['vegetarian', 'no meat', 'meatless', 'veggie'],
    'vegan': ['vegan', 'plant-based', 'dairy-free eggs-free'],
    'gluten-free': ['gluten-free', 'gluten free', 'no gluten'],
    'dairy-free': ['dairy-free', 'dairy free', 'lactose-free', 'no dairy'],
    'low-carb': ['low-carb', 'keto', 'ketogenic', 'low carb'],
    'high-protein': ['high-protein', 'protein-rich', 'high protein'],
    'paleo': ['paleo', 'paleolithic'],
    'whole30': ['whole30', 'whole 30'],
    'sugar-free': ['sugar-free', 'no sugar', 'sugar free'],
    'nut-free': ['nut-free', 'nut free', 'no nuts']
}

# Minimum required fields for valid recipe
REQUIRED_RECIPE_FIELDS = ['title', 'ingredients', 'instructions']

# Difficulty thresholds
DIFFICULTY_THRESHOLDS = {
    'easy': {
        'max_ingredients': 5,
        'max_instructions': 5,
        'max_time_minutes': 30
    },
    'medium': {
        'max_ingredients': 10,
        'max_instructions': 10,
        'max_time_minutes': 60
    }
    # Anything above medium is considered 'hard'
}

# ============================================================================
# TEXT CHUNKING SETTINGS
# ============================================================================

# Chunk size in characters
CHUNK_SIZE = 512

# Overlap between chunks
CHUNK_OVERLAP = 50

# Chunk separators (in order of priority)
CHUNK_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# Chunk types
CHUNK_TYPES = ['overview', 'ingredients', 'instructions', 'nutrition']

# ============================================================================
# EMBEDDING SETTINGS
# ============================================================================

# Embedding model options:
# - 'all-MiniLM-L6-v2': Fast, 384 dimensions (recommended for development)
# - 'all-mpnet-base-v2': Better quality, 768 dimensions
# - 'all-MiniLM-L12-v2': Balanced, 384 dimensions
# - 'multi-qa-mpnet-base-dot-v1': Optimized for Q&A
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Batch size for embedding creation
EMBEDDING_BATCH_SIZE = 32

# Save embeddings to file
SAVE_EMBEDDINGS = True

# Embeddings file path
EMBEDDINGS_FILE = PROCESSED_DATA_DIR / "recipe_embeddings.npy"

# ============================================================================
# VECTOR DATABASE SETTINGS
# ============================================================================

# ChromaDB collection name
COLLECTION_NAME = "food_recipes"

# Distance metric: 'cosine', 'l2', 'ip' (inner product)
DISTANCE_METRIC = "cosine"

# Persist vector database
PERSIST_VECTOR_DB = True

# ============================================================================
# RAG RETRIEVAL SETTINGS
# ============================================================================

# Number of documents to retrieve
DEFAULT_TOP_K = 5

# Use query expansion
USE_QUERY_EXPANSION = True

# Query expansion terms
QUERY_EXPANSION_TERMS = {
    'quick': ['fast', 'easy', 'simple', 'rapid', 'speedy'],
    'healthy': ['nutritious', 'wholesome', 'low-calorie', 'diet', 'light'],
    'dessert': ['sweet', 'cake', 'pastry', 'treat', 'pudding'],
    'breakfast': ['morning meal', 'brunch', 'morning'],
    'dinner': ['supper', 'evening meal', 'main course'],
    'lunch': ['midday meal', 'afternoon meal'],
    'vegetarian': ['meatless', 'plant-based', 'veggie', 'no meat'],
    'spicy': ['hot', 'fiery', 'piquant', 'zesty'],
    'creamy': ['rich', 'smooth', 'velvety'],
    'crunchy': ['crispy', 'crisp', 'crackly']
}

# Maximum query expansion variations
MAX_QUERY_EXPANSIONS = 3

# Use reranking
USE_RERANKING = False

# Number of initial results for reranking
RERANKING_INITIAL_K = 20

# ============================================================================
# LLM GENERATION SETTINGS
# ============================================================================

# OpenAI API settings
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', None)

# LLM model options:
# - 'gpt-3.5-turbo': Fast and cost-effective
# - 'gpt-4': Higher quality but slower and more expensive
# - 'gpt-4-turbo': Balanced option
LLM_MODEL = "gpt-3.5-turbo"

# Generation parameters
LLM_TEMPERATURE = 0.7  # 0.0 = deterministic, 1.0 = creative
LLM_MAX_TOKENS = 500   # Maximum response length
LLM_TOP_P = 0.9        # Nucleus sampling

# System prompt for the chatbot
SYSTEM_PROMPT = """You are a helpful, friendly food and cooking assistant. 
Your goal is to help users with recipes, cooking techniques, ingredient suggestions, 
and nutritional information.

Guidelines:
- Be warm, conversational, and encouraging
- Provide accurate information based on the context
- If you mention a specific recipe, include its name
- Suggest alternatives when appropriate
- Be practical and consider common cooking challenges
- If the context doesn't contain the answer, say so politely
- Always prioritize food safety
- Be respectful of dietary restrictions and preferences"""

# Use mock generation if no API key
USE_MOCK_GENERATION = OPENAI_API_KEY is None

# Context window size (number of sources to include)
MAX_CONTEXT_SOURCES = 3

# ============================================================================
# CHATBOT SETTINGS
# ============================================================================

# Maximum conversation history to keep
MAX_CONVERSATION_HISTORY = 10

# Show sources in response
SHOW_SOURCES = True

# Enable conversation memory
USE_CONVERSATION_MEMORY = True

# Filters for different query types
QUERY_TYPE_FILTERS = {
    'breakfast': {'category': 'breakfast-and-brunch'},
    'lunch': {'category': 'lunch'},
    'dinner': {'category': 'dinner'},
    'dessert': {'category': 'desserts'},
    'appetizer': {'category': 'appetizers-and-snacks'}
}

# ============================================================================
# FILE PATHS
# ============================================================================

# Raw scraped data
RAW_RECIPES_FILE = RAW_DATA_DIR / "allrecipes_data.json"

# Processed recipes
PROCESSED_RECIPES_FILE = PROCESSED_DATA_DIR / "processed_recipes.json"

# Dataset analysis
ANALYSIS_FILE = PROCESSED_DATA_DIR / "dataset_analysis.json"

# Recipe chunks
CHUNKS_FILE = CHUNKS_DATA_DIR / "recipe_chunks.json"

# Chunk statistics
CHUNK_STATS_FILE = CHUNKS_DATA_DIR / "chunk_statistics.json"

# ============================================================================
# LOGGING SETTINGS
# ============================================================================

# Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_LEVEL = "INFO"

# Log format
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Log to file
LOG_TO_FILE = True

# Log file path
LOG_FILE = BASE_DIR / "chatbot.log"

# ============================================================================
# PERFORMANCE SETTINGS
# ============================================================================

# Enable caching
USE_CACHE = True

# Cache directory
CACHE_DIR = BASE_DIR / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

# Number of worker threads for parallel processing
NUM_WORKERS = 4

# Enable GPU for embeddings (if available)
USE_GPU = True

# ============================================================================
# EVALUATION SETTINGS
# ============================================================================

# Test queries for evaluation
TEST_QUERIES = [
    "How do I make chocolate chip cookies?",
    "What are some quick breakfast recipes?",
    "Show me vegetarian pasta dishes",
    "How long should I cook chicken breast?",
    "What can I make with eggs and cheese?",
    "Healthy dessert recipes",
    "How to make pizza dough from scratch?",
    "Best spices for chicken curry"
]

# Metrics to track
TRACK_METRICS = True

# Metrics file
METRICS_FILE = BASE_DIR / "metrics.json"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_config_dict():
    """Return all configuration as dictionary"""
    return {
        'paths': {
            'base_dir': str(BASE_DIR),
            'data_dir': str(DATA_DIR),
            'vector_db_dir': str(VECTOR_DB_DIR)
        },
        'scraping': {
            'base_url': ALLRECIPES_BASE_URL,
            'categories': RECIPE_CATEGORIES,
            'max_recipes_per_category': MAX_RECIPES_PER_CATEGORY,
            'delay': SCRAPING_DELAY
        },
        'preprocessing': {
            'dietary_tags': DIETARY_TAGS,
            'required_fields': REQUIRED_RECIPE_FIELDS
        },
        'chunking': {
            'chunk_size': CHUNK_SIZE,
            'chunk_overlap': CHUNK_OVERLAP
        },
        'embeddings': {
            'model_name': EMBEDDING_MODEL_NAME,
            'batch_size': EMBEDDING_BATCH_SIZE
        },
        'vector_db': {
            'collection_name': COLLECTION_NAME,
            'distance_metric': DISTANCE_METRIC
        },
        'retrieval': {
            'default_top_k': DEFAULT_TOP_K,
            'use_query_expansion': USE_QUERY_EXPANSION,
            'use_reranking': USE_RERANKING
        },
        'llm': {
            'model': LLM_MODEL,
            'temperature': LLM_TEMPERATURE,
            'max_tokens': LLM_MAX_TOKENS,
            'use_mock': USE_MOCK_GENERATION
        },
        'chatbot': {
            'max_history': MAX_CONVERSATION_HISTORY,
            'show_sources': SHOW_SOURCES
        }
    }


def print_config():
    """Pretty print configuration"""
    import json
    config = get_config_dict()
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    print("=" * 60)
    print("Food RAG Chatbot - Configuration")
    print("=" * 60)
    print_config()
    print("\n" + "=" * 60)
    print(f"Directories created:")
    print(f"  - Data: {DATA_DIR}")
    print(f"  - Vector DB: {VECTOR_DB_DIR}")
    print(f"  - Cache: {CACHE_DIR}")
    print("=" * 60)