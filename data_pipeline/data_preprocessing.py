"""
data_preprocessing.py
Data Preprocessing - Cleans and processes scraped recipe data
"""

import json
import re
from typing import List, Dict
import pandas as pd
import logging

# Import configuration
import config

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class RecipePreprocessor:
    def __init__(self):
        self.dietary_tags = config.DIETARY_TAGS
        self.required_fields = config.REQUIRED_RECIPE_FIELDS
        self.difficulty_thresholds = config.DIFFICULTY_THRESHOLDS
        
    def load_data(self, filename: str = None) -> List[Dict]:
        """Load recipes from JSON file"""
        if filename is None:
            filename = config.RAW_RECIPES_FILE
            
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} recipes from {filename}")
        return data
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        text = ' '.join(text.split())
        text = re.sub(r'[^\w\s\d/.-°½¼¾]', '', text)
        text = text.replace('½', '1/2').replace('¼', '1/4').replace('¾', '3/4')
        
        return text.strip()
    
    def extract_difficulty(self, recipe: Dict) -> str:
        """Infer difficulty level from recipe"""
        ingredient_count = len(recipe.get('ingredients', []))
        instruction_count = len(recipe.get('instructions', []))
        
        total_time = recipe.get('total_time', '')
        time_minutes = self._parse_time_to_minutes(total_time)
        
        # Use thresholds from config
        easy = self.difficulty_thresholds['easy']
        medium = self.difficulty_thresholds['medium']
        
        if (ingredient_count <= easy['max_ingredients'] and 
            instruction_count <= easy['max_instructions'] and 
            time_minutes <= easy['max_time_minutes']):
            return "easy"
        elif (ingredient_count <= medium['max_ingredients'] and 
              instruction_count <= medium['max_instructions'] and 
              time_minutes <= medium['max_time_minutes']):
            return "medium"
        else:
            return "hard"
    
    def _parse_time_to_minutes(self, time_str: str) -> int:
        """Convert time string to minutes"""
        if not time_str:
            return 0
        
        minutes = 0
        
        hour_match = re.search(r'(\d+)\s*h', time_str.lower())
        if hour_match:
            minutes += int(hour_match.group(1)) * 60
        
        min_match = re.search(r'(\d+)\s*m', time_str.lower())
        if min_match:
            minutes += int(min_match.group(1))
        
        return minutes
    
    def detect_dietary_tags(self, recipe: Dict) -> List[str]:
        """Detect dietary tags from recipe content"""
        tags = []
        
        searchable = (
            recipe.get('title', '') + ' ' +
            recipe.get('description', '') + ' ' +
            ' '.join(recipe.get('ingredients', []))
        ).lower()
        
        for tag, keywords in self.dietary_tags.items():
            if any(keyword in searchable for keyword in keywords):
                tags.append(tag)
        
        return tags
    
    def create_full_text(self, recipe: Dict) -> str:
        """Create full-text representation for embedding"""
        parts = []
        
        if recipe.get('title'):
            parts.append(f"Recipe: {recipe['title']}")
        
        if recipe.get('description'):
            parts.append(f"Description: {recipe['description']}")
        
        if recipe.get('prep_time'):
            parts.append(f"Prep time: {recipe['prep_time']}")
        if recipe.get('cook_time'):
            parts.append(f"Cook time: {recipe['cook_time']}")
        
        if recipe.get('ingredients'):
            ingredients_text = "Ingredients: " + ", ".join(recipe['ingredients'])
            parts.append(ingredients_text)
        
        if recipe.get('instructions'):
            instructions_text = "Instructions: " + " ".join(recipe['instructions'])
            parts.append(instructions_text)
        
        if recipe.get('nutrition'):
            nutrition_items = [f"{k}: {v}" for k, v in recipe['nutrition'].items()]
            parts.append("Nutrition: " + ", ".join(nutrition_items))
        
        return "\n\n".join(parts)
    
    def process_recipe(self, recipe: Dict) -> Dict:
        """Process a single recipe"""
        try:
            recipe['title'] = self.clean_text(recipe.get('title', ''))
            recipe['description'] = self.clean_text(recipe.get('description', ''))

            # Fix: Convert list categories/cuisines to strings to prevent errors
            if isinstance(recipe.get('category'), list):
                recipe['category'] = ", ".join([str(x) for x in recipe['category']])
            
            if isinstance(recipe.get('cuisine'), list):
                recipe['cuisine'] = ", ".join([str(x) for x in recipe['cuisine']])
            
            recipe['ingredients'] = [
                self.clean_text(ing) for ing in recipe.get('ingredients', [])
            ]
            recipe['instructions'] = [
                self.clean_text(inst) for inst in recipe.get('instructions', [])
            ]
            
            recipe['difficulty'] = self.extract_difficulty(recipe)
            recipe['dietary_tags'] = self.detect_dietary_tags(recipe)
            recipe['full_text'] = self.create_full_text(recipe)
            
            if 'id' not in recipe:
                recipe['id'] = recipe.get('url', '').split('/')[-2] if recipe.get('url') else None
            
            return recipe
            
        except Exception as e:
            logger.error(f"Error processing recipe: {e}")
            return recipe
    
    def process_all_recipes(self, recipes: List[Dict]) -> List[Dict]:
        """Process all recipes"""
        processed = []
        
        for i, recipe in enumerate(recipes, 1):
            logger.info(f"Processing recipe {i}/{len(recipes)}")
            processed_recipe = self.process_recipe(recipe)
            
            # Check required fields from config
            has_required = all(
                processed_recipe.get(field) for field in self.required_fields
            )
            
            if has_required:
                processed.append(processed_recipe)
            else:
                logger.warning(f"Skipping incomplete recipe: {recipe.get('title', 'Unknown')}")
        
        logger.info(f"Successfully processed {len(processed)} recipes")
        return processed
    
    def remove_duplicates(self, recipes: List[Dict]) -> List[Dict]:
        """Remove duplicate recipes based on title similarity"""
        seen_titles = set()
        unique_recipes = []
        
        for recipe in recipes:
            title_normalized = recipe.get('title', '').lower().strip()
            
            if title_normalized and title_normalized not in seen_titles:
                seen_titles.add(title_normalized)
                unique_recipes.append(recipe)
            else:
                logger.info(f"Removing duplicate: {recipe.get('title')}")
        
        logger.info(f"Removed {len(recipes) - len(unique_recipes)} duplicates")
        return unique_recipes
    
    def analyze_dataset(self, recipes: List[Dict]) -> Dict:
        """Analyze processed dataset"""
        df = pd.DataFrame(recipes)
        
        analysis = {
            'total_recipes': len(recipes),
            'categories': df['category'].value_counts().to_dict() if 'category' in df else {},
            'cuisines': df['cuisine'].value_counts().to_dict() if 'cuisine' in df else {},
            'difficulty_distribution': df['difficulty'].value_counts().to_dict() if 'difficulty' in df else {},
            'avg_ingredients': df['ingredients'].apply(len).mean() if 'ingredients' in df else 0,
            'avg_instructions': df['instructions'].apply(len).mean() if 'instructions' in df else 0,
            'dietary_tags_frequency': {}
        }
        
        if 'dietary_tags' in df:
            all_tags = [tag for tags in df['dietary_tags'] for tag in tags]
            from collections import Counter
            analysis['dietary_tags_frequency'] = dict(Counter(all_tags))
        
        return analysis
    
    def save_processed_data(self, recipes: List[Dict], filename: str = None):
        """Save processed recipes to JSON"""
        if filename is None:
            filename = config.PROCESSED_RECIPES_FILE
            
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(recipes, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(recipes)} processed recipes to {filename}")
    
    def save_analysis(self, analysis: Dict, filename: str = None):
        """Save dataset analysis to JSON"""
        if filename is None:
            filename = config.ANALYSIS_FILE
            
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved analysis to {filename}")


if __name__ == "__main__":
    preprocessor = RecipePreprocessor()
    
    # Load raw data from config path
    raw_recipes = preprocessor.load_data()
    
    # Process recipes
    processed_recipes = preprocessor.process_all_recipes(raw_recipes)
    
    # Remove duplicates
    unique_recipes = preprocessor.remove_duplicates(processed_recipes)
    
    # Analyze dataset
    analysis = preprocessor.analyze_dataset(unique_recipes)
    
    print("\n=== Dataset Analysis ===")
    print(f"Total recipes: {analysis['total_recipes']}")
    print(f"Average ingredients per recipe: {analysis['avg_ingredients']:.1f}")
    print(f"Average instructions per recipe: {analysis['avg_instructions']:.1f}")
    print(f"\nDifficulty distribution: {analysis['difficulty_distribution']}")
    print(f"\nDietary tags: {analysis['dietary_tags_frequency']}")
    
    # Save to config paths
    preprocessor.save_processed_data(unique_recipes)
    preprocessor.save_analysis(analysis)
    
    print(f"\n✅ Data saved to: {config.PROCESSED_RECIPES_FILE}")
    print(f"✅ Analysis saved to: {config.ANALYSIS_FILE}")