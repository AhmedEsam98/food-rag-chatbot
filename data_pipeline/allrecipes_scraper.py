"""
allrecipes_scraper_robust.py
Robust AllRecipes scraper with multiple strategies
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
from typing import List, Dict, Optional
import logging
import config
from tqdm import tqdm

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class RobustAllRecipesScraper:
    """Robust scraper with multiple fallback strategies"""
    
    def __init__(self):
        self.base_url = "https://www.allrecipes.com"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0',
            'DNT': '1'
        })
        self.delay = config.SCRAPING_DELAY
    
    def test_connection(self) -> bool:
        """Test connection to AllRecipes"""
        try:
            response = self.session.get(self.base_url, timeout=10)
            logger.info(f"Connection test: {response.status_code}")
            
            if response.status_code == 200:
                logger.info("✅ Connection successful")
                return True
            else:
                logger.warning(f"⚠️ Status code: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"❌ Connection failed: {e}")
            return False
    
    def get_recipe_urls_from_search(self, query: str, max_results: int = 20) -> List[str]:
        """
        Get recipe URLs using AllRecipes search
        
        Args:
            query: Search query (e.g., "chicken", "pasta")
            max_results: Maximum URLs to return
            
        Returns:
            List of recipe URLs
        """
        urls = set()
        
        try:
            # AllRecipes search URL
            search_url = f"{self.base_url}/search?q={query.replace(' ', '+')}"
            logger.info(f"Searching: {search_url}")
            
            response = self.session.get(search_url, timeout=10)
            
            if response.status_code != 200:
                logger.warning(f"Search failed: {response.status_code}")
                return list(urls)
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Strategy 1: Find all <a> tags with /recipe/ in href
            for link in soup.find_all('a', href=True):
                href = link['href']
                
                if '/recipe/' in href and re.search(r'/recipe/\d+', href):
                    # Build complete URL
                    if href.startswith('http'):
                        full_url = href
                    elif href.startswith('/'):
                        full_url = self.base_url + href
                    else:
                        continue
                    
                    # Clean URL
                    full_url = full_url.split('?')[0].split('#')[0]
                    urls.add(full_url)
                    
                    if len(urls) >= max_results:
                        break
            
            logger.info(f"Found {len(urls)} URLs for '{query}'")
            
        except Exception as e:
            logger.error(f"Error in search: {e}")
        
        return list(urls)[:max_results]
    
    def get_recipe_urls_from_category(self, category: str, max_results: int = 20) -> List[str]:
        """
        Get URLs from category page
        
        Args:
            category: Category name (e.g., "breakfast-and-brunch")
            max_results: Maximum URLs
            
        Returns:
            List of URLs
        """
        urls = set()
        
        try:
            # Try multiple category URL patterns
            url_patterns = [
                f"{self.base_url}/recipes/{category}/",
                f"{self.base_url}/gallery/{category}/",
                f"{self.base_url}/{category}/"
            ]
            
            for url in url_patterns:
                logger.info(f"Trying: {url}")
                
                try:
                    response = self.session.get(url, timeout=10)
                    
                    if response.status_code != 200:
                        continue
                    
                    soup = BeautifulSoup(response.content, 'html.parser')
                    
                    # Find recipe links
                    for link in soup.find_all('a', href=True):
                        href = link['href']
                        
                        if '/recipe/' in href and re.search(r'/recipe/\d+', href):
                            if href.startswith('http'):
                                full_url = href
                            elif href.startswith('/'):
                                full_url = self.base_url + href
                            else:
                                continue
                            
                            full_url = full_url.split('?')[0].split('#')[0]
                            urls.add(full_url)
                            
                            if len(urls) >= max_results:
                                break
                    
                    if urls:
                        logger.info(f"Found {len(urls)} URLs from {url}")
                        break
                        
                except Exception as e:
                    logger.debug(f"Pattern failed: {url} - {e}")
                    continue
            
        except Exception as e:
            logger.error(f"Error getting URLs from category: {e}")
        
        return list(urls)[:max_results]
    
    def scrape_recipe(self, url: str) -> Optional[Dict]:
        """
        Scrape single recipe with multiple strategies
        
        Args:
            url: Recipe URL
            
        Returns:
            Recipe dictionary or None
        """
        try:
            logger.info(f"Scraping: {url}")
            
            response = self.session.get(url, timeout=15)
            
            if response.status_code != 200:
                logger.warning(f"Failed to fetch {url}: {response.status_code}")
                return None
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Strategy 1: Try JSON-LD Schema (most reliable)
            recipe = self._extract_from_json_ld(soup, url)
            if recipe and self._is_valid_recipe(recipe):
                logger.info(f"✅ Scraped via JSON-LD: {recipe['title']}")
                return recipe
            
            # Strategy 2: Try microdata/HTML5
            recipe = self._extract_from_html(soup, url)
            if recipe and self._is_valid_recipe(recipe):
                logger.info(f"✅ Scraped via HTML: {recipe['title']}")
                return recipe
            
            logger.warning(f"⚠️ Could not extract recipe from {url}")
            return None
            
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def _extract_from_json_ld(self, soup: BeautifulSoup, url: str) -> Optional[Dict]:
        """Extract recipe from JSON-LD schema"""
        try:
            scripts = soup.find_all('script', type='application/ld+json')
            
            for script in scripts:
                try:
                    data = json.loads(script.string)
                    
                    # Handle both single object and list
                    if isinstance(data, list):
                        for item in data:
                            if self._is_recipe_schema(item):
                                return self._parse_recipe_schema(item, url)
                    elif self._is_recipe_schema(data):
                        return self._parse_recipe_schema(data, url)
                        
                except (json.JSONDecodeError, AttributeError):
                    continue
            
        except Exception as e:
            logger.debug(f"JSON-LD extraction failed: {e}")
        
        return None
    
    def _is_recipe_schema(self, data: dict) -> bool:
        """Check if data is a Recipe schema"""
        schema_type = data.get('@type', '')
        return schema_type == 'Recipe' or 'Recipe' in schema_type
    
    def _parse_recipe_schema(self, schema: dict, url: str) -> Dict:
        """Parse Recipe schema to our format"""
        recipe = {
            'url': url,
            'title': schema.get('name', ''),
            'description': schema.get('description', ''),
            'ingredients': [],
            'instructions': [],
            'prep_time': self._parse_duration(schema.get('prepTime', '')),
            'cook_time': self._parse_duration(schema.get('cookTime', '')),
            'total_time': self._parse_duration(schema.get('totalTime', '')),
            'servings': self._extract_servings(schema),
            'nutrition': self._extract_nutrition(schema),
            'rating': self._extract_rating(schema),
            'category': schema.get('recipeCategory', ''),
            'cuisine': schema.get('recipeCuisine', '')
        }
        
        # Ingredients
        ingredients = schema.get('recipeIngredient', [])
        if isinstance(ingredients, list):
            recipe['ingredients'] = [str(i) for i in ingredients if i]
        
        # Instructions
        instructions = schema.get('recipeInstructions', [])
        if isinstance(instructions, list):
            for inst in instructions:
                if isinstance(inst, dict):
                    text = inst.get('text', '')
                    if text:
                        recipe['instructions'].append(text)
                elif isinstance(inst, str):
                    recipe['instructions'].append(inst)
        elif isinstance(instructions, str):
            recipe['instructions'] = [instructions]
        
        return recipe
    
    def _parse_duration(self, duration: str) -> str:
        """Parse ISO 8601 duration to readable format"""
        if not duration or not duration.startswith('PT'):
            return ''
        
        try:
            duration = duration.replace('PT', '')
            hours = minutes = 0
            
            if 'H' in duration:
                hours = int(duration.split('H')[0])
                duration = duration.split('H')[1]
            
            if 'M' in duration:
                minutes = int(duration.split('M')[0])
            
            parts = []
            if hours:
                parts.append(f"{hours}h")
            if minutes:
                parts.append(f"{minutes}m")
            
            return ' '.join(parts)
        except:
            return duration
    
    def _extract_servings(self, schema: dict) -> str:
        """Extract servings from schema"""
        servings = schema.get('recipeYield', '')
        if isinstance(servings, list):
            return str(servings[0]) if servings else ''
        return str(servings)
    
    def _extract_nutrition(self, schema: dict) -> dict:
        """Extract nutrition info"""
        nutrition = {}
        if 'nutrition' in schema:
            nut = schema['nutrition']
            if isinstance(nut, dict):
                nutrition = {
                    'Calories': nut.get('calories', ''),
                    'Fat': nut.get('fatContent', ''),
                    'Carbs': nut.get('carbohydrateContent', ''),
                    'Protein': nut.get('proteinContent', '')
                }
        return nutrition
    
    def _extract_rating(self, schema: dict) -> str:
        """Extract rating"""
        if 'aggregateRating' in schema:
            rating = schema['aggregateRating']
            if isinstance(rating, dict):
                return str(rating.get('ratingValue', ''))
        return ''
    
    def _extract_from_html(self, soup: BeautifulSoup, url: str) -> Optional[Dict]:
        """Fallback HTML extraction"""
        recipe = {
            'url': url,
            'title': '',
            'description': '',
            'ingredients': [],
            'instructions': [],
            'prep_time': '',
            'cook_time': '',
            'total_time': '',
            'servings': '',
            'nutrition': {},
            'rating': '',
            'category': '',
            'cuisine': ''
        }
        
        # Title
        title = soup.find('h1')
        if title:
            recipe['title'] = title.get_text(strip=True)
        
        # Description
        desc = soup.find('p', class_=re.compile('descript', re.I))
        if desc:
            recipe['description'] = desc.get_text(strip=True)
        
        # Ingredients
        for pattern in ['ingredient', 'recipeIngredient', 'mntl-structured-ingredients']:
            ingredients = soup.find_all(class_=re.compile(pattern, re.I))
            if ingredients:
                recipe['ingredients'] = [i.get_text(strip=True) for i in ingredients if i.get_text(strip=True)]
                break
        
        # Instructions
        for pattern in ['instruction', 'recipeInstructions', 'step', 'mntl-sc-block-html']:
            instructions = soup.find_all(class_=re.compile(pattern, re.I))
            if instructions:
                recipe['instructions'] = [i.get_text(strip=True) for i in instructions if i.get_text(strip=True)]
                break
        
        return recipe
    
    def _is_valid_recipe(self, recipe: Dict) -> bool:
        """Check if recipe has minimum required data"""
        return (
            recipe.get('title') and
            len(recipe.get('ingredients', [])) >= 2 and
            len(recipe.get('instructions', [])) >= 1
        )
    
    def scrape_multiple_queries(
        self,
        queries: List[str],
        recipes_per_query: int = 10
    ) -> List[Dict]:
        """
        Scrape recipes for multiple search queries
        
        Args:
            queries: List of search queries
            recipes_per_query: Recipes per query
            
        Returns:
            List of recipes
        """
        all_recipes = []
        
        for query in queries:
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing query: '{query}'")
            logger.info(f"{'='*60}")
            
            # Get URLs
            urls = self.get_recipe_urls_from_search(query, max_results=recipes_per_query)
            
            if not urls:
                logger.warning(f"No URLs found for '{query}'")
                continue
            
            logger.info(f"Found {len(urls)} URLs, scraping...")
            
            # Scrape each URL
            for i, url in enumerate(urls, 1):
                logger.info(f"[{i}/{len(urls)}] {url}")
                
                recipe = self.scrape_recipe(url)
                if recipe:
                    all_recipes.append(recipe)
                
                time.sleep(self.delay)
            
            logger.info(f"Completed '{query}': {len([r for r in all_recipes])} total recipes")
        
        return all_recipes
    
    def save_recipes(self, recipes: List[Dict], filename: str = None):
        """Save recipes to JSON"""
        if filename is None:
            filename = config.RAW_RECIPES_FILE
        
        filename.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(recipes, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Saved {len(recipes)} recipes to {filename}")


def main():
    print("="*60)
    print("Robust AllRecipes Scraper")
    print("="*60)
    
    scraper = RobustAllRecipesScraper()
    
    # Test connection
    print("\n1. Testing connection...")
    if not scraper.test_connection():
        print("❌ Cannot connect to AllRecipes")
        print("\nPossible issues:")
        print("  - Network/firewall blocking")
        print("  - AllRecipes blocking your region")
        print("  - Site temporarily down")
        return
    
    print("✅ Connected successfully!")
    
    # Define search queries
    queries = [
        "chicken",
        "pasta",
        "breakfast",
        "dessert",
        "salad"
    ]
    
    print(f"\n2. Search queries: {', '.join(queries)}")
    recipes_per_query = min(config.MAX_RECIPES_PER_CATEGORY, 10)
    print(f"   Getting {recipes_per_query} recipes per query")
    print(f"   Total target: ~{len(queries) * recipes_per_query} recipes")
    
    print("\n3. Starting scraping...")
    print("   (This will take several minutes...)\n")
    
    # Scrape
    recipes = scraper.scrape_multiple_queries(queries, recipes_per_query)
    
    # Save
    if recipes:
        scraper.save_recipes(recipes)
        
        print(f"\n{'='*60}")
        print(f"✅ SUCCESS! Scraped {len(recipes)} recipes")
        print(f"✅ Saved to: {config.RAW_RECIPES_FILE}")
        print(f"{'='*60}")
        
        print("\n📊 Summary by query:")
        for query in queries:
            count = sum(1 for r in recipes if query.lower() in str(r).lower())
            print(f"   {query}: ~{count} recipes")
        
        print("\n📝 Next steps:")
        print("   python data_preprocessing.py")
        print("   python langchain_1_data_loader.py")
    else:
        print("\n❌ No recipes scraped!")
        print("   AllRecipes may have changed their structure")


if __name__ == "__main__":
    main()