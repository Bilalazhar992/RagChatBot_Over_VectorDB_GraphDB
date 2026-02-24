"""
Web scraping module for extracting content from websites
"""

import requests
from bs4 import BeautifulSoup
from typing import Dict, List
import time
import config
import utils
from urllib.parse import urljoin, urlparse


class WebScraper:
    """Web scraper class for extracting content from URLs"""
    
    def __init__(self):
        self.headers = {
            'User-Agent': config.USER_AGENT
        }
        self.timeout = config.REQUEST_TIMEOUT
    
    def scrape_website(self, url: str, extract_links: bool = False) -> Dict[str, any]:
        """
        Scrape website and extract content
        
        Args:
            url: Website URL to scrape
            extract_links: Whether to also extract links from the page
            
        Returns:
            Dictionary containing scraped data
        """
        # Validate URL
        if not utils.validate_url(url):
            raise ValueError(f"Invalid URL: {url}")
        
        try:
            # Make request with retries
            response = self._make_request(url)
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'lxml')
            
            # Extract content
            title = self._extract_title(soup)
            text_content = self._extract_text(soup)
            metadata = self._extract_metadata(soup, url)
            
            result = {
                'url': url,
                'title': title,
                'content': text_content,
                'metadata': metadata,
                'success': True,
                'error': None
            }
            
            # Optionally extract links
            if extract_links:
                result['links'] = self._extract_links(soup, url, utils.extract_domain(url))
            
            return result
            
        except Exception as e:
            return {
                'url': url,
                'title': None,
                'content': None,
                'metadata': None,
                'success': False,
                'error': str(e)
            }
    
    def _make_request(self, url: str) -> requests.Response:
        """
        Make HTTP request with retries
        
        Args:
            url: URL to request
            
        Returns:
            Response object
        """
        for attempt in range(config.MAX_RETRIES):
            try:
                response = requests.get(
                    url,
                    headers=self.headers,
                    timeout=self.timeout,
                    allow_redirects=True
                )
                response.raise_for_status()
                return response
            except requests.RequestException as e:
                if attempt == config.MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title"""
        title_tag = soup.find('title')
        if title_tag:
            return utils.clean_text(title_tag.get_text())
        
        h1_tag = soup.find('h1')
        if h1_tag:
            return utils.clean_text(h1_tag.get_text())
        
        return "Untitled Page"
    
    def _extract_text(self, soup: BeautifulSoup) -> str:
        """
        Extract main text content from HTML
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            Extracted text content
        """
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header', 
                           'aside', 'form', 'iframe', 'noscript']):
            element.decompose()
        
        # Extract text from main content areas
        content_tags = ['article', 'main', 'div[class*="content"]', 
                       'div[class*="article"]', 'section']
        
        text_parts = []
        
        # Try to find main content area first
        for tag in content_tags:
            main_content = soup.find(tag)
            if main_content:
                text_parts.append(self._extract_from_element(main_content))
                break
        
        # If no main content found, extract from body
        if not text_parts:
            body = soup.find('body')
            if body:
                text_parts.append(self._extract_from_element(body))
        
        # Combine and clean text
        full_text = ' '.join(text_parts)
        return utils.clean_text(full_text)
    
    def _extract_from_element(self, element) -> str:
        """
        Extract text from a specific element, preserving structure
        
        Args:
            element: BeautifulSoup element
            
        Returns:
            Extracted text
        """
        text_parts = []
        
        # Extract from paragraphs, headings, and lists
        for tag in element.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 
                                     'li', 'td', 'th', 'blockquote']):
            text = tag.get_text(strip=True)
            if text and len(text) > 20:  # Filter out very short fragments
                text_parts.append(text)
        
        return ' '.join(text_parts)
    
    def _extract_metadata(self, soup: BeautifulSoup, url: str) -> Dict:
        """
        Extract metadata from page
        
        Args:
            soup: BeautifulSoup object
            url: Page URL
            
        Returns:
            Metadata dictionary
        """
        metadata = {
            'domain': utils.extract_domain(url),
            'description': None,
            'keywords': None,
            'author': None
        }
        
        # Extract meta description
        desc_tag = soup.find('meta', attrs={'name': 'description'})
        if desc_tag and desc_tag.get('content'):
            metadata['description'] = desc_tag['content']
        
        # Extract meta keywords
        keywords_tag = soup.find('meta', attrs={'name': 'keywords'})
        if keywords_tag and keywords_tag.get('content'):
            metadata['keywords'] = keywords_tag['content']
        
        # Extract author
        author_tag = soup.find('meta', attrs={'name': 'author'})
        if author_tag and author_tag.get('content'):
            metadata['author'] = author_tag['content']
        
        return metadata
    
    def _is_valid_page_url(self, url: str) -> bool:
        """
        Check if URL points to a valid HTML page (not an image, CSS, JS, etc.)
        
        Args:
            url: URL to check
            
        Returns:
            True if likely a valid HTML page, False otherwise
        """
        # Common file extensions to exclude
        excluded_extensions = [
            '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.svg', '.webp', '.ico',  # Images
            '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',  # Documents
            '.zip', '.rar', '.tar', '.gz', '.7z',  # Archives
            '.css', '.js', '.json', '.xml',  # Web assets
            '.mp3', '.mp4', '.avi', '.mov', '.wmv', '.flv',  # Media
            '.woff', '.woff2', '.ttf', '.eot',  # Fonts
        ]
        
        url_lower = url.lower()
        
        # Check if URL ends with any excluded extension
        for ext in excluded_extensions:
            if url_lower.endswith(ext):
                return False
        
        # Check for common asset paths
        excluded_paths = ['/wp-content/uploads/', '/static/', '/assets/', '/media/', '/files/']
        for path in excluded_paths:
            if path in url_lower:
                return False
        
        return True
    
    def _extract_links(self, soup: BeautifulSoup, current_url: str, base_domain: str) -> List[str]:
        """
        Extract all valid links from a page
        
        Args:
            soup: BeautifulSoup object
            current_url: Current page URL
            base_domain: Base domain to stay within
            
        Returns:
            List of absolute URLs from same domain
        """
        links = []
        
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # Convert relative URLs to absolute
            absolute_url = urljoin(current_url, href)
            
            # Parse URL
            parsed = urlparse(absolute_url)
            
            # Only keep HTTP(S) links from same domain
            if (parsed.scheme in ['http', 'https'] and
                utils.extract_domain(absolute_url) == base_domain):
                
                # Remove fragments (#section)
                clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                if parsed.query:
                    clean_url += f"?{parsed.query}"
                
                # Only add if it's a valid page URL (not an image, etc.)
                if self._is_valid_page_url(clean_url):
                    links.append(clean_url)
        
        return list(set(links))  # Remove duplicates
    
    def discover_all_pages(self, base_url: str, max_pages: int = 100) -> List[Dict]:
        """
        Discover all pages on a website without scraping content (BFS traversal)
        
        Args:
            base_url: Starting URL (homepage)
            max_pages: Maximum pages to discover (safety limit)
            
        Returns:
            List of discovered page information with URLs and names
        """
        visited = set()
        to_visit = [base_url]
        discovered_pages = []
        base_domain = utils.extract_domain(base_url)
        
        print(f"Starting page discovery for {base_domain}...")
        
        while to_visit:
            current_url = to_visit.pop(0)
            
            # Skip if already visited
            if current_url in visited:
                continue
            
            
            
            visited.add(current_url)
            print(f"[{len(visited)}/{max_pages}] Discovering: {current_url}")
            
            try:
                # Make a lightweight request to get the page HTML
                response = self._make_request(current_url)
                soup = BeautifulSoup(response.content, 'lxml')
                
                # Extract title for display
                title = self._extract_title(soup)
                
                # Extract page name
                page_name = utils.extract_page_name(current_url)
                
                # Add to discovered pages
                discovered_pages.append({
                    'url': current_url,
                    'page_name': page_name,
                    'title': title,
                    'success': True
                })
                
                # Extract links for further discovery
                links = self._extract_links(soup, current_url, base_domain)
                
                # Add new links to visit queue
                for link in links:
                    if link not in visited and link not in to_visit:
                        to_visit.append(link)
                
            except Exception as e:
                print(f"Error discovering {current_url}: {str(e)}")
                discovered_pages.append({
                    'url': current_url,
                    'page_name': utils.extract_page_name(current_url),
                    'title': 'Error',
                    'success': False,
                    'error': str(e)
                })
            
            # Be polite - wait between requests
            time.sleep(config.CRAWL_DELAY)
        
        print(f"\nDiscovery complete! Found {len(discovered_pages)} pages.")
        print(f"Successful: {sum(1 for p in discovered_pages if p['success'])}")
        print(f"Failed: {sum(1 for p in discovered_pages if not p['success'])}")
        
        return discovered_pages
    
    def scrape_specific_pages(self, page_urls: List[str]) -> List[Dict]:
        """
        Scrape specific pages by their URLs
        
        Args:
            page_urls: List of URLs to scrape
            
        Returns:
            List of scraped page results
        """
        results = []
        
        print(f"Starting scraping of {len(page_urls)} selected pages...")
        
        for i, url in enumerate(page_urls, 1):
            print(f"[{i}/{len(page_urls)}] Scraping: {url}")
            
            # Scrape the page
            result = self.scrape_website(url, extract_links=False)
            results.append(result)
            
            # Be polite - wait between requests
            time.sleep(config.CRAWL_DELAY)
        
        print(f"\nScraping complete! Scraped {len(results)} pages.")
        print(f"Successful: {sum(1 for r in results if r['success'])}")
        print(f"Failed: {sum(1 for r in results if not r['success'])}")
        
        return results


