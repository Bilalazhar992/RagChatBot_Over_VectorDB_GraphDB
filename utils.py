"""
Utility functions for the RAG Chatbot
"""

import hashlib
import re
from typing import List
from urllib.parse import urlparse


def generate_url_hash(url: str) -> str:
    """
    Generate a unique hash for a URL to use as identifier
    
    Args:
        url: Website URL
        
    Returns:
        MD5 hash of the URL
    """
    return hashlib.md5(url.encode()).hexdigest()


def clean_text(text: str) -> str:
    """
    Clean and normalize text content
    
    Args:
        text: Raw text
        
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:()\-\'\"]+', '', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def chunk_text(text, chunk_size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        
        # The logic causing your error is likely here. 
        # Move the 'start' pointer forward by (chunk_size - overlap)
        start += (chunk_size - overlap)
        
        # Safety check: ensure start always moves forward
        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk_size")
            
    return chunks

def validate_url(url: str) -> bool:
    """
    Validate if a URL is properly formatted
    
    Args:
        url: URL to validate
        
    Returns:
        True if valid, False otherwise
    """
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except:
        return False


def format_token_usage(input_tokens: int, output_tokens: int) -> str:
    """
    Format token usage for display
    
    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        
    Returns:
        Formatted string
    """
    total = input_tokens + output_tokens
    return f"""
    📊 Token Usage:
    - Input Tokens: {input_tokens:,}
    - Output Tokens: {output_tokens:,}
    - Total Tokens: {total:,}
    """


def truncate_text(text: str, max_length: int = 100) -> str:
    """
    Truncate text to maximum length with ellipsis
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."


def extract_domain(url: str) -> str:
    """
    Extract domain name from URL
    
    Args:
        url: Full URL
        
    Returns:
        Domain name
    """
    parsed = urlparse(url)
    return parsed.netloc.replace('www.', '')


def extract_page_name(url: str) -> str:
    """
    Extract a readable page name from URL
    
    Args:
        url: Full URL
        
    Returns:
        Readable page name (e.g., 'main-page', 'about', 'contact-us')
    """
    parsed = urlparse(url)
    path = parsed.path.strip('/')
    
    # If path is empty (homepage), return 'main-page'
    if not path:
        return 'main-page'
    
    # Remove .html, .htm, .php extensions
    path = re.sub(r'\.(html|htm|php|asp|aspx)$', '', path, flags=re.IGNORECASE)
    
    # Replace slashes with hyphens for nested paths
    path = path.replace('/', '-')
    
    # Clean up the name
    path = re.sub(r'[^\w\-]', '-', path)
    path = re.sub(r'-+', '-', path)  # Remove multiple consecutive hyphens
    path = path.strip('-')
    
    return path if path else 'main-page'