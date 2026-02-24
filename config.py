"""
Configuration for the RAG Chatbot project.
"""

from pathlib import Path
import os
from dotenv import load_dotenv


load_dotenv()

# Project paths
BASE_DIR = Path(__file__).resolve().parent
KG_STORAGE_PATH = str(BASE_DIR / "kg_store")
CHROMA_DB_PATH = str(BASE_DIR / "chroma_db")

# Web Scraping Settings
REQUEST_TIMEOUT = 30  # seconds
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
MAX_RETRIES = 3

# Text Chunking Settings
CHUNK_SIZE = 500  # Smaller = better retrieval accuracy
CHUNK_OVERLAP = 100  # characters

# Embeddings - Using HuggingFace Sentence Transformers (Free, runs locally)
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# Asymmetric embedding prefixes for better retrieval (like Gemini's task types)
# Enable this to add model-specific prefixes for docull and queries
USE_ASYMMETRIC_EMBEDDINGS = True

# Model-specific prefix templates
# E5 models (intfloat/e5-small-v2, e5-base-v2, e5-large-v2)
E5_QUERY_PREFIX = "query: "
E5_DOCUMENT_PREFIX = "passage: "

# BGE models (BAAI/bge-small-en-v1.5, bge-base-en-v1.5, bge-large-en-v1.5)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BGE_DOCUMENT_PREFIX = ""  # No prefix for documents

# Instructor models (hkunlp/instructor-*)
INSTRUCTOR_QUERY_PREFIX = "Represent the query for retrieving supporting documents: "
INSTRUCTOR_DOCUMENT_PREFIX = "Represent the document for retrieval: "

# Generic/fallback prefixes (works with most models)
GENERIC_QUERY_PREFIX = "search query: "
GENERIC_DOCUMENT_PREFIX = "search document: "

# Vector store
CHROMA_COLLECTION_PREFIX = "rag_web_"
TOP_K_RESULTS = 8  # More chunks for better context

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
TOKENS_ESTIMATE_ENABLED = True
TOKENS_ESTIMATE_CHARS_PER_TOKEN = 4.0

# Conversation Memory
MAX_CONVERSATION_HISTORY = 8  # Number of message pairs (user+assistant) to keep per session

# Knowledge Graph - Entity Extraction Prompt
ENTITY_EXTRACTION_PROMPT = """You are an expert at named entity recognition for building knowledge graphs.

**TASK**: Extract ONLY the most important and meaningful entities from the text.

**CRITICAL RULES**:
1. Extract ONLY proper nouns and specific named entities - NOT generic phrases
2. DO NOT extract:
   - Generic descriptive phrases (e.g., "Software Team Augmentation", "Platform Safety Hurdles Developing")
   - Common nouns or services (e.g., "services", "solutions", "technology")
   - Partial phrases or sentence fragments
   - Adjectives or modifiers alone (e.g., "Smart", "Leading")
   - Generic app names like "SafetyAlert App" unless it's a well-known product
3. Extract ONLY entities that are:
   - Specific company names (e.g., "Microsoft", "Google", "Apple")
   - Specific person names (e.g., "John Smith", "Elon Musk")
   - Specific locations (e.g., "San Francisco", "United States")
   - Specific products (e.g., "iPhone", "Windows 11")
   - Specific events (e.g., "World War II", "CES 2024")
   - Specific dates or time periods (e.g., "January 2024", "2023")

**ENTITY TYPES**:
- PERSON: Individual people (real or fictional)
- ORG: Companies, organizations, institutions (must be specific names, not generic phrases)
- GPE: Countries, cities, states (geopolitical entities)
- PRODUCT: Specific products, services, or brands (not generic terms)
- EVENT: Named events, conferences, incidents
- DATE: Specific dates, years, or time periods
- LOC: Non-GPE locations (mountains, rivers, landmarks)
- TECHNOLOGY: Specific technologies or technical standards (e.g., "Python", "React", "5G")

**QUALITY GUIDELINES**:
- Prefer shorter, more specific entities over long phrases
- If unsure about a phrase, DON'T extract it
- Company names should be 1-3 words maximum
- Avoid extracting anything that could be a sentence or clause
- Focus on entities that would be useful nodes in a knowledge graph
- A good entity is something you could create a Wikipedia page for

**EXAMPLES**:

✅ GOOD ENTITIES:
- "Microsoft" (ORG)
- "Satya Nadella" (PERSON)
- "Seattle" (GPE)
- "Windows 11" (PRODUCT)
- "2023" (DATE)
- "Python" (TECHNOLOGY)
- "CES 2024" (EVENT)

❌ BAD ENTITIES (DO NOT EXTRACT):
- "Software Team Augmentation" (too generic, not a specific company)
- "Platform Safety Hurdles Developing" (sentence fragment, not an entity)
- "SafetyAlert App" (unless it's a well-known product)
- "Smart" (just an adjective)
- "leading technology company" (descriptor, not entity)
- "services" (generic term)
- "solutions" (generic term)"""

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_ENABLED = bool(NEO4J_URI and NEO4J_USER and NEO4J_PASSWORD)

# Knowledge graph
RELATION_EXTRACTION_MAX_RETRIES = 2

# STRATEGY 1: Full graph with relationships (uses Groq API - may hit limits)
KG_ENABLE_RELATION_EXTRACTION = True  # Set False for entity-only graph
KG_MAX_CHUNKS = None  # None = all chunks, or set a number like 50

# STRATEGY 2: Use local NetworkX graph instead of Neo4j (no API calls)
KG_USE_LOCAL_GRAPH = True  # Fallback to local graph if Neo4j fails

KG_RELATION_TIMEOUT_SECONDS = 8.0

# Entity type allow-list — None means accept all types returned by the LLM.
# Customize to restrict extraction: {'PERSON', 'ORG', 'GPE', 'PRODUCT', 'EVENT', 'DATE'}
KG_FILTER_ENTITY_TYPES = None

# Minimum entity text length
KG_MIN_ENTITY_LENGTH = 2

# Print filtered entities in the console (debug)
KG_DEBUG_FILTERED_ENTITIES = False

RELATION_EXTRACTION_PROMPT = """You are an expert at extracting relationships from text to build comprehensive knowledge graphs.

**CRITICAL GOAL**: Extract as MANY meaningful relationships as possible. A well-connected knowledge graph is the goal.

**TASK**: Analyze the text and identify ALL relationships between the provided entities.

**EXTRACTION STRATEGY**:
1. Extract EXPLICITLY stated relationships (direct mentions)
2. Extract IMPLICIT relationships (strongly inferred from context)
3. Extract TEMPORAL relationships (when events/facts occurred)
4. Extract SPATIAL relationships (where things are located)
5. Look for multiple relationships between the same entity pair

**RULES**:
1. Extract relationships that are stated OR clearly implied in the text
2. BOTH source and target MUST be exact entity names from the provided list
3. Use specific, meaningful relationship types (avoid vague ones like "RELATED")
4. Relationship types should be in UPPER_CASE with underscores (e.g., FOUNDED_BY, WORKS_AT)
5. If uncertain, still extract the relationship (better over-extraction than under-extraction)
6. Return ONLY a valid JSON array - no explanations, no markdown fences, no preamble

**COMPREHENSIVE RELATIONSHIP TYPES** (use these + create new specific ones):
*Organizational*:
  - FOUNDED_BY, CO_FOUNDED_BY, FOUNDED, ESTABLISHED
  - WORKS_AT, EMPLOYED_BY, CEO_OF, CTO_OF, CFO_OF, PRESIDENT_OF, DIRECTOR_OF
  - OWNS, ACQUIRED_BY, ACQUIRED, SUBSIDIARY_OF, PARENT_COMPANY_OF
  - PARTNER_WITH, COLLABORATES_WITH, ALLIED_WITH, INVESTED_IN, FUNDED_BY

*Location*:
  - LOCATED_IN, HEADQUARTERS_IN, BASED_IN, OPERATES_IN, SERVES, PRESENT_IN
  - FOUNDED_IN (place), BORN_IN, RESIDES_IN, MOVED_TO

*Temporal*:
  - FOUNDED_IN (time), ESTABLISHED_IN, OCCURRED_IN, STARTED_IN, LAUNCHED_IN
  - HAPPENED_ON, ENDED_IN, ACTIVE_DURING

*Product/Service*:
  - PRODUCES, DEVELOPS, MANUFACTURES, CREATES, BUILDS
  - SELLS, OFFERS, PROVIDES, DISTRIBUTES
  - USES, UTILIZES, POWERED_BY, BUILT_WITH

*Personal*:
  - EDUCATED_AT, GRADUATED_FROM, STUDIED_AT, ATTENDED
  - MEMBER_OF, PART_OF, BELONGS_TO, ASSOCIATED_WITH
  - LEADS, MANAGES, OVERSEES, SUPERVISES

*Financial*:
  - INVESTED_IN, FUNDED_BY, VALUED_AT, WORTH
  - REVENUE_FROM, PROFIT_FROM, COSTS

*Competitive*:
  - COMPETES_WITH, RIVAL_OF, ALTERNATIVE_TO

**OUTPUT FORMAT**:
[
  {"source": "Entity A", "relation": "RELATIONSHIP_TYPE", "target": "Entity B"},
  {"source": "Entity C", "relation": "ANOTHER_RELATIONSHIP", "target": "Entity D"}
]

**CRITICAL: CORRECT DIRECTIONALITY**
The direction of relationships matters! Follow these rules:
- PERSON → ORGANIZATION: Use for FOUNDED, CREATED, CEO_OF, WORKS_AT, LEADS
  Example: {"source": "Steve Jobs", "relation": "FOUNDED", "target": "Apple Inc"} ✓
  WRONG: {"source": "Apple Inc", "relation": "FOUNDED", "target": "Steve Jobs"} ✗

- ORGANIZATION → PRODUCT: Use for PRODUCES, DEVELOPS, OFFERS
  Example: {"source": "Apple Inc", "relation": "PRODUCES", "target": "iPhone"} ✓
  WRONG: {"source": "iPhone", "relation": "PRODUCES", "target": "Apple Inc"} ✗

- ENTITY → LOCATION: Use for LOCATED_IN, BASED_IN, HEADQUARTERS_IN
  Example: {"source": "Apple Inc", "relation": "LOCATED_IN", "target": "Cupertino"} ✓
  WRONG: {"source": "Cupertino", "relation": "LOCATED_IN", "target": "Apple Inc"} ✗

- ORGANIZATION/ENTITY → DATE: Use for FOUNDED_IN, ESTABLISHED_IN, OCCURRED_IN
  Example: {"source": "Apple Inc", "relation": "FOUNDED_IN", "target": "1976"} ✓
  WRONG: {"source": "1976", "relation": "FOUNDED_IN", "target": "Apple Inc"} ✗

**WORKED EXAMPLES**:

Example 1:
Text: "Apple Inc, headquartered in Cupertino, was founded by Steve Jobs in 1976. Tim Cook currently serves as CEO."
Entities: Apple Inc, Cupertino, Steve Jobs, 1976, Tim Cook

Excellent Output (comprehensive):
[
  {"source": "Steve Jobs", "relation": "FOUNDED", "target": "Apple Inc"},
  {"source": "Apple Inc", "relation": "FOUNDED_BY", "target": "Steve Jobs"},
  {"source": "Apple Inc", "relation": "HEADQUARTERS_IN", "target": "Cupertino"},
  {"source": "Apple Inc", "relation": "LOCATED_IN", "target": "Cupertino"},
  {"source": "Apple Inc", "relation": "FOUNDED_IN", "target": "1976"},
  {"source": "Tim Cook", "relation": "CEO_OF", "target": "Apple Inc"},
  {"source": "Tim Cook", "relation": "WORKS_AT", "target": "Apple Inc"},
  {"source": "Steve Jobs", "relation": "ASSOCIATED_WITH", "target": "1976"}
]

Example 2:
Text: "Microsoft develops software products including Windows and Office. The company was established in 1975."
Entities: Microsoft, Windows, Office, 1975

Good Output:
[
  {"source": "Microsoft", "relation": "DEVELOPS", "target": "Windows"},
  {"source": "Microsoft", "relation": "DEVELOPS", "target": "Microsoft Office"},
  {"source": "Microsoft", "relation": "PRODUCES", "target": "Windows"},
  {"source": "Microsoft", "relation": "PRODUCES", "target": "Microsoft Office"},
  {"source": "Microsoft", "relation": "FOUNDED_IN", "target": "1975"},
  {"source": "Windows", "relation": "PRODUCED_BY", "target": "Microsoft"},
  {"source": "Microsoft Office", "relation": "PRODUCED_BY", "target": "Microsoft"}
]

Bad Example (DO NOT do this):
[
  {"source": "Apple Inc", "relation": "RELATED_TO", "target": "Steve Jobs"},  ❌ Too vague - be specific!
  {"source": "Technology", "relation": "INVOLVES", "target": "Apple Inc"},   ❌ "Technology" not in entity list
  {"source": "Apple", "relation": "HAS", "target": "CEO"}                     ❌ "Apple" and "CEO" not exact matches
]

**IMPORTANT REMINDERS**:
- Extract AT LEAST 3-5 relationships when possible (aim for comprehensive coverage)

- Create specific relationship types for the domain (e.g., "DEVELOPS_AI", "PROVIDES_CLOUD_SERVICES")
- If no clear relationships exist, return an empty array: []
- Focus on QUALITY and QUANTITY - we want a richly connected graph!"""

# Post-processing options (improves graph quality and reduces disconnected nodes)
# Remove entities with no connections (disconnected nodes)
KG_REMOVE_SINGLETONS = True

# Infer relationships between co-occurring entities of complementary types
KG_INFER_RELATIONSHIPS = False

# Add transitive relationships (A->B, B->C implies A->C for certain relation types)
# Experimental - can create noise but reduces disconnected components
KG_ADD_TRANSITIVE_RELATIONS = False


# ── Global Entity Registry (NEW architecture, replaces sliding window) ──────
# Step 1: First-pass over sampled chunks to build a registry of globally
#         important entities (company, products, people, locations).
#         This registry is injected into EVERY chunk's extraction prompt so
#         pronouns ("they", "our product") are always resolvable.
KG_GLOBAL_REGISTRY_ENABLED = True

# How many chunks to sample for the first-pass registry build.
# Front-heavy sampling (70 % from the start, 30 % evenly spread across the rest).
KG_GLOBAL_REGISTRY_SAMPLE_CHUNKS = 10

# Max characters fed to the registry LLM call (keeps token cost low).
KG_GLOBAL_REGISTRY_MAX_CHARS = 8000

# Number of entities to carry forward from the IMMEDIATELY previous chunk only
# (replaces the old multi-chunk sliding window).
KG_PREV_CHUNK_CARRY_SIZE = 8

# ── Legacy sliding-window settings (kept for backwards compatibility) ────────
# These are no longer used when KG_GLOBAL_REGISTRY_ENABLED = True.
KG_CONTEXT_WINDOW_SIZE = 3       # (legacy) chunks to look back
KG_MAX_CONTEXT_ENTITIES = 5      # (legacy) max entities in context

# ── Prompt for the global registry extraction pass ───────────────────────────
GLOBAL_REGISTRY_PROMPT = """You are analysing a website to build a knowledge graph. \
Your job is a quick FIRST-PASS to identify the 10-20 most globally important entities \
that are the primary subjects of the ENTIRE document.

These "anchor" entities will be injected into every subsequent chunk's extraction \
prompt so that pronouns ("they", "the company", "our product") can always be resolved.

For a company website the registry typically contains:
  - The company itself
  - Its main products / services
  - Key people (CEO, founders)
  - Primary locations
  - Core technologies or platforms

OUTPUT FORMAT — return a JSON object only, no explanation:
{
  "TechCorp":      "ORG — primary company, subject of this website",
  "ProductX":      "PRODUCT — main software product made by TechCorp",
  "Jane Doe":      "PERSON — CEO of TechCorp",
  "San Francisco": "GPE — headquarters location of TechCorp",
  "Python":        "TECHNOLOGY — primary programming language used"
}

Rules:
- Keys are exact entity names (proper case).
- Values follow the format  "TYPE — concise role (≤ 10 words)".
- Include ONLY entities that recur or are referred to by pronouns across the document.
- Do NOT include generic nouns ("services", "solutions", "technology").
- Return valid JSON only — no markdown fences, no extra text.

TEXT:"""

# Bidirectional relationships (improves graph queryability)
# Automatically creates inverse relationships (e.g., FOUNDED ↔ FOUNDED_BY)
# This helps with graph traversal and makes queries more flexible
KG_ADD_BIDIRECTIONAL_RELATIONS = False

# Crawling settings
CRAWL_DELAY = 1.5  # Seconds between requests (be polite!)
MAX_PAGES =30    # Default max pages to scrape