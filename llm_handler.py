"""
Groq LLM handler for responses and relationship extraction using LangChain.
"""

import json
import re
from typing import Dict, List, Any, Set, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import config


class GroqHandler:
    def __init__(self) -> None:
        if not config.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set")
        self.model = ChatGroq(
            model=config.GROQ_MODEL_NAME,
            api_key=config.GROQ_API_KEY,
            temperature=0.3
        )
        # Session-based conversation memory
        self.conversation_history: Dict[str, List[Any]] = {}
        self.max_history_length = getattr(config, "MAX_CONVERSATION_HISTORY", 10)

    def _get_token_usage(self, response) -> Dict[str, int]:
        """
        Extract token usage from Groq response metadata
        """
        meta = getattr(response, "response_metadata", {}) or {}
        usage = meta.get("token_usage", {}) or {}

        # Groq uses token_usage with prompt_tokens and completion_tokens
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", 0) or (input_tokens + output_tokens)

        return {
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": int(total_tokens)
        }

    def _estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        chars_per_token = getattr(config, "TOKENS_ESTIMATE_CHARS_PER_TOKEN", 4.0)
        try:
            ratio = float(chars_per_token)
        except (TypeError, ValueError):
            ratio = 4.0
        if ratio <= 0:
            ratio = 4.0
        return max(1, int(len(text) / ratio))

    def create_session(self, session_id: str) -> None:
        """
        Create a new conversation session
        """
        if session_id not in self.conversation_history:
            self.conversation_history[session_id] = []

    def clear_session(self, session_id: str) -> None:
        """
        Clear conversation history for a specific session
        """
        if session_id in self.conversation_history:
            self.conversation_history[session_id] = []

    def delete_session(self, session_id: str) -> None:
        """
        Delete a conversation session completely
        """
        if session_id in self.conversation_history:
            del self.conversation_history[session_id]

    def get_session_history(self, session_id: str) -> List[Dict[str, str]]:
        """
        Get conversation history for a session in a readable format
        """
        if session_id not in self.conversation_history:
            return []
        
        history = []
        for msg in self.conversation_history[session_id]:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
        return history

    def _add_to_history(self, session_id: str, message: Any) -> None:
        """
        Add a message to session history with length management
        """
        if session_id not in self.conversation_history:
            self.conversation_history[session_id] = []
        
        self.conversation_history[session_id].append(message)
        
        # Keep only the last N messages to prevent context overflow
        if len(self.conversation_history[session_id]) > self.max_history_length * 2:
            # Keep system message if it exists at index 0
            messages = self.conversation_history[session_id]
            if messages and isinstance(messages[0], SystemMessage):
                self.conversation_history[session_id] = [messages[0]] + messages[-(self.max_history_length * 2 - 3):]
            else:
                self.conversation_history[session_id] = messages[-self.max_history_length * 2:]

    def generate_response(self, query: str, context: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate a response with optional conversation memory
        
        Args:
            query: User's question
            context: Retrieved context from vector/graph DB
            session_id: Optional session ID for conversation continuity
        """
        system_prompt = (
            "You are a helpful assistant. Answer the user question using the context provided. "
            "If the answer is not in the context, say you do not know. "
            "Maintain conversation continuity by referencing previous exchanges when relevant."
        )
        
        # Build messages list
        messages = []
        
        # Use session history if provided
        if session_id:
            self.create_session(session_id)  # Ensure session exists
            
            # Add system message if this is first message in session
            if not self.conversation_history[session_id]:
                messages.append(SystemMessage(content=system_prompt))
                self._add_to_history(session_id, SystemMessage(content=system_prompt))
            else:
                # Use existing history
                messages = self.conversation_history[session_id].copy()
            
            # Add current query with context
            user_prompt = f"Context:\n{context}\n\nQuestion: {query}"
            current_message = HumanMessage(content=user_prompt)
            messages.append(current_message)
        else:
            # No session - single turn conversation
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")
            ]
        
        print(context)

        try:
            response = self.model.invoke(messages)
            text = getattr(response, "content", "") or ""
            token_usage = self._get_token_usage(response)

            # Add to history if using sessions
            if session_id:
                self._add_to_history(session_id, HumanMessage(content=user_prompt))
                self._add_to_history(session_id, AIMessage(content=text))

            if (
                getattr(config, "TOKENS_ESTIMATE_ENABLED", True)
                and token_usage.get("total_tokens", 0) == 0
            ):
                # Estimate tokens for all messages
                all_text = system_prompt + " ".join([m.content for m in messages if hasattr(m, 'content')])
                input_estimate = self._estimate_tokens(all_text)
                output_estimate = self._estimate_tokens(text)
                token_usage = {
                    "input_tokens": input_estimate,
                    "output_tokens": output_estimate,
                    "total_tokens": input_estimate + output_estimate
                }

            return {
                "success": True,
                "response": text.strip(),
                "token_usage": token_usage,
                "error": None
            }
        except Exception as exc:
            return {
                "success": False,
                "response": "",
                "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "error": str(exc)
            }

    # ── Global Entity Registry ────────────────────────────────────────────────

    def extract_global_registry(self, sampled_text: str) -> Dict[str, str]:
        """
        First-pass extraction of the most globally important entities across the
        entire document.  Returns a dict mapping entity name → "TYPE — description".
        """
        if not sampled_text or len(sampled_text.strip()) < 20:
            return {}

        registry_prompt = getattr(config, 'GLOBAL_REGISTRY_PROMPT', None)
        if not registry_prompt:
            return {}

        user_prompt = f"{registry_prompt}\n\n{sampled_text}\n\nJSON output:"

        try:
            response = self.model.invoke([
                SystemMessage(
                    content=(
                        "You are a knowledge-graph analyst. Extract the most important "
                        "globally recurring entities from this document for use as an "
                        "anchor context registry."
                    )
                ),
                HumanMessage(content=user_prompt)
            ])
            raw = getattr(response, "content", "") or ""

            # Parse the JSON object (not array)
            match = re.search(r"\{[\s\S]*\}", raw)
            if not match:
                return {}
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                # Validate: keys and values must be strings
                return {
                    str(k).strip(): str(v).strip()
                    for k, v in data.items()
                    if k and v
                }
            return {}

        except Exception as exc:
            print(f"Warning: global registry extraction failed: {exc}")
            return {}

    # ── Context-aware entity extraction ──────────────────────────────────────

    def extract_entities_with_context(
        self,
        text: str,
        global_registry: Dict[str, str],
        prev_entities: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Extract entities from *text* while providing:
          - global_registry: anchor entities valid for the whole document
          - prev_entities:   entities from the immediately preceding chunk
        The additional context lets the LLM resolve pronouns and implicit refs.
        """
        if not text or len(text.strip()) < 10:
            return []

        entity_prompt = getattr(config, 'ENTITY_EXTRACTION_PROMPT', '')

        # Build the context block injected before the chunk text
        context_lines: List[str] = []

        if global_registry:
            reg_lines = "\n".join(
                f"  - {name}: {desc}" for name, desc in global_registry.items()
            )
            context_lines.append(
                "GLOBAL CONTEXT (primary subjects of the entire document — "
                "always relevant, use to resolve \"they\"/\"the company\" etc.):\n"
                + reg_lines
            )

        if prev_entities:
            prev_lines = "\n".join(
                f"  - {e['text']} ({e.get('label', '?')})"
                for e in prev_entities
            )
            context_lines.append(
                "LOCAL CONTEXT (entities from the immediately preceding section — "
                "use for local pronoun resolution):\n" + prev_lines
            )

        context_block = ("\n\n".join(context_lines) + "\n\n") if context_lines else ""

        user_prompt = (
            f"{entity_prompt}\n\n"
            f"{context_block}"
            f"TEXT TO EXTRACT FROM:\n{text}\n\n"
            "Return only a JSON array of entities. Each entity must have:\n"
            "- text: the entity name/phrase (as it appears in the text)\n"
            "- label: entity type (PERSON, ORG, GPE, PRODUCT, EVENT, DATE, etc.)\n\n"
            "JSON output:"
        )

        try:
            response = self.model.invoke([
                SystemMessage(
                    content=(
                        "Extract named entities for a knowledge graph. "
                        "Use the provided global and local context to resolve any "
                        "pronouns or implicit references before extracting."
                    )
                ),
                HumanMessage(content=user_prompt)
            ])
            raw = getattr(response, "content", "") or ""
            entities = self._parse_entity_json(raw)
            return self._deduplicate_entities(entities)

        except Exception as exc:
            print(f"Error extracting entities with context: {exc}")
            return []

    # ── Relationship extraction (context-aware) ───────────────────────────────

    def extract_relationships(
        self,
        text: str,
        entities: List[str],
        global_registry: Optional[Dict[str, str]] = None,
        prev_entity_names: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """
        Extract relationships between entities using LLM with enhanced strategy.

        Args:
            text:               The chunk text to analyse.
            entities:           Entity names relevant to this chunk.
            global_registry:    Optional registry of globally important entities
                                (name → "TYPE — description").  When provided it is
                                prepended to the prompt to help with coreference.
            prev_entity_names:  Entity names from the immediately preceding chunk
                                for local pronoun resolution.
        """
        if not entities or len(entities) < 2:
            return []
        
        # **OPTIMIZATION**: For chunks with many entities, do focused extraction
        # Split into smaller groups to avoid overwhelming the model
        if len(entities) > 15:
            return self._extract_relationships_batched(
                text, entities,
                global_registry=global_registry,
                prev_entity_names=prev_entity_names
            )
        
        # Build entity list
        entity_list = "\n".join([f"- {ent}" for ent in entities])

        # ── Optional context block ────────────────────────────────────────────
        context_lines: List[str] = []
        if global_registry:
            reg_lines = "\n".join(
                f"  - {name}: {desc}" for name, desc in global_registry.items()
            )
            context_lines.append(
                "GLOBAL CONTEXT (anchor entities for this document — use to resolve "
                "pronouns such as 'they', 'the company', 'our product'):\n" + reg_lines
            )
        if prev_entity_names:
            prev_lines = "\n".join(f"  - {e}" for e in prev_entity_names)
            context_lines.append(
                "LOCAL CONTEXT (entities from the immediately preceding section):\n"
                + prev_lines
            )
        context_block = ("\n\n".join(context_lines) + "\n\n") if context_lines else ""
        # ─────────────────────────────────────────────────────────────────────

        # Use the prompt from config
        user_prompt = f"""{context_block}{config.RELATION_EXTRACTION_PROMPT}

ENTITIES:
{entity_list}

TEXT:
{text}

CRITICAL DIRECTIONALITY RULES:
- For FOUNDED/CREATED: PERSON → ORGANIZATION (e.g., "Steve Jobs" FOUNDED "Apple Inc")
- For WORKS_AT/CEO_OF: PERSON → ORGANIZATION (e.g., "Tim Cook" CEO_OF "Apple Inc")
- For PRODUCES/DEVELOPS: ORGANIZATION → PRODUCT (e.g., "Apple Inc" PRODUCES "iPhone")
- For LOCATED_IN: ENTITY → LOCATION (e.g., "Apple Inc" LOCATED_IN "Cupertino")
- For FOUNDED_IN (time): ORGANIZATION → DATE (e.g., "Apple Inc" FOUNDED_IN "1976")

Return only a JSON array of relationships with CORRECT directionality.
Each relationship must have:
- source: entity name (must be from entity list) - THE SUBJECT/ACTOR
- relation: specific relationship type (e.g., FOUNDED, WORKS_AT, CEO_OF)
- target: entity name (must be from entity list) - THE OBJECT/RECEIVER

JSON output:"""

        try:
            response = self.model.invoke([
                SystemMessage(content="Extract relationships for a knowledge graph. Pay attention to correct directionality."),
                HumanMessage(content=user_prompt)
            ])
            raw = getattr(response, "content", "") or ""
            
            # Parse and validate relationships
            relationships = self._parse_json_array(raw)
            
            # Validate entities exist in the provided list
            entity_set = set(entities)
            validated = self._validate_relationships(relationships, entity_set)
            
            # **NEW**: Fix relationship directions based on entity types and relationship semantics
            corrected = self._correct_relationship_directions(validated)
            
            # **NEW**: Add bidirectional relationships where appropriate
            bidirectional = self._add_bidirectional_relationships(corrected)
            
            # Deduplicate
            deduplicated = self._deduplicate_relationships(bidirectional)
            
            return deduplicated
            
        except Exception as e:
            print(f"Error extracting relationships: {e}")
            return []
    
    def _extract_relationships_batched(
        self,
        text: str,
        entities: List[str],
        global_registry: Optional[Dict[str, str]] = None,
        prev_entity_names: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """
        Extract relationships in batches for large entity lists
        """
        all_relations = []
        batch_size = 12
        
        # Process in overlapping batches to catch cross-batch relationships
        for i in range(0, len(entities), batch_size - 3):  # Overlap of 3
            batch = entities[i:i + batch_size]
            if len(batch) < 2:
                break
            
            batch_relations = self.extract_relationships(
                text, batch,
                global_registry=global_registry,
                prev_entity_names=prev_entity_names
            )
            all_relations.extend(batch_relations)
        
        # Deduplicate across batches
        return self._deduplicate_relationships(all_relations)

    def _validate_relationships(
        self, 
        relationships: List[Dict[str, str]], 
        valid_entities: Set[str]
    ) -> List[Dict[str, str]]:
        """
        Validate that source and target are in the entity list
        """
        validated = []
        for rel in relationships:
            source = rel.get("source", "").strip()
            target = rel.get("target", "").strip()
            relation = rel.get("relation", "").strip()
            
            # Check if entities are valid
            if source in valid_entities and target in valid_entities:
                # Normalize relationship type using the dynamic normalizer
                relation = self._normalize_relation_type(relation)
                validated.append({
                    "source": source,
                    "relation": relation,
                    "target": target
                })
        
        return validated

    def _normalize_relation_type(self, relation: str) -> str:
        """
        Normalize relationship types using DynamicRelationshipNormalizer
        """
        try:
            from relationship_normalizer import get_normalizer
            normalizer = get_normalizer()
            return normalizer.normalize(relation)
        except ImportError:
            # Fallback to simple normalization if normalizer not available
            return relation.strip().upper()

    def _deduplicate_relationships(
        self, 
        relationships: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Remove duplicate relationships
        """
        seen = set()
        deduplicated = []
        
        for rel in relationships:
            # Create unique key
            key = (rel["source"], rel["relation"], rel["target"])
            if key not in seen:
                seen.add(key)
                deduplicated.append(rel)
        
        return deduplicated

    def _parse_json_array(self, raw: str) -> List[Dict[str, str]]:
        """
        Parse JSON array from LLM response with robust error handling
        """
        # Try to find JSON array in response
        match = re.search(r"\[[\s\S]*\]", raw)
        if not match:
            return []
        
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                results = []
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    source = str(item.get("source", "")).strip()
                    relation = str(item.get("relation", "")).strip()
                    target = str(item.get("target", "")).strip()
                    if source and relation and target:
                        results.append({
                            "source": source,
                            "relation": relation,
                            "target": target
                        })
                return results
        except json.JSONDecodeError:
            return []
        return []

    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """
        Extract named entities from text using LLM.

        Returns:
            List of entities: [{"text": "entity_name", "label": "ENTITY_TYPE"}, ...]
        """
        if not text or len(text.strip()) < 10:
            return []
        
        # Get entity extraction prompt from config
        entity_prompt = getattr(config, 'ENTITY_EXTRACTION_PROMPT', None)
        
        
        user_prompt = f"""{entity_prompt}

TEXT:
{text}

Return only a JSON array of entities. Each entity must have:
- text: the entity name/phrase (as it appears in the text)
- label: entity type (PERSON, ORG, GPE, PRODUCT, EVENT, DATE, etc.)

JSON output:"""

        try:
            response = self.model.invoke([
                SystemMessage(content="Extract named entities for a knowledge graph. Be precise and focused."),
                HumanMessage(content=user_prompt)
            ])
            raw = getattr(response, "content", "") or ""
            
            # Parse entities from JSON
            entities = self._parse_entity_json(raw)
            
            # Deduplicate entities
            entities = self._deduplicate_entities(entities)
            
            return entities
            
        except Exception as e:
            print(f"Error extracting entities with LLM: {e}")
            return []

    def _parse_entity_json(self, raw: str) -> List[Dict[str, str]]:
        """
        Parse entity JSON array from LLM response
        """
        # Try to find JSON array in response
        match = re.search(r"\[[\s\S]*\]", raw)
        if not match:
            return []
        
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                results = []
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    text = str(item.get("text", "")).strip()
                    label = str(item.get("label", "")).strip().upper()
                    
                    # Basic validation
                    if text and label and len(text) >= 2:
                        results.append({
                            "text": text,
                            "label": label
                        })
                return results
        except json.JSONDecodeError:
            return []
        return []
    
    def _deduplicate_entities(self, entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Remove duplicate entities and normalize
        """
        seen = set()
        deduplicated = []
        
        for ent in entities:
            # Create normalized key (case-insensitive)
            key = ent["text"].lower().strip()
            
            if key not in seen:
                seen.add(key)
                deduplicated.append(ent)
        
        return deduplicated
    def _correct_relationship_directions(
        self,
        relationships: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Fix common relationship direction errors based on semantic rules
        
        Rules:
        - PERSON should be source for: FOUNDED, CREATED, CEO_OF, WORKS_AT, LEADS, MANAGES
        - ORGANIZATION should be source for: PRODUCES, DEVELOPS, OFFERS, OWNS, ACQUIRED
        - ENTITY should be source for: LOCATED_IN, BASED_IN, HEADQUARTERS_IN
        """
        corrected = []
        
        # Define relationship patterns that have specific directionality
        person_as_source = {
            'FOUNDED', 'FOUNDED_BY', 'CO_FOUNDED', 'CREATED', 'ESTABLISHED',
            'CEO_OF', 'CTO_OF', 'CFO_OF', 'PRESIDENT_OF', 'DIRECTOR_OF',
            'WORKS_AT', 'EMPLOYED_BY', 'LEADS', 'MANAGES', 'HEADS',
            'BORN_IN', 'EDUCATED_AT', 'GRADUATED_FROM', 'MEMBER_OF'
        }
        
        org_as_source = {
            'PRODUCES', 'DEVELOPS', 'MANUFACTURES', 'CREATES', 'BUILDS',
            'OFFERS', 'PROVIDES', 'SELLS', 'DISTRIBUTES',
            'OWNS', 'ACQUIRED', 'CONTROLS',
            'LOCATED_IN', 'BASED_IN', 'HEADQUARTERS_IN', 'OPERATES_IN'
        }
        
        for rel in relationships:
            source = rel["source"]
            target = rel["target"]
            relation = rel["relation"]
            
            # Detect if we need to swap based on relationship type
            should_swap = False
            
            # Check for "X_BY" pattern - usually means reversed direction
            if relation.endswith('_BY'):
                # "FOUNDED_BY" with ORG as source should be swapped
                # So PERSON is source of FOUNDED
                base_relation = relation.replace('_BY', '')
                should_swap = True
                relation = base_relation
            
            # If relation suggests PERSON should be source but it's in target position
            if relation in person_as_source:
                # Try to detect if source/target need swapping based on entity characteristics
                # Heuristic: if source is all caps and short, might be ORG; if target has multiple words, might be PERSON
                source_looks_like_org = source.isupper() or any(word in source for word in ['Inc', 'Corp', 'LLC', 'Ltd'])
                target_looks_like_person = len(target.split()) >= 2 and target[0].isupper() and not any(word in target for word in ['Inc', 'Corp', 'LLC'])
                
                if source_looks_like_org and target_looks_like_person:
                    should_swap = True
            
            if should_swap:
                corrected.append({
                    "source": target,
                    "relation": relation,
                    "target": source
                })
            else:
                corrected.append({
                    "source": source,
                    "relation": relation,
                    "target": target
                })
        
        return corrected
    def _add_bidirectional_relationships(
        self,
        relationships: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Add inverse relationships for better graph connectivity and query flexibility
        
        Example:
        - "Steve Jobs" FOUNDED "Apple Inc" → also add "Apple Inc" FOUNDED_BY "Steve Jobs"
        - "Apple Inc" LOCATED_IN "Cupertino" → also add "Cupertino" LOCATION_OF "Apple Inc"
        """
        bidirectional = list(relationships)  # Start with original relationships
        
        # Define inverse relationship mappings
        inverse_relations = {
            'FOUNDED': 'FOUNDED_BY',
            'CREATED': 'CREATED_BY',
            'ESTABLISHED': 'ESTABLISHED_BY',
            'PRODUCES': 'PRODUCED_BY',
            'DEVELOPS': 'DEVELOPED_BY',
            'MANUFACTURES': 'MANUFACTURED_BY',
            'OWNS': 'OWNED_BY',
            'ACQUIRED': 'ACQUIRED_BY',
            'LEADS': 'LED_BY',
            'MANAGES': 'MANAGED_BY',
            'LOCATED_IN': 'LOCATION_OF',
            'HEADQUARTERS_IN': 'HEADQUARTERS_OF',
            'BASED_IN': 'BASE_OF',
            'WORKS_AT': 'EMPLOYER_OF',
            'CEO_OF': 'HAS_CEO',
            'MEMBER_OF': 'HAS_MEMBER',
            'PART_OF': 'HAS_PART',
        }
        
        # Only add bidirectional for specific relationship types (not all)
        if not getattr(config, 'KG_ADD_BIDIRECTIONAL_RELATIONS', True):
            return bidirectional
        
        for rel in relationships:
            relation = rel["relation"]
            
            # Check if this relation has a defined inverse
            if relation in inverse_relations:
                inverse_rel = inverse_relations[relation]
                bidirectional.append({
                    "source": rel["target"],
                    "relation": inverse_rel,
                    "target": rel["source"]
                })
            # Also handle reverse mappings (if we get FOUNDED_BY, create FOUNDED)
            elif relation in inverse_relations.values():
                # Find the original relation
                original_rel = [k for k, v in inverse_relations.items() if v == relation]
                if original_rel:
                    bidirectional.append({
                        "source": rel["target"],
                        "relation": original_rel[0],
                        "target": rel["source"]
                    })
        
        return bidirectional


_handler = None


def get_groq_handler() -> GroqHandler:
    global _handler
    if _handler is None:
        _handler = GroqHandler()
    return _handler