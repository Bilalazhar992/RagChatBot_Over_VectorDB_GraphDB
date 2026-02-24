"""
Knowledge graph builder using LLM, Groq, and Neo4j.
"""

import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Dict, List, Tuple
import networkx as nx
from neo4j import GraphDatabase
import config
import utils
import llm_handler


class KnowledgeGraphBuilder:
    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self._llm = None
        print("✓ Using LLM for entity extraction")

        # Entity type allow-list — None in config means accept everything the LLM returns
        self.valid_entity_types = getattr(config, 'KG_FILTER_ENTITY_TYPES', None)
        if self.valid_entity_types is None:
            self.valid_entity_types = {
                'PERSON', 'ORG', 'NORP', 'GPE', 'LOC', 'FAC',
                'PRODUCT', 'EVENT', 'WORK_OF_ART', 'LAW', 'LANGUAGE',
                'DATE', 'TIME', 'MONEY', 'QUANTITY', 'PERCENT',
                'ORDINAL', 'CARDINAL', 'TECHNOLOGY',
            }

        self.min_entity_length = getattr(config, 'KG_MIN_ENTITY_LENGTH', 2)
        self.debug_filtered = getattr(config, 'KG_DEBUG_FILTERED_ENTITIES', False)

    def _get_llm(self):
        if self._llm is None:
            try:
                self._llm = llm_handler.get_groq_handler()
            except ValueError:
                self._llm = None
        return self._llm

    def extract_entities(
        self,
        text: str,
        global_registry: Dict[str, str] = None,
        prev_entities: List[Dict[str, str]] = None,
    ) -> List[Dict[str, str]]:
        """
        Extract entities using LLM with optional context injection.

        Args:
            text:            The chunk text to process.
            global_registry: Anchor entities for the whole document — used to
                             resolve "they", "the company", etc.
            prev_entities:   Entities from the immediately preceding chunk for
                             local pronoun resolution.
        """
        return self._extract_entities_llm(
            text,
            global_registry=global_registry,
            prev_entities=prev_entities,
        )
    
    def _extract_entities_llm(
        self,
        text: str,
        global_registry: Dict[str, str] = None,
        prev_entities: List[Dict[str, str]] = None,
    ) -> List[Dict[str, str]]:
        """
        Extract entities using LLM.  When global_registry or prev_entities are
        provided the context-aware prompt path is used for better coreference
        resolution.
        """
        llm = self._get_llm()
        if llm is None:
            print("⚠️ LLM not available, skipping entity extraction")
            return []
        
        try:
            # Use context-aware extraction when context is available
            if global_registry or prev_entities:
                entities = llm.extract_entities_with_context(
                    text,
                    global_registry=global_registry or {},
                    prev_entities=prev_entities or [],
                )
            else:
                entities = llm.extract_entities(text)
            
            if not entities:
                return []
            
            # Filter and validate entities
            filtered_entities = []
            seen = set()
            filtered_count = 0
            
            for ent in entities:
                ent_text = ent.get("text", "").strip()
                ent_label = ent.get("label", "UNKNOWN").strip().upper()
                
                # Skip if not valid entity type
                if self.valid_entity_types and ent_label not in self.valid_entity_types:
                    continue
                
                # Filter out poor quality entities
                if not self._is_valid_entity(ent_text, ent_label):
                    if self.debug_filtered:
                        print(f"  [FILTERED] '{ent_text}' ({ent_label}) - Failed quality check")
                    filtered_count += 1
                    continue
                
                # Normalize entity text
                normalized = self._normalize_entity(ent_text)
                
                # Deduplicate
                if normalized in seen:
                    continue
                
                seen.add(normalized)
                filtered_entities.append({"text": normalized, "label": ent_label})
            
            if self.debug_filtered and filtered_count > 0:
                print(f"  [DEBUG] Filtered out {filtered_count} low-quality entities")
            
            return filtered_entities
            
        except Exception as e:
            print(f"Error extracting entities with LLM: {e}")
            return []
    
    def _is_valid_entity(self, text: str, entity_type: str = None) -> bool:
        """
        Basic quality filter applied to every LLM-extracted entity.
        Catches obvious errors the LLM prompt alone doesn't prevent.
        """
        text_lower = text.lower().strip()

        # Whitelist: anything containing "app" as a standalone word passes
        if 'app' in text_lower.split():
            return True

        # Too short
        if len(text) < self.min_entity_length:
            return False

        # Pure short digit strings (not years)
        if text.isdigit() and len(text) < 4:
            return False

        # Common stopwords
        if text_lower in {'the', 'a', 'an', 'this', 'that', 'these', 'those', 'our', 'your'}:
            return False

        # 3+ word phrases are almost never valid entities
        if len(text.split()) >= 3:
            return False

        # Verb-phrase patterns indicate a clause, not an entity
        verb_patterns = [
            ' developing', ' building', ' creating', ' making', ' using',
            ' providing', ' offering', ' delivering', ' managing', ' leading',
        ]
        if any(p in text_lower for p in verb_patterns):
            return False

        # Reject utterly generic PRODUCT labels
        if entity_type == 'PRODUCT':
            if text_lower in {'product', 'service', 'tool', 'app', 'software', 'platform'}:
                return False

        # Reject vague DATE/TIME words
        if entity_type in {'DATE', 'TIME'}:
            if text_lower in {'today', 'tomorrow', 'yesterday', 'now', 'soon', 'recently'}:
                return False

        return True

    def _normalize_entity(self, text: str) -> str:
        """
        Normalize entity text for consistency and merging
        """
        # Remove trailing punctuation
        text = text.rstrip('.,;:!?')
        
        # **ENHANCED**: Common normalization patterns
        # "Apple Inc." -> "Apple Inc"
        text = text.replace("Inc.", "Inc").replace("Corp.", "Corp").replace("Ltd.", "Ltd")
        text = text.replace("LLC", "").replace("L.L.C.", "").strip()
        
        # Remove possessive forms
        text = text.rstrip("'s")
        
        # Normalize whitespace
        text = " ".join(text.split())
        
        return text
    
    def _merge_similar_entities(self) -> int:
        """
        Merge entities that are variations of the same entity
        Returns number of merges performed
        """
        # Build similarity groups using simple heuristics
        entity_groups = {}
        nodes = list(self.graph.nodes(data=True))
        merged_count = 0
        
        for node, data in nodes:
            if not self.graph.has_node(node):
                continue  # Already merged
            
            node_lower = node.lower()
            canonical = None
            
            # Find if this entity is similar to an existing canonical form
            for existing_canonical in entity_groups.keys():
                # Check if one is a substring of the other (e.g., "Apple" and "Apple Inc")
                if node_lower in existing_canonical.lower() or existing_canonical.lower() in node_lower:
                    # Prefer longer, more specific names
                    if len(node) > len(existing_canonical):
                        canonical = node
                        # Update the group
                        entity_groups[canonical] = entity_groups.pop(existing_canonical) + [existing_canonical]
                    else:
                        canonical = existing_canonical
                        entity_groups[canonical].append(node)
                    break
            
            if canonical is None:
                # This is a new canonical entity
                entity_groups[node] = []
        
        # Perform merges
        for canonical, variants in entity_groups.items():
            if not variants:
                continue
            
            for variant in variants:
                if not self.graph.has_node(variant) or variant == canonical:
                    continue
                
                # Merge: Transfer all edges from variant to canonical
                # Incoming edges
                for pred in list(self.graph.predecessors(variant)):
                    edge_data = self.graph.edges[pred, variant]
                    if not self.graph.has_edge(pred, canonical):
                        self.graph.add_edge(pred, canonical, **edge_data)
                
                # Outgoing edges
                for succ in list(self.graph.successors(variant)):
                    edge_data = self.graph.edges[variant, succ]
                    if not self.graph.has_edge(canonical, succ):
                        self.graph.add_edge(canonical, succ, **edge_data)
                
                # Merge node attributes (combine counts)
                if self.graph.has_node(canonical):
                    self.graph.nodes[canonical]['count'] += self.graph.nodes[variant].get('count', 1)
                
                # Remove the variant node
                self.graph.remove_node(variant)
                merged_count += 1
        
        return merged_count

    def add_entities(self, entities: List[Dict[str, str]]) -> None:
        for ent in entities:
            name = ent["text"]
            label = ent.get("label", "UNKNOWN")
            if self.graph.has_node(name):
                self.graph.nodes[name]["count"] += 1
            else:
                self.graph.add_node(name, type=label, count=1)

    def add_relations(self, relations: List[Dict[str, str]]) -> None:
        for rel in relations:
            source = rel.get("source")
            relation = rel.get("relation")
            target = rel.get("target")
            if not source or not relation or not target:
                continue

            # Ensure nodes exist
            if not self.graph.has_node(source):
                self.graph.add_node(source, type="UNKNOWN", count=1)
            if not self.graph.has_node(target):
                self.graph.add_node(target, type="UNKNOWN", count=1)

            if self.graph.has_edge(source, target):
                existing = self.graph.edges[source, target].get("relation", "")
                if relation not in existing:
                    combined = f"{existing}|{relation}" if existing else relation
                    self.graph.edges[source, target]["relation"] = combined
            else:
                self.graph.add_edge(source, target, relation=relation)

    # ── Global Registry helper ─────────────────────────────────────────────────

    def _build_global_registry(self, chunks: List[str]) -> Dict[str, str]:
        """
        Step 1 — First pass.
        Sample the document (front-heavy) and ask the LLM to identify the
        10-20 anchor entities that are the primary subjects of the entire content.

        Returns a dict: entity_name → "TYPE — concise description"
        """
        sample_size = getattr(config, 'KG_GLOBAL_REGISTRY_SAMPLE_CHUNKS', 10)
        max_chars = getattr(config, 'KG_GLOBAL_REGISTRY_MAX_CHARS', 8000)

        if len(chunks) <= sample_size:
            sampled = list(chunks)
        else:
            # 70 % from the beginning (company info is usually up front)
            front_n = max(1, int(sample_size * 0.7))
            front = chunks[:front_n]
            # 30 % evenly sampled from the remainder
            back_n = sample_size - front_n
            remainder = chunks[front_n:]
            step = max(1, len(remainder) // back_n)
            back = remainder[::step][:back_n]
            sampled = front + back

        sampled_text = "\n\n".join(sampled)
        if len(sampled_text) > max_chars:
            sampled_text = sampled_text[:max_chars]

        llm = self._get_llm()
        if llm is None:
            return {}

        return llm.extract_global_registry(sampled_text)

    # ── Main build method ───────────────────────────────────────────────────

    def build_from_chunks(self, chunks: List[str], max_chunks: int = None) -> None:
        """
        Build knowledge graph from text chunks using a 3-step architecture:

        Step 1 — Global Registry
            Sample the document to identify anchor entities (company, products,
            key people, locations).  These are injected into every subsequent
            chunk prompt so pronouns are always resolvable.

        Step 2 — Chunk-level extraction with full context
            Each chunk is processed with:
              a) the global registry (always present)
              b) entities from the immediately preceding chunk only
                 (1-chunk local window, sufficient for local pronoun resolution)

        Step 3 — Post-processing
            Merge similar entities, remove singletons, infer co-occurrence
            relationships, optionally add transitive edges.

        Args:
            chunks:     List of text chunks.
            max_chunks: Optionally cap the number of chunks processed.
        """
        if max_chunks is None:
            max_chunks = getattr(config, "KG_MAX_CHUNKS", None)

        if max_chunks:
            print(f"Limiting to {max_chunks} chunks")
            chunks = chunks[:max_chunks]

        total_chunks = len(chunks)
        print(f"Processing {total_chunks} chunks for knowledge graph...")

        relation_enabled = getattr(config, "KG_ENABLE_RELATION_EXTRACTION", True)
        if not relation_enabled:
            print("⚠️ Relation extraction DISABLED. Building entity-only graph.")
        else:
            print("✓ Relation extraction ENABLED")

        # ──────────────────────────────────────────────────────────────────
        # STEP 1: Global Entity Registry
        # ──────────────────────────────────────────────────────────────────
        global_registry: Dict[str, str] = {}
        use_registry = getattr(config, 'KG_GLOBAL_REGISTRY_ENABLED', True)

        if use_registry:
            print("\nStep 1: Building global entity registry (first-pass)...")
            global_registry = self._build_global_registry(chunks)
            if global_registry:
                print(f"  ✓ Registry built: {len(global_registry)} anchor entities")
                for name, desc in list(global_registry.items())[:8]:
                    print(f"    - {name}: {desc}")
                if len(global_registry) > 8:
                    print(f"    ... and {len(global_registry) - 8} more")
            else:
                print("  ⚠️ Registry empty — falling back to context-free extraction")
        else:
            print("\nStep 1: Global registry DISABLED (KG_GLOBAL_REGISTRY_ENABLED=False)")

        # ──────────────────────────────────────────────────────────────────
        # STEP 2: Chunk-level extraction with global registry + 1-chunk local context
        # ──────────────────────────────────────────────────────────────────
        print(f"\nStep 2: Processing {total_chunks} chunks...")

        total_entities = 0
        total_relations = 0
        sample_entities_shown = False

        # Entities from the IMMEDIATELY preceding chunk (1-chunk local window).
        # This is intentionally narrow: the global registry already handles long-range
        # references; we only need this for sentence-level pronoun resolution.
        prev_chunk_entities: List[Dict[str, str]] = []
        carry_size = getattr(config, 'KG_PREV_CHUNK_CARRY_SIZE', 8)

        # Global registry entity names (constant across all chunks)
        global_entity_names: List[str] = list(global_registry.keys())

        for idx, chunk in enumerate(chunks, 1):
            if idx % 10 == 0 or idx == 1:
                print(f"  Processed {idx}/{total_chunks} chunks — entities so far: {total_entities}")

            # –– 2a. Entity extraction with context ––––––––––––––––––––––––––––
            entities = self.extract_entities(
                chunk,
                global_registry=global_registry if global_registry else None,
                prev_entities=prev_chunk_entities if prev_chunk_entities else None,
            )

            if not entities:
                # Still update prev-chunk window even for empty chunks
                prev_chunk_entities = []
                continue

            total_entities += len(entities)

            if not sample_entities_shown:
                print(f"\n  Sample entities from chunk 1:")
                for ent in entities[:5]:
                    print(f"    - {ent['text']} ({ent['label']})")
                sample_entities_shown = True

            self.add_entities(entities)

            # –– 2b. Relationship extraction with context ––––––––––––––––––––––
            entity_names = [ent["text"] for ent in entities]
            prev_entity_names = [ent["text"] for ent in prev_chunk_entities]

            # Combined entity list for relationship extraction:
            #   current chunk entities + global registry entities
            # (we don't need to add prev_entity_names separately here because
            #  they are already surfaced to the LLM via the context block in the prompt)
            combined_entity_names = list(set(entity_names + global_entity_names))

            if len(combined_entity_names) >= 2 and relation_enabled:
                relations = self._extract_relations_with_timeout(
                    chunk,
                    combined_entity_names,
                    idx,
                    global_registry=global_registry if global_registry else None,
                    prev_entity_names=prev_entity_names if prev_entity_names else None,
                )
                if relations:
                    total_relations += len(relations)
                    if total_relations <= 3:
                        print(
                            f"  Sample relationship: "
                            f"{relations[0]['source']} -> "
                            f"{relations[0]['relation']} -> "
                            f"{relations[0]['target']}"
                        )
                    self.add_relations(relations)

            # –– 2c. Update 1-chunk local carry-forward ––––––––––––––––––––––––
            # Keep at most `carry_size` entities; prefer important types
            important_types = {'ORG', 'PERSON', 'PRODUCT', 'GPE', 'EVENT', 'TECHNOLOGY'}
            important = [e for e in entities if e.get('label') in important_types]
            rest = [e for e in entities if e.get('label') not in important_types]
            prev_chunk_entities = (important + rest)[:carry_size]

        print(f"\n  ✓ Chunk processing complete:")
        print(f"    - Global registry entities: {len(global_registry)}")
        print(f"    - Entities extracted (raw):  {total_entities}")
        print(f"    - Relationships extracted:   {total_relations}")
        
        
        print(f"\n🔧 Post-processing knowledge graph...")
        
        # 1. Merge similar entities (e.g., "Apple" and "Apple Inc")
        merged_count = self._merge_similar_entities()
        if merged_count > 0:
            print(f"  ✓ Merged {merged_count} similar entities")
        
        # 2. Remove singleton entities (entities with no connections) - optional
        if getattr(config, 'KG_REMOVE_SINGLETONS', True):
            singletons_removed = self._remove_singleton_nodes()
            if singletons_removed > 0:
                print(f"  ✓ Removed {singletons_removed} disconnected entities")
        
        # 3. Infer missing relationships based on entity co-occurrence
        if getattr(config, 'KG_INFER_RELATIONSHIPS', True):
            inferred_count = self._infer_cooccurrence_relationships()
            if inferred_count > 0:
                print(f"  ✓ Inferred {inferred_count} co-occurrence relationships")
        
        # 4. Add transitive relationships (if A->B and B->C, consider A->C)
        if getattr(config, 'KG_ADD_TRANSITIVE_RELATIONS', False):
            transitive_count = self._add_transitive_relationships()
            if transitive_count > 0:
                print(f"  ✓ Added {transitive_count} transitive relationships")
        
        print(f"\n✓ Final knowledge graph:")
        print(f"  - Nodes: {self.graph.number_of_nodes()}")
        print(f"  - Edges: {self.graph.number_of_edges()}")
        print(f"  - Avg connections per node: {self.graph.number_of_edges() / max(1, self.graph.number_of_nodes()):.2f}")
        
        # Show entity type distribution
        entity_type_counts = {}
        for _, data in self.graph.nodes(data=True):
            ent_type = data.get("type", "UNKNOWN")
            entity_type_counts[ent_type] = entity_type_counts.get(ent_type, 0) + 1
        
        if entity_type_counts:
            print(f"\n  Entity type distribution:")
            for ent_type, count in sorted(entity_type_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"    - {ent_type}: {count}")


    def _extract_relations_with_timeout(
        self,
        chunk: str,
        entity_names: List[str],
        chunk_idx: int,
        global_registry: Dict[str, str] = None,
        prev_entity_names: List[str] = None,
    ) -> List[Dict[str, str]]:
        llm = self._get_llm()
        if llm is None:
            return []

        timeout_seconds = getattr(config, "KG_RELATION_TIMEOUT_SECONDS", 0)
        if not timeout_seconds or timeout_seconds <= 0:
            try:
                return llm.extract_relationships(
                    chunk, entity_names,
                    global_registry=global_registry,
                    prev_entity_names=prev_entity_names,
                )
            except Exception as exc:
                print(f"Error extracting relationships from chunk {chunk_idx}: {exc}")
                return []

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                llm.extract_relationships,
                chunk, entity_names,
                global_registry, prev_entity_names,
            )
            try:
                return future.result(timeout=timeout_seconds)
            except FutureTimeoutError:
                print(f"Relation extraction timed out for chunk {chunk_idx}")
                return []
            except Exception as exc:
                print(f"Error extracting relationships from chunk {chunk_idx}: {exc}")
                return []

    def get_graph_stats(self) -> Dict[str, any]:
        num_nodes = self.graph.number_of_nodes()
        num_edges = self.graph.number_of_edges()
        

        entity_types: Dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            entity_type = data.get("type", "UNKNOWN")
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1

        top_entities = sorted(
            [(node, data.get("count", 1)) for node, data in self.graph.nodes(data=True)],
            key=lambda x: x[1],
            reverse=True
        )[:20]  # Limit to top 20

        if num_nodes == 0:
            is_connected = False
        else:
            is_connected = nx.is_connected(self.graph.to_undirected())

        return {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            
            "is_connected": is_connected,
            "entity_types": entity_types,
            "top_entities": top_entities
        }
    
    def _remove_singleton_nodes(self) -> int:
        """
        Remove nodes with no connections (isolated entities)
        These are likely extraction errors or irrelevant entities
        """
        singletons = [node for node in self.graph.nodes() if self.graph.degree(node) == 0]
        for node in singletons:
            self.graph.remove_node(node)
        return len(singletons)
    
    def _infer_cooccurrence_relationships(self) -> int:
        """
        Infer relationships between entities that appear in the same chunks
        but didn't get explicit relationships from the LLM
        """
        added = 0
        nodes_list = list(self.graph.nodes(data=True))
        
        # For each pair of unconnected nodes
        for i, (node1, data1) in enumerate(nodes_list):
            for node2, data2 in nodes_list[i+1:]:
                # Skip if already connected
                if self.graph.has_edge(node1, node2) or self.graph.has_edge(node2, node1):
                    continue
                
                # Only connect entities of different types (heuristic)
                type1 = data1.get('type', 'UNKNOWN')
                type2 = data2.get('type', 'UNKNOWN')
                
                # Connect important entities (high count) of complementary types
                count1 = data1.get('count', 1)
                count2 = data2.get('count', 1)
                
                # Heuristic: PERSON with ORG, GPE with ORG, etc.
                valid_pairs = [
                    ('PERSON', 'ORG'), ('ORG', 'GPE'), ('ORG', 'PRODUCT'),
                    ('PERSON', 'GPE'), ('ORG', 'DATE'), ('EVENT', 'GPE'),
                    ('EVENT', 'DATE'), ('PERSON', 'EVENT')
                ]
                
                pair = (type1, type2) if (type1, type2) in valid_pairs else (type2, type1)
                
                if pair in valid_pairs and count1 >= 2 and count2 >= 2:
                    # Add a weak "ASSOCIATED_WITH" relationship
                    self.graph.add_edge(node1, node2, relation="ASSOCIATED_WITH")
                    added += 1
                    
                    # Limit total inferred relationships to avoid explosion
                    if added >= 100:
                        return added
        
        return added
    
    def _add_transitive_relationships(self) -> int:
        """
        Add transitive relationships for specific relationship types
        E.g., if A is LOCATED_IN B and B is PART_OF C, then A might be LOCATED_IN C
        """
        transitive_relations = {'LOCATED_IN', 'PART_OF', 'WORKS_AT', 'MEMBER_OF'}
        
        added = 0
        for node1 in list(self.graph.nodes()):
            for node2 in list(self.graph.successors(node1)):
                edge_data = self.graph.edges[node1, node2]
                rel = edge_data.get('relation', '')
                
                if rel in transitive_relations:
                    # Check node2's successors
                    for node3 in list(self.graph.successors(node2)):
                        edge_data2 = self.graph.edges[node2, node3]
                        rel2 = edge_data2.get('relation', '')
                        
                        if rel2 == rel and not self.graph.has_edge(node1, node3):
                            # Add transitive relationship
                            self.graph.add_edge(node1, node3, relation=f"{rel}_INFERRED")
                            added += 1
                            
                            # Limit to avoid explosion
                            if added >= 50:
                                return added
        
        return added


class Neo4jGraphStore:
    def __init__(self, uri: str, user: str, password: str) -> None:
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
            # Test connection
            self.driver.verify_connectivity()
            print("✓ Connected to Neo4j successfully")
        except Exception as e:
            print(f"❌ Failed to connect to Neo4j: {e}")
            raise

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()

    def clear_database(self) -> None:
        """Clear all existing entities and relationships"""
        print("Clearing existing Neo4j graph data...")
        with self.driver.session() as session:
            session.run("MATCH (n:Entity) DETACH DELETE n")
        print("✓ Neo4j database cleared")

    def write_graph(self, graph: nx.DiGraph) -> None:
        """Write NetworkX graph to Neo4j with proper batch commits"""
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()
        
        print(f"Writing graph to Neo4j: {num_nodes} nodes, {num_edges} edges...")
        
        # Create nodes in batches with proper transactions
        BATCH_SIZE = 500  # Commit every 500 nodes
        node_count = 0
        nodes_list = list(graph.nodes(data=True))
        
        for i in range(0, len(nodes_list), BATCH_SIZE):
            batch = nodes_list[i:i + BATCH_SIZE]
            
            with self.driver.session() as session:
                def create_nodes_tx(tx, nodes_batch):
                    for node, data in nodes_batch:
                        tx.run(
                            "MERGE (n:Entity {name: $name}) "
                            "SET n.type = $type, n.count = $count",
                            name=str(node),
                            type=str(data.get("type", "UNKNOWN")),
                            count=int(data.get("count", 1))
                        )
                
                try:
                    session.execute_write(create_nodes_tx, batch)
                    node_count += len(batch)
                    print(f"  Committed {node_count}/{num_nodes} nodes...")
                except Exception as e:
                    print(f"  Error in batch {i}-{i+len(batch)}: {e}")
        
        print(f"✓ Created {node_count} nodes in Neo4j")
        
        # Create relationships in batches
        edge_count = 0
        edges_list = list(graph.edges(data=True))
        
        for i in range(0, len(edges_list), BATCH_SIZE):
            batch = edges_list[i:i + BATCH_SIZE]
            
            with self.driver.session() as session:
                def create_edges_tx(tx, edges_batch):
                    for source, target, data in edges_batch:
                        tx.run(
                            "MATCH (a:Entity {name: $source}) "
                            "MATCH (b:Entity {name: $target}) "
                            "MERGE (a)-[r:RELATED]->(b) "
                            "SET r.type = $type",
                            source=str(source),
                            target=str(target),
                            type=str(data.get("relation", "RELATED"))
                        )
                
                try:
                    session.execute_write(create_edges_tx, batch)
                    edge_count += len(batch)
                    print(f"  Committed {edge_count}/{num_edges} relationships...")
                except Exception as e:
                    print(f"  Error in batch {i}-{i+len(batch)}: {e}")
        
        print(f"✓ Created {edge_count} relationships in Neo4j")
        
        # VERIFY what's actually in Neo4j
        with self.driver.session() as session:
            result = session.run("MATCH (n:Entity) RETURN count(n) as total")
            actual_count = result.single()["total"]
            print(f"✓ VERIFIED: {actual_count} entities actually in Neo4j AuraDB")
            
            if actual_count != num_nodes:
                print(f"⚠️ WARNING: Expected {num_nodes} but found {actual_count}!")
        
        print(f"✓ Graph successfully written to Neo4j!")

    def fetch_related_facts(self, entities: List[str], limit: int = 50) -> List[Dict[str, str]]:
        """Fetch relationships from Neo4j involving the given entities"""
        if not entities:
            return []

        print(f"\nQuerying Neo4j for relationships involving {len(entities)} entities...")
        
        query = (
            "MATCH (a:Entity)-[r:RELATED]->(b:Entity) "
            "WHERE a.name IN $entities OR b.name IN $entities "
            "RETURN a.name AS source, r.type AS relation, b.name AS target "
            "LIMIT $limit"
        )

        try:
            with self.driver.session() as session:
                result = session.run(query, entities=entities, limit=limit)
                facts = [
                    {
                        "source": record["source"],
                        "relation": record["relation"],
                        "target": record["target"],
                    }
                    for record in result
                ]
                print(f"✓ Found {len(facts)} related facts from Neo4j")
                return facts
        except Exception as e:
            print(f"❌ Error querying Neo4j: {e}")
            return []


def build_knowledge_graph_from_chunks(
    chunks: List[str], 
    url: str,
    max_chunks: int = None
) -> Tuple[nx.DiGraph, str]:
    """
    Build knowledge graph with optional chunk limit
    """
    builder = KnowledgeGraphBuilder()
    builder.build_from_chunks(chunks, max_chunks=max_chunks)

    graph = builder.graph

    os.makedirs(config.KG_STORAGE_PATH, exist_ok=True)
    graph_file = os.path.join(
        config.KG_STORAGE_PATH,
        f"{utils.generate_url_hash(url)}.graphml"
    )
    nx.write_graphml(graph, graph_file)

    # Write to Neo4j if enabled
    if config.NEO4J_ENABLED:
        print("\nWriting knowledge graph to Neo4j...")
        store = None
        try:
            store = Neo4jGraphStore(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD)
            # Clear existing data for this URL to avoid duplicates
            store.clear_database()
            # Write the graph
            store.write_graph(graph)
            print("✓ Neo4j synchronization complete!\n")
        except Exception as e:
            print(f"❌ Error writing to Neo4j: {e}")
            print("  Graph is still available locally (NetworkX)\n")
        finally:
            if store:
                store.close()

    return graph, graph_file


def load_knowledge_graph_from_url(url: str) -> Tuple[nx.DiGraph | None, str | None]:
    graph_file = os.path.join(
        config.KG_STORAGE_PATH,
        f"{utils.generate_url_hash(url)}.graphml"
    )
    if not os.path.exists(graph_file):
        return None, None

    try:
        graph = nx.read_graphml(graph_file)
    except Exception:
        return None, graph_file

    return graph, graph_file


def fetch_related_facts_from_local_graph(
    graph: nx.DiGraph, 
    entities: List[str], 
    limit: int = 50
) -> List[Dict[str, str]]:
    """Query local NetworkX graph for relationships (no Neo4j needed)"""
    if not entities or not graph:
        return []
    
    print(f"\nQuerying local graph for relationships involving {len(entities)} entities...")
    entity_set = set(entities)
    facts = []
    
    # Find relationships where either source or target is in our entity list
    for source, target, data in graph.edges(data=True):
        if source in entity_set or target in entity_set:
            facts.append({
                "source": source,
                "relation": data.get("relation", "RELATED"),
                "target": target
            })
            if len(facts) >= limit:
                break
    
    print(f"✓ Found {len(facts)} related facts from local graph")
    return facts