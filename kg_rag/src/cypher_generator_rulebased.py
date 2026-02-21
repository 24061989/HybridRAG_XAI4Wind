"""Rule-based Cypher generation module.

This module implements a rule-based approach for generating Cypher queries from
natural language questions. It uses pattern matching, entity extraction, and
schema-aware query construction without relying on LLMs.

Adapted from nl2cypher_fixed.py with improvements for the evaluation pipeline.
"""

import re
import json
import logging
from typing import Dict, Any, List, Set, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict, deque
from pathlib import Path

# Import spacy lazily to avoid environment conflicts
spacy = None  # Will be imported in __init__ if needed
from sentence_transformers import SentenceTransformer, util

logger = logging.getLogger(__name__)


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class SchemaNode:
    """Represents a node in the knowledge graph schema."""
    id: str
    labels: List[str]
    properties: Dict[str, Any]
    
    @property
    def name(self) -> Optional[str]:
        return self.properties.get('name')
    
    @property
    def primary_label(self) -> str:
        return self.labels[0] if self.labels else 'Node'


@dataclass
class SchemaRelationship:
    """Represents a relationship in the knowledge graph schema."""
    id: str
    type: str
    start_node_id: str
    end_node_id: str
    start_labels: List[str]
    end_labels: List[str]
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchemaMatch:
    """Represents a match between a text span and a schema element."""
    text_span: str
    matched_element: str
    element_type: str  # 'node_label', 'relationship_type', 'property', 'node_name'
    similarity_score: float
    match_method: str  # 'exact', 'substring', 'semantic'


@dataclass
class QueryContext:
    """Context for query generation containing all matched elements."""
    question: str
    node_labels: List[SchemaMatch]
    node_names: List[SchemaMatch]
    relationship_types: List[SchemaMatch]
    properties: List[SchemaMatch]
    intent: str
    is_aggregation: bool = False
    
    @property
    def all_matches(self) -> List[SchemaMatch]:
        return self.node_labels + self.node_names + self.relationship_types + self.properties
    
    @property
    def primary_node_name(self) -> Optional[str]:
        """Get the most specific instance node name (not a category)."""
        if not self.node_names:
            return None
        
        # Categories are nodes that have many outgoing TYPE/ACTION relationships
        category_names = {'Preventive', 'Corrective', 'Predictive', 'FaultEvents',
                         'MaintenanceAction', 'Maintenance Action', 'FunctionalGroup',
                         'Functional Group', 'Inspection', 'Study Turbine'}
        
        # Filter to exact matches first
        exact_matches = [m for m in self.node_names if m.match_method == 'exact']
        candidates = exact_matches if exact_matches else self.node_names
        
        # Filter out category names - we want specific instances
        specific = [m for m in candidates 
                   if m.matched_element not in category_names]
        
        if specific:
            # Prefer longer matches (more specific)
            return max(specific, key=lambda m: len(m.text_span)).matched_element
        elif candidates:
            return max(candidates, key=lambda m: len(m.text_span)).matched_element
        return None
    
    @property
    def primary_node_label(self) -> Optional[str]:
        """Get the most relevant node label from matches."""
        if self.node_labels:
            return max(self.node_labels, key=lambda m: m.similarity_score).matched_element
        return None
    
    @property
    def category_match(self) -> Optional[SchemaMatch]:
        """Get matched category node (Preventive, FaultEvents, etc.)."""
        category_names = {'Preventive', 'Corrective', 'Predictive', 'FaultEvents',
                         'MaintenanceAction', 'FunctionalGroup'}
        
        for m in self.node_names:
            if m.matched_element in category_names:
                return m
        return None


# ============================================================================
# SCHEMA INDEX
# ============================================================================

class SchemaIndex:
    """Parse and index KG schema for efficient matching.
    
    Builds queryable indices for:
    - All node labels and their properties
    - All relationship types and connectivity patterns
    - All node names (instances)
    - Graph structure for path finding
    """
    
    def __init__(self, kg_json: List[Dict]):
        self.nodes: Dict[str, SchemaNode] = {}
        self.relationships: List[SchemaRelationship] = []
        
        # Indices
        self.node_labels: Set[str] = set()
        self.relationship_types: Set[str] = set()
        self.property_keys: Set[str] = set()
        self.node_names: Dict[str, str] = {}  # name -> node_id
        self.label_to_nodes: Dict[str, List[str]] = defaultdict(list)
        
        # Connectivity graph: {label: {rel_type: set(target_labels)}}
        self.outgoing_connections: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        self.incoming_connections: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        
        # Label adjacency for path finding
        self.label_adjacency: Dict[str, Set[str]] = defaultdict(set)
        
        # Track relationship directions
        self.relationship_directions: Dict[Tuple[str, str, str], str] = {}
        
        # Category labels (nodes with many TYPE/ACTION outgoing relationships)
        self.category_labels: Set[str] = set()
        
        # Parse the schema
        self._parse_schema(kg_json)
        self._build_search_indices()
        self._identify_categories()
    
    def _parse_schema(self, kg_json: List[Dict]):
        """Parse the KG JSON to extract all schema information."""
        # First pass: collect all nodes
        for item in kg_json:
            if item.get('type') == 'node':
                node = SchemaNode(
                    id=str(item.get('id', '')),
                    labels=item.get('labels', []),
                    properties=item.get('properties', {})
                )
                self.nodes[node.id] = node
                
                # Index labels
                for label in node.labels:
                    self.node_labels.add(label)
                    self.label_to_nodes[label].append(node.id)
                
                # Index properties
                for key in node.properties.keys():
                    self.property_keys.add(key)
                
                # Index node names
                if node.name:
                    self.node_names[node.name] = node.id
        
        # Second pass: collect relationships and build connectivity
        for item in kg_json:
            if item.get('type') == 'relationship':
                start_info = item.get('start', {})
                end_info = item.get('end', {})
                
                rel = SchemaRelationship(
                    id=str(item.get('id', '')),
                    type=item.get('label', ''),
                    start_node_id=str(start_info.get('id', '')),
                    end_node_id=str(end_info.get('id', '')),
                    start_labels=start_info.get('labels', []),
                    end_labels=end_info.get('labels', []),
                    properties=item.get('properties', {})
                )
                self.relationships.append(rel)
                self.relationship_types.add(rel.type)
                
                # Build connectivity graph
                for start_label in rel.start_labels:
                    for end_label in rel.end_labels:
                        self.outgoing_connections[start_label][rel.type].add(end_label)
                        self.incoming_connections[end_label][rel.type].add(start_label)
                        self.label_adjacency[start_label].add(end_label)
                        self.label_adjacency[end_label].add(start_label)
                        
                        # Track direction: start -> end
                        self.relationship_directions[(start_label, rel.type, end_label)] = 'forward'
    
    def _identify_categories(self):
        """Identify category labels - those with many TYPE/ACTION outgoing relationships."""
        for label in self.node_labels:
            outgoing = self.outgoing_connections.get(label, {})
            # If it has TYPE or ACTION relationships going out, it's a category
            if 'TYPE' in outgoing and len(outgoing.get('TYPE', set())) > 3:
                self.category_labels.add(label)
            if 'ACTION' in outgoing and len(outgoing.get('ACTION', set())) > 3:
                self.category_labels.add(label)
    
    def _build_search_indices(self):
        """Build normalized search indices for matching."""
        self.normalized_labels: Dict[str, str] = {}
        self.normalized_rel_types: Dict[str, str] = {}
        self.normalized_properties: Dict[str, str] = {}
        self.normalized_names: Dict[str, str] = {}
        
        for label in self.node_labels:
            self.normalized_labels[self._normalize(label)] = label
        
        for rel_type in self.relationship_types:
            self.normalized_rel_types[self._normalize(rel_type)] = rel_type
        
        for prop in self.property_keys:
            self.normalized_properties[self._normalize(prop)] = prop
        
        for name in self.node_names.keys():
            self.normalized_names[self._normalize(name)] = name
    
    def _normalize(self, text: str) -> str:
        """Normalize text for matching: lowercase, remove special chars."""
        return re.sub(r'[\s\-_]', '', text.lower())
    
    def get_label_for_node_name(self, name: str) -> Optional[str]:
        """Get the primary label for a node with given name."""
        node_id = self.node_names.get(name)
        if node_id and node_id in self.nodes:
            return self.nodes[node_id].primary_label
        return None
    
    def get_node_by_name(self, name: str) -> Optional[SchemaNode]:
        """Get node object by name."""
        node_id = self.node_names.get(name)
        if node_id:
            return self.nodes.get(node_id)
        return None
    
    def find_relationship_path(self, start_label: str, end_label: str,
                              max_depth: int = 3) -> List[Tuple[str, str, str]]:
        """BFS to find relationship path between two labels.
        
        Returns list of (from_label, rel_type, to_label) tuples.
        Uses bidirectional traversal since we use bidirectional matching in Cypher.
        """
        if start_label == end_label:
            return []
        
        # BFS with bidirectional edges
        queue = deque([(start_label, [])])
        visited = {start_label}
        
        while queue:
            current, path = queue.popleft()
            
            if len(path) >= max_depth:
                continue
            
            # Check outgoing connections
            for rel_type, targets in self.outgoing_connections.get(current, {}).items():
                for target in targets:
                    new_path = path + [(current, rel_type, target)]
                    if target == end_label:
                        return new_path
                    
                    if target not in visited:
                        visited.add(target)
                        queue.append((target, new_path))
            
            # Check incoming connections (reverse direction for bidirectional)
            for rel_type, sources in self.incoming_connections.get(current, {}).items():
                for source in sources:
                    new_path = path + [(current, rel_type, source)]
                    if source == end_label:
                        return new_path
                    
                    if source not in visited:
                        visited.add(source)
                        queue.append((source, new_path))
        
        return []
    
    def get_all_searchable_terms(self) -> Dict[str, Tuple[str, str]]:
        """Get all terms for semantic matching: normalized -> (original, type)."""
        terms = {}
        
        for norm, orig in self.normalized_labels.items():
            terms[norm] = (orig, 'node_label')
        
        for norm, orig in self.normalized_rel_types.items():
            terms[norm] = (orig, 'relationship_type')
        
        for norm, orig in self.normalized_properties.items():
            terms[norm] = (orig, 'property')
        
        for norm, orig in self.normalized_names.items():
            terms[norm] = (orig, 'node_name')
        
        return terms


# ============================================================================
# SEMANTIC MATCHER
# ============================================================================

class SemanticMatcher:
    """Match natural language text spans to schema elements.
    
    Uses three matching strategies:
    1. Exact normalized matching
    2. Substring matching
    3. Semantic similarity (sentence transformers)
    
    Now with entity role detection to prioritize which entity is the primary target.
    """
    
    def __init__(self, schema_index: SchemaIndex,
                 embedder: SentenceTransformer = None,
                 similarity_threshold: float = 0.70):
        self.schema = schema_index
        self.embedder = embedder
        self.threshold = similarity_threshold
        self.schema_embeddings = None

        # Build searchable terms
        self.searchable_terms = schema_index.get_all_searchable_terms()
        self.term_list = list(self.searchable_terms.keys())

        # Create natural language versions for better semantic matching
        self.nl_versions = {}
        for normalized, (original, _) in self.searchable_terms.items():
            # Convert CamelCase and underscores to spaces
            nl = re.sub(r'([a-z])([A-Z])', r'\1 \2', original)
            nl = nl.replace('_', ' ').replace('-', ' ')
            self.nl_versions[normalized] = nl.lower()

        # Pre-compute embeddings if embedder is available; otherwise deferred
        if self.embedder is not None:
            self._compute_schema_embeddings()

    def set_embedder(self, embedder: SentenceTransformer):
        """Set or update the embedder and compute schema embeddings."""
        self.embedder = embedder
        self._compute_schema_embeddings()

    def _compute_schema_embeddings(self):
        """Pre-compute embeddings for all schema terms."""
        logger.debug("Computing schema embeddings...")
        nl_texts = [self.nl_versions.get(t, t) for t in self.term_list]
        self.schema_embeddings = self.embedder.encode(nl_texts, convert_to_tensor=True)
        logger.debug(f"Indexed {len(self.term_list)} schema terms")
    
    def _detect_entity_roles(self, question: str) -> Dict[str, str]:
        """Detect entity roles in the question.
        
        Identifies:
        - primary: the main target entity (after "composed of", "for", "affecting")
        - secondary: the container/category entity (before relational keywords)
        
        Returns dict with 'primary' and/or 'secondary' keys
        """
        roles = {}
        question_lower = question.lower()
        
        # Primary: entity mentioned after "composed of", "for", "affecting"
        for pattern in [
            r'composed of\s+([A-Z]\w+)',
            r'consisting of\s+([A-Z]\w+)',
            r'consist of\s+([A-Z]\w+)',
            r'for\s+([A-Z]\w+)',
            r'affecting\s+([A-Z]\w+)',
        ]:
            match = re.search(pattern, question)
            if match:
                entity = match.group(1)
                if entity in self.schema.node_names:
                    roles['primary'] = entity
                    break
        
        # If not found, look for capitalized words (likely entity names)
        if 'primary' not in roles:
            for word in question.split():
                if word and word[0].isupper() and word in self.schema.node_names:
                    roles['primary'] = word
                    break
        
        return roles
    
    def find_matches(self, question: str, nlp) -> List[SchemaMatch]:
        """Find all schema matches in the question with entity role prioritization."""
        question_lower = question.lower()
        
        # NEW: Detect entity roles for prioritization
        entity_roles = self._detect_entity_roles(question)
        primary_entity = entity_roles.get('primary', '')
        
        matches = []
        matched_spans = set()
        
        # 1. Try exact and substring matches for node names (highest priority)
        # Prioritize primary entity
        primary_matches = []
        other_matches = []
        
        for name in sorted(self.schema.node_names.keys(), key=len, reverse=True):
            name_lower = name.lower()
            if name_lower in question_lower:
                if not self._overlaps(name_lower, matched_spans):
                    match = SchemaMatch(
                        text_span=name,
                        matched_element=name,
                        element_type='node_name',
                        similarity_score=1.0,
                        match_method='exact'
                    )
                    
                    # If this is the primary entity, add to primary list
                    if name == primary_entity:
                        match.confidence_boost = 0.5  # Add confidence boost
                        primary_matches.append(match)
                    else:
                        other_matches.append(match)
                    
                    matched_spans.add(name_lower)
        
        # Add primary matches first (they'll be checked first during query building)
        matches.extend(primary_matches)
        matches.extend(other_matches)
        
        # 2. Try exact matches for labels, relationships, properties
        for label in self.schema.node_labels:
            label_normalized = self._normalize(label)
            if label_normalized in self._normalize(question):
                if not self._overlaps(label_normalized, matched_spans):
                    matches.append(SchemaMatch(
                        text_span=label,
                        matched_element=label,
                        element_type='node_label',
                        similarity_score=1.0,
                        match_method='exact'
                    ))
                    matched_spans.add(label_normalized)
        
        for rel_type in self.schema.relationship_types:
            rel_normalized = self._normalize(rel_type)
            if rel_normalized in self._normalize(question):
                if not self._overlaps(rel_normalized, matched_spans):
                    matches.append(SchemaMatch(
                        text_span=rel_type,
                        matched_element=rel_type,
                        element_type='relationship_type',
                        similarity_score=1.0,
                        match_method='exact'
                    ))
                    matched_spans.add(rel_normalized)
        
        for prop in self.schema.property_keys:
            prop_normalized = self._normalize(prop)
            if prop_normalized in self._normalize(question):
                if not self._overlaps(prop_normalized, matched_spans):
                    matches.append(SchemaMatch(
                        text_span=prop,
                        matched_element=prop,
                        element_type='property',
                        similarity_score=1.0,
                        match_method='exact'
                    ))
                    matched_spans.add(prop_normalized)
        
        # 3. Extract noun chunks and key terms for semantic matching
        doc = nlp(question)
        key_phrases = []
        
        for chunk in doc.noun_chunks:
            key_phrases.append(chunk.text)
        
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN'] and not token.is_stop:
                key_phrases.append(token.text)
        
        # 4. Semantic matching for phrases not yet matched
        for phrase in key_phrases:
            phrase_normalized = self._normalize(phrase)
            if self._overlaps(phrase_normalized, matched_spans):
                continue
            
            phrase_embedding = self.embedder.encode(phrase.lower(), convert_to_tensor=True)
            similarities = util.cos_sim(phrase_embedding, self.schema_embeddings)[0]
            
            best_idx = similarities.argmax().item()
            best_score = similarities[best_idx].item()
            
            if best_score >= self.threshold:
                term_normalized = self.term_list[best_idx]
                original, element_type = self.searchable_terms[term_normalized]
                
                matches.append(SchemaMatch(
                    text_span=phrase,
                    matched_element=original,
                    element_type=element_type,
                    similarity_score=best_score,
                    match_method='semantic'
                ))
                matched_spans.add(phrase_normalized)
        
        return matches
    
    def _normalize(self, text: str) -> str:
        return re.sub(r'[\s\-_]', '', text.lower())
    
    def _overlaps(self, text: str, matched: Set[str]) -> bool:
        for m in matched:
            if text in m or m in text:
                return True
        return False


# ============================================================================
# INTENT CLASSIFIER
# ============================================================================

class IntentClassifier:
    """Classify question intent using linguistic patterns.
    
    Detects plural forms for aggregation intent.
    """
    
    # Generic patterns for intent classification
    INTENT_PATTERNS = {
        'LOOKUP': [
            r'^what is\b', r'^show\s+.*\bdetails', r'^get\s+', r'^find\s+',
            r'^tell me about\b', r'^describe\b', r'^explain\b', r'details\s+(for|of|about)'
        ],
        'NEIGHBORHOOD': [
            r'what\s+\w+\s+affect', r'affecting\b', r'affect\b',
            r'connected to\b', r'related to\b', r'associated with\b',
            r'linked to\b', r'neighbors of\b', r'parts of\b', r'components of\b'
        ],
        'PATH': [
            r'path between\b', r'how\s+.*\s+connected', r'route\s+from\b.*to\b',
            r'relationship between\b', r'connection\s+from\b.*to\b'
        ],
        'AGGREGATION': [
            r'how many\b', r'\bcount\b', r'\btotal\b', r'\bsum\b', r'\baverage\b',
            r'number of\b', r'^all\s+', r'^list all\b', r'show all\b'
        ],
        'FILTERING': [
            r'\bwhere\b', r'\bwith\s+\w+\s*=', r'\bhaving\b', r'\bfilter\b',
            r'specific\b', r'\bfor\s+\w+\s+with\b'
        ],
        'PROPERTY': [
            r'what is the\s+\w+\s+of\b', r'get\s+\w+\s+for\b',
            r'\bproperty\b', r'\battribute\b', r'\bvalue of\b', r'number for\b'
        ]
    }
    
    # Plural patterns that indicate we want multiple results
    PLURAL_INDICATORS = [
        r'\balarms\b', r'\bevents\b', r'\bactions\b', r'\bactivities\b',
        r'\bfeatures\b', r'\bdetails\b', r'\bcomponents\b', r'\bparts\b',
        r'what are\b', r'what\s+different\b', r'show all\b', r'\blist\b'
    ]
    
    # Multi-hop patterns that indicate complex relationship chains
    MULTIHOP_PATTERNS = [
        r'(?:action|activity)\s+for\s+(?:system|subsystem).*(?:composed|consist)',  # actions for systems composed of X
        r'(?:specific|particular).*(?:action|activity)\s+for\s+(?:system|thing).*(?:composed|consist)',
        r'(?:preventive|corrective|predictive)\s+(?:action|activity)\s+for\s+(?:system)',
        r'(?:action|activity).*that\s+(?:affect|impact)',  # actions that affect X
    ]
    
    def classify(self, question: str, matches: List[SchemaMatch]) -> Tuple[str, bool]:
        """Classify question intent based on patterns and matches.
        
        Returns (intent, is_aggregation) tuple.
        """
        question_lower = question.lower()
        
        # Detect if aggregation/plural results are expected
        is_aggregation = any(re.search(p, question_lower) for p in self.PLURAL_INDICATORS)
        
        # Score each intent
        intent_scores = defaultdict(float)
        for intent, patterns in self.INTENT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, question_lower):
                    intent_scores[intent] += 1.0
        
        # NEW: Detect multi-hop patterns FIRST (highest priority)
        for pattern in self.MULTIHOP_PATTERNS:
            if re.search(pattern, question_lower):
                intent_scores['PATH'] += 2.0
        
        # Boost based on match types
        match_types = [m.element_type for m in matches]
        
        if 'relationship_type' in match_types:
            intent_scores['NEIGHBORHOOD'] += 0.5
        
        if 'property' in match_types:
            intent_scores['PROPERTY'] += 0.5
        
        # Check for specific property query patterns
        if re.search(r'what is.*number for|functional group number', question_lower):
            intent_scores['PROPERTY'] += 2.0
        
        # Check for "general <property> activities/images" pattern -> PROPERTY intent
        if re.search(r'general (corrective|inspection|predictive|preventive|maintenance)', question_lower):
            intent_scores['PROPERTY'] += 3.0
        
        if re.search(r'(maintenance|visual inspection) image', question_lower):
            intent_scores['PROPERTY'] += 3.0
        
        # Check for neighborhood patterns with "affect"
        if 'affect' in question_lower:
            intent_scores['NEIGHBORHOOD'] += 1.5
        
        # Default to LOOKUP if no clear intent
        if not intent_scores:
            intent = 'LOOKUP'
        else:
            intent = max(intent_scores, key=intent_scores.get)
        
        return intent, is_aggregation


# ============================================================================
# QUERY BUILDER
# ============================================================================

class QueryBuilder:
    """Build Cypher queries using BIDIRECTIONAL relationship matching.
    
    Key principle: Use `-[:REL]-` (no arrows) instead of `-[:REL]->` 
    to match relationships regardless of stored direction.
    """
    
    def __init__(self, schema_index: SchemaIndex):
        self.schema = schema_index
    
    def build_query(self, context: QueryContext) -> str:
        """Build Cypher query based on intent and matched entities."""
        
        if context.intent == 'LOOKUP':
            return self._build_lookup_query(context)
        elif context.intent == 'NEIGHBORHOOD':
            return self._build_neighborhood_query(context)
        elif context.intent == 'AGGREGATION':
            return self._build_aggregation_query(context)
        elif context.intent == 'PATH':
            return self._build_path_query(context)
        elif context.intent == 'PROPERTY':
            return self._build_property_query(context)
        elif context.intent == 'FILTERING':
            return self._build_filtering_query(context)
        else:
            return self._build_lookup_query(context)
    
    def _build_lookup_query(self, context: QueryContext) -> str:
        """Build a lookup/detail query - return specific node."""
        question_lower = context.question.lower()
        
        # Priority 1: Query by node name
        if context.primary_node_name:
            name = context.primary_node_name
            
            # Only use property if question specifically asks for a property value
            # AND not asking for general "details" or "important details"
            if context.properties and not ('important detail' in question_lower or 
                                          'some detail' in question_lower):
                prop = context.properties[0].matched_element
                return f'MATCH(n{{name:"{name}"}}) RETURN n.{prop}'
            return f'MATCH(n{{name:"{name}"}}) RETURN n'
        
        # Priority 2: Query by node label
        if context.node_labels:
            label = context.primary_node_label
            if context.properties and not ('important detail' in question_lower or 
                                          'some detail' in question_lower):
                prop = context.properties[0].matched_element
                return f'MATCH(n:{label}) RETURN n.{prop}'
            return f'MATCH(n:{label}) RETURN n'
        
        return 'MATCH(n) RETURN n LIMIT 10'
    
    def _build_neighborhood_query(self, context: QueryContext) -> str:
        """Build a neighborhood query using BIDIRECTIONAL matching.
        
        Pattern: MATCH(n)-[:REL]-(p{name:"value"}) RETURN n
        """
        target_name = context.primary_node_name
        question_lower = context.question.lower()
        
        if not target_name:
            if context.node_labels:
                label = context.primary_node_label
                return f'MATCH(n)-[]-(p:{label}) RETURN n'
            return 'MATCH(n)-[r]-(m) RETURN n, r, m LIMIT 25'
        
        # Use property-based matching: {name:"value"}
        target_clause = f'{{name:"{target_name}"}}'
        
        # Check for "affect" pattern - use AFFECTS relationship
        if 'affect' in question_lower:
            if 'AFFECTS' in self.schema.relationship_types:
                # BIDIRECTIONAL: -[:AFFECTS]- not -[:AFFECTS]->
                return f'MATCH(n)-[:AFFECTS]-(p{target_clause}) RETURN n'
        
        # Check for specific relationship type match
        if context.relationship_types:
            rel_type = context.relationship_types[0].matched_element
            return f'MATCH(n)-[:{rel_type}]-(p{target_clause}) RETURN n'
        
        # Default: any relationship (bidirectional)
        return f'MATCH(n)-[]-(p{target_clause}) RETURN n'
    
    def _build_aggregation_query(self, context: QueryContext) -> str:
        """Build an aggregation query."""
        question_lower = context.question.lower()
        
        if context.node_labels:
            label = context.primary_node_label
            
            if 'count' in question_lower or 'how many' in question_lower:
                return f'MATCH(n:{label}) RETURN COUNT(n)'
            
            if context.primary_node_name:
                return self._build_neighborhood_query(context)
            
            return f'MATCH(n:{label}) RETURN n'
        
        if context.primary_node_name:
            name = context.primary_node_name
            return f'MATCH(n{{name:"{name}"}}) RETURN n'
        
        return 'MATCH(n) RETURN COUNT(n)'
    
    def _build_path_query(self, context: QueryContext) -> str:
        """Build a path-finding query."""
        
        if len(context.node_names) >= 2:
            name1 = context.node_names[0].matched_element
            name2 = context.node_names[1].matched_element
            return f'MATCH p=shortestPath((a{{name:"{name1}"}})-[*]-(b{{name:"{name2}"}})) RETURN p'
        
        if len(context.node_labels) >= 2:
            label1 = context.node_labels[0].matched_element
            label2 = context.node_labels[1].matched_element
            return f'MATCH p=(a:{label1})-[*]-(b:{label2}) RETURN p LIMIT 10'
        
        return self._build_lookup_query(context)
    
    def _build_property_query(self, context: QueryContext) -> str:
        """Build a property-specific query."""
        question_lower = context.question.lower()
        
        prop = context.properties[0].matched_element if context.properties else None
        
        # Detect "functional group number" pattern -> fno property
        if 'number for' in question_lower or 'functional group number' in question_lower:
            # Check if fno is a valid property in schema
            if 'fno' in self.schema.property_keys:
                prop = 'fno'
        
        # Detect property patterns like "general <property_type> activities"
        # Examples: "general corrective activities", "general inspection activities"
        property_patterns = {
            'corrective activit': 'CorrectiveActivities',
            'inspection activit': 'InspectionActivities',
            'predictive activit': 'PredictiveActivities',
            'preventive activit': 'PreventiveActivities',
            'maintenance image': 'image_url',
            'visual inspection image': 'visualinspection_image_url',
        }
        
        for pattern, property_name in property_patterns.items():
            if pattern in question_lower and property_name in self.schema.property_keys:
                prop = property_name
                break
        
        if context.primary_node_name:
            name = context.primary_node_name
            if prop:
                return f'MATCH(n{{name:"{name}"}}) RETURN n.{prop}'
            return f'MATCH(n{{name:"{name}"}}) RETURN n'
        
        if context.node_labels:
            label = context.primary_node_label
            if prop:
                return f'MATCH(n:{label}) RETURN n.{prop}'
            return f'MATCH(n:{label}) RETURN n'
        
        return 'MATCH(n) RETURN n LIMIT 10'
    
    def _build_filtering_query(self, context: QueryContext) -> str:
        """Build a filtering query."""
        
        if context.node_labels and context.properties:
            label = context.primary_node_label
            prop = context.properties[0].matched_element
            return f'MATCH(n:{label}) WHERE n.{prop} IS NOT NULL RETURN n'
        
        if context.node_labels:
            label = context.primary_node_label
            return f'MATCH(n:{label}) RETURN n'
        
        return 'MATCH(n) WHERE n.name IS NOT NULL RETURN n LIMIT 25'


# ============================================================================
# ADVANCED QUERY BUILDER (Multi-hop patterns)
# ============================================================================

class AdvancedQueryBuilder(QueryBuilder):
    """Extended query builder that handles MULTI-HOP patterns with intermediate nodes.
    
    Key patterns:
    1. (Category)-[:TYPE]-(Instance)-[:AFFECTS]-(Target)
    2. (Category)-[:ACTION]-(Action)-[:FOR]-(Target)
    
    Uses BIDIRECTIONAL matching for all relationships.
    """
    
    def __init__(self, schema_index: SchemaIndex):
        super().__init__(schema_index)
        self._analyze_patterns()
    
    def _analyze_patterns(self):
        """Analyze schema to find category->instance->target patterns."""
        # Category nodes are those with many TYPE or ACTION outgoing relationships
        self.category_labels = self.schema.category_labels
        
        # Map category labels to their instance labels
        self.category_to_instances: Dict[str, Set[str]] = defaultdict(set)
        
        for label in self.category_labels:
            # Get all targets of TYPE relationships
            type_targets = self.schema.outgoing_connections.get(label, {}).get('TYPE', set())
            self.category_to_instances[label].update(type_targets)
            
            # Get all targets of ACTION relationships
            action_targets = self.schema.outgoing_connections.get(label, {}).get('ACTION', set())
            self.category_to_instances[label].update(action_targets)
    
    def build_query(self, context: QueryContext) -> str:
        """Build query with multi-hop pattern detection."""
        
        target_name = context.primary_node_name
        question_lower = context.question.lower()
        
        # If intent is PROPERTY, prioritize property access over multihop
        # This handles cases like "general corrective activities for X" 
        # which should return X.CorrectiveActivities, not traverse relationships
        if context.intent == 'PROPERTY':
            return super().build_query(context)
        
        # Check if this is a multi-hop query pattern
        category_info = self._detect_category(context, question_lower)
        
        if category_info and target_name:
            category_label, category_name, rel_to_instance, rel_to_target = category_info
            return self._build_multihop_query(
                category_label, rel_to_instance, rel_to_target, target_name
            )
        
        # Fall back to base implementation
        return super().build_query(context)
    
    def _detect_category(self, context: QueryContext, question_lower: str) -> Optional[Tuple[str, str, str, str]]:
        """Detect if question involves a category->instance->target pattern.
        
        Returns (category_label, category_name, rel_to_instance, rel_to_target) or None.
        
        Key distinction:
        - "fault events affect X" → multi-hop via FaultEvents category
        - "fault events affecting X" / "different fault events..." → simple neighborhood
        - "actions for systems composed of X" → use CONSISTSOF relationship
        """
        
        # Pattern: "What are different X affecting Y" - use simple NEIGHBORHOOD
        if 'different' in question_lower and 'affecting' in question_lower:
            return None  # Use simple neighborhood pattern
        
        # NEW: Pattern: "actions/things for systems composed of X" -> multi-hop via CONSISTSOF
        if 'composed of' in question_lower or 'consisting of' in question_lower or 'consist of' in question_lower:
            # Find what system/thing is composed of the target
            # Pattern: "action for systems composed of X" -> ACTION-FOR-CONSISTSOF
            # Pattern: "preventive actions for systems composed of Transformer"
            
            if 'action' in question_lower or 'activity' in question_lower or 'thing' in question_lower:
                # This is asking for things related to the target, through intermediate systems
                # We need to NOT use multi-hop in the old way, but detect intermediate entity
                # For now, return None to use standard neighborhood matching
                # The target entity will be in context.primary_node_name
                # This will be handled by the PROPERTY or NEIGHBORHOOD builder
                return None
        
        # Pattern: "fault events affect X" (not "affecting") -> multi-hop via FaultEvents
        if ('fault event' in question_lower or 'faultevent' in question_lower):
            # Only use multi-hop if it's "affect" not "affecting"
            if ' affect ' in question_lower and 'affecting' not in question_lower:
                if 'FaultEvents' in self.schema.node_labels:
                    return ('FaultEvents', 'FaultEvents', 'TYPE', 'AFFECTS')
        
        # Pattern: "preventive actions for X" -> multi-hop via Preventive
        if 'preventive action' in question_lower or ('preventive' in question_lower and 'action' in question_lower):
            if 'Preventive' in self.schema.node_names:
                node = self.schema.get_node_by_name('Preventive')
                if node:
                    return (node.primary_label, 'Preventive', 'ACTION', 'FOR')
        
        # Pattern: "corrective actions for X" -> multi-hop via Corrective
        if 'corrective action' in question_lower or ('corrective' in question_lower and 'action' in question_lower):
            if 'Corrective' in self.schema.node_names:
                node = self.schema.get_node_by_name('Corrective')
                if node:
                    return (node.primary_label, 'Corrective', 'ACTION', 'FOR')
        
        # Pattern: "predictive activities for X" -> multi-hop via Predictive
        if 'predictive activit' in question_lower or ('predictive' in question_lower and 'activit' in question_lower):
            if 'Predictive' in self.schema.node_names:
                node = self.schema.get_node_by_name('Predictive')
                if node:
                    return (node.primary_label, 'Predictive', 'ACTION', 'FOR')
        
        # Check for explicit category node mentions without "different/affecting" pattern
        if 'different' not in question_lower:
            for match in context.node_names:
                name = match.matched_element
                if name in ['Preventive', 'Corrective', 'Predictive']:
                    return (self.schema.get_label_for_node_name(name), name, 'ACTION', 'FOR')
            
            for match in context.node_labels:
                label = match.matched_element
                if label in ['Preventive', 'Corrective']:
                    return (label, label, 'ACTION', 'FOR')
        
        return None
    
    def _build_multihop_query(self, category_label: str, rel_to_instance: str,
                              rel_to_target: str, target_name: str) -> str:
        """Build a multi-hop query with intermediate instance node.
        
        Pattern: MATCH(n:Category)-[:REL1]-(p)-[:REL2]-(q{name:"Target"}) RETURN p
        
        Uses BIDIRECTIONAL matching (no arrows) for all relationships.
        """
        query = f'MATCH(n:{category_label})-[:{rel_to_instance}]-(p)-[:{rel_to_target}]-(q{{name:"{target_name}"}}) RETURN p'
        
        return query


# ============================================================================
# RULE-BASED CYPHER GENERATOR
# ============================================================================

class RelationshipDirectionAnalyzer:
    """Analyzes relationship directions learned from the knowledge graph.
    
    Maintains learned patterns of which entity should be source vs target
    for common relationships like FOR, CONSISTSOF, AFFECTS, etc.
    """
    
    def __init__(self, schema_index: 'SchemaIndex'):
        self.schema = schema_index
        self.direction_patterns = {
            'FOR': {
                'source': ['PreventiveAction', 'CorrectiveAction', 'Activity'],
                'target': ['System', 'Subsystem', 'Component']
            },
            'CONSISTSOF': {
                'source': ['System', 'Subsystem'],
                'target': ['Component', 'SubComponent']
            },
            'AFFECTS': {
                'source': ['Component', 'Failure', 'Condition'],
                'target': ['System', 'Subsystem']
            },
            'CAUSEDBY': {
                'source': ['Failure', 'Issue'],
                'target': ['Component', 'Condition']
            },
            'ASSOCIATEDWITH': {
                'source': ['Item', 'Concept'],
                'target': ['Item', 'Concept']
            }
        }
    
    def get_direction(self, relationship: str, entity1: str, entity2: str) -> tuple:
        """Get correct direction for relationship.
        
        Returns: (source_entity, target_entity)
        """
        rel_upper = relationship.upper().replace(' ', '')
        
        if rel_upper not in self.direction_patterns:
            # Unknown relationship - keep original order
            return entity1, entity2
        
        pattern = self.direction_patterns[rel_upper]
        entity1_in_source = entity1 in pattern.get('source', [])
        entity1_in_target = entity1 in pattern.get('target', [])
        entity2_in_source = entity2 in pattern.get('source', [])
        entity2_in_target = entity2 in pattern.get('target', [])
        
        # If entity1 should be source and entity2 should be target, keep order
        if entity1_in_source and entity2_in_target:
            return entity1, entity2
        
        # If reversed, swap them
        if entity2_in_source and entity1_in_target:
            return entity2, entity1
        
        # If unclear, keep original order
        return entity1, entity2


class CypherGeneratorRuleBased:
    """Rule-based Cypher query generator for NL2Cypher pipeline.
    
    This generator uses pattern matching, entity extraction, and schema-aware
    query construction without relying on LLMs. It integrates with the existing
    pipeline architecture and applies the same guardrails.
    """
    
    # Read-only keywords that are allowed
    ALLOWED_KEYWORDS = {'MATCH', 'WHERE', 'RETURN', 'WITH', 'ORDER', 'BY', 'LIMIT', 'SKIP',
                        'OPTIONAL', 'UNION', 'UNWIND', 'AS', 'DISTINCT', 'COUNT', 'COLLECT',
                        'AND', 'OR', 'NOT', 'IN', 'CONTAINS', 'STARTS', 'ENDS', 'IS', 'NULL'}
    
    # Blocked keywords (write operations)
    BLOCKED_KEYWORDS = {'CREATE', 'MERGE', 'DELETE', 'SET', 'REMOVE', 'DROP', 'DETACH'}
    
    # Blocked CALL procedures
    BLOCKED_CALLS = ['apoc.', 'db.', 'dbms.']
    
    def __init__(self,
                 kg_json_path: str,
                 similarity_threshold: float = 0.70,
                 default_limit: int = 50,
                 enforce_limit: bool = True):
        """Initialize rule-based Cypher generator.
        
        Args:
            kg_json_path: Path to KG JSON file for schema indexing
            similarity_threshold: Threshold for semantic matching (0-1)
            default_limit: Default LIMIT value to enforce
            enforce_limit: Whether to enforce LIMIT clause
        """
        self.default_limit = default_limit
        self.enforce_limit = enforce_limit
        self.similarity_threshold = similarity_threshold
        
        logger.info(f"Loading knowledge graph schema from {kg_json_path}...")
        
        # Load KG JSON
        with open(kg_json_path, 'r', encoding="utf-8-sig") as f:
            kg_json = json.load(f)
        
        # Initialize fast-path generator (no dependencies, handles 80%+ of queries)
        try:
            from .fast_path_generator import FastPathPropertyGenerator
            self.fast_path_gen = FastPathPropertyGenerator(kg_json_path)
            logger.info("Fast-path generator initialized (no NLP needed for common queries)")
        except Exception as e:
            logger.warning(f"Could not initialize fast-path generator: {e}")
            self.fast_path_gen = None
        
        # Initialize NLP models (lazy load - only if fast-path fails)
        logger.info("NLP models will be loaded on demand (lazy loading)")
        self.nlp = None
        self.embedder = None
        
        # Initialize components
        self.schema_index = SchemaIndex(kg_json)
        self.semantic_matcher = SemanticMatcher(
            self.schema_index,
            self.embedder,
            similarity_threshold=similarity_threshold
        )
        self.intent_classifier = IntentClassifier()
        self.query_builder = AdvancedQueryBuilder(self.schema_index)
        self.direction_analyzer = RelationshipDirectionAnalyzer(self.schema_index)
        
        logger.info("Rule-based generator initialized successfully")
        logger.info(f"  - Node labels: {len(self.schema_index.node_labels)}")
        logger.info(f"  - Relationship types: {len(self.schema_index.relationship_types)}")
        logger.info(f"  - Properties: {len(self.schema_index.property_keys)}")
        logger.info(f"  - Node names: {len(self.schema_index.node_names)}")
        logger.info(f"  - Category labels: {self.schema_index.category_labels}")
    
    def set_schema(self, schema: Dict[str, Any]):
        """Set Neo4j schema (compatibility method, not used in rule-based approach).
        
        Args:
            schema: Schema dictionary (ignored in rule-based approach)
        """
        # Rule-based approach uses KG JSON schema, not Neo4j schema
        pass
    
    def _load_nlp_models(self):
        """Lazy load NLP models only when needed."""
        if self.nlp is not None:
            return  # Already loaded
        
        logger.info("Loading NLP models on demand...")
        global spacy
        if spacy is None:
            import spacy as spacy_module
            spacy = spacy_module
        
        self.nlp = spacy.load("en_core_web_sm")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.semantic_matcher.set_embedder(self.embedder)
        logger.info("NLP models loaded successfully")
    
    def generate(self, question: str) -> Dict[str, Any]:
        """Generate Cypher query from natural language question.
        
        Uses fast-path generator first (80%+ of queries), falls back to full NLP pipeline.
        
        Args:
            question: Natural language question
        
        Returns:
            Dictionary with:
                - cypher: Generated Cypher query
                - status: 'OK' | 'ERROR'
                - error_message: Error message if status is ERROR
                - guardrail_violations: List of guardrail violations
                - debug_info: Additional debug information
        """
        result = {
            'cypher': '',
            'status': 'ERROR',
            'error_message': None,
            'guardrail_violations': [],
            'debug_info': {}
        }
        
        try:
            logger.debug(f"Processing question: {question[:100]}...")
            
            # STEP 1: Try fast-path generator first (no NLP dependencies needed)
            if self.fast_path_gen:
                fast_result = self.fast_path_gen.generate(question)
                if fast_result['status'] == 'OK':
                    cypher = fast_result['cypher']
                    logger.debug(f"Fast-path generated: {cypher}")
                    
                    # Still apply guardrails
                    violations = self._check_guardrails(cypher)
                    result['guardrail_violations'] = violations
                    
                    if violations:
                        result['status'] = 'ERROR'
                        result['error_message'] = f"Guardrail violations: {', '.join(violations)}"
                        result['cypher'] = cypher
                        logger.warning(f"Guardrail violations: {violations}")
                        return result
                    
                    # Success!
                    result['cypher'] = cypher
                    result['status'] = 'OK'
                    result['debug_info'] = {'generator': 'fast-path'}
                    return result
                else:
                    logger.debug(f"Fast-path skipped: {fast_result['error']}")
            
            # STEP 2: Fall back to full NLP pipeline for complex queries
            logger.debug("Using full NLP pipeline...")
            
            # Load NLP models if needed
            self._load_nlp_models()
            
            # Step 1: Find schema matches
            matches = self.semantic_matcher.find_matches(question, self.nlp)
            logger.debug(f"Found {len(matches)} schema matches")
            
            # Step 2: Categorize matches
            node_labels = [m for m in matches if m.element_type == 'node_label']
            node_names = [m for m in matches if m.element_type == 'node_name']
            relationship_types = [m for m in matches if m.element_type == 'relationship_type']
            properties = [m for m in matches if m.element_type == 'property']
            
            logger.debug(f"  - Node labels: {[m.matched_element for m in node_labels]}")
            logger.debug(f"  - Node names: {[m.matched_element for m in node_names]}")
            logger.debug(f"  - Relationships: {[m.matched_element for m in relationship_types]}")
            logger.debug(f"  - Properties: {[m.matched_element for m in properties]}")
            
            # Step 3: Classify intent
            intent, is_aggregation = self.intent_classifier.classify(question, matches)
            logger.debug(f"Intent: {intent}, Is aggregation: {is_aggregation}")
            
            # Step 4: Build context
            context = QueryContext(
                question=question,
                node_labels=node_labels,
                node_names=node_names,
                relationship_types=relationship_types,
                properties=properties,
                intent=intent,
                is_aggregation=is_aggregation
            )
            
            # Step 5: Generate Cypher query
            cypher = self.query_builder.build_query(context)
            logger.debug(f"Generated Cypher: {cypher}")
            
            # Step 6: Apply guardrails
            violations = self._check_guardrails(cypher)
            result['guardrail_violations'] = violations
            
            if violations:
                result['status'] = 'ERROR'
                result['error_message'] = f"Guardrail violations: {', '.join(violations)}"
                result['cypher'] = cypher  # Still return the cypher for inspection
                logger.warning(f"Guardrail violations: {violations}")
                return result
            
            # Step 7: Enforce LIMIT if needed
            if self.enforce_limit:
                cypher = self._enforce_limit(cypher)
            
            # Step 8: Populate result
            result['cypher'] = cypher
            result['status'] = 'OK'
            result['debug_info'] = {
                'matches': len(matches),
                'node_labels': [m.matched_element for m in node_labels],
                'node_names': [m.matched_element for m in node_names],
                'relationship_types': [m.matched_element for m in relationship_types],
                'properties': [m.matched_element for m in properties],
                'intent': intent,
                'is_aggregation': is_aggregation
            }
            
        except Exception as e:
            result['status'] = 'ERROR'
            result['error_message'] = str(e)
            logger.error(f"Error generating Cypher: {e}", exc_info=True)
        
        return result
    
    def _check_guardrails(self, cypher: str) -> list:
        """Check Cypher query against guardrails.
        
        Args:
            cypher: Cypher query
        
        Returns:
            List of violations (empty if no violations)
        """
        violations = []
        
        if not cypher:
            return violations
        
        cypher_upper = cypher.upper()
        
        # Check for blocked keywords
        for keyword in self.BLOCKED_KEYWORDS:
            if re.search(r'\b' + keyword + r'\b', cypher_upper):
                violations.append(f"Blocked keyword: {keyword}")
        
        # Check for blocked CALL procedures
        for blocked_call in self.BLOCKED_CALLS:
            if blocked_call.upper() in cypher_upper:
                violations.append(f"Blocked CALL procedure: {blocked_call}")
        
        # Check for LOAD CSV
        if 'LOAD CSV' in cypher_upper:
            violations.append("Blocked operation: LOAD CSV")
        
        # Check for unrestricted cartesian products (heuristic)
        match_count = len(re.findall(r'\bMATCH\b', cypher_upper))
        where_count = len(re.findall(r'\bWHERE\b', cypher_upper))
        
        if match_count > 1 and where_count == 0:
            violations.append("Potential unrestricted cartesian product (multiple MATCH without WHERE)")
        
        return violations
    
    def _enforce_limit(self, cypher: str) -> str:
        """Enforce LIMIT clause in Cypher query.
        
        Args:
            cypher: Cypher query
        
        Returns:
            Cypher query with LIMIT enforced
        """
        cypher_upper = cypher.upper()
        
        # Check if LIMIT already exists
        if 'LIMIT' in cypher_upper:
            return cypher
        
        # Don't add LIMIT for COUNT queries
        if 'COUNT(' in cypher_upper:
            return cypher
        
        # Add LIMIT at the end
        cypher = cypher.strip().rstrip(';')
        cypher = f"{cypher} LIMIT {self.default_limit}"
        
        return cypher
