"""
Vector RAG Corpus Builder for Wind Turbine Maintenance QA - Three-Tier Architecture

This module processes source documents into a three-tier chunked corpus:

TIER 1 - Structured Entity Chunks (from KG):
  Features, Alarms, FaultEvents, MaintenanceActions with relationship-enriched context

TIER 2 - Procedural Manual Chunks (from manual):
  Smaller chunks (300 tokens) with section-type metadata and query-type annotations

TIER 3 - Cross-Reference Chunks:
  Links between KG entities and manual sections for multi-hop retrieval

Output: chunks_v2.jsonl with tier/entity_type/source/query_types metadata.
"""

import json
import re
import csv
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Generator, Set, Tuple
from dataclasses import dataclass, field, asdict
import tiktoken

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chunk dataclass (v2 schema)
# ---------------------------------------------------------------------------

@dataclass
class ChunkV2:
    """Represents a text chunk with tiered metadata for vector indexing."""
    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
        }


# Keep original Chunk for backward compatibility with build_corpus()
@dataclass
class Chunk:
    """Represents a text chunk with metadata for vector indexing."""
    chunk_id: str
    text: str
    source: str  # 'manual', 'scada', 'kg'
    type: str  # 'section', 'feature', 'alarm', 'action'
    section: Optional[str] = None
    page_estimate: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {k: v for k, v in asdict(self).items() if v is not None}


# ---------------------------------------------------------------------------
# Token counter
# ---------------------------------------------------------------------------

class TokenCounter:
    """Utility class for counting tokens using tiktoken."""

    def __init__(self, model: str = "text-embedding-3-small"):
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        tokens = self.encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self.encoding.decode(tokens[:max_tokens])


# ---------------------------------------------------------------------------
# KG Graph helpers
# ---------------------------------------------------------------------------

class KGGraph:
    """
    In-memory graph index built from CompleteKG_XAI4Wind_v1.json.
    Provides fast lookups by node id and label, plus edge traversal.
    """

    def __init__(self, kg_data: List[Dict[str, Any]]):
        self.nodes: Dict[str, Dict[str, Any]] = {}       # id -> node
        self.edges: List[Dict[str, Any]] = []
        # adjacency: node_id -> list of (edge_label, neighbor_id, direction)
        self.outgoing: Dict[str, List[Tuple[str, str]]] = {}  # start_id -> [(label, end_id)]
        self.incoming: Dict[str, List[Tuple[str, str]]] = {}  # end_id -> [(label, start_id)]
        # label-based indexes
        self.nodes_by_label_prefix: Dict[str, List[Dict[str, Any]]] = {}

        for item in kg_data:
            if item.get("type") == "node":
                nid = item["id"]
                self.nodes[nid] = item
                for lbl in item.get("labels", []):
                    # Index by exact label and by prefix (e.g. "FaultEvent" matches "FaultEvent1")
                    self.nodes_by_label_prefix.setdefault(lbl, []).append(item)
            elif item.get("type") == "relationship":
                self.edges.append(item)
                start_id = item["start"]["id"]
                end_id = item["end"]["id"]
                label = item.get("label", "")
                self.outgoing.setdefault(start_id, []).append((label, end_id))
                self.incoming.setdefault(end_id, []).append((label, start_id))

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.nodes.get(node_id)

    def get_node_name(self, node_id: str) -> str:
        node = self.nodes.get(node_id)
        if not node:
            return f"Unknown({node_id})"
        props = node.get("properties", {})
        return props.get("name", props.get("details", node["labels"][0] if node.get("labels") else f"Node({node_id})"))

    def get_node_label(self, node_id: str) -> str:
        node = self.nodes.get(node_id)
        if not node:
            return "Unknown"
        return node.get("labels", ["Unknown"])[0]

    def neighbors_out(self, node_id: str, edge_label: Optional[str] = None) -> List[Tuple[str, str]]:
        """Return [(edge_label, end_node_id)] for outgoing edges from node_id."""
        edges = self.outgoing.get(node_id, [])
        if edge_label:
            return [(lbl, nid) for lbl, nid in edges if lbl == edge_label]
        return edges

    def neighbors_in(self, node_id: str, edge_label: Optional[str] = None) -> List[Tuple[str, str]]:
        """Return [(edge_label, start_node_id)] for incoming edges to node_id."""
        edges = self.incoming.get(node_id, [])
        if edge_label:
            return [(lbl, nid) for lbl, nid in edges if lbl == edge_label]
        return edges

    def find_nodes_by_label_prefix(self, prefix: str) -> List[Dict[str, Any]]:
        """Find all nodes whose primary label starts with prefix."""
        results = []
        for lbl, nodes in self.nodes_by_label_prefix.items():
            if lbl.startswith(prefix):
                results.extend(nodes)
        return results

    def find_nodes_with_property(self, prop_name: str) -> List[Dict[str, Any]]:
        """Find all nodes that have a given property key."""
        return [n for n in self.nodes.values() if prop_name in n.get("properties", {})]


# ---------------------------------------------------------------------------
# System inference from feature names
# ---------------------------------------------------------------------------

SYSTEM_MAP = [
    (r'(?i)pitch|ptch', 'Pitch System'),
    (r'(?i)gbox|gearbox', 'Gearbox'),
    (r'(?i)genbearing|generator|gen(?=bearing|speed|winding|fan|slip)', 'Generator'),
    (r'(?i)mainbearing|mainshaft', 'Main Shaft / Main Bearing'),
    (r'(?i)yaw', 'Yaw System'),
    (r'(?i)nacelle|nac(?=temp|_)', 'Nacelle'),
    (r'(?i)ambient|amb(?=temp|_)', 'Ambient Environment'),
    (r'(?i)windspeed|wind(?=speed|dir)', 'Wind Measurement'),
    (r'(?i)rotorspeed|rotor(?=speed|rpm)', 'Rotor'),
    (r'(?i)hub', 'Hub'),
    (r'(?i)grid|freq', 'Grid / Electrical'),
    (r'(?i)transformer|trafo', 'Transformer'),
    (r'(?i)converter', 'Converter'),
    (r'(?i)power|kw|kvar', 'Power Output'),
    (r'(?i)hydraulic|hyd', 'Hydraulic System'),
    (r'(?i)brake', 'Brake System'),
    (r'(?i)tower', 'Tower'),
    (r'(?i)blade', 'Blades'),
]


def infer_system(name: str) -> str:
    """Infer the wind turbine subsystem from a feature/component name."""
    for pattern, system in SYSTEM_MAP:
        if re.search(pattern, name):
            return system
    return "General"


# ---------------------------------------------------------------------------
# Section-type classification for manual chunks
# ---------------------------------------------------------------------------

SECTION_TYPE_PATTERNS = [
    (r'(?i)prevent', 'preventive_maintenance'),
    (r'(?i)correct', 'corrective_maintenance'),
    (r'(?i)predict', 'predictive_maintenance'),
    (r'(?i)troubleshoot|diagnos|fault.?find', 'troubleshooting'),
    (r'(?i)safety|hazard|risk|ppe|lockout|tagout', 'safety'),
    (r'(?i)commission|install|start.?up|handover', 'commissioning'),
    (r'(?i)inspect|check|visual|audit', 'inspection'),
    (r'(?i)lubricat|oil|grease', 'lubrication'),
    (r'(?i)electric|wiring|circuit|voltage|current', 'electrical'),
    (r'(?i)hydraulic|pressure|pump|valve', 'hydraulic'),
    (r'(?i)gearbox|gear|bearing|shaft', 'mechanical'),
    (r'(?i)pitch|blade|rotor', 'pitch_and_rotor'),
    (r'(?i)yaw|nacelle|tower', 'structural'),
    (r'(?i)converter|inverter|transformer|grid', 'power_electronics'),
    (r'(?i)scada|sensor|monitor|alarm', 'monitoring'),
]


def classify_section_type(title: str, content: str = "") -> str:
    """Classify a manual section into a maintenance category."""
    combined = f"{title} {content[:500]}"
    for pattern, section_type in SECTION_TYPE_PATTERNS:
        if re.search(pattern, combined):
            return section_type
    return "general"


def infer_query_types(section_type: str) -> List[str]:
    """Infer likely query types for a given section type."""
    mapping = {
        'preventive_maintenance': ['how_to', 'procedure', 'inspection', 'schedule'],
        'corrective_maintenance': ['how_to', 'procedure', 'troubleshooting', 'repair'],
        'predictive_maintenance': ['how_to', 'procedure', 'inspection', 'monitoring'],
        'troubleshooting': ['troubleshooting', 'diagnosis', 'root_cause', 'procedure'],
        'safety': ['safety', 'procedure', 'regulation', 'ppe'],
        'commissioning': ['procedure', 'installation', 'startup'],
        'inspection': ['inspection', 'how_to', 'checklist'],
        'lubrication': ['procedure', 'how_to', 'specification'],
        'electrical': ['procedure', 'troubleshooting', 'specification'],
        'hydraulic': ['procedure', 'troubleshooting', 'specification'],
        'mechanical': ['procedure', 'troubleshooting', 'specification'],
        'pitch_and_rotor': ['procedure', 'troubleshooting', 'safety'],
        'structural': ['procedure', 'inspection', 'safety'],
        'power_electronics': ['procedure', 'troubleshooting', 'specification'],
        'monitoring': ['monitoring', 'alarm', 'scada_info'],
        'general': ['how_to', 'procedure'],
    }
    return mapping.get(section_type, ['how_to', 'procedure'])


# ---------------------------------------------------------------------------
# TIER 1: Structured Entity Chunks from KG
# ---------------------------------------------------------------------------

class Tier1Builder:
    """Builds structured entity chunks from the knowledge graph."""

    def __init__(self, graph: KGGraph):
        self.graph = graph

    def build_feature_chunks(self) -> List[ChunkV2]:
        """Create one chunk per Feature node with system inference."""
        chunks = []
        # Get Feature nodes that have feature_no (actual SCADA features, not the container node)
        feature_nodes = [
            n for n in self.graph.find_nodes_by_label_prefix("Feature")
            if "feature_no" in n.get("properties", {})
        ]
        feature_nodes.sort(key=lambda n: n["properties"].get("feature_no", 0))

        for node in feature_nodes:
            props = node["properties"]
            name = props.get("name", "Unknown")
            description = props.get("description", "No description available")
            unit = props.get("unit", "unitless")
            feature_no = props.get("feature_no", 0)
            system = infer_system(name)

            text = (
                f"SCADA Feature: {name}\n"
                f"Description: {description}\n"
                f"Unit: {unit}\n"
                f"System: {system}\n"
                f"Query this for: feature name, unit, description, SCADA sensor info"
            )

            chunks.append(ChunkV2(
                chunk_id=f"tier1_feature_{feature_no:03d}",
                text=text,
                metadata={
                    "tier": 1,
                    "entity_type": "Feature",
                    "source": "kg",
                    "query_types": ["feature_lookup", "unit_query", "scada_info"],
                    "system": system,
                    "feature_name": name,
                    "kg_node_id": node["id"],
                }
            ))

        logger.info(f"Tier 1: Created {len(chunks)} Feature chunks")
        return chunks

    def build_alarm_chunks(self) -> List[ChunkV2]:
        """Create one chunk per Alarm-category node (nodes with fno property)."""
        chunks = []
        alarm_nodes = self.graph.find_nodes_with_property("fno")
        alarm_nodes.sort(key=lambda n: n["properties"].get("fno", 0))

        for i, node in enumerate(alarm_nodes):
            props = node["properties"]
            alarm_no = props.get("fno", i)
            name = props.get("name", node["labels"][0])
            label = node["labels"][0]

            # Find related components via RELATESTO edges
            related_components = []
            for edge_label, neighbor_id in self.graph.neighbors_out(node["id"]):
                if edge_label == "RELATESTO":
                    related_components.append(self.graph.get_node_name(neighbor_id))
            for edge_label, neighbor_id in self.graph.neighbors_in(node["id"]):
                if edge_label == "RELATESTO":
                    related_components.append(self.graph.get_node_name(neighbor_id))

            components_str = ", ".join(related_components) if related_components else "Not specified"

            text = (
                f"Alarm {alarm_no}: {name}\n"
                f"Category: {label}\n"
                f"Related Components: {components_str}\n"
                f"Query this for: alarm description, affected systems"
            )

            chunks.append(ChunkV2(
                chunk_id=f"tier1_alarm_{alarm_no:03d}",
                text=text,
                metadata={
                    "tier": 1,
                    "entity_type": "Alarm",
                    "source": "kg",
                    "query_types": ["alarm_lookup", "alarm_description", "affected_systems"],
                    "alarm_no": alarm_no,
                    "alarm_name": name,
                    "kg_node_id": node["id"],
                }
            ))

        logger.info(f"Tier 1: Created {len(chunks)} Alarm chunks")
        return chunks

    def build_fault_event_chunks(self) -> List[ChunkV2]:
        """Create one chunk per FaultEvent node with related entities."""
        chunks = []
        fault_nodes = self.graph.find_nodes_by_label_prefix("FaultEvent")
        # Exclude the container "FaultEvents" node
        fault_nodes = [n for n in fault_nodes if n["labels"][0] != "FaultEvents"]

        for node in fault_nodes:
            props = node.get("properties", {})
            label = node["labels"][0]
            details = props.get("details", label)
            node_id = node["id"]

            # Extract fault number from label (e.g. "FaultEvent4" -> 4)
            fault_num_match = re.search(r'(\d+)$', label)
            fault_num = int(fault_num_match.group(1)) if fault_num_match else 0

            # Find related SCADA features
            related_features = []
            related_alarms = []
            related_components = []
            maintenance_actions = []

            # Check outgoing edges
            for edge_label, neighbor_id in self.graph.neighbors_out(node_id):
                neighbor_label = self.graph.get_node_label(neighbor_id)
                neighbor_name = self.graph.get_node_name(neighbor_id)
                if "Feature" in neighbor_label:
                    related_features.append(neighbor_name)
                elif "Alarm" in neighbor_label or (self.graph.get_node(neighbor_id) and "fno" in (self.graph.get_node(neighbor_id) or {}).get("properties", {})):
                    related_alarms.append(neighbor_name)
                elif neighbor_label.startswith("CorrAct") or neighbor_label.startswith("PrevAct") or neighbor_label.startswith("PredAct"):
                    n = self.graph.get_node(neighbor_id)
                    acts = n["properties"].get("activities", []) if n else []
                    act_type = "Corrective" if "Corr" in neighbor_label else ("Preventive" if "Prev" in neighbor_label else "Predictive")
                    maintenance_actions.append((act_type, acts))
                elif edge_label == "AFFECTS":
                    related_components.append(neighbor_name)

            # Check incoming edges
            for edge_label, neighbor_id in self.graph.neighbors_in(node_id):
                neighbor_label = self.graph.get_node_label(neighbor_id)
                neighbor_name = self.graph.get_node_name(neighbor_id)
                if "Feature" in neighbor_label:
                    related_features.append(neighbor_name)
                elif "fno" in (self.graph.get_node(neighbor_id) or {}).get("properties", {}):
                    related_alarms.append(neighbor_name)
                elif neighbor_label.startswith("CorrAct") or neighbor_label.startswith("PrevAct") or neighbor_label.startswith("PredAct"):
                    n = self.graph.get_node(neighbor_id)
                    acts = n["properties"].get("activities", []) if n else []
                    act_type = "Corrective" if "Corr" in neighbor_label else ("Preventive" if "Prev" in neighbor_label else "Predictive")
                    maintenance_actions.append((act_type, acts))
                elif edge_label == "AFFECTS":
                    related_components.append(neighbor_name)

            # Also find CorrAct/PrevAct with matching number via adjacency
            # CorrAct nodes often share the same numeric suffix as their FaultEvent
            for prefix in ["CorrAct", "PrevAct", "PredAct"]:
                candidate_label = f"{prefix}{fault_num}"
                candidate_nodes = self.graph.nodes_by_label_prefix.get(candidate_label, [])
                for cand in candidate_nodes:
                    if cand["id"] != node_id:
                        acts = cand["properties"].get("activities", [])
                        if acts:
                            act_type = "Corrective" if "Corr" in prefix else ("Preventive" if "Prev" in prefix else "Predictive")
                            if (act_type, acts) not in maintenance_actions:
                                maintenance_actions.append((act_type, acts))

            features_str = ", ".join(related_features) if related_features else "None identified"
            alarms_str = ", ".join(related_alarms) if related_alarms else "None identified"

            actions_parts = []
            for act_type, acts in maintenance_actions:
                if acts:
                    act_lines = "\n".join([f"  {j+1}. {a.strip()}" for j, a in enumerate(acts[:5])])
                    actions_parts.append(f"{act_type}:\n{act_lines}")
            actions_str = "\n".join(actions_parts) if actions_parts else "None identified"

            text = (
                f"Fault Event: {details}\n"
                f"Related SCADA Features: {features_str}\n"
                f"Related Alarms: {alarms_str}\n"
                f"Maintenance Actions:\n{actions_str}\n"
                f"Query this for: fault description, root causes, corrective actions"
            )

            chunks.append(ChunkV2(
                chunk_id=f"tier1_fault_{fault_num:03d}",
                text=text,
                metadata={
                    "tier": 1,
                    "entity_type": "FaultEvent",
                    "source": "kg",
                    "query_types": ["fault_lookup", "root_cause", "corrective_action", "diagnosis"],
                    "fault_details": details,
                    "kg_node_id": node_id,
                }
            ))

        logger.info(f"Tier 1: Created {len(chunks)} FaultEvent chunks")
        return chunks

    def build_maintenance_action_chunks(self) -> List[ChunkV2]:
        """Create chunks for CorrAct, PrevAct, PredAct nodes."""
        chunks = []

        for prefix, act_type_label, entity_subtype in [
            ("CorrAct", "Corrective", "CorrAct"),
            ("PrevAct", "Preventive", "PrevAct"),
            ("PredAct", "Predictive", "PredAct"),
        ]:
            action_nodes = self.graph.find_nodes_by_label_prefix(prefix)

            for node in action_nodes:
                props = node.get("properties", {})
                label = node["labels"][0]
                node_id = node["id"]

                activities = props.get("activities", [])
                details = props.get("details", "")
                periodicity = props.get("gen_periodicity", "")

                # Find what this action is FOR / relates to
                related_entities = []
                for edge_label, neighbor_id in self.graph.neighbors_out(node_id):
                    if edge_label == "FOR":
                        related_entities.append(self.graph.get_node_name(neighbor_id))
                for edge_label, neighbor_id in self.graph.neighbors_in(node_id):
                    if edge_label in ("FOR", "RELATESTO", "ACTION"):
                        related_entities.append(self.graph.get_node_name(neighbor_id))

                # Also try to find the related FaultEvent by matching number
                num_match = re.search(r'(\d+)$', label)
                act_num = int(num_match.group(1)) if num_match else 0

                if prefix == "CorrAct":
                    fault_label = f"FaultEvent{act_num}"
                    fault_nodes = self.graph.nodes_by_label_prefix.get(fault_label, [])
                    for fn in fault_nodes:
                        fault_details = fn.get("properties", {}).get("details", "")
                        if fault_details:
                            related_entities.append(f"Fault: {fault_details}")

                context = details if details else (", ".join(related_entities[:3]) if related_entities else label)

                if activities:
                    act_lines = "\n".join([f"  {j+1}. {a.strip()}" for j, a in enumerate(activities)])
                else:
                    act_lines = "  (No detailed activities listed)"

                text_parts = [f"{act_type_label} Maintenance Actions for {context}:"]
                if periodicity:
                    text_parts.append(f"Periodicity: {periodicity}")
                text_parts.append(act_lines)
                text_parts.append(
                    f"Query this for: maintenance procedures, {act_type_label.lower()} actions, "
                    f"{'preventive tasks' if prefix == 'PrevAct' else 'corrective actions' if prefix == 'CorrAct' else 'predictive inspections'}"
                )

                text = "\n".join(text_parts)

                query_types = ["maintenance_procedure"]
                if prefix == "CorrAct":
                    query_types.extend(["corrective_action", "repair"])
                elif prefix == "PrevAct":
                    query_types.extend(["preventive_task", "inspection", "schedule"])
                else:
                    query_types.extend(["predictive_inspection", "condition_monitoring"])

                chunks.append(ChunkV2(
                    chunk_id=f"tier1_{prefix.lower()}_{act_num:03d}",
                    text=text,
                    metadata={
                        "tier": 1,
                        "entity_type": "MaintenanceAction",
                        "source": "kg",
                        "query_types": query_types,
                        "action_type": act_type_label.lower(),
                        "kg_node_id": node_id,
                    }
                ))

        logger.info(f"Tier 1: Created {len(chunks)} MaintenanceAction chunks")
        return chunks

    def build_all(self) -> List[ChunkV2]:
        """Build all Tier 1 chunks."""
        all_chunks = []
        all_chunks.extend(self.build_feature_chunks())
        all_chunks.extend(self.build_alarm_chunks())
        all_chunks.extend(self.build_fault_event_chunks())
        all_chunks.extend(self.build_maintenance_action_chunks())
        logger.info(f"Tier 1 total: {len(all_chunks)} chunks")
        return all_chunks


# ---------------------------------------------------------------------------
# TIER 2: Procedural Manual Chunks (refined from original ManualChunker)
# ---------------------------------------------------------------------------

class ManualChunker:
    """
    Chunks the maintenance manual based on section headers.
    Tier 2 version: smaller chunks (300 tokens), more overlap (100 tokens),
    with section_type and query_types metadata.
    """

    SECTION_PATTERNS = [
        (r'^PATH\s*#?\d+\.?\s*[A-Z].*$', 'path'),
        (r'^\d+\.\d+\.\d+\.?\s+.+$', 'lesson'),
        (r'^\d+\.\d+\.?\s+.+$', 'subsection'),
        (r'^\d+\.?\s+[A-Z].+$', 'section'),
    ]

    def __init__(
        self,
        chunk_size: int = 300,
        chunk_overlap: int = 100,
        min_chunk_size: int = 50
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.token_counter = TokenCounter()

    def _is_section_header(self, line: str) -> Optional[str]:
        line = line.strip()
        if not line:
            return None
        for pattern, section_type in self.SECTION_PATTERNS:
            if re.match(pattern, line, re.IGNORECASE):
                return section_type
        return None

    def _estimate_page(self, line_number: int, lines_per_page: int = 50) -> int:
        return (line_number // lines_per_page) + 1

    def _split_into_sections(self, text: str) -> List[Dict[str, Any]]:
        lines = text.split('\n')
        sections = []
        current_section = {
            'title': 'Introduction',
            'type': 'section',
            'content': [],
            'start_line': 0
        }

        for i, line in enumerate(lines):
            section_type = self._is_section_header(line)
            if section_type:
                if current_section['content']:
                    current_section['content'] = '\n'.join(current_section['content'])
                    sections.append(current_section)
                current_section = {
                    'title': line.strip(),
                    'type': section_type,
                    'content': [],
                    'start_line': i
                }
            else:
                current_section['content'].append(line)

        if current_section['content']:
            current_section['content'] = '\n'.join(current_section['content'])
            sections.append(current_section)

        return sections

    def _chunk_section_v2(
        self,
        section: Dict[str, Any],
        chunk_id_prefix: str
    ) -> Generator[ChunkV2, None, None]:
        """Chunk a section into Tier 2 ChunkV2 objects."""
        text = section['content']
        title = section['title']
        section_type_label = section['type']
        start_line = section['start_line']

        classified_type = classify_section_type(title, text)
        query_types = infer_query_types(classified_type)

        token_count = self.token_counter.count_tokens(text)
        if token_count < self.min_chunk_size:
            if token_count > 10:
                yield ChunkV2(
                    chunk_id=f"{chunk_id_prefix}_0",
                    text=f"Section: {title}\n\n{text}",
                    metadata={
                        "tier": 2,
                        "entity_type": "Manual",
                        "source": "manual",
                        "query_types": query_types,
                        "section_type": classified_type,
                        "section_title": title,
                        "page_estimate": self._estimate_page(start_line),
                    }
                )
            return

        paragraphs = re.split(r'\n\s*\n', text)
        current_chunk_text = []
        current_tokens = 0
        chunk_index = 0

        def _emit_chunk(parts: List[str], joiner: str = '\n\n') -> ChunkV2:
            nonlocal chunk_index
            chunk_text = f"Section: {title}\n\n" + joiner.join(parts)
            c = ChunkV2(
                chunk_id=f"{chunk_id_prefix}_{chunk_index}",
                text=chunk_text,
                metadata={
                    "tier": 2,
                    "entity_type": "Manual",
                    "source": "manual",
                    "query_types": query_types,
                    "section_type": classified_type,
                    "section_title": title,
                    "page_estimate": self._estimate_page(start_line + chunk_index * 8),
                }
            )
            chunk_index += 1
            return c

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_tokens = self.token_counter.count_tokens(para)

            if para_tokens > self.chunk_size:
                if current_chunk_text:
                    yield _emit_chunk(current_chunk_text)
                    current_chunk_text = []
                    current_tokens = 0

                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sent in sentences:
                    sent_tokens = self.token_counter.count_tokens(sent)
                    if current_tokens + sent_tokens > self.chunk_size and current_chunk_text:
                        yield _emit_chunk(current_chunk_text, ' ')
                        overlap_text = ' '.join(current_chunk_text[-2:]) if len(current_chunk_text) > 1 else ''
                        current_chunk_text = [overlap_text] if overlap_text else []
                        current_tokens = self.token_counter.count_tokens(overlap_text)
                    current_chunk_text.append(sent)
                    current_tokens += sent_tokens

            elif current_tokens + para_tokens > self.chunk_size and current_chunk_text:
                yield _emit_chunk(current_chunk_text)
                overlap_para = current_chunk_text[-1] if current_chunk_text else ''
                current_chunk_text = [overlap_para, para] if overlap_para else [para]
                current_tokens = self.token_counter.count_tokens('\n\n'.join(current_chunk_text))
            else:
                current_chunk_text.append(para)
                current_tokens += para_tokens

        if current_chunk_text:
            chunk_text = f"Section: {title}\n\n" + '\n\n'.join(current_chunk_text)
            if self.token_counter.count_tokens(chunk_text) >= self.min_chunk_size:
                yield _emit_chunk(current_chunk_text)

    def chunk_manual_v2(self, manual_path: Path) -> List[ChunkV2]:
        """Process the manual and return Tier 2 chunks."""
        logger.info(f"Tier 2: Processing manual: {manual_path}")

        with open(manual_path, 'r', encoding='utf-8') as f:
            text = f.read()

        sections = self._split_into_sections(text)
        logger.info(f"Tier 2: Found {len(sections)} sections in manual")

        chunks = []
        for i, section in enumerate(sections):
            chunk_id_prefix = f"tier2_manual_{i:04d}"
            for chunk in self._chunk_section_v2(section, chunk_id_prefix):
                chunks.append(chunk)

        logger.info(f"Tier 2 total: {len(chunks)} manual chunks")
        return chunks

    # Keep backward-compatible method for build_corpus()
    def chunk_manual(self, manual_path: Path) -> Generator[Chunk, None, None]:
        logger.info(f"Processing maintenance manual: {manual_path}")
        with open(manual_path, 'r', encoding='utf-8') as f:
            text = f.read()

        sections = self._split_into_sections(text)
        logger.info(f"Found {len(sections)} sections in manual")
        for i, section in enumerate(sections):
            chunk_id_prefix = f"manual_{i:04d}"
            yield from self._chunk_section(section, chunk_id_prefix)

    def _chunk_section(
        self,
        section: Dict[str, Any],
        chunk_id_prefix: str
    ) -> Generator[Chunk, None, None]:
        text = section['content']
        title = section['title']
        section_type = section['type']
        start_line = section['start_line']

        token_count = self.token_counter.count_tokens(text)
        if token_count < self.min_chunk_size:
            if token_count > 10:
                yield Chunk(
                    chunk_id=f"{chunk_id_prefix}_0",
                    text=f"Section: {title}\n\n{text}",
                    source='manual',
                    type=section_type,
                    section=title,
                    page_estimate=self._estimate_page(start_line)
                )
            return

        paragraphs = re.split(r'\n\s*\n', text)
        current_chunk_text = []
        current_tokens = 0
        chunk_index = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para_tokens = self.token_counter.count_tokens(para)

            if para_tokens > self.chunk_size:
                if current_chunk_text:
                    chunk_text = f"Section: {title}\n\n" + '\n\n'.join(current_chunk_text)
                    yield Chunk(
                        chunk_id=f"{chunk_id_prefix}_{chunk_index}",
                        text=chunk_text, source='manual', type=section_type,
                        section=title,
                        page_estimate=self._estimate_page(start_line + chunk_index * 10)
                    )
                    chunk_index += 1
                    current_chunk_text = []
                    current_tokens = 0

                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sent in sentences:
                    sent_tokens = self.token_counter.count_tokens(sent)
                    if current_tokens + sent_tokens > self.chunk_size and current_chunk_text:
                        chunk_text = f"Section: {title}\n\n" + ' '.join(current_chunk_text)
                        yield Chunk(
                            chunk_id=f"{chunk_id_prefix}_{chunk_index}",
                            text=chunk_text, source='manual', type=section_type,
                            section=title,
                            page_estimate=self._estimate_page(start_line + chunk_index * 10)
                        )
                        chunk_index += 1
                        overlap_text = ' '.join(current_chunk_text[-2:]) if len(current_chunk_text) > 1 else ''
                        current_chunk_text = [overlap_text] if overlap_text else []
                        current_tokens = self.token_counter.count_tokens(overlap_text)
                    current_chunk_text.append(sent)
                    current_tokens += sent_tokens

            elif current_tokens + para_tokens > self.chunk_size and current_chunk_text:
                chunk_text = f"Section: {title}\n\n" + '\n\n'.join(current_chunk_text)
                yield Chunk(
                    chunk_id=f"{chunk_id_prefix}_{chunk_index}",
                    text=chunk_text, source='manual', type=section_type,
                    section=title,
                    page_estimate=self._estimate_page(start_line + chunk_index * 10)
                )
                chunk_index += 1
                overlap_para = current_chunk_text[-1] if current_chunk_text else ''
                current_chunk_text = [overlap_para, para] if overlap_para else [para]
                current_tokens = self.token_counter.count_tokens('\n\n'.join(current_chunk_text))
            else:
                current_chunk_text.append(para)
                current_tokens += para_tokens

        if current_chunk_text:
            chunk_text = f"Section: {title}\n\n" + '\n\n'.join(current_chunk_text)
            if self.token_counter.count_tokens(chunk_text) >= self.min_chunk_size:
                yield Chunk(
                    chunk_id=f"{chunk_id_prefix}_{chunk_index}",
                    text=chunk_text, source='manual', type=section_type,
                    section=title,
                    page_estimate=self._estimate_page(start_line + chunk_index * 10)
                )


# ---------------------------------------------------------------------------
# TIER 3: Cross-Reference Chunks
# ---------------------------------------------------------------------------

class Tier3Builder:
    """Builds cross-reference chunks linking KG entities to manual sections."""

    def __init__(self, graph: KGGraph, manual_chunks: List[ChunkV2]):
        self.graph = graph
        self.manual_chunks = manual_chunks
        # Build a simple text search index over manual chunks
        self._manual_index: Dict[str, List[str]] = {}  # lowercase word -> [chunk_ids]
        for chunk in manual_chunks:
            words = set(re.findall(r'[a-zA-Z]{3,}', chunk.text.lower()))
            for w in words:
                self._manual_index.setdefault(w, []).append(chunk.chunk_id)

    def _find_relevant_manual_chunks(self, search_terms: List[str], max_results: int = 3) -> List[str]:
        """Find manual chunk IDs that mention the given search terms."""
        chunk_scores: Dict[str, int] = {}
        for term in search_terms:
            term_lower = term.lower()
            # Try exact word match
            for word in re.findall(r'[a-zA-Z]{3,}', term_lower):
                for cid in self._manual_index.get(word, []):
                    chunk_scores[cid] = chunk_scores.get(cid, 0) + 1

        # Sort by score (number of matching terms)
        ranked = sorted(chunk_scores.items(), key=lambda x: -x[1])
        return [cid for cid, score in ranked[:max_results] if score >= 2]

    def _get_chunk_title(self, chunk_id: str) -> str:
        """Get the section title from a manual chunk."""
        for chunk in self.manual_chunks:
            if chunk.chunk_id == chunk_id:
                return chunk.metadata.get("section_title", "Unknown section")
        return "Unknown section"

    def build_cross_ref_chunks(self) -> List[ChunkV2]:
        """Build cross-reference chunks for each FaultEvent."""
        chunks = []
        fault_nodes = self.graph.find_nodes_by_label_prefix("FaultEvent")
        fault_nodes = [n for n in fault_nodes if n["labels"][0] != "FaultEvents"]

        for node in fault_nodes:
            props = node.get("properties", {})
            label = node["labels"][0]
            details = props.get("details", label)
            node_id = node["id"]

            fault_num_match = re.search(r'(\d+)$', label)
            fault_num = int(fault_num_match.group(1)) if fault_num_match else 0

            # Traverse: FaultEvent -> RELATESTO/AFFECTS -> Feature (SCADA)
            related_features = []
            for edge_label, neighbor_id in self.graph.neighbors_out(node_id):
                neighbor_lbl = self.graph.get_node_label(neighbor_id)
                if "Feature" in neighbor_lbl:
                    related_features.append(self.graph.get_node_name(neighbor_id))
            for edge_label, neighbor_id in self.graph.neighbors_in(node_id):
                neighbor_lbl = self.graph.get_node_label(neighbor_id)
                if "Feature" in neighbor_lbl:
                    related_features.append(self.graph.get_node_name(neighbor_id))

            # Traverse: FaultEvent -> Alarm categories
            related_alarms = []
            for edge_label, neighbor_id in self.graph.neighbors_out(node_id):
                n = self.graph.get_node(neighbor_id)
                if n and "fno" in n.get("properties", {}):
                    related_alarms.append(self.graph.get_node_name(neighbor_id))
            for edge_label, neighbor_id in self.graph.neighbors_in(node_id):
                n = self.graph.get_node(neighbor_id)
                if n and "fno" in n.get("properties", {}):
                    related_alarms.append(self.graph.get_node_name(neighbor_id))

            # Traverse: FaultEvent -> CorrAct/PrevAct
            action_refs = []
            for prefix in ["CorrAct", "PrevAct", "PredAct"]:
                candidate_label = f"{prefix}{fault_num}"
                candidate_nodes = self.graph.nodes_by_label_prefix.get(candidate_label, [])
                for cand in candidate_nodes:
                    act_details = cand["properties"].get("details", "")
                    acts = cand["properties"].get("activities", [])
                    act_type = "Corrective" if "Corr" in prefix else ("Preventive" if "Prev" in prefix else "Predictive")
                    summary = act_details if act_details else (acts[0][:80] + "..." if acts else "")
                    action_refs.append(f"{act_type}: {summary}")

            # Find manual sections mentioning this fault
            search_terms = [details] + related_features[:3]
            # Also add key words from the fault details
            search_terms.extend(re.findall(r'[a-zA-Z]{4,}', details))
            relevant_manual_ids = self._find_relevant_manual_chunks(search_terms)
            manual_sections = [self._get_chunk_title(cid) for cid in relevant_manual_ids]

            # Only create cross-ref if there's meaningful linkage
            has_links = any([related_features, related_alarms, action_refs, manual_sections])
            if not has_links:
                continue

            text_parts = [f"Cross-Reference: {details}"]
            if related_features:
                text_parts.append(f"SCADA Features: {', '.join(related_features[:5])}")
            if related_alarms:
                text_parts.append(f"Alarm Categories: {', '.join(related_alarms[:5])}")
            if action_refs:
                text_parts.append("Maintenance Actions:")
                for ref in action_refs[:5]:
                    text_parts.append(f"  - {ref}")
            if manual_sections:
                text_parts.append("Related Manual Sections:")
                for sec in manual_sections:
                    text_parts.append(f"  - {sec}")
            text_parts.append(
                "Query this for: cross-system fault analysis, tracing fault to sensors and procedures"
            )

            text = "\n".join(text_parts)

            chunks.append(ChunkV2(
                chunk_id=f"tier3_xref_{fault_num:03d}",
                text=text,
                metadata={
                    "tier": 3,
                    "entity_type": "CrossRef",
                    "source": "kg",
                    "query_types": ["cross_reference", "fault_analysis", "multi_hop", "traceability"],
                    "fault_details": details,
                    "linked_features": related_features[:5],
                    "linked_alarms": related_alarms[:5],
                    "linked_manual_chunks": relevant_manual_ids[:3],
                }
            ))

        logger.info(f"Tier 3: Created {len(chunks)} cross-reference chunks")
        return chunks


# ---------------------------------------------------------------------------
# Backward-compatible chunkers (kept for build_corpus)
# ---------------------------------------------------------------------------

class SCADAChunker:
    """Creates chunks from SCADA feature descriptions (backward compat)."""

    UNIT_PATTERNS = {
        '_Deg_': 'degrees',
        '_kW_': 'kW (kilowatts)',
        '_kVar_': 'kVar (reactive power)',
        '_rpm_': 'rpm (revolutions per minute)',
        '_temp': 'degrees Celsius',
        'Temp': 'degrees Celsius',
        'Speed': 'meters per second',
        'Freq': 'Hz (hertz)',
    }

    def _extract_unit(self, name: str) -> str:
        for pattern, unit in self.UNIT_PATTERNS.items():
            if pattern.lower() in name.lower():
                return unit
        return 'unitless'

    def _extract_component(self, name: str) -> str:
        components = [
            'Pitch', 'Power', 'GenBearing', 'GBoxOp', 'GBoxIp', 'GBox',
            'WindSpeed', 'RotorSpeed', 'MainBearing', 'Nacelle', 'Ambient',
            'Grid', 'Transformer', 'Hub', 'Yaw', 'Converter', 'Generator'
        ]
        for comp in components:
            if name.startswith(comp) or comp.lower() in name.lower():
                return comp
        return 'General'

    def chunk_scada(
        self,
        names_path: Path,
        descriptions_path: Path
    ) -> Generator[Chunk, None, None]:
        logger.info(f"Processing SCADA files: {names_path}, {descriptions_path}")
        with open(names_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            names = [row['Name'] for row in reader]
        with open(descriptions_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            descriptions = [row['Description'] for row in reader]

        if len(names) != len(descriptions):
            logger.warning(
                f"Mismatch between names ({len(names)}) and "
                f"descriptions ({len(descriptions)})"
            )

        for i, (name, desc) in enumerate(zip(names, descriptions)):
            unit = self._extract_unit(name)
            component = self._extract_component(name)
            text = (
                f"SCADA Feature: {name}. "
                f"Description: {desc}. "
                f"Unit: {unit}. "
                f"Component: {component}."
            )
            yield Chunk(
                chunk_id=f"scada_{i:04d}",
                text=text, source='scada', type='feature',
                section=component,
                metadata={'feature_name': name, 'unit': unit, 'component': component}
            )
        logger.info(f"Created {min(len(names), len(descriptions))} SCADA chunks")


class KGChunker:
    """Creates chunks from Knowledge Graph JSON (backward compat)."""

    def _process_node(self, node: Dict[str, Any]) -> Generator[Chunk, None, None]:
        node_id = node.get('id', 'unknown')
        labels = node.get('labels', [])
        properties = node.get('properties', {})
        primary_label = labels[0] if labels else 'Unknown'
        name = properties.get('name', primary_label)
        description = properties.get('description', '')

        corrective_activities = properties.get('CorrectiveActivities', [])
        if corrective_activities:
            activities_text = '\n'.join([f"- {act}" for act in corrective_activities])
            text = f"Component: {name}\nType: {primary_label}\nCorrective Maintenance Activities:\n{activities_text}"
            yield Chunk(chunk_id=f"kg_corrective_{node_id}", text=text, source='kg', type='action', section=name,
                        metadata={'node_id': node_id, 'labels': labels, 'activity_type': 'corrective'})

        predictive_activities = properties.get('PredictiveActivities', [])
        if predictive_activities:
            activities_text = '\n'.join([f"- {act}" for act in predictive_activities])
            text = f"Component: {name}\nType: {primary_label}\nPredictive Maintenance Activities:\n{activities_text}"
            yield Chunk(chunk_id=f"kg_predictive_{node_id}", text=text, source='kg', type='action', section=name,
                        metadata={'node_id': node_id, 'labels': labels, 'activity_type': 'predictive'})

        if any('Fault' in label or 'Alarm' in label for label in labels):
            fault_desc = properties.get('description', properties.get('name', ''))
            if fault_desc:
                text = f"Fault/Alarm: {name}\nType: {primary_label}\nDescription: {fault_desc}"
                yield Chunk(chunk_id=f"kg_fault_{node_id}", text=text, source='kg', type='alarm',
                            section='Fault Events', metadata={'node_id': node_id, 'labels': labels})

        if 'Feature' in labels:
            feature_desc = properties.get('description', '')
            feature_name = name
            if feature_desc or feature_name:
                text = f"KG Feature: {feature_name}\nDescription: {feature_desc if feature_desc else 'No description available'}"
                yield Chunk(chunk_id=f"kg_feature_{node_id}", text=text, source='kg', type='feature',
                            section='KG Features', metadata={'node_id': node_id, 'labels': labels})

        subsystem_labels = [
            'System', 'Gearbox', 'Generator', 'Transformer', 'Blades',
            'YawSystem', 'PitchSystem', 'Hydraulic', 'Tower', 'Converter',
            'Nacelle', 'Hub', 'MainShaft', 'Brake'
        ]
        if any(label in subsystem_labels for label in labels):
            desc_parts = []
            if description:
                desc_parts.append(f"Description: {description}")
            if corrective_activities:
                desc_parts.append(f"Corrective Activities: {', '.join(corrective_activities[:3])}")
            if desc_parts or name:
                text = f"Wind Turbine Component: {name}\nType: {primary_label}\n" + '\n'.join(desc_parts)
                yield Chunk(chunk_id=f"kg_component_{node_id}", text=text, source='kg', type='component',
                            section=name, metadata={'node_id': node_id, 'labels': labels})

    def chunk_kg(self, kg_path: Path) -> Generator[Chunk, None, None]:
        logger.info(f"Processing Knowledge Graph: {kg_path}")
        with open(kg_path, 'r', encoding='utf-8') as f:
            kg_data = json.load(f)

        node_count = 0
        chunk_count = 0
        for item in kg_data:
            if item.get('type') == 'node':
                node_count += 1
                for chunk in self._process_node(item):
                    chunk_count += 1
                    yield chunk
        logger.info(f"Processed {node_count} nodes, created {chunk_count} KG chunks")


# ---------------------------------------------------------------------------
# Main Corpus Builders
# ---------------------------------------------------------------------------

class CorpusBuilderV2:
    """
    Three-tier corpus builder.

    Tier 1: Structured entity chunks from KG (~600 chunks)
    Tier 2: Procedural manual chunks (~800 chunks)
    Tier 3: Cross-reference chunks (~200 chunks)
    Target: ~1,600 total chunks
    """

    def __init__(
        self,
        manual_path: Path,
        kg_path: Path,
        output_path: Path,
        chunk_size: int = 300,
        chunk_overlap: int = 100
    ):
        self.manual_path = Path(manual_path)
        self.kg_path = Path(kg_path)
        self.output_path = Path(output_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build_corpus_v2(self) -> Dict[str, int]:
        """Build the three-tier corpus and save to JSONL."""
        logger.info("=" * 60)
        logger.info("Starting three-tier corpus build (v2)...")
        logger.info("=" * 60)

        # Load KG into graph
        logger.info(f"Loading KG from {self.kg_path}")
        with open(self.kg_path, 'r', encoding='utf-8') as f:
            kg_data = json.load(f)
        graph = KGGraph(kg_data)
        logger.info(f"KG loaded: {len(graph.nodes)} nodes, {len(graph.edges)} edges")

        # TIER 1: Structured Entity Chunks
        logger.info("-" * 40)
        logger.info("Building TIER 1: Structured Entity Chunks")
        tier1_builder = Tier1Builder(graph)
        tier1_chunks = tier1_builder.build_all()

        # TIER 2: Procedural Manual Chunks
        logger.info("-" * 40)
        logger.info("Building TIER 2: Procedural Manual Chunks")
        manual_chunker = ManualChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            min_chunk_size=50
        )
        tier2_chunks = manual_chunker.chunk_manual_v2(self.manual_path)

        # TIER 3: Cross-Reference Chunks
        logger.info("-" * 40)
        logger.info("Building TIER 3: Cross-Reference Chunks")
        tier3_builder = Tier3Builder(graph, tier2_chunks)
        tier3_chunks = tier3_builder.build_cross_ref_chunks()

        # Combine and deduplicate by chunk_id (append suffix for collisions)
        all_chunks = tier1_chunks + tier2_chunks + tier3_chunks
        seen_ids: Dict[str, int] = {}
        for chunk in all_chunks:
            cid = chunk.chunk_id
            if cid in seen_ids:
                seen_ids[cid] += 1
                chunk.chunk_id = f"{cid}_{seen_ids[cid]}"
                logger.warning(f"Duplicate chunk_id resolved: {cid} -> {chunk.chunk_id}")
            else:
                seen_ids[cid] = 0

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, 'w', encoding='utf-8') as f:
            for chunk in all_chunks:
                f.write(json.dumps(chunk.to_dict()) + '\n')

        counts = {
            'tier1': len(tier1_chunks),
            'tier2': len(tier2_chunks),
            'tier3': len(tier3_chunks),
            'total': len(all_chunks),
        }

        # Count sub-types in tier 1
        tier1_types: Dict[str, int] = {}
        for c in tier1_chunks:
            et = c.metadata.get("entity_type", "unknown")
            tier1_types[et] = tier1_types.get(et, 0) + 1

        logger.info("=" * 60)
        logger.info(f"Corpus v2 build complete. Total chunks: {counts['total']}")
        logger.info(f"  Tier 1 (Structured Entities): {counts['tier1']}")
        for etype, cnt in sorted(tier1_types.items()):
            logger.info(f"    - {etype}: {cnt}")
        logger.info(f"  Tier 2 (Procedural Manual):   {counts['tier2']}")
        logger.info(f"  Tier 3 (Cross-References):    {counts['tier3']}")
        logger.info(f"  Output: {self.output_path}")
        logger.info("=" * 60)

        return counts


# Backward-compatible CorpusBuilder
class CorpusBuilder:
    """Original corpus builder (v1) for backward compatibility."""

    def __init__(
        self,
        manual_path: Path,
        scada_names_path: Path,
        scada_descriptions_path: Path,
        kg_path: Path,
        output_path: Path,
        chunk_size: int = 450,
        chunk_overlap: int = 50
    ):
        self.manual_path = Path(manual_path)
        self.scada_names_path = Path(scada_names_path)
        self.scada_descriptions_path = Path(scada_descriptions_path)
        self.kg_path = Path(kg_path)
        self.output_path = Path(output_path)

        self.manual_chunker = ManualChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.scada_chunker = SCADAChunker()
        self.kg_chunker = KGChunker()

    def build_corpus(self) -> Dict[str, int]:
        logger.info("Starting corpus build (v1)...")
        counts = {'manual': 0, 'scada': 0, 'kg': 0}
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, 'w', encoding='utf-8') as f:
            for chunk in self.manual_chunker.chunk_manual(self.manual_path):
                f.write(json.dumps(chunk.to_dict()) + '\n')
                counts['manual'] += 1
            for chunk in self.scada_chunker.chunk_scada(
                self.scada_names_path, self.scada_descriptions_path
            ):
                f.write(json.dumps(chunk.to_dict()) + '\n')
                counts['scada'] += 1
            for chunk in self.kg_chunker.chunk_kg(self.kg_path):
                f.write(json.dumps(chunk.to_dict()) + '\n')
                counts['kg'] += 1

        total = sum(counts.values())
        logger.info(f"Corpus build complete. Total chunks: {total}")
        logger.info(f"  Manual: {counts['manual']}")
        logger.info(f"  SCADA: {counts['scada']}")
        logger.info(f"  KG: {counts['kg']}")
        return counts


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    """Main entry point for corpus building."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Build vector RAG corpus from wind turbine documents'
    )
    parser.add_argument(
        '--version', choices=['v1', 'v2'], default='v2',
        help='Corpus version: v1 (original) or v2 (three-tier)'
    )
    parser.add_argument(
        '--manual', type=str, default='SkillWindManual_FullText.txt',
        help='Path to maintenance manual'
    )
    parser.add_argument(
        '--scada-names', type=str, default='scadanames.csv',
        help='Path to SCADA names CSV (v1 only)'
    )
    parser.add_argument(
        '--scada-descriptions', type=str, default='scadadescriptions.csv',
        help='Path to SCADA descriptions CSV (v1 only)'
    )
    parser.add_argument(
        '--kg', type=str, default='CompleteKG_XAI4Wind_v1.json',
        help='Path to Knowledge Graph JSON'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output path for chunks JSONL (default: auto based on version)'
    )
    parser.add_argument(
        '--chunk-size', type=int, default=None,
        help='Target chunk size in tokens (default: 300 for v2, 450 for v1)'
    )
    parser.add_argument(
        '--chunk-overlap', type=int, default=None,
        help='Token overlap between chunks (default: 100 for v2, 50 for v1)'
    )

    args = parser.parse_args()

    if args.version == 'v2':
        output = args.output or 'vector_rag/chunks_v2.jsonl'
        chunk_size = args.chunk_size or 300
        chunk_overlap = args.chunk_overlap or 100

        builder = CorpusBuilderV2(
            manual_path=args.manual,
            kg_path=args.kg,
            output_path=output,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        counts = builder.build_corpus_v2()
        print(f"\nCorpus v2 built successfully!")
        print(f"Total chunks: {counts['total']}")
        print(f"  Tier 1 (Structured): {counts['tier1']}")
        print(f"  Tier 2 (Manual):     {counts['tier2']}")
        print(f"  Tier 3 (Cross-Ref):  {counts['tier3']}")
    else:
        output = args.output or 'vector_rag/chunks.jsonl'
        chunk_size = args.chunk_size or 450
        chunk_overlap = args.chunk_overlap or 50

        builder = CorpusBuilder(
            manual_path=args.manual,
            scada_names_path=args.scada_names,
            scada_descriptions_path=args.scada_descriptions,
            kg_path=args.kg,
            output_path=output,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        counts = builder.build_corpus()
        print(f"\nCorpus v1 built successfully!")
        print(f"Total chunks: {sum(counts.values())}")
        for source, count in counts.items():
            print(f"  {source}: {count}")


if __name__ == '__main__':
    main()
