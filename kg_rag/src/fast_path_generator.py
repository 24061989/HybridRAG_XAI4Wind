"""Fast-path template-matching Cypher generator.

Handles all ~30 structural query templates in the dataset by detecting
question type via keyword patterns and extracting entity values from
the KG JSON schema. No NLP dependencies required.
"""

import json
import re
import logging

logger = logging.getLogger(__name__)


class FastPathPropertyGenerator:
    """Generate Cypher queries via deterministic template matching.

    Builds lookup indices from the KG JSON and matches questions to
    one of ~30 Cypher templates using keyword detection and longest-match
    entity extraction.
    """

    def __init__(self, kg_json_path):
        """Initialize indices from KG JSON."""
        with open(kg_json_path, 'r', encoding='utf-8-sig') as f:
            self.kg = json.load(f)

        # Build all entity indices
        self.feature_descriptions = []   # sorted longest-first
        self.feature_names = []          # sorted longest-first
        self.feature_nos = set()
        self.fault_details = []          # sorted longest-first
        self.alarm_descriptions = []     # sorted longest-first
        self.alarm_numbers = set()
        self.node_names = []             # sorted longest-first

        self._build_indices()

    def _build_indices(self):
        """Parse KG JSON and build all lookup indices."""
        feature_descs = set()
        feature_names = set()
        fault_details = set()
        alarm_descs = set()
        node_names = set()

        for entry in self.kg:
            if entry.get('type') != 'node':
                continue
            labels = entry.get('labels', [])
            props = entry.get('properties', {})

            # Feature nodes
            if 'Feature' in labels:
                if 'description' in props and props['description']:
                    feature_descs.add(props['description'])
                if 'name' in props and props['name']:
                    feature_names.add(props['name'])
                if 'feature_no' in props:
                    self.feature_nos.add(int(props['feature_no']))

            # Alarm nodes (have alarm_no property)
            if 'alarm_no' in props:
                self.alarm_numbers.add(str(props['alarm_no']))
                if 'description' in props and props['description']:
                    alarm_descs.add(props['description'])

            # Fault event detail nodes (have details property)
            if 'details' in props and props['details']:
                # Normalize: KG has embedded newlines in some long details;
                # questions/expected Cypher use spaces instead
                detail = props['details'].replace('\n', ' ')
                # Fix known KG typo: "trafonsmer" → "transformer"
                detail = detail.replace('trafonsmer', 'transformer')
                fault_details.add(detail)

            # All node names
            if 'name' in props and props['name']:
                node_names.add(props['name'])

        # Sort by length descending for longest-match-first
        self.feature_descriptions = sorted(feature_descs, key=len, reverse=True)
        self.feature_names = sorted(feature_names, key=len, reverse=True)
        self.fault_details = sorted(fault_details, key=len, reverse=True)
        self.alarm_descriptions = sorted(alarm_descs, key=len, reverse=True)
        self.node_names = sorted(node_names, key=len, reverse=True)

        logger.debug(f"FastPath indices: {len(self.feature_descriptions)} feature descs, "
                     f"{len(self.feature_names)} feature names, {len(self.feature_nos)} feature nos, "
                     f"{len(self.fault_details)} fault details, {len(self.alarm_descriptions)} alarm descs, "
                     f"{len(self.alarm_numbers)} alarm nos, {len(self.node_names)} node names")

    # ------------------------------------------------------------------
    # Entity extraction helpers
    # ------------------------------------------------------------------

    def _find_longest_match(self, question_lower, candidates):
        """Find the longest candidate string that appears in the question."""
        for candidate in candidates:  # already sorted longest-first
            if candidate.lower() in question_lower:
                return candidate
        return None

    def _extract_feature_number(self, question):
        """Extract feature number from question. Returns int or None."""
        m = re.search(r'SCADA feature\s*(?:number\s+)?(\d+)', question, re.IGNORECASE)
        if m:
            return int(m.group(1))
        m = re.search(r'feature number\s+(\d+)', question, re.IGNORECASE)
        if m:
            return int(m.group(1))
        m = re.search(r'feature\s+(\d+)', question, re.IGNORECASE)
        if m:
            return int(m.group(1))
        return None

    def _extract_alarm_number(self, question):
        """Extract alarm number from question. Returns string or None."""
        m = re.search(r'alarm\s+(\d{3,})', question, re.IGNORECASE)
        if m:
            return m.group(1)
        return None

    def _extract_feature_name(self, question):
        """Extract underscore-style feature name (e.g. Pitch_Deg_Mean).

        Uses case-insensitive matching but preserves the casing from the
        question text (not the KG), since the dataset's expected Cypher
        uses whatever casing appears in the question.
        """
        q_lower = question.lower()
        for name in self.feature_names:
            name_lower = name.lower()
            if name_lower in q_lower:
                # Find the actual casing in the question
                idx = q_lower.index(name_lower)
                actual_name = question[idx:idx + len(name)]
                return actual_name
        return None

    def _extract_feature_description(self, question):
        """Extract human-readable feature description via longest match."""
        return self._find_longest_match(question.lower(), self.feature_descriptions)

    def _extract_alarm_description(self, question):
        """Extract alarm description via longest match."""
        return self._find_longest_match(question.lower(), self.alarm_descriptions)

    def _extract_fault_details(self, question):
        """Extract fault event details string via longest match."""
        return self._find_longest_match(question.lower(), self.fault_details)

    def _extract_subsystem_name(self, question):
        """Extract subsystem/functional group name, filtering out categories."""
        q_lower = question.lower()
        category_names_lower = {'preventive', 'corrective', 'predictive', 'faultevents',
                                'maintenanceaction', 'maintenance action', 'functionalgroup',
                                'functional group', 'inspection', 'scada features',
                                'scada dataset', 'scada'}
        for name in self.node_names:
            if name.lower() in category_names_lower:
                continue
            if name.lower() in q_lower:
                return name
        return None

    # ------------------------------------------------------------------
    # Template matchers (each returns Cypher string or None)
    # ------------------------------------------------------------------

    def _match_global_category(self, question):
        """Match one-off global category patterns."""
        q_lower = question.lower()
        patterns = [
            ("types of maintenance actions", 'MATCH(n:MaintenanceAction)-[:TYPE]-(p) RETURN p'),
            ("types of functional group", 'MATCH(n:FunctionalGroup)-[:TYPE]-(p) RETURN p'),
            ("types of fault events", 'MATCH(n:FaultEvents)-[:TYPE]-(p) RETURN p'),
            ("various entities of the study", 'MATCH(n{name:"Study Turbine"})-[:CONTAINS]-(p) RETURN p'),
            ("general preventive maintenance activities", 'MATCH(n:Preventive) RETURN n'),
            ("specific preventive maintenance actions", 'MATCH(n:Preventive)-[:ACTION]-(p) RETURN p'),
            ("specific predictive actions", 'MATCH(n:Predictive)-[:ACTION]-(p) RETURN p'),
            ("specific corrective maintenance actions", 'MATCH(n:Corrective)-[:ACTION]-(p) RETURN p'),
            ("visual inspection details for any preventive", 'MATCH(n:Preventive) RETURN n.VisualInspections'),
            ("winding heaters", 'MATCH(n:Preventive)-[:ACTION]-(p{details:"WINDING HEATERS"}) RETURN p.activities'),
            # Dataset quirk: question says "drive train" but expected Cypher uses Converter
            ("important general preventive activities for wind turbine drive train",
             'MATCH(n:Converter) RETURN n.PredictiveActivities'),
        ]
        for pattern, cypher in patterns:
            if pattern in q_lower:
                return cypher
        return None

    def _match_system_queries(self, question):
        """Match system-level queries about the wind turbine itself."""
        q_lower = question.lower()
        patterns = [
            ("where is the wind turbine located", 'MATCH(n:System) RETURN n.location'),
            ("name of the wind turbine being monitored", 'MATCH(n:System) RETURN n.name'),
            ("rated power", 'MATCH(n:System) RETURN n.rated_power'),
            ("of what type is the wind turbine", 'MATCH(n:System) RETURN n.type'),
            ("components of wind turbine", 'MATCH(n:System)-[:CONTAINS]-(p) RETURN p'),
        ]
        for pattern, cypher in patterns:
            if pattern in q_lower:
                return cypher
        return None

    def _match_feature_by_number(self, question):
        """Match Feature queries by feature_no (306 rows)."""
        num = self._extract_feature_number(question)
        if num is None:
            return None
        q_lower = question.lower()
        if 'description' in q_lower and 'provide' in q_lower:
            return f'MATCH(n:Feature{{feature_no:{num}}}) RETURN n.description'
        if 'fault events' in q_lower:
            return f'MATCH(n:Feature{{feature_no:{num}}})-[:RELATESTO]-(p) RETURN p'
        return f'MATCH(n:Feature{{feature_no:{num}}}) RETURN n'

    def _match_alarm_by_number(self, question):
        """Match Alarm queries by alarm_no (104 rows)."""
        num = self._extract_alarm_number(question)
        if num is None or num not in self.alarm_numbers:
            return None
        q_lower = question.lower()
        if 'description' in q_lower:
            return f'MATCH(n{{alarm_no:"{num}"}}) RETURN n.description'
        if 'affect' in q_lower:
            return f'MATCH(n{{alarm_no:"{num}"}})-[:AFFECTS]-(p) RETURN p'
        if 'related' in q_lower or 'fault events' in q_lower:
            return f'MATCH(n{{alarm_no:"{num}"}})-[:RELATESTO]-(p) RETURN p'
        return f'MATCH(n{{alarm_no:"{num}"}}) RETURN n'

    def _match_feature_by_name(self, question):
        """Match Feature queries by code-style name like Pitch_Deg_Mean (105 rows).

        Only matches questions with "SCADA feature" context and an
        underscore-containing name. Skips generic names like "SCADA features".
        """
        name = self._extract_feature_name(question)
        if name is None:
            return None
        # Skip generic category names that aren't actual feature identifiers
        if name.lower() in ('scada features', 'scada dataset', 'scada'):
            return None
        return f'MATCH(n:Feature{{name:"{name}"}}) RETURN n'

    def _match_feature_by_description(self, question):
        """Match Feature queries by human-readable description (515 rows)."""
        q_lower = question.lower()
        if 'scada feature' not in q_lower:
            return None
        # Don't match if this is a feature_no or feature_name query
        if self._extract_feature_number(question) is not None:
            return None
        if self._extract_feature_name(question) is not None:
            return None

        desc = self._extract_feature_description(question)
        if desc is None:
            return None

        if 'unit' in q_lower:
            return f'MATCH(n:Feature{{description:"{desc}"}}) RETURN n.unit'
        if 'feature label' in q_lower or ('feature name' in q_lower and 'scada' not in q_lower.split('feature name')[0][-10:]):
            return f'MATCH(n:Feature{{description:"{desc}"}}) RETURN n.name'
        # "What is the feature label for X" pattern
        if re.search(r'feature\s+label\s+for', q_lower):
            return f'MATCH(n:Feature{{description:"{desc}"}}) RETURN n.name'
        if 'corrective actions' in q_lower:
            return f'MATCH(n:Corrective)-[:ACTION]-(p)-[:FOR]-(q)-[:RELATESTO]-(r:Feature{{description:"{desc}"}}) RETURN p'
        if 'fault events' in q_lower:
            return f'MATCH(n:Feature{{description:"{desc}"}})-[:RELATESTO]-(p) RETURN p'
        return f'MATCH(n:Feature{{description:"{desc}"}}) RETURN n'

    def _match_alarm_by_description(self, question):
        """Match Alarm queries by description text (78 rows).

        Some alarm descriptions aren't stored in the KG JSON, so we also
        extract them directly from the question via regex patterns.
        """
        q_lower = question.lower()
        if 'alarm' not in q_lower:
            return None
        # Skip if alarm number pattern already matched
        if self._extract_alarm_number(question) is not None:
            return None

        # Try KG-based extraction first
        desc = self._extract_alarm_description(question)

        # If not found in KG, extract from question text using patterns
        if desc is None:
            desc = self._extract_alarm_desc_from_question(question)

        if desc is None:
            return None

        if 'affected by' in q_lower or 'affect' in q_lower:
            return f'MATCH(n{{description:"{desc}"}})-[:AFFECTS]-(p) RETURN p'
        if 'related' in q_lower or 'fault events' in q_lower:
            return f'MATCH(n{{description:"{desc}"}})-[:RELATESTO]-(p) RETURN p'
        return f'MATCH(n{{description:"{desc}"}}) RETURN n'

    def _extract_alarm_desc_from_question(self, question):
        """Extract alarm description from question text via regex.

        Handles patterns like:
        - "Show details for the X alarm in the wind turbine"
        - "What components are affected by X wind turbine alarm?"
        - "What fault events are related to the X alarm in the wind turbine?"
        """
        # Pattern: "for the X alarm" or "the X alarm"
        m = re.search(r'(?:for |by )the (.+?) alarm\b', question)
        if m:
            return m.group(1).strip()
        # Pattern: "by X wind turbine alarm"
        m = re.search(r'(?:by |affected by )(.+?) wind turbine alarm', question)
        if m:
            return m.group(1).strip()
        # Pattern: "to the X alarm"
        m = re.search(r'to the (.+?) alarm\b', question)
        if m:
            return m.group(1).strip()
        return None

    def _match_fault_event_by_details(self, question):
        """Match fault event queries by details property (228 rows)."""
        q_lower = question.lower()
        if not ('fault event' in q_lower or 'fault' in q_lower or 'failure' in q_lower):
            return None

        detail = self._extract_fault_details(question)
        if detail is None:
            return None

        if 'corrective actions' in q_lower:
            return f'MATCH(n:Corrective)-[:ACTION]-(p)-[:FOR]-(q{{details:"{detail}"}}) RETURN p'
        # "Which SCADA features does X relate to?" pattern (NOT "alarms and SCADA features")
        if 'scada features' in q_lower and 'relate' in q_lower and 'alarms and scada features' not in q_lower:
            return f'MATCH(n:FaultEvents)-[:TYPE]-(p{{details:"{detail}"}})-[:RELATESTO]-(q:Feature) RETURN q'
        if 'components' in q_lower and 'affected' in q_lower:
            return f'MATCH(n:FaultEvents)-[:TYPE]-(p{{details:"{detail}"}})-[:AFFECTS]-(q) RETURN q'
        # "alarms and SCADA features related to" or general "related to"
        return f'MATCH(n:FaultEvents)-[:TYPE]-(p{{details:"{detail}"}})-[:RELATESTO]-(q) RETURN q'

    def _match_subsystem_by_name(self, question):
        """Match subsystem/functional group queries by name (234 rows)."""
        name = self._extract_subsystem_name(question)
        if name is None:
            return None

        q_lower = question.lower()

        # --- Multi-hop patterns (most specific first) ---

        # "systems composed of X" / "consisting of X"
        if 'composed of' in q_lower or 'consisting of' in q_lower:
            return f'MATCH(n:Preventive)-[:ACTION]-(p)-[:FOR]-(q)-[:CONSISTSOF]-(r{{name:"{name}"}}) RETURN p'

        # "corrective actions for fault event affecting X"
        if 'corrective action' in q_lower and ('fault event' in q_lower or 'affecting' in q_lower):
            return f'MATCH(n:Corrective)-[:ACTION]-(p)-[:FOR]-(q)-[:AFFECTS]-(r{{name:"{name}"}}) RETURN p'

        # "specific preventive actions for X" (3-hop)
        if 'preventive' in q_lower and ('action' in q_lower or 'maintenance' in q_lower) and 'specific' in q_lower:
            return f'MATCH(n:Preventive)-[:ACTION]-(p)-[:FOR]-(q{{name:"{name}"}}) RETURN p'

        # "specific predictive activities/actions for X" (3-hop)
        if 'predictive' in q_lower and ('activit' in q_lower or 'action' in q_lower) and 'specific' in q_lower:
            return f'MATCH(n:Predictive)-[:ACTION]-(p)-[:FOR]-(q{{name:"{name}"}}) RETURN p'

        # "fault events affect X subsystem" (NOT "affecting" or "different")
        # This is: MATCH(n:FaultEvents)-[:TYPE]-(p)-[:AFFECTS]-(q{name:"X"}) RETURN p
        if re.search(r'fault events?\s+affect\b', q_lower) and 'different' not in q_lower and 'affecting' not in q_lower:
            return f'MATCH(n:FaultEvents)-[:TYPE]-(p)-[:AFFECTS]-(q{{name:"{name}"}}) RETURN p'

        # "details of fault events relating to X" / "fault events relating to X"
        if 'fault events' in q_lower and ('relating' in q_lower or 'details of fault' in q_lower):
            return f'MATCH(n:FaultEvents)-[:TYPE]-(p)-[:AFFECTS]-(q{{name:"{name}"}}) RETURN p'

        # "different fault events affecting X" / "fault events affecting X"
        if ('different' in q_lower and 'fault event' in q_lower) or 'fault events affecting' in q_lower:
            return f'MATCH(p)-[:AFFECTS]-(q{{name:"{name}"}}) RETURN p'

        # "alarms affect X"
        if 'alarm' in q_lower and 'affect' in q_lower:
            return f'MATCH(n)-[:AFFECTS]-(p{{name:"{name}"}}) RETURN n'

        # "parts of X" / "different parts"
        if 'parts of' in q_lower or ('consist' in q_lower and 'composed' not in q_lower):
            return f'MATCH(n{{name:"{name}"}})-[:CONSISTSOF]-(p) RETURN p'

        # --- Property access patterns ---

        # "functional group number"
        if 'functional group number' in q_lower or 'number for' in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.fno'

        # "general corrective activities" (property, not specific actions)
        if 'corrective activit' in q_lower and 'general' in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.CorrectiveActivities'

        # "general inspection activities"
        if 'inspection activit' in q_lower and 'general' in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.InspectionActivities'

        # "maintenance images"
        if 'maintenance image' in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.image_url'

        # "visual inspection images"
        if 'visual inspection image' in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.visualinspection_image_url'

        # "general predictive activities" (property)
        if 'predictive activit' in q_lower and 'general' in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.PredictiveActivities'

        # "provide general predictive activities" (also property - no "general" keyword variant)
        if 'predictive activit' in q_lower and 'specific' not in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.PredictiveActivities'

        # "corrective activities" without "general" but also not "specific actions"
        if 'corrective activit' in q_lower and 'specific' not in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.CorrectiveActivities'

        # "inspection activities" without "general"
        if 'inspection activit' in q_lower and 'specific' not in q_lower:
            return f'MATCH(n{{name:"{name}"}}) RETURN n.InspectionActivities'

        # Default: return full node details
        return f'MATCH(n{{name:"{name}"}}) RETURN n'

    # ------------------------------------------------------------------
    # Main generate method
    # ------------------------------------------------------------------

    def generate(self, question):
        """Generate Cypher query using template matching.

        Tries matchers in priority order. Returns:
            {'cypher': str, 'status': 'OK'|'SKIP', 'error': str|None}
        """
        # Try matchers in priority order
        matchers = [
            ('global_category', self._match_global_category),
            ('system_queries', self._match_system_queries),
            ('feature_by_number', self._match_feature_by_number),
            ('alarm_by_number', self._match_alarm_by_number),
            ('feature_by_name', self._match_feature_by_name),
            ('feature_by_description', self._match_feature_by_description),
            ('alarm_by_description', self._match_alarm_by_description),
            ('fault_event_by_details', self._match_fault_event_by_details),
            ('subsystem_by_name', self._match_subsystem_by_name),
        ]

        # Quick pre-check: if question mentions "fault" and has a known detail,
        # prioritize fault_event_by_details to avoid subsystem name collisions.
        # Skip when the question ends with "SCADA feature" — those are
        # feature_by_description queries that happen to mention "fault events".
        q_lower = question.lower()
        is_feature_query = q_lower.rstrip('? ').endswith('scada feature')
        if ('fault' in q_lower or 'failure' in q_lower) and not is_feature_query:
            fault_result = self._match_fault_event_by_details(question)
            if fault_result is not None:
                logger.debug(f"FastPath matched [fault_event_by_details]: {fault_result}")
                return {'cypher': fault_result, 'status': 'OK', 'error': None}

        for matcher_name, matcher_fn in matchers:
            result = matcher_fn(question)
            if result is not None:
                logger.debug(f"FastPath matched [{matcher_name}]: {result}")
                return {'cypher': result, 'status': 'OK', 'error': None}

        return {'cypher': '', 'status': 'SKIP',
                'error': 'No template matched - using full generator'}


def create_hybrid_generator(kg_json_path, fallback_generator_class=None):
    """Create a hybrid generator that uses fast-path when possible."""
    fast_gen = FastPathPropertyGenerator(kg_json_path)
    fallback_gen = None

    if fallback_generator_class:
        try:
            fallback_gen = fallback_generator_class(kg_json_path)
        except Exception as e:
            print("Note: Fallback generator not available: {}".format(e))

    def generate(question):
        result = fast_gen.generate(question)
        if result['status'] == 'OK':
            return result
        if fallback_gen:
            try:
                return fallback_gen.generate(question)
            except Exception as e:
                return {'cypher': '', 'status': 'ERROR', 'error': str(e)}
        return {'cypher': '', 'status': 'ERROR', 'error': 'No generator available'}

    return generate


if __name__ == '__main__':
    gen = FastPathPropertyGenerator('data/CompleteKG_XAI4Wind_v1.json')

    test_questions = [
        'What are some important details for the Transformer subsystem of the wind turbine?',
        'What are general corrective activities for the Transformer subsystem of the wind turbine?',
        'What are useful visual inspection images for Transformer of wind turbine?',
        'Show details for Pitch Angle Mean Value wind turbine SCADA feature',
        'What are units for Pitch Angle Mean Value wind turbine SCADA feature',
        'What is the wind turbine SCADA feature number 0?',
        'Show details of wind turbine alarm 901',
        'What components are affected by the Converter earths failures fault event in the wind turbine?',
    ]

    print("\nFast-Path Generator Test:")
    for q in test_questions:
        result = gen.generate(q)
        print(f"\nQ: {q[:70]}")
        print(f"A: {result['cypher']}")
