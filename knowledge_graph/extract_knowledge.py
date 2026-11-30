"""Conservative, reproducible Vietnamese entity/relation extraction.

The vocabulary contains entity names, NEVER prewritten article facts or triples.
Every output entity must occur in an input paragraph. A semantic edge additionally
needs an explicit relation phrase, compatible argument types, and sentence-local
evidence. Mere co-occurrence only creates article/entity MENTIONS records.

This intentionally small rule baseline favours traceability over recall. Results
are machine suggestions (``review_status=unreviewed``), not verified medical facts.
No language model, network access, credentials, or non-standard packages are used.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Iterable


DATASET_ID = "diabetes_pdf_v1"
TOPIC_URL = "https://nhathuoclongchau.com.vn/chuyen-de/tieu-duong"
EXTRACTOR_VERSION = "dictionary_explicit_rules_v3"


@dataclass(frozen=True)
class EntitySpec:
    kind: str
    name: str
    aliases: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return stable_id("E", self.kind, self.name)


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:20]
    return f"{prefix}_{digest}"


# Vocabulary only. Adding a name here cannot create an edge or an unseen entity.
VOCABULARY = (
    EntitySpec("Disease", "Đái tháo đường type 1", (
        "tiểu đường type 1", "tiểu đường tuýp 1", "tiểu đường típ 1", "tiểu đường loại 1",
        "đái tháo đường tuýp 1", "đái tháo đường típ 1", "đái tháo đường loại 1", "ĐTĐ týp 1", "type 1 diabetes",
    )),
    EntitySpec("Disease", "Đái tháo đường type 2", (
        "tiểu đường type 2", "tiểu đường tuýp 2", "tiểu đường típ 2", "tiểu đường loại 2",
        "đái tháo đường tuýp 2", "đái tháo đường típ 2", "đái tháo đường loại 2", "ĐTĐ týp 2", "ĐTĐ type 2", "type 2 diabetes",
    )),
    EntitySpec("Disease", "Đái tháo đường thai kỳ", ("tiểu đường thai kỳ", "ĐTĐ thai kỳ", "gestational diabetes")),
    EntitySpec("Disease", "Tiền đái tháo đường", ("tiền tiểu đường", "tiền ĐTĐ", "prediabetes")),
    EntitySpec("Disease", "Đái tháo đường", ("tiểu đường", "bệnh tiểu đường", "ĐTĐ", "diabetes", "diabetes mellitus")),
    EntitySpec("Disease", "Đục thủy tinh thể", ("đục thuỷ tinh thể",)),
    EntitySpec("Disease", "Bệnh võng mạc", ("tổn thương võng mạc", "bệnh lý võng mạc")),
    EntitySpec("Disease", "Bệnh tim mạch", ("bệnh lý tim mạch",)),
    EntitySpec("Disease", "Bệnh thận", ("bệnh lý thận", "tổn thương thận")),
    EntitySpec("Disease", "Suy thận"),
    EntitySpec("Disease", "Đột quỵ"),
    EntitySpec("Disease", "Nhồi máu cơ tim"),
    EntitySpec("Disease", "Bệnh thần kinh", ("tổn thương thần kinh", "bệnh lý thần kinh")),
    EntitySpec("Disease", "Tăng huyết áp", ("cao huyết áp", "hypertension",)),
    EntitySpec("Disease", "Hạ đường huyết"),
    EntitySpec("Disease", "Nhiễm toan ceton", ("nhiễm toan ketone", "nhiễm toan keton")),
    EntitySpec("Disease", "Gan nhiễm mỡ"),
    EntitySpec("RiskFactor", "Béo phì", ("béo bụng", "obesity",)),
    EntitySpec("RiskFactor", "Thừa cân", ("overweight",)),
    EntitySpec("RiskFactor", "Ít vận động", ("lười vận động", "thiếu vận động", "ít hoạt động thể chất")),
    EntitySpec("RiskFactor", "Hút thuốc lá", ("hút thuốc",)),
    EntitySpec("RiskFactor", "Thiếu ngủ", ("thiếu ngủ kéo dài", "ngủ không đủ giấc")),
    EntitySpec("RiskFactor", "Căng thẳng", ("stress", "căng thẳng kéo dài")),
    EntitySpec("RiskFactor", "Tiền sử gia đình", ("tiền sử gia đình mắc tiểu đường",)),
    EntitySpec("RiskFactor", "Kháng insulin", ("đề kháng insulin",)),
    EntitySpec("RiskFactor", "Đường huyết cao", ("đường huyết cao kéo dài", "tăng đường huyết")),
    EntitySpec("Symptom", "Nhìn mờ", ("mờ mắt", "nhìn mờ dần", "thị lực mờ")),
    EntitySpec("Symptom", "Chói lóa", ("chói loá", "chói mắt", "nhạy cảm với ánh sáng")),
    EntitySpec("Symptom", "Nhìn đôi", ("song thị",)),
    EntitySpec("Symptom", "Giảm thị lực", ("suy giảm thị lực", "giảm khả năng nhìn")),
    EntitySpec("Symptom", "Khát nước", ("khát nhiều", "khát nước nhiều")),
    EntitySpec("Symptom", "Đi tiểu nhiều", ("tiểu nhiều", "tiểu thường xuyên", "đi tiểu thường xuyên")),
    EntitySpec("Symptom", "Mệt mỏi", ("mệt mỏi kéo dài",)),
    EntitySpec("Symptom", "Sụt cân", ("giảm cân không rõ nguyên nhân", "sụt cân không rõ nguyên nhân")),
    EntitySpec("Symptom", "Đói nhiều", ("nhanh đói", "đói thường xuyên")),
    EntitySpec("Symptom", "Vết thương lâu lành", ("chậm lành vết thương", "vết thương chậm lành")),
    EntitySpec("Symptom", "Tê bì", ("tê bì chân tay", "tê tay chân")),
    EntitySpec("Symptom", "Buồn nôn"),
    EntitySpec("Symptom", "Nôn mửa", ("nôn ói",)),
    EntitySpec("Food", "Bắp", ("ngô", "bắp ngô", "bắp luộc", "ngô luộc")),
    EntitySpec("Food", "Rau xanh"),
    EntitySpec("Food", "Ngũ cốc nguyên hạt", ("ngũ cốc nguyên cám",)),
    EntitySpec("Food", "Gạo lứt"),
    EntitySpec("Food", "Yến mạch"),
    EntitySpec("Food", "Khoai lang"),
    EntitySpec("Food", "Trái cây", ("hoa quả", "trái cây nguyên quả")),
    EntitySpec("Food", "Đu đủ"),
    EntitySpec("Food", "Táo"),
    EntitySpec("Food", "Ổi"),
    EntitySpec("Food", "Dâu tây"),
    EntitySpec("Food", "Quả bơ", ("trái bơ",)),
    EntitySpec("Food", "Hạnh nhân"),
    EntitySpec("Food", "Óc chó"),
    EntitySpec("Food", "Chuối"),
    EntitySpec("Food", "Cam"),
    EntitySpec("Food", "Bưởi"),
    EntitySpec("Food", "Khoai tây"),
    EntitySpec("Food", "Bí đỏ"),
    EntitySpec("Food", "Thịt đỏ", ("thịt đỏ chưa qua chế biến",)),
    EntitySpec("Food", "Thịt chế biến sẵn", ("thịt chế biến",)),
    EntitySpec("Food", "Các loại đậu", ("đậu đỗ",)),
    EntitySpec("Nutrient", "Chất xơ"),
    EntitySpec("Nutrient", "Nước"),
    EntitySpec("Nutrient", "Carbohydrate", ("carbohydrates", "carb", "carbs", "tinh bột")),
    EntitySpec("Nutrient", "Protein", ("chất đạm",)),
    EntitySpec("Nutrient", "Chất béo"),
    EntitySpec("Nutrient", "Vitamin A"),
    EntitySpec("Nutrient", "Vitamin B1", ("thiamin", "thiamine",)),
    EntitySpec("Nutrient", "Vitamin B6"),
    EntitySpec("Nutrient", "Vitamin C"),
    EntitySpec("Nutrient", "Vitamin E"),
    EntitySpec("Nutrient", "Folate", ("axit folic", "acid folic", "vitamin B9")),
    EntitySpec("Nutrient", "Magie", ("magnesium", "magiê",)),
    EntitySpec("Nutrient", "Kali", ("potassium",)),
    EntitySpec("Nutrient", "Chất chống oxy hóa", ("chất chống oxi hóa",)),
    EntitySpec("Nutrient", "Lycopene"),
    EntitySpec("Nutrient", "Flavonoid", ("flavonoids",)),
    EntitySpec("Indicator", "Đường huyết", ("lượng đường trong máu", "nồng độ glucose trong máu", "blood glucose", "blood sugar",)),
    EntitySpec("Indicator", "Huyết áp"),
    EntitySpec("Indicator", "Cholesterol"),
    EntitySpec("Indicator", "HbA1c"),
    EntitySpec("Indicator", "Glucose máu lúc đói", ("glucose huyết tương khi đói", "glucose máu đói")),
    EntitySpec("Indicator", "Chỉ số khối cơ thể", ("BMI",)),
    EntitySpec("Test", "Nghiệm pháp dung nạp glucose", ("NPDNG",)),
    EntitySpec("Lifestyle", "Vận động thể chất", ("hoạt động thể chất", "tập thể dục", "luyện tập thể dục", "tập luyện thể dục", "physical activity",)),
    EntitySpec("Lifestyle", "Đi bộ"),
    EntitySpec("Lifestyle", "Ngủ đủ giấc", ("ngủ đủ",)),
    EntitySpec("Lifestyle", "Giảm cân"),
    EntitySpec("Lifestyle", "Kiểm soát cân nặng", ("duy trì cân nặng hợp lý",)),
    EntitySpec("Lifestyle", "Chế độ ăn lành mạnh", ("ăn uống lành mạnh", "chế độ ăn uống lành mạnh")),
    EntitySpec("Lifestyle", "Bỏ thuốc lá", ("cai thuốc lá",)),
    EntitySpec("Medication", "Insulin"),
    EntitySpec("Medication", "Metformin"),
)


@dataclass(frozen=True)
class Mention:
    spec: EntitySpec
    start: int
    end: int
    surface: str


def _alias_patterns() -> tuple[tuple[EntitySpec, re.Pattern[str]], ...]:
    return tuple(
        (spec, re.compile(r"(?<!\w)" + r"\s+".join(re.escape(word) for word in alias.split())
                          + r"(?!\w)", re.IGNORECASE))
        for spec in VOCABULARY
        for alias in sorted(set((spec.name,) + spec.aliases))
    )


ALIAS_PATTERNS = _alias_patterns()


def find_entities(text: str) -> list[Mention]:
    """Longest non-overlapping, whole-word matches; subtype beats generic diabetes."""
    candidates = [
        Mention(spec, match.start(), match.end(), match.group())
        for spec, pattern in ALIAS_PATTERNS
        for match in pattern.finditer(text)
    ]
    selected: list[Mention] = []
    for match in sorted(candidates, key=lambda item: (-(item.end - item.start), item.start, item.spec.id)):
        if any(match.start < old.end and old.start < match.end for old in selected):
            continue
        # Do not silently turn an unrecognised subtype into generic diabetes.
        if match.spec.name == "Đái tháo đường" and re.match(
            r"\s+(?:type|tuýp|típ|typ|loại)\s*\d+", text[match.end:], re.IGNORECASE
        ):
            continue
        selected.append(match)
    return sorted(selected, key=lambda item: (item.start, item.end))


@dataclass(frozen=True)
class RelationRule:
    id: str
    predicate: str
    phrase: str
    left_kinds: frozenset[str]
    right_kinds: frozenset[str]
    reverse: bool = False


def _kinds(*names: str) -> frozenset[str]:
    return frozenset(names)


RULES = (
    RelationRule("food_contains_nutrient", "CONTAINS",
                 r"(?:có\s+chứa|chứa|giàu|cung\s+cấp|là\s+nguồn\s+cung\s+cấp)",
                 _kinds("Food"), _kinds("Nutrient")),
    RelationRule("increases_disease_risk", "INCREASES_RISK_OF",
                 r"(?:làm\s+)?tăng\s+nguy\s+cơ(?:\s+(?:mắc|bị|phát\s+triển))?",
                 _kinds("RiskFactor", "Disease"), _kinds("Disease")),
    RelationRule("reduces_disease_risk", "REDUCES_RISK_OF",
                 r"(?:làm\s+)?giảm\s+nguy\s+cơ(?:\s+(?:mắc|bị|phát\s+triển))?",
                 _kinds("Food", "Nutrient", "Lifestyle", "Medication"), _kinds("Disease")),
    RelationRule("supports_indicator_control", "SUPPORTS_CONTROL",
                 r"(?:giúp|hỗ\s+trợ|giúp\s+hỗ\s+trợ)\s+(?:kiểm\s+soát|ổn\s+định|điều\s+hòa|điều\s+hoà|điều\s+chỉnh|duy\s+trì)",
                 _kinds("Food", "Nutrient", "Lifestyle", "Medication"), _kinds("Indicator")),
    RelationRule("disease_has_symptom", "HAS_SYMPTOM",
                 r"(?:(?:có|gặp|xuất\s+hiện|gây\s+ra)\s+(?:các\s+|những\s+)?(?:triệu\s+chứng|biểu\s+hiện|dấu\s+hiệu)(?:\s+(?:như|là|bao\s+gồm))?|(?:triệu\s+chứng|biểu\s+hiện|dấu\s+hiệu)\s+(?:bao\s+gồm|là|như))",
                 _kinds("Disease"), _kinds("Symptom")),
    RelationRule("symptom_of_disease", "HAS_SYMPTOM",
                 r"là\s+(?:(?:một\s+trong\s+)?(?:những\s+|các\s+)?|một\s+)(?:triệu\s+chứng|biểu\s+hiện|dấu\s+hiệu)(?:\s+(?:thường\s+gặp|phổ\s+biến|điển\s+hình))?\s+của",
                 _kinds("Symptom"), _kinds("Disease"), reverse=True),
    RelationRule("disease_has_complication", "HAS_COMPLICATION",
                 r"(?:gây\s+(?:ra\s+)?|có\s+)(?:các\s+|những\s+)?biến\s+chứng(?:\s+(?:như|là|bao\s+gồm))?",
                 _kinds("Disease"), _kinds("Disease")),
    RelationRule("complication_of_disease", "HAS_COMPLICATION",
                 r"là\s+(?:(?:một\s+trong\s+)?(?:những\s+|các\s+)?|một\s+)biến\s+chứng(?:\s+mắt)?(?:\s+(?:thường\s+gặp|phổ\s+biến|nguy\s+hiểm))?\s+(?:của|(?:có\s+thể\s+)?gặp\s+ở(?:\s+người)?)",
                 _kinds("Disease"), _kinds("Disease"), reverse=True),
    RelationRule("explicit_risk_factor_of_disease", "INCREASES_RISK_OF",
                 r"là\s+(?:(?:một|những|các)\s+)?yếu\s+tố\s+nguy\s+cơ(?:\s+hàng\s+đầu)?(?:\s+(?:gây|của|dẫn\s+đến|mắc))?",
                 _kinds("RiskFactor", "Disease"), _kinds("Disease")),
    RelationRule("disease_risk_factor_list", "INCREASES_RISK_OF",
                 r"(?:có\s+)?(?:các\s+)?yếu\s+tố\s+nguy\s+cơ\s+(?:bao\s+gồm|là|như)",
                 _kinds("Disease"), _kinds("RiskFactor"), reverse=True),
    RelationRule("explicit_causal_phrase", "CAUSES",
                 r"(?:gây\s+ra|gây|dẫn\s+đến)",
                 _kinds("RiskFactor", "Disease"), _kinds("Disease", "Symptom")),
)

ALLOWED_PREDICATES = frozenset(rule.predicate for rule in RULES)
COMPILED_RULES = tuple(
    (rule, re.compile(r"(?<!\w)(?:" + rule.phrase + r")(?!\w)", re.IGNORECASE))
    for rule in RULES
)
NEGATED_OR_UNCERTAIN = re.compile(
    r"(?<!\w)(?:không|chưa|chẳng|chả|nếu|giả\s+sử|giả\s+thuyết|phải\s+chăng|liệu|chưa\s+rõ)(?!\w)",
    re.IGNORECASE,
)
CLAUSE_BREAK = re.compile(r";|(?<!\w)(?:nhưng|tuy\s+nhiên|trong\s+khi|còn)(?!\w)", re.IGNORECASE)
COORDINATION = re.compile(r"[\s,]*(?:(?:và|hoặc|cũng\s+như)[\s,]*)?", re.IGNORECASE)
# A nearby entity is not automatically the grammatical subject. Only harmless
# auxiliary/modifier phrases may sit between the subject and predicate. This
# deliberately rejects "độ nhạy insulin và hỗ trợ ...", "carbohydrate trong bữa
# để hỗ trợ ...", or "rau xanh và thực phẩm giàu ..." rather than guessing.
SUBJECT_BRIDGE = re.compile(
    r"(?:\s*(?:có\s+thể|có\s+khả\s+năng|có\s+tác\s+dụng|có\s+vai\s+trò|"
    r"thường\s+xuyên|thường|rất|còn|cũng|đều|vẫn|sẽ|giúp|hỗ\s+trợ|góp\s+phần|"
    r"nguyên\s+quả|nguyên\s+hạt|nguyên\s+cám|tươi|hòa\s+tan|hoà\s+tan|"
    r"là\s+một\s+(?:trong\s+những\s+)?(?:biện\s+pháp|cách)|"
    r"được\s+biết\s+đến\s+là)\s*)*",
    re.IGNORECASE,
)
OBJECT_BRIDGE = re.compile(
    r"(?:\s*(?:nhiều|ít|các|những|một|lượng|hàm\s+lượng|lớn|nhỏ|đáng\s+kể|"
    r"cao|thấp|rất|khá|hợp\s+chất|khoảng|mắc|bị|bệnh|như|bao\s+gồm|là|:|"
    r"\d+(?:[.,]\d+)?\s*(?:g|mg|mcg|µg|%)?)\s*)*",
    re.IGNORECASE,
)


def sentences(text: str) -> Iterable[str]:
    """Yield exact source substrings, retaining punctuation for evidence."""
    for match in re.finditer(r"[^.!?…。]+(?:[.!?…。]+|$)", text):
        sentence = match.group().strip()
        if sentence:
            yield sentence


def _subjects(mentions: list[Mention], start: int, sentence: str, allowed: frozenset[str]) -> list[Mention]:
    previous = [mention for mention in mentions if mention.end <= start]
    if not previous:
        return []
    nearest = previous[-1]
    bridge = sentence[nearest.end:start]
    # The closest noun must be type compatible, in the same clause, and close.
    if (nearest.spec.kind not in allowed or len(bridge) > 100
            or not SUBJECT_BRIDGE.fullmatch(bridge.strip())):
        return []
    # A prepositional noun is not safely the grammatical subject: e.g. "chất xơ
    # trong bắp giúp ...". Skip rather than guess which noun is the subject.
    if len(previous) > 1 and re.fullmatch(
        r"\s+(?:trong|của|từ|ở|cho)\s+", sentence[previous[-2].end:nearest.start], re.IGNORECASE
    ):
        return []
    result = [nearest]
    for earlier in reversed(previous[:-1]):
        gap = sentence[earlier.end:result[-1].start]
        if earlier.spec.kind not in allowed or not COORDINATION.fullmatch(gap):
            break
        result.append(earlier)
    return result


def _objects(mentions: list[Mention], end: int, limit: int, sentence: str,
             allowed: frozenset[str]) -> list[Mention]:
    following = [mention for mention in mentions if end <= mention.start < limit]
    if not following:
        return []
    first = following[0]
    bridge = sentence[end:first.start]
    if (first.spec.kind not in allowed or len(bridge) > 100
            or not OBJECT_BRIDGE.fullmatch(bridge.strip())):
        return []
    result = [first]
    # Only a directly coordinated list extends the relation to further objects.
    for later in following[1:]:
        if later.spec.kind not in allowed or not COORDINATION.fullmatch(sentence[result[-1].end:later.start]):
            break
        result.append(later)
    return result


def _semantic_matches(sentence: str, mentions: list[Mention]):
    if "?" in sentence or NEGATED_OR_UNCERTAIN.search(sentence):
        return
    candidates = [
        (rule, match.start(), match.end())
        for rule, pattern in COMPILED_RULES
        for match in pattern.finditer(sentence)
    ]
    # Prefer the longest phrase when generic "gây" overlaps "gây biến chứng".
    selected: list[tuple[RelationRule, int, int]] = []
    for candidate in sorted(candidates, key=lambda item: (-(item[2] - item[1]), item[1], item[0].id)):
        if not any(candidate[1] < old[2] and old[1] < candidate[2] for old in selected):
            selected.append(candidate)
    selected.sort(key=lambda item: item[1])
    for index, (rule, start, end) in enumerate(selected):
        left = _subjects(mentions, start, sentence, rule.left_kinds)
        limit = selected[index + 1][1] if index + 1 < len(selected) else len(sentence)
        right = _objects(mentions, end, limit, sentence, rule.right_kinds)
        for subject in left:
            for obj in right:
                if subject.spec.id == obj.spec.id:
                    continue
                yield (obj, rule, subject) if rule.reverse else (subject, rule, obj)


def extract_graph(articles: list[dict], topic_url: str = TOPIC_URL) -> dict:
    """Extract observed entities, paragraph mentions and explicit semantic edges.

    Input article paragraphs have ``id``, ``section``, ``text``. Missing article or
    paragraph IDs and duplicate article IDs raise instead of losing provenance.
    Text is expected to be Unicode NFC. Evidence always remains an exact substring
    of the saved paragraph; the extractor does not normalize or paraphrase it.
    """
    article_ids = [article.get("id") for article in articles]
    if any(not article_id for article_id in article_ids) or len(set(article_ids)) != len(article_ids):
        raise ValueError("Every article needs a unique nonempty id.")
    entities: dict[str, dict] = {}
    mentions: dict[str, dict] = {}
    triples: dict[str, dict] = {}
    skipped_sentences = 0
    for article in articles:
        paragraph_ids: set[str] = set()
        for paragraph in article.get("paragraphs", []):
            paragraph_id = paragraph.get("id")
            if not paragraph_id or paragraph_id in paragraph_ids:
                raise ValueError(f"Article {article['id']} needs unique nonempty paragraph ids.")
            paragraph_ids.add(paragraph_id)
            text = paragraph.get("text", "")
            section = paragraph.get("section", "")
            for sentence in sentences(text):
                # Site text is NFC in practice. Use it without edits so evidence
                # can be checked byte-for-byte against the fetched paragraph.
                found = find_entities(sentence)
                for mention in found:
                    entity_id = mention.spec.id
                    if entity_id not in entities:
                        entities[entity_id] = {
                            "id": entity_id,
                            "name": mention.spec.name,
                            "kind": mention.spec.kind,
                            "aliases": [],
                            "dataset_id": DATASET_ID,
                        }
                    aliases = entities[entity_id]["aliases"]
                    if mention.surface not in aliases:
                        aliases.append(mention.surface)
                    mention_id = stable_id("M", article["id"], paragraph_id, entity_id, sentence)
                    mentions[mention_id] = {
                        "id": mention_id,
                        "entity_id": entity_id,
                        "article_id": article["id"],
                        "paragraph_id": paragraph_id,
                        "section": section,
                        "evidence": sentence,
                        "source_url": article.get("url", ""),
                        "dataset_id": DATASET_ID,
                    }
                if "?" in sentence or NEGATED_OR_UNCERTAIN.search(sentence):
                    skipped_sentences += 1
                for subject, rule, obj in _semantic_matches(sentence, found):
                    triple_id = stable_id(
                        "T", article["id"], paragraph_id, subject.spec.id,
                        rule.predicate, obj.spec.id, sentence,
                    )
                    triples[triple_id] = {
                        "id": triple_id,
                        "subject": subject.spec.id,
                        "predicate": rule.predicate,
                        "object": obj.spec.id,
                        "article_id": article["id"],
                        "paragraph_id": paragraph_id,
                        "section": section,
                        "evidence": sentence,
                        "source_url": article.get("url", ""),
                        "extraction_method": EXTRACTOR_VERSION,
                        "rule_id": rule.id,
                        "review_status": "unreviewed",
                        # Keep ALL qualifiers, including may/can and dosage, in
                        # the relation, rather than asserting an absolute fact.
                        "condition": sentence,
                        "certainty": "possible" if re.search(r"\bcó\s+thể\b", sentence, re.IGNORECASE) else "stated",
                        "dataset_id": DATASET_ID,
                    }
    return {
        "dataset_id": DATASET_ID,
        "topic_url": topic_url,
        "articles": articles,
        "entities": sorted(entities.values(), key=lambda row: (row["kind"], row["name"])),
        "triples": sorted(triples.values(), key=lambda row: row["id"]),
        "mentions": sorted(mentions.values(), key=lambda row: row["id"]),
        "extraction": {
            "method": EXTRACTOR_VERSION,
            "entity_vocabulary_size": len(VOCABULARY),
            "relation_rules": len(RULES),
            "skipped_question_negation_hypothetical_sentences": skipped_sentences,
            "review_status": "unreviewed",
            "limitations": [
                "Dictionary coverage and explicit sentence rules limit recall.",
                "No relation inferred solely from co-occurrence or title context.",
                "Questions, negation and conditional hypotheses are conservatively skipped.",
                "Machine extraction requires human review; source statements are not medical validation.",
            ],
        },
    }
