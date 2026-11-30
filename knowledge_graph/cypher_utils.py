"""Split Cypher outside quoted values and nested comments."""

def split_statements(content):
    """Split trusted Cypher scripts at semicolons outside quotes and comments."""
    statements = []
    start = index = 0
    quote = None
    quoted_start = block_start = 0
    line_comment = False
    block_depth = 0
    has_code = False

    while index < len(content):
        char = content[index]
        pair = content[index:index + 2]
        if line_comment:
            if char in "\r\n":
                line_comment = False
            index += 1
            continue
        if block_depth:
            if pair == "/*":
                block_depth += 1
                index += 2
            elif pair == "*/":
                block_depth -= 1
                index += 2
            else:
                index += 1
            continue
        if quote:
            if char == "\\" and quote != "`":
                index += 2
            elif quote == "`" and pair == "``":
                index += 2
            elif char == quote:
                quote = None
                index += 1
            else:
                index += 1
            continue

        if pair == "//":
            line_comment = True
            index += 2
        elif pair == "/*":
            block_depth = 1
            block_start = index
            index += 2
        elif char in ("'", '"', "`"):
            quote = char
            quoted_start = index
            has_code = True
            index += 1
        elif char == ";":
            if has_code:
                statements.append(content[start:index].strip())
            start = index + 1
            has_code = False
            index += 1
        else:
            if not char.isspace():
                has_code = True
            index += 1

    if quote or block_depth:
        offset = quoted_start if quote else block_start
        line = content.count("\n", 0, offset) + 1
        column = offset - content.rfind("\n", 0, offset)
        kind = "quoted value" if quote else "block comment"
        raise ValueError(f"Unterminated {kind} at line {line}, column {column}")
    if has_code:
        statements.append(content[start:].strip())

    return statements


def read_statements(path):
    return split_statements(path.read_text(encoding="utf-8-sig"))


class LiteralReader:
    """Read only generated Cypher data literals; never eval or execute a query."""
    def __init__(self, text, start=0):
        import json
        self.text, self.index = text, start
        self.decoder = json.JSONDecoder(parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))

    def whitespace(self):
        while self.index < len(self.text) and self.text[self.index].isspace():
            self.index += 1

    def consume(self, expected):
        self.whitespace()
        if not self.text.startswith(expected, self.index):
            raise ValueError("Invalid generated Cypher literal")
        self.index += len(expected)

    def value(self):
        self.whitespace()
        if self.index >= len(self.text):
            raise ValueError("Incomplete Cypher literal")
        char = self.text[self.index]
        if char == "[":
            self.index += 1
            values = []
            self.whitespace()
            while not self.text.startswith("]", self.index):
                if values:
                    self.consume(",")
                values.append(self.value())
                self.whitespace()
            self.index += 1
            return values
        if char == "{":
            self.index += 1
            result = {}
            self.whitespace()
            while not self.text.startswith("}", self.index):
                if result:
                    self.consume(",")
                self.consume("`")
                key = ""
                while self.index < len(self.text):
                    if self.text.startswith("``", self.index):
                        key += "`"
                        self.index += 2
                    elif self.text[self.index] == "`":
                        self.index += 1
                        break
                    else:
                        key += self.text[self.index]
                        self.index += 1
                else:
                    raise ValueError("Incomplete Cypher map key")
                if key in result:
                    raise ValueError("Duplicate Cypher map key")
                self.consume(":")
                result[key] = self.value()
                self.whitespace()
            self.index += 1
            return result
        value, self.index = self.decoder.raw_decode(self.text, self.index)
        return value


def read_graph(path):
    """Reconstruct a graph from the actual .cypher produced by the extractors.

    Unknown statements, modified query syntax, corrupt data and duplicate IDs
    are rejected. No database or sidecar JSON is used by the merge step.
    """
    import hashlib
    import json
    import re
    from pathlib import Path
    from config.settings import KB_ID
    from knowledge_graph.build_kb import graph_statements, validate_graph
    text = Path(path).read_text(encoding="utf-8-sig")
    prefix = "// kg-metadata "
    headers = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    if len(headers) != 1:
        raise ValueError("Expected one generated graph metadata header")
    metadata = json.loads(headers[0])
    if metadata.pop("format", None) != "diabetes-kg-v1" or metadata.get("kb_id") != KB_ID:
        raise ValueError("Unsupported graph format or KB ID")
    statements = split_statements("\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//")))
    nodes, relations = [], []
    for statement in statements:
        if not statement.startswith("UNWIND "):
            continue
        reader = LiteralReader(statement, len("UNWIND "))
        rows = reader.value()
        tail = statement[reader.index:].strip()
        if not isinstance(rows, list) or not rows:
            raise ValueError("Generated UNWIND must contain graph rows")
        match = re.match(r"AS row MERGE \(n:DiabetesKBNode:([A-Za-z][A-Za-z_]*) ", tail)
        if match:
            for row in rows:
                if not isinstance(row, dict) or set(row) != {"id", "props"}:
                    raise ValueError("Invalid generated node row")
                nodes.append({"id": row["id"], "label": match[1], "properties": row["props"]})
        elif re.search(r"MERGE \(a\)-\[r:([A-Z][A-Z_]*) ", tail):
            for row in rows:
                if not isinstance(row, dict) or set(row) != {"id", "start", "type", "end", "properties"}:
                    raise ValueError("Invalid generated relation row")
                relations.append(row)
        else:
            raise ValueError("Unsupported Cypher statement in graph input")
    graph = {**metadata, "nodes": sorted(nodes, key=lambda n: n["id"]),
             "relations": sorted(relations, key=lambda r: r["id"])}
    validate_graph(graph)
    content = {k: v for k, v in graph.items() if k != "build_id"}
    digest = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]
    if digest != graph["build_id"]:
        raise ValueError("Cypher graph checksum mismatch; regenerate the source file")
    if statements != graph_statements(graph):
        raise ValueError("Unsupported or modified Cypher query syntax")
    return graph
