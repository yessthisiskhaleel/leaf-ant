"""Compact records carrying explicit scope tags and an optional alias directory."""
import re


SCOPE = re.compile(r"\b[A-Z][A-Z0-9]{1,11}-[0-9]{3,8}\b")
ENTRY = re.compile(r"^\[([^\]]+)\]\s*(.*)$")
MAPPING = re.compile(r"^([^\s=]+)\s*=\s*(.+)$")


def extract_scoped_evidence(state: str, instructions: str, *, expand_aliases: bool = True) -> str:
    """Keep all tagged records for the one requested scope and expand its unambiguous aliases.

    Intended for a register in which every decision and directory row carries its scope.
    The caller must send unstructured or cross-scope reasoning tasks to the full reader.
    """
    scopes = set(SCOPE.findall(instructions))
    if len(scopes) != 1:
        return state
    scope = scopes.pop()
    aliases, entries = {}, []
    for line in state.splitlines():
        record = ENTRY.fullmatch(line)
        if record is None or record[1] != scope:
            continue
        mapping = MAPPING.fullmatch(record[2])
        if mapping is None:
            entries.append(record[2])
        else:
            key, value = mapping.groups()
            if key in aliases and aliases[key] != value:
                return state
            aliases[key] = value
    if not entries or not aliases:
        return state
    if expand_aliases:
        pattern = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(k) for k in sorted(aliases, key=len, reverse=True)) + r")(?![\w-])")
        entries = [pattern.sub(lambda m: f"{m[0]} ({aliases[m[0]]})", entry) for entry in entries]
    directory = [f"{key} = {value}" for key, value in aliases.items()]
    return "\n".join([f"Records for {scope}", *directory, *entries])
