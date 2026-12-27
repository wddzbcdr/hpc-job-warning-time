"""Only the Mira part of x4_tables.py: the tables of Mira in data/tables (addendum AC). usage: ak2_mira_tables.py"""
from pathlib import Path

s = (Path(__file__).resolve().parent / "x4_tables.py").read_text()
part = s[:s.index("# Marconi100")]
assert part.count("('mira','theta')") == 1
exec(compile(part.replace("('mira','theta')", "('mira',)"), "x4_tables_mira", "exec"))
