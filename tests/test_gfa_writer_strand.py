import ast
import io
import pathlib
import unittest
from dataclasses import dataclass
from typing import Union


@dataclass
class _Edge:
    u: str
    u_strand: str
    v: str
    v_strand: str


def load_gfa_writer():
    src = (pathlib.Path(__file__).resolve().parent.parent / "src/eris/io.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GfaWriter")

    class _Handle:
        def __init__(self, handle):
            self._handle = handle

    mod = ast.Module(body=[cls], type_ignores=[])
    ns = {"_Handle": _Handle, "Edge": _Edge, "SeqRecord": type("SeqRecord", (), {}), "Union": Union}
    exec(compile(mod, "src/eris/io.py", "exec"), ns)
    return ns["GfaWriter"]


class TestGfaWriterStrand(unittest.TestCase):
    def test_write_edge_uses_v_strand_in_fifth_column(self):
        GfaWriter = load_gfa_writer()
        buf = io.StringIO()
        writer = GfaWriter(buf)
        writer.write(_Edge(u="contig1", u_strand="+", v="contig2", v_strand="-"))
        self.assertEqual(buf.getvalue(), "L\tcontig1\t+\tcontig2\t-\t*\n")


if __name__ == "__main__":
    unittest.main()
