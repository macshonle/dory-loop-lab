"""Offline archive-reader fixtures. No downloaded manuals required."""

import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from looplab.store import manuals

RST = r"""
.. module:: widget

.. class:: Box
           Crate

   Shared description.

   .. method:: open(mode="read", \
                    *, wait=False)
      :async:

      :class:`Box` content.

      >>> never_run()

.. function:: pack(src)
              pack(src, dst)

   Both forms.

.. currentmodule:: new.widget

.. py:function:: new.widget.latest()

   Return the latest widget.
"""

XML = b"""
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-8" Version="5.0" Date="2026-10-28">
  <Weaknesses>
    <Weakness ID="999999" Name="Sample" Status="Deprecated" Abstraction="Base" Structure="Simple">
      <Description>A  short\n    definition.</Description>
      <Related_Weaknesses>
        <Related_Weakness Nature="ChildOf" CWE_ID="12"/>
        <Related_Weakness Nature="ChildOf" CWE_ID="3"/>
        <Related_Weakness Nature="ChildOf" CWE_ID="12"/>
        <Related_Weakness Nature="PeerOf" CWE_ID="4"/>
      </Related_Weaknesses>
      <Extended_Description>OMITTED</Extended_Description>
      <Demonstrative_Examples><Description>OMITTED</Description></Demonstrative_Examples>
    </Weakness>
  </Weaknesses>
  <Categories><Category Name="OMITTED"/></Categories>
</Weakness_Catalog>
"""


class TestManuals(unittest.TestCase):
    def test_modules_classes_overloads_and_provenance(self):
        rows = list(manuals.python_rows("Doc/library/widget.rst", RST))
        self.assertEqual(
            [r[2] for r in rows],
            [
                "widget.Box",
                "widget.Crate",
                "widget.Box.open",
                "widget.pack",
                "widget.pack",
                "new.widget.latest",
            ],
        )
        _, source, _, body, meta = rows[2]
        self.assertEqual(source, "python")
        self.assertEqual(meta["signature"], 'open(mode="read", *, wait=False)')
        self.assertTrue(meta["url"].endswith("/Doc/library/widget.rst#L9"))
        self.assertIn("content.", body)
        self.assertNotIn("never_run", body)
        self.assertEqual(
            [r[4]["signature"] for r in rows[3:5]], ["pack(src)", "pack(src, dst)"]
        )
        self.assertIn("Both forms.", rows[3][3])
        self.assertIn("Both forms.", rows[4][3])

    def test_repeated_module_and_chunks(self):
        rst = (
            ".. module:: box\n\n.. class:: box\n\n.. method:: box.run(x)\n\n   "
            + "x" * 7100
        )
        rows = list(manuals.python_rows("Doc/library/box.rst", rst))[1:]
        self.assertEqual([r[4]["part"] for r in rows], [1, 2, 3])
        self.assertTrue(all(r[3].startswith("box.box.run(x)\n") for r in rows))
        self.assertTrue(all(len(r[3]) <= 3500 for r in rows))
        self.assertEqual("".join(r[3].split("\n", 1)[1] for r in rows), "x" * 7100)

    def test_defensive_fields(self):
        (row,) = manuals.cwe_rows(io.BytesIO(XML))
        self.assertEqual(
            row[:4], ("CWE-999999", "cwe", "Sample", "A short definition.")
        )
        self.assertEqual(row[4]["status"], "Deprecated")
        self.assertEqual(row[4]["parents"], ["CWE-3", "CWE-12"])
        self.assertNotIn("OMITTED", repr(row))
        with self.assertRaises(ValueError):
            list(manuals.cwe_rows(io.BytesIO(XML.replace(b"5.0", b"4.0"))))

    def test_deterministic_archives_and_no_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with tarfile.open(root / manuals.PYTHON, "w:xz") as archive:
                for path in (
                    "Doc/library/widget.rst",
                    "Doc/other/widget.rst",
                    "Lib/widget.py",
                ):
                    member = tarfile.TarInfo(f"Python-3.13.5/{path}")
                    member.size = len(RST.encode())
                    archive.addfile(member, io.BytesIO(RST.encode()))
            with zipfile.ZipFile(root / manuals.CWE, "w") as archive:
                archive.writestr("cwec_v5.0.xml", XML)
            rows = list(manuals.documents(root))
            self.assertEqual(rows, list(manuals.documents(root)))
            self.assertEqual(len(rows), 7)
            self.assertEqual(len({r[0] for r in rows}), 7)
            self.assertEqual({p.name for p in root.iterdir()}, set(manuals.PINS))
