import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from looplab.store import recent

ROOT = Path("data/store-inputs")
EXAMPLE = b"""<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2"
        xmlns="http://quakeml.org/xmlns/bed/1.2"
        xmlns:catalog="http://anss.org/xmlns/catalog/0.1">
    <eventParameters>
        <event catalog:datasource="us" catalog:dataid="usTest">
            <type>earthquake</type>
            <preferredOriginID>test</preferredOriginID>
            <origin publicID="test">
                <latitude><value>-3.4567</value></latitude>
                <longitude><value>23.4</value></longitude>
                <time><value>2026-12-24T00:00:00.001Z</value></time>
                <creationInfo><agencyID>us</agencyID></creationInfo>
            </origin>
            <creationInfo><agencyID>us</agencyID></creationInfo>
        </event>
        <creationInfo>
            <agencyID>us</agencyID>
            <creationTime>2026-12-24T00:01:00.123Z</creationTime>
        </creationInfo>
    </eventParameters>
</q:quakeml>"""
ISSUED = "2026-12-24T00:01:00.123Z"
VERSION = round(datetime.fromisoformat(ISSUED).timestamp() * 1000)


class RecentTest(unittest.TestCase):
    def test_timestamp_is_the_event_not_the_revision(self):
        parsed = recent.parse(EXAMPLE, "usTest", VERSION)
        self.assertEqual(
            parsed, ("2026-12-24T00:00:00.001Z", ISSUED, "3.4567° S, 23.4000° E")
        )
        for stamp in (
            recent.BOUND,
            "2026-12-22T00:00:00.001Z",
            "2026-12-24T00:05:00.001Z",
        ):
            stale = EXAMPLE.replace(parsed[0].encode(), stamp.encode())
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                recent.parse(stale, "usTest", VERSION)
        with self.assertRaisesRegex(ValueError, "version"):
            recent.parse(EXAMPLE, "usTest", VERSION + 1)

    def test_event_identity_and_agency(self):
        for original, changed in (
            (b"usTest", b"usOther"),
            (b">us<", b">other<"),
            (b'publicID="test"', b'publicID="alternate"'),
            (b"-3.4567", b"91.1"),
            (b"23.4", b"nan"),
        ):
            with self.assertRaises(ValueError):
                recent.parse(EXAMPLE.replace(original, changed), "usTest", VERSION)

    def test_pin_integrity(self):
        self.assertEqual(len(recent.PINS), 24)
        for event, version, digest in recent.PRODUCTS:
            url, expected, license_name = recent.PINS[event + ".xml"]
            self.assertEqual(
                url,
                f"https://earthquake.usgs.gov/product/origin/{event}/us/{version}/quakeml.xml",
            )
            self.assertEqual(digest, expected)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertIn("public domain", license_name)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / next(iter(recent.PINS))).write_bytes(EXAMPLE)
            with self.assertRaisesRegex(ValueError, "Changed USGS product"):
                next(recent.facts(root))
            with (
                patch.dict(recent.SPEC, revision="changed"),
                self.assertRaisesRegex(ValueError, "checkpoint"),
            ):
                next(recent.facts(root))

    @unittest.skipUnless(
        all((ROOT / name).is_file() for name in recent.PINS),
        "Requires local USGS inputs",
    )
    def test_full_panel(self):
        rows = list(recent.facts(ROOT))
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({v for row in rows for v in (row[0], row[4])}), 48)
        self.assertEqual(len({row[5] for row in rows}), 24)
        self.assertEqual(
            Counter(row[-1]["timestamp"][:10] for row in rows),
            {"2026-12-24": 8, "2026-12-25": 8, "2026-12-26": 8},
        )
        for q, subject, pid, _, oid, answer, meta in rows:
            self.assertTrue(
                all(isinstance(v, str) for v in (q, subject, pid, oid, answer))
            )
            self.assertNotIn(answer, subject)
            self.assertRegex(q, r"^Q99[0-9]{10}$")
            self.assertRegex(oid, r"^Q99[0-9]{10}$")
            self.assertEqual(meta["split"], "post_cutoff")
            self.assertEqual(meta["namespace"], "local-usgs")
            self.assertLess(recent.BOUND, meta["timestamp"])
            self.assertLessEqual(meta["timestamp"], meta["issued"])
            self.assertIn(meta["event_id"], subject)
            self.assertEqual(meta["source"], recent.PINS[meta["event_id"] + ".xml"][0])


if __name__ == "__main__":
    unittest.main()
