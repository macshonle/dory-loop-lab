"""Post-checkpoint observations from versioned U.S. Geological Survey origins."""

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ..fetch import SPEC

# HF timestamp of the exact MLX commit, an upper bound on the training cutoff.
CHECKPOINT = "af684721c4ab7e71eb63fb60b70146f2faae8aa5"
BOUND = "2026-12-23T10:53:04.000Z"
LICENSE = "U.S. public domain (U.S. Geological Survey)"
BASE = "https://earthquake.usgs.gov/product/origin"
CAT = "{http://anss.org/xmlns/catalog/0.1}"
BED = "{http://quakeml.org/xmlns/bed/1.2}"

# Event ID, USGS product version (Unix milliseconds), provider SHA-256 in hex.
PRODUCTS = (
    (
        "us7000u88z",
        1798078679040,
        "d72cacd101144d1922aa0292b4c607b5ab3144858f00274ee0c1f4c2bc767e87",
    ),
    (
        "us7000u890",
        1798079329040,
        "2054d11ce87554f5e47ba8c3fc4c3ef19a1a830623038f9980925144cc13b9ee",
    ),
    (
        "us7000u89g",
        1798086148040,
        "d0ddd979de2e2f9e7ad3b3dd3f4e3c801fd81226d0733adc98e02b0251ae757f",
    ),
    (
        "us7000u89s",
        1798090718040,
        "3c03b66350605e961cb54732f5627ba15ba3f9fa585290bed352ee0024772c01",
    ),
    (
        "us7000u89z",
        1798092810040,
        "88d05da35c2644d3bd0ad5c54bdbc8de53085810773929349baa6db9b6889f9e",
    ),
    (
        "us7000u8a6",
        1798097169040,
        "514ab4c09525b1cd3891dbc951e2d943baf517c0d76ef543427ae1300431c4c2",
    ),
    (
        "us7000u8ac",
        1798100727040,
        "389320daf9b8792aa258cf05c979a62e2b9e99f79c9161a9e29bd0ad1a954e09",
    ),
    (
        "us7000u8b6",
        1798117645040,
        "15c7dc1d091aa034358e4fc45a359c08f03df348aae4d65896773be95c2c8758",
    ),
    (
        "us7000u8ek",
        1798168165040,
        "b4de09447772302cdf35f3c3a798d017426c46647766bba8fb2f5bbe0ea1bee2",
    ),
    (
        "us7000u8ep",
        1798172101040,
        "a0f19834b4f4cd396e8ed30eedb2e588bc75c13b6512a6410b8a65a7e6d576de",
    ),
    (
        "us7000u8fv",
        1798191196040,
        "fd11fe878bfb2ccda4e5e3096c0a2009019ee5c94376da1bb27af5457dc7184a",
    ),
    (
        "us7000u8gw",
        1798200329040,
        "bb2fe5147a8609845a30eabad37a84d9e03a2a9f8d0bf9b13335ed9bf62f72d1",
    ),
    (
        "us7000u8tw",
        1798376526040,
        "7bafb842b592c1356928b5bebfe35d06b2c7d8d76f2cc96a7d7b01a4c3e8267c",
    ),
    (
        "us7000u8hq",
        1798231677040,
        "6b267e188bdd7b9c2bb3c5bec132eef6bc4b0be22b3665db8c8531a6cbf43de2",
    ),
    (
        "us7000u8i2",
        1798213737040,
        "d0b4f2ee627a8b606b2f846ebc2c70d13be2e668747a770505873d43030d8697",
    ),
    (
        "us7000u8jv",
        1798236300040,
        "fa5328da4fe93e90f37cb75868d1104050ca2f9299238e4c1ef3b4d270fbbaf7",
    ),
    (
        "us7000u8kr",
        1798333591040,
        "8631f1a0b8de047736088e7d43a964f27f87dd49271b433da5af41f0dda793d1",
    ),
    (
        "us7000u8l1",
        1798255455040,
        "6807d19faaee3c8ade9dc0bbb5ee202ad022caaa44eef2ed907dc25fead06358",
    ),
    (
        "us7000u8ly",
        1798269563040,
        "7cf4c529ea16e0b75c3b70e607d7ca502f22b887dc1b96e58491382fa93eb5a4",
    ),
    (
        "us7000u8mi",
        1798272516040,
        "656e3b9092bde60e6f59f9d39eed799ea6416e4de0b0f4e30697135d342524bb",
    ),
    (
        "us7000u8mn",
        1798277542040,
        "3eb5590c5b38fe2dfbade989ebc5dafc4c7fbb86c5fdb22db94032075b1a35e5",
    ),
    (
        "us7000u8mq",
        1798276670040,
        "7c0228150c063711ed318782227ba3c1f0d8137f5873d97f10794b8560e376d6",
    ),
    (
        "us7000u8nl",
        1798298105040,
        "5a04d3f1d22b7f15c644d0c1a11d43018ca4d69779e70361a507945b29346a87",
    ),
    (
        "us7000u8pf",
        1798319854040,
        "edbf35d3ac8580eb84819de5e4f5fe542aa138d1187bf73d50675a069592caf7",
    ),
)
PINS = {
    f"{event}.xml": (f"{BASE}/{event}/us/{version}/quakeml.xml", digest, LICENSE)
    for event, version, digest in PRODUCTS
}


def local_id(label):
    """Opaque IDs keep subject and answer independent of the product list order."""
    return f"Q99{int.from_bytes(sha256(label.encode()).digest()[:4], 'big'):010d}"


def parse(raw, event_id, version):
    params = ET.fromstring(raw).find(BED + "eventParameters")
    if params is None or len(params.findall(BED + "event")) != 1:
        raise ValueError("Expected one event")
    event = params.find(BED + "event")
    origin = event.find(BED + "origin")
    if (
        event.get(CAT + "dataid") != event_id
        or event.get(CAT + "datasource") != "us"
        or event.findtext(BED + "type") != "earthquake"
        or origin is None
        or origin.get("publicID") != event.findtext(BED + "preferredOriginID")
        or any(
            node.findtext(f"{BED}creationInfo/{BED}agencyID") != "us"
            for node in (params, event, origin)
        )
    ):
        raise ValueError("Expected the USGS preferred origin for the pinned event")
    timestamp = origin.findtext(f"{BED}time/{BED}value", "")
    issued = params.findtext(f"{BED}creationInfo/{BED}creationTime", "")
    if (
        not timestamp.endswith("Z")
        or not issued.endswith("Z")
        or not datetime.fromisoformat(BOUND)
        < datetime.fromisoformat(timestamp)
        <= datetime.fromisoformat(issued)
        or datetime.fromisoformat(issued) != datetime.fromtimestamp(version / 1000, UTC)
    ):
        raise ValueError("Event must follow checkpoint and match the product version")
    coordinates = []
    for field, limit, directions in (("latitude", 90, "NS"), ("longitude", 180, "EW")):
        degrees = float(origin.findtext(f"{BED}{field}/{BED}value", ""))
        if not -limit <= degrees <= limit:
            raise ValueError(f"Invalid {field}")
        coordinates.append(f"{abs(degrees):.4f}° {directions[degrees < 0]}")
    return timestamp, issued, ", ".join(coordinates)


def facts(root: Path):
    """Emit 24 facts with local IDs and provenance. No network access."""
    if SPEC["revision"] != CHECKPOINT:
        raise ValueError("Recheck the time split for the changed checkpoint")
    seen = set()
    for event, version, digest in PRODUCTS:
        name = f"{event}.xml"
        raw = (root / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Changed USGS product {name}")
        timestamp, issued, answer = parse(raw, event, version)
        subject = f"USGS earthquake {event} at {timestamp[:19].replace('T', ' ')} UTC"
        qid, obj = local_id(event), local_id(answer)
        if qid == obj or qid in seen or obj in seen:
            raise ValueError("Repeated event or epicenter in the time split")
        seen.update((qid, obj))
        meta = {
            "split": "post_cutoff",
            "namespace": "local-usgs",
            "timestamp": timestamp,
            "issued": issued,
            "checkpoint_bound": BOUND,
            "event_id": event,
            "source": PINS[name][0],
            "sha256": digest,
            "license": LICENSE,
        }
        yield (
            qid,
            subject,
            "P990000001",
            "reported epicenter (latitude, longitude)",
            obj,
            answer,
            meta,
        )
