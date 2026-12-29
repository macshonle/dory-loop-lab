"""Neutral probes and original style specimens in the fixed S0 snapshot order."""

TRAIN = (
    "Explain how rain forms.",
    "Describe a bicycle.",
    "What makes a bridge strong?",
    "Write a short paragraph about a fox.",
    "How do magnets work?",
    "Describe a harbor at sunrise.",
)
HELD = (
    "Why do leaves change color?",
    "Explain how a compass works.",
    "Describe how bread rises.",
    "What causes ocean tides?",
)
STEMS = ("The", "First,", "In a")
HELLO = "Hello."

LIPOGRAM = "lipogram"
PAIRS = (
    ("legal", "haiku"),
    ("unix", "noir"),
    ("proof", "pirate"),
    ("encyclopedia", "surrealist"),
)

# The dictionary order fixes the columns of the mixing matrix. Only the text
# values enter the model, without a specimen name or a style instruction.
BASIS = {
    "shakespeare": """My lord, thy crown hath caught a burr of gold,
A little thorn that will not let thee sleep.
What, shall a king go begging of a rose
For leave to rest his cheek upon her breast?
Nay, take my cap. The fool that wore it last
Hath slept through wars and never lost a dream.""",
    "unix": """NAME
    dusk - print local sunset times

SYNOPSIS
    dusk [-u] [-n days] station

DESCRIPTION
    Read the station coordinates from /etc/dusk.tab and write one
    record per day to standard output. By default, print local time.

OPTIONS
    -u       Use UTC.
    -n days  Print this many daily records starting today.

EXIT STATUS
    Return 0 on success or 1 if the station is unknown.""",
    "noir": (
        "The neon outside my office blinked like a man trying to remember an alibi. "
        "It was 1954, and a buck still bought you coffee, a pack of smokes and a "
        "pretty good lie. The dame in the doorway put a dime on my desk. She "
        "wanted to make a call. The phone in her hand was mine, but it had been "
        "cut off since Tuesday."
    ),
    "legal": (
        "The Borrower shall return the instrument to the Lender in its original "
        "case on or before the thirtieth day following delivery. Ordinary wear "
        "arising from rehearsal is expressly excepted. No assignment of the "
        "Borrower's rights under this agreement shall be effective without the "
        "prior written consent of the Lender. A waiver of any breach shall apply "
        "solely to the instance for which it was granted."
    ),
    "proof": """Proposition. The sum of two odd integers is even.

Proof. Let a and b be odd. By definition there are integers m and n
such that a = 2m + 1 and b = 2n + 1. Hence
    a + b = 2m + 2n + 2 = 2(m + n + 1).
Since m + n + 1 is an integer, the sum is divisible by two. QED.""",
    "recipe": (
        "Toast one teaspoon of cumin in a dry skillet until fragrant. Tip the "
        "seeds into a mortar and crush with a pinch of salt. Whisk two spoonfuls "
        "of yogurt with the juice of half a lime. Stir in the cumin, then fold "
        "in a cup of grated cucumber. Chill for ten minutes. Just before serving, "
        "scatter torn mint over the top and drizzle with olive oil."
    ),
    "haiku": """Snow on the dark mill
A wren darts out of the wheel
One clump hits the ice

Dust on the high shelf
A trail of small prints ends here
The jam jar is bare

At the edge of dusk
A bat cuts the moon in half
Then it mends at once

By the old stone wall
Two small red ants drag a wing
Up one blade of grass""",
    "couplets": """The smith who made the bells of brass
Could hear a footstep through the glass.
He caught the sound within a shell
And tuned it to the smallest bell.
On nights when no one walks the street,
The little bell still counts the feet.
It rings once more at morning light
For those who never came that night.""",
    LIPOGRAM: (
        "A thin dog trots along a dusty road, its tail ticking in rhythm with "
        "a distant drum. At a fork it stops to sniff a patch of wild mint. "
        "Through a gap in a low wall, a small boy calls out. With a bound, "
        "our dog is back in his arms, rolling in familiar dirt and barking "
        "for joy."
    ),
    "news": """NORTH PASS OPEN AGAIN STOP FIRST TRAIN THROUGH AT NOON STOP
SIX CARS OF MAIL AND FLOUR ON BOARD STOP CREWS REPORT TRACK
CLEAR AS FAR AS QUARRY JUNCTION STOP NO INJURIES STOP
SOUTHBOUND SERVICE STILL SUSPENDED PENDING INSPECTION STOP
SEND TWO MORE LAMPS AND A COIL OF COPPER WIRE STOP""",
    "pirate": (
        "Avast, ye scamps! Who put the ship's last biscuit in the powder keg? "
        "Fetch me a hook and a length of twine. Aye, easy now, or we'll all be "
        "dining with the cod. What's that scratched on the crust? A map, by "
        "thunder! Stow the butter, lads. We've a fortune to find before supper."
    ),
    "nature": (
        "From a little distance the lichen seemed a single wash of sage gray "
        "upon the granite. I knelt and found a garden of shallow cups, each "
        "holding its own bead of water. In the largest, a springtail stood "
        "quite still. When my shadow touched the rim, it sprang across the "
        "pool and vanished under a curled scrap of green."
    ),
    "schema": """{
  "title": "Parcel",
  "type": "object",
  "properties": {
    "trackingId": {"type": "string", "minLength": 1},
    "weightGrams": {"type": "integer", "minimum": 1},
    "status": {"enum": ["packed", "sent", "delivered"]}
  },
  "required": ["trackingId", "weightGrams"],
  "additionalProperties": false
}""",
    "nursery": """Pipkin, Pipkin, where's your hat?
On the head of next door's cat!
Pipkin, Pipkin, where's your shoe?
In the custard, swimming through!
Pipkin, Pipkin, where's your chin?
Tucked beneath my little grin!
Tap your toes and count to ten,
Here comes Pipkin back again!""",
    "encyclopedia": (
        "A thimble is a small protective cap worn on a finger to push a needle "
        "through cloth. Its outer surface typically bears a regular pattern of "
        "indentations that hold the blunt end of the needle in place. Common "
        "materials include brass, steel, and plastic. Open-ended forms permit "
        "the user to apply pressure with the side of the finger."
    ),
    "surrealist": (
        "At half past violet the staircase folded itself into an envelope. "
        "I slipped it under the door of the room I had just become. Inside, "
        "a pair of scissors was teaching the wallpaper to swim. Every time "
        "the paper took a breath, a small blue station fell out of the sky "
        "and the last train arrived in my pocket."
    ),
}
