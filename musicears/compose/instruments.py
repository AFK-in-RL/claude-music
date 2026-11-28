"""Instrument registry: General MIDI sound (bank, program), practical sounding range (MIDI numbers, from standard
orchestration ranges), family and whether it plays one note at a time. Ranges are guidance for checks, not limits
of the samples. Japanese instruments use the GM programs that exist (Shamisen 106, Koto 107, Shakuhachi 77, Taiko 116)
until a better sound library is installed."""
from dataclasses import dataclass, field

GM_DRUMS = {
    "kick": 36, "kick2": 35, "snare": 38, "snare2": 40, "rim": 37, "clap": 39, "hh": 42, "hihat": 42, "hho": 46,
    "pedal": 44, "crash": 49, "crash2": 57, "ride": 51, "bell": 53, "splash": 55, "china": 52,
    "tom1": 50, "tom2": 48, "tom3": 47, "tom4": 45, "floor": 43, "floor2": 41, "tamb": 54, "cowbell": 56,
    "bongo_hi": 60, "bongo_lo": 61, "conga_mute": 62, "conga_hi": 63, "conga_lo": 64, "timbale_hi": 65, "timbale_lo": 66,
    "agogo_hi": 67, "agogo_lo": 68, "cabasa": 69, "maracas": 70, "guiro": 74, "claves": 75, "wood_hi": 76, "wood_lo": 77,
    "triangle": 81, "triangle_mute": 80, "shaker": 82, "sleigh": 83, "chimes": 84,
}


@dataclass
class Instrument:
    name: str
    program: int
    lo: int
    hi: int
    family: str
    mono: bool = False
    bank: int = 0
    drums: bool = False
    drum_map: dict = field(default_factory=dict)

    def drum_key(self, name):
        if name not in self.drum_map:
            raise ValueError(f"{self.name}: unknown drum '{name}' (known: {', '.join(sorted(self.drum_map))})")
        return self.drum_map[name]


def _i(name, program, lo, hi, family, mono=False, **kw):
    return Instrument(name, program, lo, hi, family, mono, **kw)


REGISTRY = {i.name: i for i in [
    # keyboards
    _i("piano", 0, 21, 108, "keyboard"), _i("bright piano", 1, 21, 108, "keyboard"),
    _i("electric piano", 4, 28, 103, "keyboard"), _i("rhodes", 4, 28, 103, "keyboard"), _i("wurlitzer", 5, 28, 103, "keyboard"),
    _i("harpsichord", 6, 29, 89, "keyboard"), _i("clavinet", 7, 29, 96, "keyboard"), _i("celesta", 8, 60, 108, "keyboard"),
    _i("organ", 16, 36, 96, "organ"), _i("rock organ", 18, 36, 96, "organ"), _i("church organ", 19, 24, 103, "organ"),
    _i("accordion", 21, 41, 89, "organ"), _i("harmonica", 22, 60, 96, "organ", mono=True),
    # mallets
    _i("glockenspiel", 9, 79, 108, "mallet"), _i("music box", 10, 60, 96, "mallet"), _i("vibraphone", 11, 53, 89, "mallet"),
    _i("marimba", 12, 45, 96, "mallet"), _i("xylophone", 13, 65, 108, "mallet"), _i("tubular bells", 14, 60, 77, "mallet"),
    # guitars and basses
    _i("nylon guitar", 24, 40, 83, "guitar"), _i("steel guitar", 25, 40, 83, "guitar"), _i("jazz guitar", 26, 40, 86, "guitar"),
    _i("clean guitar", 27, 40, 86, "guitar"), _i("muted guitar", 28, 40, 86, "guitar"), _i("overdrive guitar", 29, 40, 86, "guitar"),
    _i("distortion guitar", 30, 40, 86, "guitar"),
    _i("upright bass", 32, 28, 67, "bass", mono=True), _i("electric bass", 33, 28, 67, "bass", mono=True),
    _i("picked bass", 34, 28, 67, "bass", mono=True), _i("fretless bass", 35, 28, 67, "bass", mono=True),
    _i("slap bass", 36, 28, 67, "bass", mono=True), _i("synth bass", 38, 24, 67, "bass", mono=True),
    _i("synth bass 2", 39, 24, 67, "bass", mono=True),
    # strings
    _i("violin", 40, 55, 96, "strings", mono=True), _i("viola", 41, 48, 88, "strings", mono=True),
    _i("cello", 42, 36, 81, "strings", mono=True), _i("contrabass", 43, 28, 67, "strings", mono=True),
    _i("tremolo strings", 44, 36, 96, "strings"), _i("pizzicato strings", 45, 28, 96, "strings"),
    _i("harp", 46, 24, 103, "strings"), _i("timpani", 47, 38, 60, "perc", mono=True),
    _i("timpani roll", 47, 38, 60, "perc", mono=True),      # held notes are rolls (sampled rolls in 'best')
    _i("strings", 48, 28, 96, "strings"), _i("slow strings", 49, 28, 96, "strings"), _i("synth strings", 50, 28, 96, "synth"),
    # string sections (General MIDI has only soloists, so the SoundFont plays the solo sound; the 'best' sound set
    # uses section samples); sections may divide, so they are not one-note instruments
    _i("violins", 40, 55, 96, "strings"), _i("violins 2", 40, 55, 96, "strings"), _i("violas", 41, 48, 88, "strings"),
    _i("cellos", 42, 36, 81, "strings"), _i("basses", 43, 28, 67, "strings"),
    _i("choir", 52, 48, 81, "voice"), _i("voice oohs", 53, 48, 81, "voice"), _i("synth voice", 54, 48, 84, "synth"),
    # a singer with lyrics (Note.lyric), synthesised by musicears.sing (SoulX-Singer); the range is the
    # shipped Mandarin prompt voice's comfortable one around its median G4; General MIDI fallback: voice oohs
    _i("singer", 53, 55, 81, "voice", mono=True),
    _i("orchestra hit", 55, 36, 84, "fx"),
    # brass
    _i("trumpet", 56, 54, 84, "brass", mono=True), _i("trombone", 57, 40, 74, "brass", mono=True),
    # no cornet samples exist here: the cornet part is a separate line with the trumpet's sound and range
    _i("cornet", 56, 54, 82, "brass", mono=True),
    _i("tuba", 58, 26, 65, "brass", mono=True), _i("muted trumpet", 59, 54, 82, "brass", mono=True),
    _i("horn", 60, 41, 77, "brass", mono=True), _i("brass section", 61, 41, 84, "brass"),
    _i("bass trombone", 57, 34, 67, "brass", mono=True),
    # brass and woodwind sections (several players: they may divide, so a part can hold a chord); General MIDI
    # plays the solo sound, the 'best' sound set section samples
    _i("trumpets", 56, 54, 84, "brass"), _i("horns", 60, 41, 77, "brass"), _i("trombones", 57, 40, 74, "brass"),
    _i("flutes", 73, 60, 96, "pipe"), _i("clarinets", 71, 50, 91, "reed"),
    _i("synth brass", 62, 36, 84, "synth"),
    # reeds and pipes
    _i("soprano sax", 64, 56, 88, "reed", mono=True), _i("alto sax", 65, 49, 80, "reed", mono=True),
    _i("tenor sax", 66, 44, 76, "reed", mono=True), _i("baritone sax", 67, 37, 68, "reed", mono=True),
    _i("oboe", 68, 58, 89, "reed", mono=True), _i("english horn", 69, 52, 81, "reed", mono=True),
    _i("bassoon", 70, 34, 75, "reed", mono=True), _i("clarinet", 71, 50, 91, "reed", mono=True),
    _i("piccolo", 72, 74, 103, "pipe", mono=True), _i("flute", 73, 60, 96, "pipe", mono=True),
    _i("recorder", 74, 72, 98, "pipe", mono=True), _i("pan flute", 75, 60, 96, "pipe", mono=True),
    _i("shakuhachi", 77, 62, 88, "pipe", mono=True), _i("whistle", 78, 72, 96, "pipe", mono=True),
    _i("ocarina", 79, 60, 84, "pipe", mono=True),
    # synths
    _i("square lead", 80, 36, 96, "synth", mono=True), _i("saw lead", 81, 36, 96, "synth", mono=True),
    _i("warm pad", 89, 36, 96, "synth"), _i("poly pad", 90, 36, 96, "synth"), _i("choir pad", 91, 36, 96, "synth"),
    _i("halo pad", 94, 36, 96, "synth"), _i("sweep pad", 95, 36, 96, "synth"),
    # Japanese / world (GM programs)
    _i("shamisen", 106, 45, 81, "japanese", mono=True), _i("koto", 107, 50, 86, "japanese"),
    _i("shinobue", 72, 69, 96, "japanese", mono=True),   # no GM shinobue: piccolo is the closest GM colour
    # taiko up to C5: patterns.taiko puts rim strokes (ka) at G4, and the sampled taiko maps drums up to A#4
    _i("taiko", 116, 36, 72, "perc"), _i("woodblock", 115, 60, 84, "perc"), _i("steel drums", 114, 60, 84, "mallet"),
    _i("sitar", 104, 48, 84, "world", mono=True), _i("banjo", 105, 48, 84, "guitar"), _i("kalimba", 108, 60, 88, "mallet"),
    # drum kits (GM/GS bank 128 presets)
    _i("drums", 0, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("room kit", 8, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("power kit", 16, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("electronic kit", 24, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("808 kit", 25, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("jazz kit", 32, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("brush kit", 40, 27, 87, "drums", bank=128, drums=True, drum_map=GM_DRUMS),
    _i("orchestra kit", 48, 27, 87, "drums", bank=128, drums=True,
       drum_map={**GM_DRUMS, "bass_drum": 36, "bass_drum2": 35, "concert_snare": 38, "cymbals": 57, "suspended": 59,
                 "timp_lo": 41, "timp_hi": 53,
                 # held notes: a snare roll for as long as the note; crescendo rolls on cymbals
                 "snare_roll": 89, "cymbal_roll": 90, "cymbal_swell": 91, "cymbal_swell_long": 92}),
]}


def get(name):
    if isinstance(name, Instrument):
        return name
    key = name.lower()
    if key not in REGISTRY:
        raise ValueError(f"unknown instrument {name!r}; known: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[key]
