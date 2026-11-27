"""The 'best' sound set: which sampled instrument plays each registry instrument, when its library is installed
(setup_sounds.py). Instruments not listed here, or whose library is missing, use the General MIDI SoundFont, as
do parts that need what the SFZ path cannot do (patch changes, bends beyond +-2 semitones; see sfz.py).

Entries: (kind, path under ext/sounds[, options]); kind "sfz" or "sf2" (options bank, program). Options come
from measurements: dev/check_library.py (key coverage, pitch per key), dev/check_transpose.py (comparison with
the General MIDI note), dev/check_latency.py (attack delay).
  transpose  semitones added to every key sent (libraries mapped at written pitch)
  lead_ms    move the part earlier by this many ms (none set: see the note on attack delays below)
  lo, hi     the usable sounding range
  silent     drum keys the kit does not play
A part with notes outside the range or on a silent key is rendered from the SoundFont.
"""
import os
from musicears.paths import SOUNDS

# Attack delays (dev/check_latency.py): VPO sustain patches reach -12 dB of their peak 100-230 ms after the note
# starts (bow and breath attacks), against 10-70 ms for the SoundFont. No lead is applied: transcribed by YourMT3
# (dev/calibrate_lead.py) their onsets fall within 30 ms of the SoundFont's, i.e. the notes start on time and
# take longer to reach full level; moving them earlier by the -12 dB delay made the melody check fail.
VPO = "vpo/Virtual-Playing-Orchestra3/"
SALAMANDER = "salamander/SalamanderGrandPiano-SFZ+FLAC-V3+20200602/SalamanderGrandPiano-V3+20200602.sfz"
BEST = {
    # keyboards and mallets
    "piano": ("sfz", SALAMANDER),
    "bright piano": ("sfz", SALAMANDER),
    "celesta": ("sfz", VPO + "Keys/celesta.sfz"),
    "glockenspiel": ("sfz", VPO + "Percussion/glockenspiel.sfz"),
    "xylophone": ("sfz", VPO + "Percussion/xylophone.sfz", {"transpose": -12}),     # keys sound an octave up
    "vibraphone": ("sfz", VPO + "Percussion/vibraphone-auto-damp.sfz"),
    "tubular bells": ("sfz", VPO + "Percussion/tubular-bells.sfz"),
    "timpani": ("sfz", VPO + "Percussion/timpani-hit.sfz"),
    # orchestral strings: single names are soloists, plural names are sections
    "violin": ("sfz", VPO + "Strings/1st-violin-SOLO-sustain.sfz"),
    "viola": ("sfz", VPO + "Strings/viola-SOLO-sustain.sfz"),
    "cello": ("sfz", VPO + "Strings/cello-SOLO-sustain.sfz"),
    "contrabass": ("sfz", VPO + "Strings/bass-SOLO-sustain.sfz"),
    "violins": ("sfz", VPO + "Strings/1st-violin-SEC-sustain.sfz"),
    "violins 2": ("sfz", VPO + "Strings/2nd-violin-SEC-sustain.sfz"),
    "violas": ("sfz", VPO + "Strings/viola-SEC-sustain.sfz"),
    "cellos": ("sfz", VPO + "Strings/cello-SEC-sustain.sfz"),
    "basses": ("sfz", VPO + "Strings/bass-SEC-sustain.sfz"),
    "strings": ("sfz", VPO + "Strings/all-strings-SEC-sustain.sfz"),
    "slow strings": ("sfz", VPO + "Strings/all-strings-SEC-sustain.sfz"),
    "tremolo strings": ("sfz", VPO + "Strings/all-strings-SEC-tremolo.sfz"),
    "pizzicato strings": ("sfz", VPO + "Strings/all-strings-SEC-pizzicato.sfz"),
    "harp": ("sfz", VPO + "Strings/harp-sustain.sfz"),
    # woodwinds and brass
    "flute": ("sfz", VPO + "Woodwinds/flute-SOLO-sustain.sfz"),
    "piccolo": ("sfz", VPO + "Woodwinds/piccolo-SOLO-sustain.sfz"),
    "oboe": ("sfz", VPO + "Woodwinds/oboe-SOLO-sustain.sfz"),
    "english horn": ("sfz", VPO + "Woodwinds/english-horn-SOLO-sustain.sfz"),
    "clarinet": ("sfz", VPO + "Woodwinds/clarinet-SOLO-sustain.sfz"),
    "bassoon": ("sfz", VPO + "Woodwinds/bassoon-SOLO-sustain.sfz"),
    "trumpet": ("sfz", VPO + "Brass/trumpet-SOLO-sustain.sfz"),
    "trombone": ("sfz", VPO + "Brass/trombone-SOLO-sustain.sfz"),
    "tuba": ("sfz", VPO + "Brass/tuba-SOLO-sustain.sfz", {"hi": 62}),                # top keys silent
    "horn": ("sfz", VPO + "Brass/french-horn-SOLO-sustain.sfz"),
    "brass section": ("sfz", VPO + "Brass/all-brass-SEC-sustain.sfz"),
    "choir": ("sfz", VPO + "Vocals/choir-MIXED-sustain.sfz"),
    # jazz and pop (Karoryfer, CC0)
    # alto sax stays on the SoundFont: every Weresax program scored as a synthesizer, not a saxophone, on its own
    # stem (INSTRUMENTS saxophone 0.0-0.4x vs 2.3x for General MIDI; eval/eval_sound_sets_stems.py)
    "baritone sax": ("sfz", "bearsax/Bear_Sax/Programs/1-solo-mono.sfz"),
    "upright bass": ("sfz", "meatbass/Meatbass/Programs/04_pizz.sfz", {"hi": 58}),   # keys above hold noises
    "electric bass": ("sfz", "growlybass/Growlybass/growlybass_clean.sfz", {"transpose": 12}),   # bass-guitar notation
    "jazz guitar": ("sfz", "shinyguitar/Shinyguitar/Programs/main.sfz"),
    "drums": ("sfz", "bigrusty/Programs/01-full.sfz", {"silent": [70, 77]}),
    "room kit": ("sfz", "bigrusty/Programs/01-full.sfz", {"silent": [70, 77]}),
    "power kit": ("sfz", "bigrusty/Programs/01-full.sfz", {"silent": [70, 77]}),
    "jazz kit": ("sfz", "virtuosity/Programs/02-full-kit.sfz", {"silent": [84]}),
    "brush kit": ("sfz", "swirly/Programs/Full_kit.sfz", {"silent": [62, 67, 74, 75, 76, 77, 80, 81, 82, 83, 84]}),
    # Japanese
    # yukishami: keys 45-47 silent. pYIN and torchcrepe reported octave jumps on some keys, but the spectra show
    # the nominal fundamental present on every key (weak below E4: the 2nd-4th harmonics dominate, as on a real
    # shamisen) and identical notes were tracked differently in different runs, so those were tracker errors;
    # individual samples are up to about 30 cents off (recorded instrument)
    "shamisen": ("sf2", "shamisen/yukishami20v1.sf2", {"bank": 0, "program": 0, "lo": 48}),
    "taiko": ("sfz", "taiko/Libraries/Floe Ports - Taiko Drums/SCC Taiko Drums.sfz"),
}


def source(name, sound="best"):
    """{"kind", "path", "transpose", "lo", "hi"[, "bank", "program"]} for this instrument in the given sound
    set, or None for the General MIDI SoundFont."""
    if sound != "best" or name not in BEST:
        return None
    e = BEST[name]
    p = os.path.join(SOUNDS, e[1])
    if not os.path.exists(p):
        return None
    out = {"kind": e[0], "path": p, "transpose": 0, "lo": 0, "hi": 127}
    out.update(e[2] if len(e) > 2 else {})
    return out
