"""The 'best' sound set: which sampled instrument plays each registry instrument, when its library is installed
(setup_sounds.py). Instruments not listed here, or whose library is missing, use the General MIDI SoundFont, as
do parts that need what the SFZ path cannot do (patch changes, bends beyond +-2 semitones; see sfz.py).

Entries: (kind, path under ext/sounds[, options]); kind "sfz" or "sf2" (options bank, program). Options come
from measurements: dev/check_library.py (key coverage, pitch per key), dev/check_transpose.py (comparison with
the General MIDI note), dev/check_latency.py (attack delay), dev/measure_short.py (staccato length).
  transpose  semitones added to every key sent (libraries mapped at written pitch)
  lo, hi     the usable sounding range
  silent     drum keys the kit does not play
  keymap     {score key: library key} for percussion libraries laid out differently from General MIDI
  short      (staccato patch, seconds): notes sounding no longer than this use the staccato patch
             (its own sample length, dev/measure_short.py); sustain patches swell slowly (the solo violin
             peaks 1.3 s after the note starts), so short notes on them come out weak and blurred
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
SONATINA = "sonatina/sso-4.0/Sonatina Symphonic Orchestra/"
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
    "violin": ("sfz", VPO + "Strings/1st-violin-SOLO-sustain.sfz", {"short": (VPO + "Strings/1st-violin-SOLO-staccato.sfz", 0.28)}),
    "viola": ("sfz", VPO + "Strings/viola-SOLO-sustain.sfz", {"short": (VPO + "Strings/viola-SOLO-staccato.sfz", 0.38)}),
    "cello": ("sfz", VPO + "Strings/cello-SOLO-sustain.sfz", {"short": (VPO + "Strings/cello-SOLO-staccato.sfz", 0.42)}),
    "contrabass": ("sfz", VPO + "Strings/bass-SOLO-sustain.sfz", {"short": (VPO + "Strings/bass-SOLO-staccato.sfz", 0.49)}),
    "violins": ("sfz", VPO + "Strings/1st-violin-SEC-sustain.sfz", {"short": (VPO + "Strings/1st-violin-SEC-staccato.sfz", 0.54)}),
    "violins 2": ("sfz", VPO + "Strings/2nd-violin-SEC-sustain.sfz", {"short": (VPO + "Strings/2nd-violin-SEC-staccato.sfz", 0.45)}),
    "violas": ("sfz", VPO + "Strings/viola-SEC-sustain.sfz", {"short": (VPO + "Strings/viola-SEC-staccato.sfz", 0.39)}),
    "cellos": ("sfz", VPO + "Strings/cello-SEC-sustain.sfz", {"short": (VPO + "Strings/cello-SEC-staccato.sfz", 0.98)}),
    "basses": ("sfz", VPO + "Strings/bass-SEC-sustain.sfz", {"short": (VPO + "Strings/bass-SEC-staccato.sfz", 0.8)}),
    "strings": ("sfz", VPO + "Strings/all-strings-SEC-sustain.sfz", {"short": (VPO + "Strings/all-strings-SEC-staccato.sfz", 0.49)}),
    "slow strings": ("sfz", VPO + "Strings/all-strings-SEC-sustain.sfz", {"short": (VPO + "Strings/all-strings-SEC-staccato.sfz", 0.49)}),
    "tremolo strings": ("sfz", VPO + "Strings/all-strings-SEC-tremolo.sfz"),
    "pizzicato strings": ("sfz", VPO + "Strings/all-strings-SEC-pizzicato.sfz"),
    "harp": ("sfz", VPO + "Strings/harp-sustain.sfz"),
    # woodwinds and brass
    "flute": ("sfz", VPO + "Woodwinds/flute-SOLO-sustain.sfz", {"short": (VPO + "Woodwinds/flute-SOLO-staccato.sfz", 0.28)}),
    "piccolo": ("sfz", VPO + "Woodwinds/piccolo-SOLO-sustain.sfz", {"short": (VPO + "Woodwinds/piccolo-SOLO-staccato.sfz", 0.3)}),
    "oboe": ("sfz", VPO + "Woodwinds/oboe-SOLO-sustain.sfz", {"short": (VPO + "Woodwinds/oboe-SOLO-staccato.sfz", 0.36)}),
    "english horn": ("sfz", VPO + "Woodwinds/english-horn-SOLO-sustain.sfz", {"short": (VPO + "Woodwinds/english-horn-SOLO-staccato.sfz", 0.4)}),
    "clarinet": ("sfz", VPO + "Woodwinds/clarinet-SOLO-sustain.sfz", {"short": (VPO + "Woodwinds/clarinet-SOLO-staccato.sfz", 0.43)}),
    "bassoon": ("sfz", VPO + "Woodwinds/bassoon-SOLO-sustain.sfz", {"short": (VPO + "Woodwinds/bassoon-SOLO-staccato.sfz", 0.41)}),
    "trumpet": ("sfz", VPO + "Brass/trumpet-SOLO-sustain.sfz", {"short": (VPO + "Brass/trumpet-SOLO-staccato.sfz", 0.33)}),
    "trombone": ("sfz", VPO + "Brass/trombone-SOLO-sustain.sfz", {"short": (VPO + "Brass/trombone-SOLO-staccato.sfz", 0.28)}),
    "tuba": ("sfz", VPO + "Brass/tuba-SOLO-sustain.sfz", {"hi": 62, "short": (VPO + "Brass/tuba-SOLO-staccato.sfz", 0.44)}),                # top keys silent
    "horn": ("sfz", VPO + "Brass/french-horn-SOLO-sustain.sfz", {"short": (VPO + "Brass/french-horn-SOLO-staccato.sfz", 0.41)}),
    "cornet": ("sfz", VPO + "Brass/trumpet-SOLO-sustain.sfz", {"short": (VPO + "Brass/trumpet-SOLO-staccato.sfz", 0.33)}),
    "brass section":("sfz", VPO + "Brass/all-brass-SEC-sustain.sfz", {"short": (VPO + "Brass/all-brass-SEC-staccato.sfz", 0.29)}),
    "bass trombone": ("sfz", VPO + "Brass/bass-trombone-SOLO-sustain.sfz", {"short": (VPO + "Brass/bass-trombone-SOLO-staccato.sfz", 0.27)}),
    "trumpets": ("sfz", VPO + "Brass/trumpet-SEC-sustain.sfz", {"short": (VPO + "Brass/trumpet-SEC-staccato.sfz", 0.29)}),
    "horns": ("sfz", VPO + "Brass/french-horn-SEC-sustain.sfz", {"short": (VPO + "Brass/french-horn-SEC-staccato.sfz", 0.4)}),
    "trombones": ("sfz", VPO + "Brass/trombone-SEC-sustain.sfz", {"short": (VPO + "Brass/trombone-SEC-staccato.sfz", 0.29)}),
    "flutes": ("sfz", VPO + "Woodwinds/flute-SEC-sustain.sfz", {"short": (VPO + "Woodwinds/flute-SEC-staccato.sfz", 0.36)}),
    "clarinets": ("sfz", VPO + "Woodwinds/clarinet-SEC-sustain.sfz", {"short": (VPO + "Woodwinds/clarinet-SEC-staccato.sfz", 0.34)}),
    "timpani roll": ("sfz", VPO + "Percussion/timpani-roll.sfz"),
    "choir": ("sfz", VPO + "Vocals/choir-MIXED-sustain.sfz"),
    # jazz and pop (Karoryfer, CC0)
    # alto sax stays on the SoundFont: every Weresax program scored as a synthesizer, not a saxophone, on its own
    # stem (INSTRUMENTS saxophone 0.0-0.4x vs 2.3x for General MIDI; eval/eval_sound_sets_stems.py)
    "baritone sax": ("sfz", "bearsax/Bear_Sax/Programs/1-solo-mono.sfz"),
    "upright bass": ("sfz", "meatbass/Meatbass/Programs/04_pizz.sfz", {"hi": 58}),   # keys above hold noises
    "electric bass": ("sfz", "growlybass/Growlybass/growlybass_clean.sfz", {"transpose": 12}),   # bass-guitar notation
    "jazz guitar": ("sfz", "shinyguitar/Shinyguitar/Programs/main.sfz"),
    # the archtop also stands in for a clean electric guitar: INSTRUMENTS guitar 2.4x on its own stem against
    # 1.8x for General MIDI (its pickup-only program electric_one was heard as a synthesizer, 0.4x)
    "clean guitar": ("sfz", "shinyguitar/Shinyguitar/Programs/main.sfz"),
    # Sonatina Symphonic Orchestra: what VPO lacks (marimba 2.4x mallet percussion vs 3.2x General MIDI, both clear).
    # Not used: its organ. Organ Combinations was recognised as an organ (3.1x) but its octave is unclear (one
    # octave above the General MIDI organ by spectrum alignment, below by pYIN; keys 24-34 are silent, probably
    # stop-selection key switches), so organs stay on the SoundFont.
    "marimba": ("sfz", SONATINA + "Percussion/Marimba Hits.sfz"),
    "harpsichord": ("sfz", SONATINA + "Harpsichord/Harpsichord 8'.sfz"),
    "drums": ("sfz", "bigrusty/Programs/01-full.sfz", {"silent": [70, 77]}),
    "room kit": ("sfz", "bigrusty/Programs/01-full.sfz", {"silent": [70, 77]}),
    "power kit": ("sfz", "bigrusty/Programs/01-full.sfz", {"silent": [70, 77]}),
    "jazz kit": ("sfz", "virtuosity/Programs/02-full-kit.sfz", {"silent": [84]}),
    # orchestral percussion: VPO's concert bass drum, snare (alternating hands) and clash cymbals (piatti) are not
    # laid out like General MIDI, so the score's keys are mapped (sample names per key read from the SFZ). Rolls
    # and swells (envelopes from dev/probe_rolls.py): snare roll 57 steady while held; cymbal roll 60 and
    # suspended-cymbal swells 65 / 67 are crescendos peaking about 1.5 s and 3.75 s after the note starts
    "orchestra kit": ("sfz", VPO + "Percussion/bassdrum-snare-cymbals.sfz",
                      {"keymap": {36: 36, 35: 38, 38: 49, 40: 54, 57: 61, 49: 66, 59: 68, 52: 63,
                                  89: 57, 90: 60, 91: 65, 92: 67}}),
    "brush kit":("sfz", "swirly/Programs/Full_kit.sfz", {"silent": [62, 67, 74, 75, 76, 77, 80, 81, 82, 83, 84]}),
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
    if "short" in out:
        sp = os.path.join(SOUNDS, out["short"][0])
        out["short"] = (sp, out["short"][1]) if os.path.exists(sp) else None
    return out
