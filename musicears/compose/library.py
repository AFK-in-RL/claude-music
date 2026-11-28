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


# level of each performance patch at these CC1 values, dB against the sustain patch it replaces (velocity 100,
# dev/perf_cc1_map.py); sfz turns a written dynamic into the CC1 giving the gain path's level below the top
PERF_CC1_POINTS = (0, 16, 32, 48, 64, 80, 96, 112, 127)
PERF_CC1_LEVELS = {
    "1st-violin-SOLO-PERF.sfz": [-36.0, -31.7, -27.4, -23.2, -18.9, -14.6, -10.3, -6.0, -2.0],
    "viola-SOLO-PERF.sfz": [-35.8, -31.5, -27.3, -23.0, -18.7, -14.5, -10.2, -5.9, -1.9],
    "cello-SOLO-PERF.sfz": [-36.0, -31.7, -27.4, -23.2, -18.9, -14.6, -10.3, -6.0, -2.0],
    "bass-SOLO-PERF.sfz": [-38.0, -33.7, -29.5, -25.1, -20.9, -16.6, -12.3, -8.0, -4.0],
    "1st-violin-SEC-PERF.sfz": [-35.0, -30.7, -26.4, -22.2, -18.0, -13.7, -9.5, -5.3, -1.3],
    "2nd-violin-SEC-PERF.sfz": [-32.9, -28.8, -24.5, -20.3, -16.1, -11.9, -7.7, -3.5, 0.4],
    "viola-SEC-PERF.sfz": [-35.6, -31.3, -27.0, -22.7, -18.4, -14.1, -9.8, -5.5, -1.5],
    "cello-SEC-PERF.sfz": [-35.9, -31.6, -27.3, -23.1, -18.9, -14.6, -10.3, -6.1, -2.1],
    "bass-SEC-PERF.sfz": [-33.9, -29.6, -25.3, -21.0, -16.8, -12.6, -8.3, -4.0, -0.0],
    "all-strings-SEC-PERF.sfz": [-36.7, -32.2, -27.6, -23.2, -18.8, -15.2, -10.8, -6.3, -2.1],
    "flute-SOLO-PERF.sfz": [-31.8, -28.2, -24.5, -20.9, -17.2, -13.6, -10.0, -6.3, -2.9],
    "piccolo-SOLO-PERF.sfz": [-31.0, -27.3, -23.6, -19.9, -16.2, -12.5, -8.9, -5.2, -1.8],
    "oboe-SOLO-PERF.sfz": [-30.9, -27.2, -23.6, -19.9, -16.3, -12.6, -9.0, -5.3, -1.9],
    "english-horn-SOLO-PERF.sfz": [-31.0, -27.4, -23.8, -20.2, -16.6, -13.0, -9.3, -5.7, -2.3],
    "clarinet-SOLO-PERF.sfz": [-20.7, -17.1, -13.4, -9.8, -6.1, -2.5, 1.2, 4.8, 8.3],
    "bassoon-SOLO-PERF.sfz": [-29.2, -25.6, -21.9, -18.3, -14.6, -11.0, -7.3, -3.7, -0.3],
    "trumpet-SOLO-PERF.sfz": [-26.9, -23.9, -20.8, -19.6, -18.2, -15.9, -12.1, -7.4, -3.0],
    "trombone-SOLO-PERF.sfz": [-26.0, -23.0, -20.0, -18.4, -17.0, -15.5, -13.6, -10.8, -7.2],
    "tuba-SOLO-PERF.sfz": [-28.0, -25.0, -22.0, -18.9, -15.9, -12.9, -9.9, -6.8, -4.0],
    "french-horn-SOLO-PERF.sfz": [-19.9, -16.9, -13.9, -12.8, -11.3, -9.4, -10.3, -11.2, -5.7],
    "all-brass-SEC-PERF.sfz": [-28.3, -25.3, -22.3, -21.0, -19.6, -17.5, -13.9, -9.4, -4.9],
    "bass-trombone-SOLO-PERF.sfz": [-29.0, -25.5, -22.0, -18.4, -14.9, -11.4, -7.9, -4.4, -1.0],
    "trumpet-SEC-PERF.sfz": [-29.5, -26.4, -23.4, -21.6, -19.3, -16.1, -12.2, -7.8, -3.8],
    "french-horn-SEC-PERF.sfz": [-23.3, -20.3, -17.3, -15.1, -12.8, -10.2, -7.2, -3.9, -0.6],
    "trombone-SEC-PERF.sfz": [-30.6, -27.6, -24.5, -23.0, -20.6, -17.2, -12.8, -8.1, -3.9],
    "flute-SEC-PERF.sfz": [-32.0, -28.2, -24.5, -20.7, -17.1, -13.4, -9.8, -6.1, -2.7],
    "clarinet-SEC-PERF.sfz": [-33.0, -29.4, -25.8, -22.1, -18.5, -14.9, -11.3, -7.7, -4.3],
    "choir-MIXED-PERF.sfz": [-25.6, -22.6, -19.6, -16.6, -13.5, -10.5, -7.5, -4.5, -1.6],
}


# lowest velocity at which each performance patch speaks about as fast as it can (dev/perf_velocity.py: attack
# within max(100 ms, 1.3 x its attack at velocity 127)); the 'perf' sound set raises softer notes to it
PERF_FAST_VEL = {
    "1st-violin-SOLO-PERF.sfz": 60, "viola-SOLO-PERF.sfz": 64, "cello-SOLO-PERF.sfz": 60, "bass-SOLO-PERF.sfz": 56,
    "1st-violin-SEC-PERF.sfz": 110, "2nd-violin-SEC-PERF.sfz": 80, "viola-SEC-PERF.sfz": 30, "cello-SEC-PERF.sfz": 80,
    "bass-SEC-PERF.sfz": 90, "all-strings-SEC-PERF.sfz": 100, "flute-SOLO-PERF.sfz": 90, "piccolo-SOLO-PERF.sfz": 60,
    "oboe-SOLO-PERF.sfz": 64, "english-horn-SOLO-PERF.sfz": 90, "clarinet-SOLO-PERF.sfz": 60,
    "bassoon-SOLO-PERF.sfz": 60, "trumpet-SOLO-PERF.sfz": 60, "trombone-SOLO-PERF.sfz": 80, "tuba-SOLO-PERF.sfz": 68,
    "french-horn-SOLO-PERF.sfz": 60, "all-brass-SEC-PERF.sfz": 60, "bass-trombone-SOLO-PERF.sfz": 100,
    "trumpet-SEC-PERF.sfz": 60, "french-horn-SEC-PERF.sfz": 60, "trombone-SEC-PERF.sfz": 60, "flute-SEC-PERF.sfz": 90,
    "clarinet-SEC-PERF.sfz": 68, "choir-MIXED-PERF.sfz": 56,
}


def source(name, sound="best"):
    """{"kind", "path", "transpose", "lo", "hi"[, "bank", "program"]} for this instrument in the given sound
    set, or None for the General MIDI SoundFont. Sound sets: "best", and "perf": the same, except that Virtual
    Playing Orchestra sustain patches are replaced by their performance (PERF) versions where one exists:
    sustain and staccato samples in one patch, velocity sets the attack, the mod wheel the dynamics
    (expression "cc1"; brass sections also brighten with it). Measured with dev/probe_perf.py."""
    if sound not in ("best", "perf") or name not in BEST:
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
    if sound == "perf" and "Virtual-Playing-Orchestra3" in p and p.endswith("-sustain.sfz"):
        pp = p[:-len("-sustain.sfz")] + "-PERF.sfz"
        if os.path.exists(pp):
            # amp_veltrack 100: the patches ship with 60, which squeezes velocity 60 to -5.5 dB against 127
            # (-10 to -15 dB in the sustain patches), so a soft trio came out 5 LU louder than written
            # (.scratch probe, 2026-11); floor capped at 80: string sections stay near 240 ms at 80 anyway
            out.update({"path": pp, "short": None, "expression": "cc1", "rewrite": {"amp_veltrack": 100},
                        "vel_floor": min(80, PERF_FAST_VEL.get(os.path.basename(pp), 64))})
            if os.path.basename(pp) in PERF_CC1_LEVELS:
                out["cc1_curve"] = (PERF_CC1_POINTS, PERF_CC1_LEVELS[os.path.basename(pp)])
    return out
