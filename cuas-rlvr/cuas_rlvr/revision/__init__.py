"""Analyses added in the revision of the article (IEEE Access, resubmission of Access-2026-60007).

Run from cuas-rlvr/ (data/ links to ../cuas-gym/data):
    python3 -m cuas_rlvr.revision.tile2          # distant tile: Table 12
    python3 -m cuas_rlvr.revision.rationale      # rationale check: Table 13
    python3 -m cuas_rlvr.revision.sensitivity all  # modeling assumptions: Table 14 (about 1 h on two cores)
    python3 -m cuas_rlvr.revision.two_level      # two-level bootstrap: Table 15
    python3 -m cuas_rlvr.revision.imitation      # overlap with the reference and site choices (Section VI-B)
    python3 -m cuas_rlvr.revision.probes         # probes of Table 7 for all 7B seeds
    python3 -m cuas_rlvr.revision.noise          # noisy stated ranges: Table 7C
    python3 -m cuas_rlvr.revision.extras         # overlap of region B, altitude, terrain descriptors, matrix timing
"""
