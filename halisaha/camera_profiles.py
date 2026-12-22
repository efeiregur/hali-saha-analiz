"""Calibration shared by the two fixed recordings and the paired analysis."""

import re

CAMERAS = {
    "full_match_cam1": 1,
    "full_match_cam2": 2,
    # Both clips were cut from camera 2. The final digit is the clip number.
    "ekspres hali saha video 1": 2,
    "ekspres hali saha video 2": 2,
}


def camera_number(stem):
    name = stem.lower().replace("ı", "i")
    clip = re.fullmatch(r"(full_match_cam[12])_\d+m[0-5]\ds-\d+m[0-5]\ds", name)
    return CAMERAS.get(clip[1] if clip else name)

# Corners, halfway line, posts, penalty boxes on the 1280x720 preview.
MARKS = [(0,0),(1,0),(1,1),(0,.5),(1,.5),(.4,0),(.6,0),(.4,1),
         (.25,.165),(.75,.165),(.25,.835),(.75,.835),(.25,1)]
PIXELS = {
    1: [(54,163),(427,47),(1237,282),(91,275),(695,98),(196,105),(274,81),
        (1130,521),(165,145),(380,77),(603,433),(977,236),(1037,674)],
    2: [(78,222),(444,81),(1260,248),(122,331),(726,106),(219,152),(296,125),
        (1174,494),(189,193),(404,112),(642,451),(1002,225),(1090,659)]}

# Follow the curved touchlines and goal lines, excluding the run-off strips.
# The fourth corner is below the image in both cameras.
OUTLINES = {
    1: [(54,163),(106,138),(196,105),(274,81),(427,47),(542,61),
        (695,98),(875,144),(1060,208),(1237,282),(1199,377),(1130,521),
        (1037,674),(1007,720),(323,720),(237,592),(180,489),(132,383),(91,275)],
    2: [(78,222),(151,185),(219,152),(296,125),(444,81),(586,89),
        (726,106),(892,136),(1076,185),(1260,248),(1224,365),(1174,494),
        (1090,659),(1054,720),(355,720),(267,598),(194,473),(122,331)]}


def camera_profile(cam):
    # Keep the same tactical coordinates when switching viewing angle.
    targets = MARKS if cam == 1 else [(1-u, 1-v) for u, v in MARKS]
    return dict(name=f"Kamera {cam}", size=[1280,720], bib="red",
                cy=352 if cam == 1 else 368, radial=.336,
                roi=[list(p) for p in OUTLINES[cam]],
                anchors=[[*xy, *uv] for xy, uv in zip(PIXELS[cam], targets)])
