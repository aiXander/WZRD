---
name: show-prep
description: "Predicts where and how big the projector's light box lands on a building from phone photos taken at candidate projector spots, then preps the show (crop, darken, segment) before the projector is on site. Load when choosing a projector spot, estimating throw / light-box size / zoom, doing show setup from a daylight photo with no throw in it, or recalibrating for a new phone, projector or lens."
---

# Show prep before the projector is there

**The one fact everything rests on:** a photo taken from the projector's spot shares the projector's centre of projection, so the light box's size *in the photo* is fixed by the two lenses and the projector's zoom alone. Wall distance, wall angle and wall shape don't change it. One calibrated number (box width as a share of the photo) therefore transfers to every venue.

## The calibration (Xander's rig)

Single source of truth: `wzrd-app/src/components/setup/projectorBox.ts` (`PROJECTOR_BOX`). Today:

| | |
|---|---|
| Camera | Pixel 10 Pro, main camera at **1×** (EXIF 6.9 mm / 24 mm-equiv., 4032 px long side). Any photo aspect: 16:9 crops the 4:3 frame top/bottom, so the long side's angle is the same |
| Projector | Epson G6470WU, standard lens: throw ratio **1.30 (widest) – 2.32 (tightest)**, 1.8× zoom, lens shift ±67 % vertical / ±30 % horizontal of the image (manual, not both at max) |
| Box width, widest zoom | **0.53 of the photo's long side** (16:9 content across the panel's full width; in a 16:9 photo the box is also 0.53 of the height) |
| Box width, tightest zoom | 0.53 × 1.30 / 2.32 = **0.297** |
| Lens-shift reach, widest | box centre ±0.16 of the photo width sideways, ±0.40 of the height up/down (tightest: ±0.09 / ±0.22). Inside that, an off-centre box stays a rectangle |

How 0.53 was found (2026-11-12), two independent ways that agree:
- **Measured, Fey gig (2026-11-04):** `projects/fey/.wzrd/setup.json` → `surface.run.corners` (the crop Xander dragged on the Pixel photo, normalised) spans 0.519 of the photo width. The projector was zoomed to that crop and `alignment.json` warped it by under 1.5 % (frame 0.524). In the phone video, the snow's edge sits 1–3 % outside the crop. The projector was at (or within a few % of) its widest zoom.
- **From specs:** box share = 1 / (2 · throw · tan_c), with tan_c = tan(½ HFOV of the phone) = 17.31 / 24 = 0.721 (24 mm on the 4:3 diagonal, HFOV 71.6°). At throw 1.30 that gives 0.533, ±5 % (EXIF rounding, Google's own 82° figure would give 0.553). Epson's product page says throw 1.26–2.76; its own distance table and the lens's 21.34–37.99 mm focal range say 1.30–2.32, which is the range used.

Fey's real throw ratio was 1.31–1.34, i.e. the widest zoom.

## Steps

1. **Check the photos.** `mdls -name kMDItemAcquisitionModel -name kMDItemFocalLength -name kMDItemFocalLength35mm <photo>` must read Pixel 10 Pro, 6.9, 24. Any other focal length means a different camera or zoom: recalibrate (below) or scale by 6.9 / focal. Ask where each photo was taken from: the number holds only from the projector's spot.
2. **Compare spots.** Run `uv run .claude/skills/show-prep/box_overlay.py <photos…> --out <dir>`: it draws the widest and tightest box, centred, and look at the results. A building wider than the widest box can't be covered from that spot. The fix is to stand further back, since the building shrinks in the photo while the box doesn't. Say what each spot covers and what it cuts (roof peak, steps, wings).
3. **Prep the show in the app.** New show → **Photos**: pin the daylight photo (Lit or Ambient) → **Surface** → **Crop a rectangle** → **Projector box: Widest** (or the zoom slider) → drag the box to aim it. Then Tilt / Keystone / Free corners to follow the wall → **Crop and darken** → **Lock in this crop**, and carry on with Segmentation and Regions. Done = the show has a pinned `surface_lit` crop the size of the box.
4. **On site:** put the projector where the photo was taken, zoom to the box (widest unless the crop was tighter), and use lens shift rather than tilting the projector (a tilt keystones the box). Align's warp fixes the last few %. The light box should land on the crop to within ~5 %.

**Drawing sheets for the audience** (paper of the wall's outline in the light box, so a drawing lands where it was drawn): `uv run python -m wzrd.sheets make <show dir>` once the show has its conditioning maps; the hub skill `drawing-sheets` covers the rest.

## Where the estimate drifts

- **Phone ahead of or behind the projector:** the box scales by phone distance / projector distance (2 m behind at 20 m: −10 %). Sideways or height offset only shifts it, by roughly offset / (distance · 1.44) of the photo width (20 cm at 5 m ≈ 3 %).
- **Phone video can't measure angles:** Pixel 1080p video is stabilisation-cropped (the Fey video's view was ~19 % narrower than the photo's). Use it only to see where the light's edges fall on the building, then map those features into a photo.
- **A 16:10 output** (1920×1200 instead of 1080 rows) makes the box 11 % taller at the same width.

## Recalibrate (new phone, projector, lens or zoom habit)

Pick whichever is at hand, ideally both, and write the result into `PROJECTOR_BOX` and the table above:
- **From a gig:** take a photo from the projector's spot with the projector throwing full white. The Surface step's *Find the projector's light* gives the corners, and the box share is their width / the photo's long side (correct by the zoom ratio if the zoom wasn't at an end). Or reuse a past show: `.wzrd/setup.json` → `surface.run.corners` plus `alignment.json`, as above.
- **From specs:** tan_c from the phone's EXIF 35 mm-equivalent (`(0.8 · 43.27 / 2) / f35` for a 4:3 sensor), the throw range from the projector maker's distance table (not the marketing page), then share = 1 / (2 · throw · tan_c).
