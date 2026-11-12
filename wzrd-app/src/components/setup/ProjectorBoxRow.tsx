// Surface step, crop mode: size the crop rectangle to the projector's light box,
// for a photo taken from the projector's spot before the projector is there
// (calibration + maths: projectorBox.ts). The rectangle itself is the state:
// the slider reads the zoom off its width.

import { useState } from 'react';
import type { Corners } from '../../state/setup';
import { Btn } from '../../ui/primitives';
import { Note, Slider } from './common';
import { BOX_TELE, PROJECTOR_BOX, boxFrac, boxLabel, boxRect, boxWarning } from './projectorBox';

export function ProjectorBoxRow({
  corners,
  photoAspect,
  canvasAspect,
  tilt,
  onChange,
}: {
  corners: Corners | null;
  photoAspect: number;
  canvasAspect: number;
  tilt: number;
  onChange: (c: Corners) => void;
}) {
  const [fitted, setFitted] = useState(false);
  const { wide } = PROJECTOR_BOX;
  const frac = corners ? boxFrac(corners, photoAspect, tilt) : null;
  const centre: [number, number] = corners ? [(corners[0][0] + corners[2][0]) / 2, (corners[0][1] + corners[2][1]) / 2] : [0.5, 0.5];
  const place = (f: number) => {
    const r = boxRect(f, centre, photoAspect, canvasAspect, tilt);
    setFitted(r.fitted);
    onChange(r.corners);
  };
  const warning = boxWarning(frac, fitted);
  return (
    <div className="flex flex-col gap-1.5 pt-2 border-t border-line">
      <div className="flex items-end gap-2">
        <div className="flex-1 min-w-0">
          <Slider
            label="Projector box"
            value={Math.max(BOX_TELE, Math.min(wide, frac ?? wide))}
            min={BOX_TELE}
            max={wide}
            step={0.001}
            def={wide}
            format={boxLabel}
            onChange={place}
            hint="The rectangle at the projector's zoom: right = widest, left = tightest. Double-click = widest."
          />
        </div>
        <Btn size="xs" onClick={() => place(wide)} title="The rectangle the projector lights at its widest zoom">
          Widest
        </Btn>
        <Btn size="xs" onClick={() => place(BOX_TELE)} title="The rectangle the projector lights at its tightest zoom">
          Tightest
        </Btn>
      </div>
      {warning && <Note tone={warning.tone}>{warning.text}</Note>}
      <p className="text-[10px] text-fg3">
        For a photo taken <b className="text-fg2">from the projector's spot</b> before the projector is there ({PROJECTOR_BOX.camera} · {PROJECTOR_BOX.projector}). The
        box's size in the photo doesn't depend on the distance, only on the zoom. Move it to aim; off-centre stays a rectangle within the lens shift (about ±16 %
        of the photo sideways, ±40 % up/down at the widest). Keystone or Free corners then follow the wall.
      </p>
    </div>
  );
}
