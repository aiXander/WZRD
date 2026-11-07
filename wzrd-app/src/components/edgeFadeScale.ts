// The edge-fade scale every edge-fade fader shares (a region's or group's, the output's).

/** Past this, a shape is mostly gradient. */
export const EDGE_FADE_MAX = 0.25;
export const fmtEdgeFade = (v: number) => `${(v * 100).toFixed(1)} %`;
