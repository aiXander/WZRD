// The shapes in docs/TODO/crowd-live-gigs.md D11. crowd/conductor speaks these over HTTP.

import type { Lang } from "./i18n";

export type GigState = "before" | "open" | "paused" | "closed";
export const GIG_STATES: GigState[] = ["before", "open", "paused", "closed"];

export type IdeaStateName =
  | "submitted"
  | "waiting"
  | "making"
  | "ready"
  | "on_wall"
  | "played"
  | "failed"
  | "withdrawn"
  | "expired";

export interface GigPublic {
  title: string;
  /** `collect`: no live show, the page only takes in drawings for a later one (`CollectPage`). Missing means live. */
  mode?: "collect";
  /** Another gig's slug: this page sends everyone there, so a printed QR code outlives its gig. */
  moved_to?: string;
  /** The phone page's language (`i18n.ts`); missing means English. */
  lang?: Lang;
  /** This gig's own wording for the page: a key from `i18n.ts` → its text, replacing the language's default. */
  text?: Record<string, string>;
  starts_at?: string | null;
  ends_at?: string | null;
  cooldown_s?: number;
  max_waiting?: number;
  max_images?: number;
  prompt_max?: number;
}

export interface Region {
  id: string;
  label: string;
  group?: string | null;
  /** SVG path of its outline on `map_url`, 0-1000 on both axes. Regions come biggest first, so small ones stack on top. */
  shape?: string;
  /** Where its name sits, on the same axes. */
  at?: [number, number];
}

export interface WallNow {
  id: string;
  title: string;
  nickname: string;
  replay: boolean;
  ends_at: string | null;
}

export interface WallNext {
  id: string;
  title: string;
  nickname: string;
  starts_at: string | null;
}

export interface Wall {
  now: WallNow | null;
  next: WallNext[];
}

export interface Ticket {
  state: IdeaStateName;
  place: number | null;
  eta_at: string | null;
  starts_at: string | null;
  note: string | null;
  stills: string[];
}

export interface Snapshot {
  wall?: Wall;
  tickets?: Record<string, Ticket>;
  /** The night's budget is spent: the wall plays out, no new Makers (D9). */
  last_call?: boolean;
}

export interface StateIdea {
  id: string;
  nickname: string;
  preview: string;
  state: IdeaStateName;
  title: string | null;
  /** Only while the gig is closed: the gallery needs them and the live poll stays small. */
  stills?: string[];
}

export interface CrowdState {
  server_now: string;
  last_sync_at: string | null;
  gig: {
    state: GigState;
    title: string;
    mode: "live" | "collect";
    moved_to: string | null;
    lang: Lang;
    text: Record<string, string>;
    starts_at: string | null;
    ends_at: string | null;
    cooldown_s: number;
    max_waiting: number;
    max_images: number;
    prompt_max: number;
  };
  regions: Region[];
  map_url: string | null;
  last_call: boolean;
  wall: Wall;
  tickets: Record<string, Ticket>;
  ideas: StateIdea[];
}

export interface IdeaDetail {
  id: string;
  nickname: string;
  prompt: string;
  images: string[];
  created_at: string;
  state: IdeaStateName;
  title: string | null;
  note: string | null;
  stills: string[];
}

export const GIG_DEFAULTS = { cooldown_s: 30, max_waiting: 5, max_images: 4, prompt_max: 5000 };
export const UPLOAD_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const UPLOAD_MAX_BYTES = 10 * 1024 * 1024;
/** Once an idea is in one of these it can't be withdrawn: D3 ("too late once on the wall"). */
export const NOT_WITHDRAWABLE: IdeaStateName[] = ["on_wall", "played", "failed", "withdrawn", "expired"];
