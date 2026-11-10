import { index, jsonb, pgTable, text, timestamp } from "drizzle-orm/pg-core";
import type { GigPublic, Region, Snapshot } from "@/lib/contract";

// One writer per table: the web writes `ideas`; the Conductor (through sync) writes `idea_state`
// and the snapshot. See docs/TODO/crowd-live-gigs.md D1 and D11.

export const gigs = pgTable("gigs", {
  slug: text("slug").primaryKey(),
  public: jsonb("public").$type<GigPublic>().notNull(),
  regions: jsonb("regions").$type<Region[]>().notNull().default([]),
  mapUrl: text("map_url"),
  state: text("state").notNull().default("before"), // twin: GIG_START in crowd/conductor/crowd_conductor/actions.py
  snapshot: jsonb("snapshot").$type<Snapshot>(),
  snapshotAt: timestamp("snapshot_at", { withTimezone: true }),
  banned: jsonb("banned").$type<string[]>().notNull().default([]),
});

export const ideas = pgTable(
  "ideas",
  {
    id: text("id").primaryKey(), // ulid
    gig: text("gig")
      .notNull()
      .references(() => gigs.slug, { onDelete: "cascade" }),
    device: text("device").notNull(),
    nickname: text("nickname").notNull(),
    prompt: text("prompt").notNull(),
    images: jsonb("images").$type<string[]>().notNull().default([]),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
    withdrawnAt: timestamp("withdrawn_at", { withTimezone: true }),
  },
  (t) => [index("ideas_gig_device_created").on(t.gig, t.device, t.createdAt)],
);

export const ideaState = pgTable("idea_state", {
  id: text("id")
    .primaryKey()
    .references(() => ideas.id, { onDelete: "cascade" }),
  state: text("state").notNull(),
  note: text("note"),
  title: text("title"),
  stills: jsonb("stills").$type<string[]>(),
  updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
});
