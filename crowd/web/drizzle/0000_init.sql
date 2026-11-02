CREATE TABLE "gigs" (
	"slug" text PRIMARY KEY NOT NULL,
	"public" jsonb NOT NULL,
	"regions" jsonb DEFAULT '[]'::jsonb NOT NULL,
	"map_url" text,
	"state" text DEFAULT 'before' NOT NULL,
	"snapshot" jsonb,
	"snapshot_at" timestamp with time zone,
	"banned" jsonb DEFAULT '[]'::jsonb NOT NULL
);
--> statement-breakpoint
CREATE TABLE "idea_state" (
	"id" text PRIMARY KEY NOT NULL,
	"state" text NOT NULL,
	"note" text,
	"title" text,
	"stills" jsonb,
	"updated_at" timestamp with time zone DEFAULT now() NOT NULL
);
--> statement-breakpoint
CREATE TABLE "ideas" (
	"id" text PRIMARY KEY NOT NULL,
	"gig" text NOT NULL,
	"device" text NOT NULL,
	"nickname" text NOT NULL,
	"prompt" text NOT NULL,
	"images" jsonb DEFAULT '[]'::jsonb NOT NULL,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL,
	"withdrawn_at" timestamp with time zone
);
--> statement-breakpoint
ALTER TABLE "idea_state" ADD CONSTRAINT "idea_state_id_ideas_id_fk" FOREIGN KEY ("id") REFERENCES "public"."ideas"("id") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
ALTER TABLE "ideas" ADD CONSTRAINT "ideas_gig_gigs_slug_fk" FOREIGN KEY ("gig") REFERENCES "public"."gigs"("slug") ON DELETE cascade ON UPDATE no action;--> statement-breakpoint
CREATE INDEX "ideas_gig_device_created" ON "ideas" USING btree ("gig","device","created_at");