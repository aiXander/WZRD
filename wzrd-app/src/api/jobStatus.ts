// A hub render job's status. Mirror of `wzrd_mcp/jobs.py` (`status_of`, `ACTIVE`) —
// keep in step. No imports, so `scripts/check_rules.ts` runs it under node.

/** `queued` = parked in the hub's lane for its backend, not sent yet. */
export type JobStatus = 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'lost';

/** Still at work: rendering, or waiting in its lane. */
export const isActiveJob = (j: { status: string }): boolean => j.status === 'queued' || j.status === 'running';
