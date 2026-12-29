// The AGENT switch: may an agent play the wall? The operator's alone (the MCP lamp's
// popover, `HubLamp.tsx`), checked in the desk before every act (`agentDesk.ts`), so off
// stops an agent at once. Kept for the show it was given for and one night, so an app
// restart mid-party doesn't lock the agent out and next month's rehearsal starts off.

import { create } from 'zustand';
import { useStore } from './store';

const KEY = 'wzrd.agentLive';
const ONE_NIGHT_MS = 24 * 3600 * 1000;

type Grant = { show: string; at: number } | null;

function stored(): Grant {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? 'null');
  } catch {
    return null;
  }
}

export const useAgentGrant = create<{ grant: Grant }>(() => ({ grant: stored() }));

const holds = (g: Grant, show: string | undefined) => !!g && g.show === show && Date.now() - g.at < ONE_NIGHT_MS;

export const agentLive = () => holds(useAgentGrant.getState().grant, useStore.getState().project?.scene_path);

export function useAgentLive(): boolean {
  const show = useStore((s) => s.project?.scene_path);
  return useAgentGrant((s) => holds(s.grant, show));
}

export function setAgentLive(on: boolean) {
  const show = useStore.getState().project?.scene_path;
  const grant = on && show ? { show, at: Date.now() } : null;
  useAgentGrant.setState({ grant });
  try {
    localStorage.setItem(KEY, JSON.stringify(grant));
  } catch {
    /* private mode: the switch holds until a reload */
  }
}
