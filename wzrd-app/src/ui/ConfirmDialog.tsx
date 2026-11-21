// The app's one confirmation dialog. `askConfirm({...})` resolves true on the
// confirm button (or Enter), false on Cancel / ✕ / Esc. One at a time: a second
// ask while one is open answers the first with false. Mounted once in `App.tsx`.

import { useEffect } from 'react';
import { create } from 'zustand';
import { Modal } from './media/Modal';
import { Btn } from './primitives';

type Ask = { title: string; body: React.ReactNode; confirmLabel: string; resolve: (ok: boolean) => void };

const useConfirm = create<{ ask: Ask | null }>(() => ({ ask: null }));

export function askConfirm(opts: { title: string; body: React.ReactNode; confirmLabel?: string }): Promise<boolean> {
  return new Promise((resolve) => {
    useConfirm.getState().ask?.resolve(false);
    useConfirm.setState({ ask: { confirmLabel: 'Delete', ...opts, resolve } });
  });
}

function answer(ok: boolean) {
  const ask = useConfirm.getState().ask;
  if (!ask) return;
  useConfirm.setState({ ask: null });
  ask.resolve(ok);
}

export function ConfirmDialog() {
  const ask = useConfirm((s) => s.ask);
  useEffect(() => {
    if (!ask) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Enter') return;
      e.preventDefault();
      e.stopPropagation();
      answer(true);
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [ask]);
  if (!ask) return null;
  return (
    <Modal
      title={ask.title}
      onClose={() => answer(false)}
      closeOnBackdrop
      overPopovers
      width={420}
      height="auto"
      footer={
        <>
          <div className="flex-1" />
          <Btn onClick={() => answer(false)} title="Esc">
            Cancel
          </Btn>
          {/* Shown pre-selected (filled): Enter answers it. */}
          <Btn tone="danger" active onClick={() => answer(true)} title="Enter">
            {ask.confirmLabel} <span className="opacity-60">↵</span>
          </Btn>
        </>
      }
    >
      <div className="px-4 py-3 text-[12px] leading-relaxed text-fg2">{ask.body}</div>
    </Modal>
  );
}
