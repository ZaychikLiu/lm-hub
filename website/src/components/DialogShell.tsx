import { useEffect, useRef, type ReactNode } from 'react';

interface DialogShellProps {
  children: ReactNode;
  label: string;
  onClose: () => void;
  drawer?: boolean;
}

const dialogStack: symbol[] = [];

/** Mounted only while open; keeps keyboard focus in the topmost dialog and restores its opener. */
export function DialogShell({ children, label, onClose, drawer = false }: DialogShellProps) {
  const panel = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    const token = Symbol('dialog');
    dialogStack.push(token);
    const isTop = () => dialogStack[dialogStack.length - 1] === token;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusable = () => Array.from(panel.current?.querySelectorAll<HTMLElement>(
      'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex="0"]',
    ) ?? []).filter((el) => el.getClientRects().length > 0);
    if (!panel.current?.contains(document.activeElement)) (focusable()[0] ?? panel.current)?.focus();
    const keydown = (event: KeyboardEvent) => {
      if (!isTop()) return;
      if (event.key === 'Escape') { event.preventDefault(); close.current(); }
      if (event.key !== 'Tab') return;
      const items = focusable();
      const first = items[0];
      const last = items[items.length - 1];
      if (!first || !last) { event.preventDefault(); panel.current?.focus(); return; }
      if (event.shiftKey && (document.activeElement === first || document.activeElement === panel.current)) {
        event.preventDefault(); last.focus();
      } else if (!event.shiftKey && (document.activeElement === last || !panel.current?.contains(document.activeElement))) {
        event.preventDefault(); first.focus();
      }
    };
    const focusin = (event: FocusEvent) => {
      if (!isTop()) return;
      if (event.target instanceof Node && !panel.current?.contains(event.target)) (focusable()[0] ?? panel.current)?.focus();
    };
    document.addEventListener('focusin', focusin);
    document.addEventListener('keydown', keydown);
    return () => {
      const idx = dialogStack.lastIndexOf(token);
      if (idx >= 0) dialogStack.splice(idx, 1);
      document.removeEventListener('keydown', keydown);
      document.removeEventListener('focusin', focusin);
      if (dialogStack.length === 0) document.body.style.overflow = previousOverflow;
      if (opener?.isConnected) opener.focus();
    };
  }, []);
  return <div className={drawer ? 'drawer-backdrop' : 'modal-backdrop'} onClick={onClose}>
    <div ref={panel} className={drawer ? 'drawer-panel' : 'modal-dialog'} role="dialog" aria-modal="true" aria-label={label} tabIndex={-1} onClick={(event) => event.stopPropagation()}>{children}</div>
  </div>;
}
