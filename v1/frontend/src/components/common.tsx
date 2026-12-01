import { AlertCircle, ArrowRight, Check, Copy, LoaderCircle, Radio, RefreshCw } from 'lucide-react';
import type { ReactNode } from 'react';
import { Button } from './ui/button';

export type Notify = (message: string, error?: boolean) => void;
export function Brand({ compact = false }: { compact?: boolean }) {
  return <a className="brand" href="#/library" aria-label="Resonance home"><span className="brand-mark"><Radio size={23} strokeWidth={2.2} /></span>{!compact && <span>resonance<span className="brand-dot">.</span></span>}</a>;
}
export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: string }) { return <span className={`badge badge-${tone}`}>{children}</span>; }
export function Status({ value }: { value: string }) {
  const tone = value === 'completed' || value === 'ready' ? 'green' : ['processing', 'queued', 'running'].includes(value) ? 'purple' : value === 'failed' ? 'red' : 'neutral';
  return <Badge tone={tone}>{['processing', 'running'].includes(value) ? <LoaderCircle size={11} className="spin" /> : <span className="status-dot" />}{value.replaceAll('_', ' ')}</Badge>;
}
export function Loading({ label = 'Loading your workspace…' }: { label?: string }) { return <div className="loading-state" role="status"><LoaderCircle className="spin" size={24} /><p>{label}</p></div>; }
export function ErrorState({ error, retry }: { error: unknown; retry?: () => void }) { return <div className="error-state" role="alert"><AlertCircle size={22} /><div><strong>Something needs your attention</strong><p>{error instanceof Error ? error.message : String(error)}</p></div>{retry && <Button variant="secondary" size="sm" onClick={retry}><RefreshCw size={14} />Try again</Button>}</div>; }
export function Empty({ icon, title, description, action }: { icon: ReactNode; title: string; description: string; action?: ReactNode }) { return <div className="empty-state"><div className="empty-icon">{icon}</div><h3>{title}</h3><p>{description}</p>{action}</div>; }
export function PageHeading({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action?: ReactNode }) { return <div className="page-heading"><div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p className="page-description">{description}</p></div>{action}</div>; }
export async function copy(text: string, notify: Notify) { try { await navigator.clipboard.writeText(text); notify('Copied to clipboard'); } catch { notify('Clipboard access is unavailable in this browser.', true); } }
export function CopyButton({ text, notify }: { text: string; notify: Notify }) { return <Button size="sm" variant="ghost" onClick={() => copy(text, notify)}><Copy size={14} />Copy</Button>; }

