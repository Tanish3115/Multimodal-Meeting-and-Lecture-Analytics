import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ArrowDownUp, ArrowRight, AudioLines, BookOpen, CheckCircle2, ChevronDown, Clock3, FileAudio, FileVideo, Grid2X2, Headphones, List, Mic2, MoreHorizontal, Plus, Search, ShieldCheck, Sparkles, Trash2, Upload, X } from 'lucide-react';
import { api, time } from '../lib/api';
import type { Health, Recording } from '../lib/types';
import { Badge, Empty, ErrorState, Loading, PageHeading, Status, type Notify } from '../components/common';
import { Button } from '../components/ui/button';
import { Modal } from '../components/ui/dialog';

type LibraryData = { recordings: Recording[]; stats: { recordings: number; duration: number; completed: number; action_items: number } };
const kinds = [{ value: '', label: 'All recordings' }, { value: 'meeting', label: 'Meetings' }, { value: 'lecture', label: 'Lectures' }, { value: 'interview', label: 'Interviews' }, { value: 'seminar', label: 'Seminars' }];

export function Library({ notify, health }: { notify: Notify; health?: Health }) {
  const [search, setSearch] = useState('');
  const [kind, setKind] = useState('');
  const [layout, setLayout] = useState<'grid' | 'list'>('grid');
  const [remove, setRemove] = useState<Recording | null>(null);
  const [deleting, setDeleting] = useState(false);
  const client = useQueryClient();
  const query = useQuery({ queryKey: ['recordings', search, kind], queryFn: () => api<LibraryData>(`/recordings?search=${encodeURIComponent(search)}&kind=${kind}`), refetchInterval: 5000 });
  const stats = query.data?.stats;
  const deleteRecording = async () => {
    if (!remove) return;
    setDeleting(true);
    try { await api(`/recordings/${remove.id}`, { method: 'DELETE' }); notify('Recording and its saved results deleted'); setRemove(null); await client.invalidateQueries({ queryKey: ['recordings'] }); }
    catch (error) { notify((error as Error).message, true); } finally { setDeleting(false); }
  };
  return <>
    <PageHeading eyebrow="YOUR KNOWLEDGE, CONNECTED" title="A clearer view of every conversation." description="Turn meetings and lectures into insights you can come back to." action={<Button asChild><a href="#/upload"><Plus size={17} />New recording</a></Button>} />
    <section className="overview-grid" aria-label="Workspace statistics">{[
      { icon: <FileAudio size={19} />, label: 'Total recordings', value: stats?.recordings, unit: 'in your library', color: 'violet' },
      { icon: <Clock3 size={19} />, label: 'Time captured', value: stats ? Math.round(stats.duration / 60) : undefined, unit: 'minutes of conversation', color: 'blue' },
      { icon: <Sparkles size={19} />, label: 'Sessions analyzed', value: stats?.completed, unit: 'ready to explore', color: 'amber' },
      { icon: <CheckCircle2 size={19} />, label: 'Open action items', value: stats?.action_items, unit: 'next steps to follow up', color: 'green' },
    ].map(stat => <article className="metric-card" key={stat.label}><div><span className={`metric-icon ${stat.color}`}>{stat.icon}</span><span>{stat.label}</span></div><strong>{stat.value ?? '—'}</strong><p>{stat.unit}</p></article>)}</section>
    <section className="capture-banner"><div className="capture-art" aria-hidden="true"><span /><span /><span /><span /><span /><span /><span /></div><div><Badge tone="purple"><Sparkles size={11} />LESS REPLAYING. MORE UNDERSTANDING.</Badge><h2>Good conversations deserve a second life.</h2><p>Bring a recording. Leave with a transcript, clear takeaways, and answers.</p></div><Button asChild variant="secondary"><a href="#/upload">Upload a recording<ArrowRight size={16} /></a></Button></section>
    <section className="library-section"><div className="section-heading"><div><h2>Your library <span className="count-pill">{query.data?.recordings.length ?? 0}</span></h2><p>A home for everything you’ve heard and learned.</p></div><div className="view-switch" aria-label="Recording layout"><button className={layout === 'grid' ? 'active' : ''} onClick={() => setLayout('grid')} aria-label="Grid layout" aria-pressed={layout === 'grid'}><Grid2X2 size={16} /></button><button className={layout === 'list' ? 'active' : ''} onClick={() => setLayout('list')} aria-label="List layout" aria-pressed={layout === 'list'}><List size={17} /></button></div></div>
      <div className="library-toolbar"><div className="filter-tabs" aria-label="Session type">{kinds.map(item => <button key={item.value} onClick={() => setKind(item.value)} className={kind === item.value ? 'active' : ''} aria-pressed={kind === item.value}>{item.label}</button>)}</div><label className="search-field"><Search size={16} /><input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search titles & transcripts…" aria-label="Search recordings" />{search && <button onClick={() => setSearch('')} aria-label="Clear search"><X size={13} /></button>}</label></div>
      {query.isPending ? <Loading /> : query.isError ? <ErrorState error={query.error} retry={() => query.refetch()} /> : !query.data.recordings.length ? <Empty icon={<Headphones size={30} />} title={search || kind ? 'No recordings match this view' : 'Your next great insight starts here'} description={search || kind ? 'Try a different search or session type.' : 'Upload a meeting, lecture, or interview. Your private knowledge library will grow from there.'} action={<Button asChild variant="secondary"><a href="#/upload"><Upload size={16} />Upload your first recording</a></Button>} /> : <div className={`recording-grid ${layout === 'list' ? 'recording-list' : ''}`}>{query.data.recordings.map(rec => <article className="recording-card" key={rec.id}>
        <div className="recording-card-top"><span className={`recording-icon ${rec.kind === 'lecture' ? 'blue' : rec.kind === 'interview' ? 'amber' : 'violet'}`}>{rec.kind === 'lecture' ? <BookOpen size={22} /> : rec.media_type === 'video' ? <FileVideo size={22} /> : <AudioLines size={22} />}</span><Status value={rec.status} /></div>
        <a className="recording-title" href={`#/recording/${rec.id}`}><h3>{rec.title}</h3></a><div className="recording-meta"><span className="capitalize">{rec.kind}</span><span>·</span><span>{new Date(rec.created_at).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' })}</span><span>·</span><span>{time(rec.duration)}</span></div>
        <div className="recording-preview">{rec.status === 'completed' ? <><Sparkles size={14} /><span>Transcript & analysis ready to explore</span></> : rec.status === 'failed' ? <span className="text-danger">{rec.error || 'Processing needs attention'}</span> : <><Mic2 size={14} /><span>{rec.language ? rec.language.toUpperCase() + ' · ' : ''}{rec.media_type === 'video' ? 'Video recording' : 'Audio recording'}</span></>}</div>
        <div className="recording-card-footer"><span><ShieldCheck size={12} />Stored locally</span><div><button className="card-delete" aria-label={`Delete ${rec.title}`} onClick={() => setRemove(rec)}><Trash2 size={14} /></button><a href={`#/recording/${rec.id}`} className="card-open" aria-label={`Open ${rec.title}`}><ArrowRight size={17} /></a></div></div>
      </article>)}<a className="upload-card" href="#/upload"><span><Plus size={25} /></span><strong>Make room for a new idea</strong><p>Add your next recording</p><span className="upload-card-formats">AUDIO OR VIDEO · UP TO {health?.limits.upload_mb ?? 512} MB</span></a></div>}
    </section>
    <div className="library-bottom-note"><ShieldCheck size={15} /><span>Private by design. Recordings and analysis stay in your local workspace.</span><a href="#/models">View local models<ArrowRight size={13} /></a></div>
    <Modal open={!!remove} onOpenChange={open => { if (!open && !deleting) setRemove(null); }} title="Delete this recording?" description="This removes the recording, transcript, analysis, translations, and chat from this device."><p className="delete-name">{remove?.title}</p><div className="dialog-actions"><Button variant="secondary" onClick={() => setRemove(null)} disabled={deleting}>Keep recording</Button><Button variant="destructive" onClick={deleteRecording} disabled={deleting}>{deleting ? 'Deleting…' : 'Delete permanently'}</Button></div></Modal>
  </>;
}

