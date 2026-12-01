import { useRef, useState, useEffect } from 'react';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { z } from 'zod';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ArrowLeft, ArrowRight, AudioLines, Check, CheckCircle2, ChevronRight, FileAudio, FileVideo, Globe2, Layers3, LoaderCircle, LockKeyhole, ShieldCheck, Sparkles, UploadCloud, X } from 'lucide-react';
import { api, uploadMedia } from '../lib/api';
import type { Health, Job, Models, Preferences } from '../lib/types';
import { Badge, ErrorState, PageHeading, type Notify } from '../components/common';
import { Button } from '../components/ui/button';
import { languageCodes, languageOptions } from '../lib/languages';

const schema = z.object({ title: z.string().max(200), kind: z.enum(['meeting', 'lecture', 'interview', 'seminar']), language: z.enum(['auto', ...languageCodes]), mode: z.enum(['neural', 'extractive']) });
type Form = z.infer<typeof schema>;
const suffixes = /\.(mp3|wav|m4a|flac|ogg|mp4|mov|mkv|webm)$/i;

export function UploadWorkspace({ notify, health, preferences }: { notify: Notify; health?: Health; preferences?: Preferences }) {
  const [engine, setEngine] = useState('custom');
  const [file, setFile] = useState<File | null>(null);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');
  const [diarization, setDiarization] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const client = useQueryClient();
  const { data: models } = useQuery({ queryKey: ['models'], queryFn: () => api<Models>('/models') });
  const form = useForm<Form>({ resolver: zodResolver(schema), defaultValues: { title: '', kind: 'meeting', language: (preferences?.default_language || 'auto') as Form['language'], mode: preferences?.analysis_mode || 'neural' } });
  useEffect(() => { if (preferences && !form.formState.isDirty) { form.setValue("language", preferences.default_language as Form["language"]); form.setValue("mode", preferences.analysis_mode); } }, [preferences]);
  const speakerReady = models?.models.some(m => m.task === 'diarization' && m.status === 'ready');
  const selectFile = (selected?: File) => {
    setError('');
    if (!selected) return;
    if (!suffixes.test(selected.name)) { setError('Choose MP3, WAV, M4A, FLAC, OGG, MP4, MOV, MKV, or WEBM.'); return; }
    if (selected.size > (health?.limits.upload_mb || 512) * 2 ** 20) { setError(`This file exceeds the ${health?.limits.upload_mb || 512} MB upload limit.`); return; }
    setFile(selected);
    if (!form.getValues('title')) form.setValue('title', selected.name.replace(/\.[^.]+$/, '').slice(0, 200));
  };
  const submit = async (values: Form) => {
    if (!file) { setError('Choose a recording to continue.'); return; }
    setBusy(true); setError(''); setProgress(0);
    let id: string | undefined;
    try {
      const data = new FormData(); data.append('file', file); data.append('title', values.title); data.append('kind', values.kind); data.append('language', values.language);
      const recording = await uploadMedia(data, setProgress); id = recording.id;
      await api<Job>(`/recordings/${id}/process`, { method: 'POST', body: JSON.stringify({ stages: ['preprocess', 'transcribe', ...(diarization ? ['diarize'] : []), 'analyze', 'index'], mode: values.mode, asr_engine: health?.features?.v2_evidence_search ? engine : undefined }) });
      await client.invalidateQueries({ queryKey: ['recordings'] }); notify('Recording saved. Local processing is queued.'); location.hash = `/recording/${id}`;
    } catch (e) { setError((e as Error).message); if (id) { notify('The file was saved, but processing could not be queued. Open it from your library to retry.', true); await client.invalidateQueries({ queryKey: ['recordings'] }); } }
    finally { setBusy(false); }
  };
  return <><a href="#/library" className="back-link"><ArrowLeft size={15} />Back to library</a><PageHeading eyebrow="FROM RECORDING TO UNDERSTANDING" title="Bring your next conversation." description="A meeting, a lecture, a moment worth keeping. Let’s make it useful." />
    <form className="upload-layout" onSubmit={form.handleSubmit(submit)}><div className="upload-main"><section className="panel upload-panel"><div className="panel-title"><span className="step-number">01</span><div><h2>Choose your recording</h2><p>We’ll check the actual media before processing.</p></div></div>
      <div className={`dropzone ${drag ? 'dragging' : ''} ${file ? 'has-file' : ''}`} onDragOver={e => { e.preventDefault(); if (!busy) setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); if (!busy) selectFile(e.dataTransfer.files[0]); }}>
        <input ref={input} type="file" accept=".mp3,.wav,.m4a,.flac,.ogg,.mp4,.mov,.mkv,.webm" onChange={e => selectFile(e.target.files?.[0])} className="sr-only" id="recording-file" disabled={busy} />
        {file ? <><div className="selected-file-icon">{file.type.startsWith('video') ? <FileVideo size={31} /> : <FileAudio size={31} />}</div><h3>{file.name}</h3><p>{(file.size / 2 ** 20).toFixed(1)} MB · Ready for validation</p><Button variant="secondary" size="sm" type="button" onClick={() => input.current?.click()} disabled={busy}>Choose another file</Button></> : <><div className="dropzone-icon"><UploadCloud size={32} strokeWidth={1.5} /></div><h3>Drop your recording here</h3><p>or choose a file from your computer</p><Button type="button" variant="secondary" onClick={() => input.current?.click()}>Browse files<ArrowRight size={15} /></Button><span className="file-requirements">MP3, WAV, M4A, FLAC, OGG, MP4, MOV, MKV, WEBM<br />Up to {health?.limits.upload_mb || 512} MB · {Math.floor((health?.limits.duration_seconds || 3600) / 60)} minutes</span></>}
      </div>
      {busy && <div className="upload-progress" role="status"><div><span>{progress < 100 ? 'Uploading to your local workspace' : 'Inspecting the audio stream…'}</span><strong>{Math.round(progress)}%</strong></div><progress max="100" value={progress} /></div>}
    </section><section className="panel upload-panel"><div className="panel-title"><span className="step-number">02</span><div><h2>Make it yours</h2><p>A little context helps organize your workspace.</p></div></div>
      <label className="field">Recording title<input {...form.register('title')} placeholder="e.g. Product strategy · Weekly sync" disabled={busy} />{form.formState.errors.title && <span className="field-error">{form.formState.errors.title.message}</span>}</label>
      <div className="form-grid"><label className="field">Session type<select {...form.register('kind')} disabled={busy}><option value="meeting">Meeting</option><option value="lecture">Lecture</option><option value="interview">Interview</option><option value="seminar">Seminar</option></select></label><label className="field">Spoken language<select {...form.register('language')} disabled={busy}><option value="auto">Detect automatically</option>{languageOptions.map(([code, name]) => <option value={code} key={code}>{name}</option>)}</select></label></div>
      {health?.features?.v2_evidence_search && <label className="field">Transcription engine<select value={engine} onChange={e => setEngine(e.target.value)} disabled={busy}><option value="custom">Deployed custom Conformer</option><option value="custom_experimental">Experimental English Conformer · low accuracy</option><option value="whisper">Whisper Base · pretrained</option></select>{engine === 'custom' && models && !models.models.some(m => m.task === 'custom' && m.status === 'ready') && <span className="field-hint">No validated custom checkpoint is deployed. Select an available engine before uploading.</span>}</label>}
      <label className="field">Analysis approach<select {...form.register('mode')} disabled={busy}><option value="neural">Local language model</option><option value="extractive">Extractive baseline · exact transcript passages</option></select><span className="field-hint">The selected approach is recorded with every result. No automatic substitution.</span></label>
      <label className={`check-option ${!speakerReady ? 'unavailable' : ''}`}><input type="checkbox" checked={diarization} onChange={e => setDiarization(e.target.checked)} disabled={!speakerReady || busy} /><span><strong>Separate speakers</strong><small>{speakerReady ? 'Add editable anonymous speaker labels with local CPU models.' : 'Local speaker models are not ready. Transcription still works without them.'}</small></span>{!speakerReady && <Badge>Setup needed</Badge>}</label>
    </section>{error && <ErrorState error={error} />}<div className="upload-submit"><span><LockKeyhole size={14} />Your file stays on this device</span><Button disabled={busy || !file || !health || (health.features?.v2_evidence_search && engine !== "whisper" && !models?.models.some(m => m.task === engine && m.status === "ready"))} type="submit">{busy ? <LoaderCircle size={17} className="spin" /> : <Sparkles size={17} />}{busy ? 'Saving recording…' : 'Start local analysis'}{!busy && <ArrowRight size={16} />}</Button></div></div>
    <aside className="upload-aside"><div className="analysis-includes"><span className="aside-orb"><AudioLines size={29} /></span><h2>Less noise.<br />More meaning.</h2><p>Your recording becomes a workspace for everything that matters.</p><ul>{['Timestamped, editable transcript', 'Executive summary & key points', 'Decisions, tasks & concerns', 'Answers linked to the source', 'Lecture notes & revision prompts', 'Exportable, saved results'].map(t => <li key={t}><CheckCircle2 size={16} />{t}</li>)}</ul></div><div className="privacy-note"><ShieldCheck size={21} /><div><strong>Private from the first second</strong><p>Audio and text are processed by models on your computer. No external inference provider is enabled.</p></div></div>{!health?.worker?.online && <div className="inline-notice"><strong>Worker not connected</strong><p>You can upload now. Processing starts when the local worker is running.</p><a href="#/models">View setup status<ChevronRight size={13} /></a></div>}</aside></form>
  </>;
}

