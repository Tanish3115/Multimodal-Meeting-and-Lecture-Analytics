import { useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Save, ShieldCheck, Palette, Cpu, Languages, Database } from 'lucide-react';
import { api } from '../lib/api';
import type { Preferences } from '../lib/types';
import { ErrorState, Loading, PageHeading, type Notify } from '../components/common';
import { Button } from '../components/ui/button';
import { languageOptions } from '../lib/languages';

export function Settings({notify,onTheme}:{notify:Notify;onTheme:(v:string|null)=>void}) {
 const client=useQueryClient();
 const query=useQuery({queryKey:['settings'],queryFn:()=>api<Preferences>('/settings')});
 const [draft,setDraft]=useState<Preferences|null>(null);
 const [busy,setBusy]=useState(false);
 useEffect(()=>{if(query.data)setDraft(query.data)},[query.data]);
 const update=(key:keyof Preferences,value:unknown)=>setDraft(old=>old?{...old,[key]:value}:old);
 const save=async(e:React.FormEvent)=>{e.preventDefault();if(!draft)return;setBusy(true);try{await api('/settings',{method:'PUT',body:JSON.stringify(draft)});onTheme(draft.theme);await client.invalidateQueries({queryKey:['settings']});notify('Workspace preferences saved');}catch(e){notify((e as Error).message,true)}finally{setBusy(false)}};
 if(query.isError)return <ErrorState error={query.error}/>;
 if(query.isPending||!draft)return <Loading/>;
 return <><PageHeading eyebrow="A WORKSPACE THAT FEELS LIKE YOURS" title="Settle into your flow." description="Choose your preferences. They’re saved on this device."/>
 <form className="settings-layout" onSubmit={save}><div>
 <section className="panel"><div className="content-section-heading"><span className="section-icon violet"><Palette size={19}/></span><div><h2>Appearance</h2><p>A comfortable space for focused work.</p></div></div><label className="field">Color theme<select value={draft.theme} onChange={e=>{update('theme',e.target.value);onTheme(e.target.value)}}><option value="light">Light</option><option value="dark">Dark</option><option value="system">Match system</option></select></label></section>
 <section className="panel"><div className="content-section-heading"><span className="section-icon blue"><Languages size={19}/></span><div><h2>Language & analysis</h2><p>Defaults for new recordings.</p></div></div><div className="form-grid"><label className="field">Spoken language<select value={draft.default_language} onChange={e=>update('default_language',e.target.value)}><option value="auto">Detect automatically</option>{languageOptions.map(([code,name])=><option value={code} key={code}>{name}</option>)}</select></label><label className="field">Translation language<select value={draft.translation_target} onChange={e=>update('translation_target',e.target.value)}>{languageOptions.map(([code,name])=><option value={code} key={code}>{name}</option>)}</select></label></div><label className="field">Analysis approach<select value={draft.analysis_mode} onChange={e=>update('analysis_mode',e.target.value)}><option value="neural">Local language model</option><option value="extractive">Extractive baseline</option></select></label></section>
 <section className="panel"><div className="content-section-heading"><span className="section-icon amber"><Cpu size={19}/></span><div><h2>Resources & retention</h2><p>Applied by the worker before its next job.</p></div></div><div className="form-grid"><label className="field">CPU threads<input type="number" min="1" max="16" value={draft.cpu_threads} onChange={e=>update('cpu_threads',Number(e.target.value))}/></label><label className="field">Keep recordings for<select value={draft.retention_days} onChange={e=>update('retention_days',Number(e.target.value))}><option value="0">Until I delete them</option><option value="30">30 days</option><option value="90">90 days</option><option value="365">1 year</option></select></label></div><p className="field-hint">Automatic retention deletes expired recordings and their saved results while the worker runs. Export anything you want to keep.</p></section>
 <div className="dialog-actions"><Button type="submit" disabled={busy}><Save size={15}/>{busy?'Saving…':'Save preferences'}</Button></div></div>
 <aside><div className="privacy-note"><ShieldCheck size={22}/><div><strong>Your data stays yours</strong><p>Recordings, transcripts and model inference remain local. External providers are not enabled. No credentials are stored in your browser.</p></div></div><div className="panel"><h3>Model configuration</h3><p className="muted">Checkpoint acquisition, model selection, and optional gated models are configured on the server. This avoids accidental downloads or private-data uploads.</p><a className="text-link" href="#/models">Inspect the model lab →</a></div></aside></form></>;
}
