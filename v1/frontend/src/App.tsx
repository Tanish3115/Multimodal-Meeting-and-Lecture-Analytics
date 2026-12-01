import { Component, useCallback, useEffect, useState, lazy, Suspense, type ReactNode } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AnimatePresence, motion } from 'motion/react';
import { ArrowUpRight, AudioLines, Check, ChevronRight, CircleHelp, CloudOff, Cpu, FileAudio, LayoutDashboard, Menu, Moon, Plus, Settings2, ShieldCheck, Sun, Upload, X, XCircle } from 'lucide-react';
import { api } from './lib/api';
import type { Health, Preferences } from './lib/types';
import { Brand, Loading, type Notify } from './components/common';
import { Button } from './components/ui/button';
import { Library } from './features/Library';
import { UploadWorkspace } from './features/Upload';
import { SessionWorkspace } from './features/Session';
const ModelLab = lazy(() => import('./features/ModelLab').then(m => ({default:m.ModelLab}))); 
import { Settings } from './features/Settings';
import { Landing } from './features/Landing';

class Boundary extends Component<{ children: ReactNode }, { error: boolean }> {
  state = { error: false };
  static getDerivedStateFromError() { return { error: true }; }
  render() { return this.state.error ? <div className="empty-state"><h2>The workspace could not be displayed.</h2><p>Your saved recordings remain in the local database.</p><Button onClick={() => location.reload()}>Reload workspace</Button></div> : this.props.children; }
}

export function App() {
  const [route, setRoute] = useState(location.hash.slice(1) || '/library');
  const [mobile, setMobile] = useState(false);
  const [toast, setToast] = useState<{ message: string; error: boolean } | null>(null);
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: () => api<Health>('/health'), refetchInterval: 10000 });
  const { data: preferences } = useQuery({ queryKey: ['settings'], queryFn: () => api<Preferences>('/settings') });
  const [themeOverride, setThemeOverride] = useState<string | null>(null);
  const notify: Notify = useCallback((message, error = false) => setToast({ message, error }), []);
  useEffect(() => { if (!toast) return; const timer = setTimeout(() => setToast(null), 6500); return () => clearTimeout(timer); }, [toast]);
  useEffect(() => { const listener = () => { setRoute(location.hash.slice(1) || '/library'); setMobile(false); window.scrollTo(0, 0); }; window.addEventListener('hashchange', listener); return () => window.removeEventListener('hashchange', listener); }, []);
  const theme = themeOverride || preferences?.theme || 'light';
  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)');
    const apply = () => { document.documentElement.dataset.theme = theme === 'system' ? media.matches ? 'dark' : 'light' : theme; };
    apply(); media.addEventListener('change', apply); return () => media.removeEventListener('change', apply);
  }, [theme]);
  const isDark = theme === 'dark' || (theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
  if (route === '/welcome') return <Landing />;
  const current = route.startsWith('/recording/') ? 'Session workspace' : route === '/models' ? 'Model lab' : route === '/settings' ? 'Workspace settings' : route === '/upload' ? 'New recording' : 'Recording library';
  return <Boundary><div className="app-shell">
    {mobile && <button className="sidebar-scrim" aria-label="Close navigation" onClick={() => setMobile(false)} />}
    <aside className={`sidebar ${mobile ? 'is-open' : ''}`}>
      <Brand /><div className="workspace-switch"><span className="workspace-avatar">R</span><div><strong>{health?.features?.v2_evidence_search ? 'My workspace · V2' : 'My workspace'}</strong><span>Personal · on this device</span></div><ShieldCheck size={15} /></div>
      <div className="nav-label">WORKSPACE</div>
      <nav aria-label="Main navigation">
        <a href="#/library" className={route === '/library' || route.startsWith('/recording') ? 'active' : ''}><LayoutDashboard size={18} />Recording library</a>
        <a href="#/upload" className={route === '/upload' ? 'active' : ''}><Upload size={18} />New recording<span className="nav-key">+</span></a>
        <a href="#/models" className={route === '/models' ? 'active' : ''}><Cpu size={18} />Model lab</a>
        <a href="#/settings" className={route === '/settings' ? 'active' : ''}><Settings2 size={18} />Settings</a>
      </nav>
      <div className="sidebar-bottom"><div className="privacy-card"><span className="privacy-symbol"><ShieldCheck size={20} /></span><strong>Your conversations.<br />Your computer.</strong><p>Local models. Private storage.<br />A little more peace of mind.</p><span><span className="live-dot" />Local inference</span></div>
        <a className="help-link" href="#/welcome"><CircleHelp size={17} />Meet Resonance<ArrowUpRight size={14} /></a>
        <div className="sidebar-foot"><span className="local-avatar">RW</span><div><strong>Local workspace</strong><span>No account required</span></div></div>
      </div>
    </aside>
    <div className="main-shell">
      <header className="topbar"><div className="breadcrumb"><Button size="icon" variant="ghost" className="mobile-menu" aria-label="Open navigation" onClick={() => setMobile(true)}><Menu size={20} /></Button><span className="breadcrumb-home">Workspace</span><ChevronRight size={13} /><strong>{current}</strong></div><div className="topbar-actions"><span className={`connection ${health ? '' : 'offline'}`}><span className="live-dot" />{health ? 'All data stays local' : 'Connecting to server'}</span><Button variant="ghost" size="icon" aria-label="Toggle color theme" onClick={() => setThemeOverride(isDark ? 'light' : 'dark')}>{isDark ? <Sun size={18} /> : <Moon size={18} />}</Button><a className="topbar-avatar" href="#/settings" aria-label="Workspace settings">R</a></div></header>
      <main id="main-content" className="main-content"><motion.div key={route} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .22 }}>
        {route === '/upload' ? <UploadWorkspace notify={notify} health={health} preferences={preferences} /> : route === '/models' ? <Suspense fallback={<Loading />}><ModelLab notify={notify} health={health} /></Suspense> : route === '/settings' ? <Settings notify={notify} onTheme={setThemeOverride} /> : route.startsWith('/recording/') ? <SessionWorkspace id={route.split('/')[2]} notify={notify} evidenceSearch={!!health?.features?.v2_evidence_search} /> : <Library notify={notify} health={health} />}
      </motion.div></main>
      <footer className="workspace-footer"><span><AudioLines size={13} />Built for the moments worth remembering.</span><span>Resonance · Local workspace</span></footer>
    </div>
    <AnimatePresence>{toast && <motion.div role={toast.error ? 'alert' : 'status'} className={`toast ${toast.error ? 'toast-error' : ''}`} initial={{ opacity: 0, y: 15 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
      {toast.error ? <XCircle size={19} /> : <Check size={19} />}<span>{toast.message}</span><button onClick={() => setToast(null)} aria-label="Dismiss notification"><X size={15} /></button>
    </motion.div>}</AnimatePresence>
  </div></Boundary>;
}

