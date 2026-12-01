import { useState, type FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { FileSearch, Play, Search } from 'lucide-react';
import { Badge, ErrorState } from '../components/common';
import { Button } from '../components/ui/button';
import { api, time } from '../lib/api';
import type { Segment } from '../lib/types';

type Slide = { id: string; text: string; timestamp: number };
type Passage = { segments: Pick<Segment, 'id' | 'text' | 'start' | 'speaker'>[]; slides: Slide[] };
type Results = { matches: Passage[]; model: { architecture: string; sha256: string } };

export function EvidenceSearch({ id, isVideo, hasTranscript, seek }: {
  id: string; isVideo: boolean; hasTranscript: boolean; seek: (timestamp: number) => void;
}) {
  const [query, setQuery] = useState('');
  const [includeSlides, setIncludeSlides] = useState(false);
  const slides = useQuery({
    queryKey: ['slides', id],
    queryFn: () => api<Slide[]>(`/recordings/${id}/slides`),
    enabled: isVideo,
  });
  const hasSlides = !!slides.data?.length;
  const search = useMutation({
    mutationFn: (body: { query: string; include_slides: boolean }) =>
      api<Results>(`/recordings/${id}/search`, { method: 'POST', body: JSON.stringify(body) }),
  });
  const canSearch = hasTranscript && !search.isPending && query.trim().length >= 2;
  function submit(event: FormEvent) {
    event.preventDefault();
    if (canSearch) search.mutate({ query: query.trim(), include_slides: hasSlides && includeSlides });
  }
  return <section className="panel">
    <div className="content-section-heading">
      <span className="section-icon violet"><FileSearch size={19} /></span>
      <div><h2>Search the evidence</h2><p>The project-trained V2 model ranks passages from this recording.</p></div>
    </div>
    <form className="evidence-form" onSubmit={submit}>
      <label className="search-field">
        <Search size={16} /><input type="search" aria-label="Search question" placeholder="What was discussed?"
          value={query} onChange={event => setQuery(event.target.value)} minLength={2} maxLength={500} required />
      </label>
      <Button type="submit" disabled={!canSearch}>{search.isPending ? 'Searching…' : 'Find passages'}</Button>
      {isVideo && <label className="raw-toggle"><input type="checkbox" checked={hasSlides && includeSlides}
        disabled={!hasSlides} onChange={event => setIncludeSlides(event.target.checked)} />Include time-aligned slide text</label>}
    </form>
    {isVideo && slides.isError && <ErrorState error={slides.error} retry={() => slides.refetch()} />}
    {!hasTranscript && <p className="muted">Transcribe this recording to search its passages.</p>}
    {search.isError && <ErrorState error={search.error} />}
    {search.data && <>
      <p className="result-provenance" role="status">
        {search.data.matches.length ? `${search.data.matches.length} matching passages` : 'No matching evidence found'}
        {' for “'}{search.variables.query}{'” · '}{search.data.model.architecture}
      </p>
      {search.data.matches.map(match => <article className="evidence-passage" key={match.segments[0].id}>
        {match.segments.map(segment => <div className="evidence-line" key={segment.id}>
          <button type="button" className="citation" aria-label={`Jump to ${time(segment.start)}`} onClick={() => seek(segment.start)}>
            <Play size={10} />{time(segment.start)}
          </button>
          <p>{segment.speaker && <strong>{segment.speaker} · </strong>}{segment.text}</p>
        </div>)}
        {match.slides.map(slide => <div className="evidence-line" key={slide.id}>
          <button type="button" className="citation" aria-label={`Jump to slide at ${time(slide.timestamp)}`} onClick={() => seek(slide.timestamp)}>
            <Play size={10} />{time(slide.timestamp)}
          </button>
          <p><Badge>Slide text</Badge> {slide.text}</p>
        </div>)}
      </article>)}
    </>}
  </section>;
}
