export type Job = { id: string; recording_id: string; kind: string; status: string; progress: number; stage: string; error: string | null; cancel_requested: boolean; stages: Record<string, { status: string; seconds?: number }>; result: Record<string, unknown> | null };
export type Recording = { id: string; title: string; filename: string; kind: string; duration: number; size: number; language: string | null; media_type: string; status: string; error: string | null; created_at: string; revision: number; options: { language: string; asr?: { model: string; language_probability: number | null } }; jobs?: Job[]; segment_count?: number; indexed?: boolean; speakers?: { label: string; name: string }[] };
export type Segment = { id: string; start: number; end: number; text: string; raw_text: string; corrected_text: string | null; speaker: string | null; position: number };
export type Evidence = { segment_id: string; quote: string; start?: number; end?: number; speaker?: string | null };
export type Insight = { id: string; kind: string; text: string; owner: string | null; deadline: string | null; status: string; confidence: string; evidence: Evidence[] };
export type Analysis = { recording_id: string; revision: number; model: string; mode: string; data: { overview: string; detailed_summary: string; revision_questions: string[]; limitations?: string[]; rejected_items?: number } };
export type Message = { id: string; question: string; answer: string; evidence: Evidence[]; model: string; revision: number };
export type Translation = { id: string; segment_id: string; text: string; model: string; target: string };
export type LocalModel = { task: string; label: string; model: string; status: string; revision: string | null; mode: string; source: string; bytes: number | null };
export type Models = { models: LocalModel[]; registered: { id: string; task: string; checkpoint: string | null; metrics: Record<string, unknown> }[]; active_adapter: string | null };
export type Health = { features?: { v2_evidence_search: boolean }; status: string; mode: string; database: string; tools: Record<string, boolean>; resources: { ram_total_gb: number; ram_available_gb: number; disk_free_gb: number; cpu_threads: number }; worker: { online: boolean } | null; limits: { upload_mb: number; duration_seconds: number } };
export type Preferences = { theme: 'light' | 'dark' | 'system'; default_language: string; translation_target: string; analysis_mode: 'neural' | 'extractive'; retention_days: number; cpu_threads: number };
export type Evaluation = { id: string; task: string; model: string; dataset: string; metrics: Record<string, number | string | boolean>; details: Record<string, unknown>; created_at: string };
export type TrainingRun = { id: string; status: string; model: string; dataset: string; config: Record<string, unknown>; metrics: Record<string, unknown>; checkpoint: string | null };

