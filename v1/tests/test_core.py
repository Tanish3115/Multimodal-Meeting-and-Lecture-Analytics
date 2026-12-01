from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from sqlalchemy import select
from backend.app.db import Analysis, Chunk, Job, Recording, Segment, SessionLocal, Slide, utcnow
from backend.app.jobs import claim, enqueue, recover_stale
from ml.nlp import REFUSAL, answer, extractive, validate_evidence
from ml.runtime import ModelUnavailable

def test_health_and_no_api_keys(client):
 r=client.get("/api/health")
 assert r.status_code==200 and r.json()["mode"]=="local"
 assert "API_KEY" not in r.text

def test_invalid_media_is_rejected(client):
 r=client.post("/api/recordings",files={"file":("fake.mp3",b"not real media","audio/mpeg")})
 assert r.status_code==422
 assert client.get("/api/recordings").json()["stats"]["recordings"]==0

def test_extension_rejected(client):
 assert client.post("/api/recordings",files={"file":("run.exe",b"MZ","audio/wav")}).status_code==415

def test_job_claim_conflict_and_recovery(client,rec):
 first=client.post(f"/api/recordings/{rec}/process",json={})
 assert first.status_code==202
 assert client.post(f"/api/recordings/{rec}/process",json={}).status_code==409
 with SessionLocal() as db:
  job=claim(db,"test-worker")
  assert job and job.attempts==1
  assert claim(db,"another-worker") is None
  job.heartbeat=utcnow()-timedelta(seconds=120);db.commit()
  assert recover_stale(db)==1
  assert db.get(Job,job.id).status=="queued"

def test_cancel_and_retry(client,rec):
 j=client.post(f"/api/recordings/{rec}/process",json={}).json()
 assert client.post(f"/api/jobs/{j['id']}/cancel").json()["status"]=="cancelled"
 assert client.post(f"/api/jobs/{j['id']}/retry").status_code==202

def test_transcript_raw_preserved_and_derived_invalidated(client,rec):
 with SessionLocal() as db:
  s=db.scalar(select(Segment).where(Segment.recording_id==rec))
  sid=s.id
  db.add(Analysis(recording_id=rec,revision=1,model="test",mode="extractive",data={}))
  db.add(Chunk(recording_id=rec,revision=1,text=s.text,segment_ids=[sid],start=0,end=5,embedding=[1.],model="test"));db.commit()
 r=client.patch(f"/api/recordings/{rec}/transcript",json={"revision":1,"segments":[{"id":sid,"text":"Corrected text","speaker":"Speaker 1"}]})
 assert r.status_code==200 and r.json()["revision"]==2
 result=client.get(f"/api/recordings/{rec}/transcript").json()["segments"][0]
 assert result["text"]=="Corrected text" and result["raw_text"]=="We agreed to review the database."
 assert client.get(f"/api/recordings/{rec}/analysis").json()["analysis"] is None
 assert not client.get(f"/api/recordings/{rec}").json()["indexed"]
 assert client.patch(f"/api/recordings/{rec}/transcript",json={"revision":1,"segments":[{"id":sid,"text":"stale"}]}).status_code==409

def test_retrieved_unknown_ids_and_owners_discarded(rec):
 with SessionLocal() as db:segments=list(db.scalars(select(Segment).where(Segment.recording_id==rec)))
 valid,rejected=validate_evidence([{"text":"unsupported","evidence":[{"segment_id":"fake","quote":"fake"}]}],segments)
 assert not valid and rejected==1
 valid,_=validate_evidence([{"text":"review","owner":"Invented owner","deadline":"Friday","evidence":[{"segment_id":segments[0].id,"quote":segments[0].text}]}],segments)
 assert valid[0]["owner"] is None and valid[0]["deadline"] is None
 assert answer("What is not present?",segments,[],"extractive")["answer"]==REFUSAL

def test_broad_topic_question_uses_current_grounded_overview(rec):
 with SessionLocal() as db:segments=list(db.scalars(select(Segment).where(Segment.recording_id==rec)))
 retrieved=[{"semantic":.5,"overlap":0,"chunk":SimpleNamespace(segment_ids=[segments[0].id])}]
 overview="The meeting covered database review, delivery planning, and the stated delay risk."
 result=answer("What were the main topics?",segments,retrieved,"neural",overview)
 assert result["answer"]==overview
 assert result["evidence"][0]["quote"]==segments[0].text
 assert result["model"]=="analysis-overview+retrieval"

def test_weak_partial_overlap_is_refused_before_generation(rec):
 with SessionLocal() as db:segments=list(db.scalars(select(Segment).where(Segment.recording_id==rec)))
 retrieved=[{"semantic":.1,"overlap":.33,"chunk":SimpleNamespace(segment_ids=[segments[0].id])}]
 assert answer("What did the speaker say about Jupiter?",segments,retrieved,"neural")["answer"]==REFUSAL

def test_conservative_decisions(rec):
 with SessionLocal() as db:segments=list(db.scalars(select(Segment).where(Segment.recording_id==rec)))
 output=extractive(segments)
 assert output["decisions"][0]["status"]=="confirmed"
 assert output["risks"]
 segments[0].corrected_text="We have not decided whether to proceed."
 assert not extractive(segments)["decisions"]

def test_source_supported_actions_and_no_lecture_false_positive(rec):
 with SessionLocal() as db:segments=list(db.scalars(select(Segment).where(Segment.recording_id==rec)))
 segments[0].corrected_text="Priya will send the report by Friday."
 segments[0].speaker="Speaker 1"
 output=extractive(segments)
 assert output["action_items"][0]["owner"]=="Priya"
 assert output["action_items"][0]["deadline"]=="Friday"
 segments[0].corrected_text="We will discuss syntax trees and operator precedence."
 assert not extractive(segments, "lecture")["action_items"]

def test_slide_results_include_nearby_spoken_context(client,rec,tmp_path):
 image=tmp_path/"slide.jpg";image.write_bytes(b"not requested by this endpoint")
 with SessionLocal() as db:
  db.add(Slide(recording_id=rec,timestamp=2.0,image_path=str(image),text="Architecture overview"));db.commit()
 result=client.get(f"/api/recordings/{rec}/slides").json()
 assert result[0]["text"]=="Architecture overview"
 assert result[0]["context"][0]["text"]=="We agreed to review the database."

def test_exports_and_persistence(client,rec):
 for fmt in ["txt","srt","vtt","json","csv","pdf","docx"]:
  r=client.post(f"/api/recordings/{rec}/export",json={"format":fmt})
  assert r.status_code==200 and len(r.content)>10
 assert b"00:00:00,000 --> 00:00:05,000" in client.post(f"/api/recordings/{rec}/export",json={"format":"srt"}).content
 with SessionLocal() as db:assert db.get(Recording,rec).title=="Meeting test"

def test_missing_model_is_honest(monkeypatch):
 import ml.runtime as runtime
 monkeypatch.setattr(runtime,"model_manifest",lambda:{})
 import pytest
 with pytest.raises(ModelUnavailable):runtime.model_entry("nlp")

def test_origin_guard_and_strict_schema(client,rec):
 assert client.post(f"/api/recordings/{rec}/process",json={},headers={"Origin":"https://untrusted.example"}).status_code==403
 assert client.post(f"/api/recordings/{rec}/ask",json={"question":"What?","unknown":True}).status_code==422

def test_settings_persist(client):
 p=client.get("/api/settings").json();p["theme"]="dark";p["cpu_threads"]=2
 assert client.put("/api/settings",json=p).status_code==200
 assert client.get("/api/settings").json()["theme"]=="dark"

def test_cross_turn_approval_and_contracted_commitment():
    lines = ["It might be good if we piloted a help desk.", "Great idea. Let's try that next week.",
             "I'll look for volunteers.", "We have a troubling trend in attendance."]
    segments = [SimpleNamespace(id=str(i), text=t, start=i*4, end=i*4+3, speaker=None) for i,t in enumerate(lines)]
    result = extractive(segments,"meeting")
    decision, = result["decisions"]
    assert decision["status"] == "confirmed"
    assert [e["segment_id"] for e in decision["evidence"]] == ["0","1"]
    assert result["action_items"][0]["deadline"] == "next week"
    assert result["action_items"][1]["owner"] is None
    assert result["study_notes"] and result["risks"] and result["revision_questions"]
    segments[1].text="We need more information."
    assert extractive(segments)["decisions"][0]["status"] == "proposed"
