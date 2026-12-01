import os
import uuid
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / ".cache" / "tests" / uuid.uuid4().hex
TEMP.mkdir(parents=True)
os.environ["RESONANCE_DATA_DIR"] = str(TEMP)
os.environ["RESONANCE_DATABASE_URL"] = "sqlite:///" + (TEMP / "test.db").as_posix()
from backend.app.db import Base, engine, SessionLocal
from backend.app.main import app
from fastapi.testclient import TestClient

@pytest.fixture(autouse=True)
def database():
 Base.metadata.create_all(engine)
 yield
 with engine.begin() as connection:
  for table in reversed(Base.metadata.sorted_tables): connection.execute(table.delete())

@pytest.fixture
def client():
 with TestClient(app) as c: yield c

@pytest.fixture
def rec():
 from backend.app.db import Recording, Segment
 with SessionLocal() as db:
  r=Recording(title="Meeting test",filename="test.wav",file_path=str(TEMP/"media"/"test"/"original.wav"),media_type="audio",size=100,duration=10,revision=1,language="en")
  db.add(r);db.flush()
  db.add(Segment(recording_id=r.id,position=0,start=0,end=5,raw_text="We agreed to review the database."))
  db.add(Segment(recording_id=r.id,position=1,start=5,end=10,raw_text="There is a risk of delay."))
  db.commit()
  return r.id
