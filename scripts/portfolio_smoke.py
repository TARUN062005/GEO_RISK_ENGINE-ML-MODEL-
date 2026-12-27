"""Offline contract drill using a fresh, loopback-only mongod and a test model."""
import asyncio
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from unittest.mock import patch

from motor.motor_asyncio import AsyncIOMotorClient

from app.routes.analyze import ModeResult
from core.orchestrator import analyze_single_mode_v5
from ml.inference import portfolio
from ml.inference.pipeline import run_ml_inference_batch
from storage.schema import EnrichedEvent, to_mongo_doc


async def smoke(port, reader):
    client = AsyncIOMotorClient("127.0.0.1", port, directConnection=True,
                               tz_aware=True, serverSelectionTimeoutMS=15000)
    try:
        collection = await client.smoke_portfolio.create_collection("events")
        await collection.create_index([("location","2dsphere")])
        card = {"version":"fixture", "files":{"model.onnx":"fixture"}}
        prediction = dict.fromkeys(portfolio.RISK_LABELS | {"safe"}, .01)
        prediction.update(cyber=.92, airspace=.87)
        with patch.dict(os.environ, ML_MODE="active", ML_BUNDLE="fixture",
                        ML_MANIFEST_SHA256="fixture", SHADOW_ML_ENABLED="false"), \
             patch.object(portfolio, "load_bundle", return_value=(card,None,None)), \
             patch.object(portfolio, "predict", return_value=(prediction,
                                                               ["cyber","airspace"])):
            annotation = run_ml_inference_batch([("fixture","Fixture")])[0]
        assert annotation.labels == ["cyber","airspace"]
        event = EnrichedEvent(event_id="fixture", source="manual", raw_text="Fixture",
                              published_at=datetime.now(timezone.utc), ingested_at=datetime.now(timezone.utc),
                              location={"type":"Point","coordinates":[40,10]}, ml=annotation)
        await collection.insert_one(to_mongo_doc(event))
        result = await analyze_single_mode_v5("A","B","air",collection,geometry=[(40,10),(40.01,10)])
        mode = ModeResult.model_validate(result["modes"]["air"])
        assert mode.events[0].model_dump()["label_source"] == portfolio.SOURCE
        subprocess.run(["node","-e", """
          const data=JSON.parse(require("fs").readFileSync(0,"utf8"));
          const {coverage}=require(process.argv[1]);
          if(coverage(data).evidenceCount!==1 || data.events[0].labels.length!==2) process.exit(1);
        """, str(reader.resolve())], input=mode.model_dump_json(), text=True, check=True)
        print("PASS worker fixture, local MongoDB, ModeResult, RouteGuardian coverage")
    finally:
        client.close()


if __name__ == "__main__":
    import sys
    reader = Path(sys.argv[1])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    folder = tempfile.mkdtemp(prefix="portfolio-test-")
    server = subprocess.Popen(["mongod","--bind_ip","127.0.0.1","--port",str(port),
                               "--dbpath",folder,"--logpath",str(Path(folder)/"db.log")])
    try:
        asyncio.run(smoke(port, reader))
    finally:
        server.terminate()
        server.wait(timeout=20)
