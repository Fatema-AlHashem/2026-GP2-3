"""Exercise the production workflow and two independent process boots using only disposable fixtures."""
import argparse
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
ORIGIN = "https://fixture.invalid"
SOURCE = "http://10.77.0.21:8080/video"


def check_boot(first):
    sys.path.insert(0,str(Path.cwd()))
    from main import app
    from model import db, query
    import camera
    import operating_profile as profile
    assert Path(db.DB_PATH).resolve()==(Path.cwd()/"fixture.db").resolve()
    assert not camera._live_reid_sessions and not camera.camera_states and not camera.last_alert_time
    assert not camera.hand_debug_settings and not camera.live_stream_hub.is_running(1)
    cfg=camera.get_hand_debug_mode(1)
    assert cfg["model"]==profile.HAND and cfg["reid_mode"]==profile.REID and camera.HEAD_MODEL=="directmhp"
    assert camera.get_camera_state(1)["roi"] is None
    if not first:
        with closing(db.get_connection()) as conn:
            assert conn.execute("SELECT source FROM cameras WHERE id=1").fetchone()==(SOURCE,)
            assert conn.execute("SELECT count(*) FROM alerts").fetchone()[0]==1
            assert conn.execute("SELECT count(*) FROM recording_permissions").fetchone()[0]>=1
            assert conn.execute("SELECT count(*) FROM sms_logs").fetchone()==(0,)
        assert (Path("snapshots")/"saved.jpg").is_file()
        assert list(Path("debug_reports/annotated_videos").rglob("*.mp4"))
        assert all(b["status"]=="completed" for b in json.loads(Path("debug_reports/batch_processing/batches.json").read_text()))
        print("Second process: clean AI state, no active cameras, saved configuration and evidence present.")
        return
    import cv2
    import numpy as np
    import av
    from head_models.directmhp_head import DirectMHPHead
    assert profile.batch_compatible({"hand_model":profile.HAND,"reid_mode":profile.REID})
    assert not profile.batch_compatible({"hand_model":"mediapipe","reid_mode":"legacy"})
    with patch.dict(os.environ, {"EYECEPT_DIRECTMHP_DEVICE":"AUTO"}):
        try: DirectMHPHead()
        except RuntimeError: pass
        else: raise AssertionError("Invalid backend accepted")
    password=secrets.token_urlsafe(14)+"9Aa!"
    assert query.create_user("Fixture Operator","fixture.eyecept@gmail.com",password,"Security Operator",None)
    with closing(db.get_connection()) as conn, conn:
        conn.execute("INSERT INTO cameras(name,source,camera_type) VALUES (?,?,?)",("Camera fixture",SOURCE,"ip"))
        conn.execute("INSERT INTO alerts(level,snapshot_path,camera_id) VALUES (1,'snapshots/saved.jpg',1)")
    Path("snapshots").mkdir(exist_ok=True)
    assert cv2.imwrite("snapshots/saved.jpg",np.zeros((64,64,3),np.uint8))
    writer=cv2.VideoWriter("fixture.mp4",cv2.VideoWriter_fourcc(*"mp4v"),10,(96,64))
    assert writer.isOpened()
    for i in range(3): writer.write(np.full((64,96,3),i*25,np.uint8))
    writer.release()
    video=Path("fixture.mp4").read_bytes()
    c=app.test_client()
    def get(url):return c.get(url,base_url=ORIGIN)
    def token(body):return re.search(rb'name="csrf_token" value="([^"]+)"',body)[1].decode()
    uri="/login?role=Security%20Operator"
    signed_in=c.post(uri,base_url=ORIGIN,data={"email":"fixture.eyecept@gmail.com","password":password,
                  "csrf_token":token(get(uri).data)})
    assert signed_in.status_code==302 and signed_in.headers["Location"]=="/"
    page=get("/operator_monitoring").data
    assert b"selected>Managed ReID" in page and b"selected>PINTO" in page
    handle=re.search(rb'data-replay-session="([^"]+)"',page)[1].decode()
    with c.session_transaction(base_url=ORIGIN) as s:csrf=s["csrf"]
    def post(url,**kw):return c.post(url,base_url=ORIGIN,headers={"X-CSRF-Token":csrf},**kw)
    def wait(done):
        limit=time.monotonic()+150
        while time.monotonic()<limit:
            status=done()
            if status in ("failed","completed"): break
            time.sleep(.25)
        assert status=="completed",status
    with patch.object(camera,"send_sms_gateway",side_effect=AssertionError("Unexpected real delivery")) as sms:
        assert post("/hand_debug_config/1",data={"hand_model":"mediapipe"}).status_code==400
        assert post("/api/batches",json={"camera_id":1,"reid_mode":"legacy"}).status_code==400
        assert post("/hand_debug_config/1",data={"source_mode":"live"}).json["hand_model"]==profile.HAND
        assert not camera.live_stream_hub.is_running(1)
        assert post("/set_roi",json={"camera_id":1,"x1":1,"y1":2,"x2":120,"y2":90}).status_code==200
        assert post("/hand_debug_config/1",data={"source_mode":"mp4","session_id":handle,
               "video":(BytesIO(video),"sample.mp4")}).json["reid_mode"]==profile.REID
        stream=get("/video_feed/1?source_mode=mp4&session_id="+handle)
        assert stream.status_code==200 and b"X-Eyecept-Metadata" in stream.data
        stream.close()
        batch=post("/api/batches",json={"name":"fixture","camera_id":1}).json
        assert (batch["hand_model"],batch["reid_mode"])==(profile.HAND,profile.REID)
        url="/api/batches/"+batch["id"]
        assert post(url+"/upload",data={"files":(BytesIO(video),"sample.mp4")}).status_code==200
        assert post(url+"/queue").status_code==200
        wait(lambda: get("/api/batches").json[0]["status"])
        completed=get("/api/batches").json[0]["videos"][0]
        assert completed["status"]=="completed"
        meta=json.loads(Path(completed["output_metadata"]).read_text().splitlines()[0])
        assert (meta["person_pipeline_mode"],meta["hand_model"],meta["reid_mode"],meta["person_confidence"])==(
                    profile.PERSON,profile.HAND,profile.REID,profile.PERSON_CONF)
        import paired_routes
        generate=camera.generate_frames
        pair=[]
        def track_pair(*args,**kwargs):
            cfg=kwargs["debug_config_override"]
            pair.append((cfg["model"],cfg["reid_mode"],cfg["simulation_gallery"]))
            return generate(*args,**kwargs)
        with patch.object(camera,"generate_frames",side_effect=track_pair):
            response=post("/paired_replay",data={"a":(BytesIO(video),"a.mp4"),"b":(BytesIO(video),"b.mp4")})
            assert response.status_code==201
            jid=response.json["id"]
            wait(lambda:get("/paired_replay/"+jid).json["status"])
            assert len(pair)==2 and all(x[:2]==(profile.HAND,profile.REID) for x in pair) and pair[0][2] is pair[1][2]
            with av.open(str(paired_routes.jobs[jid].root/"combined.mp4")) as f: assert next(f.decode(video=0)).width>0
            post("/paired_replay/"+jid+"/reset")
        sms.assert_not_called()
    camera.last_alert_time["fixture"]=42
    camera.get_live_reid_session("managed")["next_id"]=97
    assert camera.get_camera_state(1)["roi"] is not None
    print("First process: production routes, profile, exports, private paired gallery, ROI and stubbed delivery passed.")


def check_unlocked():
    """Default production profile: experimental options stay available; the final configuration is preselected."""
    sys.path.insert(0,str(Path.cwd()))
    from main import app
    from model import query
    import camera
    import operating_profile as profile
    import execution_backends as backends
    assert profile.production() and not profile.locked() and backends.execution_mode()=="LOCAL"
    assert profile.batch_compatible({"hand_model":"mediapipe","reid_mode":"legacy"})
    password=secrets.token_urlsafe(14)+"9Aa!"
    assert query.create_user("Fixture Operator Two","unlocked.eyecept@gmail.com",password,"Security Operator",None)
    c=app.test_client()
    def get(url):return c.get(url,base_url=ORIGIN)
    def token(body):return re.search(rb'name="csrf_token" value="([^"]+)"',body)[1].decode()
    uri="/login?role=Security%20Operator"
    signed_in=c.post(uri,base_url=ORIGIN,data={"email":"unlocked.eyecept@gmail.com","password":password,
                  "csrf_token":token(get(uri).data)})
    assert signed_in.status_code==302 and signed_in.headers["Location"]=="/"
    from model import db
    with closing(db.get_connection()) as conn:
        rows=conn.execute("SELECT id,name,is_active FROM cameras").fetchall()
    print("Unlocked process cameras:",rows)
    page=get("/operator_monitoring").data
    if b'value="mediapipe"' not in page:
        at=page.find(b'hand-model-')
        print("Monitoring page excerpt:",page[max(0,at-200):at+600] if at>=0 else page[:600])
    for option in (b'value="mediapipe"',b'value="yolo_verified"',b'value="pinto_wb28_conf035"',
                   b'value="legacy"',b'value="experiment_d"'):
        assert option in page,option
    assert page.count(b'value="pinto_wb28_conf025" selected')==2 and page.count(b'value="managed" selected')==2
    assert b'id="hand-model-1" disabled' not in page and b'id="batch-model" aria-label="Hand model" disabled' not in page
    with c.session_transaction(base_url=ORIGIN) as sess:csrf=sess["csrf"]
    def post(url,**kw):return c.post(url,base_url=ORIGIN,headers={"X-CSRF-Token":csrf},**kw)
    with patch.object(camera,"send_sms_gateway",side_effect=AssertionError("Unexpected real delivery")):
        default=post("/hand_debug_config/1",data={"source_mode":"live"})
        assert default.status_code==200 and (default.json["hand_model"],default.json["reid_mode"])==(profile.HAND,profile.REID)
        chosen=post("/hand_debug_config/1",data={"source_mode":"live","hand_model":"mediapipe","reid_mode":"legacy"})
        assert chosen.status_code==200 and (chosen.json["hand_model"],chosen.json["reid_mode"])==("mediapipe","legacy")
        assert not camera.live_stream_hub.is_running(1)
        batch=post("/api/batches",json={"name":"experimental","camera_id":1,"hand_model":"mediapipe","reid_mode":"legacy"})
        assert batch.status_code in (200,201) and batch.json["hand_model"]=="mediapipe"
    backend_report=get("/api/execution_backends").json
    assert backend_report["execution_mode"]=="LOCAL"
    print("Unlocked process: experimental options available, final configuration preselected and default.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child",choices=["first","second","unlocked"])
    a=p.parse_args()
    if a.child=="unlocked":
        check_unlocked()
        return
    if a.child:
        check_boot(a.child=="first")
        return
    with tempfile.TemporaryDirectory(prefix="eyecept-restart-") as tmp:
        root=Path(tmp)
        for name in (BASE/"app-files.txt").read_text().splitlines():
            dest=root/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/"app"/name,dest)
        for name in ("yolo","mpl"): (root/name).mkdir()
        env=dict(os.environ,EYECEPT_SECRET_KEY=secrets.token_urlsafe(48),EYECEPT_ENV="production",EYECEPT_SMS_ENABLED="0",
                 EYECEPT_PUBLIC_ORIGIN=ORIGIN,EYECEPT_DATABASE_PATH=str(root/"fixture.db"),EYECEPT_ALLOWED_CAMERA_URLS=SOURCE,
                 EYECEPT_DIRECTMHP_DEVICE="CPU",EYECEPT_EXECUTION_MODE="LOCAL",EYECEPT_HAND_DEVICE="cpu",CUDA_VISIBLE_DEVICES="",
                 EYECEPT_LOCK_FINAL_CONFIGURATION="1",
                 YOLO_CONFIG_DIR=str(root/"yolo"),MPLCONFIGDIR=str(root/"mpl"),PYTHONDONTWRITEBYTECODE="1",YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false")
        env.pop("PYTHONPATH",None)
        for k in ("EMAIL_USER","EMAIL_PASS","SMSGATE_URL","SMSGATE_USERNAME","SMSGATE_PASSWORD"):
            env.pop(k,None)
        for which in ("first","second"):
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--child",which],env=env,cwd=root,check=True)
        env["EYECEPT_LOCK_FINAL_CONFIGURATION"]="0"
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--child","unlocked"],env=env,cwd=root,check=True)


if __name__=="__main__":
    main()
