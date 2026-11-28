"""Optional single-volunteer DirectMHP dropout experiment. No new inference."""
import csv
import os
import queue
import threading
import time
from datetime import datetime

CANDIDATES = (0.25, 0.50, 0.75, 1.00, 1.50)
POSES = [('FRONT',20),('LEFT 45',20),('RIGHT 45',20),('LEFT 90',20),
         ('RIGHT 90',20),('UP',20),('DOWN',20),('BACK',20),('SLOW TURN',20)]

def make_schedule():
    phases = [('GET READY / 1 METRE', 8, False, '1m','READY')]
    for d in ('1m','2m','3m'):
        if d != '1m':
            phases.append((f'MOVE TO {d.upper()}',10,False,d,'MOVE'))
        for pose, sec in POSES:
            phases.append((f'PREP {pose}',10,False,d,'PREP'))
            phases.append((pose,sec,True,d,pose))
    return phases

class HeadDropoutTest:
    """Log completed-result observations; NEVER interpret preview repeats as inference."""
    sample_cols=['wall_time','elapsed_s','camera_id','distance','pose','measuring',
                 'head_count','best_conf','yaw','pitch','roll','yolo_tracks','result_gap_s']
    event_cols=['camera_id','distance','pose','start_elapsed_s','end_elapsed_s',
                'gap_s','empty_results','classification']
    def __init__(self,camera_id,base_dir,session_id=None):
        self.camera_id=camera_id
        self.schedule=make_schedule()
        self.started=time.monotonic()
        self.last_inference=None
        self.last_detected=None
        self.last_result_wall=None
        self.empty_count=0
        self.loss_condition=None
        self.last_phase_key=None
        self.completed=False
        self.q=queue.Queue(maxsize=10000)
        folder_name = datetime.now().strftime('%Y%m%d_%H%M%S')+'_cam'+str(camera_id)
        if session_id is not None:
            folder_name += '_' + str(session_id)
        self.folder=os.path.join(base_dir,'head_dropout_tests',folder_name)
        os.makedirs(self.folder,exist_ok=True)
        self.thread=threading.Thread(target=self._writer,daemon=True)
        self.thread.start()
        print('[HEAD TEST] Log folder:',self.folder,flush=True)
    def _writer(self):
        with open(os.path.join(self.folder,'samples.csv'),'w',newline='',encoding='utf-8') as sf, open(os.path.join(self.folder,'events.csv'),'w',newline='',encoding='utf-8') as ef:
            sw=csv.DictWriter(sf,fieldnames=self.sample_cols)
            ew=csv.DictWriter(ef,fieldnames=self.event_cols)
            sw.writeheader();ew.writeheader()
            while True:
                item=self.q.get()
                if item is None:
                    sf.flush();ef.flush();self.q.task_done();break
                kind,data=item
                (sw if kind=='sample' else ew).writerow(data)
                self.q.task_done()
                if kind=='event': ef.flush()
            sf.flush();ef.flush()
    def _put(self,kind,data):
        try: self.q.put_nowait((kind,data))
        except queue.Full: print('[HEAD TEST] WARNING logger queue full',flush=True)
    def phase(self,now=None):
        now=time.monotonic() if now is None else now
        elapsed=now-self.started
        passed=0.
        for i,(name,sec,measure,distance,pose) in enumerate(self.schedule):
            if elapsed < passed+sec:
                return i,name,max(0.,passed+sec-elapsed),measure,distance,pose,elapsed
            passed+=sec
        return len(self.schedule),'TEST COMPLETE',0.,False,'--','DONE',elapsed
    def observe(self,heads,track_ids=(),now=None):
        now=time.monotonic() if now is None else now
        idx,name,remaining,measure,distance,pose,elapsed=self.phase(now)
        if idx==len(self.schedule):
            self.finish()
            return
        key=(idx,distance,pose)
        # Do not combine a dropout across different instructed poses or setup periods.
        if key != self.last_phase_key:
            self.last_detected=None
            self.empty_count=0
            self.loss_condition=None
            self.last_phase_key=key
        count=len(heads)
        best=max(heads,key=lambda x:x['confidence']) if heads else None
        gap_s='' if self.last_inference is None else round(now-self.last_inference,4)
        self._put('sample',dict(wall_time=datetime.now().isoformat(timespec='milliseconds'),
            elapsed_s=round(elapsed,4),camera_id=self.camera_id,distance=distance,
            pose=pose,measuring=int(measure),head_count=count,
            best_conf=round(float(best['confidence']),4) if best else '',
            yaw=round(float(best['yaw']),2) if best else '',
            pitch=round(float(best['pitch']),2) if best else '',
            roll=round(float(best['roll']),2) if best else '',
            yolo_tracks=';'.join(map(str,track_ids)),result_gap_s=gap_s))
        self.last_inference=now
        if not measure: return
        if count:
            if self.empty_count and self.last_detected is not None:
                self._put('event',dict(camera_id=self.camera_id,distance=distance,pose=pose,
                    start_elapsed_s=round(self.last_detected-self.started,4),
                    end_elapsed_s=round(elapsed,4),gap_s=round(now-self.last_detected,4),
                    empty_results=self.empty_count,
                    classification='RECOVERED_AFTER_EMPTY_RESULT'))
            self.last_detected=now
            self.empty_count=0
        elif self.last_detected is not None:
            self.empty_count+=1
    def status(self,now=None):
        now=time.monotonic() if now is None else now
        idx,name,left,measure,distance,pose,elapsed=self.phase(now)
        inference_age=(None if self.last_inference is None else now-self.last_inference)
        state='WAITING' if inference_age is None else ('NO FRESH INFERENCE' if inference_age>.5 else 'RESULT RECENT')
        return f'{distance.upper()} | {name} | {int(left+0.999)}s',f'{int(elapsed//60):02d}:{int(elapsed%60):02d} | {state}'
    def finish(self):
        if self.completed:return
        self.completed=True
        self.q.put(None)
        self.thread.join(timeout=2.0)
        print('[HEAD TEST] Finished; samples.csv and events.csv:',self.folder,flush=True)


def summarize(folder):
    import statistics
    with open(os.path.join(folder,'samples.csv'),newline='',encoding='utf-8') as f:
        samples=[r for r in csv.DictReader(f) if r['measuring']=='1']
    with open(os.path.join(folder,'events.csv'),newline='',encoding='utf-8') as f:
        events=list(csv.DictReader(f))
    print('Measured inferences:',len(samples))
    print('Head box present:',sum(int(r['head_count'])>0 for r in samples))
    print('Recovered detection gaps:',len(events))
    # This describes recovered gaps only, not missing heads at start/end of pose.
    durations=[float(e['gap_s']) for e in events if e['classification']=='RECOVERED_AFTER_EMPTY_RESULT']
    if not durations:
        print('No recovered gaps found. Examine head_count and result_gap_s in samples.csv.')
        return
    for threshold in CANDIDATES:
        covered=sum(x<=threshold for x in durations)
        print(f'{threshold:.2f}s: {covered}/{len(durations)} recovered gaps covered ({100*covered/len(durations):.1f}%)')
    print('Gap maximum:',round(max(durations),3),'s')
