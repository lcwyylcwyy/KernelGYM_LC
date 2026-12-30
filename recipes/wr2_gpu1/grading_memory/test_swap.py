"""No live service, GPU, Redis, cron, training command or process control."""
import sys,unittest,json,os
from pathlib import Path
from unittest.mock import patch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import swap as sw
import panel

class Tests(unittest.TestCase):
    def test_unsafe_preflight_is_detected(self):
        self.assertTrue(sw.paths_pin(sw.OLD))
        self.assertTrue(sw.paths_pin(sw.NEW))
        with patch.object(sw.NEW,'root',sw.OLD.root):
            self.assertFalse(sw.paths_pin(sw.NEW))

    def test_7631_roundtrip(self):
        import real_control as rc
        import runpy, asyncio
        sys.path.insert(0,str(sw.NEW.root))
        from kernelgym.workflow.kernelbench_helpers import _create_paired_tasks
        from kernelgym.schema.task import EvaluationTask
        req=runpy.run_path(str(sw.NEW.root/'kernelgym/server/api/models.py'))['EvaluationRequest']
        rows=rc.records()
        job=D/f'real_sim_{os.getpid()}'
        job.mkdir()
        seen=[]
        fail=rows[31]
        async def result(payload):
            tag=payload['task_id']
            self.assertFalse(payload['is_valid'])
            self.assertTrue(payload['force_refresh'])
            record=rows[int(tag[-2:])] if '_1_' in tag else fail
            seen.append(record['task'])
            obj=req(**payload)
            _,task=_create_paired_tasks(EvaluationTask.from_dict(json.loads(obj.model_dump_json())))
            raw=dict(task.to_dict(),task_type='kernel_evaluation')
            out=dict(record['result'],task_id=tag+'_kernel',base_task_id=tag)
            if record==fail and len(seen)<=45:out['correctness']=not out['correctness']
            return raw,out
        asyncio.run(rc.compare(job,1,result))
        self.assertEqual(set(sw.read(job/'real_diff1.json')),{fail['task']})
        asyncio.run(rc.compare(job,2,result))
        self.assertEqual(sw.read(job/'real_diff2.json'),{})
        self.assertEqual(len(seen),46)
        self.assertEqual(set(seen),{r['task'] for r in rows})
        self.assertEqual(seen[-1],fail['task'])

    def test_http_replay_no_network(self):
        import real_control as rc, asyncio, observe
        from unittest.mock import Mock
        import httpx
        rows=rc.records()
        job=D/f'mock_http_{os.getpid()}'
        job.mkdir()
        db=Mock()
        db.exists.return_value=0
        cache={}
        posts=[]
        def receive(req):
            self.assertEqual(req.url.host,'127.0.0.1')
            self.assertEqual(req.url.port,18277)
            if req.method=='GET':return httpx.Response(404)
            self.assertEqual(req.url.path,'/evaluate')
            data=json.loads(req.content)
            base=data['task_id']
            t=base+'_kernel'
            orig=rows[int(base[-2:])]
            self.assertEqual(data['kernel_code'],orig['data']['kernel_code'])
            self.assertEqual(data['reference_code'],orig['data']['reference_code'])
            cache[observe.PREFIX+'task:'+t,'data']=json.dumps(dict(orig['data'],task_id=t,base_task_id=base))
            cache[observe.PREFIX+'result:'+t,'result']=json.dumps(dict(orig['result'],task_id=t,base_task_id=base))
            posts.append(t)
            return httpx.Response(200,json={'task_id':base})
        db.hget.side_effect=lambda a,b:cache[a,b]
        client=httpx.AsyncClient(transport=httpx.MockTransport(receive))
        with patch.object(observe,'db',db),patch.object(httpx,'AsyncClient',return_value=client):
            asyncio.run(rc.run(job,1))
        self.assertEqual(len(set(posts)),45)
        self.assertEqual(sw.read(job/'real_diff1.json'),{})

    def test_ledger(self):
        self.assertEqual(sw.LEDGER.read_bytes(),(sw.NEW.trainer/'ops/recovery_attempts.json').read_bytes())
        self.assertEqual([a['step'] for a in sw.read(sw.LEDGER)],[7561,7630,7651])

    def test_generator_isolation(self):
        ext='/home/lingc1/cc_speedup_20261221/'
        cmd=['python',ext+'generate_native_cot_spawn_safe_20261009.py','--dataset',ext+'p.parquet']
        other='GPU-12345678-1234-1234-1234-1234567890ab'
        self.assertTrue(sw.unrelated_generator(cmd,other))
        for assignment in (sw.GPU,'0','1','',other+','+sw.GPU):
            self.assertFalse(sw.unrelated_generator(cmd,assignment))
        for othercmd in (cmd[:-1],cmd+['localhost:18277'],cmd[:-1]+[str(sw.OBS/'a')],cmd+[str(sw.RUN)]):
            self.assertFalse(sw.unrelated_generator(othercmd,other))

    def test_busy_milestone(self):
        with patch.object(sw,'held',side_effect=[True,True,True]):
            with self.assertRaises(AssertionError):sw.observers(7650)

    def test_ni19_not_authorized(self):
        with patch.object(sys,'argv',['swap.py','--execute']),patch.object(sw,'authorized') as gate:
            with self.assertRaisesRegex(RuntimeError,'nice 0'):sw.main()
            gate.assert_not_called()

    def test_no_permit(self):
        with patch.object(sw,'APPROVAL',D/'no-such-document'):
            with self.assertRaises(FileNotFoundError):sw.authorized()

    def test_no_side_effects(self):
        with patch.object(sw,'authorized',side_effect=ValueError()), patch.object(sw,'marker') as m:
            with self.assertRaises(ValueError):sw.request(None)
            m.assert_not_called()

    def test_rehearse(self):
        for failed in ('ok','replace','diff','verify','install','rollback','recover'):
            states=[]
            def stage(k):
                states.append(k)
                if failed==k or (failed=='rollback' and k=='install'):raise ValueError()
            def verify():
                stage('verify')
                def play(a):
                    stage('compare'+str(a))
                    return failed=='diff' or (a==1 and failed=='recover')
                sw.candidate_ok(play,lambda:stage('idle'))
            try:
                sw.transaction(lambda:stage('replace'),verify,lambda:stage('install'),
                    lambda:stage('rollback'),lambda v:stage('resume_new' if v.new else 'resume_old'))
            except (ValueError,RuntimeError):
                self.assertNotIn(failed,('ok','recover'))
            self.assertEqual([s for s in states if s.startswith('resume')],
                    ['resume_new' if failed in ('ok','recover') else 'resume_old'])
            self.assertEqual('compare2' in states,failed in ('diff','recover'))
            print('simulate',failed,states)

    def test_one_disagreement(self):
        # The client is stubbed BEFORE it can run. Feed the real 7600 answers
        # through the exact scoring path; inject an incorrect recorded label.
        b=panel.kb
        _,v=panel.load()
        sent=[]
        def offline(cmd,log):
            def arg(s):return cmd[cmd.index(s)+1]
            self.assertIn('--correctness-only',cmd)
            self.assertIn('--force-refresh',cmd)
            self.assertEqual(arg('--server-url'),'http://127.0.0.1:18277')
            self.assertEqual(arg('--task-timeout'),150)
            q=b.records(arg('--generations'))
            mode=log.parent.name.split('_')[-1]
            sent.append((mode,len(q)))
            b.write_records(arg('--evaluations'),[v[key,mode][1] for key in q])
        job=D/f'score_sim_{os.getpid()}'
        job.mkdir()
        panelrows=[json.loads(x) for x in sw.PANEL.read_text().splitlines()]
        t=next(t for t in panelrows if t['mode']=='eval')
        t['expected']['runnable']=not t['expected']['runnable']
        with (job/'fault.jsonl').open('x') as f:
            for r in panelrows:print(json.dumps(r),file=f)
        with patch.object(b,'call',side_effect=offline):
            with patch.object(sw,'PANEL',job/'fault.jsonl'):sw.panel_pass(job,1)
            sw.panel_pass(job,2)
        self.assertEqual(sent,[('train',100),('eval',11),('eval',1)])
        self.assertEqual(len(sw.read(job/'diff1.json')),1)
        self.assertEqual(sw.read(job/'diff2.json'),{})
        print('offline calls',sent,'only the mismatch retried')

if __name__=='__main__':unittest.main(verbosity=2)
