"""Offline only. No subprocess, live HTTP/Redis, trainer, cron or GPU."""
import asyncio,json,os,sys,unittest
from pathlib import Path
from unittest.mock import patch,Mock
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import swap as sw
import real_control as rc
import panel

T='TIMEOUT_ERROR'
W='CORRECTNESS_ERROR'
ROOT=D/'review3'/('tests_'+str(os.getpid()))
ROOT.mkdir(mode=0o700)

class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored=rc.records()
        cls.real={r['result']['error_code']:r for r in cls.stored if 'cuda_llm_273239' in r['rows']}
        cls.p=[r for r in map(json.loads,sw.PANEL.read_text().splitlines()) if r['kind']=='strict']
        _,cls.results=panel.load()

    def exercise(self,old,answers,expected_diff):
        for group in ('real','train','eval'):
            with self.subTest(group=group):
                job=ROOT/(self._testMethodName+group)
                job.mkdir()
                attempts=[]
                if group=='real':
                    row=self.real[old]
                    async def send(payload):
                        task=payload['task_id']
                        out=self.real[answers[len(attempts)-1]]['result']
                        return (dict(row['data'],base_task_id=task,task_id=task+'_kernel'),
                                dict(out,base_task_id=task,task_id=task+'_kernel'))
                    def grade(n):
                        attempts.append(n)
                        with patch.object(rc,'records',return_value=[row]):
                            asyncio.run(rc.compare(job,n,send))
                        return sw.read(job/f'real_diff{n}.json')
                else:
                    item=next(x.copy() for x in self.p if x['mode']==group)
                    if old==T:
                        item.update(original_error=T,expected=dict(item['expected'],unresolved=True,correct=False))
                    with (job/'one.jsonl').open('x') as f:print(json.dumps(item),file=f)
                    def offline(cmd,log):
                        k,=panel.kb.records(cmd[cmd.index('--generations')+1])
                        orig=self.results[k,group][1]
                        error=answers[len(attempts)-1]
                        e=dict(orig['evaluation'],error_code=error)
                        if error==W:e['correctness']=False
                        # Deliberately keep other flags unchanged on new timeouts.
                        panel.kb.write_records(cmd[cmd.index('--evaluations')+1],[dict(orig,evaluation=e)])
                    def grade(n):
                        attempts.append(n)
                        with patch.object(sw,'PANEL',job/'one.jsonl'),patch.object(panel.kb,'call',side_effect=offline):
                            sw.panel_pass(job,n)
                        return sw.read(job/f'diff{n}.json')
                if expected_diff:
                    with self.assertRaisesRegex(RuntimeError,'persistent discrepancy'):
                        sw.candidate_ok(grade,lambda:True)
                else:self.assertTrue(sw.candidate_ok(grade,lambda:True))
                self.assertEqual(attempts,list(range(1,len(answers)+1)))
                if old==T:
                    if group=='real':
                        p,=(job/'real1').glob('*.json')
                        r=sw.read(p)
                        self.assertEqual(r['before']['error'],T)
                        self.assertEqual(r['after']['error'],answers[0])
                        self.assertEqual(r['original'],'parallel_task_008504_88fb1464_kernel')
                        self.assertEqual(r['result']['correctness'],answers[0] is None)
                    else:
                        p,=(job/f'grade1_{group}').glob('stored_timeout_*.json')
                        r=sw.read(p)
                        self.assertEqual(r['before']['original_error'],T)
                        self.assertEqual(r['after']['evaluation']['error_code'],answers[0])
                        self.assertEqual(r['after']['evaluation']['correctness'],answers[0] is None)
    def test_old_timeout_new_success(self):self.exercise(T,[None],False)
    def test_old_success_two_timeouts(self):self.exercise(None,[T,T],True)
    def test_old_success_timeout_then_same(self):self.exercise(None,[T,None],False)
    def test_old_timeout_new_wrong(self):self.exercise(T,[W],False)

    def test_budget(self):
        job=ROOT/'times'
        job.mkdir()
        def verify_only(replace,verify,*args):verify()
        with patch.object(sw,'transaction',side_effect=verify_only),patch.object(sw,'cron_switch',return_value=('none','none')), \
             patch.object(sw,'released',return_value=7651),patch.object(sw,'ledger_ok',return_value=True), \
             patch.object(sw,'clock',side_effect=[1000,1539,1799]),patch.object(sw,'grade',return_value={}) as grade, \
             patch.object(sw,'until',return_value={}) as wait:
            sw.transfer(job,7651)
        self.assertEqual([c.args[2] for c in grade.call_args_list],[1540,1800])
        self.assertEqual([c.args[0] for c in wait.call_args_list],[1619,1830])

    def test_milestone(self):
        obs=ROOT/'obs'
        with patch.object(sw,'OBS',obs),patch.object(sw,'held',side_effect=lambda p:p.name!='generation.lock'):
            with self.assertRaisesRegex(RuntimeError,'7650'):sw.observers(7649)
            with self.assertRaises(FileNotFoundError):sw.observers(7650)
            for s in [7650,7700]:
                p=obs/f'eval{s}'
                p.mkdir(parents=True)
                sw.save(p/'joined.json',dict(step=s))
                with self.assertRaises(FileNotFoundError):sw.observers(s)
                sw.save(p/'grading_done.json',dict(step=s,joined=sw.sha(p/'joined.json')))
                with patch.object(Path,'glob',return_value=[]):sw.observers(s)
            with patch.object(sw,'sha',return_value='bad'):
                with self.assertRaises(AssertionError):sw.observers(7700)

    def test_new_start_failure(self):
        job=ROOT/'installation'
        job.mkdir()
        restore=Mock()
        restart=Mock(side_effect=RuntimeError('mock startup failure'))
        def after_install(*_):
            ok=lambda:None
            sw.transaction(ok,ok,ok,restore,restart)
        with patch.object(sys,'argv',['swap.py','--execute']),patch.object(sys,'executable','/usr/bin/python3'), \
             patch.object(sw,'HERE',job),patch.object(sw,'authorized',return_value={}),patch.object(sw,'dry'), \
             patch.object(sw.os,'getpriority',return_value=0),patch.object(sw.os,'umask'),patch.object(sw,'request'), \
             patch.object(sw,'released',return_value=7651),patch.object(sw,'transfer',side_effect=after_install), \
             patch.object(sw,'resume') as resume,patch.object(sw,'log') as log:
            with self.assertRaises(SystemExit) as err:sw.main()
        self.assertEqual(err.exception.code,1)
        restart.assert_called_once_with(sw.NEW)
        restore.assert_not_called()
        resume.assert_not_called()
        log.assert_called_once()
        self.assertIn('ALERT',log.call_args.args[0])
        self.assertIn('mock startup failure',next(job.glob('job_*/failure.json')).read_text())

if __name__=='__main__':unittest.main(verbosity=2)
