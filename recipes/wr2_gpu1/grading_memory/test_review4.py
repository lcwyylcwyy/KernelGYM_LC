import sys, unittest, tempfile
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import swap as w

class Stopped(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=w.HERE/'review4')
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)

    def test_live_stopped_and_refusals(self):
        self.assertEqual(w.stopped(),7651)
        for kw in [dict(held=lambda p:True), dict(END=w.LEDGER),
                   dict(marker=lambda:7652),dict(OPS=self.d)]:
            with patch.multiple(w,**kw), self.assertRaises((AssertionError,FileNotFoundError)):
                w.stopped()
        newer=self.d/'global_step_7652'
        newer.mkdir()
        (newer/'.ssd_written').touch()
        glob=Path.glob
        def extra(p,pat):
            yield from glob(p,pat)
            if pat=='global_step_*':yield newer
        with patch.object(Path,'glob',extra),self.assertRaises(AssertionError):
            w.stopped()

    def test_wait(self):
        def deadline(t,fn):
            self.assertAlmostEqual(t-w.clock(),5400,delta=1)
            with self.assertRaises(FileNotFoundError):fn()
            raise TimeoutError
        with patch.multiple(w,stopped=lambda:7651,until=deadline,
                            observers=Mock(side_effect=FileNotFoundError)),self.assertRaises(TimeoutError):
            w.from_stopped(self.d)
        self.assertFalse((self.d/'intent.json').exists())

    def simulate(self,mode):
        events=[]
        cron=['old']
        def begin(v,j):
            events.append(('begin',v.new))
            if v.new:w.save(j/'new_pid.json',{})
        def stop(v,p,j,n):
            events.append(('stop',v.new))
            w.save(j/(n+'_stop.json'),{})
        def resume(v,s,j):
            events.append(('resume',v.new,s))
            if mode=='failed':raise RuntimeError('simulated failure')
            w.save(j/'resumed.json',{})
        def grade(j,n,end,kind='panel'):
            events.append((kind,n))
            return kind=='real' and mode=='reject'
        def listing(cmd,*a):
            return cron[0] if cmd=='crontab' else '.'+w.LOCK
        deny=Mock(side_effect=AssertionError('external operation'))
        notes=Mock()
        noop=lambda *a:True
        with patch.multiple(w,HERE=self.d,POOL=self.d/'none',END=self.d/'stop',
                authorized=lambda:{},dry=noop,request=deny,stopped=lambda:7651,
                observers=noop,quiet=noop,empty_key=noop,inventory=lambda *a:{'controller':{}},
                stop_pool=stop,stash=noop,begin=begin,grade=grade,idle_memory=noop,checks=noop,
                cron_switch=lambda x:('old','new'),cron_replace=lambda a,b:cron.__setitem__(0,b),
                output=listing,change_watch=noop,watcher=noop,control=lambda v:None,
                resume=resume,log=notes),patch.multiple(w.os,getpriority=lambda *a:0,umask=noop,kill=deny), \
                patch.multiple(w.sp,run=deny,Popen=deny),patch.dict(sys.modules,proof=SimpleNamespace(proof=noop)), \
                patch.multiple(sys,argv=['swap.py','--execute','--from-stopped'],executable='/usr/bin/python3'):
            if mode=='reject':
                with self.assertRaisesRegex(RuntimeError,'persistent discrepancy'):w.main()
            elif mode=='failed':
                with self.assertRaises(SystemExit) as e:w.main()
                self.assertEqual(e.exception.code,1)
                self.assertEqual(sum(c.args[0].startswith('ALERT') for c in notes.call_args_list),1)
            else:w.main()
        deny.assert_not_called()
        job,=self.d.glob('job_*')
        self.assertEqual((job/'failure.json').exists(),mode!='ok')
        self.assertFalse((self.d/'stop').exists())
        self.assertTrue(w.ledger_ok(job))
        self.assertEqual(cron[0],'old' if mode=='reject' else 'new')
        expected=[('stop',False),('begin',True),('panel',1),('real',1)]
        if mode=='reject':expected.extend([('real',2),('stop',True),('begin',False)])
        self.assertEqual(events,expected+[('resume',mode!='reject',7651)])

    def test_success(self):self.simulate('ok')
    def test_rejection(self):self.simulate('reject')
    def test_failed_start(self):self.simulate('failed')

if __name__=='__main__':unittest.main(verbosity=2)
