import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train import validate_scratch_no_guide


class ScratchGuardTests(unittest.TestCase):
    def test_explicit_narrow_exception_only(self):
        good={'variant':{'version':7,'mode':'no_guide'},'ablation':{'initialization':'random_no_guide'}}
        self.assertTrue(validate_scratch_no_guide(good,2,True))
        self.assertFalse(validate_scratch_no_guide({},2,False))
        bad=[{}, {'variant':{'version':5,'mode':'no_guide'},'ablation':good['ablation']},
             {'variant':{'version':7,'mode':'guided'},'ablation':good['ablation']}, {'variant':good['variant']}]
        for config in bad:
            with self.assertRaises(ValueError):validate_scratch_no_guide(config,2,True)
        for stage,init,resume in [(1,None,None),(2,'prior.pt',None),(2,None,'last.pt')]:
            with self.assertRaises(ValueError):validate_scratch_no_guide(good,stage,True,init,resume)


if __name__=='__main__':unittest.main()
