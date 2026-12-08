"""Check that the cascade waits for actual Stage-1 completion."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'continuation', Path(__file__).resolve().parents[1] / 'scripts/continue_long_record.py')
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.work = Path(self.temp.name)
        self.work_patch = patch.object(workflow, 'WORK', self.work)
        self.state_patch = patch.object(workflow, 'STATE', self.work / 'chain.json')
        self.work_patch.start()
        self.state_patch.start()
        (self.work / 'stage1/run').mkdir(parents=True)

    def tearDown(self):
        self.state_patch.stop()
        self.work_patch.stop()
        self.temp.cleanup()

    def state(self, complete):
        workflow.write(workflow.STATE, {'stage1_job': '10', 'predictions': '20'})
        workflow.write(self.work / 'stage1/run/training_status.json', {'complete': complete})

    def test_prediction_hold_and_training_dependency(self):
        with patch.object(workflow, 'submit_job', side_effect=['20', '30', '40']) as submit:
            workflow.queue('10')
        calls = submit.call_args_list
        self.assertIn('--hold', calls[0].args)
        self.assertIn('--array=0-43%4', calls[0].args)
        self.assertIn('--dependency=afterok:20', calls[1].args)
        self.assertIn('--dependency=afterany:10', calls[2].args)
        self.assertEqual(workflow.read(workflow.STATE)['training'], '30')

    def test_gate_follows_stage1_continuation_without_releasing_predictions(self):
        self.state(False)
        (self.work / 'jobs.jsonl').write_text(json.dumps(
            {'action': 'train', 'model': 'stage1', 'job_id': '11'}) + '\n')
        with patch.object(workflow, 'submit_gate', return_value='41') as submit, \
                patch.object(workflow.subprocess, 'run') as release:
            workflow.gate()
        submit.assert_called_once_with('11')
        release.assert_not_called()
        self.assertEqual(workflow.read(workflow.STATE)['stage1_job'], '11')

    def test_gate_releases_predictions_only_on_completion(self):
        self.state(True)
        (self.work / 'stage1/run/best.pt').touch()
        with patch.object(workflow.subprocess, 'run') as release:
            workflow.gate()
        release.assert_called_once_with(['scontrol', 'release', '20'], check=True)
        self.assertTrue(workflow.read(workflow.STATE)['stage1_complete'])

    def test_failed_stage1_stays_held(self):
        self.state(False)
        (self.work / 'jobs.jsonl').write_text(json.dumps(
            {'action': 'train', 'model': 'stage1', 'job_id': '10'}) + '\n')
        with patch.object(workflow.subprocess, 'run') as release:
            with self.assertRaisesRegex(RuntimeError, 'without completion'):
                workflow.gate()
        release.assert_not_called()


if __name__ == '__main__':
    unittest.main()
