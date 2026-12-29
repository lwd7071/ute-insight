"""The A12 report is deterministic and rejects unlocked or inconsistent evidence."""
import unittest
from unittest.mock import patch
from pathlib import Path
from uuid import uuid4
import shutil
import xml.etree.ElementTree as ET

from ml.evaluation.report_a import ROOT, generate, sha


class ReportATests(unittest.TestCase):
    def test_test_gate_fails_before_evidence_read(self):
        with patch('ml.evaluation.report_a.yaml.safe_load', return_value={'test': {'enabled': True, 'requires_group_freeze': True}}), patch('ml.evaluation.report_a.sha') as checksum:
            with self.assertRaisesRegex(ValueError, 'Test gate'):
                generate(ROOT)
            checksum.assert_not_called()

    def test_deterministic_report_without_dataset_or_artifacts(self):
        # Only aggregate files/config/manifests copied, so dataset/model access is impossible.
        base = (ROOT/'artifacts').resolve()
        base.mkdir(exist_ok=True)
        scratch = base/('report-test-'+uuid4().hex)
        scratch.mkdir()
        try:
            p = scratch/'reports/models_a'; p.mkdir(parents=True)
            for src in (ROOT/'reports/models_a').iterdir():
                if src.suffix in {'.json','.csv'}: shutil.copyfile(src,p/src.name)
            (scratch/'configs').mkdir(); shutil.copyfile(ROOT/'configs/experiments.yaml',scratch/'configs/experiments.yaml')
            (scratch/'data/splits').mkdir(parents=True)
            for file in ('split_manifest.csv','cv_manifest.csv'):
                shutil.copyfile(ROOT/'data/splits'/file,scratch/'data/splits'/file)
            report = generate(scratch)
            outputs = [report, *sorted((p/'a12_figures').glob('*.svg'))]
            self.assertEqual(len(outputs),5)
            for svg in outputs[1:]:
                self.assertTrue(ET.parse(svg).getroot().tag.endswith('svg'))
            before = [sha(x) for x in outputs]
            generate(scratch)
            self.assertEqual(before,[sha(x) for x in outputs])
            self.assertIn('Chưa đánh giá',report.read_text(encoding='utf-8'))
            with (p/'combined_report.json').open('a',encoding='utf-8') as f: f.write('\n')
            with self.assertRaisesRegex(ValueError,'digest mismatch'): generate(scratch)
        finally:
            target = scratch.resolve()
            if target.parent != base or target != scratch or not target.name.startswith('report-test-'):
                raise RuntimeError('Unsafe report fixture cleanup')
            shutil.rmtree(target)


if __name__ == '__main__':
    unittest.main()
