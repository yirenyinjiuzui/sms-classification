import csv
from pathlib import Path
import tempfile
import unittest

from build import render
from report import ROOT, metrics, study


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = study()
        cls.full = cls.data['all']['fusion']
        cls.novel = cls.data['unseen']['fusion']

    def test_reference_matrix(self):
        self.assertEqual(self.full['cm'], [[1198, 1, 0], [15, 100, 11], [1, 16, 151]])
        self.assertEqual(self.full['totals'], [1199, 126, 168])

    def test_three_class_scores(self):
        self.assertAlmostEqual(self.full['balanced'], (1198/1199 + 100/126 + 151/168)/3)
        self.assertAlmostEqual(self.full['accuracy'], 1449/1493)
        self.assertEqual(f"{self.full['balanced']:.2%}", '89.72%')

    def test_alert_decisions(self):
        r = self.full
        self.assertEqual((r['flagged'], r['swaps'], r['false'], r['missed']), (278, 27, 1, 16))
        self.assertAlmostEqual(r['warning_recall'], 278/294)
        self.assertAlmostEqual(r['false_rate'], 1/1199)

    def test_swaps_still_warn(self):
        r = metrics([[2, 0, 0], [0, 0, 1], [0, 1, 0]])
        self.assertEqual(r['warning_recall'], 1)
        self.assertEqual(r['balanced'], 1/3)

    def test_subset(self):
        self.assertEqual(self.novel['totals'], [1199, 118, 149])
        self.assertEqual(self.novel['flagged'], 251)
        self.assertEqual(self.novel['swaps'], 21)
        self.assertEqual(f"{self.novel['balanced']:.2%}", '90.28%')

    def test_all_runs(self):
        for subset in ['all', 'unseen']:
            self.assertEqual(len(self.data[subset]), 16)
            for r in self.data[subset].values():
                correct = sum(r['cm'][i][i] for i in range(3))
                self.assertEqual(r['n'], correct + r['false'] + r['missed'] + r['swaps'])
                self.assertEqual(r['unwanted'], r['flagged'] + r['missed'])

    def test_cv_selection(self):
        self.assertEqual({k: max(grid, key=grid.get) for k, grid in self.data['cv'].items()},
                         {'c16': '8', 'c26': '1'})

    def test_weighting_control(self):
        rows = self.data['all']
        self.assertEqual(rows['control']['cm'][1][1], 91)
        self.assertEqual(rows['c26']['cm'][1][1], 95)

    def test_invalid_counts(self):
        for row in ([0, 0, 0], [1, -1, 2], [1.5, 0, 1], [1, 0]):
            with self.assertRaises(ValueError):
                metrics([[1, 0, 0], row, [0, 0, 1]])

    def test_bad_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('counts.csv', 'cv.csv'):
                path = folder / name
                with (ROOT/name).open(encoding='utf8', newline='') as f:
                    table = list(csv.reader(f))
                for bad in (table[:-1], table + [table[1]]):
                    with path.open('w', encoding='utf8', newline='') as f:
                        csv.writer(f).writerows(bad)
                    with self.assertRaises(ValueError):
                        study(folder)
                path.write_bytes((ROOT/name).read_bytes())

    def test_offline_build(self):
        page = render()
        self.assertNotIn('@@STUDY@@', page)
        self.assertNotIn('https://', page)
        self.assertEqual(page.encode('utf-8'), (ROOT/'explore.html').read_bytes())


if __name__ == '__main__':
    unittest.main()
