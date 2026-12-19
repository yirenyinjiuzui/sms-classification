"""Optional integration checks with invented messages only."""
import csv
import tempfile
import unittest
from pathlib import Path

from report import study
from train import LABELS, read, run


class TrainTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.train, self.val = self.root/'train.csv', self.root/'validation.csv'
        for file, n in [(self.train, 12), (self.val, 3)]:
            with file.open('w', encoding='utf8', newline='') as f:
                w = csv.writer(f)
                w.writerow(['text', 'label'])
                for label, phrase in zip(LABELS, ('Dinner at home', 'Socks sale', 'Mock account warning')):
                    for i in range(n):
                        w.writerow([f'{phrase}, example {file.stem} {i}', label])
                if file == self.val:
                    w.writerow([' DINNER  at home, example TRAIN 0 ', 'normal'])

    def test_end_to_end(self):
        out = self.root/'results'
        run(self.train, self.val, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['counts.csv', 'cv.csv'])
        data = study(out)
        self.assertEqual(data['all']['fusion']['totals'], [4, 3, 3])
        self.assertEqual(data['unseen']['fusion']['totals'], [3, 3, 3])
        self.assertNotIn('Dinner', (out/'counts.csv').read_text(encoding='utf8'))

    def test_no_overwrite_or_self_evaluation(self):
        with self.assertRaises(FileExistsError):
            run(self.train, self.val, self.root)
        with self.assertRaises(ValueError):
            run(self.train, self.train, self.root/'new')

    def test_invalid_label(self):
        with self.val.open('a', encoding='utf8', newline='') as f:
            csv.writer(f).writerow(['Other text', 'unknown'])
        with self.assertRaises(ValueError):
            read(self.val)


if __name__ == '__main__':
    unittest.main()
