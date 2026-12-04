"""MGIT official 30-sequence test split with sequence-level JSON language."""
import json
from pathlib import Path
import numpy as np
from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList
from lib.test.utils.load_text import load_text


class MGITDataset(BaseDataset):
    def __init__(self):
        super().__init__()
        self.base_path = Path(self.env_settings.mgit_path)
        self.sequence_list = (self.base_path/'data/test_list.txt').read_text().split()
        if len(self.sequence_list) != 30 or len(set(self.sequence_list)) != 30:
            raise ValueError('Expected the official MGIT 30-sequence test split')

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, name):
        gt = load_text(str(self.base_path/'attribute/groundtruth'/f'{name}.txt'),
                       delimiter=',', dtype=np.float64).reshape(-1, 4)
        stories = json.loads((self.base_path/'attribute/description'/f'{name}.json').read_text())['story']
        if len(stories) != 1:
            raise ValueError(f'{name}: expected one story description')
        language = next(iter(stories.values()))['description'].strip()
        if not language:
            raise ValueError(f'{name}: missing language')
        folder = self.base_path/'data/test'/name
        frames = [str(folder/f'{i:06d}.jpg') for i in range(len(gt))]
        return Sequence(name, frames, 'mgit', gt, language=language)

    def __len__(self):
        return len(self.sequence_list)
