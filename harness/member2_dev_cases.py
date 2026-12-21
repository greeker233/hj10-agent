"""Member 2's small dev-only probes, authored from issue statements, not gold tests."""
CASES = {
 'pydicom__pydicom-901': dict(
  base_commit='3746878d8edf1cbda6fbcf35eec69f9ba79301ca', source_dir='pydicom-901',
  regression='pydicom/tests/test_valuerep.py',
  description='library import must not install output-producing log handlers or override application logging choices',
  repro='''import logging
import unittest
# Set application policy before importing the library.
logger = logging.getLogger('pydicom')
logger.setLevel(logging.ERROR)
application_handler = logging.NullHandler()
logger.addHandler(application_handler)
import pydicom

class IssueReproduction(unittest.TestCase):
    def test_no_library_output_handler(self):
        self.assertTrue(all(isinstance(h, logging.NullHandler) for h in logger.handlers))
        self.assertIn(application_handler, logger.handlers)

    def test_application_level_preserved(self):
        self.assertEqual(logger.level, logging.ERROR)

if __name__ == '__main__':
    unittest.main(verbosity=2)
'''),
 'pydicom__pydicom-1694': dict(
  base_commit='f8cf45b6c121e5a4bf4a43f71aba3bc64af3db9c', source_dir='pydicom-1694',
  regression='pydicom/tests/test_json.py',
  description='JSON serialization skips an invalid raw IS value when suppression is enabled, preserves valid tags, and still raises without suppression',
  repro='''import unittest
from pydicom import Dataset
from pydicom.dataelem import RawDataElement
from pydicom.tag import Tag

def sample():
    ds = Dataset()
    ds.PatientID = 'VALID'
    tag = Tag(0x00200013)
    ds[tag] = RawDataElement(tag, 'IS', 3, b'1.5', 0, True, True)
    return ds

class IssueReproduction(unittest.TestCase):
    def test_suppress_invalid_raw_tag(self):
        result = sample().to_json_dict(suppress_invalid_tags=True)
        self.assertNotIn('00200013', result)
        self.assertEqual(result['00100020']['Value'], ['VALID'])

    def test_unsuppressed_still_raises(self):
        with self.assertRaises((TypeError, ValueError)):
            sample().to_json_dict(suppress_invalid_tags=False)

if __name__ == '__main__':
    unittest.main(verbosity=2)
''')
}
