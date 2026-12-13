"""Run after installing the punkt_tab and stopwords NLTK resources."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


class PreprocessorTests(unittest.TestCase):
    def test_installed_resources_do_not_trigger_downloads(self):
        with patch('nltk.download') as download:
            module = importlib.import_module('pre_process')
            importlib.reload(module)
        download.assert_not_called()

    def test_tokenization_uses_non_pickle_resource(self):
        # Import must request the tabular tokenizer, never the legacy pickle data.
        with patch('nltk.data.find', side_effect=LookupError), \
                patch('nltk.download', return_value=True) as download:
            module = importlib.import_module('pre_process')
            importlib.reload(module)
        resources = [call.args[0] for call in download.call_args_list]
        self.assertIn('punkt_tab', resources)
        self.assertNotIn('punkt', resources)
        processor = module.Preprocessor()
        self.assertEqual(
            processor.preprocess_text('This is a wonderful product. I love it!'),
            'wonderful product . love !',
        )


if __name__ == '__main__':
    unittest.main()
