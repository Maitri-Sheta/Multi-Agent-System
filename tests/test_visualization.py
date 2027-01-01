import json
import unittest
from unittest.mock import Mock

import pandas as pd

from visualization import choose_chart, prepare_chart, render_chart


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"employee_id": [1, 2, 3, 4], "years": [1, 2, 3, 4],
                                   "salary": [100, 200, 300, None]})
        self.profile = {"rows": 4, "duplicates": 0, "numeric": ["years", "salary"],
                        "identifiers": ["employee_id"],
                        "missing": {"employee_id": 0, "years": 0, "salary": 1}}
        self.choice = {"kind": "scatter", "x": "years", "y": "salary"}

    def test_stubbed_groq_and_complete_pairs(self):
        ask = Mock(return_value=json.dumps(self.choice))
        choice = choose_chart(self.profile, ask)
        self.assertEqual(choice, self.choice)
        prompt = ask.call_args.args[0]
        self.assertNotIn("employee_id", prompt)
        self.assertNotIn("300", prompt)
        data = prepare_chart(self.frame, self.profile, choice)
        self.assertEqual(data.values.tolist(), [[1, 100], [2, 200], [3, 300]])
        self.assertEqual(len(self.frame), 4)

    def test_invalid_replies(self):
        for reply in ["bad JSON", "[]", "{}", '{"kind":"line","x":"years"}',
                      json.dumps(dict(self.choice, y="unknown")),
                      json.dumps(dict(self.choice, y="years")),
                      json.dumps(dict(self.choice, x="employee_id")),
                      json.dumps(dict(self.choice, code="unsafe"))]:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                choose_chart(self.profile, Mock(return_value=reply))

    def test_renderer_rechecks_frame(self):
        for frame in [self.frame.drop(columns="salary"), self.frame.assign(salary="bad"),
                      self.frame.assign(salary=float("inf")), self.frame.iloc[:0]]:
            with self.assertRaises(ValueError):
                render_chart(frame, self.profile, self.choice)

    def test_no_measurements(self):
        ask = Mock()
        with self.assertRaises(ValueError):
            choose_chart(dict(self.profile, numeric=["employee_id"]), ask)
        ask.assert_not_called()

    def test_histogram(self):
        choice = {"kind": "histogram", "x": "salary"}
        data = prepare_chart(self.frame, self.profile, choice)
        self.assertEqual(data.salary.tolist(), [100, 200, 300])

    def test_scatter_figure(self):
        figure = render_chart(self.frame, self.profile, self.choice)
        points = figure.axes[0].collections[0].get_offsets()
        self.assertEqual(points.tolist(), [[1, 100], [2, 200], [3, 300]])

    def test_plot_calls_with_stubbed_matplotlib(self):
        from unittest.mock import patch

        module = Mock()
        with patch.dict("sys.modules", {"matplotlib.figure": module}):
            figure = render_chart(self.frame, self.profile, self.choice)
            axes = figure.subplots.return_value
            x, y = axes.scatter.call_args.args
            self.assertEqual(list(zip(x, y)), [(1, 100), (2, 200), (3, 300)])
            render_chart(self.frame, self.profile, {"kind": "histogram", "x": "salary"})
            self.assertEqual(axes.hist.call_args.args[0].tolist(), [100, 200, 300])

    def test_real_png_rendering(self):
        from io import BytesIO
        from matplotlib.image import imread

        for choice in [self.choice, {"kind": "histogram", "x": "salary"}]:
            with self.subTest(kind=choice["kind"]):
                figure = render_chart(self.frame, self.profile, choice)
                if choice["kind"] == "histogram":
                    bars = figure.axes[0].patches
                    self.assertEqual(sum(bar.get_height() for bar in bars), 3)
                output = BytesIO()
                figure.savefig(output, format="png")
                output.seek(0)
                pixels = imread(output, format="png")
                self.assertGreater(pixels.max(), pixels.min())
