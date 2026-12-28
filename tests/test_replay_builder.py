import json
from pathlib import Path
import tempfile
import unittest
from snowlab.build_replay import build
from snowlab.manifest import sha256

class BuilderTests(unittest.TestCase):
    def test_weather_context_requires_manifest_match(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);manifest=root/"m.json";report=root/"r.json";html=root/"a.html"
            clip={"id":"fixture","sha256":"x","author":"Author","recording_start_utc":"2026-01-01T12:00:00Z","recording_start_source":"published timecode",
                  "weather_observations":[{"station":"Fixture", "time_utc":"2026-01-01T12:00:30Z","summary":"context, not co-located","source_url":"https://example.org/weather"}]}
            manifest.write_text(json.dumps({"clips":[clip]}))
            report.write_text(json.dumps({"schema_version":1,"manifest_sha256":sha256(manifest),"results":{"baseline":{"clips":[{"id":"fixture","media_sha256":"x","label_basis":"</script><script>alert(1)</script>"}]}}}))
            build(report,html,manifest)
            data=html.read_text().split('<script id="report" type="application/json">',1)[1].split("</script>",1)[0]
            d=json.loads(data)["results"]["baseline"]["clips"][0]
            self.assertEqual(d["context_weather"][0]["relative_s"],30.)
            self.assertEqual(d["author"],"Author")
            self.assertNotIn("<script>alert",data)
            manifest.write_text("mutated")
            with self.assertRaisesRegex(ValueError,"provenance"):build(report,html,manifest)

if __name__=="__main__":unittest.main()
