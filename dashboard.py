"""Build a standalone dashboard containing aggregate results only."""
from pathlib import Path


def render(summary, hourly, dest):
    page = (Path(__file__).parent/'report.template').read_text()
    dest.write_text(page.replace('/*SUMMARY*/',summary.to_json(orient='records'))
                    .replace('/*HOURLY*/',hourly.to_json(orient='records')))
