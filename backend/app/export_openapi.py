"""Regenerate the checked-in OpenAPI schema from the actual app."""
import json
from .main import app, ROOT

if __name__ == "__main__":
    (ROOT / "contracts/openapi.json").write_text(
        json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
