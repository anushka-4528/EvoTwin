"""Back up or restore the MongoDB database as JSON files (no mongodump needed).

Back up (from backend/):   python -m app.scripts.backup_db
Restore a backup:          python -m app.scripts.backup_db --restore data/backups/<folder>
Restoring replaces every collection in the backup with its saved contents.
Backups contain the same data as the database (possibly plaintext health
data): keep them private and delete them once they are no longer needed.
"""
import argparse
import time
from pathlib import Path

from bson import json_util
from pymongo import MongoClient

from app.core.config import get_settings

BACKUP_DIR = Path(__file__).resolve().parents[2] / "data" / "backups"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", type=Path, help="backup folder to restore")
    args = parser.parse_args()
    settings = get_settings()
    db = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=5000)[settings.mongo_db_name]
    if args.restore:
        for file in sorted(args.restore.glob("*.json")):
            documents = json_util.loads(file.read_text(encoding="utf-8"))
            db[file.stem].delete_many({})
            if documents:
                db[file.stem].insert_many(documents)
            print(f"restored {file.stem}: {len(documents)} document(s)")
        return
    target = BACKUP_DIR / time.strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True)
    for name in db.list_collection_names():
        documents = list(db[name].find({}))
        (target / f"{name}.json").write_text(json_util.dumps(documents), encoding="utf-8")
        print(f"{name}: {len(documents)} document(s)")
    print(f"Backup written to {target}")


if __name__ == "__main__":
    main()
