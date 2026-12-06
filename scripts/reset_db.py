"""Rebuild var/novaops.db from the dataset's schema.sql + seed.sql.

The evaluation harness reseeds before every independent case or session
(PROJECT-DESCRIPTION §13). Run by hand:   python -m scripts.reset_db
"""

from server import db

if __name__ == "__main__":
    print(f"reseeded {db.reset()}")
