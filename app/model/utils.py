import json
import os

def load_metadata(artifacts_dir):
    meta_path = os.path.join(artifacts_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path) as f:
        meta = json.load(f)
    return meta
