"""
FL-Vision Core: Checkpoint & Weight Ownership Manager.
Tracks model versions, SHA-256 digests, training provenance, and third-party attribution.
"""

from dataclasses import dataclass, asdict
import hashlib
import json
import os
from typing import Dict, List, Optional


@dataclass
class ModelCheckpointRecord:
    model_id: str
    version: str
    architecture: str
    ownership: str             # "facelook_owned" | "facelook_finetuned" | "third_party_foundation"
    license_spdx: str
    is_trained: bool
    training_steps: int
    checkpoint_path: str
    sha256: str
    quantization: str          # "fp32" | "fp16" | "int8"

    def to_dict(self) -> Dict:
        return asdict(self)


class CheckpointManager:
    def __init__(self, registry_dir: str):
        self.registry_dir = registry_dir
        os.makedirs(self.registry_dir, exist_ok=True)
        self.manifest_path = os.path.join(self.registry_dir, "checkpoints_manifest.json")

    def compute_sha256(self, file_path: str) -> str:
        digest = hashlib.sha256()
        with open(file_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def load_registry(self) -> List[ModelCheckpointRecord]:
        if not os.path.exists(self.manifest_path):
            return []
        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        records: List[ModelCheckpointRecord] = []
        for item in raw:
            rec = ModelCheckpointRecord(**item)
            if rec.checkpoint_path and not os.path.exists(rec.checkpoint_path):
                candidate = os.path.join(self.registry_dir, os.path.basename(rec.checkpoint_path))
                if os.path.exists(candidate):
                    rec.checkpoint_path = os.path.abspath(candidate)
            records.append(rec)
        return records

    def register_checkpoint(self, record: ModelCheckpointRecord) -> None:
        records = [r for r in self.load_registry() if not (r.model_id == record.model_id and r.version == record.version)]
        records.append(record)
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump([r.to_dict() for r in records], fh, indent=2)

    def get_checkpoint(self, model_id: str, version: Optional[str] = None) -> Optional[ModelCheckpointRecord]:
        records = [r for r in self.load_registry() if r.model_id == model_id]
        if not records:
            return None
        if version:
            for r in records:
                if r.version == version:
                    return r
            return None
        return records[-1]
