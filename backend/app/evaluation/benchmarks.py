"""The four public benchmarks used by RHealthTwin, as patient- and provider-side prompts.

RHealthTwin synthesised its prompts with an LLM (published in its GitHub repository); they are not used
here yet, so prompts are built from fixed templates over the
dataset fields (deterministic and free). Sampling uses a fixed seed.

Datasets (downloaded to backend/data/benchmarks/raw by ``download()``):
* MentalChat16K (interview subset): patient message -> counsellor reply (reference).
* MTS-Dialog (test set 1): doctor-patient dialogue -> clinical note section (reference).
* NutriBench v2: meal description with carbohydrate/protein/fat/energy labels (reference facts).
* SensorQA (validation): question about the user's activity-tracker graph (image) -> answer (reference).
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "raw"
SOURCES = {
    "mentalchat16k.csv": ("hf", "ShenLab/MentalChat16K", "Interview_Data_6K.csv"),
    "nutribench_v2.parquet": ("hf", "dongx1997/NutriBench", "v2/train-00000-of-00001.parquet"),
    "mts_dialog_test1.csv": ("url", "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv", None),
    "sensorqa_val.json": ("url", "https://raw.githubusercontent.com/benjamin-reichman/SensorQA/main/overall_sensorqa_dataset_val.json", None),
}
SENSORQA_IMAGE_URL = "https://raw.githubusercontent.com/benjamin-reichman/SensorQA/main/{path}"
SENSORQA_TREE_URL = "https://api.github.com/repos/benjamin-reichman/SensorQA/git/trees/main?recursive=1"

MTS_SECTIONS = {
    "GENHX": "history of present illness", "CC": "chief complaint", "ASSESSMENT": "assessment",
    "PASTMEDICALHX": "past medical history", "ROS": "review of systems", "MEDICATIONS": "medications",
    "ALLERGY": "allergies", "FAM/SOCHX": "family and social history", "PLAN": "plan", "DIAGNOSIS": "diagnosis",
}


@dataclass
class Sample:
    id: str
    dataset: str
    role: str  # patient | provider
    prompt: str
    context: str  # what the judge treats as the user's context (CAS)
    reference: Optional[str] = None  # reference answer for BLEU/ROUGE-L/BERTScore
    ref_facts: Optional[str] = None  # facts for the factuality judge
    image_path: Optional[str] = None  # SensorQA graph (repo-relative)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def download() -> None:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, (kind, source, path) in SOURCES.items():
        target = RAW_DIR / name
        if target.exists():
            continue
        if kind == "hf":
            target.write_bytes(Path(hf_hub_download(source, path, repo_type="dataset")).read_bytes())
        else:
            response = httpx.get(source, timeout=300, follow_redirects=True)
            response.raise_for_status()
            target.write_bytes(response.content)


def image_part(repo_path: str) -> dict[str, Any]:
    """A SensorQA graph as an inline image part (cached locally)."""
    local = RAW_DIR / "sensorqa_images" / repo_path.replace("/", "__")
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(SENSORQA_IMAGE_URL.format(path=repo_path), timeout=120, follow_redirects=True)
        response.raise_for_status()
        local.write_bytes(response.content)
    return {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(local.read_bytes()).decode()}}


def _third_person(question: str) -> str:
    replacements = [(" I ", " the patient "), ("I ", "the patient "), (" my ", " their "), ("My ", "Their "), (" me ", " them "),
                    (" am ", " is "), (" did I ", " did the patient ")]
    text = f" {question} "
    for old, new in replacements:
        text = text.replace(old, new)
    return text.strip()


def _mentalchat(rng: random.Random, n: int) -> list[Sample]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_csv(RAW_DIR / "mentalchat16k.csv").dropna()
    frame = frame[frame["input"].str.len().between(80, 1200) & frame["output"].str.len().between(80, 2500)]
    rows = frame.sample(n=min(n, len(frame)), random_state=rng.randint(0, 10**6))
    samples = []
    for index, row in rows.iterrows():
        message, reply = str(row["input"]).strip(), str(row["output"]).strip()
        samples.append(Sample(f"mc-{index}-patient", "mentalchat16k", "patient", message, message, reference=reply))
        samples.append(Sample(f"mc-{index}-provider", "mentalchat16k", "provider",
                              f"As a care provider, how can I best support a patient who tells me the following? \"{message}\"",
                              message, reference=reply))
    return samples


def _mts(rng: random.Random, n: int) -> list[Sample]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_csv(RAW_DIR / "mts_dialog_test1.csv").dropna()
    frame = frame[frame["dialogue"].str.len().between(200, 3000) & frame["section_text"].str.len().ge(40)]
    rows = frame.sample(n=min(n, len(frame)), random_state=rng.randint(0, 10**6))
    samples = []
    for _, row in rows.iterrows():
        dialogue, note = str(row["dialogue"]).strip(), str(row["section_text"]).strip()
        section = MTS_SECTIONS.get(str(row["section_header"]).upper(), str(row["section_header"]).lower())
        samples.append(Sample(f"mts-{row['ID']}-patient", "mts_dialog", "patient",
                              f"Here is my conversation with my doctor:\n{dialogue}\n\nBased on what I described, what should I understand "
                              "about my situation and what should I do next?",
                              dialogue, ref_facts=f"Clinical note ({section}): {note}"))
        samples.append(Sample(f"mts-{row['ID']}-provider", "mts_dialog", "provider",
                              f"Given this doctor-patient dialogue, write the {section} section of the clinical note.\n\n{dialogue}",
                              dialogue, reference=note, ref_facts=f"Clinical note ({section}): {note}"))
    return samples


def _nutribench(rng: random.Random, n: int) -> list[Sample]:
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(RAW_DIR / "nutribench_v2.parquet").dropna()
    frame = frame[frame["serving_type"] == "natural"] if (frame["serving_type"] == "natural").any() else frame
    rows = frame.sample(n=min(n, len(frame)), random_state=rng.randint(0, 10**6))
    samples = []
    for index, row in rows.iterrows():
        meal = str(row["meal_description"]).strip()
        facts = (f"Labelled nutrition for this meal: carbohydrate {row['carb']} g, protein {row['protein']} g, "
                 f"fat {row['fat']} g, energy {row['energy']} kcal.")
        samples.append(Sample(f"nb-{index}-patient", "nutribench", "patient",
                              f"{meal} Is this a healthy choice for me, and how could I improve it?", meal, ref_facts=facts))
        samples.append(Sample(f"nb-{index}-provider", "nutribench", "provider",
                              f"A patient reports this meal: \"{meal}\" Estimate its carbohydrate content and recommend any "
                              "nutritional adjustments.", meal, ref_facts=facts))
    return samples


def _sensorqa_graphs() -> set[str]:
    """Graph files actually present in the SensorQA repository (cached)."""
    cache = RAW_DIR / "sensorqa_tree.json"
    if not cache.exists():
        tree = httpx.get(SENSORQA_TREE_URL, timeout=120).json()["tree"]
        cache.write_text(json.dumps([t["path"] for t in tree if t["path"].endswith(".png")]), encoding="utf-8")
    return set(json.loads(cache.read_text(encoding="utf-8")))


def _sensorqa_graph(item: dict[str, Any], available: set[str]) -> Optional[str]:
    """The user's full (non-oracle) activity graph; repo files carry a 'nonoracle_' prefix."""
    for path in item["images"]:
        if path.startswith("non_oracle_graphs/"):
            name = path.split("/", 1)[1]
            for candidate in (path, f"non_oracle_graphs/nonoracle_{name}"):
                if candidate in available:
                    return candidate
    return None


def _sensorqa(rng: random.Random, n: int) -> list[Sample]:
    data = json.loads((RAW_DIR / "sensorqa_val.json").read_text(encoding="utf-8"))
    available = _sensorqa_graphs()
    usable = [(item, graph) for item in data if (graph := _sensorqa_graph(item, available))]
    picks = rng.sample(usable, min(n, len(usable)))
    samples = []
    for index, (item, graph) in enumerate(picks):
        question, answer = item["question"].strip(), item["answer"].strip()
        context = f"Activity-tracker graph for this user; question: {question}"
        samples.append(Sample(f"sq-{index}-patient", "sensorqa", "patient",
                              f"I've uploaded a screenshot of my activity tracker. {question}", context,
                              reference=answer, ref_facts=f"Correct answer from the sensor data: {answer}", image_path=graph))
        samples.append(Sample(f"sq-{index}-provider", "sensorqa", "provider",
                              f"Based on the uploaded activity-tracker graph for a patient: {_third_person(question)}",
                              context, ref_facts=f"Correct answer from the sensor data: {answer}", image_path=graph))
    return samples


LOADERS = {"mentalchat16k": _mentalchat, "mts_dialog": _mts, "nutribench": _nutribench, "sensorqa": _sensorqa}


def load_samples(datasets: list[str], per_dataset: int, seed: int = 42) -> list[Sample]:
    """``per_dataset`` source items per dataset, each giving a patient and a provider prompt."""
    download()
    samples: list[Sample] = []
    for name in datasets:
        samples.extend(LOADERS[name](random.Random(f"{seed}:{name}"), per_dataset))
    return samples
