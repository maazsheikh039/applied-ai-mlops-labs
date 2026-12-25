import json
from collections import defaultdict
import spacy

DEVICES = ["SmartHub X2", "AeroBuds", "HomeCam Pro", "FitBand 5", "PowerDock"]
LABELS = ["ORDER_ID", "ERROR_CODE", "EMAIL", "DEVICE", "MONEY"]


def build_patterns():
    patterns = [
        {"label": "ORDER_ID", "pattern": [{"TEXT": {"REGEX": r"(?i)^ord-\d{6}$"}}]},
        {"label": "ERROR_CODE", "pattern": [{"TEXT": {"REGEX": r"(?i)^e-\d{3}$"}}]},
        {"label": "EMAIL", "pattern": [{"LIKE_EMAIL": True}]},
    ]
    for name in DEVICES:
        patterns.append({
            "label": "DEVICE",
            "pattern": [{"LOWER": w.lower()} for w in name.split()],
        })
    return patterns


def build_nlp():
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    ruler.add_patterns(build_patterns())
    return nlp


def norm(label, text):
    t = text.lower().strip()
    if label == "MONEY":
        t = t.replace("$", "").replace(",", "")
    return t


def evaluate(nlp, records, title):
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    texts = [r["text"] for r in records]
    for rec, doc in zip(records, nlp.pipe(texts, batch_size=64)):
        pred = {(e.label_, norm(e.label_, e.text)) for e in doc.ents if e.label_ in LABELS}
        gold = {(lab, norm(lab, v)) for lab, vals in rec["entities"].items() for v in vals}
        for lab in LABELS:
            p = {x for x in pred if x[0] == lab}
            g = {x for x in gold if x[0] == lab}
            tp[lab] += len(p & g)
            fp[lab] += len(p - g)
            fn[lab] += len(g - p)

    print(f"\n{title}")
    print(f"  {'label':11s} {'P':>6s} {'R':>6s} {'F1':>6s} {'gold':>6s}")
    for lab in LABELS:
        p = tp[lab] / (tp[lab] + fp[lab]) if (tp[lab] + fp[lab]) else 0.0
        r = tp[lab] / (tp[lab] + fn[lab]) if (tp[lab] + fn[lab]) else 0.0
        f = (2 * p * r / (p + r)) if (p + r) else 0.0
        print(f"  {lab:11s} {p:6.3f} {r:6.3f} {f:6.3f} {tp[lab] + fn[lab]:6d}")


def main():
    with open("data/entities.jsonl", encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]

    evaluate(spacy.load("en_core_web_sm"), records, "Baseline: en_core_web_sm only")
    nlp = build_nlp()
    evaluate(nlp, records, "Hybrid: EntityRuler + en_core_web_sm")

    print("\nSample extractions:")
    samples = [
        "URGENT: order ORD-583920 arrived damaged and the HomeCam Pro box was crushed.",
        "after the update on march 3 my smarthub x2 keeps showing error code e-503.",
        "Please delete my account and all personal data linked to grace12@example.com. Worst service ever.",
    ]
    for s in samples:
        print(" ", [(e.label_, e.text) for e in nlp(s).ents])

    nlp.to_disk("models/ner_pipeline")
    print("\nSaved hybrid pipeline to models/ner_pipeline", nlp.pipe_names)


if __name__ == "__main__":
    main()
