# dairyfusion_utils.py
# Helper functions shared by the notebook and the Streamlit app:
#   1) turning YOLO results into simple "detection" dictionaries
#   2) the RAG part: knowledge base -> embeddings -> FAISS search
#   3) summary generation (LLM or rule-based template) + a faithfulness check
import json
import re
from pathlib import Path

import numpy as np

CLASS_NAMES = ["cup", "dustparticle", "eyelash", "foam", "hair", "insect",
               "overfill", "plasticparticle", "residue", "underfill",
               "waterbubble", "waterlayer"]

# Friendly names used when we write sentences
DISPLAY_NAMES = {
    "cup": "cup", "dustparticle": "dust particle", "eyelash": "eyelash",
    "foam": "foam", "hair": "hair", "insect": "insect", "overfill": "overfill",
    "plasticparticle": "plastic particle", "residue": "residue",
    "underfill": "underfill", "waterbubble": "water bubble",
    "waterlayer": "water layer",
}


# ----------------------------------------------------------------------
# 1) Detections
# ----------------------------------------------------------------------
def describe_location(xc, yc):
    # xc, yc are the box centre as fractions (0 to 1) of image width/height
    col = "left" if xc < 1 / 3 else ("center" if xc < 2 / 3 else "right")
    row = "top" if yc < 1 / 3 else ("middle" if yc < 2 / 3 else "bottom")
    if row == "middle" and col == "center":
        return "center"
    return f"{row}-{col}"


def describe_size(area_frac):
    # area_frac = box area / image area
    if area_frac < 0.01:
        return "small"
    if area_frac < 0.05:
        return "medium"
    return "large"


def extract_detections(result, names=None):
    # Convert one Ultralytics result object into a list of plain dictionaries
    names = names or result.names
    dets = []
    if result.boxes is None or len(result.boxes) == 0:
        return dets
    xyxyn = result.boxes.xyxyn.cpu().numpy()
    xyxy = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    for b_n, b_px, c, s in zip(xyxyn, xyxy, cls_ids, confs):
        x1, y1, x2, y2 = [float(v) for v in b_n]
        xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
        area = max(0.0, (x2 - x1) * (y2 - y1))
        name = names[int(c)]
        dets.append({
            "class_id": int(c),
            "class_name": name,
            "is_defect": name != "cup",
            "confidence": round(float(s), 3),
            "bbox_xyxy_px": [round(float(v), 1) for v in b_px],
            "center_x": round(xc, 3),
            "center_y": round(yc, 3),
            "area_frac": round(area, 4),
            "location": describe_location(xc, yc),
            "size": describe_size(area),
        })
    dets.sort(key=lambda d: -d["confidence"])
    return dets


def defects_only(dets):
    return [d for d in dets if d["is_defect"]]


# ----------------------------------------------------------------------
# 2) Knowledge base + semantic search (RAG retrieval)
# ----------------------------------------------------------------------
def load_knowledge_base(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def kb_entry_to_text(e):
    # The text that gets embedded for each knowledge-base entry
    return (f"{e['display_name']} ({e['category']}). {e['description']} "
            f"Visual cues: {e['visual_cues']} Possible causes: {e['possible_causes']} "
            f"Suggested severity: {e['severity']}. Recommended action: {e['recommended_action']}")


class DefectRetriever:
    # Stores KB embeddings in a FAISS index and answers semantic-search queries.
    # embed_fn can be passed in for testing; by default we use sentence-transformers.
    def __init__(self, kb_path, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 embed_fn=None):
        import faiss
        self.entries = load_knowledge_base(kb_path)
        self.texts = [kb_entry_to_text(e) for e in self.entries]
        if embed_fn is None:
            from sentence_transformers import SentenceTransformer
            st_model = SentenceTransformer(model_name)
            embed_fn = lambda texts: st_model.encode(
                list(texts), normalize_embeddings=True, show_progress_bar=False)
        self.embed = embed_fn
        vecs = np.asarray(self.embed(self.texts), dtype="float32")
        faiss.normalize_L2(vecs)                    # so inner product = cosine similarity
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self._faiss = faiss

    def search(self, query, k=3):
        q = np.asarray(self.embed([query]), dtype="float32")
        self._faiss.normalize_L2(q)
        scores, ids = self.index.search(q, min(k, len(self.entries)))
        return [(self.entries[i], float(s)) for s, i in zip(scores[0], ids[0])]

    def entry_by_class(self, class_name):
        for e in self.entries:
            if e["class_name"] == class_name:
                return e
        return None


def build_query(det):
    # Turn one detection into a text query for semantic search
    name = DISPLAY_NAMES.get(det["class_name"], det["class_name"])
    return (f"{name} defect in a yoghurt cup, {det['size']} {name} "
            f"at the {det['location']} of the cup")


def retrieve_context(retriever, dets, k=3):
    # For every detected defect class, run a semantic search and keep the matching entry.
    # We only keep entries of the DETECTED classes so the summary cannot drift to other defects.
    context, seen = [], set()
    for d in defects_only(dets):
        name = d["class_name"]
        if name in seen:
            continue
        seen.add(name)
        hits = retriever.search(build_query(d), k=k)
        match = next(((e, s) for e, s in hits if e["class_name"] == name), None)
        if match:
            entry, score, how = match[0], match[1], "semantic search"
        else:  # safety net: exact lookup if the search did not rank it in the top-k
            entry, score, how = retriever.entry_by_class(name), None, "exact lookup"
        if entry is not None:
            context.append({"entry": entry, "score": score, "retrieved_by": how})
    return context


# ----------------------------------------------------------------------
# 3) Summary generation
# ----------------------------------------------------------------------
def _group_defects(dets):
    groups = {}
    for d in defects_only(dets):
        g = groups.setdefault(d["class_name"], {"n": 0, "conf": [], "loc": [], "size": []})
        g["n"] += 1
        g["conf"].append(d["confidence"])
        g["loc"].append(d["location"])
        g["size"].append(d["size"])
    return groups


def suggested_disposition(dets, context):
    if not defects_only(dets):
        return "PASS - no defect detected above the confidence threshold."
    severities = {c["entry"]["severity"].split()[0].strip(",;").capitalize() for c in context}
    if severities & {"Critical", "High"}:
        return "REJECT / HOLD - foreign matter or critical defect suspected; send for QA review."
    return "RE-INSPECT - minor or process-related defect suspected; manual check recommended."


def template_summary(dets, context, image_name="image"):
    # Rule-based summary built ONLY from detections + retrieved context (always faithful)
    groups = _group_defects(dets)
    if not groups:
        return (f"Inspection summary for {image_name}: no defects were detected above the "
                f"confidence threshold. " + suggested_disposition(dets, context))
    ctx = {c["entry"]["class_name"]: c["entry"] for c in context}
    parts = [f"Inspection summary for {image_name}: {sum(g['n'] for g in groups.values())} "
             f"defect detection(s) across {len(groups)} class(es)."]
    for name, g in groups.items():
        e = ctx.get(name)
        disp = DISPLAY_NAMES.get(name, name)
        locs = ", ".join(sorted(set(g["loc"])))
        line = (f"- {disp}: {g['n']} detection(s), best confidence {max(g['conf']):.2f}, "
                f"location {locs}, size {'/'.join(sorted(set(g['size'])))}.")
        if e:
            line += (f" {e['description']} Possible causes: {e['possible_causes']} "
                     f"Recommended action: {e['recommended_action']}")
        parts.append(line)
    parts.append("Suggested disposition: " + suggested_disposition(dets, context))
    return "\n".join(parts)


def build_prompt(dets, context, image_name="image", compact=False):
    lines = []
    for d in defects_only(dets):
        lines.append(f"- {DISPLAY_NAMES.get(d['class_name'], d['class_name'])}, confidence "
                     f"{d['confidence']:.2f}, {d['size']}, at {d['location']}")
    det_text = "\n".join(lines) if lines else "- none"
    ctx_lines = []
    for c in context:
        e = c["entry"]
        if compact:
            ctx_lines.append(f"{e['display_name']}: {e['description']} Action: {e['recommended_action']}")
        else:
            ctx_lines.append(f"[{e['display_name']}] {e['description']} Possible causes: "
                             f"{e['possible_causes']} Recommended action: {e['recommended_action']}")
    ctx_text = "\n".join(ctx_lines) if ctx_lines else "none"
    if compact:
        return ("Write a short quality inspection summary for a yoghurt cup. "
                "Use only the detected defects and the knowledge below.\n"
                f"Detected defects:\n{det_text}\nKnowledge:\n{ctx_text}\nSummary:")
    return (
        "You are a quality-inspection assistant in a dairy plant.\n"
        "Write a short inspection summary (max 120 words) for one yoghurt cup image.\n"
        "RULES: mention ONLY the detected defects listed below; use ONLY the knowledge provided; "
        "do not invent defects, numbers or causes; mention confidence and location; "
        "end with a one-line recommended action.\n\n"
        f"Image: {image_name}\nDetected defects:\n{det_text}\n\nKnowledge base context:\n{ctx_text}\n")


def _mentioned_names(text):
    t = text.lower()
    found = set()
    for raw, disp in DISPLAY_NAMES.items():
        if raw == "cup":
            continue
        if re.search(rf"\b{re.escape(raw)}\b", t) or re.search(rf"\b{re.escape(disp)}s?\b", t):
            found.add(raw)
    return found


def check_faithfulness(summary, dets):
    # Simple check: the summary must not mention a defect class that was NOT detected
    detected = {d["class_name"] for d in defects_only(dets)}
    mentioned = _mentioned_names(summary)
    extra = sorted(mentioned - detected)
    missing = sorted(detected - mentioned)
    return {"faithful": not extra and not missing, "mentioned_but_not_detected": extra,
            "detected_but_not_mentioned": missing}


_LOCAL_PIPE = {}


def _call_gemini(prompt, api_key, model):
    from google import genai
    client = genai.Client(api_key=api_key)
    return client.models.generate_content(model=model, contents=prompt).text.strip()


def _call_local(prompt, model="google/flan-t5-base"):
    from transformers import pipeline
    if model not in _LOCAL_PIPE:
        _LOCAL_PIPE[model] = pipeline("text2text-generation", model=model)
    out = _LOCAL_PIPE[model](prompt, max_new_tokens=160, do_sample=False)
    return out[0]["generated_text"].strip()


def generate_summary(dets, context, image_name="image", provider="template",
                     api_key=None, gemini_model="gemini-2.5-flash"):
    # Returns (summary_text, provider_used, faithfulness_dict).
    # If the LLM fails or is not faithful, we fall back to the template summary.
    note = ""
    text = None
    if defects_only(dets) and provider in ("gemini", "local"):
        try:
            if provider == "gemini":
                if not api_key:
                    raise ValueError("no Gemini API key")
                text = _call_gemini(build_prompt(dets, context, image_name), api_key, gemini_model)
            else:
                text = _call_local(build_prompt(dets, context, image_name, compact=True))
            check = check_faithfulness(text, dets)
            if len(text.split()) < 8 or check["mentioned_but_not_detected"]:
                note = f" (LLM output rejected: {check['mentioned_but_not_detected'] or 'too short'})"
                text = None
        except Exception as ex:
            note = f" ({provider} unavailable: {type(ex).__name__})"
            text = None
    if text is None:
        text = template_summary(dets, context, image_name)
        used = "template" + note
    else:
        used = provider
    return text, used, check_faithfulness(text, dets)


def build_report_markdown(image_name, dets, summary, faithfulness, provider_used=""):
    rows = ["| Class | Confidence | Location | Size |", "|---|---|---|---|"]
    for d in dets:
        rows.append(f"| {d['class_name']} | {d['confidence']:.2f} | {d['location']} | {d['size']} |")
    if len(rows) == 2:
        rows.append("| (nothing detected) | - | - | - |")
    return (f"# DairyFusion AI - Inspection Report\n\n**Image:** {image_name}\n\n"
            f"## Detections\n" + "\n".join(rows) + f"\n\n## Summary\n{summary}\n\n"
            f"_Generated by: {provider_used}. Faithfulness check passed: {faithfulness['faithful']}._\n")
