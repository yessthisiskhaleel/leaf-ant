"""Experimental phrase-to-box inference on a PNG or JPEG using Grounding DINO Tiny."""
import argparse
import base64
import binascii
from io import BytesIO
import json
import math
import re

import torch

MODEL = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"


class BoxInputError(ValueError):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def image_reference(state, assets):
    """Resolve an image from the single referenced field in this request."""
    if not isinstance(assets, dict) or len(assets) != 1 or not isinstance(state, dict) or len(state) != 1:
        raise BoxInputError("Expected one image asset and one state field referring to it")
    reference, asset = next(iter(assets.items()))
    field, value = next(iter(state.items()))
    if not reference.strip() or value != reference or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", field):
        raise BoxInputError("state must identify the image asset in one named field")
    if len(reference.encode("utf-8", errors="surrogatepass")) > 1024:
        raise BoxInputError("image reference exceeds 1024 bytes", 413)
    if (not isinstance(asset, dict) or asset.keys() - {"type", "format", "data_base64"}
            or asset.get("type", "image") != "image" or asset.get("format") not in ("png", "jpeg", "jpg")
            or not isinstance(asset.get("data_base64"), str) or not asset["data_base64"]):
        raise BoxInputError("asset must contain a PNG or JPEG format and data_base64")
    return field, asset


def box_phrases(field, questions):
    phrases = {}
    for qid, question in questions.items():
        if (not isinstance(question, dict) or question.keys() != {"type", "instructions"}
                or question["type"] != "box" or not isinstance(question["instructions"], str)):
            raise BoxInputError("image requests accept Box questions with instructions only")
        instruction = question["instructions"].strip()
        if instruction.endswith((".", "?")):
            instruction = instruction[:-1]
        parts = instruction.rsplit(None, 2)
        if (len(parts) != 3 or parts[1] != "in" or parts[2] != f"`{field}`" or "`" in parts[0]
                or not parts[0].strip(". ")):
            raise BoxInputError("Box instructions must name a target followed by in and the backticked image field")
        phrases[qid] = parts[0]
    return phrases


def decode_asset(asset):
    """Decode and inspect pixels inside the serving worker before running inference."""
    from PIL import Image

    try:
        data = base64.b64decode(asset["data_base64"], validate=True)
    except (ValueError, binascii.Error):
        raise BoxInputError("invalid standard base64 image", 400) from None
    expected = "PNG" if asset["format"] == "png" else "JPEG"
    try:
        stream = BytesIO(data)
        with Image.open(stream, formats=("PNG", "JPEG")) as image:
            if image.format != expected:
                raise BoxInputError("image bytes do not match the declared format", 400)
            if max(image.size) > 1568:
                raise BoxInputError("image width and height must be at most 1568 pixels", 413)
            if min(image.size) < 280 or getattr(image, "is_animated", False):
                raise BoxInputError("expected a still image at least 280 pixels on each side", 400)
            image.verify()
        stream.seek(0)
        with Image.open(stream, formats=(expected,)) as image:
            image.load()
            pixels = image.convert("RGB")
    except BoxInputError:
        raise
    except Image.DecompressionBombError:
        raise BoxInputError("decoded image exceeds the pixel limit", 413) from None
    except (ValueError, SyntaxError, OSError, EOFError):
        raise BoxInputError("damaged or unsupported PNG or JPEG image", 400) from None
    return pixels


def image_answers(asset, questions, phrases, box_reader, decision_reader, threshold):
    typed = {key:q for key,q in questions.items() if key not in phrases}
    with decode_asset(asset) as pixels:
        result = decision_reader.predict(pixels, typed) if typed else {"answers":{}}
        answers = result["answers"]
        for answer in answers.values():
            accepted = threshold is None or answer["answer_confidence"] >= threshold
            answer["abstention"] = "passed" if accepted else "abstained"
            if not accepted:
                answer["decision"] = None
        for key,phrase in phrases.items():
            answers[key] = box_reader.locate(pixels,phrase,threshold or 0.)
    result["answers"] = {key:answers[key] for key in questions}
    return result


class BoxReader:
    def __init__(self, directory=MODEL, device="cpu", *, local_files_only=True):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        args = dict(revision=REVISION, local_files_only=local_files_only) if directory == MODEL else dict(local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(directory, **args)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            directory, use_safetensors=True, **args).to(device).eval()

    @torch.inference_mode()
    def locate(self, image, target, threshold=.35):
        """Return the most confident box, with normalized edges in input image coordinates."""
        if not isinstance(target, str) or not target.strip() or not 0 <= threshold <= 1:
            raise ValueError("Expected a target phrase and a threshold in [0, 1]")
        prompt = target.strip().rstrip(".").lower() + "."
        inputs = self.processor(images=image.convert("RGB"), text=prompt, return_tensors="pt")
        if inputs.input_ids.shape[-1] > self.model.config.max_text_len:
            raise ValueError("Target phrase exceeds the detector's text limit")
        inputs = inputs.to(self.model.device)
        outputs = self.model(**inputs)
        # Sigmoid scores over text tokens and center-size boxes are the native Grounding DINO outputs.
        scores = outputs.logits[0].sigmoid().amax(dim=-1)
        index = scores.argmax().item()
        score = scores[index].item()
        cx, cy, w, h = outputs.pred_boxes[0,index].float().cpu().tolist()
        if not all(math.isfinite(v) for v in (score,cx,cy,w,h)):
            raise FloatingPointError("Nonfinite detector output")
        left, right = max(0.,cx-w/2), min(1.,cx+w/2)
        top, bottom = max(0.,cy-h/2), min(1.,cy+h/2)
        box = (dict(left=left, right=right, top=top, bottom=bottom)
               if score >= threshold and left < right and top < bottom else None)
        return dict(type="box", box=box, confidence=score)


def main():
    from PIL import Image
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("target")
    p.add_argument("--model-dir", default=MODEL, help="Local snapshot or the pinned model already in the cache")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threshold", type=float, default=.35, help="Minimum raw detector score")
    args = p.parse_args()
    with Image.open(args.image) as image:
        if image.format not in {"JPEG","PNG"}:
            raise ValueError("Expected a PNG or JPEG")
        answer = BoxReader(args.model_dir, args.device).locate(image, args.target, args.threshold)
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
