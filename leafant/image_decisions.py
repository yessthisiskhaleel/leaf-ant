"""Experimental typed decisions over one image using an image prefix shared across questions."""
import string
import torch

from .format import add_answer_metadata, normalize_questions, NOUL, SCORE
from .long_reader import check_budget, LongReader

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"


class ImageDecisionReader:
    def __init__(self, device="cpu", *, local_files_only=True):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        args = dict(revision=REVISION, local_files_only=local_files_only, trust_remote_code=False)
        self.processor = AutoProcessor.from_pretrained(MODEL, **args)
        self.processor.image_processor.size = dict(shortest_edge=65536, longest_edge=448*448)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.float16 if torch.device(device).type == "cuda" else torch.float32,
            attn_implementation="sdpa", use_safetensors=True, **args).to(device).eval()
        self.tokenizer = self.processor.tokenizer
        self.codes = []
        self.code_ids = []
        for label in string.ascii_uppercase:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) == 1:
                self.codes.append(label)
                self.code_ids.append(ids[0])
        self.marker = "__LEAFANT_VISUAL_DECISION__"
        messages = [{"role":"system","content":"Inspect the image and reply with the option code only."},
                    {"role":"user","content":[{"type":"image"},{"type":"text","text":self.marker}]}]
        self.template = self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        end = self.tokenizer.convert_ids_to_tokens(self.model.config.vision_end_token_id)
        if self.template.count(end) != 1 or self.template.count(self.marker) != 1:
            raise ValueError("The pinned image chat template did not preserve its input boundaries")
        self.before, self.after = self.template.split(end)[1].split(self.marker)

    @torch.inference_mode()
    def predict(self, image, questions, *, shared=True):
        typed = normalize_questions(questions,noul_definitions_in_options=True)
        inputs = self.processor(text=[self.template], images=[image.convert("RGB")], return_tensors="pt").to(self.model.device)
        ids = inputs.input_ids
        end, = torch.where(ids[0] == self.model.config.vision_end_token_id)[0].tolist()
        prefix = ids[:, :end+1]
        vision = dict(pixel_values=inputs.pixel_values.to(self.model.dtype),image_grid_thw=inputs.image_grid_thw)
        tails = []
        for q in typed:
            if len(q["options"]) > len(self.codes):
                raise ValueError(f"Image reader supports at most {len(self.codes)} options per question")
            options = "\n".join(f"{c}. {text}" for c,text in zip(self.codes,q["options"]))
            body = q["instructions"] + "\n" + options + "\nAnswer code:"
            # Only the template can introduce multimodal delimiters.
            if any(token in body for token in self.tokenizer.all_special_tokens):
                raise ValueError("Image question contains a reserved model delimiter")
            tail = self.tokenizer.encode(self.before + body + self.after, add_special_tokens=False, return_tensors="pt")
            tails.append(tail.to(ids.device))
        width = prefix.shape[1]
        lengths = [tail.shape[1] for tail in tails]
        total = check_budget(width,lengths)
        if shared:
            cache = self.model(input_ids=prefix,attention_mask=torch.ones_like(prefix),**vision,
                               use_cache=True,logits_to_keep=1).past_key_values
        logits = []
        for tail,q in zip(tails,typed,strict=True):
            if shared:
                positions = torch.arange(width,width+tail.shape[1],device=ids.device)
                mask = tail.new_ones((1,width+tail.shape[1]))
                out = self.model(input_ids=tail,attention_mask=mask,past_key_values=cache,cache_position=positions,
                                 use_cache=True,logits_to_keep=1)
                cache = out.past_key_values
                if cache.get_seq_length() != width + tail.shape[1]:
                    raise RuntimeError("Incomplete vision and question context")
                cache.crop(width)
            else:
                full = torch.cat([prefix,tail],dim=-1)
                # Repeated visual RoPE coordinates belong to one image. Omitting the mask in
                # an uncached pass makes Transformers 4.57 interpret them as packed documents.
                out = self.model(input_ids=full,attention_mask=torch.ones_like(full),**vision,
                                 use_cache=False,logits_to_keep=1)
            logits.append(out.logits[0,-1,self.code_ids[:len(q["options"])]].float())
        answers = LongReader.answers(logits,typed)
        for q,raw in zip(typed,questions.values(),strict=True):
            a = answers[q["id"]]
            p = a["probabilities"]
            if not all(0 <= v <= 1 for v in p.values()):
                raise FloatingPointError("Invalid image probabilities")
            if q["qtype"] == NOUL:
                a["noul"] = p["true"]
            elif q["qtype"] == SCORE:
                a.update(rounded_score=a["decision"],level=int(max(p,key=p.get)))
            else:
                a["choice"] = a["decision"]
            a["answer_confidence"] = p[str(a["decision"]).lower() if q["qtype"] == NOUL else str(a["decision"])]
            add_answer_metadata(a,raw)
        return dict(answers=answers,usage=dict(state_tokens=width,request_tokens=total,
                                               largest_pair_tokens=width+max(lengths),state_truncated=False))
