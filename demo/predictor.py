"""Everything the demo does with one photo. It uses the same code as the experiments."""
import base64
import io

import torch
from PIL import Image, ImageOps

from demo.build_files import OUTPUT_PATH, look_alike_score
from scripts.prepare_images import SIZE, find_square
from src.models.dermlip import (
    CLASS_NAMES, LinearProbe, ZeroShotHead, encode_classes, encode_images,
    load_dermlip, load_prompts, make_length_one,
)
from src.utils.config import load_config

GRID = 7      # the importance map has 7 x 7 places
PATCH = 56    # size of the gray square that hides one place (the photo is 224 x 224)


def prepare_photo(image):
    """The same steps as scripts/prepare_images.py: cut the dark frame, make it 256 x 256, save as JPEG."""
    image = ImageOps.exif_transpose(image)  # phone photos can be stored sideways
    if image.mode in ("RGBA", "LA", "P"):   # see-through parts become white
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image)
    image = image.convert("RGB")
    if image.convert("L").getextrema()[1] == 0:
        raise ValueError("This photo is completely black.")
    box, _ = find_square(image)
    small = image.crop(box).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    file = io.BytesIO()
    small.save(file, "JPEG", quality=95)
    return Image.open(file).convert("RGB"), file.getvalue()


class Predictor:
    def __init__(self):
        config = load_config("configs/dermlip.yaml")
        self.threshold = config["evaluation"]["threshold"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.transform, tokenizer = load_dermlip(
            config["model"]["repo_id"], config["model"]["revision"], self.device
        )

        saved = torch.load(OUTPUT_PATH, map_location=self.device)
        self.reference = saved["reference"].float()
        self.usual = saved["usual"]
        self.lowest = saved["lowest"]

        # E2: the trained layer
        self.probe = LinearProbe(self.reference.shape[1]).to(self.device)
        self.probe.load_state_dict(saved["head"])
        self.probe.eval()

        # E1: the sentences
        prompts = load_prompts(config["model"]["prompts"])
        class_vectors = encode_classes(self.model, tokenizer, prompts, self.device)
        self.zero_shot = ZeroShotHead(class_vectors, self.model.logit_scale.exp().item())
        self.sentences = [(name, text) for name in CLASS_NAMES for text in prompts[name]]
        with torch.no_grad():
            vectors = self.model.encode_text(tokenizer([text for _, text in self.sentences]).to(self.device))
        self.sentence_vectors = make_length_one(vectors.float())

    def predict(self, image):
        small, jpeg = prepare_photo(image)
        pixels = self.transform(small).unsqueeze(0).to(self.device)
        features = encode_images(self.model, pixels)

        with torch.no_grad():
            scores = self.probe(features)
            e2 = torch.softmax(scores, dim=1)[0, 1].item()
            e1 = torch.softmax(self.zero_shot(features), dim=1)[0, 1].item()

        look_alike = look_alike_score(features, self.reference)[0].item()
        if look_alike < self.lowest:
            photo_check = "not_lesion"
        elif look_alike < self.usual:
            photo_check = "unusual"
        else:
            photo_check = "usual"

        similarity = (features @ self.sentence_vectors.T)[0]
        best = similarity.topk(3).indices.tolist()
        answer = 1 if e2 >= self.threshold else 0
        return {
            "answer": CLASS_NAMES[answer],
            "e2_malignant": e2,
            "e1_malignant": e1,
            "e1_answer": CLASS_NAMES[int(e1 >= self.threshold)],
            "photo_check": photo_check,
            "look_alike": look_alike,
            "sentences": [
                {"class": self.sentences[i][0], "text": self.sentences[i][1], "similarity": similarity[i].item()}
                for i in best
            ],
            "map": self.importance_map(pixels, scores, answer),
            "features": [round(value, 4) for value in features[0].tolist()],
            "photo": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(),
        }

    def importance_map(self, pixels, scores, answer):
        """Hide one place at a time. If the answer gets weaker, that place was important."""
        step = (pixels.shape[-1] - PATCH) // (GRID - 1)
        average_color = pixels.mean(dim=(2, 3), keepdim=True)[0]
        hidden = pixels.repeat(GRID * GRID, 1, 1, 1)
        for row in range(GRID):
            for column in range(GRID):
                top, left = row * step, column * step
                hidden[row * GRID + column, :, top:top + PATCH, left:left + PATCH] = average_color
        with torch.no_grad():
            new_scores = self.probe(encode_images(self.model, hidden))
        before = scores[0, answer] - scores[0, 1 - answer]
        after = new_scores[:, answer] - new_scores[:, 1 - answer]
        drop = (before - after).clamp(min=0)
        if drop.max() > 0:
            drop = drop / drop.max()
        return [round(value, 3) for value in drop.tolist()]
