"""Photos the post can show: COCO val2017 images whose licence is 'No known copyright restrictions' (Flickr Commons)
or 'United States Government Work'. Same labels and preprocessing as vww_coco.py. 8 with a person, 8 without (CC BY 2.0), seed 1.
    python data/vww_show.py -> io/vwws_x.npy, vwws_labels.npy, vwws_ref.npy, vwws_show.json (id, licence, flickr url, label, 96x96 png base64)
"""
import os, json, random, base64, io
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter
TINY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.environ.get("COCO", os.path.join(TINY, "downloads/coco"))
a = json.load(open(f"{C}/annotations/instances_val2017.json"))
imgs = {i["id"]: i for i in a["images"]}
person, anyperson = set(), set()
for an in a["annotations"]:
    if an["category_id"] == 1:
        im = imgs[an["image_id"]]
        anyperson.add(an["image_id"])
        if an["bbox"][2] * an["bbox"][3] >= 0.005 * im["width"] * im["height"]:
            person.add(an["image_id"])
free = sorted(i for i in imgs if imgs[i]["license"] == 4)
print("free-licence images", len(free), "with person", len([i for i in free if i in person]))
rng = random.Random(1)
P = [i for i in free if i in person]; N = [i for i in free if i not in anyperson]
sel = rng.sample(P, min(8, len(P))) + rng.sample(N, min(8, len(N)))
X = np.zeros((len(sel), 1, 96, 96, 3), np.int8); y = np.zeros(len(sel), np.int64); show = []
for k, i in enumerate(sel):
    im = Image.open(f"{C}/val2017/{imgs[i]['file_name']}").convert("RGB").resize((96, 96), Image.BILINEAR)
    X[k, 0] = (np.asarray(im).astype(np.int16) - 128).astype(np.int8)
    y[k] = int(i in person)
    b = io.BytesIO(); im.save(b, "PNG")
    show.append({"id": i, "license": imgs[i]["license"], "flickr_url": imgs[i].get("flickr_url"), "coco_url": imgs[i].get("coco_url"),
                 "person": int(y[k]), "png": base64.b64encode(b.getvalue()).decode()})
it = Interpreter(os.path.join(TINY, "models/vww.tflite")); it.allocate_tensors()
d, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
ref = []
for x in X:
    it.set_tensor(d, x); it.invoke(); ref.append(it.get_tensor(o).reshape(-1).copy())
ref = np.array(ref)
for s, r in zip(show, ref):
    s["ref"] = r.tolist(); s["p_person"] = float((int(r[1]) + 128) / 256)
np.save(os.path.join(TINY, "io/vwws_x.npy"), X); np.save(os.path.join(TINY, "io/vwws_labels.npy"), y)
np.save(os.path.join(TINY, "io/vwws_ref.npy"), ref)
json.dump(show, open(os.path.join(TINY, "io/vwws_show.json"), "w"))
print("selected", len(sel), "ref correct", int((ref.argmax(1) == y).sum()))
