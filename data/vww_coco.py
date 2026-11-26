# A real test set for the person detector (vww), the way Visual Wake Words labels COCO:
# person = at least one person box covering >= 0.5% of the image. 250 + 250 images from
# COCO val2017, seed 0, resized to 96x96 (bilinear, whole image), int8 = pixel - 128.
# run from the repository root.
# step "data" (python data/vww_coco.py data): io/vwwc_x.npy, io/vwwc_labels.npy (1 = person), io/vwwc_x{0..4}.npy
# step "ref"  (python data/vww_coco.py ref):           io/vwwc_ref.npy, the LiteRT reference
import json, os, random, sys, numpy as np
if sys.argv[1] == "data":
    from PIL import Image
    C = os.environ.get("COCO", "downloads/coco")   # val2017/ and annotations/
    a = json.load(open(f"{C}/annotations/instances_val2017.json"))
    imgs = {i["id"]: i for i in a["images"]}
    person = set()
    for an in a["annotations"]:
        if an["category_id"] == 1:
            im = imgs[an["image_id"]]
            if an["bbox"][2] * an["bbox"][3] >= 0.005 * im["width"] * im["height"]:
                person.add(an["image_id"])
    ids = sorted(imgs)
    rng = random.Random(0)
    sel = rng.sample([i for i in ids if i in person], 250) + rng.sample([i for i in ids if i not in person], 250)
    rng.shuffle(sel)
    X = np.zeros((500, 1, 96, 96, 3), np.int8); y = np.zeros(500, np.int64)
    for k, i in enumerate(sel):
        im = Image.open(f"{C}/val2017/{imgs[i]["file_name"]}").convert("RGB").resize((96, 96), Image.BILINEAR)
        X[k, 0] = (np.asarray(im).astype(np.int16) - 128).astype(np.int8)
        y[k] = int(i in person)
    np.save("io/vwwc_x.npy", X); np.save("io/vwwc_labels.npy", y)
    json.dump(sel, open("io/vwwc_ids.json", "w"))
    for k in range(5):
        np.save(f"io/vwwc_x{k}.npy", X[k * 100:(k + 1) * 100])
    print("data ok", X.shape, y.mean())
else:
    from ai_edge_litert.interpreter import Interpreter
    X, y = np.load("io/vwwc_x.npy"), np.load("io/vwwc_labels.npy")
    it = Interpreter(model_path="models/vww.tflite"); it.allocate_tensors()
    d, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    ref = []
    for x in X:
        it.set_tensor(d, x); it.invoke(); ref.append(it.get_tensor(o).copy())
    ref = np.array(ref); np.save("io/vwwc_ref.npy", ref)
    pred = ref.reshape(500, 2).argmax(1)
    print("ref acc if index 1 = person:", (pred == y).mean(), "| if index 0 = person:", (pred == 1 - y).mean())
