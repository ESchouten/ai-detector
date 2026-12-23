import json

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Mask coefficients per box, and the prototype masks' size for a 64-pixel input.
MASKS = 32
PROTOTYPES = 16


def write_detection_model(
    path, box=(10, 10, 40, 50), segment=False, *, score=0.9, detail=None
):
    """A real, tiny ONNX graph with Ultralytics' exported detection contract.

    Segmenting, the box's mask fills the box.
    """
    coefficients = [1.0] * MASKS if segment else []
    rows = [[*box, score, 0, *coefficients]]
    names = {0: "cow"}
    if detail is not None:
        names[1], detail_box = detail
        rows.insert(0, [*detail_box, 0.95, 1, *coefficients])
    shape = [len(rows), len(rows[0])]
    initializers = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "batch_index"),
        numpy_helper.from_array(np.array(shape, dtype=np.int64), "box_shape"),
        numpy_helper.from_array(np.array([rows], dtype=np.float32), "box"),
    ]
    nodes = [
        helper.make_node("Shape", ["images"], ["input_shape"]),
        helper.make_node("Gather", ["input_shape", "batch_index"], ["batch"], axis=0),
        helper.make_node("Concat", ["batch", "box_shape"], ["output_shape"], axis=0),
        helper.make_node("Expand", ["box", "output_shape"], ["output0"]),
    ]
    outputs = [
        helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch", *shape])
    ]
    if segment:
        shape = [1, MASKS, PROTOTYPES, PROTOTYPES]
        initializers += [
            numpy_helper.from_array(np.array(shape[1:], np.int64), "prototype_shape"),
            numpy_helper.from_array(np.ones(shape, np.float32), "prototypes"),
        ]
        nodes += [
            helper.make_node(
                "Concat", ["batch", "prototype_shape"], ["prototypes_shape"], axis=0
            ),
            helper.make_node("Expand", ["prototypes", "prototypes_shape"], ["output1"]),
        ]
        outputs.append(
            helper.make_tensor_value_info(
                "output1", TensorProto.FLOAT, ["batch", *shape[1:]]
            )
        )
    graph = helper.make_graph(
        nodes,
        "detector-contract",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, ["batch", 3, "height", "width"]
            )
        ],
        outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9
    )
    helper.set_model_props(
        model,
        {
            "task": "segment" if segment else "detect",
            "stride": "32",
            "batch": "2",
            "imgsz": "[64, 64]",
            "names": str(names),
            "end2end": "True",
            "args": "{'dynamic': True}",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def write_embedding_model(path, size=32, metadata=None):
    """A real, tiny embedding model: each picture's mean of every colour
    channel. Without a size it takes pictures of any size and gives one
    embedding per token, of which the first is the picture's."""
    sides = ["height", "width"] if size is None else [size, size]
    mean = helper.make_node(
        "ReduceMean",
        ["images"],
        ["means" if size is None else "embeddings"],
        axes=[2, 3],
        keepdims=0,
    )
    tokens = [
        helper.make_node("Unsqueeze", ["means", "second"], ["first"]),
        helper.make_node("Neg", ["first"], ["other"]),
        helper.make_node("Concat", ["first", "other"], ["embeddings"], axis=1),
    ]
    graph = helper.make_graph(
        [mean, *(tokens if size is None else [])],
        "embedding-contract",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, ["batch", 3, *sides]
            )
        ],
        [
            helper.make_tensor_value_info(
                "embeddings",
                TensorProto.FLOAT,
                ["batch", 2, 3] if size is None else ["batch", 3],
            )
        ],
        [helper.make_tensor("second", TensorProto.INT64, [1], [1])]
        if size is None
        else [],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9
    )
    if metadata:
        helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def write_event_model(
    path, names, *, size=32, scale=1.0, outputs=("embedding", "scores"), **metadata
):
    """A real, tiny model that also judges a picture: its embedding is the
    mean of every colour channel, and the score of each name the mean of the
    channel in its place, red first. It takes pictures as they are, from 0 to
    1, so a picture of one colour scores 1 for that colour's class."""
    graph = helper.make_graph(
        [
            helper.make_node(
                "ReduceMean", ["images"], [outputs[0]], axes=[2, 3], keepdims=0
            ),
            helper.make_node("Gather", [outputs[0], "places"], ["shares"], axis=1),
            helper.make_node("Mul", ["shares", "scale"], [outputs[1]]),
        ],
        "event-contract",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, ["batch", 3, size, size]
            )
        ],
        [
            helper.make_tensor_value_info(outputs[0], TensorProto.FLOAT, ["batch", 3]),
            helper.make_tensor_value_info(
                outputs[1], TensorProto.FLOAT, ["batch", len(names)]
            ),
        ],
        initializer=[
            numpy_helper.from_array(np.arange(len(names), dtype=np.int64), "places"),
            numpy_helper.from_array(np.array(scale, np.float32), "scale"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9
    )
    helper.set_model_props(
        model,
        {"names": json.dumps(names), "mean": "0,0,0", "std": "1,1,1"}
        | {key: str(value) for key, value in metadata.items()},
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def light_words(image):
    """A stand-in for a text detector: each light patch of a BGR picture is a
    word, given by the four corners of the turned box around it."""
    lit = (image.min(axis=2) > 178).astype(np.uint8)
    patches, _ = cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    words = []
    for patch in patches:
        # Around the pixels, not through their middles.
        (x, y), (long, short), turn = cv2.minAreaRect(patch)
        words.append(cv2.boxPoints(((x + 0.5, y + 0.5), (long + 1, short + 1), turn)))
    return np.array(words, np.float32).reshape(-1, 4, 2)


def write_reader_model(directory, number="5359", characters="ab0123456789"):
    """A real, tiny model that reads words as PP-OCR's do. It reads `number`
    in any word, surer the lighter the word is: sure of a white one, not of a
    grey one. Digits after a space in `number` are small print, read but
    never surely."""
    large, _, small = number.partition(" ")
    number = large + small
    # Nothing, the characters, then a space; nothing stands between two characters.
    places = np.zeros((2 * len(number), len(characters) + 2), np.float32)
    for position, digit in enumerate(number):
        sure = 7.5 if position < len(large) else 2
        places[2 * position, 1 + characters.index(digit)] = sure
        places[2 * position + 1, 0] = 7.5
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMin", ["x"], ["dullest"], axes=[1], keepdims=0),
            helper.make_node(
                "ReduceMax", ["dullest"], ["lightness"], axes=[1, 2], keepdims=0
            ),
            helper.make_node("Mul", ["places", "lightness"], ["scores"]),
            helper.make_node("Softmax", ["scores"], ["likely"], axis=1),
            helper.make_node("Unsqueeze", ["likely", "first"], ["read"]),
        ],
        "reader-contract",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 48, "width"])],
        [helper.make_tensor_value_info("read", TensorProto.FLOAT, [1, *places.shape])],
        initializer=[
            numpy_helper.from_array(places, "places"),
            numpy_helper.from_array(np.array([0], np.int64), "first"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9
    )
    helper.set_model_props(model, {"character": "\n".join(characters)})
    onnx.checker.check_model(model)
    path = directory / "reader.onnx"
    onnx.save(model, path)
    return str(path)
