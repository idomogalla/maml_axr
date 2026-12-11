"""Predictions of the authors' trained model on given sinusoid tasks, for the qualitative figures (Fig. 2 and 7).

Runs INSIDE the Docker image tensorflow/tensorflow:1.15.5-py3 (Python 3.6), launched by
scripts/figuras_oficial_tf1.py. Repositorio Paper/maml-master/ is mounted read-only at /maml and only imported:
nothing of the authors' code is edited.

What comes from the authors (unchanged):
- the network and the inner loop: maml.MAML.construct_model (maml.py:50-150), built the way main.py
  builds it for the sinusoid test (main.py:224-283: input placeholders, meta_batch_size = 1,
  test_num_updates = 10, update_lr = the test alpha);
- the weights: their checkpoint, restored with the same Saver as main.py:285, 335-340.

What is ours (the only new thing): which points are fed. test() (main.py:165-213) keeps only the MSE,
so it cannot draw a curve. Here inputa/labela are the K support points of a task and inputb is a grid
of 100 points in [-5, 5]; outputbs[j] (maml.py:98-117) is then the prediction on the grid after j + 1
steps. The authors' generator has the same idea for its qualitative test (input_idx,
data_generator.py:164-172: inputb = linspace over the input range), but its driver is not in the repo.
Step 0 (before adapting) is model.forward on the grid with the trained weights (maml.py:180).

    python /extra/predecir_oficial.py --entrada=/in/tareas.json --salida=/out/predicciones.json
        --checkpoint_dir=/out/logs/<exp_string> --baseline=oracle   (oracle only)
"""
import json
import os
import sys

sys.path.insert(0, "/maml")
os.chdir("/maml")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.python.platform import flags  # noqa: E402

import main  # noqa: E402,F401  (defines the authors' flags; main() only runs as __main__)
from maml import MAML  # noqa: E402

FLAGS = flags.FLAGS
flags.DEFINE_string("entrada", "", "JSON con grid, alpha_by_k y tareas (x, y, amplitude, phase)")
flags.DEFINE_string("salida", "", "JSON de salida")
flags.DEFINE_string("checkpoint_dir", "", "carpeta del modelo entrenado (logs/<exp_string>)")
TEST_NUM_UPDATES = 10  # main.py:221-222


def with_oracle(x, task):
    """main.py:180-183: the oracle receives amplitude and phase as two extra inputs."""
    x = np.asarray(x, dtype=np.float32).reshape(1, -1, 1)
    if FLAGS.baseline != "oracle":
        return x
    extra = np.zeros(x.shape[:2] + (2,), dtype=np.float32)
    extra[0, :, 0], extra[0, :, 1] = task["amplitude"], task["phase"]
    return np.concatenate([x, extra], 2)


def predict(alpha, k, tasks, grid):
    tf.reset_default_graph()
    FLAGS.update_lr = alpha  # read by MAML.__init__ (maml.py:21)
    FLAGS.meta_batch_size = 1  # main.py:229-231, as in the test
    model = MAML(3 if FLAGS.baseline == "oracle" else 1, 1, test_num_updates=TEST_NUM_UPDATES)
    model.construct_model(input_tensors=None, prefix="metatrain_")  # main.py:281-282
    grid_in = tf.placeholder(tf.float32)
    before = tf.map_fn(lambda g: model.forward(g, model.weights, reuse=True), grid_in)
    saver = tf.train.Saver(tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES), max_to_keep=10)  # main.py:285
    checkpoint = tf.train.latest_checkpoint(FLAGS.checkpoint_dir)  # main.py:336
    out = []
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        saver.restore(sess, checkpoint)
        for task in tasks:
            target = task["amplitude"] * np.sin(np.asarray(grid) - task["phase"])
            feed = {model.inputa: with_oracle(task["x"][:k], task),
                    model.labela: np.asarray(task["y"][:k], dtype=np.float32).reshape(1, -1, 1),
                    model.inputb: with_oracle(grid, task),
                    model.labelb: target.astype(np.float32).reshape(1, -1, 1),
                    grid_in: with_oracle(grid, task), model.meta_lr: 0.0}
            step0, steps = sess.run([before, model.outputbs], feed)
            curves = [step0] + list(steps)  # steps 0..10
            out.append({str(i): np.asarray(c).flatten().tolist() for i, c in enumerate(curves)})
    return checkpoint, out


def run(_):
    with open(FLAGS.entrada) as f:
        data = json.load(f)
    grid, tasks = data["grid"], data["tasks"]
    result = {"grid": grid, "alpha_by_k": data["alpha_by_k"], "tasks": [
        {"name": t["name"], "level": t.get("level"), "amplitude": t["amplitude"], "phase": t["phase"],
         "x": t["x"], "y": t["y"],
         "target": (t["amplitude"] * np.sin(np.asarray(grid) - t["phase"])).tolist(), "predictions": {}}
        for t in tasks]}
    for k, alpha in data["alpha_by_k"].items():
        # Each task is adapted only with the K it was drawn for (its "ks"; Fig. 2 and 7 of the paper
        # use different tasks for K = 5 and K = 10).
        index = [i for i, t in enumerate(tasks) if int(k) in t.get("ks", [int(k)])]
        if not index:
            continue
        checkpoint, predictions = predict(float(alpha), int(k), [tasks[i] for i in index], grid)
        for i, p in zip(index, predictions):
            result["tasks"][i]["predictions"][k] = p
        print("K = %s, alpha = %s: %d tareas, modelo %s" % (k, alpha, len(index), checkpoint))
    result["checkpoint"] = checkpoint
    with open(FLAGS.salida, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    tf.app.run(run)
