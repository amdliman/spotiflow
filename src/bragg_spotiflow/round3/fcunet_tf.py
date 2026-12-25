"""TensorFlow side of the FCU-Net benchmark: the released SavedModel on the CPU, untouched. **TensorFlow runtime only.**

Runs as a script in the isolated environment ``ComapreModels_FCUNet_TF`` (Python 3.8, TensorFlow 2.4.4,
crystal4D 0.1.7) and reads and writes plain ``.npz`` and ``.json`` files. It reuses the working adapter of
``16_ModelComparison`` (read-only) for loading, rebuilding and layer parity.

- ``weights``: verify the release files, copy all 274 weight tensors to one file, record the layer order.
- ``reference``: for every panel frame, independent averages of stochastic passes of the **released** model (dropout as
  published, float16 compute as saved), the pass-to-pass spread, and the dropout-free output of the float32 rebuild
  with the correct and with a mismatched probe. The weights are hashed before and after.
- ``average``: only the averaged stochastic passes of the released model for the given frames. This is the CPU route of
  the benchmark if the GPU port fails its checks.

The dropout operations in the saved graph carry no seed (``seed = seed2 = 0``), and ``tf.random.set_seed`` does not
reach them: passes of the released model are independent but cannot be repeated. ``seedable_ops`` records it. The
seeded passes of the benchmark come from the verified port (:mod:`bragg_spotiflow.round3.fcunet_port`).

.. code-block:: bash

    python -I fcunet_tf.py reference --project .../16_ModelComparison --inputs panel.npz --out reference.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def weight_digest(model: Any) -> str:
    """SHA-256 over every weight and running statistic of a Keras model, in layer order.

    .. code-block:: python

        before = weight_digest(model)
    """
    h = hashlib.sha256()
    for w in model.weights:
        h.update(w.name.encode())
        h.update(w.numpy().tobytes())
    return h.hexdigest()


def stochastic_average(model: Any, meas: Any, probe: Any, passes: int) -> Any:
    """Mean and standard deviation over ``passes`` independent passes of the released model for one frame.

    .. code-block:: python

        mean, std = stochastic_average(model, meas[0], probe[0], 5)
    """
    import numpy as np
    import tensorflow as tf

    x, p = tf.constant(meas[None, :, :, None]), tf.constant(probe[None, :, :, None])
    stack = np.stack([np.asarray(model([x, p], training=False).numpy(), np.float64)[0, :, :, 0]
                      for _ in range(passes)])
    return stack.mean(axis=0), stack.std(axis=0, ddof=1)


def layer_identity(fa: Any, release: str, model: Any, rebuilt: Any, meas: Any, probe: Any) -> Dict[str, Any]:
    """Compare every weighted layer of the released model with a rebuild that computes in the same precision.

    The rebuild gets the released ``mixed_float16`` policy and the released weights; both layers get the same input.
    Any difference would be a difference of architecture or weights. The distance to the float32 rebuild, which is
    rounding only, is returned for information.

    .. code-block:: python

        layer_identity(fa, "2022-04-11", model, rebuilt, meas[:1], probe[:1])["passed"]
    """
    import tensorflow as tf

    with fa.crystal4d_patched(fa.FCUNET_RELEASES[release]["convention"]):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        half = fa.crystal4D.models.complexUnet(input_channel=1, image_size=256, filter_size=16, n_depth=2, dp_rate=0.3)
        tf.keras.mixed_precision.set_global_policy("float32")
    names = [layer.name for layer in rebuilt.layers if layer.weights]
    twins = [layer for layer in half.layers if layer.weights]
    inputs = tf.keras.Model(rebuilt.inputs, [rebuilt.get_layer(n).input for n in names])(
        [tf.constant(meas[:1, :, :, None]), tf.constant(probe[:1, :, :, None])], training=False)
    same, rounding = [], []
    for name, twin, x in zip(names, twins, inputs):  # noqa: B905 (Python 3.8)
        twin.set_weights(rebuilt.get_layer(name).get_weights())
        released = fa._call_inference(model.get_layer(name), x)
        same.append(fa._rel_err(released, fa._call_inference(twin, x)))
        rounding.append(fa._rel_err(released, fa._call_inference(rebuilt.get_layer(name), x)))
    return {"n_layers": len(names), "max_rel_err_same_precision": max(same), "max_rel_err_float32": max(rounding),
            "passed": len(names) == len(twins) and max(same) == 0.0}


def seedable_ops(fa: Any, release: str) -> Dict[str, int]:
    """Random operations of the saved graph, with and without a stored seed.

    .. code-block:: python

        seedable_ops(fcu_net_adapter, "2022-04-11")   # {'random_ops': 170, 'with_seed': 0}
    """
    from tensorflow.core.protobuf import saved_model_pb2

    sm = saved_model_pb2.SavedModel()
    sm.ParseFromString((Path(fa.FCUNET_RELEASES[release]["saved_model_dir"]) / "saved_model.pb").read_bytes())
    nodes = [n for f in sm.meta_graphs[0].graph_def.library.function for n in f.node_def if "Random" in n.op]
    return {"random_ops": len(nodes), "with_seed": sum(bool(n.attr["seed"].i or n.attr["seed2"].i) for n in nodes)}


def versions() -> Dict[str, Any]:
    """Versions of the runtime that produced a file.

    .. code-block:: python

        versions()["tensorflow"]   # '2.4.4'
    """
    from importlib import metadata

    import numpy
    import tensorflow

    return {"python": platform.python_version(), "tensorflow": tensorflow.__version__, "numpy": numpy.__version__,
            "crystal4D": metadata.version("crystal4D"), "host": platform.node(), "machine": platform.machine()}


def save(out: Path, record: Dict[str, Any], **arrays: Any) -> None:
    """Write arrays and their record atomically (``out`` and ``out`` with suffix ``.json``).

    .. code-block:: python

        save(Path("reference.npz"), {"passes": 5}, mean=mean)
    """
    import numpy as np

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    record["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    record["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record["versions"] = versions()
    out.with_suffix(".json").write_text(json.dumps(record, indent=2, sort_keys=True, default=float) + "\n")


def export_weights(fa: Any, release: str, out: Path) -> None:
    """All weight tensors by ``layer/variable`` name, as float32, with the layer order and the file digests.

    .. code-block:: python

        export_weights(fcu_net_adapter, "2022-04-11", Path("weights.npz"))
    """
    import numpy as np

    files = fa.verify_release_files(release)
    model = fa.load_revived(release)
    arrays = {}  # type: Dict[str, Any]
    for layer in model.layers:
        for w in layer.weights:
            arrays["{}/{}".format(layer.name, w.name.split("/")[-1].split(":")[0])] = np.asarray(w.numpy(), np.float32)
    if len(arrays) != fa.N_WEIGHT_TENSORS or sum(a.size for a in arrays.values()) != fa.N_PARAMETERS:
        raise RuntimeError("unexpected number of weight tensors or parameters")
    save(out, {"release": release, "files": files, "tensors": len(arrays), "parameters": fa.N_PARAMETERS,
               "layers": [[layer.name, type(layer).__name__] for layer in model.layers],
               "roll_ops": fa.lambda_roll_ops(fa.FCUNET_RELEASES[release]["saved_model_dir"]),
               "weights_sha256": weight_digest(model)}, **arrays)


def reference(fa: Any, release: str, inputs: Path, out: Path, repeats: int, passes: int) -> None:
    """The released model and the working rebuild on every panel frame (see the module docstring).

    .. code-block:: python

        reference(fcu_net_adapter, "2022-04-11", Path("panel.npz"), Path("reference.npz"), 4, 5)
    """
    import numpy as np

    with np.load(inputs, allow_pickle=False) as z:
        ids, meas, probe, wrong = z["frame_id"], z["meas"], z["probe"], z["wrong_probe"]
    files = fa.verify_release_files(release)
    model = fa.load_revived(release)
    rebuilt = fa.build_rebuilt(release)
    transfer = fa.transfer_weights(model, rebuilt)
    checks = {"lambda_parity": fa.lambda_parity(model, rebuilt, meas[:2], probe[:2]),
              "layer_parity": layer_identity(fa, release, model, rebuilt, meas, probe)}
    before = weight_digest(model)
    shape = (len(ids), repeats, 256, 256)
    mean, std = np.empty(shape, np.float32), np.empty(shape, np.float32)
    wrong_mean = np.empty((len(ids), 256, 256), np.float32)
    plain, wrong_plain = np.empty_like(wrong_mean), np.empty_like(wrong_mean)
    seconds = []  # type: List[float]
    fmodel = fa.feature_model(rebuilt)
    for i in range(len(ids)):
        for r in range(repeats):
            t0 = time.time()
            m, d = stochastic_average(model, meas[i], probe[i], passes)
            seconds.append((time.time() - t0) / passes)
            mean[i, r], std[i, r] = m, d
        wrong_mean[i] = stochastic_average(model, meas[i], wrong[i], passes)[0]
        # The working reference path of 16_ModelComparison, with the inputs rounded as in the saved graph.
        plain[i] = fa.run_feature_model(fmodel, meas[i:i + 1], probe[i:i + 1], "float16")["act34_full"][0]
        wrong_plain[i] = fa.run_feature_model(fmodel, meas[i:i + 1], wrong[i:i + 1], "float16")["act34_full"][0]
        print("{}/{} frames, {:.2f} s per released pass".format(i + 1, len(ids), float(np.median(seconds))),
              flush=True)
    # Two different passes must differ: the published dropout is active at inference.
    checks["dropout_active"] = bool(float(std.max()) > 0)
    checks["seeds"] = seedable_ops(fa, release)
    checks["weights_unchanged"] = weight_digest(model) == before
    save(out, {"release": release, "files": files, "transfer": transfer, "checks": checks, "repeats": repeats,
               "passes": passes, "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
               "seconds_per_pass_median": float(np.median(seconds)), "batch": 1,
               "threads": int(os.environ.get("OMP_NUM_THREADS", "0")), "weights_sha256": before},
         frame_id=ids, mean=mean, std=std, wrong_mean=wrong_mean, plain=plain, wrong_plain=wrong_plain)


def average(fa: Any, release: str, inputs: Path, out: Path, passes: int) -> None:
    """Mean and spread of ``passes`` passes of the released model for every frame of ``inputs``.

    .. code-block:: python

        average(fcu_net_adapter, "2022-04-11", Path("shard_0.npz"), Path("maps_0.npz"), 5)
    """
    import numpy as np

    with np.load(inputs, allow_pickle=False) as z:
        ids, meas, probe = z["frame_id"], z["meas"], z["probe"]
    files = fa.verify_release_files(release)
    model = fa.load_revived(release)
    before = weight_digest(model)
    mean, std = np.empty(meas.shape, np.float32), np.empty(meas.shape, np.float32)
    t0 = time.time()
    for i in range(len(ids)):
        mean[i], std[i] = stochastic_average(model, meas[i], probe[i], passes)
    if weight_digest(model) != before:
        raise RuntimeError("inference changed the weights")
    save(out, {"release": release, "files": files, "passes": passes, "frames": len(ids),
               "seconds": time.time() - t0, "weights_sha256": before}, frame_id=ids, mean=mean, std=std)


def main() -> None:
    """Parse the action and run it with the adapter of the ``--project`` checkout.

    .. code-block:: bash

        python -I fcunet_tf.py weights --project DIR --out weights.npz
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=["weights", "reference", "average"])
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--release", default="2022-04-11")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--passes", type=int, default=5)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    sys.path.insert(0, str(a.project / "src"))
    from compare_models import fcu_net_adapter as fa

    if a.action == "weights":
        export_weights(fa, a.release, a.out)
    elif a.action == "average":
        average(fa, a.release, a.inputs, a.out, a.passes)
    else:
        reference(fa, a.release, a.inputs, a.out, a.repeats, a.passes)


if __name__ == "__main__":
    main()
