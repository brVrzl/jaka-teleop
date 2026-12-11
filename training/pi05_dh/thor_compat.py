"""Reuse the repository's Thor Flax/Orbax compatibility hooks."""
from pathlib import Path
from typing import Any

def _patch_flax_state_map_for_thor() -> None:
    """Work around Flax 0.12's unhashable NNX variable values on Thor.

    The pinned OpenPI checkout calls ``set(FlatState)`` while selecting frozen
    variables. In the image's Flax 0.12.2, FlatState entries contain unhashable
    ``Param`` values. The keys are the intended identity, so this runtime-only
    compatibility shim makes that selection explicit without modifying the
    read-only upstream checkout or changing the LoRA freeze filter.
    """

    import openpi.shared.nnx_utils as nnx_utils

    if getattr(nnx_utils.state_map, "_embodied_lab_thor_compat", False):
        return

    def state_map(state: Any, filter_fn: Any, fn: Any) -> Any:
        filtered_keys = {key for key, _ in state.filter(filter_fn).flat_state()}
        return state.map(lambda key, value: fn(value) if key in filtered_keys else value)

    state_map._embodied_lab_thor_compat = True
    nnx_utils.state_map = state_map

def _patch_orbax_restore_for_thor() -> None:
    """Adapt OpenPI's metadata access to the Orbax version in the Thor image.

    The pinned OpenPI source indexes ``PyTreeCheckpointer.metadata()`` as a
    dictionary.  Orbax 0.11.39 returns ``StepMetadata`` instead, with the
    restore tree under ``item_metadata.tree``.  This preserves OpenPI's
    restore arguments and only changes that version-specific metadata lookup;
    no checkpoint contents or parameter mapping are changed.
    """

    import flax.traverse_util
    import jax
    import orbax.checkpoint as ocp
    import openpi.models.model as model_lib

    if getattr(model_lib.restore_params, "_embodied_lab_thor_compat", False):
        return

    original_restore_params = model_lib.restore_params

    def restore_params(params_path, *, restore_type=jax.Array, dtype=None, sharding=None):
        if str(params_path).startswith("gs://"):
            return original_restore_params(
                params_path, restore_type=restore_type, dtype=dtype, sharding=sharding
            )

        local_path = Path(params_path).resolve()
        with ocp.PyTreeCheckpointer() as ckptr:
            metadata = ckptr.metadata(local_path)
            if isinstance(metadata, dict):
                return original_restore_params(
                    local_path, restore_type=restore_type, dtype=dtype, sharding=sharding
                )
            item = {"params": metadata.item_metadata.tree["params"]}
            if restore_type is jax.Array and sharding is None:
                mesh = jax.sharding.Mesh(jax.devices(), ("x",))
                sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
            params = ckptr.restore(
                local_path,
                ocp.args.PyTreeRestore(
                    item=item,
                    restore_args=jax.tree.map(
                        lambda _: ocp.ArrayRestoreArgs(
                            sharding=sharding, restore_type=restore_type, dtype=dtype
                        ),
                        item,
                    ),
                ),
            )["params"]

        flat_params = flax.traverse_util.flatten_dict(params)
        if all(kp[-1] == "value" for kp in flat_params):
            flat_params = {kp[:-1]: value for kp, value in flat_params.items()}
        return flax.traverse_util.unflatten_dict(flat_params)

    restore_params._embodied_lab_thor_compat = True
    model_lib.restore_params = restore_params

def apply_thor_compat():
    _patch_flax_state_map_for_thor()
    _patch_orbax_restore_for_thor()
    _patch_single_gpu_mesh_for_thor()


def _patch_single_gpu_mesh_for_thor():
    """Keep OpenPI's original automatic SPMD semantics on JAX 0.10.

    New JAX defaults make_mesh to explicit axes. OpenPI's augmentation vmap
    predates that default and pairs unpartitioned random keys with partitioned
    images. On this one-GPU runner use Auto axes, matching the original runtime;
    image augmentation, optimizer and model computations remain enabled.
    """
    import jax
    from openpi.training import sharding

    if getattr(sharding.make_mesh, '_dh_thor_auto_mesh', False):
        return
    original = sharding.make_mesh

    def make_mesh(num_fsdp_devices):
        if jax.device_count() != 1 or num_fsdp_devices != 1:
            return original(num_fsdp_devices)
        return jax.make_mesh((1, 1), (sharding.BATCH_AXIS, sharding.FSDP_AXIS),
                             axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto))

    make_mesh._dh_thor_auto_mesh = True
    sharding.make_mesh = make_mesh
